using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnScene.Models;

namespace SpawnScene.Services;

/// <summary>
/// People masks for 360 training views (<c>&amp;personmask=1</c>; Plans/operator-masking.md): the operator holding the camera (and any
/// passer-by) must not supervise the splats. Per view: D-FINE-S finds people (<see cref="DetectorRepo"/>, Apache-2.0, bar
/// <see cref="DetectBar"/>), each box prompts SAM 2.1 hiera-tiny (Apache-2.0, ML's <see cref="Sam2Segmenter"/>, exact parity with
/// onnxruntime), and the best mask's 256 x 256 logits fold into the view's mask on the GPU
/// (<see cref="SplatTrainerGpu.AddViewMaskLogits"/>; the masked unpack multiplies the loss weight by 1 - p). The pixels never leave
/// the GPU: both models read the packed RGBA already in the target stack; only the boxes and four floats a prompt come back.
/// Checked offline first (onnxruntime, same ONNX files) on a Moscow360Metro frame: the down view's operator 0.80 -> mask IoU 0.92,
/// his hat in h000 / h045 0.33-0.36 -> IoU 0.95-0.98, no boxes in the other 6 views. The camera mount at the nadir is not a person:
/// <c>&amp;nadirmask=D</c> covers it.
/// </summary>
public sealed class PersonMasks : IDisposable
{
    /// <summary><c>&amp;personmask=1</c>: mask people in 360 training views (needs the pixel mask, which it turns on).</summary>
    public static bool Enabled { get; set; }
    /// <summary>D-FINE person score bar: 0.3 keeps a partial head at the edge of a view (0.33-0.36 on Moscow) with no false boxes there.</summary>
    public static float DetectBar { get; set; } = 0.3f;

    /// <summary>The person detector (D-FINE-S, COCO; mirrored on models.spawndev.com 2026-12-01).</summary>
    public const string DetectorRepo = "onnx-community/dfine_s_coco-ONNX";
    /// <summary>Its graph inside <see cref="DetectorRepo"/>.</summary>
    public const string DetectorFile = "onnx/model.onnx";

    readonly IModelSource _models;
    readonly Accelerator _accel;
    DetrDetectionPipeline? _detector;
    Sam2Segmenter? _sam;
    MemoryBuffer1D<float, Stride1D.Dense>? _probs, _lowRes;

    public PersonMasks(Accelerator accelerator, IModelSource models) { _accel = accelerator; _models = models; }

    /// <summary>Whether a 360 view can see the operator: every view but the one looking up (its forward is the panorama's -y).</summary>
    public static bool CanSeeOperator(CameraParams cam) => cam.RigViewFromPano is { Length: 9 } v && v[7] > -0.7;

    async Task LoadAsync()
    {
        if (_detector == null)
        {
            await using var stream = await _models.OpenAsync(DetectorRepo, DetectorFile);
            var session = await InferenceSession.CreateFromStreamAsync(_accel, stream,
                inputShapes: new Dictionary<string, int[]> { ["pixel_values"] = new[] { 1, 3, 640, 640 } });
            _detector = new DetrDetectionPipeline(session, _accel);   // owns (and disposes) the session
        }
        _sam ??= await Sam2Segmenter.CreateFromHubAsync(_accel, _models);
    }

    /// <summary>
    /// Mask the people in <paramref name="views"/> (index in the target stack, camera at the training resolution) into
    /// <paramref name="trainer"/>'s view masks. <paramref name="pixels"/> gives a view's packed RGBA (w x h, R in the low byte) on the
    /// device - for a streamed stack it uploads the view first, so it is used at once. Returns how many views got a mask.
    /// </summary>
    public async Task<int> MaskAsync(SplatTrainerGpu trainer, int viewCount, IReadOnlyList<(int Index, string Name, CameraParams Cam)> views,
        Func<int, ArrayView1D<int, Stride1D.Dense>> pixels, int w, int h)
    {
        var t0 = DateTime.UtcNow;
        await LoadAsync();
        Console.WriteLine($"[PersonMask] D-FINE-S + SAM 2.1 tiny loaded in {(DateTime.UtcNow - t0).TotalSeconds:F1}s");
        long need = (long)Sam2Segmenter.MaskCount * w * h;
        if (_probs == null || _probs.Length < need) { _probs?.Dispose(); _probs = _accel.Allocate1D<float>(need); }
        _lowRes ??= _accel.Allocate1D<float>((long)Sam2Segmenter.MaskCount * ViewMask.PixelsPerView);
        trainer.EnsureViewMasks(viewCount);   // indexed like the whole target stack

        int masked = 0, boxes = 0, looked = 0, small = 0;
        var t1 = DateTime.UtcNow;
        foreach (var (index, name, cam) in views)
        {
            if (!CanSeeOperator(cam)) continue;
            looked++;
            var rgba = pixels(index);
            var found = await _detector!.DetectAsync(rgba, w, h, DetectBar);
            var all = found.Objects.Where(o => o.ClassId == 0).ToList();
            var people = all.Where(o => PersonBoxFilter.Keep(o.Width, o.Height, w, h)).ToList();   // the operator is large; scenery false boxes are small
            small += all.Count - people.Count;
            if (people.Count == 0) continue;
            using var emb = await _sam!.EncodeAsync(rgba, w, h);
            var notes = new List<string>();
            foreach (var person in people)
            {
                var box = new Sam2Box(person.X, person.Y, person.X + person.Width, person.Y + person.Height);
                var pred = await _sam.PredictAsync(emb, Array.Empty<Sam2Point>(), _probs.View, box, _lowRes.View);
                int best = pred.BestMask;
                if (pred.ObjectScore <= 0) { notes.Add($"{person.Confidence:F2} no object ({pred.ObjectScore:+0.0;-0.0})"); continue; }
                trainer.AddViewMaskLogits(index, _lowRes.View.SubView((long)best * ViewMask.PixelsPerView, ViewMask.PixelsPerView));
                notes.Add($"{person.Confidence:F2} iou {pred.IouScores[best]:F2} obj {pred.ObjectScore:+0.0}");
                boxes++;
            }
            if (notes.Count > 0) Console.WriteLine($"[PersonMask] view {index} {name}: {string.Join("; ", notes)}");
            if (notes.Any(n => n.Contains("iou"))) masked++;
        }
        Console.WriteLine($"[PersonMask] {masked} of {looked} views masked ({boxes} people) in {(DateTime.UtcNow - t1).TotalSeconds:F1}s " +
            $"(bar {DetectBar:G3}; {small} box(es) under {PersonBoxFilter.MinAreaFraction:P1} of a view skipped; the up view is skipped)");
        return masked;
    }

    public void Dispose()
    {
        _detector?.Dispose(); _detector = null;
        _sam?.Dispose(); _sam = null;
        _probs?.Dispose(); _probs = null;
        _lowRes?.Dispose(); _lowRes = null;
    }
}
