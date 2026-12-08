using ILGPU;
using ILGPU.Runtime;
using ILGPU.Algorithms;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

public partial class Studio
{
    /// <summary>
    /// For a view whose photograph is a video frame (in memory, not at a URL), put the frame on a hidden canvas the
    /// harness saves as <c>&lt;view&gt;-photo.png</c>, so score_views / compose_views can compare against it.
    /// </summary>
    async Task StashVideoPhotoAsync(string key, string imageName)
    {
        if (!imageName.StartsWith(VideoFrameStore.Prefix, StringComparison.Ordinal)) return;
        using var blob = VideoFrameStore.Open(imageName);
        if (blob == null) return;
        try
        {
            using var bitmap = await _js.CallAsync<Blob, ImageBitmap>("createImageBitmap", blob);
            DrawHarnessCanvas("photodump", bitmap);
            Console.WriteLine($"[Dataset] PHOTO-DUMP {key}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Dataset] photo dump for {key} failed: {ex.Message}");
        }
    }

    /// <summary>
    /// Render <paramref name="cam"/> with the TRAINER's rasteriser on the scene the viewer is showing, and put it
    /// on a hidden canvas the dataset harness saves as <c>&lt;view&gt;-trainer.png</c>, next to the viewer's
    /// capture of the same pose. The trainer's per-view PSNR and the viewer's capture of that view disagreed by
    /// 0.7-3.6 dB on Truck 7K; with both pictures the difference can be looked at instead of guessed at.
    /// </summary>
    public struct DepthMaskParams
    {
        public float Px, Py, Pz, Fx, Fy, Fz, Split;
        public int KeepNear;
        // Mode 1: split by the reference's EWA clamp region instead of depth; KeepNear = keep the ON-axis half.
        public int Mode;
        public float Rx, Ry, Rz, Ux, Uy, Uz, LimX, LimY;
    }

    /// <summary>
    /// Diagnostic subset mask, IN PLACE on the shared splat buffer so the trainer dump and the viewer both see it:
    /// copy every row to <paramref name="backup"/>, then zero the opacity of splats on the other side of
    /// <c>Split</c> (camera-space depth) from the kept half.
    /// </summary>
    static void DepthMaskKernel(Index1D i, ArrayView<float> packed, ArrayView<float> backup, DepthMaskParams p)
    {
        long o = (long)i.X * SplatFormat.Floats;
        for (int k = 0; k < SplatFormat.Floats; k++) backup[o + k] = packed[o + k];
        float dx = packed[o] - p.Px, dy = packed[o + 1] - p.Py, dz = packed[o + 2] - p.Pz;
        float tz = dx * p.Fx + dy * p.Fy + dz * p.Fz;
        bool near = tz < p.Split;
        if (p.Mode == 1)
        {
            float tx = dx * p.Rx + dy * p.Ry + dz * p.Rz;
            float ty = dx * p.Ux + dy * p.Uy + dz * p.Uz;
            near = !(tz > 0.2f && (XMath.Abs(tx / tz) > p.LimX || XMath.Abs(ty / tz) > p.LimY));   // "near" = on-axis
        }
        if (near != (p.KeepNear != 0)) packed[o + 9] = 0f;
    }

    static void RestoreKernel(Index1D i, ArrayView<float> backup, ArrayView<float> packed)
    {
        long o = (long)i.X * SplatFormat.Floats;
        for (int k = 0; k < SplatFormat.Floats; k++) packed[o + k] = backup[o + k];
    }

    /// <summary>
    /// Diagnostic (&amp;capturesubsets=1): at the capture pose, render the NEAR half and then the FAR half of the scene
    /// (split at the depth of <paramref name="splitPoint"/>) through BOTH renderers - trainer dump + viewer capture
    /// as view-&lt;kind&gt;near-&lt;i&gt; / view-&lt;kind&gt;far-&lt;i&gt; - so a trainer/viewer difference can be pinned to a subset
    /// of one scene instead of compared across scenes.
    /// </summary>
    async Task CaptureDepthSubsetsAsync(string kind, int index, CameraParams cam, string imageName, int quarterTurns,
        System.Numerics.Vector3 splitPoint)
    {
        var packed = _gpuRenderer.PackedSplatBuffer;
        int n = _gpuRenderer.SplatCount;
        if (packed == null || n <= 0) return;
        var accel = _gpuService.WebGPUAccelerator;
        float split = System.Numerics.Vector3.Dot(splitPoint - cam.Position, cam.Forward);
        using var backup = accel.Allocate1D<float>((long)n * SplatFormat.Floats);
        var mask = accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, DepthMaskParams>(DepthMaskKernel);
        var restore = accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RestoreKernel);
        var right = System.Numerics.Vector3.Normalize(System.Numerics.Vector3.Cross(cam.Forward, cam.Up));
        var up = System.Numerics.Vector3.Cross(right, cam.Forward);
        foreach (var (tag, keepNear, mode) in new[] { ("near", 1, 0), ("far", 0, 0), ("onaxis", 1, 1), ("offaxis", 0, 1) })
        {
            mask((Index1D)n, packed.View, backup.View, new DepthMaskParams
            {
                Px = cam.Position.X, Py = cam.Position.Y, Pz = cam.Position.Z,
                Fx = cam.Forward.X, Fy = cam.Forward.Y, Fz = cam.Forward.Z, Split = split, KeepNear = keepNear,
                Mode = mode, Rx = right.X, Ry = right.Y, Rz = right.Z, Ux = up.X, Uy = up.Y, Uz = up.Z,
                LimX = 1.3f * cam.Width / (2f * cam.FocalX), LimY = 1.3f * cam.Height / (2f * cam.FocalY),
            });
            accel.FlushPendingCommands();
            _gpuRenderer.RepackForDisplay(cam.Position);
            string key = $"{kind}{tag}-{index}";
            await StashTrainerRenderAsync($"view-{key}", cam);
            await ParkOnGroundTruthPoseAsync(key, cam);
            Console.WriteLine($"[Dataset] subset {key}: split at depth {split:F2}");
            Console.WriteLine($"[Dataset] READY-FOR-CAPTURE view-{key} {imageName} {cam.Width}x{cam.Height} turns={quarterTurns}");
            await Task.Delay(1800);
            restore((Index1D)n, backup.View, packed.View);
            accel.FlushPendingCommands();
            _gpuRenderer.RepackForDisplay(cam.Position);
        }
        await accel.SynchronizeAsync();
    }

    async Task StashTrainerRenderAsync(string key, CameraParams cam)
    {
        try
        {
            var packed = _gpuRenderer.PackedSplatBuffer;
            int n = _gpuRenderer.SplatCount;
            if (_trainer == null || packed == null || n <= 0) return;
            var (w, h) = _trainer.Size;
            var c = cam.ScaledTo(w, h);
            var box = await SplatBounds.ComputeAsync(_gpuService.WebGPUAccelerator, packed, n);
            if (box == null) return;
            var (near, far) = SplatBounds.DepthRangeFor(box.Value, c);
            // CPU transfer: one diagnostic frame per captured view. The viewer's SH degree, so a capped
            // A/B (&shdeg=) compares like with like.
            int trainerDegree = _trainer.ActiveShDegree;
            _trainer.ActiveShDegree = Math.Min(trainerDegree, _gpuRenderer.ShDegree);
            float[] rgb;
            try { rgb = await _trainer.RenderForwardAsync(packed, n, c, near, far); }
            finally { _trainer.ActiveShDegree = trainerDegree; }
            await StashRgbAsync(key, rgb, w, h);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Dataset] trainer render for {key} failed: {ex.Message}");
        }
    }

    /// <summary>
    /// <c>&amp;dumpheld=1</c>, at the final score: for every held-out view, the render and the training target that
    /// <c>EvaluateAsync</c> compared (same <paramref name="packed"/>, same camera), the score the trainer gives that pair, and a
    /// CPU PSNR of the two frames. 2026-10-14: Bathroom photo 30's dumped viewer render scored 16.62 dB against the photo
    /// where the run logged 13.92; these frames say which one is the scene, the camera or the target.
    /// </summary>
    async Task DumpHeldEvalFramesAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets, SplatBounds.Aabb box)
    {
        var (w, h) = _trainer!.Size;
        for (int i = 0; i < views.Count; i++)
        {
            if (views[i].UsedForSupervision) continue;
            var cam = views[i].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            // CPU transfer: one diagnostic render + target per held-out view, a harness flag only.
            var render = await _trainer.RenderForwardAsync(packed, n, cam, near, far, readback: true);
            var (psnr, _) = await _trainer.ScoreAgainstAsync(targets, i);   // scores the render just made
            var target = await _trainer.ReadTargetAsync();
            double se = 0;
            for (int k = 0; k < render.Length; k++) { double d = Math.Clamp(render[k], 0f, 1f) - target[k]; se += d * d; }
            double cpuPsnr = 10 * Math.Log10(1.0 / Math.Max(se / render.Length, 1e-12));
            string name = System.IO.Path.GetFileNameWithoutExtension(views[i].ImageName);
            Console.WriteLine($"[Dataset] HELD-EVAL view {i} {name}: trainer score {psnr:F2} dB, CPU PSNR of that render vs that target " +
                $"{cpuPsnr:F2} dB, trainer SH degree {_trainer.ActiveShDegree}, viewer SH degree {_gpuRenderer.ShDegree}");
            await StashRgbAsync($"held-{name}-evalrender", render, w, h);
            await Task.Delay(1500);   // the harness polls every 500 ms
            await StashRgbAsync($"held-{name}-target", target, w, h);
            await Task.Delay(1500);
        }
    }

    /// <summary>
    /// Hands a float RGB frame (w x h x 3, 0-1) to the harness as <c>TRAINER-RENDER key</c> (it saves the hidden canvas as
    /// <c>...__key.png</c>). Used for the trainer's renders and, with <c>&amp;dumpheld=1</c>, for the training TARGETS too.
    /// </summary>
    /// <summary>&amp;depthdump=K (harness): after training, every K-th supervised view's depth diagnostics (<see cref="DumpDepthDiagnosticsAsync"/>).</summary>
    public static int DepthDumpOption { get; set; }

    /// <summary>
    /// Every K-th supervised view after training: one 4-panel frame (depth-&lt;photo&gt;): the render; the photo's DAv3 map depth (log grey,
    /// the map free space uses, scaled); the rendered depth (log grey, holes - final T &gt; 0.5 - red); and render vs map: green within
    /// +-15%, blue behind the map, red in front of 0.85 x the map (what free space pushes out), black = no map or a hole. Logs per view
    /// the hole share, the map depth at holes vs elsewhere and the in-front share. 2026-12-08: Bigsur360's horizon went black with free
    /// space on and was fine off; a far cut at 10-30 x rig radius did nothing - these frames say what the maps claim there. CPU transfer:
    /// a diagnostic, a few frames a run.
    /// </summary>
    async Task DumpDepthDiagnosticsAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n, IReadOnlyList<TrainingView> views, SplatBounds.Aabb box)
    {
        var t = _multiViewService.LastDepthTargets;
        if (t == null || _trainer == null || DepthDumpOption <= 0) { Console.WriteLine("[DepthDump] no depth maps kept - nothing to dump"); return; }
        var (w, h) = _trainer.Size;
        _trainer.EnableDepthRender();
        var I = System.Globalization.CultureInfo.InvariantCulture;
        int k = 0;
        for (int i = 0; i < views.Count; i++)
        {
            if (!views[i].UsedForSupervision) continue;
            if (k++ % DepthDumpOption != 0) continue;
            if (!t.Views.TryGetValue(i, out var mv)) continue;
            var cam = views[i].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            var rgb = await _trainer.RenderForwardAsync(packed, n, cam, near, far, readback: true, depth: true);
            var invz = await _trainer.ReadRenderedInverseDepthAsync();
            var T = await _trainer.ReadFinalTransmittanceAsync();
            var map = await t.Maps.CopyToHostAsync<float>(mv.Offset, (long)mv.Width * mv.Height);
            var frame = new float[4 * w * h * 3];
            int W4 = 4 * w;
            static float LogGrey(float d, float lo, float hi) => d <= 0 ? 0f : Math.Clamp((MathF.Log(d) - lo) / MathF.Max(1e-6f, hi - lo), 0f, 1f);
            var mapAt = new float[w * h];
            var rend = new float[w * h];
            var allD = new List<float>();
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int mx = Math.Clamp((int)MathF.Round((x + 0.5f) * mv.Width / w - 0.5f), 0, mv.Width - 1);
                    int my = Math.Clamp((int)MathF.Round((y + 0.5f) * mv.Height / h - 0.5f), 0, mv.Height - 1);
                    float m = map[my * mv.Width + mx] * mv.Scale;
                    int p = y * w + x;
                    mapAt[p] = m;
                    float a = 1f - T[p];
                    rend[p] = invz[p] > 0f && a > 1e-3f ? a / invz[p] : 0f;
                    if (m > 0f) allD.Add(m);
                    if (rend[p] > 0f) allD.Add(rend[p]);
                }
            allD.Sort();
            float lo = allD.Count > 0 ? MathF.Log(allD[(int)(allD.Count * 0.01)]) : 0f, hi = allD.Count > 0 ? MathF.Log(allD[(int)(allD.Count * 0.99)]) : 1f;
            int holes = 0, holesMapped = 0, opaque = 0, inFront = 0, behind = 0, agree = 0;
            var holeD = new List<float>(); var solidD = new List<float>();
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int p = y * w + x;
                    void Put(int panel, float r, float g, float b) { int q = (y * W4 + panel * w + x) * 3; frame[q] = r; frame[q + 1] = g; frame[q + 2] = b; }
                    Put(0, rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]);
                    float gm = LogGrey(mapAt[p], lo, hi); Put(1, gm, gm, gm);
                    bool hole = T[p] > 0.5f;
                    float gr = LogGrey(rend[p], lo, hi);
                    if (hole) Put(2, 1f, 0f, 0f); else Put(2, gr, gr, gr);
                    if (hole) { holes++; if (mapAt[p] > 0f) { holesMapped++; holeD.Add(mapAt[p]); } continue; }
                    if (mapAt[p] <= 0f || rend[p] <= 0f) continue;
                    opaque++; solidD.Add(mapAt[p]);
                    float rr = rend[p] / mapAt[p];
                    if (rr < 0.85f) { inFront++; Put(3, 1f, 0.15f, 0.1f); }
                    else if (rr > 1.15f) { behind++; Put(3, 0.2f, 0.4f, 1f); }
                    else { agree++; Put(3, 0.2f, 0.85f, 0.3f); }
                }
            holeD.Sort(); solidD.Sort();
            static float Med(List<float> l) => l.Count == 0 ? float.NaN : l[l.Count / 2];
            string name = System.IO.Path.GetFileNameWithoutExtension(views[i].ImageName);
            Console.WriteLine(string.Format(I, "[DepthDump] {0}: holes {1:P1} of px ({2:P0} of them mapped, map depth median {3:G3}); opaque mapped px: render in front of 0.85 x map {4:P1}, " +
                "within 15% {5:P1}, behind {6:P1}; map depth median at opaque px {7:G3}, map p99 {8:G3}",
                name, holes / (double)(w * h), holes > 0 ? holesMapped / (double)holes : 0, Med(holeD), opaque > 0 ? inFront / (double)opaque : 0,
                opaque > 0 ? agree / (double)opaque : 0, opaque > 0 ? behind / (double)opaque : 0, Med(solidD), solidD.Count > 0 ? solidD[(int)(solidD.Count * 0.99)] : float.NaN));
            await StashRgbAsync($"depth-{name}", frame, W4, h);
            await Task.Delay(1500);   // the harness polls every 500 ms
        }
    }

    async Task StashRgbAsync(string key, float[] rgb, int w, int h)
    {
        try
        {
            var px = new byte[w * h * 4];
            for (int i = 0; i < w * h; i++)
            {
                px[i * 4 + 0] = (byte)MathF.Round(Math.Clamp(rgb[i * 3 + 0], 0f, 1f) * 255f);
                px[i * 4 + 1] = (byte)MathF.Round(Math.Clamp(rgb[i * 3 + 1], 0f, 1f) * 255f);
                px[i * 4 + 2] = (byte)MathF.Round(Math.Clamp(rgb[i * 3 + 2], 0f, 1f) * 255f);
                px[i * 4 + 3] = 255;
            }
            PutHarnessCanvas("trainerdump", px, w, h);
            Console.WriteLine($"[Dataset] TRAINER-RENDER {key} {w}x{h}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Dataset] trainer render for {key} failed: {ex.Message}");
        }
    }
}
