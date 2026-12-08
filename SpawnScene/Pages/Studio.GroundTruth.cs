using System.Runtime.InteropServices;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Scoring against GROUND-TRUTH depth (datasets made by tools/hypersim_to_dataset.py, manifest.groundTruthDepth). TJ 2026-12-08: real
/// captures never say what is really in the room, so floaters were judged by eye; a synthetic scene's depth is the truth at every
/// pixel. At every held-out view: the render, its depth ((1 - T) / sum(T a / z), the alpha-weighted mean) and its final
/// transmittance T against the true planar depth z:
/// <list type="bullet">
/// <item>hole: T &gt; 0.5 where the truth has a surface</item>
/// <item>in front: rendered depth &lt; 0.9 z - something (a floater, or the surface itself) sits nearer than the real surface</item>
/// <item>behind: &gt; 1.1 z - the render sees past the real surface</item>
/// <item>within 10%: the surface is where it really is</item>
/// <item>see-through: T &gt; 0.05 at a real (opaque) surface - light leaks through what should be solid</item>
/// </list>
/// (Held-out PSNR is the trainer's own "trainer HELD OUT" line.) Held-out views come from &amp;llffhold or, away from the training photos,
/// &amp;holdname (a whole camera path). CPU transfer: a diagnostic, one depth map and one render per held-out view.
/// </summary>
public partial class Studio
{
    async Task ScoreAgainstGroundTruthAsync(string datasetName, GaussianScene scene)
    {
        var manifest = await _importService.TryLoadManifestAsync(datasetName);
        if (manifest?.GroundTruthDepth is not { } gt) return;
        var packed = _gpuRenderer.PackedSplatBuffer;
        int n = _gpuRenderer.SplatCount;
        if (_trainer == null || packed == null || n <= 0) { Console.WriteLine("[GT] no trainer / scene - not scored"); return; }
        var box = await SplatBounds.ComputeAsync(_gpuService.WebGPUAccelerator, packed, n);
        if (box == null) return;
        var (w, h) = _trainer.Size;
        int gw = manifest.Width, gh = manifest.Height;
        // The scene's units: the dataset's own (poses.par) when trained on them, else our SfM's - then the pose-vs-GT similarity
        // scale (ground truth = scale x ours) converts the rendered depth (2026-12-08: the dataset path runs our SfM by default).
        bool ownPoses = string.Equals(_multiViewService.LastPoseSource, "colmap", StringComparison.Ordinal);
        // Measure the scale on the cameras this scene was TRAINED with (not the BA-stage set): ground truth = scale x ours.
        float scale = ownPoses ? 1f : float.NaN;
        if (!ownPoses && !string.IsNullOrEmpty(manifest.Poses))
        {
            try
            {
                var text = await _http.GetStringAsync($"datasets/{datasetName}/{manifest.Poses}");
                var byName = WorldSpaceGeometry.ParseMiddleburyParams(text, manifest.Width, manifest.Height)
                    .ToDictionary(e => e.filename, e => e.camera, StringComparer.OrdinalIgnoreCase);
                var est = new List<CameraParams?>(); var gtc = new List<CameraParams?>();
                foreach (var v in scene.TrainingViews)
                    if (byName.TryGetValue(System.IO.Path.GetFileName(v.ImageName), out var g)) { est.Add(v.Camera); gtc.Add(g); }
                if (WorldSpaceGeometry.TryMeasureCameraSetAccuracy(est.ToArray(), gtc.ToArray(), out var acc, out _, out _))
                {
                    scale = acc.Scale;
                    Console.WriteLine($"[GT] scene cameras vs poses.par: {acc.Compared} cams, scale {acc.Scale:G5} (BA-stage pose-vs-GT said {LastPoseVsGtScale:G5}), " +
                        $"position RMS {(acc.Spread > 0 ? acc.PositionRms / acc.Spread : float.NaN):P2} of spread, forward median {acc.MedianForwardDeg:F2} deg");
                }
            }
            catch (Exception ex) { Console.WriteLine($"[GT] could not align the scene's cameras to poses.par: {ex.Message}"); }
        }
        if (!(scale > 0f)) { Console.WriteLine("[GT] our SfM's scene with no pose-vs-GT alignment - depth cannot be compared; not scored"); return; }
        Console.WriteLine(ownPoses ? "[GT] scene trained on the dataset's poses (units = meters)"
            : $"[GT] scene from our SfM ({_multiViewService.LastPoseSource}): rendered depth x {scale:G5} (pose-vs-GT similarity scale) to meters; "
              + "held-out views render at OUR pose for that photo, so its pose error is part of the score");
        _trainer.EnableDepthRender();
        var I = System.Globalization.CultureInfo.InvariantCulture;
        // Held out (every one, frames stashed) and a sample of SUPERVISED views: a factor that shows on views the trainer fitted
        // directly is in the readout or the scale, not the reconstruction (2026-12-08: hy3D read a uniform ~1.3x "behind").
        var held = scene.TrainingViews.Where(v => !v.UsedForSupervision).ToList();
        var sup = scene.TrainingViews.Where(v => v.UsedForSupervision).Where((v, k) => k % 10 == 0).ToList();
        int stashed = 0;
        foreach (var (label, set, stash) in new[] { ("HELD OUT", held, true), ("SUPERVISED (every 10th)", sup, false) })
        {
        long tPx = 0, tHole = 0, tFront = 0, tBehind = 0, tGood = 0, tSee = 0;
        var relAll = new List<float>();
        var ratioAll = new List<float>();
        int views = 0;
        foreach (var tv in set)
        {
            string stem = System.IO.Path.GetFileNameWithoutExtension(tv.ImageName);
            float[] z;
            try
            {
                var bytes = await _http.GetByteArrayAsync($"datasets/{datasetName}/{gt.Dir}/{stem}{gt.Ext}");
                var halves = MemoryMarshal.Cast<byte, Half>(bytes);
                if (halves.Length != gw * gh) { Console.WriteLine($"[GT] {stem}: depth has {halves.Length} values, expected {gw * gh}"); continue; }
                z = new float[halves.Length];
                for (int i = 0; i < z.Length; i++) z[i] = (float)halves[i];
            }
            catch (Exception ex) { Console.WriteLine($"[GT] {stem}: no ground-truth depth ({ex.Message})"); continue; }

            var cam = tv.Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box.Value, cam);
            var rgb = await _trainer.RenderForwardAsync(packed, n, cam, near, far, readback: true, depth: true);
            var invz = await _trainer.ReadRenderedInverseDepthAsync();
            var T = await _trainer.ReadFinalTransmittanceAsync();

            long px = 0, hole = 0, front = 0, behind = 0, good = 0, see = 0;
            var rel = new List<float>();
            var cls = new byte[w * h];   // 0 none, 1 good, 2 front, 3 behind, 4 hole
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int p = y * w + x;
                    int gx = Math.Min(gw - 1, (int)((x + 0.5f) * gw / w)), gy = Math.Min(gh - 1, (int)((y + 0.5f) * gh / h));
                    float zt = z[gy * gw + gx];
                    if (!(zt > 0f)) continue;
                    px++;
                    if (T[p] > 0.05f) see++;
                    if (T[p] > 0.5f) { hole++; cls[p] = 4; continue; }
                    float a = 1f - T[p];
                    float zr = invz[p] > 0f ? a / invz[p] * scale : 0f;
                    if (!(zr > 0f)) { hole++; cls[p] = 4; continue; }
                    float r = zr / zt;
                    rel.Add(MathF.Abs(r - 1f));
                    if ((p & 15) == 0) ratioAll.Add(r);
                    if (r < 0.9f) { front++; cls[p] = 2; }
                    else if (r > 1.1f) { behind++; cls[p] = 3; }
                    else { good++; cls[p] = 1; }
                }
            if (px == 0) continue;
            rel.Sort();
            Console.WriteLine(string.Format(I, "[GT] {0}: depth within 10% {1:P1}, in front {2:P1}, behind {3:P1}, holes {4:P1}; " +
                "see-through (T > 0.05) {5:P1}; |depth error| median {6:P1}", stem, good / (double)px, front / (double)px,
                behind / (double)px, hole / (double)px, see / (double)px, rel.Count > 0 ? rel[rel.Count / 2] : float.NaN));
            tPx += px; tHole += hole; tFront += front; tBehind += behind; tGood += good; tSee += see;
            relAll.AddRange(rel);
            views++;

            // A few frames to look at: render | true depth | rendered depth | class (green within 10%, red in front, blue behind, white hole).
            if (stash && stashed < 4)
            {
                stashed++;
                var lz = new List<float>();
                for (int i = 0; i < z.Length; i += 7) if (z[i] > 0) lz.Add(MathF.Log(z[i]));
                lz.Sort();
                float lo = lz.Count > 0 ? lz[lz.Count / 100] : 0f, hi = lz.Count > 0 ? lz[lz.Count * 99 / 100] : 1f;
                float G(float d) => d > 0 ? Math.Clamp((MathF.Log(d) - lo) / MathF.Max(1e-6f, hi - lo), 0f, 1f) : 0f;
                var frame = new float[4 * w * h * 3];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        int p = y * w + x;
                        void Put(int panel, float r, float g, float b) { int q = (y * 4 * w + panel * w + x) * 3; frame[q] = r; frame[q + 1] = g; frame[q + 2] = b; }
                        Put(0, rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]);
                        int gx = Math.Min(gw - 1, (int)((x + 0.5f) * gw / w)), gy = Math.Min(gh - 1, (int)((y + 0.5f) * gh / h));
                        float gt1 = G(z[gy * gw + gx]); Put(1, gt1, gt1, gt1);
                        float a = 1f - T[p];
                        float rr = T[p] <= 0.5f && invz[p] > 0f ? G(a / invz[p] * scale) : 0f; Put(2, rr, rr, rr);
                        switch (cls[p])
                        {
                            case 1: Put(3, 0.2f, 0.85f, 0.3f); break;
                            case 2: Put(3, 1f, 0.15f, 0.1f); break;
                            case 3: Put(3, 0.2f, 0.4f, 1f); break;
                            case 4: Put(3, 1f, 1f, 1f); break;
                        }
                    }
                await StashRgbAsync($"gt-{stem}", frame, 4 * w, h);
                await Task.Delay(1500);   // the harness polls every 500 ms
            }
        }
        if (tPx == 0) { Console.WriteLine($"[GT] {label}: no view had ground-truth depth - nothing scored"); continue; }
        relAll.Sort(); ratioAll.Sort();
        Console.WriteLine(string.Format(I, "[GT] {0} {1} views: depth within 10% {2:P1}, in front {3:P1}, behind {4:P1}, holes {5:P1}; " +
            "see-through {6:P1}; |depth error| median {7:P1}; rendered / true depth p10 {8:F3} p50 {9:F3} p90 {10:F3}", label, views, tGood / (double)tPx,
            tFront / (double)tPx, tBehind / (double)tPx, tHole / (double)tPx, tSee / (double)tPx, relAll.Count > 0 ? relAll[relAll.Count / 2] : float.NaN,
            ratioAll.Count > 0 ? ratioAll[ratioAll.Count / 10] : float.NaN, ratioAll.Count > 0 ? ratioAll[ratioAll.Count / 2] : float.NaN,
            ratioAll.Count > 0 ? ratioAll[ratioAll.Count * 9 / 10] : float.NaN));
        }
    }
}
