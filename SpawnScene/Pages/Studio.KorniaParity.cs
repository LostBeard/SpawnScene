using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// <c>autotest=kornia-parity</c>: the learned matcher's two graphs (RaCo-ALIKED extractor k1024, LightGlue matcher k1024, from
/// the hub as the app loads them) on WebGPU against onnxruntime's outputs for the same input - the browser twin of
/// SpawnScene.Tests' KorniaRacoLightGlueParityTests, which runs on the CPU accelerator. Same reference files and the same
/// pass bars, so a WebGPU-only numeric fault in SpawnDev.ILGPU.ML shows here and not there (2026-11-27: on ML 5.8.38-local.1
/// hamamni-baths placed 55 of 59 photos vs 57 on 5.3.4, and the CPU test alone could not say whether WebGPU drifts).
/// Harness-only files under test/kornia/ (not part of the app; copied into the publish): images_2x3x416x640.f32 (from
/// _scratch/lg/ref) and k1024_{kp,nkp,desc}.f32, k1024_matches0.i32, k1024_mscores0.f32 (from _scratch/kornia/ref).
/// </summary>
public partial class Studio
{
    async Task RunKorniaParityAsync()
    {
        const int K = 1024;
        try
        {
            if (!_gpuService.IsInitialized) await _gpuService.InitializeAsync();
            var a = _gpuService.WebGPUAccelerator;

            // CPU transfer: the test's fixed input and onnxruntime's outputs (harness files, ~8 MB).
            static float[] Floats(byte[] b) { var f = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, f, 0, b.Length); return f; }
            static int[] Ints(byte[] b) { var f = new int[b.Length / 4]; Buffer.BlockCopy(b, 0, f, 0, b.Length); return f; }
            var images = Floats(await _http.GetByteArrayAsync("test/kornia/images_2x3x416x640.f32"));
            var refKp = Floats(await _http.GetByteArrayAsync($"test/kornia/k{K}_kp.f32"));
            var refNkp = Floats(await _http.GetByteArrayAsync($"test/kornia/k{K}_nkp.f32"));
            var refDesc = Floats(await _http.GetByteArrayAsync($"test/kornia/k{K}_desc.f32"));
            var refM = Ints(await _http.GetByteArrayAsync($"test/kornia/k{K}_matches0.i32"));
            var refS = Floats(await _http.GetByteArrayAsync($"test/kornia/k{K}_mscores0.f32"));

            async Task<float[]> Read(Tensor t, int n)
            {
                using var host = a.Allocate1D<float>(n);
                await host.View.CopyFromAsync(t.Data.SubView(0, n));
                return await host.View.CopyToHostAsync();
            }

            bool pass = true;

            // ── Extractor ──
            float[] kp, nkp, desc;
            {
                await using var stream = await _modelSource.OpenAsync(LearnedFeatureMatcher.ExtractorRepo, $"raco_aliked_extractor_k{K}.onnx");
                using var session = await InferenceSession.CreateFromStreamAsync(a, stream,
                    inputShapes: new Dictionary<string, int[]> { ["images"] = new[] { 2, 3, 416, 640 } });
                using var inBuf = a.Allocate1D(images);
                var t0 = DateTime.UtcNow;
                var outs = await session.RunAsync(new Dictionary<string, Tensor> { ["images"] = new Tensor(inBuf.View, new[] { 2, 3, 416, 640 }) });
                await a.SynchronizeAsync();
                double ms = (DateTime.UtcNow - t0).TotalMilliseconds;
                kp = await Read(outs["keypoints"], 2 * K * 2);
                nkp = await Read(outs["normalized_keypoints"], 2 * K * 2);
                desc = await Read(outs["descriptors"], 2 * K * 128);

                // By POSITION, as the CPU test: top-K ties at the selection boundary are not ordered by ONNX.
                int matched = 0; double posMax = 0, nkpMax = 0, descMax = 0;
                for (int b = 0; b < 2; b++)
                    for (int i = 0; i < K; i++)
                    {
                        float x = kp[(b * K + i) * 2], y = kp[(b * K + i) * 2 + 1];
                        int best = -1; double bestD = double.MaxValue;
                        for (int j = 0; j < K; j++)
                        {
                            double d = Math.Max(Math.Abs(refKp[(b * K + j) * 2] - x), Math.Abs(refKp[(b * K + j) * 2 + 1] - y));
                            if (d < bestD) { bestD = d; best = j; }
                        }
                        if (bestD > 0.01) continue;
                        matched++;
                        posMax = Math.Max(posMax, bestD);
                        for (int c = 0; c < 2; c++)
                            nkpMax = Math.Max(nkpMax, Math.Abs(nkp[(b * K + i) * 2 + c] - refNkp[(b * K + best) * 2 + c]));
                        for (int c = 0; c < 128; c++)
                            descMax = Math.Max(descMax, Math.Abs(desc[(b * K + i) * 128 + c] - refDesc[(b * K + best) * 128 + c]));
                    }
                bool ok = matched >= 2 * K * 98 / 100 && posMax < 1e-3 && nkpMax < 1e-5 && descMax < 1e-4;
                pass &= ok;
                Console.WriteLine($"[Kornia] extractor k{K} WebGPU vs onnxruntime: keypoints coinciding {matched} / {2 * K} (max {posMax:G3} px); " +
                    $"normalized max |diff| {nkpMax:G3}; descriptors max |diff| {descMax:G3}; run {ms:F0} ms -> {(ok ? "OK" : "DIFFERS")}");
            }

            // ── Matcher, on onnxruntime's own extractor output (so it is judged alone) ──
            {
                await using var stream = await _modelSource.OpenAsync(LearnedFeatureMatcher.MatcherRepo, $"lightglue_matcher_k{K}.onnx");
                using var session = await InferenceSession.CreateFromStreamAsync(a, stream, inputShapes: new Dictionary<string, int[]>
                {
                    ["normalized_keypoints"] = new[] { 2, 1, K, 2 },
                    ["descriptors"] = new[] { 2, 1, K, 128 },
                });
                using var kB = a.Allocate1D(refNkp);
                using var dB = a.Allocate1D(refDesc);
                var t0 = DateTime.UtcNow;
                var outs = await session.RunAsync(new Dictionary<string, Tensor>
                {
                    ["normalized_keypoints"] = new Tensor(kB.View, new[] { 2, 1, K, 2 }),
                    ["descriptors"] = new Tensor(dB.View, new[] { 2, 1, K, 128 }),
                });
                await a.SynchronizeAsync();
                double ms = (DateTime.UtcNow - t0).TotalMilliseconds;
                var mv = await Read(outs["matches0"], K);
                var sv = await Read(outs["mscores0"], K);
                int diff = 0, ours = 0, theirs = 0; double sMax = 0;
                for (int i = 0; i < K; i++)
                {
                    if (mv[i] >= 0) ours++;
                    if (refM[i] >= 0) theirs++;
                    if ((int)mv[i] != refM[i]) diff++;
                    sMax = Math.Max(sMax, Math.Abs(sv[i] - refS[i]));
                }
                bool ok = diff == 0 && sMax < 1e-4;
                pass &= ok;
                Console.WriteLine($"[Kornia] matcher k{K} WebGPU vs onnxruntime: matched ours {ours}, onnxruntime {theirs}; differing matches0 {diff}; " +
                    $"mscores0 max |diff| {sMax:G3}; run {ms:F0} ms -> {(ok ? "OK" : "DIFFERS")}");
            }

            Console.WriteLine(pass ? "[Dataset] DONE" : "[Dataset] FAIL: WebGPU output differs from onnxruntime");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Dataset] FAIL: kornia parity threw {ex.GetType().Name}: {ex.Message}");
            Console.WriteLine(ex.StackTrace?.Split('\n').Take(8).Aggregate("", (s, l) => s + " | " + l.Trim()));
        }
    }
}
