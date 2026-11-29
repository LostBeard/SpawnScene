using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Pixel mask gate (SplatTrainerGpu.PixelMask, &amp;pixelmask=1). With the LEFT half of the frame masked (weight 0), two targets that
/// differ ONLY in that half must give the same gradients (up to the order of the float atomics: ppm of each slot's peak), and the masked
/// gradients must be non-zero (the right half still supervises). Red check: the same two targets with no mask give very different
/// gradients - a mask pass that did nothing would pass the first test only if the targets agreed, and they do not.
/// </summary>
public partial class Studio
{
    async Task<bool> PixelMaskGateAsync(float[] packedDc, int n, CameraParams cam, float depthNear, float depthFar)
    {
        bool was = SplatTrainerGpu.PixelMask;
        try
        {
            SplatTrainerGpu.PixelMask = true;
            var accel = _gpuService.WebGPUAccelerator;
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            if (!trainer.PixelMaskActive) { Console.WriteLine("[TrainerGate] FAIL: pixel mask: the trainer did not build it"); return false; }
            using var buf = accel.Allocate1D<float>(packedDc.Length);

            int w = cam.Width, h = cam.Height;
            var rng = new Random(4242);
            var tA = new float[w * h * 3];
            for (int i = 0; i < tA.Length; i++) tA[i] = (float)rng.NextDouble();
            var tB = (float[])tA.Clone();
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w / 2; x++)
                    for (int c = 0; c < 3; c++) tB[(y * w + x) * 3 + c] = (float)rng.NextDouble();   // differs ONLY in the left half
            var maskW = new float[w * h];
            var ones = new float[w * h];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) { maskW[y * w + x] = x < w / 2 ? 0f : 1f; ones[y * w + x] = 1f; }
            var geo = new SplatTrainerGpu.GeometryStep(PositionLr: 0f, LogScaleLr: 0f, RotationLr: 0f, MinScale: 1e-7f, MaxScale: 1f);

            async Task<float[]> GradsAsync(float[] target, float[] weights)
            {
                buf.CopyFromCPU(packedDc);   // the same state for every call
                await accel.SynchronizeAsync();
                trainer.SetTarget(target);
                trainer.SetTargetWeights(weights);
                await trainer.TrainStepAsync(buf, n, cam, depthNear, depthFar, colourLr: 0f, opacityLr: 0f, geometry: geo);
                return await trainer.ReadGradientsAsync(n);
            }

            var mA = await GradsAsync(tA, maskW);
            var mB = await GradsAsync(tB, maskW);
            var uA = await GradsAsync(tA, ones);
            var uB = await GradsAsync(tB, ones);

            int g = SplatTrainerGpu.GradsPerSplat;
            var peak = new double[g];
            for (int i = 0; i < n; i++)
                for (int k = 0; k < g; k++) peak[k] = Math.Max(peak[k], Math.Max(Math.Abs(mA[i * g + k]), Math.Abs(uA[i * g + k])));
            (double Max, double Mean) Ppm(float[] a, float[] b)
            {
                double max = 0, sum = 0; int cnt = 0;
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < g; k++)
                    {
                        if (peak[k] <= 0) continue;
                        double ppm = Math.Abs(a[i * g + k] - b[i * g + k]) / peak[k] * 1e6;
                        max = Math.Max(max, ppm); sum += ppm; cnt++;
                    }
                return (max, cnt > 0 ? sum / cnt : 0);
            }
            var masked = Ppm(mA, mB);
            var unmasked = Ppm(uA, uB);
            double maskedMag = mA.Sum(v => (double)Math.Abs(v));
            Console.WriteLine($"[TrainerGate] pixel mask: targets differing only under the mask -> gradients differ by max {masked.Max:F2} / mean " +
                $"{masked.Mean:F3} ppm of slot peak (|grad| sum {maskedMag:G3}); with no mask the same pair differs by max {unmasked.Max:F0} / mean {unmasked.Mean:F1} ppm");
            if (!(masked.Max < 50.0) || maskedMag <= 0)
            {
                Console.WriteLine("[TrainerGate] FAIL: pixel mask: masked pixels still reach the gradients (or nothing is left to supervise)");
                return false;
            }
            if (!(unmasked.Mean > 1000.0))
            {
                Console.WriteLine("[TrainerGate] FAIL: pixel mask red check: without the mask the two targets should give different gradients");
                return false;
            }
            Console.WriteLine("[TrainerGate] pixel mask PASS");
            return true;
        }
        finally { SplatTrainerGpu.PixelMask = was; }
    }
}
