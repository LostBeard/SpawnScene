using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// View mask gate (ViewMask; Plans/operator-masking.md). A random 256 x 256 mask on view 1 must reach the masked unpack's weight as
/// alpha x (1 - ViewMask.Sample) at the trainer's resolution (the shader's bilinear vs the host oracle), and the WebGPU AddLogits kernel
/// must fold a logit plane as max(old, round(255 sigmoid)) into its own view only. Red checks: view 0 (no mask) keeps the plain alpha,
/// and the masked view's weights really differ from the alpha (a mask that never reached the shader would read as all-alpha).
/// </summary>
public partial class Studio
{
    async Task<bool> ViewMaskGateAsync(int n, CameraParams cam)
    {
        bool wasMask = SplatTrainerGpu.PixelMask;
        float wasDeg = SplatTrainerGpu.NadirMaskDeg;
        try
        {
            SplatTrainerGpu.PixelMask = true;
            SplatTrainerGpu.NadirMaskDeg = 0f;
            var accel = _gpuService.WebGPUAccelerator;
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            int w = cam.Width, h = cam.Height, px = w * h;

            var packed = new uint[2 * px];
            for (int i = 0; i < px; i++) { packed[i] = 0xFF406080u; packed[px + i] = 0xC0406080u; }   // view 0 alpha 255, view 1 alpha 192
            using var stack = accel.Allocate1D<uint>(packed.Length);
            stack.CopyFromCPU(packed);

            trainer.EnsureViewMasks(2);
            var rng = new Random(99);
            var m = new byte[ViewMask.PixelsPerView];
            rng.NextBytes(m);
            trainer.SetViewMaskBytes(1, m);

            trainer.SetTargetFrom(stack, 1);
            var got1 = await trainer.ReadPixelWeightsAsync();
            double worst = 0, moved = 0;
            float alpha1 = 192f / 255f;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float want = alpha1 * (1f - ViewMask.Sample(m, x, y, w, h));
                    worst = Math.Max(worst, Math.Abs(got1[y * w + x] - want));
                    moved = Math.Max(moved, Math.Abs(got1[y * w + x] - alpha1));
                }
            trainer.SetTargetFrom(stack, 0);
            var got0 = await trainer.ReadPixelWeightsAsync();
            int notOne = got0.Count(v => v != 1f);

            // The WebGPU fold kernel: two logit planes into view 0, max of probabilities; view 1 must keep its bytes.
            float[] L() => Enumerable.Range(0, ViewMask.PixelsPerView).Select(_ => (float)(rng.NextDouble() * 16 - 8)).ToArray();
            var l1 = L(); var l2 = L();
            using var g1 = accel.Allocate1D(l1);
            using var g2 = accel.Allocate1D(l2);
            trainer.AddViewMaskLogits(0, g1.View);
            trainer.AddViewMaskLogits(0, g2.View);
            var b0 = await trainer.ReadViewMaskAsync(0);
            var b1 = await trainer.ReadViewMaskAsync(1);
            int foldBad = 0;
            for (int i = 0; i < b0.Length; i++)
                if (Math.Abs(b0[i] - Math.Max(ViewMask.ToByte(l1[i]), ViewMask.ToByte(l2[i]))) > 1) foldBad++;
            bool view1Kept = b1.SequenceEqual(m);

            Console.WriteLine($"[TrainerGate] view mask: GPU weight vs alpha x (1 - ViewMask.Sample) max |diff| {worst:G3} (mask moves it up to {moved:F3}); " +
                $"unmasked view: {notOne} of {px} weights differ from the alpha (want 0); fold kernel: {foldBad} of {b0.Length} bytes off by > 1, other view kept: {view1Kept}");
            if (!(worst < 1e-4)) { Console.WriteLine("[TrainerGate] FAIL: view mask: the shader's sampling differs from ViewMask.Sample"); return false; }
            if (!(moved > 0.5)) { Console.WriteLine("[TrainerGate] FAIL: view mask red check: the mask did not change the weights"); return false; }
            if (notOne != 0) { Console.WriteLine("[TrainerGate] FAIL: view mask red check: a view with no mask lost weight"); return false; }
            if (foldBad != 0 || !view1Kept) { Console.WriteLine("[TrainerGate] FAIL: view mask: the logit fold kernel is wrong"); return false; }
            Console.WriteLine("[TrainerGate] view mask PASS");
            return true;
        }
        finally { SplatTrainerGpu.PixelMask = wasMask; SplatTrainerGpu.NadirMaskDeg = wasDeg; }
    }
}
