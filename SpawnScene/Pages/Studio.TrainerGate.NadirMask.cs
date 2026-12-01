using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Nadir mask gate (SplatTrainerGpu.NadirMaskDeg, &amp;nadirmask=D). The masked unpack's per-pixel weight on the GPU must match the host
/// oracle (NadirMask.Weight) for a straight-down view and a view pitched 50 degrees down, and must multiply the target's own alpha
/// (view 1 is stored with alpha 128). Red checks: the down view's cap must actually mask pixels, and with the cap off (D = 0) the
/// same unpack must give the plain alpha weight everywhere - a cap that never reached the shader would fail the first comparison.
/// </summary>
public partial class Studio
{
    async Task<bool> NadirMaskGateAsync(int n, CameraParams cam)
    {
        bool wasMask = SplatTrainerGpu.PixelMask;
        float wasDeg = SplatTrainerGpu.NadirMaskDeg;
        try
        {
            const float cap = 30f;
            SplatTrainerGpu.PixelMask = false;   // the cap alone must build the masked unpack
            SplatTrainerGpu.NadirMaskDeg = cap;
            var accel = _gpuService.WebGPUAccelerator;
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            if (!trainer.PixelMaskActive) { Console.WriteLine("[TrainerGate] FAIL: nadir mask: &nadirmask did not build the masked unpack"); return false; }

            int w = cam.Width, h = cam.Height, px = w * h;
            var packed = new uint[2 * px];
            for (int i = 0; i < px; i++) { packed[i] = 0xFF406080u; packed[px + i] = 0x80406080u; }   // view 0 alpha 255, view 1 alpha 128
            using var stack = accel.Allocate1D<uint>(packed.Length);
            stack.CopyFromCPU(packed);

            CameraParams Rig(double pitch) { var c = cam.ScaledTo(w, h); c.RigViewFromPano = EquirectProjection.ViewRotation(0, pitch); return c; }
            var mats = new[] { NadirMask.PanoFromPixel(Rig(-90))!, NadirMask.PanoFromPixel(Rig(-50))! };
            trainer.SetViewPanoMatrices(mats);
            var (lo, hi) = NadirMask.Cosines(cap);

            double worst = 0; int maskedDown = 0, maskedPitched = 0;
            for (int view = 0; view < 2; view++)
            {
                trainer.SetTargetFrom(stack, view);
                var got = await trainer.ReadPixelWeightsAsync();
                float alpha = view == 0 ? 1f : 128f / 255f;
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        float want = alpha * NadirMask.Weight(mats[view], x, y, lo, hi);
                        worst = Math.Max(worst, Math.Abs(got[y * w + x] - want));
                        if (got[y * w + x] < 0.5f * alpha) { if (view == 0) maskedDown++; else maskedPitched++; }
                    }
            }
            Console.WriteLine($"[TrainerGate] nadir mask: GPU weight vs host oracle max |diff| {worst:G3}; masked pixels: down view {maskedDown} of {px}, " +
                $"pitched -50 view {maskedPitched} of {px} (cap {cap} deg, view 1 x alpha 128)");
            if (!(worst < 1e-4))
            {
                Console.WriteLine("[TrainerGate] FAIL: nadir mask: the shader's weight differs from NadirMask.Weight");
                return false;
            }
            if (maskedDown == 0)
            {
                Console.WriteLine("[TrainerGate] FAIL: nadir mask red check: a straight-down view masked nothing");
                return false;
            }

            // Red check: the cap off, the same unpack gives the plain alpha weight.
            SplatTrainerGpu.NadirMaskDeg = 0f;
            trainer.SetTargetFrom(stack, 0);
            var off = await trainer.ReadPixelWeightsAsync();
            int notOne = off.Count(v => v != 1f);
            Console.WriteLine($"[TrainerGate] nadir mask off: {notOne} of {px} weights differ from the plain alpha (want 0)");
            if (notOne != 0)
            {
                Console.WriteLine("[TrainerGate] FAIL: nadir mask red check: with the cap off the weights are not the alpha");
                return false;
            }
            Console.WriteLine("[TrainerGate] nadir mask PASS");
            return true;
        }
        finally { SplatTrainerGpu.PixelMask = wasMask; SplatTrainerGpu.NadirMaskDeg = wasDeg; }
    }
}
