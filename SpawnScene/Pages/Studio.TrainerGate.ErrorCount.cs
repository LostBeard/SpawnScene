using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Multi-view error count gate (SplatTrainerGpu.ErrorCount, FastGS's densify signal) on a known answer. The target is the GPU's own
/// render with one rectangle moved by exactly 0.5 in every channel, so the error map must be 0.5 inside it and 0 everywhere else, and
/// the high-error mask must be exactly the rectangle. The count per splat must equal the CPU tile model's (SplatTileRasterizer's lists,
/// the forward pass's rules) count of the rectangle's pixels the splat blends into. Then the densify gate must zero the gradient sum of
/// exactly the splats under the bar and touch nothing else. Red checks: a target equal to the render (a flat map, no high-error pixel)
/// and a threshold above 1 must both give every splat 0.
/// </summary>
public partial class Studio
{
    async Task<bool> ErrorCountGateAsync(float[] packedDc, int n, CameraParams cam, float depthNear, float depthFar)
    {
        var accel = _gpuService.WebGPUAccelerator;
        using var trainer = new SplatTrainerGpu(_gpuService);
        trainer.Initialize();
        await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
        using var buf = accel.Allocate1D<float>(packedDc.Length);
        buf.CopyFromCPU(packedDc);
        await accel.SynchronizeAsync();

        int w = cam.Width, h = cam.Height;
        var render = await trainer.RenderForwardAsync(buf, n, cam, depthNear, depthFar, readback: true);
        int rx0 = w / 4, rx1 = w / 2 + w / 8, ry0 = h / 4, ry1 = h / 2 + h / 8;
        bool InRect(int x, int y) => x >= rx0 && x < rx1 && y >= ry0 && y < ry1;
        var target = new float[w * h * 3];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int c = 0; c < 3; c++)
                {
                    int i = (y * w + x) * 3 + c;
                    float r = Math.Clamp(render[i], 0f, 1f);
                    target[i] = InRect(x, y) ? (r < 0.5f ? r + 0.5f : r - 0.5f) : r;
                }

        async Task<uint[]> CountAsync(float[] tgt, float thresh)
        {
            trainer.SetTarget(tgt);
            trainer.ResetErrorCount(n);
            await trainer.AccumulateErrorCountAsync(buf, n, cam, depthNear, depthFar, thresh);
            return await trainer.ReadErrorCountAsync(n);
        }

        var gpu = await CountAsync(target, 0.1f);
        if (trainer.LastOverflowed) { Console.WriteLine("[TrainerGate] FAIL: error count: key overflow"); return false; }

        // The map: 0.5 in the rectangle, 0 outside, range [0, 0.5].
        var (map, lo, hi) = await trainer.ReadErrorMapAsync();
        double mapErr = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                mapErr = Math.Max(mapErr, Math.Abs(map[y * w + x] - (InRect(x, y) ? 0.5f : 0f)));
        if (mapErr > 1e-5 || Math.Abs(lo) > 1e-6 || Math.Abs(hi - 0.5f) > 1e-5)
        {
            Console.WriteLine($"[TrainerGate] FAIL: error map: max |map - expected| {mapErr:G3}, range [{lo:G6}, {hi:G6}] (expected [0, 0.5])");
            return false;
        }

        // The CPU oracle: the rectangle's pixels, each walking its tile's list with the forward pass's rules.
        var cpuSplats = ProjectForCpu(packedDc, n, cam);
        var bin = SplatTileRasterizer.Bin(cpuSplats, w, h);
        var cpu = new uint[n];
        for (int y = ry0; y < ry1; y++)
            for (int x = rx0; x < rx1; x++)
            {
                var (start, end) = bin.Ranges[(y / 16) * bin.TilesX + x / 16];
                float t = 1f;
                for (int k = start; k < end; k++)
                {
                    int si = bin.Values[k];
                    var s = cpuSplats[si];
                    float g = SplatRasterizer.Weight(in s, x + 0.5f, y + 0.5f);
                    if (g <= 0f) continue;
                    float alpha = MathF.Min(SplatRasterizer.MaxAlpha, s.Opacity * g);
                    if (alpha < SplatRasterizer.MinAlpha) continue;
                    float testT = t * (1f - alpha);
                    if (testT < SplatRasterizer.MinTransmittance) break;
                    cpu[si]++;
                    t = testT;
                }
            }
        long cpuTotal = cpu.Sum(c => (long)c), gpuTotal = gpu.Sum(c => (long)c), absDiff = 0;
        int counted = 0, differ = 0;
        for (int i = 0; i < n; i++)
        {
            if (cpu[i] > 0) counted++;
            long d = Math.Abs((long)gpu[i] - cpu[i]);
            absDiff += d;
            if (d > 0) differ++;
        }
        Console.WriteLine($"[TrainerGate] error count: GPU {gpuTotal:N0} vs CPU {cpuTotal:N0} pixel-contributions over {counted:N0} splats; " +
            $"{differ} splats differ, sum |diff| {absDiff} ({(cpuTotal > 0 ? absDiff / (double)cpuTotal : 0):P3})");
        // GPU and CPU differ only in float rounding at a 1/255 alpha or 1e-4 transmittance edge: allow 0.2% of the contributions.
        if (cpuTotal < 1000 || counted < 20 || absDiff > Math.Max(2, cpuTotal / 500))
        {
            Console.WriteLine("[TrainerGate] FAIL: error count disagrees with the CPU tile model (or the case counted too little to test)");
            return false;
        }
        // Outside the rectangle nothing may be counted: a splat the CPU never credits must read 0 on the GPU too (up to the edge slack).
        int strays = Enumerable.Range(0, n).Count(i => cpu[i] == 0 && gpu[i] > 1);
        if (strays > 0) { Console.WriteLine($"[TrainerGate] FAIL: error count credits {strays} splats with no high-error pixel"); return false; }

        // The densify gate: stats[2 i] = 1 for every splat; after gating at the bar, exactly the splats under it read 0.
        uint bar = (uint)Math.Max(2, cpu.Where(c => c > 0).OrderBy(c => c).ElementAt(counted / 2));
        var stats = new float[n * 2];
        for (int i = 0; i < n; i++) { stats[2 * i] = 1f; stats[2 * i + 1] = 7f; }
        trainer.DensifyStatsView.SubView(0, (long)n * 2).CopyFromCPU(stats);
        trainer.GateDensifyStatsByErrorCount(n, bar);
        await accel.SynchronizeAsync();
        var gated = await trainer.DensifyStatsView.SubView(0, (long)n * 2).CopyToHostAsync();
        int wrong = 0, kept = 0;
        for (int i = 0; i < n; i++)
        {
            float want = gpu[i] >= bar ? 1f : 0f;
            if (gated[2 * i] != want || gated[2 * i + 1] != 7f) wrong++;
            if (want > 0f) kept++;
        }
        Console.WriteLine($"[TrainerGate] densify gate at {bar} px: {kept:N0} of {n:N0} splats keep their gradient, {wrong} wrong");
        if (wrong > 0 || kept == 0 || kept == n) { Console.WriteLine("[TrainerGate] FAIL: densify gate"); return false; }

        // Red checks: a flat map (target = render) and a threshold above 1 leave nothing to count.
        var same = new float[w * h * 3];
        for (int i = 0; i < same.Length; i++) same[i] = Math.Clamp(render[i], 0f, 1f);
        long flat = (await CountAsync(same, 0.1f)).Sum(c => (long)c);
        long over = (await CountAsync(target, 1.01f)).Sum(c => (long)c);
        if (flat != 0 || over != 0)
        {
            Console.WriteLine($"[TrainerGate] FAIL: error count red checks: flat map counted {flat}, threshold 1.01 counted {over} (both must be 0)");
            return false;
        }
        Console.WriteLine("[TrainerGate] error count PASS (map exact, counts = CPU tile model, densify gate exact, red checks 0)");
        return true;
    }
}
