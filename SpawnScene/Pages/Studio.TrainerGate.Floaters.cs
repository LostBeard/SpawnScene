using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Numerics;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Floater census gate (SplatTrainerGpu.Floaters) on a scene with a known answer: an opaque wall filling the frame, an
/// opaque box in front of part of it, and one faint splat hanging in front of the wall. The wall is the surface
/// everywhere it is seen (front share 0), the faint splat is in front of it at every pixel it touches (share 1), the box
/// is the surface at its core and in front only at its soft rim (share 0.4995, analytic). The carve must remove the
/// faint splat and nothing else. A thin splat alone in a hole in the wall (no pixel of it turns opaque, so there is no
/// surface there) must read 0 - and survive the carve. Red check, in the same run: at a 0.8 margin (in front = closer than a fifth of the
/// surface depth) the faint splat at a third of it no longer counts, so the same assertion must FAIL.
/// <para>
/// Photo depth (2026-10-13): an OPAQUE floater hangs in front of the wall too. Against the render's own surface it reads
/// ~0.5 like the box (it IS the surface at its core) and a 0.9 carve keeps it - TJ's floaters. Against a depth map that
/// holds the wall and the box (what the photo saw), it must read ~1 while wall, box and the thin splat stay ~0; the
/// agreement bins must put the wall's pixels at 0.95-1.05. Red check: the same census with the map's scale 0 (no map)
/// must give the opaque floater back its ~0.5.
/// </para>
/// <para>
/// Free space (SplatTrainerGpu.FreeSpace) on the same scene and map, colour target = the scene's own render (the colour
/// terms sit at their minimum): the opacity gradient of each floater must match central finite differences of the loss
/// as the census measures it (its front weight summed per pixel is 1 - T_f), be positive (opacity goes down), and wall,
/// box and thin splat must get none of it. Red check: at a 0.8 margin both floaters are behind the threshold and their
/// gradient must vanish. It trains: opacity alone moving, the opaque floater fades and the wall stays.
/// </para>
/// </summary>
public partial class Studio
{
    async Task<bool> FreeSpaceGateAsync(CameraParams cam, float[] packed, int n, MemoryBuffer1D<float, Stride1D.Dense> mapBuf,
        int wallCount, int box, int floater, int opaqueFloater, int thin)
    {
        var accel = _gpuService.WebGPUAccelerator;
        bool was = SplatTrainerGpu.FreeSpace;
        SplatTrainerGpu.FreeSpace = true;
        using var trainer = new SplatTrainerGpu(_gpuService);
        try { trainer.Initialize(); }
        finally { SplatTrainerGpu.FreeSpace = was; }
        await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
        using var buf = accel.Allocate1D<float>(packed.Length);
        buf.CopyFromCPU(packed);
        await accel.SynchronizeAsync();
        trainer.SeedLogits(buf, n);
        trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
        trainer.FreeSpaceRadius = 1;
        trainer.FreeSpaceMargin = 0.15f;
        trainer.FreeSpaceWeight = 0f;
        var frozen = new SplatTrainerGpu.GeometryStep(0f, 0f, 0f, 1e-9f, 1e9f);
        const float lambda = 1f;
        int pixels = cam.Width * cam.Height, F = SplatFormat.Floats, op = SplatFormat.OffOpacity;
        try
        {
            // Warm-up (the first step rewrites the rows from the trainer's own buffers), then the scene's own render as target.
            await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
            var img = await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true);
            trainer.SetTarget(img);

            async Task<float[]> OpacityGradsAsync(float margin)
            {
                trainer.FreeSpaceMargin = margin;
                trainer.FreeSpaceWeight = lambda;
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                trainer.FreeSpaceWeight = 0f;
                var gr = await trainer.ReadGradientsAsync(n);
                var o = new float[n];
                for (int i = 0; i < n; i++) o[i] = gr[i * SplatTrainerGpu.GradsPerSplat + 3];
                return o;
            }
            // The loss as the census measures it: lambda x mean over pixels of the weight in front of the photo's depth.
            async Task<double> LossAsync()
            {
                trainer.ResetFloaterCensus(n);
                await trainer.AccumulateFloaterCensusAsync(buf, n, cam, 0.5f, 20f, 0.15f,
                    new SplatTrainerGpu.CensusDepth(mapBuf, 0, cam.Width, cam.Height, 1f, 1));
                var t = await trainer.ReadFloaterTotalsAsync(n);
                double front = 0;
                for (int i = 0; i < n; i++) front += t[2 * i + 1];
                return lambda * front / pixels;
            }

            var g = await OpacityGradsAsync(0.15f);
            var rows = await buf.CopyToHostAsync<float>(0, packed.Length);
            var fd = new Dictionary<int, double>();
            foreach (int i in new[] { floater, opaqueFloater })
            {
                float o0 = rows[i * F + op], eps = 0.004f;
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 + eps });
                double lp = await LossAsync();
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 - eps });
                double lm = await LossAsync();
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 });
                fd[i] = (lp - lm) / (2 * eps);
            }
            await accel.SynchronizeAsync();
            float others = 0f;
            for (int i = 0; i < wallCount; i++) others = MathF.Max(others, MathF.Abs(g[i]));
            others = MathF.Max(others, MathF.Max(MathF.Abs(g[box]), MathF.Abs(g[thin])));
            float gMax = MathF.Max(g[floater], g[opaqueFloater]);
            bool close(int i) => g[i] > 0f && Math.Abs(g[i] - fd[i]) <= 0.25 * Math.Max(Math.Abs(g[i]), Math.Abs(fd[i]));
            Console.WriteLine($"[TrainerGate] free space dL/d(opacity), analytic vs finite difference of the census: faint floater " +
                $"{g[floater]:G4}/{fd[floater]:G4}, opaque floater {g[opaqueFloater]:G4}/{fd[opaqueFloater]:G4}; wall/box/thin max |g| {others:G3}");
            if (!close(floater) || !close(opaqueFloater) || !(others < 0.02f * gMax))
            {
                Console.WriteLine("[TrainerGate] FAIL: free space gradient");
                return false;
            }

            // Red check: both floaters behind the threshold (0.2 x the wall's depth = 1.2, nearer than either).
            var red = await OpacityGradsAsync(0.8f);
            Console.WriteLine($"[TrainerGate] free space red check at a 0.8 margin: faint {red[floater]:G3}, opaque {red[opaqueFloater]:G3}");
            if (MathF.Abs(red[floater]) > 0.02f * gMax || MathF.Abs(red[opaqueFloater]) > 0.02f * gMax)
            {
                Console.WriteLine("[TrainerGate] FAIL: free space red check - floaters behind the threshold still pushed");
                return false;
            }

            // Far cut (&freespacefar): past every surface's depth it changes nothing; below every surface it removes the push.
            trainer.FreeSpaceFarDepth = 1e6f;
            var farOff = await OpacityGradsAsync(0.15f);
            trainer.FreeSpaceFarDepth = 1e-3f;
            var farAll = await OpacityGradsAsync(0.15f);
            trainer.FreeSpaceFarDepth = 0f;
            Console.WriteLine($"[TrainerGate] free space far cut: beyond every surface faint {farOff[floater]:G4} opaque {farOff[opaqueFloater]:G4} " +
                $"(uncut {g[floater]:G4} / {g[opaqueFloater]:G4}); nearer than every surface faint {farAll[floater]:G3} opaque {farAll[opaqueFloater]:G3}");
            bool same(float a, float b) => MathF.Abs(a - b) <= 1e-4f * MathF.Max(MathF.Abs(a), MathF.Abs(b)) + 1e-12f;
            if (!same(farOff[floater], g[floater]) || !same(farOff[opaqueFloater], g[opaqueFloater])
                || MathF.Abs(farAll[floater]) > 0.02f * gMax || MathF.Abs(farAll[opaqueFloater]) > 0.02f * gMax)
            {
                Console.WriteLine("[TrainerGate] FAIL: free space far cut");
                return false;
            }

            // Agreement (&freespaceagree): an all-ones agreement map changes nothing, an all-zeros one removes the push.
            using (var agreeOnes = accel.Allocate1D<float>(Enumerable.Repeat(1f, cam.Width * cam.Height).ToArray()))
            using (var agreeZeros = accel.Allocate1D<float>(new float[cam.Width * cam.Height]))
            {
                trainer.FreeSpaceAgree = true;
                trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f, agreeOnes);
                var agOn = await OpacityGradsAsync(0.15f);
                trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f, agreeZeros);
                var agOff = await OpacityGradsAsync(0.15f);
                trainer.FreeSpaceAgree = false;
                trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
                Console.WriteLine($"[TrainerGate] free space agreement: corroborated everywhere faint {agOn[floater]:G4} opaque {agOn[opaqueFloater]:G4} " +
                    $"(uncut {g[floater]:G4} / {g[opaqueFloater]:G4}); corroborated nowhere faint {agOff[floater]:G3} opaque {agOff[opaqueFloater]:G3}");
                if (!same(agOn[floater], g[floater]) || !same(agOn[opaqueFloater], g[opaqueFloater])
                    || MathF.Abs(agOff[floater]) > 0.02f * gMax || MathF.Abs(agOff[opaqueFloater]) > 0.02f * gMax)
                {
                    Console.WriteLine("[TrainerGate] FAIL: free space agreement");
                    return false;
                }
            }

            // It trains: opacity alone, 100 steps.
            trainer.FreeSpaceMargin = 0.15f;
            trainer.FreeSpaceWeight = lambda;
            for (int k = 0; k < 100; k++)
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0.1f, frozen, readLoss: k == 99);
            var after = await buf.CopyToHostAsync<float>(0, packed.Length);
            float wallMin = 1f;
            for (int i = 0; i < wallCount; i++) wallMin = MathF.Min(wallMin, after[i * F + op]);
            Console.WriteLine($"[TrainerGate] free space training, opacity only, 100 steps: opaque floater {rows[opaqueFloater * F + op]:F3} -> " +
                $"{after[opaqueFloater * F + op]:F3}, faint {rows[floater * F + op]:F3} -> {after[floater * F + op]:F3}, wall min {wallMin:F3}");
            if (!(after[opaqueFloater * F + op] < 0.5f) || !(after[floater * F + op] < rows[floater * F + op]) || !(wallMin > 0.9f))
            {
                Console.WriteLine("[TrainerGate] FAIL: free space did not fade the floaters alone");
                return false;
            }
            // Cover mode: with the wall behind them the floaters' gradients are plain mode's (B ~ 1); with the wall gone
            // (nothing behind them, B = 0) cover mode must leave them alone while plain mode still pushes - B does the work.
            buf.CopyFromCPU(packed);
            await accel.SynchronizeAsync();
            trainer.SeedLogits(buf, n);
            trainer.FreeSpaceWeight = 0f;
            await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
            trainer.SetTarget(await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true));
            trainer.FreeSpaceCover = false;
            var plainWall = await OpacityGradsAsync(0.15f);
            trainer.FreeSpaceCover = true;
            var coverWall = await OpacityGradsAsync(0.15f);
            var noWall = (float[])packed.Clone();
            for (int i = 0; i < wallCount; i++) noWall[i * F + op] = 0f;
            buf.CopyFromCPU(noWall);
            await accel.SynchronizeAsync();
            trainer.SeedLogits(buf, n);
            await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
            trainer.SetTarget(await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true));
            var coverNoWall = await OpacityGradsAsync(0.15f);
            trainer.FreeSpaceCover = false;
            var plainNoWall = await OpacityGradsAsync(0.15f);
            bool near(float a, float b) => MathF.Abs(a - b) <= 0.05f * MathF.Max(MathF.Abs(a), MathF.Abs(b));
            Console.WriteLine($"[TrainerGate] free space cover: wall behind - faint {plainWall[floater]:G4}/{coverWall[floater]:G4}, opaque " +
                $"{plainWall[opaqueFloater]:G4}/{coverWall[opaqueFloater]:G4} (plain/cover); nothing behind - faint {plainNoWall[floater]:G4}/" +
                $"{coverNoWall[floater]:G4}, opaque {plainNoWall[opaqueFloater]:G4}/{coverNoWall[opaqueFloater]:G4}");
            if (!near(plainWall[floater], coverWall[floater]) || !near(plainWall[opaqueFloater], coverWall[opaqueFloater])
                || !(plainNoWall[floater] > 0.5f * plainWall[floater]) || !(plainNoWall[opaqueFloater] > 0.5f * plainWall[opaqueFloater])
                || MathF.Abs(coverNoWall[floater]) > 0.02f * plainWall[floater] || MathF.Abs(coverNoWall[opaqueFloater]) > 0.02f * plainWall[opaqueFloater])
            {
                Console.WriteLine("[TrainerGate] FAIL: free space cover mode");
                return false;
            }
            Console.WriteLine("[TrainerGate] free space PASS");
            return true;
        }
        finally
        {
            trainer.FreeSpaceWeight = 0f;
            trainer.FreeSpaceCover = false;
            trainer.SetDepthTarget(null);
        }
    }

    /// <summary>
    /// SURFACE THICKNESS (SplatTrainerShaders.FloaterCensus, agree[13..21]) on scenes with a known answer. A wall of opaque
    /// tiles: every covered pixel goes from 10% to 90% covered on the wall itself, so it must read SOLID. The same wall
    /// behind a veil of half-transparent tiles at half its depth (TJ 2026-12-07: the see-through pine cone): each pixel is
    /// 10% covered at the veil and 90% only at the wall, (6 - 3) / surface &gt;= 50%, so it must read THICK. The veil made
    /// opaque must read solid again: the measure sees opacity, not merely two layers. Each case is the others' red check -
    /// a measure that always says solid fails the veil, one that always says thick fails the wall.
    /// </summary>
    async Task<bool> SurfaceThicknessGateAsync(CameraParams cam)
    {
        var accel = _gpuService.WebGPUAccelerator;
        var right = cam.Right; var up = Vector3.Normalize(cam.Up); var fwd = Vector3.Normalize(cam.Forward);
        float halfW(float d) => d * 0.5f * cam.Width / cam.FocalX;
        async Task<SplatTrainerGpu.SurfaceThickness> MeasureAsync(float veilOpacity)
        {
            var rows = new List<float>();
            void Sheet(float depth, float opacity)
            {
                float ww = halfW(depth), wh = ww * cam.Height / cam.Width;
                const int gx = 16, gy = 12;
                for (int j = 0; j < gy; j++)
                    for (int i = 0; i < gx; i++)
                    {
                        float x = -ww * 1.2f + 2.4f * ww * (i + 0.5f) / gx, y = -wh * 1.2f + 2.4f * wh * (j + 0.5f) / gy;
                        var p = cam.Position + fwd * depth + right * x + up * y;
                        var sc = new Vector3(2.4f * ww / gx, 2.4f * wh / gy, 0.01f);
                        var a = Vector3.Abs(fwd);
                        if (a.X >= a.Y && a.X >= a.Z) sc = new Vector3(sc.Z, sc.Y, sc.X);
                        else if (a.Y >= a.X && a.Y >= a.Z) sc = new Vector3(sc.X, sc.Z, sc.Y);
                        rows.AddRange(new[] { p.X, p.Y, p.Z, 0.5f, 0.5f, 0.5f, sc.X, sc.Y, sc.Z, opacity, 0f, 0f, 0f, 1f });
                    }
            }
            Sheet(6f, 0.99f);
            if (veilOpacity > 0f) Sheet(3f, veilOpacity);
            int n = rows.Count / SplatFormat.Floats;
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            using var buf = accel.Allocate1D<float>(rows.Count);
            buf.CopyFromCPU(rows.ToArray());
            await accel.SynchronizeAsync();
            trainer.ResetFloaterCensus(n);
            await trainer.AccumulateFloaterCensusAsync(buf, n, cam, 0.5f, 20f, 0.1f);
            if (trainer.LastOverflowed) Console.WriteLine("[TrainerGate] surface thickness: key overflow");
            return await trainer.ReadSurfaceThicknessAsync();
        }
        var wall = await MeasureAsync(0f);
        // A tile's sigma is a whole tile, so a pixel sums ~5.7 tiles' alpha (itself, 4 at 1 sigma, 4 at 1.4, 4 at 2 ...):
        // 0.12 a tile leaves T ~ exp(-0.69) ~ 0.5 behind the veil - 10% covered there, 90% only at the wall.
        var veil = await MeasureAsync(0.12f);
        var opaqueVeil = await MeasureAsync(0.99f);
        Console.WriteLine($"[TrainerGate] surface thickness: wall {wall}; half-transparent veil over it {veil}; opaque veil {opaqueVeil}");
        if (!(wall.Covered > 0 && wall.Solid > 0.95 && veil.Thick > 0.95 && opaqueVeil.Solid > 0.95))
        {
            Console.WriteLine("[TrainerGate] FAIL: surface thickness");
            return false;
        }
        Console.WriteLine("[TrainerGate] surface thickness PASS");
        return true;
    }

    /// <summary>
    /// SOLID SURFACE (SplatTrainerGpu.SolidSurfaceWeight) on a known answer: a wall of half-transparent tiles at depth 6 and a
    /// depth map that holds that wall (in the shader's camera basis, as the photo-depth case builds it). Colour target = the
    /// scene's own render over black, steps over black, no D-SSIM: the colour terms sit at their minimum. With nothing
    /// behind the wall T_s is the final transmittance, so the opacity gradient of wall tiles must match central finite
    /// differences of lambda x mean T_final and be NEGATIVE (opacity goes up). An opaque sheet at depth 12 (behind the
    /// 1.15 x 6 threshold) must get no gradient and leave the wall's unchanged. Red checks: weight 0 = no gradient; a margin
    /// of 1.5 (threshold 15) takes the opaque sheet into the band, T_s ~ 0 and the push must vanish. It trains: opacity only,
    /// the wall's mean opacity rises.
    /// </summary>
    /// <summary>
    /// TWO OPACITIES (SplatTrainerGpu.DualOpacity) on the solid-surface scene: a wall of half-transparent tiles at depth 6 and a map
    /// that says the wall is there. (a) With the colour target = the scene's own render (photometric terms at their minimum) the
    /// depth terms' share D of each wall tile's opacity gradient must equal the whole opacity gradient. (b) The photos see the wall
    /// half-transparent and the map says solid: 100 opacity-only steps with the solid term. Single opacity (the red check) makes the
    /// RENDERED wall opaque, contradicting the photo; two opacities must keep the rendered wall near the photo while the geometric
    /// opacity alpha rises.
    /// </summary>
    async Task<bool> DualOpacityGateAsync(CameraParams cam)
    {
        var accel = _gpuService.WebGPUAccelerator;
        var right = cam.Right; var up = Vector3.Normalize(cam.Up); var fwd = Vector3.Normalize(cam.Forward);
        float halfW(float d) => d * 0.5f * cam.Width / cam.FocalX;
        int F = SplatFormat.Floats, op = SplatFormat.OffOpacity, pixels = cam.Width * cam.Height;
        const float wallDepth = 6f;
        var rows = new List<float>();
        {
            float ww = halfW(wallDepth), wh = ww * cam.Height / cam.Width;
            const int gx = 16, gy = 12;
            for (int j = 0; j < gy; j++)
                for (int i = 0; i < gx; i++)
                {
                    float x = -ww * 1.2f + 2.4f * ww * (i + 0.5f) / gx, y = -wh * 1.2f + 2.4f * wh * (j + 0.5f) / gy;
                    var p = cam.Position + fwd * wallDepth + right * x + up * y;
                    var sc = new Vector3(2.4f * ww / gx, 2.4f * wh / gy, 0.01f);
                    var a = Vector3.Abs(fwd);
                    if (a.X >= a.Y && a.X >= a.Z) sc = new Vector3(sc.Z, sc.Y, sc.X);
                    else if (a.Y >= a.X && a.Y >= a.Z) sc = new Vector3(sc.X, sc.Z, sc.Y);
                    rows.AddRange(new[] { p.X, p.Y, p.Z, 0.5f, 0.5f, 0.5f, sc.X, sc.Y, sc.Z, 0.12f, 0f, 0f, 0f, 1f });
                }
        }
        var packed = rows.ToArray();
        int n = packed.Length / F;
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var sRight, out var sUp, out var sFwd, out var sPos);
        var wallNormal = Vector3.Normalize(Vector3.Cross(right, up));
        var wallPoint = cam.Position + fwd * wallDepth;
        var map = new float[pixels];
        for (int y = 0; y < cam.Height; y++)
            for (int x = 0; x < cam.Width; x++)
            {
                var dir = sRight * ((x + 0.5f - cam.CenterX) / cam.FocalX) + sUp * ((cam.CenterY - (y + 0.5f)) / cam.FocalY) + sFwd;
                map[y * cam.Width + x] = Vector3.Dot(wallPoint - sPos, wallNormal) / Vector3.Dot(dir, wallNormal);
            }
        using var mapBuf = accel.Allocate1D<float>(map.Length);
        mapBuf.CopyFromCPU(map);
        var frozen = new SplatTrainerGpu.GeometryStep(0f, 0f, 0f, 1e-9f, 1e9f);
        var picks = new[] { 5 * 16 + 7, 6 * 16 + 8, 4 * 16 + 5 };

        // One trainer per mode (the mode is read when buffers are sized). Returns (D/total per pick, rendered mean, alpha mean).
        async Task<(float[] Ratio, double Rendered, double Alpha)?> RunAsync(bool dual)
        {
            bool wasFree = SplatTrainerGpu.FreeSpace, wasDual = SplatTrainerGpu.DualOpacity;
            SplatTrainerGpu.FreeSpace = true;
            SplatTrainerGpu.DualOpacity = dual;
            using var trainer = new SplatTrainerGpu(_gpuService);
            try
            {
                trainer.Initialize();
                await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            }
            finally { SplatTrainerGpu.FreeSpace = wasFree; SplatTrainerGpu.DualOpacity = wasDual; }
            if (dual != trainer.DualOpacityActive) { Console.WriteLine($"[TrainerGate] FAIL: two opacities: mode {dual} but banks {trainer.DualOpacityActive}"); return null; }
            using var buf = accel.Allocate1D<float>(packed.Length);
            buf.CopyFromCPU(packed);
            await accel.SynchronizeAsync();
            trainer.InitOptimizerState(buf, n);
            trainer.FixedBackground = Vector3.Zero;
            trainer.DssimWeight = 0f;
            trainer.FreeSpaceWeight = 0f;
            trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
            try
            {
                // Warm-up, then the scene's own render as the photo (the photo sees the wall half-transparent).
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                trainer.SetTarget(await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true));
                trainer.SolidSurfaceWeight = 1f;
                trainer.SolidSurfaceMargin = 0.15f;
                var ratio = new float[picks.Length];
                if (dual)
                {
                    // (a) one frozen step: D vs the whole opacity gradient (photometric terms at their minimum).
                    await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                    var gr = await trainer.ReadGradientsAsync(n);
                    var d = await trainer.ReadDepthOpacityGradAsync(n);
                    for (int k = 0; k < picks.Length; k++)
                    {
                        float total = gr[picks[k] * SplatTrainerGpu.GradsPerSplat + 3];
                        ratio[k] = total != 0f ? d[picks[k]] / total : float.NaN;
                    }
                }
                // (b) 100 opacity-only steps.
                for (int k = 0; k < 100; k++)
                    await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0.1f, frozen, readLoss: k == 99);
                var after = await buf.CopyToHostAsync<float>(0, packed.Length);
                double rendered = 0, alpha = 0;
                for (int i = 0; i < n; i++) rendered += after[i * F + op];
                rendered /= n;
                if (dual) { var (al, _) = await trainer.ReadDualOpacitiesAsync(n); alpha = al.Average(); }
                else alpha = rendered;
                return (ratio, rendered, alpha);
            }
            finally { trainer.SolidSurfaceWeight = 0f; trainer.SetDepthTarget(null); }
        }
        var single = await RunAsync(false);
        var dualRun = await RunAsync(true);
        if (single == null || dualRun == null) return false;
        var (ratio, rendDual, alphaDual) = dualRun.Value;
        Console.WriteLine($"[TrainerGate] two opacities: D / whole opacity gradient at the colour minimum {string.Join(", ", ratio.Select(r => $"{r:F3}"))}; " +
            $"100 opacity-only steps, photo half-transparent, map solid: single opacity rendered {single.Value.Rendered:F3} (from 0.120); " +
            $"two opacities rendered {rendDual:F3}, geometric alpha {alphaDual:F3}");
        bool dOk = ratio.All(r => float.IsFinite(r) && MathF.Abs(r - 1f) < 0.05f);
        if (!dOk || !(single.Value.Rendered > 0.4) || !(rendDual < 0.25) || !(rendDual < 0.5 * single.Value.Rendered) || !(alphaDual > rendDual + 0.2))
        {
            Console.WriteLine("[TrainerGate] FAIL: two opacities");
            return false;
        }
        Console.WriteLine("[TrainerGate] two opacities PASS");
        return true;
    }

    /// <summary>
    /// NEEDLE REGULARISER (SplatTrainerGpu.NeedleRegWeight / NeedleRegRatio, &amp;anisoreg): one splat with axes 0.3 / 0.02 /
    /// 0.02 (largest / middle 15) in front of the camera, the colour target = its own render (the photometric terms at their
    /// minimum), only the log scales learning. With the regulariser (ratio 4) 60 steps must bring largest / middle well down;
    /// without it (the red check) the ratio must stay within a few percent.
    /// </summary>
    async Task<bool> NeedleRegGateAsync(CameraParams cam)
    {
        var accel = _gpuService.WebGPUAccelerator;
        var right = cam.Right; var up = Vector3.Normalize(cam.Up); var fwd = Vector3.Normalize(cam.Forward);
        var p = cam.Position + fwd * 4f;
        // Splat-local x along the camera's right (identity quaternion = world axes; put the long axis on the world axis
        // most aligned with right, the short ones elsewhere).
        var ar = Vector3.Abs(right);
        var sc = ar.X >= ar.Y && ar.X >= ar.Z ? new Vector3(0.3f, 0.02f, 0.02f) : ar.Y >= ar.Z ? new Vector3(0.02f, 0.3f, 0.02f) : new Vector3(0.02f, 0.02f, 0.3f);
        var row = new[] { p.X, p.Y, p.Z, 0.5f, 0.5f, 0.5f, sc.X, sc.Y, sc.Z, 0.9f, 0f, 0f, 0f, 1f };
        const int n = 1;
        int F = SplatFormat.Floats;
        async Task<float> RatioAfterAsync(float weight)
        {
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
            using var buf = accel.Allocate1D<float>(row.Length);
            buf.CopyFromCPU(row);
            await accel.SynchronizeAsync();
            trainer.InitOptimizerState(buf, n);
            trainer.FixedBackground = Vector3.Zero;
            trainer.DssimWeight = 0f;
            var frozen = new SplatTrainerGpu.GeometryStep(0f, 0f, 0f, 1e-9f, 1e9f);
            await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
            trainer.SetTarget(await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true));
            trainer.NeedleRegWeight = weight;
            trainer.NeedleRegRatio = 4f;
            var scalesOnly = new SplatTrainerGpu.GeometryStep(0f, 0.01f, 0f, 1e-9f, 1e9f);
            for (int k = 0; k < 60; k++)
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, scalesOnly, readLoss: k == 59);
            var r = await buf.CopyToHostAsync<float>(0, F);
            float a = r[6], b = r[7], c = r[8];
            float hi = MathF.Max(a, MathF.Max(b, c)), lo = MathF.Min(a, MathF.Min(b, c)), mid = a + b + c - hi - lo;
            return hi / mid;
        }
        float off = await RatioAfterAsync(0f);
        float on = await RatioAfterAsync(1f);
        Console.WriteLine($"[TrainerGate] needle regulariser: largest / middle after 60 scale steps from 15.0 - off {off:F2}, on (ratio 4) {on:F2}");
        if (!(MathF.Abs(off - 15f) < 0.75f) || !(on < 10f))
        {
            Console.WriteLine("[TrainerGate] FAIL: needle regulariser");
            return false;
        }
        Console.WriteLine("[TrainerGate] needle regulariser PASS");
        return true;
    }

    async Task<bool> SolidSurfaceGateAsync(CameraParams cam)
    {
        var accel = _gpuService.WebGPUAccelerator;
        var right = cam.Right; var up = Vector3.Normalize(cam.Up); var fwd = Vector3.Normalize(cam.Forward);
        float halfW(float d) => d * 0.5f * cam.Width / cam.FocalX;
        int F = SplatFormat.Floats, op = SplatFormat.OffOpacity, pixels = cam.Width * cam.Height;
        const float wallDepth = 6f;
        float[] Sheets(bool behind)
        {
            var rows = new List<float>();
            void Sheet(float depth, float opacity)
            {
                float ww = halfW(depth), wh = ww * cam.Height / cam.Width;
                const int gx = 16, gy = 12;
                for (int j = 0; j < gy; j++)
                    for (int i = 0; i < gx; i++)
                    {
                        float x = -ww * 1.2f + 2.4f * ww * (i + 0.5f) / gx, y = -wh * 1.2f + 2.4f * wh * (j + 0.5f) / gy;
                        var p = cam.Position + fwd * depth + right * x + up * y;
                        var sc = new Vector3(2.4f * ww / gx, 2.4f * wh / gy, 0.01f);
                        var a = Vector3.Abs(fwd);
                        if (a.X >= a.Y && a.X >= a.Z) sc = new Vector3(sc.Z, sc.Y, sc.X);
                        else if (a.Y >= a.X && a.Y >= a.Z) sc = new Vector3(sc.X, sc.Z, sc.Y);
                        rows.AddRange(new[] { p.X, p.Y, p.Z, 0.5f, 0.5f, 0.5f, sc.X, sc.Y, sc.Z, opacity, 0f, 0f, 0f, 1f });
                    }
            }
            Sheet(wallDepth, 0.12f);
            if (behind) Sheet(12f, 0.99f);
            return rows.ToArray();
        }
        const int wallCount = 16 * 12;
        // The wall plane's camera depth at every pixel, in the shader's basis (see the photo-depth case above).
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var sRight, out var sUp, out var sFwd, out var sPos);
        var wallNormal = Vector3.Normalize(Vector3.Cross(right, up));
        var wallPoint = cam.Position + fwd * wallDepth;
        var map = new float[pixels];
        for (int y = 0; y < cam.Height; y++)
            for (int x = 0; x < cam.Width; x++)
            {
                var dir = sRight * ((x + 0.5f - cam.CenterX) / cam.FocalX) + sUp * ((cam.CenterY - (y + 0.5f)) / cam.FocalY) + sFwd;
                map[y * cam.Width + x] = Vector3.Dot(wallPoint - sPos, wallNormal) / Vector3.Dot(dir, wallNormal);
            }
        using var mapBuf = accel.Allocate1D<float>(map.Length);
        mapBuf.CopyFromCPU(map);

        bool was = SplatTrainerGpu.FreeSpace;
        SplatTrainerGpu.FreeSpace = true;
        using var trainer = new SplatTrainerGpu(_gpuService);
        try { trainer.Initialize(); }
        finally { SplatTrainerGpu.FreeSpace = was; }
        var withBehind = Sheets(true);
        int nMax = withBehind.Length / F;
        await trainer.ResizeAsync(cam.Width, cam.Height, nMax, keysPerSplat: 64);
        using var buf = accel.Allocate1D<float>(withBehind.Length);
        trainer.FixedBackground = Vector3.Zero;
        trainer.DssimWeight = 0f;
        trainer.FreeSpaceWeight = 0f;
        trainer.FreeSpaceRadius = 1;
        trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
        var frozen = new SplatTrainerGpu.GeometryStep(0f, 0f, 0f, 1e-9f, 1e9f);
        const float lambda = 1f;
        try
        {
            async Task<int> LoadAsync(float[] rows)
            {
                int n = rows.Length / F;
                buf.View.SubView(0, rows.Length).CopyFromCPU(rows);
                await accel.SynchronizeAsync();
                trainer.SeedLogits(buf, n);
                trainer.SolidSurfaceWeight = 0f;
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                trainer.SetTarget(await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: true));
                return n;
            }
            async Task<float[]> GradsAsync(int n, float weight, float margin)
            {
                trainer.SolidSurfaceWeight = weight;
                trainer.SolidSurfaceMargin = margin;
                await trainer.TrainStepAsync(buf, n, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                trainer.SolidSurfaceWeight = 0f;
                var gr = await trainer.ReadGradientsAsync(n);
                var o = new float[n];
                for (int i = 0; i < n; i++) o[i] = gr[i * SplatTrainerGpu.GradsPerSplat + 3];
                return o;
            }
            async Task<double> LossAsync(int n)
            {
                await trainer.RenderForwardAsync(buf, n, cam, 0.5f, 20f, readback: false);
                var t = await trainer.ReadFinalTransmittanceAsync();
                double sum = 0;
                foreach (var v in t) sum += v;
                return lambda * sum / pixels;
            }

            // 1. Nothing behind: analytic vs finite differences on three wall tiles in the frame.
            int n0 = await LoadAsync(Sheets(false));
            var g = await GradsAsync(n0, lambda, 0.15f);
            var rows0 = await buf.CopyToHostAsync<float>(0, (long)n0 * F);
            var picks = new[] { 5 * 16 + 7, 6 * 16 + 8, 4 * 16 + 5 };
            var fd = new double[picks.Length];
            for (int k = 0; k < picks.Length; k++)
            {
                int i = picks[k];
                float o0 = rows0[i * F + op], eps = 0.004f;
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 + eps });
                double lp = await LossAsync(n0);
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 - eps });
                double lm = await LossAsync(n0);
                buf.View.SubView(i * F + op, 1).CopyFromCPU(new[] { o0 });
                fd[k] = (lp - lm) / (2 * eps);
            }
            await accel.SynchronizeAsync();
            bool fdOk = true;
            for (int k = 0; k < picks.Length; k++)
            {
                float a = g[picks[k]];
                fdOk &= a < 0f && Math.Abs(a - fd[k]) <= 0.25 * Math.Max(Math.Abs(a), Math.Abs(fd[k]));
            }
            Console.WriteLine($"[TrainerGate] solid surface dL/d(opacity), analytic vs finite difference of mean T_final: " +
                string.Join(", ", picks.Select((i, k) => $"tile {i} {g[i]:G4}/{fd[k]:G4}")));
            if (!fdOk) { Console.WriteLine("[TrainerGate] FAIL: solid surface gradient"); return false; }
            var off = await GradsAsync(n0, 0f, 0.15f);
            float offMax = picks.Max(i => MathF.Abs(off[i])), gMin = picks.Min(i => MathF.Abs(g[i]));
            if (!(offMax < 0.02f * gMin)) { Console.WriteLine($"[TrainerGate] FAIL: solid surface red check - weight 0 still pushes ({offMax:G3})"); return false; }

            // Detail gate (SolidSurfaceDetail): the target here is the scene's own flat render (detail ~0), so the gated push
            // must equal the ungated one; a 1-px checkerboard target (detail ~ 4 x 0.5 = 2, far past hi) must switch it off.
            // Each case is the other's red check. The checkerboard also changes the colour terms, so the comparison reads
            // the solid term alone: (weight 1) - (weight 0) at the same target.
            trainer.SolidSurfaceDetail = (0.02f, 0.05f);
            var gGated = await GradsAsync(n0, lambda, 0.15f);
            bool flatSame = picks.All(i => MathF.Abs(gGated[i] - g[i]) <= 0.02f * MathF.Abs(g[i]));
            var checker = new float[pixels * 3];
            for (int y = 0; y < cam.Height; y++)
                for (int x = 0; x < cam.Width; x++)
                {
                    float v = ((x + y) & 1) == 0 ? 0.25f : 0.75f;
                    int q = (y * cam.Width + x) * 3;
                    checker[q] = checker[q + 1] = checker[q + 2] = v;
                }
            trainer.SetTarget(checker);
            var gChecker = await GradsAsync(n0, lambda, 0.15f);
            var gChecker0 = await GradsAsync(n0, 0f, 0.15f);
            float checkerMax = picks.Max(i => MathF.Abs(gChecker[i] - gChecker0[i]));
            trainer.SolidSurfaceDetail = (0f, 0f);
            var gUngated = await GradsAsync(n0, lambda, 0.15f);
            var gUngated0 = await GradsAsync(n0, 0f, 0.15f);
            float ungatedMin = picks.Min(i => MathF.Abs(gUngated[i] - gUngated0[i]));
            Console.WriteLine($"[TrainerGate] solid surface detail gate: flat target {string.Join(", ", picks.Select(i => $"{gGated[i]:G4}"))} " +
                $"(ungated {string.Join(", ", picks.Select(i => $"{g[i]:G4}"))}); checkerboard target, solid term max |g| {checkerMax:G3} gated vs min {ungatedMin:G3} ungated");
            if (!flatSame || !(ungatedMin > 0.5f * gMin) || !(checkerMax < 0.02f * ungatedMin))
            {
                Console.WriteLine("[TrainerGate] FAIL: solid surface detail gate");
                return false;
            }
            n0 = await LoadAsync(Sheets(false));   // the target back to the scene's own render for the threshold case

            // Depth-edge guard (SolidSurfaceEdge): with the wall's own smooth map the guarded push equals the unguarded one; with a
            // map that is a 4-px checkerboard of depths 6 and 12 (an edge within 2 px of every pixel) it must vanish, while the
            // same map unguarded still pushes (the red check: the map alone does not switch it off).
            trainer.SolidSurfaceEdge = (2, 1.3f);
            var gEdgeSmooth = await GradsAsync(n0, lambda, 0.15f);
            bool smoothSame = picks.All(i => MathF.Abs(gEdgeSmooth[i] - g[i]) <= 0.02f * MathF.Abs(g[i]));
            var edgy = new float[pixels];
            for (int y = 0; y < cam.Height; y++)
                for (int x = 0; x < cam.Width; x++)
                    edgy[y * cam.Width + x] = (((x / 4) + (y / 4)) & 1) == 0 ? map[y * cam.Width + x] : 2f * map[y * cam.Width + x];
            using var edgyBuf = accel.Allocate1D<float>(edgy.Length);
            edgyBuf.CopyFromCPU(edgy);
            await accel.SynchronizeAsync();
            trainer.SetDepthTarget(edgyBuf, 0, cam.Width, cam.Height, 1f);
            var gEdgeGuarded = await GradsAsync(n0, lambda, 0.15f);
            trainer.SolidSurfaceEdge = (0, 1f);
            var gEdgeOpen = await GradsAsync(n0, lambda, 0.15f);
            trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
            float guardedMax = picks.Max(i => MathF.Abs(gEdgeGuarded[i])), openMin = picks.Min(i => MathF.Abs(gEdgeOpen[i]));
            Console.WriteLine($"[TrainerGate] solid surface depth-edge guard: smooth map {string.Join(", ", picks.Select(i => $"{gEdgeSmooth[i]:G4}"))} " +
                $"(unguarded {string.Join(", ", picks.Select(i => $"{g[i]:G4}"))}); 4-px depth checkerboard: guarded max |g| {guardedMax:G3}, unguarded min {openMin:G3}");
            if (!smoothSame || !(openMin > 0.25f * gMin) || !(guardedMax < 0.02f * openMin))
            {
                Console.WriteLine("[TrainerGate] FAIL: solid surface depth-edge guard");
                return false;
            }

            // Agreement map (SolidSurfaceAgree, &solidagree): all 1 = the push unchanged; all 0 = none; no map at all = none (the
            // host sends weight 0 rather than reading a stand-in buffer). Each case is the others' red check.
            using var agreeOnes = accel.Allocate1D<float>(pixels);
            using var agreeZeros = accel.Allocate1D<float>(pixels);
            agreeOnes.CopyFromCPU(Enumerable.Repeat(1f, pixels).ToArray());
            agreeZeros.MemSetToZero();
            await accel.SynchronizeAsync();
            trainer.SolidSurfaceAgree = true;
            trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f, agreeOnes);
            var gAgree1 = await GradsAsync(n0, lambda, 0.15f);
            trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f, agreeZeros);
            var gAgree0 = await GradsAsync(n0, lambda, 0.15f);
            trainer.SetDepthTarget(mapBuf, 0, cam.Width, cam.Height, 1f);
            var gAgreeNone = await GradsAsync(n0, lambda, 0.15f);
            trainer.SolidSurfaceAgree = false;
            bool agreeSame = picks.All(i => MathF.Abs(gAgree1[i] - g[i]) <= 0.02f * MathF.Abs(g[i]));
            float agree0Max = picks.Max(i => MathF.Abs(gAgree0[i])), agreeNoneMax = picks.Max(i => MathF.Abs(gAgreeNone[i]));
            Console.WriteLine($"[TrainerGate] solid surface agreement map: all-1 {string.Join(", ", picks.Select(i => $"{gAgree1[i]:G4}"))} " +
                $"(without the option {string.Join(", ", picks.Select(i => $"{g[i]:G4}"))}); all-0 max |g| {agree0Max:G3}; no map max |g| {agreeNoneMax:G3}");
            if (!agreeSame || !(agree0Max < 0.02f * gMin) || !(agreeNoneMax < 0.02f * gMin))
            {
                Console.WriteLine("[TrainerGate] FAIL: solid surface agreement map");
                return false;
            }

            // Opacity only (SolidSurfaceOpacityOnly, &solidgeom=0): at the colour minimum the solid term is the only gradient, so in
            // normal mode the wall tiles get a geometry gradient from it (slots 4-8: centre and conic - the red check) and in
            // opacity-only mode they must get none, with the opacity gradient unchanged.
            async Task<(float[] Op, float[] Geom)> FullGradsAsync(bool opacityOnly)
            {
                trainer.SolidSurfaceOpacityOnly = opacityOnly;
                trainer.SolidSurfaceWeight = lambda;
                trainer.SolidSurfaceMargin = 0.15f;
                await trainer.TrainStepAsync(buf, n0, cam, 0.5f, 20f, 0f, 0f, frozen, readLoss: true);
                trainer.SolidSurfaceWeight = 0f;
                trainer.SolidSurfaceOpacityOnly = false;
                var gr = await trainer.ReadGradientsAsync(n0);
                var o = new float[n0]; var ge = new float[n0];
                for (int i = 0; i < n0; i++)
                {
                    o[i] = gr[i * SplatTrainerGpu.GradsPerSplat + 3];
                    for (int k = 4; k < 9; k++) ge[i] += MathF.Abs(gr[i * SplatTrainerGpu.GradsPerSplat + k]);
                }
                return (o, ge);
            }
            var normal = await FullGradsAsync(false);
            var opOnly = await FullGradsAsync(true);
            float geomNormal = picks.Max(i => normal.Geom[i]), geomOnly = picks.Max(i => opOnly.Geom[i]);
            bool opSame = picks.All(i => MathF.Abs(opOnly.Op[i] - normal.Op[i]) <= 0.02f * MathF.Abs(normal.Op[i]));
            Console.WriteLine($"[TrainerGate] solid surface opacity only: opacity {string.Join(", ", picks.Select(i => $"{opOnly.Op[i]:G4}"))} " +
                $"(normal {string.Join(", ", picks.Select(i => $"{normal.Op[i]:G4}"))}); geometry max |g| {geomOnly:G3} (normal {geomNormal:G3})");
            if (!opSame || !(geomNormal > 0f) || !(geomOnly < 0.02f * geomNormal))
            {
                Console.WriteLine("[TrainerGate] FAIL: solid surface opacity only");
                return false;
            }

            // 2. An opaque sheet behind the threshold: it gets nothing, the wall's push is unchanged; then the band takes it in.
            int n1 = await LoadAsync(withBehind);
            var gb = await GradsAsync(n1, lambda, 0.15f);
            float behindMax = 0f;
            for (int i = wallCount; i < n1; i++) behindMax = MathF.Max(behindMax, MathF.Abs(gb[i]));
            bool same = picks.All(i => MathF.Abs(gb[i] - g[i]) <= 0.05f * MathF.Abs(g[i]));
            var wide = await GradsAsync(n1, lambda, 1.5f);
            float wideMax = picks.Max(i => MathF.Abs(wide[i]));
            Console.WriteLine($"[TrainerGate] solid surface with an opaque sheet behind: wall {string.Join(", ", picks.Select(i => $"{gb[i]:G4}"))} " +
                $"(alone {string.Join(", ", picks.Select(i => $"{g[i]:G4}"))}), sheet max |g| {behindMax:G3}; margin 1.5 takes it in: wall max |g| {wideMax:G3}");
            if (!same || !(behindMax < 0.02f * gMin) || !(wideMax < 0.1f * gMin))
            {
                Console.WriteLine("[TrainerGate] FAIL: solid surface threshold");
                return false;
            }

            // 3. It trains: opacity alone, 100 steps, nothing behind - the wall turns more opaque.
            n0 = await LoadAsync(Sheets(false));
            double meanBefore = 0, meanAfter = 0;
            var before = await buf.CopyToHostAsync<float>(0, (long)n0 * F);
            trainer.SolidSurfaceWeight = lambda;
            trainer.SolidSurfaceMargin = 0.15f;
            for (int k = 0; k < 100; k++)
                await trainer.TrainStepAsync(buf, n0, cam, 0.5f, 20f, 0f, 0.1f, frozen, readLoss: k == 99);
            trainer.SolidSurfaceWeight = 0f;
            var after = await buf.CopyToHostAsync<float>(0, (long)n0 * F);
            for (int i = 0; i < n0; i++) { meanBefore += before[i * F + op]; meanAfter += after[i * F + op]; }
            meanBefore /= n0; meanAfter /= n0;
            Console.WriteLine($"[TrainerGate] solid surface training, opacity only, 100 steps: wall mean opacity {meanBefore:F3} -> {meanAfter:F3}");
            if (!(meanAfter > meanBefore + 0.1)) { Console.WriteLine("[TrainerGate] FAIL: solid surface did not make the wall opaque"); return false; }
            Console.WriteLine("[TrainerGate] solid surface PASS");
            return true;
        }
        finally
        {
            trainer.SolidSurfaceWeight = 0f;
            trainer.SolidSurfaceDetail = (0f, 0f);
            trainer.SolidSurfaceEdge = (0, 1f);
            trainer.SolidSurfaceAgree = false;
            trainer.SolidSurfaceOpacityOnly = false;
            trainer.SetDepthTarget(null);
        }
    }

    async Task<bool> FloaterCensusGateAsync(CameraParams cam)
    {
        var accel = _gpuService.WebGPUAccelerator;
        var right = cam.Right; var up = Vector3.Normalize(cam.Up); var fwd = Vector3.Normalize(cam.Forward);
        float halfW(float d) => d * 0.5f * cam.Width / cam.FocalX;
        var rows = new List<float>();
        void Add(Vector3 p, float sx, float sy, float sz, float opacity)
        {
            // Splat-local axes = world axes (identity quaternion): give the camera-facing extent to the axes that are
            // not the view axis, whichever world axis that is.
            var s = new Vector3(sx, sy, sz);
            var a = Vector3.Abs(fwd);
            if (a.X >= a.Y && a.X >= a.Z) s = new Vector3(sz, sy, sx);
            else if (a.Y >= a.X && a.Y >= a.Z) s = new Vector3(sx, sz, sy);
            rows.AddRange(new[] { p.X, p.Y, p.Z, 0.5f, 0.5f, 0.5f, s.X, s.Y, s.Z, opacity, 0f, 0f, 0f, 1f });
        }
        const float wallDepth = 6f, boxDepth = 3f, floaterDepth = 2f;
        float ww = halfW(wallDepth), wh = ww * cam.Height / cam.Width;
        const int gx = 16, gy = 12;
        // A HOLE in the wall (tiles 11-15 x 0-5, lower right of the frame, clear of the floater), filled only by one
        // thin splat: pixels that never turn opaque have no surface, so nothing on them is "in front" of anything. A
        // tile's sigma is a whole tile and its tail reaches 3 tiles, so the thin splat sits 3 tiles inside every wall
        // edge - a 3x3 hole was filled by the neighbours' tails, turned opaque, and could not fail (MEASURED, gate g3:
        // 0.0000 on the broken shader).
        static bool InHole(int i, int j) => i >= 11 && j <= 5;
        int wallCount = 0;
        for (int j = 0; j < gy; j++)
            for (int i = 0; i < gx; i++)
            {
                if (InHole(i, j)) continue;
                float x = -ww * 1.2f + 2.4f * ww * (i + 0.5f) / gx, y = -wh * 1.2f + 2.4f * wh * (j + 0.5f) / gy;
                Add(cam.Position + fwd * wallDepth + right * x + up * y, 2.4f * ww / gx, 2.4f * wh / gy, 0.01f, 0.99f);
                wallCount++;
            }
        int box = wallCount, floater = wallCount + 1;
        Add(cam.Position + fwd * boxDepth + up * (0.35f * halfW(boxDepth) * cam.Height / cam.Width), 0.12f * halfW(boxDepth),
            0.12f * halfW(boxDepth), 0.12f * halfW(boxDepth), 0.99f);
        Add(cam.Position + fwd * floaterDepth - up * (0.3f * halfW(floaterDepth) * cam.Height / cam.Width),
            0.12f * halfW(floaterDepth), 0.12f * halfW(floaterDepth), 0.12f * halfW(floaterDepth), 0.15f);
        // Hidden behind the wall: under a pixel of weight in the photo, so "unseen" - kept by the floater carve, removed
        // by the unseen carve.
        int hidden = wallCount + 2;
        Add(cam.Position + fwd * 10f, 0.01f * halfW(10f), 0.01f * halfW(10f), 0.01f * halfW(10f), 0.9f);
        // The thin splat in the hole: a surface still filling in (opacity 0.3, the photo sees through it). Its pixels never
        // reach transmittance 0.5, so it must read front share 0. 🔴 It read 1.0 until 2026-10-07: those pixels kept the
        // 3e38 "no surface" depth and every splat on them counted as in front of it - the carve then deleted every
        // still-thin wall of TJ's Bathroom (h1 vs &carve=0: supervised 29.65 vs 33.47 dB, single photos down 13 dB).
        int thin = wallCount + 3;
        float tileW = 2.4f * ww / gx, tileH = 2.4f * wh / gy;
        Add(cam.Position + fwd * wallDepth + right * (-ww * 1.2f + tileW * 13.5f) + up * (-wh * 1.2f + tileH * 2.5f),
            0.5f * tileW, 0.5f * tileH, 0.01f, 0.3f);
        // The opaque floater (photo-depth case): left of centre, nearer than the faint one, clear of box, faint splat and hole.
        int opaqueFloater = wallCount + 4;
        const float opaqueDepth = 1.5f;
        Add(cam.Position + fwd * opaqueDepth - right * (0.5f * halfW(opaqueDepth)), 0.08f * halfW(opaqueDepth),
            0.08f * halfW(opaqueDepth), 0.08f * halfW(opaqueDepth), 0.99f);
        int n = rows.Count / SplatFormat.Floats;
        var packed = rows.ToArray();

        using var trainer = new SplatTrainerGpu(_gpuService);
        trainer.Initialize();
        await trainer.ResizeAsync(cam.Width, cam.Height, n, keysPerSplat: 64);
        using var buf = accel.Allocate1D<float>(packed.Length);
        buf.CopyFromCPU(packed);
        await accel.SynchronizeAsync();

        async Task<float[]> SharesAsync(float margin)
        {
            trainer.ResetFloaterCensus(n);
            await trainer.AccumulateFloaterCensusAsync(buf, n, cam, 0.5f, 20f, margin);
            // Per-splat shares straight from the census totals (gate scale, a few hundred floats).
            var t = await trainer.ReadFloaterTotalsAsync(n);
            var share = new float[n];
            for (int i = 0; i < n; i++) share[i] = t[2 * i] > 0f ? t[2 * i + 1] / t[2 * i] : -1f;
            return share;
        }

        var s = await SharesAsync(0.1f);
        if (trainer.LastOverflowed) { Console.WriteLine("[TrainerGate] FAIL: floater census: key overflow"); return false; }
        float wallMax = 0f; int wallSeen = 0;
        for (int i = 0; i < wallCount; i++) if (s[i] >= 0f) { wallSeen++; wallMax = MathF.Max(wallMax, s[i]); }
        // The box: its rim, where its own alpha is under 0.5, lies in front of the wall's surface. For one isotropic Gaussian of peak
        // alpha 0.99 that rim (r^2 > 2 ln 1.98 sigma^2, out to the 3-sigma cutoff) carries (e^-0.683 - e^-4.5) / (1 - e^-4.5)
        // = 0.4995 of its weight (MEASURED 0.5073: pixel sampling). So an isolated opaque splat reads ~0.5 by construction,
        // and a carve must sit well above that.
        bool ok = wallSeen > wallCount / 2 && wallMax < 0.01f && s[floater] > 0.99f && MathF.Abs(s[box] - 0.4995f) < 0.05f
            && s[thin] >= 0f && s[thin] < 0.01f;
        Console.WriteLine($"[TrainerGate] floater census at 10%: wall {wallSeen}/{wallCount} seen, max front share {wallMax:F4}; " +
            $"box {s[box]:F4}; faint floater {s[floater]:F4}; thin splat with no surface behind it {s[thin]:F4}");
        if (!ok) { Console.WriteLine("[TrainerGate] FAIL: floater census shares"); return false; }

        // The carve: the faint splat's opacity to 0, every other row untouched.
        var report = await trainer.ClassifyFloatersAsync(buf, n, frontShare: 0.9f, minWeight: 1f, carve: true);
        var after = await buf.CopyToHostAsync<float>(0, packed.Length);
        int changed = 0;
        for (int i = 0; i < packed.Length; i++)
            if (i != floater * SplatFormat.Floats + SplatFormat.OffOpacity && after[i] != packed[i]) changed++;
        float floaterOpacity = after[floater * SplatFormat.Floats + SplatFormat.OffOpacity];
        Console.WriteLine($"[TrainerGate] floater carve: {report.Floaters} floater(s), its opacity {floaterOpacity}, {changed} other floats changed");
        if (report.Floaters != 1 || floaterOpacity != 0f || changed != 0)
        {
            Console.WriteLine("[TrainerGate] FAIL: floater carve");
            return false;
        }

        // The unseen carve: from the same census, the hidden splat goes too, and still nothing else but the floater.
        buf.CopyFromCPU(packed);
        await accel.SynchronizeAsync();
        var both = await trainer.ClassifyFloatersAsync(buf, n, frontShare: 0.9f, minWeight: 1f, carve: true, carveUnseen: true);
        var after2 = await buf.CopyToHostAsync<float>(0, packed.Length);
        // Expected removals from the census itself: the floater and every splat under 1 px of weight - the hidden one and
        // the wall tiles the grid runs past the frame corners (MEASURED: 2 of them).
        int op = SplatFormat.OffOpacity, F = SplatFormat.Floats, changed2 = 0;
        var totals = await trainer.ReadFloaterTotalsAsync(n);
        var expectZero = new HashSet<int> { floater };
        for (int i = 0; i < n; i++) if (totals[2 * i] < 1f) expectZero.Add(i);
        for (int i = 0; i < packed.Length; i++)
        {
            bool expected = i % F == op && expectZero.Contains(i / F);
            if (expected ? after2[i] != 0f : after2[i] != packed[i]) changed2++;
        }
        Console.WriteLine($"[TrainerGate] unseen carve: {both.Unseen} unseen, hidden opacity {after2[hidden * F + op]}, " +
            $"floater opacity {after2[floater * F + op]}, {changed2} floats not as the census says");
        if (!expectZero.Contains(hidden) || both.Unseen != expectZero.Count - 1 || changed2 != 0)
        {
            Console.WriteLine("[TrainerGate] FAIL: unseen carve");
            return false;
        }

        // Photo depth: the map the photo would have - the wall plane's depth at every pixel, the box's over its footprint
        // (3 sigma plus 2 px), no floaters. In the SHADER's camera basis (from the view matrix, which orthogonalises Up):
        // the scene above is laid out along the camera's raw Up, so the wall plane is tilted in camera space and its depth
        // varies across the frame (a constant 6 put the gate's own map 5-10% off - MEASURED, first run).
        buf.CopyFromCPU(packed);
        await accel.SynchronizeAsync();
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var sRight, out var sUp, out var sFwd, out var sPos);
        var wallNormal = Vector3.Normalize(Vector3.Cross(right, up));
        var wallPoint = cam.Position + fwd * wallDepth;
        var boxCentre = cam.Position + fwd * boxDepth + up * (0.35f * halfW(boxDepth) * cam.Height / cam.Width);
        var rel = boxCentre - sPos;
        float bz = Vector3.Dot(rel, sFwd);
        float bu = cam.CenterX + cam.FocalX * Vector3.Dot(rel, sRight) / bz, bv = cam.CenterY - cam.FocalY * Vector3.Dot(rel, sUp) / bz;
        float boxRadiusPx = 3f * cam.FocalX * 0.12f * halfW(boxDepth) / bz + 2f;
        var map = new float[cam.Width * cam.Height];
        for (int y = 0; y < cam.Height; y++)
            for (int x = 0; x < cam.Width; x++)
            {
                float dx = x + 0.5f - bu, dy = y + 0.5f - bv;
                if (dx * dx + dy * dy <= boxRadiusPx * boxRadiusPx) { map[y * cam.Width + x] = bz; continue; }
                // Camera-space ray with z = 1, into the world; its hit on the wall plane, as camera depth.
                var dir = sRight * ((x + 0.5f - cam.CenterX) / cam.FocalX) + sUp * ((cam.CenterY - (y + 0.5f)) / cam.FocalY) + sFwd;
                float tHit = Vector3.Dot(wallPoint - sPos, wallNormal) / Vector3.Dot(dir, wallNormal);
                map[y * cam.Width + x] = tHit;   // dir has unit camera z, so the parameter IS the depth
            }
        using var mapBuf = accel.Allocate1D<float>(map.Length);
        mapBuf.CopyFromCPU(map);
        await accel.SynchronizeAsync();
        async Task<float[]> DepthSharesAsync(float scale)
        {
            trainer.ResetFloaterCensus(n);
            await trainer.AccumulateFloaterCensusAsync(buf, n, cam, 0.5f, 20f, 0.15f,
                new SplatTrainerGpu.CensusDepth(mapBuf, 0, cam.Width, cam.Height, scale, 1));
            var t = await trainer.ReadFloaterTotalsAsync(n);
            var share = new float[n];
            for (int i = 0; i < n; i++) share[i] = t[2 * i] > 0f ? t[2 * i + 1] / t[2 * i] : -1f;
            return share;
        }
        var own = s[opaqueFloater];   // the render's own surface, from the first census above
        var d = await DepthSharesAsync(1f);
        var agreement = await trainer.ReadDepthAgreementAsync();
        float dWallMax = 0f;
        for (int i = 0; i < wallCount; i++) if (d[i] >= 0f) dWallMax = MathF.Max(dWallMax, d[i]);
        double agreeAll = agreement.Bins.Sum(x => (double)x), agreeOne = agreement.Bins[5] / Math.Max(1.0, agreeAll);
        Console.WriteLine($"[TrainerGate] photo depth: opaque floater {d[opaqueFloater]:F4} (render's own surface {own:F4}); " +
            $"faint floater {d[floater]:F4}; wall max {dWallMax:F4}; box {d[box]:F4}; thin splat {d[thin]:F4}; agreement {agreement}");
        if (!(d[opaqueFloater] > 0.99f && own < 0.9f && d[floater] > 0.99f && dWallMax < 0.01f && d[box] < 0.01f
              && d[thin] >= 0f && d[thin] < 0.01f && agreement.Views == 1 && agreeOne > 0.5))
        {
            Console.WriteLine("[TrainerGate] FAIL: floater census against photo depth");
            return false;
        }
        // Red check: no map (scale 0) - the opaque floater must read the render's ~0.5 again.
        var noMap = await DepthSharesAsync(0f);
        if (noMap[opaqueFloater] > 0.9f)
        {
            Console.WriteLine($"[TrainerGate] FAIL: photo depth red check - with no map the opaque floater still reads {noMap[opaqueFloater]:F4}");
            return false;
        }
        Console.WriteLine($"[TrainerGate] photo depth PASS (red check: no map, opaque floater {noMap[opaqueFloater]:F4})");
        if (!await FreeSpaceGateAsync(cam, packed, n, mapBuf, wallCount, box, floater, opaqueFloater, thin)) return false;

        // Red check: with the faint splat no longer "in front" by the margin, the same assertion must fail.
        buf.CopyFromCPU(packed);
        await accel.SynchronizeAsync();
        var red = await SharesAsync(0.8f);
        if (red[floater] > 0.99f)
        {
            Console.WriteLine($"[TrainerGate] FAIL: floater census red check - at a 0.8 margin the faint splat still reads {red[floater]:F4}");
            return false;
        }
        Console.WriteLine($"[TrainerGate] floater census PASS (red check: at a 0.8 margin the faint splat reads {red[floater]:F4})");
        return true;
    }
}
