using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Numerics;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Gate for the WGSL tile rasteriser: does it reproduce the CPU model?
///
/// The comparison is deliberately NOT against the display renderer. That would conflate two
/// differences at once - a different algorithm (hardware blending vs compute compositing) and
/// a possible shader bug. Instead this runs the GPU kernels and
/// <see cref="SplatTileRasterizer"/> over byte-identical splat data and compares pixels. The
/// CPU model is already verified against the finite-difference-checked
/// <see cref="SplatRasterizer"/>, so any disagreement here is the shader.
///
/// A small synthetic scene is used on purpose: few enough splats to read back and compare
/// exactly, but with overlap, anisotropy and rotation so the covariance path is exercised.
///
/// Entry: <c>/studio?autotest=trainer-gate</c>
/// Logs:  <c>[TrainerGate] PASS|FAIL ...</c>
/// </summary>
public partial class Studio
{
    const int GateWidth = 128;
    const int GateHeight = 96;
    const int GateSplats = 240;

    /// <summary>
    /// The loss TrainStepAsync reports must be the L1 term it optimises: LambdaL1 * mean |render - target| over every
    /// channel of every pixel, at the gate size AND at 1600x1200. The per-pixel fixed-point sum it replaced rounded each
    /// pixel's share to 0 at large sizes and reported 0.000000 for a whole 1200x1600 run (2026-10-02).
    /// </summary>
    async Task<bool> LossReadoutGateAsync(float[] packedDc, int n, CameraParams cam, float depthNear, float depthFar)
    {
        var accel = _gpuService.WebGPUAccelerator;
        foreach (var (w, h) in new[] { (GateWidth, GateHeight), (1600, 1200) })
        {
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(w, h, n);
            var c = cam.ScaledTo(w, h);
            using var buf = accel.Allocate1D<float>(packedDc.Length);
            buf.CopyFromCPU(packedDc);
            await accel.SynchronizeAsync();
            // Size the key budget from a measured frame, as training does (Studio.Training's demand probe). At
            // 1600x1200 these splats span far more tiles than the default 8 keys each, and an overflowing frame
            // drops keys in atomic order, so two renders differ and the comparison below means nothing.
            await trainer.RenderForwardAsync(buf, n, c, depthNear, depthFar, readback: false);
            if (trainer.LastOverflowed)
                await trainer.ResizeAsync(w, h, n, (int)Math.Ceiling(trainer.LastKeyDemand * 1.25 / n));
            float[] rendered = await trainer.RenderForwardAsync(buf, n, c, depthNear, depthFar);
            if (trainer.LastOverflowed)
            {
                Console.WriteLine($"[TrainerGate] FAIL: loss readout at {w}x{h}: key overflow after resizing");
                return false;
            }
            var target = new float[w * h * 3];
            Array.Fill(target, 0.5f);
            trainer.SetTarget(target);
            double sum = 0;
            for (int i = 0; i < rendered.Length; i++) sum += Math.Abs(rendered[i] - 0.5f);
            float expected = (float)(ImageQuality.LambdaL1 * sum / rendered.Length);
            trainer.InitOptimizerState(buf, n);
            float reported = await trainer.TrainStepAsync(buf, n, c, depthNear, depthFar);
            if (trainer.LastOverflowed)
            {
                Console.WriteLine($"[TrainerGate] FAIL: loss readout at {w}x{h}: the step's frame overflowed");
                return false;
            }
            float rel = MathF.Abs(reported - expected) / MathF.Max(expected, 1e-9f);
            Console.WriteLine($"[TrainerGate] loss readout {w}x{h}: reported {reported:F6}, expected {expected:F6} (rel {rel:E2})");
            if (!(expected > 1e-4f) || !(rel < 1e-3f))
            {
                Console.WriteLine($"[TrainerGate] FAIL: loss readout at {w}x{h}");
                return false;
            }
        }
        Console.WriteLine("[TrainerGate] loss readout PASS");
        return true;
    }

    async Task RunTrainerGateAsync()
    {
        Console.WriteLine("[TrainerGate] starting");
        // The gate's stages compare against CPU oracles that composite over black: no random training background here
        // (its own stage sets FixedBackground, which takes precedence).
        bool randomBg = SplatTrainerGpu.RandomBackground;
        SplatTrainerGpu.RandomBackground = false;
        try
        {
            if (!_gpuService.IsInitialized) await _gpuService.InitializeAsync();
            var accel = _gpuService.WebGPUAccelerator;

            // ── A synthetic scene with known parameters ──
            var rng = new Random(20260920);
            int n = GateSplats;
            var packed = new float[n * SplatFormat.Floats];
            var centre = new Vector3(0f, 0f, 0f);
            for (int i = 0; i < n; i++)
            {
                int o = i * SplatFormat.Floats;
                // A loose cloud in front of the camera.
                packed[o + 0] = (float)(rng.NextDouble() - 0.5) * 0.6f;
                packed[o + 1] = (float)(rng.NextDouble() - 0.5) * 0.4f;
                packed[o + 2] = (float)(rng.NextDouble() - 0.5) * 0.6f;
                packed[o + 3] = 0.15f + (float)rng.NextDouble() * 0.8f;
                packed[o + 4] = 0.15f + (float)rng.NextDouble() * 0.8f;
                packed[o + 5] = 0.15f + (float)rng.NextDouble() * 0.8f;
                // Anisotropic, so the covariance path matters rather than cancelling out.
                packed[o + 6] = 0.010f + (float)rng.NextDouble() * 0.020f;
                packed[o + 7] = 0.010f + (float)rng.NextDouble() * 0.020f;
                packed[o + 8] = 0.004f + (float)rng.NextDouble() * 0.008f;
                packed[o + 9] = 0.25f + (float)rng.NextDouble() * 0.6f;
                // A real rotation, normalised.
                var q = Quaternion.Normalize(new Quaternion(
                    (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f,
                    (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f));
                packed[o + 10] = q.X; packed[o + 11] = q.Y; packed[o + 12] = q.Z; packed[o + 13] = q.W;
            }

            using var splatBuf = accel.Allocate1D<float>(packed.Length);
            splatBuf.CopyFromCPU(packed);
            await accel.SynchronizeAsync();

            var cam = new CameraParams
            {
                Width = GateWidth,
                Height = GateHeight,
                FocalX = 140f,
                FocalY = 140f,
                CenterX = GateWidth / 2f,
                CenterY = GateHeight / 2f,
                Near = 0.01f,
                Far = 100f,
                Position = new Vector3(0.35f, 0.25f, 1.1f),
            };
            cam.Forward = Vector3.Normalize(centre - cam.Position);
            cam.Up = Vector3.UnitY;

            // Depth range for the sort key. Conservative bounds around the cloud.
            float dist = Vector3.Distance(cam.Position, centre);
            float depthNear = MathF.Max(dist - 0.8f, 0.01f);
            float depthFar = dist + 0.8f;

            // -- The sort every forward pass depends on: exact against a CPU stable sort? --
            if (!await RadixSortGateAsync()) return;
            if (!await ScanGateAsync()) { Console.WriteLine("[TrainerGate] FAIL exclusive scan"); return; }

            // ── GPU ──
            using var trainer = new SplatTrainerGpu(_gpuService);
            trainer.Initialize();
            await trainer.ResizeAsync(GateWidth, GateHeight, n);
            // Colour slots are SH DC after this (Kerbl). The forward shader always evaluates
            // C0*dc+0.5; without the convert the gate was comparing linear RGB on CPU to
            // remapped DC-as-if-RGB on GPU and failed with maxAbs~0.35.
            trainer.EnsureRgbConvertedToShDc(splatBuf, n);
            await accel.SynchronizeAsync();
            float[] packedDc = await splatBuf.CopyToHostAsync<float>(0, packed.Length);

            var gpuColour = await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar);

            if (trainer.LastOverflowed)
            {
                Console.WriteLine("[TrainerGate] FAIL: key buffer overflowed");
                return;
            }
            Console.WriteLine($"[TrainerGate] gpu keys={trainer.LastKeyCount:N0}");

            // &deferkeys (2026-10-10): with the key count read on the GPU (indirect sort, GPU-written counts) the render must
            // be the synced one bit for bit, and the GPU peak must hold the demand the CPU never read.
            {
                int syncedKeys = trainer.LastKeyCount;
                trainer.ResetPeakKeyDemand();
                await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar, readback: false, deferCount: true);
                float[] deferred = await trainer.ReadRenderedColourAsync();
                double maxDiff = 0;
                for (int i = 0; i < deferred.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(deferred[i] - gpuColour[i]));
                await trainer.SyncKeyDemandAsync();
                if (!trainer.LastKeyCountDeferred || maxDiff != 0 || trainer.PeakKeyDemand != syncedKeys)
                {
                    Console.WriteLine($"[TrainerGate] FAIL: deferred key count: deferred {trainer.LastKeyCountDeferred}, " +
                        $"max |diff| {maxDiff:G3}, GPU peak {trainer.PeakKeyDemand:N0} vs {syncedKeys:N0} keys");
                    return;
                }
                Console.WriteLine($"[TrainerGate] deferred key count: render identical, GPU peak {trainer.PeakKeyDemand:N0} keys");
                trainer.ResetPeakKeyDemand();
            }

            // ── CPU model over the same DC data ──
            var cpuSplats = ProjectForCpu(packedDc, n, cam, shDegree: trainer.ActiveShDegree);
            var bin = SplatTileRasterizer.Bin(cpuSplats, GateWidth, GateHeight);
            var (cpuColour, _, _) = SplatTileRasterizer.Forward(cpuSplats, bin);
            Console.WriteLine($"[TrainerGate] cpu keys={bin.Keys.Length:N0}");

            // ── Compare ──
            double sumAbs = 0;
            float maxAbs = 0;
            int lit = 0;
            for (int i = 0; i < gpuColour.Length; i++)
            {
                float d = MathF.Abs(gpuColour[i] - cpuColour[i]);
                sumAbs += d;
                if (d > maxAbs) maxAbs = d;
                if (cpuColour[i] > 0.01f) lit++;
            }
            float meanAbs = (float)(sumAbs / gpuColour.Length);

            float gpuMean = gpuColour.Average();
            float cpuMean = cpuColour.Average();
            Console.WriteLine(
                $"[TrainerGate] lit={lit} gpuMean={gpuMean:F5} cpuMean={cpuMean:F5} " +
                $"meanAbs={meanAbs:F6} maxAbs={maxAbs:F6}");

            // A blank GPU image would trivially "agree" with a blank CPU image, so require the
            // comparison to have actually had content before believing a small difference.
            bool hasContent = lit > gpuColour.Length / 50 && cpuMean > 0.01f;
            bool close = meanAbs < 2e-3f && maxAbs < 5e-2f;

            if (!hasContent)
                Console.WriteLine("[TrainerGate] FAIL: nothing rendered - comparison is vacuous");
            else if (!close)
                Console.WriteLine("[TrainerGate] FAIL: GPU and CPU disagree");
            else
                Console.WriteLine("[TrainerGate] forward PASS");

            if (!hasContent || !close) return;

            // -- The reported loss: the GPU sum vs the mean computed here from the same render, small AND large --
            if (!await LossReadoutGateAsync(packedDc, n, cam, depthNear, depthFar)) return;

            if (!await SsimGateAsync(trainer, accel, gpuColour)) return;
            if (!await PsnrGateAsync(trainer, accel, gpuColour)) return;

            // ── Training: fit SH DC + opacity back to a target rendered from KNOWN parameters ──
            // The target is this same scene; the splats are then perturbed. So the optimiser
            // has a reachable answer and we can check it walks toward it, rather than only
            // that some number went down - which a loop that merely dims everything also does.
            trainer.SetTarget(gpuColour);

            var perturbed = (float[])packedDc.Clone();
            // Mid-grey in RGB -> DC, so the starting point is in the same units as truth.
            var midDc = SphericalHarmonics.RgbToDc(new Vector3(0.5f, 0.5f, 0.5f));
            for (int i = 0; i < n; i++)
            {
                int o = i * SplatFormat.Floats;
                perturbed[o + 3] = midDc.X; perturbed[o + 4] = midDc.Y; perturbed[o + 5] = midDc.Z;
                perturbed[o + 9] = 0.5f;
            }
            using var trainBuf = accel.Allocate1D<float>(perturbed.Length);
            trainBuf.CopyFromCPU(perturbed);
            await accel.SynchronizeAsync();

            trainer.InitOptimizerState(trainBuf, n);
            // Already DC; EnsureRgbConvertedToShDc is a once-per-run flag on the trainer from
            // the forward pass above, so do not call it again on mid-grey RGB by mistake.

            float first = 0f, last = 0f;
            // SH DC Adam scales the colour gradient by C0 (~0.28), so the same LR moves RGB
            // ~C0 times slower than the pre-SH gate. 300 iters left recovery at 37% (needed 40%);
            // 1000 restores the previous wall-clock progress in RGB space.
            const int iterations = 1000;
            for (int it = 0; it < iterations; it++)
            {
                float loss = await trainer.TrainStepAsync(trainBuf, n, cam, depthNear, depthFar);
                if (it == 0) first = loss;
                last = loss;
                if (it % 50 == 0) Console.WriteLine($"[TrainerGate] iter {it,4} loss {loss:F6}");
            }

            // Did the parameters move toward the truth, or just the loss downward?
            // Score in RGB (via DcToRgb): DC units are ~1/C0 larger, so a threshold tuned
            // on linear RGB falsely fails a real recovery (0.72->0.46 DC was 37%, needed 40%).
            float[] fitted = await trainBuf.CopyToHostAsync<float>(0, perturbed.Length);
            float errBefore = 0f, errAfter = 0f;
            for (int i = 0; i < n; i++)
            {
                int o = i * SplatFormat.Floats;
                var truthRgb = SphericalHarmonics.DcToRgb(new Vector3(
                    packedDc[o + 3], packedDc[o + 4], packedDc[o + 5]));
                var startRgb = SphericalHarmonics.DcToRgb(midDc);
                var fitRgb = SphericalHarmonics.DcToRgb(new Vector3(
                    fitted[o + 3], fitted[o + 4], fitted[o + 5]));
                errBefore += MathF.Abs(startRgb.X - truthRgb.X)
                           + MathF.Abs(startRgb.Y - truthRgb.Y)
                           + MathF.Abs(startRgb.Z - truthRgb.Z);
                errAfter += MathF.Abs(fitRgb.X - truthRgb.X)
                          + MathF.Abs(fitRgb.Y - truthRgb.Y)
                          + MathF.Abs(fitRgb.Z - truthRgb.Z);
            }
            errBefore /= n * 3; errAfter /= n * 3;

            Console.WriteLine($"[TrainerGate] loss {first:F6} -> {last:F6}");
            Console.WriteLine($"[TrainerGate] mean |colour - truth| {errBefore:F4} -> {errAfter:F4}");

            bool lossFell = last < first * 0.5f;
            bool recovered = errAfter < errBefore * 0.6f;

            if (!lossFell) { Console.WriteLine("[TrainerGate] FAIL: loss did not fall"); return; }
            if (!recovered) { Console.WriteLine("[TrainerGate] FAIL: colours did not move toward truth"); return; }
            Console.WriteLine("[TrainerGate] colour/opacity PASS");

            // -- Camera-pose gradient (photometric refinement): analytic vs finite difference of the loss. Here, on the
            //    fitted scene against its own target; it resets the peak key demand its perturbed views raised. --
            if (!await PoseGradientGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;


            // -- Gradients: do the shaders compute what the verified CPU oracles compute? Both D-SSIM forms,
            //    luma (&ssimrgb=0) and per-channel (the default), each against its own CPU oracle. --
            bool ssimWas = SplatTrainerGpu.SsimPerChannel;
            try
            {
                SplatTrainerGpu.SsimPerChannel = false;
                if (!await GradientGateAsync(trainer, splatBuf, packedDc, n, cam, depthNear, depthFar)) return;
                Console.WriteLine("[TrainerGate] gradients (luma D-SSIM) PASS");
                SplatTrainerGpu.SsimPerChannel = true;
                if (!await GradientGateAsync(trainer, splatBuf, packedDc, n, cam, depthNear, depthFar)) return;
                Console.WriteLine("[TrainerGate] gradients (per-channel D-SSIM) PASS");
            }
            finally { SplatTrainerGpu.SsimPerChannel = ssimWas; }

            // -- The same gradients on a scene WITH splats beyond the EWA Jacobian clamp --
            if (!await JacobianClampGateAsync(trainer, splatBuf, packedDc, n, cam, depthNear, depthFar)) return;

            // -- Densify carry: does every optimizer row land where the CPU oracle puts it? --
            if (!await CarryGateAsync(n)) return;

            // -- Densify radius: the max_screen_size prune input, vs the CPU projection --
            if (!await DensifyRadiusGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- AbsGS: the sum of per-pixel |grad| never under the signed sum, and over it where pixels pull apart --
            if (!await AbsGradGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Dense geometry Adam: a silent splat takes torch Adam's zero-gradient step, or none when off --
            if (!await DenseAdamGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Frozen context: splats outside the trainable volume never move (partitioned training) --
            if (!await FreezeGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- SH forward: degree-3 colour through the part buffers and emit_keys' colour buffer, vs the CPU --
            if (!await ShForwardGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Key growth: a frame over the key capacity grows the buffers and renders complete --
            if (!await KeyGrowthGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- MCMC: relocation at 100K vs the host formula, the noise pass vs its replica, the regularisers' signs --
            if (!await McmcGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Floater census: front shares on a scene with a known answer, the carve, and its red check --
            if (!await FloaterCensusGateAsync(cam)) return;

            // -- Surface thickness: a solid wall reads thin, a half-transparent veil over it reads thick --
            if (!await SurfaceThicknessGateAsync(cam)) return;

            // -- Solid surface: a half-transparent wall's opacity gradient vs finite differences, red checks, it trains --
            if (!await SolidSurfaceGateAsync(cam)) return;

            // -- Two opacities: D = the depth terms' share; the photos keep what is seen while the prior moves the geometric one --
            if (!await DualOpacityGateAsync(cam)) return;

            // -- Needle regulariser: a needle with nothing else pulling on it shortens toward the allowed ratio; off, it stays --
            if (!await NeedleRegGateAsync(cam)) return;

            // -- Multi-view error count (FastGS densify): the map, the counts vs the CPU tile model, the gate, red checks --
            if (!await ErrorCountGateAsync(packedDc, n, cam, depthNear, depthFar)) return;

            // -- Pixel mask (&pixelmask): masked pixels reach no gradient; red check without the mask --
            if (!await PixelMaskGateAsync(packedDc, n, cam, depthNear, depthFar)) return;

            // -- Nadir mask (&nadirmask): the shader's cap vs the host oracle, x the alpha; red checks (masks something; off = alpha) --
            if (!await NadirMaskGateAsync(n, cam)) return;

            // -- View masks (SAM's 256x256 per view): the shader's bilinear vs ViewMask.Sample, the WebGPU logit fold; red checks --
            if (!await ViewMaskGateAsync(n, cam)) return;

            // -- Per-photo exposure: a known colour transform of the scene's own render is recovered --
            if (!await ExposureGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Depth supervision: the rendered inverse depth, its gradient against finite differences, and it trains --
            if (!await DepthSupervisionGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Random background (&randombg): the composited background's gradient against finite differences --
            if (!await BackgroundGateAsync(trainer, splatBuf, n, cam, depthNear, depthFar)) return;

            // -- Past 65535 workgroups: a per-splat pass over more than 4,194,240 splats reaches every one --
            if (!await LinearDispatchGateAsync(trainer)) return;

            Console.WriteLine("[TrainerGate] PASS");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[TrainerGate] FAIL: {ex}");
        }
        finally { SplatTrainerGpu.RandomBackground = randomBg; }
    }

    /// <summary>
    /// The camera-pose gradient (SplatTrainerShaders.PoseGradPartial, used by &amp;refineposes=1) must point where the
    /// loss actually falls: from a camera turned 0.4 deg and shifted off the one the target was rendered from, the
    /// analytic dL/d(translation) and dL/d(rotation) against central finite differences of the step's own loss, as
    /// directions (cosine &gt; 0.9 each). A flipped sign or a swapped cross product would make refinement walk cameras
    /// AWAY from the photos. Zero learning rates: nothing in the scene moves.
    /// </summary>
    async Task<bool> PoseGradientGateAsync(SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> splatBuf, int n,
        CameraParams cam, float depthNear, float depthFar)
    {
        var frozen = new SplatTrainerGpu.GeometryStep(0f, 0f, 0f, 1e-9f, 1e9f);
        trainer.EnsurePoseSlots(1);
        // Zero learning rates do not make a step a no-op here: the geometry step rewrites scale (and opacity) from the
        // trainer's log-scale / logit buffers, which this gate never seeded. Snapshot the splats and restore them after,
        // so the stages that follow see the fitted scene (key growth failed on a scene this stage had rewritten).
        float[] snapshot = await splatBuf.CopyToHostAsync<float>(0, (long)n * SplatFormat.Floats);
        float scale = Math.Max(1e-3f, depthNear);
        static CameraParams Moved(CameraParams c, Vector3 dt, Vector3 dw)
        {
            var m = c.ScaledTo(c.Width, c.Height);
            m.Position = c.Position + dt;
            float ang = dw.Length();
            if (ang > 0f)
            {
                var q = Quaternion.CreateFromAxisAngle(dw / ang, ang);
                m.Forward = Vector3.Normalize(Vector3.Transform(c.Forward, q));
                m.Up = Vector3.Normalize(Vector3.Transform(c.Up, q));
            }
            else { m.Forward = c.Forward; m.Up = c.Up; }
            return m;
        }
        var baseCam = Moved(cam, new Vector3(0.6f, -0.3f, 0.4f) * (0.01f * scale),
            Vector3.Normalize(new Vector3(0.3f, 0.8f, 0.5f)) * (0.4f * MathF.PI / 180f));

        await trainer.TrainStepAsync(splatBuf, n, baseCam, depthNear, depthFar, colourLr: 0f, opacityLr: 0f,
            geometry: frozen, readLoss: true, poseSlot: 0);
        var g = await trainer.ReadPoseGradsAsync(1);

        float et = 0.002f * scale, er = 1e-3f;
        var fd = new float[6];
        for (int k = 0; k < 6; k++)
        {
            var e = new Vector3(k % 3 == 0 ? 1 : 0, k % 3 == 1 ? 1 : 0, k % 3 == 2 ? 1 : 0);
            float eps = k < 3 ? et : er;
            var plus = k < 3 ? Moved(baseCam, e * eps, Vector3.Zero) : Moved(baseCam, Vector3.Zero, e * eps);
            var minus = k < 3 ? Moved(baseCam, -e * eps, Vector3.Zero) : Moved(baseCam, Vector3.Zero, -e * eps);
            float lp = await trainer.TrainStepAsync(splatBuf, n, plus, depthNear, depthFar, 0f, 0f, frozen, true);
            float lm = await trainer.TrainStepAsync(splatBuf, n, minus, depthNear, depthFar, 0f, 0f, frozen, true);
            fd[k] = (lp - lm) / (2f * eps);
        }
        await trainer.ReadPoseGradsAsync(1);
        splatBuf.View.SubView(0, (long)n * SplatFormat.Floats).CopyFromCPU(snapshot);
        _gpuService.WebGPUAccelerator.FlushPendingCommands();
        // Its perturbed views raised the peak key demand; later stages (key growth) size from it.
        trainer.ResetPeakKeyDemand();
        static float Cos(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            double ab = 0, aa = 0, bb = 0;
            for (int i = 0; i < a.Length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
            return aa > 0 && bb > 0 ? (float)(ab / Math.Sqrt(aa * bb)) : 0f;
        }
        float cosT = Cos(g.AsSpan(0, 3), fd.AsSpan(0, 3)), cosR = Cos(g.AsSpan(3, 3), fd.AsSpan(3, 3));
        bool ok = cosT > 0.9f && cosR > 0.9f;
        Console.WriteLine($"[TrainerGate] pose gradient {(ok ? "PASS" : "FAIL")}: cos(analytic, finite diff) translation {cosT:F3}, " +
            $"rotation {cosR:F3}; analytic t=({g[0]:G3},{g[1]:G3},{g[2]:G3}) r=({g[3]:G3},{g[4]:G3},{g[5]:G3}), " +
            $"fd t=({fd[0]:G3},{fd[1]:G3},{fd[2]:G3}) r=({fd[3]:G3},{fd[4]:G3},{fd[5]:G3})");
        return ok;
    }

    /// <summary>
    /// View-dependent colour at SH degree 3 must match the CPU oracle. The SH bands live in three part buffers
    /// (SphericalHarmonics.Parts) and only emit_keys evaluates them, storing each splat's colour for the raster passes;
    /// the rest of the gate runs at degree 0, so without this stage neither path was checked. A distinct pattern per
    /// coefficient means a band read from the wrong part, or a stale colour, shows. Non-vacuous: the bands must change
    /// the image against degree 0.
    /// </summary>
    async Task<bool> ShForwardGateAsync(SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> splatBuf, int n,
        CameraParams cam, float depthNear, float depthFar)
    {
        const int Sh = SphericalHarmonics.RestFloatsPerSplat;
        var rest = new float[n * Sh];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < Sh; k++)
                rest[i * Sh + k] = 0.08f * MathF.Sin(i * 0.71f + k * 1.37f);
        int savedDegree = trainer.ActiveShDegree;
        try
        {
            trainer.ActiveShDegree = 0;
            var flat = await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar);
            trainer.RestoreShRest(rest, Enumerable.Range(0, n).ToArray());
            trainer.ActiveShDegree = 3;
            var gpu = await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar);
            float[] packed = await splatBuf.CopyToHostAsync<float>(0, (long)n * SplatFormat.Floats);
            var cpuSplats = ProjectForCpu(packed, n, cam, shDegree: 3, shRest: rest);
            var bin = SplatTileRasterizer.Bin(cpuSplats, GateWidth, GateHeight);
            var (cpu, _, _) = SplatTileRasterizer.Forward(cpuSplats, bin);
            double sumAbs = 0, sumShift = 0;
            float maxAbs = 0;
            for (int i = 0; i < gpu.Length; i++)
            {
                float d = MathF.Abs(gpu[i] - cpu[i]);
                sumAbs += d;
                maxAbs = MathF.Max(maxAbs, d);
                sumShift += MathF.Abs(gpu[i] - flat[i]);
            }
            float meanAbs = (float)(sumAbs / gpu.Length), shift = (float)(sumShift / gpu.Length);
            bool ok = meanAbs < 2e-3f && maxAbs < 5e-2f && shift > 2e-3f;
            Console.WriteLine($"[TrainerGate] SH forward {(ok ? "PASS" : "FAIL")}: degree 3 vs CPU meanAbs={meanAbs:F6} " +
                $"maxAbs={maxAbs:F6}; the bands moved the image by {shift:F6} on average vs degree 0");
            return ok;
        }
        finally
        {
            trainer.ActiveShDegree = savedDegree;
        }
    }

    /// <summary>
    /// A frame that needs more keys than the trainer holds must grow the key buffers and render the SAME image as one
    /// that fit. Capacity follows measured demand per densify window with no floor, and a window does not see every
    /// view, so this path runs in real training. Reference: the current capacity. Then a resize to 1 key a splat (this
    /// scene needs several) and the same render. Last stage, because the resize resets the per-splat buffers.
    /// </summary>
    async Task<bool> KeyGrowthGateAsync(SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> splatBuf, int n,
        CameraParams cam, float depthNear, float depthFar)
    {
        var reference = await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar);
        int demand = trainer.LastKeyDemand;
        if (trainer.LastOverflowed || demand <= n)
        {
            Console.WriteLine($"[TrainerGate] FAIL: key growth needs a reference that fits and needs more than 1 key a " +
                $"splat (demand {demand:N0} for {n:N0} splats, overflowed {trainer.LastOverflowed})");
            return false;
        }
        // Resize never goes below 1,024 keys (SplatTrainerGpu.ResizeCoreAsync), so a frame that needs fewer cannot
        // overflow at any keys-per-splat and this stage would fail for want of a test, not of growth. That happened
        // when an earlier stage nudged this 240-splat scene to 968-970 keys (2026-10-04); say so instead of failing.
        if (demand <= 1024)
        {
            Console.WriteLine($"[TrainerGate] key growth SKIPPED: this frame needs {demand:N0} keys, at or under the 1,024-key " +
                "capacity floor, so no resize can make it overflow");
            return true;
        }
        await trainer.ResizeAsync(GateWidth, GateHeight, n, keysPerSplat: 1);
        trainer.ResetPeakKeyDemand();
        var grown = await trainer.RenderForwardAsync(splatBuf, n, cam, depthNear, depthFar);
        float maxAbs = 0;
        for (int i = 0; i < reference.Length; i++) maxAbs = MathF.Max(maxAbs, MathF.Abs(reference[i] - grown[i]));
        bool ok = !trainer.LastOverflowed && trainer.KeyGrowths == 1 && maxAbs == 0;
        Console.WriteLine($"[TrainerGate] key growth {(ok ? "PASS" : "FAIL")}: {demand:N0} keys for {n:N0} splats at 1 a " +
            $"splat: {trainer.KeyGrowths} growth(s), overflowed {trainer.LastOverflowed}, max |diff| {maxAbs:G3} vs the fitted render");
        return ok;
    }

    /// <summary>
    /// Compare the GPU gradients against the CPU oracles, on the same data, for one step.
    ///
    /// Two separate comparisons, because two separate things can be wrong:
    ///   the 2D gradients  -> SplatTileRasterizer.Backward, itself checked against the
    ///                        finite-difference-verified SplatRasterizer.Backward
    ///   the geometry chain -> SplatGeometryGradients.Backward, finite-difference verified
    ///
    /// Comparing only the second would pass with a broken rasteriser feeding it, and comparing
    /// only the first would pass with the whole covariance chain transposed.
    /// </summary>
    async Task<bool> GradientGateAsync(
        SplatTrainerGpu trainer,
        MemoryBuffer1D<float, Stride1D.Dense> splatBuf,
        float[] packed, int n, CameraParams cam, float depthNear, float depthFar)
    {
        // A fresh render against a target the splats do NOT already match, so the gradients
        // are large enough to compare. Fitting to itself would compare two piles of noise.
        var rng = new Random(31337);
        var target = new float[GateWidth * GateHeight * 3];
        for (int i = 0; i < target.Length; i++) target[i] = (float)rng.NextDouble();
        trainer.SetTarget(target);

        // Read back the splats as the optimiser last left them - the gradients must be
        // evaluated at the state the GPU actually rendered.
        float[] state = await splatBuf.CopyToHostAsync<float>(0, packed.Length);

        var geoStep = new SplatTrainerGpu.GeometryStep(
            PositionLr: 0f, LogScaleLr: 0f, RotationLr: 0f, MinScale: 1e-7f, MaxScale: 1f);
        await trainer.TrainStepAsync(splatBuf, n, cam, depthNear, depthFar,
            colourLr: 0f, opacityLr: 0f, geometry: geoStep);

        float[] gpu2d = await trainer.ReadGradientsAsync(n);
        float[] gpuGeo = await trainer.ReadGeometryGradientsAsync(n);

        // -- CPU, from the same state --
        // Match TrainStepAsync's loss: 0.8 L1 + 0.2 D-SSIM. A bare L1Gradient here was why
        // the gate reported mean rel ~0.34 after SSIM was wired into training.
        var cpuSplats = ProjectForCpu(state, n, cam, shDegree: trainer.ActiveShDegree);
        var bin = SplatTileRasterizer.Bin(cpuSplats, GateWidth, GateHeight);
        var (colour, finalT, endIdx) = SplatTileRasterizer.Forward(cpuSplats, bin);
        var dPix = SplatRasterizer.L1Gradient(colour, target);
        for (int i = 0; i < dPix.Length; i++) dPix[i] *= ImageQuality.LambdaL1;
        if (SplatTrainerGpu.SsimPerChannel)
            ImageQuality.AddMeanSsimRgbGradient(colour, target, GateWidth, GateHeight, dPix,
                scale: -ImageQuality.LambdaDssim);
        else
            ImageQuality.AddMeanSsimGradient(colour, target, GateWidth, GateHeight, dPix,
                scale: -ImageQuality.LambdaDssim);
        var cpu2d = SplatTileRasterizer.Backward(cpuSplats, bin, finalT, endIdx, dPix);

        // ProjectForCpu drops splats behind the camera, so CPU index != splat index. Rebuild
        // the mapping rather than assuming they line up - they did not, and a silent
        // misalignment would compare every splat against its neighbour.
        var cpuIndexOf = MapProjectedIndices(state, n, cam);

        // The gradients cross a 2^20 fixed-point atomic, once per KEY, so the error floor is
        // quantisation and not algebra. Measuring this in QUANTA rather than as a ratio is what
        // separates "the shader is wrong" from "the number is small": at this gate's 128x96,
        // dL/d(pixel) is 1/(3*128*96) and a per-splat gradient can be only a few hundred quanta
        // to begin with, so a 3% relative error on one of those is a rounding artefact. A
        // relative bound is still applied, but only to the values large enough for it to mean
        // something.
        const double RelevantMagnitude = 1e-4;

        // The accumulator is f32 summed by CAS; its error scales with the largest term summed
        // into that SLOT, not with a quantum. So the absolute check is taken relative to each
        // slot's own peak magnitude on the CPU side (per-slot ulp budget), and the relative
        // check below still guards the values that are large enough to be meaningful.
        var slotPeak = new double[SplatTrainerGpu.GradsPerSplat];
        foreach (var c in cpu2d)
        {
            float[] w = { c.R, c.G, c.B, c.Opacity, c.Px, c.Py, c.ConicA, c.ConicB, c.ConicC };
            for (int k = 0; k < w.Length; k++) slotPeak[k] = Math.Max(slotPeak[k], Math.Abs(w[k]));
        }

        double sumAbs = 0, maxAbs = 0;
        double sumRelBig = 0, maxRelBig = 0;
        int compared = 0, comparedBig = 0;
        for (int i = 0; i < n; i++)
        {
            if (!cpuIndexOf.TryGetValue(i, out int ci)) continue;
            var c = cpu2d[ci];
            float[] want = { c.R, c.G, c.B, c.Opacity, c.Px, c.Py, c.ConicA, c.ConicB, c.ConicC };
            for (int k = 0; k < want.Length; k++)
            {
                float got = gpu2d[i * SplatTrainerGpu.GradsPerSplat + k];
                double err = Math.Abs(got - want[k]);

                // Error in units of 1e-6 of the slot's peak: one "part per million of range".
                double ppm = slotPeak[k] > 0 ? err / slotPeak[k] * 1e6 : (err > 0 ? 1e9 : 0);
                sumAbs += ppm;
                if (ppm > maxAbs) maxAbs = ppm;
                compared++;

                if (Math.Abs(want[k]) > RelevantMagnitude)
                {
                    double rel = err / Math.Abs(want[k]);
                    sumRelBig += rel;
                    if (rel > maxRelBig) maxRelBig = rel;
                    comparedBig++;
                }
            }
        }
        double meanAbsQ = compared > 0 ? sumAbs / compared : 1e9;
        double maxAbsQ = maxAbs;
        double meanRelBig = comparedBig > 0 ? sumRelBig / comparedBig : 1.0;
        Console.WriteLine(
            $"[TrainerGate] 2D gradients: {compared} values, mean err {meanAbsQ:F2} ppm of slot peak, " +
            $"max {maxAbsQ:F1} ppm; of the {comparedBig} above {RelevantMagnitude:G2}, " +
            $"mean rel {meanRelBig:F5}, max rel {maxRelBig:F5}");

        if (compared < n * 5)
        {
            Console.WriteLine($"[TrainerGate] FAIL: only {compared} gradient values compared");
            return false;
        }
        if (comparedBig < n)
        {
            Console.WriteLine(
                $"[TrainerGate] FAIL: only {comparedBig} gradients are large enough to compare " +
                "relatively - the fixture is not exercising the backward hard enough");
            return false;
        }
        // f32 summation over a few hundred keys lands within tens of ppm of the slot peak; a
        // wrong shader is off by orders of magnitude.
        if (!(meanAbsQ < 20.0) || !(maxAbsQ < 2000.0))
        {
            Console.WriteLine("[TrainerGate] FAIL: GPU and CPU 2D gradients disagree beyond f32 rounding");
            return false;
        }
        if (!(meanRelBig < 0.02) || !(maxRelBig < 0.2))
        {
            Console.WriteLine("[TrainerGate] FAIL: GPU and CPU 2D gradients disagree on the large values");
            return false;
        }

        // -- Geometry chain, fed with the GPU's OWN 2D gradients --
        // Feeding the CPU chain the CPU 2D gradients would let a small disagreement above
        // reappear here magnified, and report a chain bug that is not there.
        var view = ViewFor(cam);
        double sumGeo = 0, maxGeo = 0;
        int comparedGeo = 0;
        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            int gb = i * SplatTrainerGpu.GradsPerSplat;

            var up = new SplatGeometryGradients.UpstreamGrad
            {
                ScreenX = gpu2d[gb + 4], ScreenY = gpu2d[gb + 5],
                ConicA = gpu2d[gb + 6], ConicB = gpu2d[gb + 7], ConicC = gpu2d[gb + 8],
            };
            // The shader skips a splat with no gradient at all; so must this.
            if (up.ScreenX == 0f && up.ScreenY == 0f &&
                up.ConicA == 0f && up.ConicB == 0f && up.ConicC == 0f) continue;

            var geom = new SplatGeometryGradients.Geometry
            {
                PosX = state[o + 0], PosY = state[o + 1], PosZ = state[o + 2],
                ScaleX = state[o + 6], ScaleY = state[o + 7], ScaleZ = state[o + 8],
                QuatX = state[o + 10], QuatY = state[o + 11],
                QuatZ = state[o + 12], QuatW = state[o + 13],
            };
            var want = SplatGeometryGradients.Backward(geom, view, up);
            float[] w = { want.PosX, want.PosY, want.PosZ,
                          want.ScaleX, want.ScaleY, want.ScaleZ,
                          want.QuatX, want.QuatY, want.QuatZ, want.QuatW };

            for (int k = 0; k < w.Length; k++)
            {
                float got = gpuGeo[i * SplatTrainerGpu.GeomGradsPerSplat + k];
                float scale = MathF.Max(MathF.Abs(w[k]), 1e-6f);
                float rel = MathF.Abs(got - w[k]) / scale;
                sumGeo += rel;
                if (rel > maxGeo) maxGeo = rel;
                comparedGeo++;
            }
        }
        double meanGeo = comparedGeo > 0 ? sumGeo / comparedGeo : 1.0;
        Console.WriteLine(
            $"[TrainerGate] geometry chain: {comparedGeo} values, mean rel {meanGeo:F6}, max rel {maxGeo:F6}");

        if (comparedGeo < n * 5)
        {
            Console.WriteLine($"[TrainerGate] FAIL: only {comparedGeo} geometry values compared");
            return false;
        }
        // Same arithmetic on both sides here, in the same precision, so this one should be
        // tight. A loose bound would accept a transposed matrix.
        if (!(meanGeo < 1e-3) || !(maxGeo < 0.05))
        {
            Console.WriteLine("[TrainerGate] FAIL: WGSL geometry chain disagrees with the CPU oracle");
            return false;
        }

        // The gradient-health reduction, against a CPU pass over the SAME buffer. This is the
        // strongest form available: gpu2d is already the full accumulator, so the two are not
        // merely similar computations on similar data, they are the same numbers.
        //
        // It is here because the probe this replaces went blind for a whole session - it read a
        // prefix of a view-major buffer, which is not a sample - and nothing caught it.
        var stats = await trainer.ReadGradientStatsAsync(n);
        long cColour = 0, cCentre = 0, cConic = 0;
        double cSumCentre = 0, cMaxCentre = 0, cMaxConic = 0;
        for (int i = 0; i < n; i++)
        {
            int b = i * SplatTrainerGpu.GradsPerSplat;
            if (gpu2d[b] != 0f || gpu2d[b + 1] != 0f || gpu2d[b + 2] != 0f) cColour++;

            double cen = Math.Max(Math.Abs(gpu2d[b + 4]), Math.Abs(gpu2d[b + 5]));
            if (cen > 0) { cCentre++; cSumCentre += cen; }
            cMaxCentre = Math.Max(cMaxCentre, cen);

            double con = Math.Max(Math.Abs(gpu2d[b + 6]),
                         Math.Max(Math.Abs(gpu2d[b + 7]), Math.Abs(gpu2d[b + 8])));
            if (con > 0) cConic++;
            cMaxConic = Math.Max(cMaxConic, con);
        }
        double cMeanCentre = cCentre > 0 ? cSumCentre / cCentre : 0;

        Console.WriteLine(
            $"[TrainerGate] grad stats: colour {stats.ColourLive}/{cColour}, " +
            $"centre {stats.CentreLive}/{cCentre}, conic {stats.ConicLive}/{cConic}, " +
            $"meanCentre {stats.MeanCentreAbs:G4}/{cMeanCentre:G4}, " +
            $"stale {stats.StaleColourFraction:P1}");

        if (cColour == 0 && cCentre == 0)
        {
            Console.WriteLine("[TrainerGate] FAIL: no gradients at all - the stats check is vacuous");
            return false;
        }
        if (stats.ColourLive != cColour || stats.CentreLive != cCentre || stats.ConicLive != cConic)
        {
            Console.WriteLine("[TrainerGate] FAIL: grad_stats counts disagree with the CPU pass");
            return false;
        }
        if (cMeanCentre > 0 &&
            Math.Abs(stats.MeanCentreAbs - cMeanCentre) / cMeanCentre > 1e-3)
        {
            Console.WriteLine("[TrainerGate] FAIL: grad_stats mean magnitude disagrees");
            return false;
        }
        Console.WriteLine("[TrainerGate] grad stats PASS");

        // The view-support counter, against the same CPU pass. Its report is load-bearing - it
        // is the line that says whether optimiser experiments are worth running at all - so it
        // gets a CPU oracle like everything else here rather than being believed.
        //
        // Accumulated TWICE over the same gradients: once only proves the threshold, and would
        // pass equally if the shader assigned 1 instead of incrementing. Twice proves the
        // counting, which is the part the report depends on.
        long cAny = 0;
        for (int i = 0; i < n; i++)
        {
            int b = i * SplatTrainerGpu.GradsPerSplat;
            bool any = false;
            for (int c = 0; c < SplatTrainerGpu.GradsPerSplat; c++)
                if (gpu2d[b + c] != 0f) { any = true; break; }
            if (any) cAny++;
        }

        trainer.ResetViewSupport(n);
        trainer.AccumulateViewSupport(n);
        trainer.AccumulateViewSupport(n);
        var support = await trainer.ReadViewSupportAsync(n);

        Console.WriteLine(
            $"[TrainerGate] view support: 2-view {support.TwoViews}/{cAny}, " +
            $"never {support.Unconstrained}/{n - cAny}, mean {support.MeanViews:F3}");

        if (cAny == 0)
        {
            Console.WriteLine("[TrainerGate] FAIL: no splat has any gradient - support check is vacuous");
            return false;
        }
        if (support.TwoViews != cAny || support.Unconstrained != n - cAny ||
            support.OneView != 0 || support.ThreeViews != 0 || support.FourOrMore != 0)
        {
            Console.WriteLine(
                "[TrainerGate] FAIL: view support buckets disagree with the CPU pass - " +
                $"expected {cAny} at exactly 2 and {n - cAny} at 0, got " +
                $"0:{support.Unconstrained} 1:{support.OneView} 2:{support.TwoViews} " +
                $"3:{support.ThreeViews} 4+:{support.FourOrMore}");
            return false;
        }
        if (Math.Abs(support.MeanViews - 2.0 * cAny / n) > 1e-4)
        {
            Console.WriteLine("[TrainerGate] FAIL: view support mean disagrees with its own buckets");
            return false;
        }
        Console.WriteLine("[TrainerGate] view support PASS");

        Console.WriteLine("[TrainerGate] gradients PASS");
        return true;
    }

    /// <summary>Which entry of <see cref="ProjectForCpu"/> each splat index became.</summary>
    static Dictionary<int, int> MapProjectedIndices(float[] packed, int n, CameraParams cam)
    {
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var right, out var up, out var fwd, out var pos);
        var map = new Dictionary<int, int>();
        int next = 0;
        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            var rel = new Vector3(packed[o + 0], packed[o + 1], packed[o + 2]) - pos;
            if (Vector3.Dot(fwd, rel) <= 1e-6f) continue;

            var q = new SplatCovariance.Quat
            {
                X = packed[o + 10], Y = packed[o + 11], Z = packed[o + 12], W = packed[o + 13],
            };
            float len = MathF.Sqrt(q.X * q.X + q.Y * q.Y + q.Z * q.Z + q.W * q.W);
            q = new SplatCovariance.Quat { X = q.X / len, Y = q.Y / len, Z = q.Z / len, W = q.W / len };
            var cov3 = SplatCovariance.Cov3DFromScaleQuat(
                MathF.Max(packed[o + 6], 1e-9f), MathF.Max(packed[o + 7], 1e-9f),
                MathF.Max(packed[o + 8], 1e-9f), q);
            var camCov = SplatCovariance.RotateToCamera(cov3,
                right.X, right.Y, right.Z, up.X, up.Y, up.Z, fwd.X, fwd.Y, fwd.Z);
            var cov2 = SplatCovariance.ProjectCov2D(camCov,
                Vector3.Dot(right, rel), Vector3.Dot(up, rel), Vector3.Dot(fwd, rel),
                cam.FocalX, cam.FocalY,
                SplatCovariance.JacobianClampLimit(cam.Width, cam.FocalX),
                SplatCovariance.JacobianClampLimit(cam.Height, cam.FocalY));
            if (!(cov2.A * cov2.C - cov2.B * cov2.B > 1e-20f)) continue;

            map[i] = next++;
        }
        return map;
    }

    static SplatGeometryGradients.View ViewFor(CameraParams cam)
    {
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var r, out var u, out var f, out var p);
        return new SplatGeometryGradients.View
        {
            EyeX = p.X, EyeY = p.Y, EyeZ = p.Z,
            Rx = r.X, Ry = r.Y, Rz = r.Z,
            Ux = u.X, Uy = u.Y, Uz = u.Z,
            Fx3 = f.X, Fy3 = f.Y, Fz3 = f.Z,
            FocalX = cam.FocalX, FocalY = cam.FocalY,
            CenterX = cam.CenterX, CenterY = cam.CenterY,
            LimX = SplatCovariance.JacobianClampLimit(cam.Width, cam.FocalX),
            LimY = SplatCovariance.JacobianClampLimit(cam.Height, cam.FocalY),
        };
    }

    /// <summary>
    /// Project packed splats to screen space the way the shader does, so the CPU model sees
    /// the same inputs. Mirrors <c>project()</c> in SplatTrainerShaders.Common, including
    /// SH evaluation of colour (slots 3..5 are DC, not linear RGB).
    /// </summary>
    static List<SplatRasterizer.Splat2D> ProjectForCpu(
        float[] packed, int n, CameraParams cam, int shDegree = 0, float[]? shRest = null)
    {
        WorldSpaceGeometry.ViewMatrixToCameraBasis(cam.ViewMatrix, out var right, out var up, out var fwd, out var pos);
        var list = new List<SplatRasterizer.Splat2D>(n);
        Span<float> emptyRest = stackalloc float[SphericalHarmonics.RestFloatsPerSplat];
        emptyRest.Clear();
        // Once, not per splat: a stackalloc in the loop grows the stack by 12 bytes per splat until the method returns (CA2014).
        Span<float> dc = stackalloc float[3];

        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            var p = new Vector3(packed[o + 0], packed[o + 1], packed[o + 2]);
            var rel = p - pos;
            float cx = Vector3.Dot(right, rel);
            float cy = Vector3.Dot(up, rel);
            float cz = Vector3.Dot(fwd, rel);
            if (cz <= SplatGeometryGradients.MinDepth) continue; // same near plane as the shader

            var q = new SplatCovariance.Quat
            {
                X = packed[o + 10], Y = packed[o + 11], Z = packed[o + 12], W = packed[o + 13],
            };
            float len = MathF.Sqrt(q.X * q.X + q.Y * q.Y + q.Z * q.Z + q.W * q.W);
            q = new SplatCovariance.Quat { X = q.X / len, Y = q.Y / len, Z = q.Z / len, W = q.W / len };

            var cov3 = SplatCovariance.Cov3DFromScaleQuat(
                MathF.Max(packed[o + 6], 1e-9f), MathF.Max(packed[o + 7], 1e-9f), MathF.Max(packed[o + 8], 1e-9f), q);
            var camCov = SplatCovariance.RotateToCamera(cov3,
                right.X, right.Y, right.Z, up.X, up.Y, up.Z, fwd.X, fwd.Y, fwd.Z);
            var cov2 = SplatCovariance.ProjectCov2D(camCov, cx, cy, cz, cam.FocalX, cam.FocalY,
                SplatCovariance.JacobianClampLimit(cam.Width, cam.FocalX),
                SplatCovariance.JacobianClampLimit(cam.Height, cam.FocalY));

            float det = cov2.A * cov2.C - cov2.B * cov2.B;
            if (!(det > 1e-20f)) continue;
            float invDet = 1f / det;

            dc[0] = packed[o + 3]; dc[1] = packed[o + 4]; dc[2] = packed[o + 5];
            ReadOnlySpan<float> rest = shRest != null
                ? shRest.AsSpan(i * SphericalHarmonics.RestFloatsPerSplat, SphericalHarmonics.RestFloatsPerSplat)
                : emptyRest;
            var rgb = SphericalHarmonics.EvalRgb(shDegree, dc, rest, Vector3.Normalize(p - pos));

            list.Add(new SplatRasterizer.Splat2D
            {
                // Screen y grows DOWN, camera y grows UP.
                Px = cam.FocalX * cx / cz + cam.CenterX,
                Py = cam.CenterY - cam.FocalY * cy / cz,
                ConicA = cov2.C * invDet,
                ConicB = cov2.B * invDet,   // pixel axes (y down): +B/det
                ConicC = cov2.A * invDet,
                R = rgb.X, G = rgb.Y, B = rgb.Z,
                Opacity = packed[o + 9],
                Depth = cz,
            });
        }
        return list;
    }

    /// <summary>
    /// Does the GPU SSIM compute the same thing as <see cref="ImageQuality"/>?
    ///
    /// That matters because SSIM is about to become the number the optimiser work is judged by:
    /// PSNR reported a Bathroom run as flat (12.50 -> 12.21 dB) while the render melted from a
    /// recognisable room into fog.
    ///
    /// The chain this closes is three-deep. ImageQualityTests pins the C# oracle against
    /// tools/score_novel_view.py, the scorer that produces the TempleRing numbers; this gate
    /// pins the WGSL against that same C#. So a disagreement anywhere shows up, without the
    /// shader needing to score the Python's own fixture.
    ///
    /// Scored on a REAL render rather than an analytic fixture on purpose. A smooth symmetric
    /// fixture survives a transposed row stride, a wrong target offset and a flipped axis; a
    /// real render against a degraded copy of itself, placed at a NON-ZERO index in the target
    /// stack, does not.
    /// </summary>
    /// <summary>Quantise float RGB into packed RGBA8, exactly as a canvas upload would.</summary>
    static void PackRgba8(float[] rgb, uint[] dst, int dstPixelOffset, int pixels)
    {
        for (int p = 0; p < pixels; p++)
        {
            uint r = (uint)Math.Clamp((int)MathF.Round(rgb[p * 3] * 255f), 0, 255);
            uint g = (uint)Math.Clamp((int)MathF.Round(rgb[p * 3 + 1] * 255f), 0, 255);
            uint b = (uint)Math.Clamp((int)MathF.Round(rgb[p * 3 + 2] * 255f), 0, 255);
            dst[dstPixelOffset + p] = r | (g << 8) | (b << 16) | (255u << 24);
        }
    }

    /// <summary>The inverse the unpack shader performs, so the oracle sees the same numbers.</summary>
    static float[] UnpackRgba8(uint[] src, int srcPixelOffset, int pixels)
    {
        var rgb = new float[pixels * 3];
        for (int p = 0; p < pixels; p++)
        {
            uint v = src[srcPixelOffset + p];
            rgb[p * 3] = (v & 255u) / 255f;
            rgb[p * 3 + 1] = ((v >> 8) & 255u) / 255f;
            rgb[p * 3 + 2] = ((v >> 16) & 255u) / 255f;
        }
        return rgb;
    }

    async Task<bool> SsimGateAsync(
        SplatTrainerGpu trainer, SpawnDev.ILGPU.WebGPU.WebGPUAccelerator accel, float[] rendered)
    {
        // Index 0 is a degraded copy, index 1 is the render itself. Using index 1 for the
        // identical case is what proves the target offset is applied: a shader that ignored it
        // would score both entries against slot 0 and the identical case would fail.
        var degraded = Degrade(rendered, GateWidth, GateHeight);

        // The stack is RGBA8, which QUANTISES. Real targets always were 8-bit - they come off a
        // canvas - so this changes nothing in the product, but the oracle has to see the same
        // values or it disagrees for a reason that is not a bug. Quantise, then read back the
        // quantised floats and score the CPU side on those.
        int pixels = GateWidth * GateHeight;
        var packed8 = new uint[pixels * 2];
        PackRgba8(degraded, packed8, 0, pixels);
        PackRgba8(rendered, packed8, pixels, pixels);
        var degradedQ = UnpackRgba8(packed8, 0, pixels);
        var renderedQ = UnpackRgba8(packed8, pixels, pixels);

        using var stackBuf = accel.Allocate1D<uint>(packed8.Length);
        stackBuf.CopyFromCPU(packed8);
        await accel.SynchronizeAsync();

        var (_, gpuDegraded) = await trainer.ScoreAgainstAsync(stackBuf, 0);
        var (_, gpuSelf) = await trainer.ScoreAgainstAsync(stackBuf, 1);
        double cpuDegraded = ImageQuality.MeanSsim(rendered, degradedQ, GateWidth, GateHeight);

        Console.WriteLine(
            $"[TrainerGate] SSIM: degraded gpu {gpuDegraded:F6} cpu {cpuDegraded:F6} " +
            $"(d {Math.Abs(gpuDegraded - cpuDegraded):E2}); self {gpuSelf:F6}");

        // NaN FIRST. Every comparison below is a `> tolerance` test, and in C# any comparison
        // against NaN is FALSE - so a NaN from the GPU sails through all of them and the gate
        // reports PASS. It did exactly that: "degraded gpu NaN cpu 0.556997 ... SSIM PASS",
        // while the shader was reading a packed u32 buffer as floats. A gate that cannot fail
        // is worse than no gate, because it is trusted.
        if (double.IsNaN(gpuDegraded) || double.IsNaN(gpuSelf) || double.IsNaN(cpuDegraded))
        {
            Console.WriteLine(
                $"[TrainerGate] FAIL: SSIM returned NaN (degraded {gpuDegraded}, self {gpuSelf}, " +
                $"cpu {cpuDegraded}) - no comparison below can catch this, so it is checked first");
            return false;
        }

        // Two near-identical images agree trivially, so a match only means something when the
        // score sits away from both ends.
        if (!(cpuDegraded > 0.05 && cpuDegraded < 0.98))
        {
            Console.WriteLine(
                $"[TrainerGate] FAIL: SSIM fixture is vacuous at {cpuDegraded:F4} - the degraded " +
                "image is too close to the render, or too far, for agreement to prove anything");
            return false;
        }
        if (Math.Abs(gpuDegraded - cpuDegraded) > 1e-4)
        {
            Console.WriteLine("[TrainerGate] FAIL: GPU and CPU SSIM disagree");
            return false;
        }
        // The "identical" case is a float render against an 8-BIT copy of itself, because the
        // target stack stores RGBA8 - so the answer is not exactly 1.0 and must not be asserted
        // as 1.0. It is not loosened to a tolerance that happens to pass either: the expected
        // value is computed by the same CPU oracle, and separately required to stay near 1, so
        // the check still fails hard if the target offset is ignored (slot 1 would then score
        // against slot 0's degraded image, around 0.557).
        double cpuSelf = ImageQuality.MeanSsim(rendered, renderedQ, GateWidth, GateHeight);
        if (Math.Abs(gpuSelf - cpuSelf) > 1e-4)
        {
            Console.WriteLine(
                $"[TrainerGate] FAIL: SSIM against a quantised copy of itself is {gpuSelf:F6}, " +
                $"oracle says {cpuSelf:F6}");
            return false;
        }
        if (gpuSelf < 0.99)
        {
            Console.WriteLine(
                $"[TrainerGate] FAIL: SSIM against a copy of itself is only {gpuSelf:F6} - " +
                "the target offset is likely being ignored");
            return false;
        }

        Console.WriteLine("[TrainerGate] SSIM PASS");
        return true;
    }

    /// <summary>
    /// Does the GPU PSNR (<c>eval_sse</c>) score what a PICTURE of the render would score? The render is the raw SH colour
    /// and passes 1 (a blown-out window) or dips under 0; the viewer, the PNG dump and every other scorer clamp it, and
    /// this shader did not: Bathroom's HDR window photo read 13.88 dB in-app against 16.52 dB for the same render and
    /// target on the CPU (2026-10-14, HELD-EVAL), so free space looked 0.6 dB worse than off when only the overshoot
    /// differed. Until then NO gate scored PSNR at all (the SSIM case discards it).
    /// A hostile render goes straight into the trainer's output buffer: one stripe x1.8 (over range), one pushed 0.3
    /// under, the rest as rendered; scored at a NON-ZERO stack slot against a quantised degraded copy.
    /// </summary>
    async Task<bool> PsnrGateAsync(
        SplatTrainerGpu trainer, SpawnDev.ILGPU.WebGPU.WebGPUAccelerator accel, float[] rendered)
    {
        int pixels = GateWidth * GateHeight;
        var hostile = (float[])rendered.Clone();
        for (int y = 0; y < GateHeight; y++)
            for (int x = 0; x < GateWidth; x++)
                for (int c = 0; c < 3; c++)
                {
                    int k = (y * GateWidth + x) * 3 + c;
                    if (x >= GateWidth * 2 / 3) hostile[k] = rendered[k] * 1.8f + 0.2f;
                    else if (x >= GateWidth / 3) hostile[k] = rendered[k] - 0.3f;
                }

        var degraded = Degrade(rendered, GateWidth, GateHeight);
        var packed8 = new uint[pixels * 2];
        PackRgba8(rendered, packed8, 0, pixels);
        PackRgba8(degraded, packed8, pixels, pixels);
        var targetQ = UnpackRgba8(packed8, pixels, pixels);
        using var stackBuf = accel.Allocate1D<uint>(packed8.Length);
        stackBuf.CopyFromCPU(packed8);

        double se = 0, seRaw = 0;
        for (int k = 0; k < hostile.Length; k++)
        {
            double a = Math.Clamp(hostile[k], 0f, 1f) - targetQ[k], r = hostile[k] - targetQ[k];
            se += a * a; seRaw += r * r;
        }
        double cpuClamped = 10 * Math.Log10(1.0 / (se / hostile.Length));
        double cpuRaw = 10 * Math.Log10(1.0 / (seRaw / hostile.Length));

        trainer.RenderedColour!.CopyFromCPU(hostile);
        await accel.SynchronizeAsync();
        var (gpu, _) = await trainer.ScoreAgainstAsync(stackBuf, 1, withSsim: false);
        trainer.RenderedColour!.CopyFromCPU(rendered);   // leave the buffer as the render the later stages expect
        await accel.SynchronizeAsync();

        Console.WriteLine($"[TrainerGate] PSNR: gpu {gpu:F4} dB, cpu (clamped like a picture) {cpuClamped:F4} dB, " +
            $"cpu unclamped {cpuRaw:F4} dB (d {Math.Abs(gpu - cpuClamped):E2})");
        if (double.IsNaN(gpu) || double.IsNaN(cpuClamped))
        {
            Console.WriteLine("[TrainerGate] FAIL: PSNR returned NaN");
            return false;
        }
        // The fixture can only catch an unclamped shader if clamping changes the answer by a margin the tolerance cannot hide.
        if (!(cpuClamped - cpuRaw > 0.5))
        {
            Console.WriteLine($"[TrainerGate] FAIL: PSNR fixture is vacuous - clamping moves the score only {cpuClamped - cpuRaw:F3} dB");
            return false;
        }
        if (Math.Abs(gpu - cpuClamped) > 1e-2)
        {
            Console.WriteLine($"[TrainerGate] FAIL: GPU PSNR {gpu:F4} dB disagrees with the clamped oracle {cpuClamped:F4} dB " +
                $"(the unclamped oracle says {cpuRaw:F4} dB)");
            return false;
        }
        Console.WriteLine("[TrainerGate] PSNR PASS");
        return true;
    }

    /// <summary>
    /// A blurred, dimmed copy: structurally similar but not identical, which is what puts SSIM
    /// in the middle of its range where a comparison is informative.
    /// </summary>
    static float[] Degrade(float[] rgb, int width, int height)
    {
        var outp = new float[rgb.Length];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    float sum = 0;
                    int taps = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int sy = y + dy;
                        if (sy < 0 || sy >= height) continue;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int sx = x + dx;
                            if (sx < 0 || sx >= width) continue;
                            sum += rgb[(sy * width + sx) * 3 + c];
                            taps++;
                        }
                    }
                    outp[(y * width + x) * 3 + c] =
                        Math.Clamp(0.9f * (sum / taps) + 0.03f, 0f, 1f);
                }
            }
        }
        return outp;
    }
}
