using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using System.Numerics;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Pages;

/// <summary>
/// Photometric optimisation of the live scene against its posed source photographs.
///
/// Everything up to this point is an INITIALISATION: monocular depth, unprojected and fused into
/// a coloured point cloud. Measurement showed that merge is destructive - a single view renders
/// its own photo at 27.7 dB, four merged views render the same photo at 19.2 dB - and the
/// literature is unanimous that depth fusion is only ever a starting point. This is the step that
/// was missing.
///
/// Only colour and opacity move here; position, scale and rotation are frozen. That is the
/// cheapest gradient that can exist (dL/dcolour = alpha*T, dL/dopacity = G*dL/dalpha, no
/// covariance chain) and it answers the question that has to be answered first: does a gradient
/// reach the parameters of a real scene at all, and does the picture get better when it does.
/// </summary>
public partial class Studio
{
    /// <summary>&amp;unloaddepth=1: unload the depth model (not just its working memory) before training.</summary>
    private bool _unloadDepthBeforeTraining;

    SplatTrainerGpu? _trainer;
    bool _trainerInitialized;

    /// <summary>
    /// Fit the active scene's colour and opacity to its training photographs.
    /// Logs <c>[Train] ...</c> throughout; never throws (a failed optimisation must still leave
    /// a renderable scene behind for the measurement that follows).
    /// </summary>
    /// <summary>
    /// Splat size ceiling as a fraction of the camera-rig radius: 0.1, Kerbl's own prune bar (2026-10-07).
    /// <para>
    /// It was 0.05 because 0.1 "let Truck Gaussians cover hundreds of tiles and wrap the conic i32 sum" - the gradient
    /// accumulator has been exact f32 since (SplatTrainerGpu, no fixed point), so that reason is gone. At 0.05 every
    /// far-background splat sat AT the cap (Bicycle, &amp;pick: tree lines 26-49 units out, scales 0.249), the
    /// background was shattered into tiny splats free to drift in depth, and they showed as dark specks in the sky from
    /// a lowered pose. MEASURED, 7K, llffhold=8, carve on, held out: Bicycle 0.05 24.98 dB / SSIM 0.7644 (supervised
    /// 23.07), 0.1 25.07 / 0.7663 (23.69), off (10) 25.11 / 0.7678 but drips and blobs back in the sky off the photo
    /// path; TruckFull 0.05 23.94 / 0.8579, 0.1 24.10 / 0.8598, off 23.85 / 0.8567. 0.1 wins on both.
    /// </para>
    /// </summary>
    public static float MaxScaleFraction { get; set; } = 0.1f;

    GpuDensify? _gpuDensify;
    GpuMcmc? _gpuMcmc;

    /// <summary>Multiplier on the position learning rate, for measuring rather than guessing.</summary>
    public static float PositionLrScale { get; set; } = 1f;

    /// <summary>
    /// Skip the colour/opacity Adam step for splats with no gradient this iteration. Off by
    /// default; see <c>SplatTrainerGpu.SkipZeroGradientSteps</c>.
    /// </summary>
    public static bool SkipZeroGradientSteps { get; set; }

    /// <summary>
    /// Ceiling on the resident target stack, which holds every view as float RGB.
    ///
    /// 256 MiB leaves room for the splats, the Adam moments, the key-indexed gradient buffers
    /// and the render targets alongside it. It is a budget rather than a guess at what a card
    /// has, for the same reason the splat budget is derived from the binding limit: the failure
    /// is not a clean out-of-memory, it is the device disappearing mid-sort.
    /// </summary>
    public static long MaxTargetStackBytes { get; set; } = 256L * 1024 * 1024;

    /// <summary>
    /// Densify on AbsGS's signal (SplatTrainerGpu.AbsGrad) - the DEFAULT since 2026-10-06; &amp;absgrad=0 goes back to the
    /// reference signed sum. 7K, COLMAP poses, held out (llffhold=8): Bicycle 24.04 -> 24.47 dB, SSIM 0.699 -> 0.737 with
    /// 3.39M -> 2.36M splats, the foreground grass streaks gone; TruckFull 23.83 -> 23.74 dB, SSIM 0.857 both, with
    /// 1.91M -> 0.82M splats and 345 -> 230 s. Bar 6e-4 instead of 8e-4 (c45): Bicycle 24.44 dB / 0.743 with 3.52M splats
    /// in 609 s, Truck 23.71 / 0.859 with 1.20M in 307 s - SSIM +0.002..0.006 for ~50% more splats and ~35% more time,
    /// so 8e-4 stays. At 30K (c44, the user path): Bicycle 2.94M splats vs 4.81M, crisp grass where it had streaks.
    /// 2026-10-11, on the 10-10 defaults (scale-lr schedule, position-lr decay, tight tiles, deferred key count): 6e-4 IS
    /// better - all 11 benchmark scenes up (Bicycle +0.21, Truck +0.14, mean +0.18) for ~10% more time - and is the default
    /// now (SplatDensityControl.GradientThreshold). c45's verdict was right on the defaults it ran on.
    /// </summary>
    public static bool AbsGradOption { get; set; } = true;

    /// <summary>
    /// <c>&amp;mvdensify=K</c>: FastGS's multi-view consistent densification (SplatTrainerGpu.ErrorCount) - before each densify, K
    /// sampled training views count, per splat, the high-error pixels it blends into; a splat grows only when that count averaged
    /// over the K views is above <see cref="MultiViewDensifyMinAvg"/>. 0 = off (OPT-IN until its A/B, Research/splat-landscape-2026-11-28.md).
    /// </summary>
    public static int MultiViewDensifyViews { get; set; } = 0;
    /// <summary><c>&amp;mvthresh=X</c>: a pixel is high error above this min-max normalised error (FastGS 0.1).</summary>
    public static float MultiViewDensifyThreshold { get; set; } = 0.1f;
    /// <summary><c>&amp;mvmin=N</c>: grow only when floor(count / K) &gt; N (FastGS 5).</summary>
    public static int MultiViewDensifyMinAvg { get; set; } = 5;

    /// <summary>
    /// <c>&amp;mcmc=1</c>: density by "3DGS as MCMC" (gsplat MCMCStrategy) instead of clone/split/prune + opacity resets -
    /// dead Gaussians relocated onto live ones by opacity and 5% growth per step toward the cap (GpuMcmc) every
    /// <see cref="DensifyEveryIters"/> from 500 to <see cref="McmcUntilIter"/>, opacity and scale regularisers 0.01, position
    /// noise for the nearly transparent, and the start reset to opacity 0.5 / scale x0.1 (gsplat's MCMC config).
    /// <para>
    /// OPT-IN: it lost the A/B against the AbsGS default (c48, 2026-10-06, 7K, COLMAP poses, llffhold=8, held out).
    /// TruckFull at the same 820K splats: 23.66 dB / SSIM 0.844 vs 23.74 / 0.857. Bicycle capped at the default's 2.36M:
    /// 5% growth per step from the 49.6K SfM points reached only 1.18M by 7K, 23.21 / 0.619 vs 24.47 / 0.737.
    /// </para>
    /// </summary>
    public static bool McmcOption { get; set; }

    /// <summary>
    /// <c>&amp;exposure=1</c>: per-photo exposure compensation (SplatTrainerGpu.Exposure) - a 3x4 affine colour transform
    /// per training photo, learned with the scene (lr 0.01 -> 0.001, the reference's). For captures whose photos were
    /// exposed one by one: a phone's auto exposure, white balance and HDR merges (TJ's Bathroom). The viewer shows the
    /// scene's own appearance; the exposures stay in training.
    /// </summary>
    /// <remarks>On by default (gains only) since 2026-10-08 (TJ): Bathroom held out 16.88 -> 18.57 dB (fair score 18.88 ->
    /// 24.32), Bicycle fair +0.16, Truck neutral. &amp;exposure=0 off, =1 / affine the full 3x4 (its offsets cost
    /// fixed-exposure captures 0.2-0.6 dB), =gains the default.</remarks>
    public static bool ExposureOption { get; set; } = true;

    /// <summary>
    /// <c>&amp;exposure=auto</c>: per-photo gains only when the photos' EXIF exposure VARIES (ImportedImage.ExposureStops spread
    /// >= <see cref="ExposureAutoMinStops"/>). Parity 2026-10-09: gains off is better on 8 of 9 fixed-exposure benchmark scenes
    /// (Kitchen +0.79 / +1.41, Bonsai +0.64, Counter +0.45, Garden +0.40 ...; their JPGs carry no EXIF) but costs TJ's
    /// Bathroom 5.9 dB fair (auto exposure, 6.1 stops of EXIF spread). DEFAULT since 2026-10-09. Photos without EXIF keep
    /// gains ON (wrongly off costs an auto-exposure capture ~6 dB, wrongly on costs a fixed one 0.3-1.4): only EXIF that
    /// shows a constant exposure turns them off. The dataset path reads no EXIF: its still-image benchmark sets (fixed
    /// exposure, EXIF stripped) train without gains, its video sets with them. &amp;exposure=gains forces them on, =0 off.
    /// </summary>
    public static bool ExposureAutoOption { get; set; } = true;

    /// <summary>The EXIF exposure spread (stops) at which <see cref="ExposureAutoOption"/> turns gains on: a third of a stop,
    /// the smallest step a camera's auto exposure takes.</summary>
    public const float ExposureAutoMinStops = 1f / 3f;

    /// <summary>Whether this run's photos' EXIF exposure varies (null: not read - the dataset path, or no photos).</summary>
    bool? _photoExposureVaries;

    /// <summary>Per-photo gains in this run: <see cref="ExposureOption"/>, gated by EXIF under <see cref="ExposureAutoOption"/>.</summary>
    bool UseExposureGains => ExposureOption && (!ExposureAutoOption || _photoExposureVaries == true);

    /// <summary>Set <see cref="_photoExposureVaries"/> from the photos' EXIF and say what it means.</summary>
    void DecideExposureFromExif(IReadOnlyList<ImportedImage> images)
    {
        var stops = images.Where(i => i.ExposureStops.HasValue).Select(i => i.ExposureStops!.Value).ToList();
        // Unknown (fewer than two photos with EXIF exposure) keeps the gains: see ExposureAutoOption.
        _photoExposureVaries = stops.Count < 2 || stops.Max() - stops.Min() >= ExposureAutoMinStops;
        if (ExposureAutoOption)
            Console.WriteLine($"[Train] exposure auto: {stops.Count} of {images.Count} photos carry EXIF exposure" +
                (stops.Count >= 2 ? $", spread {stops.Max() - stops.Min():F2} stops" : " (unknown: keep the gains)") +
                $" -> per-photo gains {(_photoExposureVaries == true ? "ON" : "OFF")}");
    }

    /// <summary><c>&amp;exposure=gains</c>: per-photo exposure as per-channel gains only (SplatTrainerGpu.ExposureGainsOnly).</summary>
    public static bool ExposureGainsOnlyOption { get; set; } = true;

    /// <summary>
    /// <c>&amp;depthloss=X</c>: depth supervision (SplatTrainerGpu.Depth, the reference's <c>-d</c>) - an L1 between the rendered
    /// inverse depth and each photo's DAv3 depth scaled to the SfM points (DepthFusionInit), weight X decaying to X/100
    /// over training (the reference: 1.0 -> 0.01). Needs the generate's depth maps (MultiViewGenerationService
    /// .KeepDepthTargets, set with it); views SfM turned a quarter go without (their map is the other way round). 0 = off.
    /// </summary>
    public static float DepthLossOption { get; set; }
    /// <summary><c>&amp;depthlossend=F</c>: the depth loss weight at the end of training as a fraction of its start (0.01, the
    /// reference's decay; 1 = constant - 2026-12-08: what paints hamamni's few-view headings is seen by 1-3 photos, nothing else fixes its depth).</summary>
    public static float DepthLossEndFraction { get; set; } = 0.01f;

    /// <summary>
    /// <c>&amp;depthcarve=1</c>: the floater census (SplatTrainerGpu.Floaters) measures each view against the photo's own
    /// depth map (DAv3 scaled to the SfM points, DepthFusionInit.DepthTargets) instead of the render's surface, during
    /// training and at the end. The render's surface cannot see an opaque floater (it IS the surface there); the photo's
    /// depth never had it. Views without a map (quarter turns) keep the render's surface.
    /// </summary>
    public static bool DepthCarveOption { get; set; }
    /// <summary><c>&amp;depthcheck=1</c>: report the census against the photos' depth maps at the end (measure only).
    /// Always on with <see cref="DepthCarveOption"/>.</summary>
    public static bool DepthCheckOption { get; set; }
    /// <summary><c>&amp;depthcarvemargin=M</c>: in front of a photo's depth = closer than (1 - M) x it.</summary>
    public static float DepthCarveMargin { get; set; } = 0.15f;
    /// <summary><c>&amp;depthcarver=R</c>: the photo's surface at a pixel = the nearest depth within R map pixels (the maps are
    /// 384 px on the long side; edges and thin parts the map blurs stay behind their own surface).</summary>
    public static int DepthCarveRadius { get; set; } = 1;

    /// <summary>
    /// <c>&amp;freespace=X</c>: the free-space loss (SplatTrainerGpu.FreeSpace) at weight X for the whole run - every photo's
    /// depth map says the space in front of its surface is empty, and the opacity piled up there is the loss. 0 = off.
    /// </summary>
    /// <remarks>DEFAULT 0.3 with <see cref="FreeSpaceCover"/> since 2026-10-13 (Research/floaters-photo-depth-2026-10-13.md):
    /// held out vs off - pine cone own SfM 15.64 -> 16.51 dB (LPIPS 0.559 -> ~0.50, the room readable off the photo path),
    /// Kitchen360 31.71 -> 31.70 (fog gone off-path, 2.6x faster), Bicycle360 24.65 -> 24.65 (SSIM +0.002), Bathroom 19.22
    /// -> 18.59 (all on one held-out photo of a bright patterned window, 16.56 -> 13.83, at weights 0.1 and 0.3 alike);
    /// the held-out photos' own depth agreed better on every scene. <c>&amp;freespace=0</c> = off.</remarks>
    public static float FreeSpaceOption { get; set; } = FreeSpaceDefaultWeight;
    /// <summary>The measured weight (0.1-1 within 0.25 dB on the pine cone; 0.3 best): Floater cleanup On.</summary>
    public const float FreeSpaceDefaultWeight = 0.3f;
    /// <summary>
    /// <c>&amp;solid=X</c>: the solid-surface term (SplatTrainerGpu.SolidSurfaceWeight) at weight X - the light left past each
    /// photo's surface is loss (TJ 2026-12-07: a see-through pine cone, a room of fog). 0 = off. Judged by [Thickness].
    /// </summary>
    public static float SolidSurfaceOption { get; set; }
    /// <summary>
    /// <c>&amp;solidend=F</c>: the solid-surface weight decays exponentially from X to F x X over the run (1 = flat). At a flat 0.3
    /// it cost the well-captured scenes (Kitchen 31.54 -> 29.71, Bicycle 24.74 -> 23.85, 2026-12-07) while fixing the pine
    /// cone's room: let it shape the geometry early and the photos refine it late.
    /// </summary>
    public static float SolidSurfaceEnd { get; set; } = 1f;
    /// <summary><c>&amp;anisoreg=W,R</c>: SplatTrainerGpu.NeedleRegWeight / NeedleRegRatio - no needles past largest/middle R.</summary>
    public static (float Weight, float Ratio) NeedleRegOption { get; set; } = (0f, 4f);
    /// <summary><c>&amp;solidgeom=0</c>: SplatTrainerGpu.SolidSurfaceOpacityOnly - the solid term moves no geometry.</summary>
    public static bool SolidSurfaceOpacityOnlyOption { get; set; }
    /// <summary><c>&amp;solidagree=1</c>: SplatTrainerGpu.SolidSurfaceAgree - push only where the views corroborate the map.</summary>
    public static bool SolidSurfaceAgreeOption { get; set; }
    /// <summary><c>&amp;solidedge=R,ratio</c>: SplatTrainerGpu.SolidSurfaceEdge - no push near depth edges of the map.</summary>
    public static (int Radius, float Ratio) SolidSurfaceEdge { get; set; }
    /// <summary><c>&amp;soliddetail=lo,hi</c>: SplatTrainerGpu.SolidSurfaceDetail - no push where the photo has detail.</summary>
    public static (float Lo, float Hi) SolidSurfaceDetail { get; set; }
    /// <summary><c>&amp;solidmargin=M</c>: the ray must be opaque by (1 + M) x the photo's depth.</summary>
    public static float SolidSurfaceMargin { get; set; } = 0.15f;
    /// <summary><c>&amp;freespacemargin=M</c>: in front = closer than (1 - M) x the photo's depth.</summary>
    public static float FreeSpaceMargin { get; set; } = 0.15f;
    /// <summary><c>&amp;freespacefar=K</c>: free space only where the photo's depth is within K x the camera-rig radius (0 = everywhere).
    /// 2026-12-08: Bigsur360Stills trained 7K had black blotches along the far horizon that &amp;freespace=0 removed.</summary>
    public static float FreeSpaceFarOption { get; set; }
    /// <summary><c>&amp;freespaceagree=1</c>: free space only where another view corroborates the photo's map (DepthFusionInit agreement maps).</summary>
    public static bool FreeSpaceAgreeOption { get; set; }
    /// <summary><c>&amp;freespacecover=1</c>: SplatTrainerGpu.FreeSpaceCover (push scaled by the opacity behind).</summary>
    public static bool FreeSpaceCover { get; set; } = true;
    /// <summary>The URL set <c>&amp;freespace</c>: it wins over the project's Floater cleanup setting (harness A/Bs).</summary>
    public static bool FreeSpaceFromQuery { get; set; }
    /// <summary><c>&amp;freespacer=R</c>: the photo's surface = the nearest map depth within R map pixels.</summary>
    public static int FreeSpaceRadius { get; set; } = 1;

    /// <summary>The census's depth reference for one view: its map, or null (no map kept, or a quarter-turned view).</summary>
    static SplatTrainerGpu.CensusDepth? CensusDepthFor(TrainingView v, DepthFusionInit.DepthTargets? t) =>
        t != null && v.QuarterTurns == 0 && t.Views.TryGetValue(v.ImageIndex, out var d)
            ? new SplatTrainerGpu.CensusDepth(t.Maps, d.Offset, d.Width, d.Height, d.Scale, DepthCarveRadius) : null;

    /// <summary>gsplat MCMCStrategy.refine_stop_iter: relocation and growth stop here (noise and the regularisers do not).</summary>
    public static int McmcUntilIter { get; set; } = 25_000;

    /// <summary><c>&amp;shdeg=N</c>: cap the viewer's SH degree after training (diagnostic A/B; the trainer dump follows).</summary>
    public static int? ViewerShDegreeCap { get; set; }

    /// <summary>
    /// Photometric camera refinement (&amp;refineposes=1): each supervised view's pose takes an Adam step on the
    /// photometric loss once a cycle, from the splat position gradients (SplatTrainerShaders.PoseGradPartial), and the
    /// held-out views are refined against the finished scene before they are scored (their poses came from the same
    /// SfM). Own SfM fit BA to ~1.5 px at 1024 px; COLMAP is sub-pixel at full size, and bicycle lost 5 dB held-out to
    /// that difference (c15 18.8 vs c17 24.0, 2026-10-04).
    /// </summary>
    public static bool RefinePoses { get; set; }
    /// <summary>The opacity learning rate (on the logit, as gsplat's); &amp;opacitylr=X. 0.025 = the current reference 3DGS
    /// code's; gsplat's default is 0.05. Parity 2026-10-08: on Hamamni our splats were mostly translucent (opacity median
    /// 0.12 vs gsplat 0.65) one opacity reset (6000) before the 7K end.</summary>
    public static float TrainOpacityLr { get; set; } = SplatOptimizer.DefaultOpacityLr;
    /// <summary>
    /// Whether the scheduled opacity reset actually caps opacity (&amp;opacitycap=0: no). gsplat 1.5.3's DefaultStrategy
    /// never resets - `step % self.reset_every == 0 &amp; step &gt; 0` parses as a chained comparison that is always false
    /// (verified 2026-10-08) - and on Hamamni its splats ended mostly opaque (median 0.65) where ours, cloned after our
    /// 3000 reset from parents capped at 0.01, ended mostly translucent (median 0.12). The schedule still marks the reset,
    /// so the size prunes switch on at the same step.
    /// </summary>
    public static bool OpacityResetCaps { get; set; } = true;
    /// <summary>Camera refinement in the project path (on; &amp;projectrefine=0 off - the parity ablation, 2026-10-08).</summary>
    public static bool ProjectRefinePoses { get; set; } = true;
    /// <summary>Diagnostic (&amp;refineposes=2): refine only the HELD-OUT cameras against the finished scene, not the
    /// training ones - the control that separates a better scene from test views that were merely aligned.</summary>
    public static bool RefineTestPosesOnly { get; set; }
    /// <summary>Pose rotation step, radians per update (Adam-normalised; decays to 10% over the run).</summary>
    public static float PoseLrRotation { get; set; } = 1e-3f;   // measured: 2e-4 had decayed to 0.001 deg/update (c19); 1e-3 c21
    /// <summary>Pose translation step per update, as a fraction of the capture's camera spread.</summary>
    public static float PoseLrTranslation { get; set; } = 1e-3f;
    /// <summary>Test-time refinement steps per held-out view before scoring.</summary>
    public static int PoseTestIterations { get; set; } = 40;

    /// <summary>Per-view Adam state for <see cref="RefinePoses"/>.</summary>
    sealed class PoseAdam
    {
        readonly float[] _m, _v; readonly int[] _t;
        public PoseAdam(int views) { _m = new float[views * 6]; _v = new float[views * 6]; _t = new int[views]; }

        /// <summary>One Adam step of view <paramref name="vi"/>'s pose from its 6 gradients; false when it had none.
        /// Returns the rotation angle (rad) and translation length applied.</summary>
        public (bool Moved, float Rot, float Trans) Step(CameraParams cam, ReadOnlySpan<float> g, int vi, float lrRot, float lrTrans)
        {
            bool any = false;
            for (int k = 0; k < 6; k++) if (g[k] != 0f && float.IsFinite(g[k])) any = true;
            if (!any) return (false, 0f, 0f);
            int t = ++_t[vi];
            Span<float> d = stackalloc float[6];
            for (int k = 0; k < 6; k++)
            {
                int j = vi * 6 + k;
                float gk = float.IsFinite(g[k]) ? g[k] : 0f;
                _m[j] = 0.9f * _m[j] + 0.1f * gk;
                _v[j] = 0.999f * _v[j] + 0.001f * gk * gk;
                float mh = _m[j] / (1f - MathF.Pow(0.9f, t)), vh = _v[j] / (1f - MathF.Pow(0.999f, t));
                d[k] = -mh / (MathF.Sqrt(vh) + 1e-12f) * (k < 3 ? lrTrans : lrRot);
            }
            var dt = new System.Numerics.Vector3(d[0], d[1], d[2]);
            var dw = new System.Numerics.Vector3(d[3], d[4], d[5]);
            cam.Position += dt;
            float ang = dw.Length();
            if (ang > 1e-12f)
            {
                var q = System.Numerics.Quaternion.CreateFromAxisAngle(dw / ang, ang);
                cam.Forward = System.Numerics.Vector3.Normalize(System.Numerics.Vector3.Transform(cam.Forward, q));
                cam.Up = System.Numerics.Vector3.Normalize(System.Numerics.Vector3.Transform(cam.Up, q));
            }
            return (true, ang, dt.Length());
        }
    }

    /// <summary><c>&amp;trainprofile=1</c>: per-phase GPU time of a training step, logged with each cycle line.</summary>
    public static bool ProfileTrainPhases { get; set; }

    /// <summary>
    /// Evaluate held-out PSNR every N cycles, 0 to disable. A full evaluation renders every
    /// view, so this trades run time for the shape of the curve - worth it whenever the two
    /// endpoints disagree about what is happening in between.
    /// </summary>
    public static int HeldOutEveryCycles { get; set; } = 10;

    /// <summary>
    /// Run adaptive density control every N cycles, 0 to disable.
    ///
    /// This is the step that CREATES geometry. Optimising a fixed set of Gaussians can only
    /// redistribute what the initialisation put there, and an SfM cloud is deliberately sparse
    /// - 79,922 points for a room the reference would finish with one to three million. The
    /// blur in an under-densified render is not a tuning problem, it is missing Gaussians.
    /// </summary>
    /// <summary>
    /// Run adaptive density control every N ITERATIONS, 0 to disable. The reference uses 100.
    ///
    /// Iterations, not cycles. A cycle is one pass over the supervised views, so on a 99-view
    /// capture "every 5 cycles" is every 495 iterations - and with densification stopping
    /// halfway that gave EIGHT densification steps against the reference's 145. The growth this
    /// step exists to produce simply never had the chances to happen.
    /// </summary>
    public static int DensifyEveryIters { get; set; }

    /// <summary>
    /// Warm-up before densifying, in iterations. The reference waits 500: the screen-space
    /// gradient is the signal, and it means nothing until the splats have been fitted at all.
    /// </summary>
    public static int DensifyFromIter { get; set; } = 500;

    /// <summary>
    /// How far the position learning rate falls across a run. The reference goes from 1.6e-4 to
    /// 1.6e-6, a factor of 100.
    /// </summary>
    public static float PositionLrDecay { get; set; } = 0.01f;

    /// <summary>
    /// Steps the position decay is measured against. The reference's
    /// <c>position_lr_max_steps</c>, which is a FIXED 30,000 - not the length of the run.
    ///
    /// I tied it to the run length, which is wrong and measurably so: an 8,000-iteration run
    /// then travels the whole 100x decay, so geometry is frozen by iteration 4,000 while the
    /// scene is still coarse. Held-out PSNR fell 1.5 dB against the same configuration without
    /// decay. Against a fixed 30,000 an 8,000-step run ends around 0.46x its starting rate,
    /// which is the schedule the published numbers come from.
    /// </summary>
    ///
    /// SUPERSEDED 2026-10-09 (parity): 0 = the run's own schedule length, the DEFAULT (gsplat's 7K-end decays over its own
    /// 7,000). Against a fixed 30,000 a 7K run ended at 0.34x and UNDERFIT - our score on the training photos sat at or
    /// below gsplat's on held-out ones. Decay over the run: Train +0.57, DrJohnson +1.11, Kitchen +1.10, Bicycle +0.67
    /// (with gains off), Counter +0.13; Stump -0.28, Bonsai -0.10, Garden -0.06; Bathroom fair 24.94 (24.85). The 1.5 dB
    /// loss above was measured on a trainer since fixed in many places. &amp;poslrsteps=30000 restores the fixed length.
    /// </summary>
    public static int PositionLrMaxSteps { get; set; }

    /// <summary>
    /// &amp;scalelr=X: the log-scale learning rate at the start. DEFAULT 0.01 decaying to <see cref="ScaleLrEnd"/> 0.006 over
    /// the run since 2026-10-10 (Brush v0.3.0's schedule; was the reference's flat 0.005). Measured on top of the 10-09
    /// defaults, 7K: better on all 11 benchmark scenes (Kitchen +0.53, Room +0.48, DrJohnson +0.34, Playroom +0.28, Train
    /// +0.26, Garden +0.22, Bicycle +0.17, Truck +0.16, Counter +0.13, Stump +0.10, Bonsai +0.03) and Bathroom (held out
    /// 18.89 -> 19.22, fair 24.89 -> 25.15). &amp;scalelr=0.005&amp;scalelrend=0 restores the flat rate.
    /// </summary>
    public static float ScaleLrStart { get; set; } = 0.01f;

    /// <summary>&amp;scalelrend=Y: the log-scale rate decays to Y over the run (default 0.006; 0 = flat at <see cref="ScaleLrStart"/>).</summary>
    public static float ScaleLrEnd { get; set; } = 0.006f;

    /// <summary>&amp;shramp=0: train every SH band from step 0 (Brush) instead of one degree per 1000 iterations (default on).</summary>
    public static bool ShDegreeRamp { get; set; } = true;

    /// <summary>
    /// &amp;shmax=N: never train above SH degree N (default 3). Diagnostic, 2026-10-10: Train's held-out gap to Brush (-0.85)
    /// is bright blobs and white wisps in the SKY of novel views - view-dependent colour extrapolating past the narrow cone
    /// of directions the far sky splats were seen from is one suspect.
    /// </summary>
    public static int ShMaxDegree { get; set; } = 3;

    /// <summary>
    /// &amp;farprune=R: every densify prunes splats centred more than R camera spreads (RMS distance of the supervised
    /// cameras from their centroid) from that centroid. Parity 2026-10-10: Train keeps 6.7% of its splats past 16 spreads
    /// (bright, opacity median 0.37 - the sky blobs of held-out views), Brush none; Brush prunes centres far outside its
    /// bounds (train.rs). 0 = off.
    /// </summary>
    public static float FarPruneSpreads { get; set; }

    /// <summary>
    /// &amp;fargrow=R: splats centred past R camera spreads are never cloned or split (they stay). &amp;shelllog on Train:
    /// the far shell grows almost only BY DENSIFY (+29K past 16 spreads over the run, -4 by drift) - the far sky keeps
    /// its gradient (views disagree about it) and keeps being cloned. Pruning it (&amp;farprune) cost 0.1-0.2 dB. 0 = off.
    /// </summary>
    public static float FarGrowSpreads { get; set; }

    /// <summary>
    /// &amp;relocate=1 (with &amp;growth=brush): Brush's relocation (train.rs) - the splats a densify prunes are replaced by
    /// copies of survivors drawn by opacity (the same symmetric grow), so pruning never lowers the count, and growth is
    /// cut by the pruned count (grow_count = round(candidates x fraction) - pruned). A second GpuDensify pass.
    /// </summary>
    public static bool RelocateOption { get; set; }
    float _farGrowRadius;

    System.Numerics.Vector3 _farPruneCentre;
    float _farPruneRadius, _rigSpread;

    /// <summary>
    /// &amp;shelllog=1 (diagnostic): at every densify, splats past 8 and 16 camera spreads before and after the apply, so
    /// the far shell's growth splits into "made by densify" (clone / split there) and "between densifies" (centres moving
    /// out). Parity 2026-10-10: Train ends with 6.7% past 16 spreads (opacity median 0.37), the init has 1.7%, Brush none.
    /// CPU transfer: the packed buffer twice per densify - a diagnostic, never a default.
    /// </summary>
    public static bool ShellLogOption { get; set; }

    /// <summary>&amp;densifygrad was given: the URL's bar wins over the project preset's (ReconstructionPresets.DensifyBarFor).</summary>
    public static bool DensifyBarFromQuery { get; set; }
    int _shellLastAfter16 = -1, _shellLastAfter8 = -1, _shellDensifies;
    long _shellByDensify16, _shellBetween16, _shellByDensify8, _shellBetween8;

    async Task<(int Far8, int Far16, int Far16Opaque)> CountShellsAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)
    {
        var rows = await packed.CopyToHostAsync<float>(0, (long)n * SplatFormat.Floats);
        float r8 = 8f * _rigSpread, r16 = 16f * _rigSpread;
        int far8 = 0, far16 = 0, opaque16 = 0;
        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            float d = (new System.Numerics.Vector3(rows[o], rows[o + 1], rows[o + 2]) - _farPruneCentre).Length();
            if (d > r8) far8++;
            if (d > r16) { far16++; if (rows[o + SplatFormat.OffOpacity] > 0.3f) opaque16++; }
        }
        return (far8, far16, opaque16);
    }

    /// <summary>&amp;cputimes=1 (diagnostic): per cycle, CPU encode ms per training step vs the loop's wall ms per step.</summary>
    public static bool CpuTimesOption { get; set; }

    /// <summary>
    /// &amp;densifyprobe=1 (diagnostic): score 3 supervised views before and after every densify apply and log both - a large
    /// drop is the APPLY path (remap, re-init, re-upload), not the plan. Off by default since 2026-10-10: 6 renders + scores
    /// per densify, ~1.2 ms per training step amortised with the GPU idle (Counter &amp;cputimes), for a log line.
    /// </summary>
    public static bool DensifyProbeOption { get; set; }

    /// <summary>&amp;cputimes: ms spent in the densify apply probe (ProbeViewsAsync before + after) since the last cycle line.</summary>
    double _probeMs;

    /// <summary>&amp;cputimes: wall ms per densify stage (each awaits its own work), summed until the next cycle line.</summary>
    readonly Dictionary<string, double> _densifyStageMs = new();
    long _densifyStageT;
    void DensifyStage(string name)
    {
        if (!CpuTimesOption) return;
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_densifyStageT != 0 && name != "start")
            _densifyStageMs[name] = _densifyStageMs.GetValueOrDefault(name) + System.Diagnostics.Stopwatch.GetElapsedTime(_densifyStageT, now).TotalMilliseconds;
        _densifyStageT = now;
    }

    /// <summary>
    /// Train the supervised views in a fresh random order every epoch, as the reference does
    /// (<see cref="TrainingSchedule.ShuffleEpoch"/>), instead of file order. <c>&amp;shuffleviews=0</c> for file order.
    /// </summary>
    /// <remarks>
    /// MEASURED 2026-09-25, Truck 7K / 3M cap / GT poses, same build (tuvok-truck7k-order vs -shuffle): held-out
    /// captures 21.88 -> 22.50 dB, SSIM .807 -> .814, sharpness .67 -> .69, held-out curve SSIM .726 -> .746. Biggest
    /// at the end of the capture path (held-123 20.71 -> 22.60 dB, its smeared front end crisp by eye): in file
    /// order those views always closed the epoch, next to a wrap back to the other end of the path.
    /// </remarks>
    public static bool ShuffleViews { get; set; } = true;

    /// <summary>Seed of the per-epoch view shuffle, so a run is reproducible. <c>&amp;shuffleseed=N</c>.</summary>
    public static int ShuffleViewsSeed { get; set; } = 1;

    /// <summary>
    /// Train against ONE view only, -1 to disable. A capacity probe, not a reconstruction:
    /// see the comment at its use site.
    /// </summary>
    public static int FitSingleViewIndex { get; set; } = -1;

    /// <summary>
    /// After the first full cycle, drop every splat no supervised view constrained.
    ///
    /// On by default: measured on depth-shell init as ~half the scene, and those Gaussians
    /// cannot improve under photometric loss. <c>?pruneunseen=0</c> keeps them for A/B.
    /// </summary>
    public static bool PruneUnconstrainedAfterCycle { get; set; } = true;

    /// <summary>
    /// Ceiling on the splat count during densification.
    ///
    /// Growth is unbounded by nature and a browser tab is not. Derived from the trainer key
    /// binding limit the same way the generator budget is, rather than picked.
    /// </summary>
    public static int MaxDensifiedSplats { get; set; } = 450_000;

    /// <summary>
    /// Cap every opacity every N cycles, 0 to disable. The reference does this every 3,000
    /// iterations.
    ///
    /// It forces the optimiser to re-earn every Gaussian: the ones that matter recover within a
    /// few hundred iterations and the ones that were only filling space stay faint and are
    /// pruned. It is also what UNLOCKS the size prunes - the reference holds those back until
    /// the first reset, because a large Gaussian may simply not have had the chance to shrink.
    /// Without it nothing removes an over-elongated splat, and the render fills with needles.
    /// </summary>
    public static int OpacityResetEveryIters { get; set; }

    /// <summary>
    /// Stop densifying after this iteration (absolute), matching Kerbl
    /// <c>densify_until_iter=15000</c>. NOT a fraction of the run: a 7k checkpoint run must
    /// densify for the whole 7k (MEASURED Truck: fraction 0.5 stopped at 3.5k and capped held-out
    /// ~14.5 dB while clones had only just started helping). Opacity reset shares this gate.
    /// </summary>
    public static int DensifyUntilIter { get; set; } = 15_000;

    /// <summary>Force the densify apply path to run on an empty plan (?densifynoop=1). Diagnostic.</summary>
    public static bool DensifyNoOp { get; set; }

    /// <summary>Obsolete fraction form; densify uses <see cref="DensifyUntilIter"/>.</summary>
    public const float DensifyUntilFraction = 0.5f;

    bool _hadOpacityReset;

    /// <summary>Progress of a training run, reported about once a second.</summary>
    internal readonly record struct TrainProgress(int Done, int Total, int Splats, double Seconds);

    /// <summary>Set to finish the running training early: it stops at the next iteration, then finishes normally
    /// (final evaluation, SH hand-off, display repack) so what was learned so far is kept.</summary>
    private bool _trainStopRequested;

    /// <summary>Returns true when the scene was trained (including a stop requested part way), false when training
    /// could not start or failed.</summary>
    private async Task<bool> TrainOnTrainingViewsAsync(
        int iterations, int keysPerSplat = 8, bool optimiseGeometry = false,
        int maxTrainDimension = 720, Action<TrainProgress>? onProgress = null, bool livePreview = false)
    {
        _trainStopRequested = false;
        try
        {
            var scene = _sceneManager.ActiveScene;
            if (scene == null || scene.TrainingViews.Count == 0)
            {
                Console.WriteLine("[Train] FAIL: no training views on the active scene");
                return false;
            }

            var packed = _gpuRenderer.PackedSplatBuffer;
            int n = _gpuRenderer.SplatCount;
            if (packed == null || n <= 0)
            {
                Console.WriteLine("[Train] FAIL: no packed splat buffer uploaded");
                return false;
            }

            var accel = _gpuService.WebGPUAccelerator;

            // Depth is finished; its activation arena has no more work to do and would otherwise
            // sit on the GPU while the trainer allocates (~3.9 GB after a DAv3 cascade, MEASURED).
            // &unloaddepth=1 (A/B, 2026-09-27): unload the whole model instead - see DepthEstimationService.UnloadModel.
            if (_unloadDepthBeforeTraining) _depthService.UnloadModel();
            else _depthService.ReleaseWorkingMemory();
            Console.WriteLine($"[GPU] before training: {GpuService.MemoryReport()}");

            // -- Scene extent, from the splats themselves --
            // The sort key packs depth into 18 bits, so it needs a real range to quantise
            // against. Deriving it from the scene means a room works the same way an object does.
            var aabb = await SplatBounds.ComputeAsync(accel, packed, n);
            if (aabb == null)
            {
                Console.WriteLine("[Train] FAIL: scene has no splats with opacity");
                return false;
            }
            var box = aabb.Value;   // reassigned after densification changes the scene
            Console.WriteLine(
                $"[Train] scene aabb ({box.MinX:F3},{box.MinY:F3},{box.MinZ:F3})-" +
                $"({box.MaxX:F3},{box.MaxY:F3},{box.MaxZ:F3}) diag={box.Diagonal:F3}");

            // -- Viewport --
            // The cameras carry capture resolution, which for a phone is 13 megapixels; 35 of
            // those as float RGB targets is 5.5 GB. Training runs on a downscaled copy and the
            // intrinsics come with it (CameraParams.ScaledTo).
            // One trainer viewport serves one shape, so take the majority shape and drop the
            // odd ones rather than refusing the run. Real captures are not uniform: Bathroom is
            // 34 portrait frames and one landscape, and losing that single view is obviously
            // better than losing the other 21.
            var allViews = scene.TrainingViews;
            var byShape = allViews
                .GroupBy(v => (v.Camera.Width, v.Camera.Height))
                .OrderByDescending(g => g.Count())
                .ToList();
            var views = byShape[0].ToList();
            int w = views[0].Camera.Width, h = views[0].Camera.Height;
            if (byShape.Count > 1)
            {
                string others = string.Join(", ",
                    byShape.Skip(1).Select(g => $"{g.Count()}x({g.Key.Width}x{g.Key.Height})"));
                Console.WriteLine(
                    $"[Train] training on the {views.Count} views that are {w}x{h}; " +
                    $"skipping {allViews.Count - views.Count} of another shape [{others}]");
            }

            // Bound the TOTAL target memory, not the per-view resolution.
            //
            // maxTrainDimension caps one view and says nothing about how many there are, which
            // is fine until the view count grows. MEASURED: 88 views of drjohnson came down to
            // 720x474 by that rule and still needed 88 x 720 x 474 x 3 floats = 360 MB for the
            // target stack alone, before a single trainer buffer existed, and the device was
            // lost during the first sort. That is the third limit today that watched one
            // dimension while the scaling one was somewhere else - the splat budget lived in a
            // single code path, keysPerSplat was a caller default, and now this.
            //
            // The targets are float RGB and every supervised AND held-out view is resident, so
            // the bound is views x pixels x 3 x 4 bytes.
            // The photos' own size caps training, not the cameras' import size (TrainingSize may scale up). The stack shares
            // one size, so the smallest photo sets it.
            int sourceLongest = views.Min(v => v.SourceLongestSide);
            // Exact photo size only when every photo has it (one stack size); else 0 = the even-rounded fit.
            int sourceShortest = views.All(v => v.SourceLongestSide == sourceLongest)
                && views.Select(v => v.SourceShortestSide).Distinct().Count() == 1 ? views[0].SourceShortestSide : 0;
            // The photo budget never shrinks the photos (TJ 2026-10-08: "there is no reason to cut corners"): views past it
            // stream from browser memory (TrainingTargets). Only maxTrainDimension / the photos' own size set the resolution.
            var (tw, th, shrunk) = TrainingTimeEstimate.TrainingSize(w, h, sourceLongest, maxTrainDimension, views.Count,
                long.MaxValue, sourceShortest);
            if (shrunk)
            {
                var (fw, fh) = views[0].Camera.TrainingSize(maxTrainDimension, sourceLongest);
                Console.WriteLine(
                    $"[Train] {views.Count} views would need {(long)views.Count * fw * fh * sizeof(uint) / (1024 * 1024)} MiB " +
                    $"of target stack at {maxTrainDimension}px; training at {tw}x{th} to fit " +
                    $"{MaxTargetStackBytes / (1024 * 1024)} MiB");
            }
            else if (tw != w || th != h)
            {
                Console.WriteLine(
                    $"[Train] training at {tw}x{th} (cameras {w}x{h}, photos {(sourceLongest > 0 ? sourceLongest + " px" : "of unknown size")} " +
                    $"on the longest side, setting {maxTrainDimension} px)");
            }
            w = tw; h = th;

            _trainer ??= new SplatTrainerGpu(_gpuService);
            // Set on every run, so a block's frozen context never leaks into the next training (Studio.Partition).
            _trainer.TrainableVolume = _frozenOutside;
            _trainer.AbsGrad = AbsGradOption;
            _trainer.McmcOpacityReg = McmcOption ? 0.01f : 0f;
            _trainer.McmcScaleReg = McmcOption ? 0.01f : 0f;
            _trainer.McmcNoiseLr = McmcOption ? 5e5f : 0f;
            _trainer.GrowOnlyInside = _growOnlyInside;
            if (_frozenOutside != null) Console.WriteLine("[Train] partitioned block: only splats inside its training box learn");
            _trainer.ProfilePhases = ProfileTrainPhases;
            _trainer.SkipZeroGradientSteps = SkipZeroGradientSteps;
            if (!_trainerInitialized) { _trainer.Initialize(); _trainerInitialized = true; }
            await _trainer.ResizeAsync(w, h, n, keysPerSplat);
            // By what the colours ARE (every scene load sets the renderer's flag), not by whether this trainer ever
            // converted: that once-flag outlived its scene, so a second RGB scene trained in the same tab (a second
            // project, every block after the first of a partitioned run) started from RGB read as SH DC. And a trained
            // scene trained further was converted AGAIN when the trainer was new.
            if (!_gpuRenderer.ColoursAreShDc) _trainer.ConvertRgbToShDc(packed, n);
            // Pack must DcToRgb from here on; without this the viewer clamps raw DC as unorm8.
            _gpuRenderer.ColoursAreShDc = true;

            // -- Upload every target photograph once --
            // Per-iteration upload would be 3.7 MB of traffic per step and would dominate the
            // measurement. One scratch frame is reused on the host so the WASM heap never holds
            // more than a single image.
            // Targets are stored PACKED - one RGBA8 word per pixel, not three floats. Four
            // bytes against twelve, so the same budget supervises three times as many views,
            // and views are the scarce resource: the reference trains drjohnson on roughly 230
            // images while we were using 33.
            // When they do not all fit MaxTargetStackBytes, the GPU holds as many as fit and the rest stream from browser
            // memory (TrainingTargets, through SplatTrainerGpu.StreamedTargets): never a smaller resolution.
            long viewBytes = (long)w * h * sizeof(uint);
            int residentSlots = (int)Math.Min(views.Count, Math.Max(4L, MaxTargetStackBytes / Math.Max(1L, viewBytes)));
            bool streamed = residentSlots < views.Count;
            using var streamStore = streamed ? new TrainingTargets(accel, _trainer, views.Count, residentSlots, (long)w * h) : null;
            using var residentStack = streamed ? null : accel.Allocate1D<uint>((long)views.Count * w * h);
            var targets = streamStore?.Buffer ?? residentStack!;
            _trainer.StreamedTargets = streamStore;
            if (streamed)
                Console.WriteLine($"[Train] {views.Count} views at {w}x{h} need {(long)views.Count * viewBytes / (1024 * 1024)} MiB; " +
                    $"{residentSlots} stay on the GPU ({MaxTargetStackBytes / (1024 * 1024)} MiB budget), the rest stream from browser memory");

            // &nadirmask: each 360 view's pano_from_pixel at the training resolution (NadirMask); a turned or ordinary view is not capped.
            if (SplatTrainerGpu.NadirMaskDeg > 0)
            {
                var pano = views.Select(v => v.QuarterTurns == 0 ? NadirMask.PanoFromPixel(v.Camera.ScaledTo(w, h)) : null).ToList();
                _trainer.SetViewPanoMatrices(pano);
                Console.WriteLine($"[Train] nadir mask: {pano.Count(m => m != null)} of {views.Count} views capped at {SplatTrainerGpu.NadirMaskDeg:G4} deg from straight down");
            }

            var loadStart = DateTime.UtcNow;
            for (int i = 0; i < views.Count; i++)
            {
                bool ok = await LoadTargetAsync(
                    views[i].ImageName, views[i].FromProjectStore, views[i].QuarterTurns,
                    w, h, targets, i, streamStore);
                if (!ok)
                {
                    Console.WriteLine($"[Train] FAIL: could not load target {views[i].ImageName}");
                    return false;
                }
            }
            await accel.SynchronizeAsync();
            Console.WriteLine(
                $"[Train] {views.Count} targets at {w}x{h} uploaded in " +
                $"{(DateTime.UtcNow - loadStart).TotalSeconds:F1}s");

            // &personmask: people in the 360 views (the operator) get loss weight 0 - D-FINE + SAM 2 on the stack's own pixels (PersonMasks).
            if (PersonMasks.Enabled && _trainer.PixelMaskActive)
            {
                var pano = views.Select((v, i) => (Index: i, Name: v.ImageName, Cam: v.Camera.ScaledTo(w, h), v.QuarterTurns))
                    .Where(v => v.QuarterTurns == 0 && v.Cam.RigViewFromPano != null).Select(v => (v.Index, v.Name, v.Cam)).ToList();
                if (pano.Count > 0)
                {
                    long px = (long)w * h;
                    using var people = new PersonMasks(accel, _modelSource);
                    await people.MaskAsync(_trainer, views.Count, pano,
                        i => targets.View.SubView((streamStore != null ? streamStore.Slot(i) : i) * px, px).BaseView.Cast<int>(), w, h);
                    await accel.SynchronizeAsync();   // the models' buffers are released when `people` goes; nothing may still read them
                }
                else Console.WriteLine("[PersonMask] no 360 views in this capture: nothing to mask");
            }

            // -- Geometric learning rates --
            // Position is quoted in the reference relative to the scene extent, and the extent
            // it means is the camera rig, not the object: a rate in world units is meaningless
            // without it. Scale and rotation are scale-free parameterisations (log and unit
            // quaternion), so their published rates are absolute.
            // The camera-rig radius, the scene extent the reference scales both the position
            // learning rate and the clone/split size threshold by. Needed whether or not
            // geometry is being optimised, because density control uses it too.
            // Exactly the reference's cameras_extent (dataset_readers.getNerfppNorm): 1.1 x the largest distance
            // of a TRAIN camera from their centroid. Held-out cameras do not set it there, and neither do they here.
            var rigViews = views.Where(v => v.UsedForSupervision).ToList();
            if (rigViews.Count == 0) rigViews = views.ToList();
            float rigRadius = TrainingSchedule.CamerasExtent(rigViews.Select(v => v.Camera.Position).ToList());
            if (rigRadius <= 0f) rigRadius = MathF.Max(box.Diagonal, 1e-3f);
            {
                var rig = rigViews.Select(v => v.Camera.Position).ToArray();
                _farPruneCentre = rig.Aggregate(System.Numerics.Vector3.Zero, (a, b) => a + b) / rig.Length;
                float rigSpread = MathF.Sqrt(rig.Average(c => (c - _farPruneCentre).LengthSquared()));
                _rigSpread = rigSpread;
                _shellLastAfter16 = _shellLastAfter8 = -1; _shellDensifies = 0;
                _shellByDensify16 = _shellBetween16 = _shellByDensify8 = _shellBetween8 = 0;
                _farPruneRadius = FarPruneSpreads > 0f ? FarPruneSpreads * rigSpread : 0f;
                _farGrowRadius = FarGrowSpreads > 0f ? FarGrowSpreads * rigSpread : 0f;
                if (_farGrowRadius > 0f)
                    Console.WriteLine($"[Train] far grow: no clone / split past {FarGrowSpreads:G3} camera spreads ({_farGrowRadius:F2} units)");
                if (_farPruneRadius > 0f)
                    Console.WriteLine($"[Train] far prune: splats past {FarPruneSpreads:G3} camera spreads ({_farPruneRadius:F2} units) at each densify");
            }
            _trainer.PixelGsRadius = rigRadius;   // Pixel-GS's radius is exactly this: 1.1 x the cameras' extent
            if (SplatTrainerGpu.PixelGsDepthGamma > 0f)
                Console.WriteLine($"[Train] Pixel-GS depth scaling: gamma {SplatTrainerGpu.PixelGsDepthGamma}, radius {rigRadius:F3}");

            SplatTrainerGpu.GeometryStep? geo = null;
            float positionLrInit = 0f;
            if (optimiseGeometry)
            {

                positionLrInit = PositionLrScale * 1.6e-4f * rigRadius;
                // Ceiling must use the SAME extent densify uses (rig radius), not the AABB
                // diagonal. Truck's SfM cloud has far outliers (aabb diag ~397) so
                // 0.1*diag = 39.7 let Adam grow house-sized blobs; densify's prune bar is
                // 0.1*rigRadius - and MaxScaleFraction is that same 0.1 (see its doc for why not 0.05).
                geo = new SplatTrainerGpu.GeometryStep(
                    PositionLr: positionLrInit,
                    LogScaleLr: ScaleLrStart,
                    RotationLr: 0.001f,
                    MinScale: 1e-6f,
                    MaxScale: MaxScaleFraction * MathF.Max(rigRadius, 1e-3f));

                Console.WriteLine(
                    $"[Train] geometry ON: scene extent {rigRadius:F3} (1.1 x train rig, reference), " +
                    $"posLr {geo.Value.PositionLr:G3}, scaleLr {geo.Value.LogScaleLr:G3}, " +
                    $"rotLr {geo.Value.RotationLr:G3}, scale in " +
                    $"[{geo.Value.MinScale:G3}, {geo.Value.MaxScale:G3}]");
            }

            // Only supervised views drive the loss. Held-out ones are loaded and evaluated so
            // the run reports a number that means something, and never fitted.
            var supervised = new List<int>();
            for (int i = 0; i < views.Count; i++)
                if (views[i].UsedForSupervision) supervised.Add(i);

            // Fit ONE view, as a capacity test.
            //
            // Supervised PSNR sits at 15-18 dB on views the model trains on directly, where a
            // working 3DGS reaches 30+. That is not a generalisation failure, it is a failure
            // to fit data we are handing it - and the two want completely different fixes. With
            // a single view and enough iterations the model can simply memorise the image, so
            // whatever PSNR it plateaus at is the CEILING of the forward and backward passes.
            // If that ceiling is ~18 dB the defect is in the renderer or the gradients, and no
            // amount of supervision, density or scheduling will move it.
            if (FitSingleViewIndex >= 0 && FitSingleViewIndex < views.Count)
            {
                supervised = new List<int> { FitSingleViewIndex };
                Console.WriteLine(
                    $"[Train] CAPACITY TEST: fitting view {FitSingleViewIndex} " +
                    $"({views[FitSingleViewIndex].ImageName}) ALONE. Supervised PSNR is now a " +
                    "ceiling on what this rasteriser and its gradients can express, not a " +
                    "reconstruction quality. Held-out numbers are meaningless here.");
            }
            if (supervised.Count == 0)
            {
                Console.WriteLine("[Train] FAIL: every view is held out - nothing to fit to");
                return false;
            }
            Console.WriteLine(
                $"[Train] supervising on {supervised.Count} views, " +
                $"{views.Count - supervised.Count} held out");
            var depthTargets = DepthLossOption > 0f || FreeSpaceOption > 0f || SolidSurfaceOption > 0f ? _multiViewService.LastDepthTargets : null;
            _trainer.SolidSurfaceMargin = SolidSurfaceMargin;
            _trainer.NeedleRegWeight = NeedleRegOption.Weight;
            _trainer.NeedleRegRatio = NeedleRegOption.Ratio;
            if (NeedleRegOption.Weight > 0f) Console.WriteLine($"[Train] needle regulariser: weight {NeedleRegOption.Weight:G3}, largest / middle axis above {NeedleRegOption.Ratio:G3}");
            if (SplatTrainerGpu.DualOpacity)
                Console.WriteLine($"[Train] two opacities: {(_trainer.DualOpacityActive ? "on" : "REQUESTED BUT NOT BUILT")} - the depth terms reach only the geometric " +
                    $"opacity, alpha' starts at {SplatTrainerGpu.AppearanceOpacityInit:G3}");
            _trainer.SolidSurfaceDetail = SolidSurfaceDetail;
            _trainer.SolidSurfaceEdge = SolidSurfaceEdge;
            _trainer.SolidSurfaceAgree = SolidSurfaceAgreeOption;
            _trainer.SolidSurfaceOpacityOnly = SolidSurfaceOpacityOnlyOption;
            if (SolidSurfaceOption > 0f)
                Console.WriteLine(depthTargets == null ? "[Train] solid surface: the generate kept no depth maps - off"
                    : !SplatTrainerGpu.FreeSpace ? "[Train] solid surface: the trainer could not build it - off"
                    : $"[Train] solid surface: weight {SolidSurfaceOption:G3}" + (SolidSurfaceEnd < 1f ? $" -> {SolidSurfaceOption * SolidSurfaceEnd:G3}" : "") +
                      $", opaque by {1f + SolidSurfaceMargin:P0} of the photo's depth, radius {FreeSpaceRadius}" +
                      (SolidSurfaceDetail.Hi > SolidSurfaceDetail.Lo ? $", off where the photo's detail > {SolidSurfaceDetail.Lo:G3}..{SolidSurfaceDetail.Hi:G3}" : "") +
                      (SolidSurfaceOpacityOnlyOption ? ", opacity only (no geometry)" : "") +
                      (SolidSurfaceAgreeOption ? (depthTargets.Agree != null ? $", only where another view corroborates the map (within {DepthFusionInit.AgreementRelTol:P0})" : ", agreement map MISSING - no push") : "") +
                      (SolidSurfaceEdge.Radius > 0 ? $", off within {SolidSurfaceEdge.Radius} map px of a depth edge > x{SolidSurfaceEdge.Ratio:G3}" : ""));
            _trainer.FreeSpaceMargin = FreeSpaceMargin;
            _trainer.FreeSpaceRadius = FreeSpaceRadius;
            _trainer.FreeSpaceCover = FreeSpaceCover;
            _trainer.FreeSpaceFarDepth = FreeSpaceFarOption > 0f ? FreeSpaceFarOption * rigRadius : 0f;
            _trainer.FreeSpaceAgree = FreeSpaceAgreeOption;
            if (FreeSpaceOption > 0f && FreeSpaceAgreeOption)
                Console.WriteLine(depthTargets?.Agree != null
                    ? $"[Train] free space: only where another view corroborates the map (within {DepthFusionInit.AgreementRelTol:P0})"
                    : "[Train] free space: agreement map MISSING - free space everywhere (as default)");
            if (FreeSpaceOption > 0f && FreeSpaceFarOption > 0f)
                Console.WriteLine($"[Train] free space far cut: off past {FreeSpaceFarOption:G3} x rig radius {rigRadius:G4} = {FreeSpaceFarOption * rigRadius:G4}");
            if (FreeSpaceOption <= 0f) Console.WriteLine("[Train] free space: off (Floater cleanup Off, or &freespace=0)");
            if (FreeSpaceOption > 0f)
                Console.WriteLine(depthTargets == null ? "[Train] free space: the generate kept no depth maps - off"
                    : !SplatTrainerGpu.FreeSpace ? "[Train] free space: the trainer could not build it - off"
                    : $"[Train] free space: weight {FreeSpaceOption:G3}, in front = closer than {1f - FreeSpaceMargin:P0} of the photo's depth, radius {FreeSpaceRadius}" +
                      (FreeSpaceCover ? ", scaled by the opacity behind (cover)" : ""));
            var censusDepth = DepthCarveOption || DepthCheckOption ? _multiViewService.LastDepthTargets : null;
            if (DepthCarveOption || DepthCheckOption)
                Console.WriteLine(censusDepth == null
                    ? "[Floaters] photo depth: the generate kept no depth maps - census against the render's surface only"
                    : $"[Floaters] photo depth: {supervised.Count(i => CensusDepthFor(views[i], censusDepth) != null)} of {supervised.Count} " +
                      $"supervised views have a map; {(DepthCarveOption ? "carving" : "measuring")} at {DepthCarveMargin:P0} in front, radius {DepthCarveRadius}");
            if (DepthLossOption > 0f)
                Console.WriteLine(depthTargets == null
                    ? "[Train] depth supervision: the generate kept no depth maps - off"
                    : $"[Train] depth supervision: {supervised.Count(i => views[i].QuarterTurns == 0 && depthTargets.Views.ContainsKey(views[i].ImageIndex))} " +
                      $"of {supervised.Count} supervised views have a depth map; weight {DepthLossOption:G3} -> {DepthLossOption * DepthLossEndFraction:G3}");
            // The Mip 3D-filter floor is measured against the photos the scene is fitted to, at the training size.
            _trainer.SetMipCameras(supervised.Select(i => views[i].Camera.ScaledTo(w, h)).ToList());
            // Camera refinement: per-view Adam state, and the step sizes in this capture's units.
            PoseAdam? poseAdam = null;
            float poseSpread = 1f;
            if (RefinePoses || RefineTestPosesOnly)
            {
                _trainer.EnsurePoseSlots(views.Count);
                poseAdam = new PoseAdam(views.Count);
                var centroid = System.Numerics.Vector3.Zero;
                foreach (var v in views) centroid += v.Camera.Position;
                centroid /= views.Count;
                poseSpread = Math.Max(1e-6f, views.Max(v => System.Numerics.Vector3.Distance(v.Camera.Position, centroid)));
                Console.WriteLine($"[Train] refining camera poses: rotation {PoseLrRotation:G3} rad, translation {PoseLrTranslation:G3} x spread {poseSpread:F3} per update, decaying to 10%");
            }
            if (UseExposureGains)
            {
                _trainer.ResetExposure(views.Count);
                _trainer.ExposureGainsOnly = ExposureGainsOnlyOption;
                Console.WriteLine($"[Train] per-photo exposure: {views.Count} " +
                    (ExposureGainsOnlyOption ? "per-channel gains" : "affine colour transforms") + ", lr 0.01 -> 0.001");
            }
            if (SplatTrainerGpu.RandomBackground)
                Console.WriteLine($"[Train] random background each step, {(SplatTrainerGpu.ZeroMeanBackground ? "zero-mean [-0.5, 0.5]" : "[0, 1]")} x {SplatTrainerGpu.BackgroundAmplitude:G3} (scored and shown over black)");
            if (SplatTrainerGpu.MipFilter > 0)
                Console.WriteLine($"[Train] Mip 3D filter {SplatTrainerGpu.MipFilter}: scale floor = filter x depth / focal over {supervised.Count} cameras");

            // -- Size the key budget from a measurement, not a guess --
            // How many tiles a splat covers is a property of the scene: TempleRing wants about
            // 3, a room wants about 13. Probe one view, then resize once if the budget was
            // short. This must happen before InitOptimizerState, because Resize reallocates.
            {
                // EVERY view, not one, and not only the supervised ones. Demand varies a lot
                // between views - on Bathroom the first view fits and 6% of the rest do not, so
                // a single probe reports success and the run then loses gradients on 94 frames.
                //
                // Held-out views are included because they are RENDERED during evaluation. One
                // that overflows loses splats and scores an incomplete image, which reads as
                // "that pose is bad" rather than "that frame was truncated" - and with geometry
                // enabled a view can cross the threshold part-way through a run, so the same
                // view scores differently for a reason that has nothing to do with quality.
                int peak = 0;
                foreach (int si in Enumerable.Range(0, views.Count))
                {
                    var probeCam = views[si].Camera.ScaledTo(w, h);
                    var (pn, pf) = SplatBounds.DepthRangeFor(box, probeCam);
                    await _trainer.RenderForwardAsync(packed, n, probeCam, pn, pf, readback: false);
                    peak = Math.Max(peak, _trainer.LastKeyDemand);
                }
                if (peak > n * keysPerSplat)
                {
                    int want = (int)Math.Ceiling(peak * 1.25 / n);
                    Console.WriteLine(
                        $"[Train] peak demand {peak:N0} keys for {n:N0} splats " +
                        $"({peak / (double)n:F1} per splat) across {views.Count} views " +
                        $"({supervised.Count} supervised, {views.Count - supervised.Count} held out); " +
                        $"re-sizing to {want} per splat with 25% headroom");
                    // The target STACK is a separate allocation and stays filled; Resize only
                    // reallocates the trainer's own per-frame buffers.
                    await _trainer.ResizeAsync(w, h, n, want);
                }
            }

            // A scene that already has SH bands (a saved trained scene, a merged partitioned one) keeps them: the
            // trainer's bands start from the scene's rather than zero, so the baseline below - and a 0-iteration call,
            // which only scores - sees the colours the viewer draws.
            if (_gpuRenderer.ColoursAreShDc && _gpuRenderer.ShDegree > 0 && _gpuRenderer.ShRestBuffers is { } sceneSh)
            {
                _trainer.SeedShRestFrom(sceneSh, n);
                _trainer.ActiveShDegree = _gpuRenderer.ShDegree;
                Console.WriteLine($"[Train] SH bands from the scene (degree {_gpuRenderer.ShDegree})");
            }

            // -- Baseline: how well does the untrained scene already explain each photo? --
            var baseline = await EvaluateAsync(_trainer, packed, n, views, targets, box);
            WarnOnEvalOverflow(baseline, views.Count);

            if (McmcOption && _scheduleOffset == 0 && _frozenOutside == null)
            {
                _gpuMcmc ??= new GpuMcmc(accel);
                _gpuMcmc.Reinitialise(packed.View, n, 0.5f, 0.1f);
                Console.WriteLine($"[MCMC] start: {n:N0} Gaussians at opacity 0.5, scale x0.1; relocation + growth every " +
                    $"{DensifyEveryIters} iters from {DensifyFromIter} to {McmcUntilIter}, cap {Math.Min(MaxDensifiedSplats, _trainer.MaxTrainableSplats(_trainer.KeysPerSplat)):N0}");
            }
            _trainer.InitOptimizerState(packed, n);

            // -- Optimise --
            var start = DateTime.UtcNow;
            var runMarks = new Dictionary<int, double>(); // TrainingTimeEstimate.Marks reached: elapsed s per training megapixel
            int overflowed = 0;
            // Loss is per VIEW, and views differ in how much of the frame the temple covers, so
            // comparing iteration 0 against iteration N compares two different pictures. Average
            // over a full cycle of views instead - that is the only comparable quantity here.
            double cycleSum = 0;
            int cycleN = 0;
            var curve = new List<EvalScores>();
            var probeIterations = TrainingSchedule.ProbeIterations(iterations, supervised.Count);
            var deadViews = new List<int>();
            var liveFraction = new float[supervised.Count];
            var keysPerView = new int[supervised.Count];
            var lossPerView = new float[supervised.Count];
            int totalCycles = iterations / Math.Max(1, supervised.Count);
            var viewOrder = new int[supervised.Count];
            for (int k = 0; k < viewOrder.Length; k++) viewOrder[k] = k;
            var viewRng = new Random(ShuffleViewsSeed);
            if (ShuffleViews)
                Console.WriteLine($"[Train] view order: shuffled every epoch (seed {ShuffleViewsSeed})");

            // Count, over the FIRST full cycle, how many views ever move each splat. Measured at
            // the start because it is a property of the INITIALISATION - a stack of per-view
            // depth shells - not of anything the optimiser subsequently does.
            _trainer.ResetViewSupport(n);
            double firstCycle = double.NaN, lastCycle = double.NaN;
            int itersDone = iterations;
            long lastReportTicks = 0, lastPreviewTicks = 0;
            // &cputimes=1: CPU ms inside TrainStepAsync on steps that do not read the loss (no wait in them since
            // &deferkeys, so this is the encode cost), the loop's wall ms per step, and the yield's ms per step.
            // Encode close to wall = CPU-bound (batch the passes); well under = GPU-bound.
            double cpuStepMs = 0, cpuDelayMs = 0, cpuDensifyMs = 0, cpuDrainMs = 0; int cpuSteps = 0, cpuIters = 0; long cpuLoopStart = 0;
            for (int it = 0; it < iterations; it++)
            {
                if (CpuTimesOption && cpuLoopStart == 0) cpuLoopStart = System.Diagnostics.Stopwatch.GetTimestamp();
                if (_trainStopRequested)
                {
                    itersDone = it;
                    Console.WriteLine($"[Train] stopped on request after {it} of {iterations} iterations");
                    break;
                }
                // Every schedule below runs on the GLOBAL iteration (Studio.Partition: a coarse model then blocks that
                // refine it are one run's 0..total, not separate runs each starting at 0). Outside a partition g == it.
                int g = it + _scheduleOffset;
                int scheduleTotal = _scheduleTotal > 0 ? _scheduleTotal : iterations;
                // A block continues the coarse model's SH schedule: restarted at degree 0, the frozen context would
                // render without the bands it learned.
                _trainer.ActiveShDegree = Math.Min(ShMaxDegree, SphericalHarmonics.DegreeForIteration(ShDegreeRamp ? g : 1 << 20));
                if (it == 0 || it == 1000 || it == 2000 || it == 3000)
                    Console.WriteLine($"[Train] SH degree -> {_trainer.ActiveShDegree} at iter {it}");

                // Decay the position rate as the reference does, 100x across the run. Rebuilt
                // per iteration because it is the only rate that changes; the others are
                // scale-free parameterisations (log scale, unit quaternion) and stay put.
                if (geo is { } g0)
                    geo = g0 with
                    {
                        PositionLr = TrainingSchedule.ExponentialLr(
                            positionLrInit, positionLrInit * PositionLrDecay,
                            g, PositionLrMaxSteps > 0 ? PositionLrMaxSteps : scheduleTotal),
                        // &scalelrend: the log-scale rate decays over the run too (Brush v0.3.0: 0.01 -> 0.006).
                        LogScaleLr = ScaleLrEnd > 0f
                            ? TrainingSchedule.ExponentialLr(ScaleLrStart, ScaleLrEnd, g, scheduleTotal) : g0.LogScaleLr,
                    };

                // Slot in `supervised` for this iteration: file order, or a fresh permutation per epoch
                // (ShuffleViews, the reference's viewpoint_stack). Per-view census arrays index by slot.
                int pos = it % supervised.Count;
                if (pos == 0 && ShuffleViews) TrainingSchedule.ShuffleEpoch(viewOrder, viewRng);
                int si = viewOrder[pos];
                int vi = supervised[si];
                var cam = views[vi].Camera.ScaledTo(w, h);
                var (near, far) = SplatBounds.DepthRangeFor(box, cam);

                _trainer.SetTargetFrom(targets, vi);
                if (depthTargets != null)
                {
                    if (views[vi].QuarterTurns == 0 && depthTargets.Views.TryGetValue(views[vi].ImageIndex, out var dt))
                    {
                        _trainer.SetDepthTarget(depthTargets.Maps, dt.Offset, dt.Width, dt.Height, dt.Scale, depthTargets.Agree);
                        _trainer.DepthLossWeight = DepthLossOption > 0f
                            ? TrainingSchedule.ExponentialLr(DepthLossOption, DepthLossOption * DepthLossEndFraction, it, iterations) : 0f;
                        _trainer.FreeSpaceWeight = FreeSpaceOption;
                        _trainer.SolidSurfaceWeight = SolidSurfaceOption > 0f && SolidSurfaceEnd < 1f
                            ? TrainingSchedule.ExponentialLr(SolidSurfaceOption, SolidSurfaceOption * Math.Max(SolidSurfaceEnd, 1e-4f), it, iterations)
                            : SolidSurfaceOption;
                    }
                    else _trainer.SetDepthTarget(null);
                }
                // The loss is read only where it is used: every census step (per-view loss), each cycle's
                // end (the cycle mean), and the last step. In between it sums on the GPU, so those steps
                // cost no CPU-GPU round trip; NaN = not read this step.
                bool readLoss = it < supervised.Count || it % supervised.Count == supervised.Count - 1
                    || it == iterations - 1;
                if (UseExposureGains) _trainer.ExposureLr = TrainingSchedule.ExponentialLr(0.01f, 0.001f, it, iterations);
                long stepT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                float loss = await _trainer.TrainStepAsync(packed, n, cam, near, far, opacityLr: TrainOpacityLr, geometry: geo,
                    readLoss: readLoss, poseSlot: poseAdam != null && geo != null && !RefineTestPosesOnly ? vi : -1,
                    exposureSlot: UseExposureGains ? vi : -1);
                if (CpuTimesOption && !readLoss)
                {
                    cpuStepMs += System.Diagnostics.Stopwatch.GetElapsedTime(stepT0).TotalMilliseconds;
                    cpuSteps++;
                }

                // How much of the gradient survives the fixed-point atomic? Gradients cross it
                // as scaled integers, and dL/d(pixel) is 1/(3*W*H) - about 1e-6 at this
                // resolution - so a small splat's position gradient can be only a few QUANTA.
                // If most splats quantise to zero the geometry cannot move and the run would
                // look like a bad learning rate. Not gated on geometry: the colour/opacity
                // stale-step fraction matters either way, and at 6 KB a call this is cheap.
                if (it < supervised.Count) _trainer.AccumulateViewSupport(n);

                // Census: does every supervised view actually produce gradients?
                //
                // View 0 produces NONE - measured, 0.0% of 79,922 splats, and 3,000 iterations
                // fitting it alone moved the loss 1.4% and made PSNR worse. A view that
                // contributes no gradient is a photograph being paid for and ignored, and
                // nothing downstream can tell: the loss it reports is real, it just never
                // reaches a parameter. One sync per view, once, over the first cycle.
                if (it < supervised.Count)
                {
                    var st = await _trainer.ReadGradientStatsAsync(n);
                    // Overflow truncates the key list; backward then disagrees with forward and
                    // looks "dead". Do not drop the view - the next Resize from peak demand
                    // fixes it (MEASURED Truck: 5-9/95 marked dead only on the undersized
                    // first cycle, keys fit after re-size).
                    if (st.ColourLive == 0 && st.CentreLive == 0 && st.ConicLive == 0
                        && !_trainer.LastOverflowed)
                        deadViews.Add(vi);
                    liveFraction[si] = (float)(st.ColourLive / (double)Math.Max(1, n));

                    // Splits the question in two. A view that emitted NO keys was culled before
                    // rasterisation, so the bug is in projection, depth range or tiling. A view
                    // that emitted keys and still produced no gradient lost them in the backward
                    // pass. Those are different files.
                    keysPerView[si] = _trainer.LastKeyCount;
                    lossPerView[si] = loss;

                    // For a view that produced nothing, ask WHERE it was lost.
                    if (st.ColourLive == 0 && st.CentreLive == 0 && st.ConicLive == 0)
                    {
                        var (dl, pk, meanC, meanT, nanKeys, nanT, fracT) =
                            await _trainer.ReadBackwardStagesAsync();
                        Console.WriteLine(
                            $"[Train]   STAGE PROBE view {vi} {ShortName(views[vi].ImageName)}: " +
                            $"loss {loss:F4}, keys {_trainer.LastKeyCount:N0}, " +
                            $"mean|rgb| {meanC:G4}, mean T {meanT:G4} " +
                            $"(T==1-MAX_ALPHA at {fracT:P1} of pixels, NaN T {nanT}), " +
                            $"max|dL/dpix| {dl:G4}, max|gradPerKey| {pk:G4} (NaN keys {nanKeys}/4096 sampled)" +
                            (_trainer.LastOverflowed ? ", OVERFLOW" : "") + " -> " +
                            (_trainer.LastOverflowed ? "KEY OVERFLOW (not marking dead)"
                             : meanC <= 1e-8 ? "FORWARD rendered black (nothing for backward to credit)"
                             : dl <= 0 ? "LOSS SHADER produced no pixel gradient"
                             : pk <= 0 ? "RASTER_BACKWARD dropped a live render"
                             : "SCATTER dropped it"));
                        if (!_trainer.LastOverflowed && meanC > 1e-8 && dl > 0 && pk <= 0)
                            Console.WriteLine("[Train]     forensics: " +
                                await _trainer.ReadDeadViewForensicsAsync(packed, n));
                    }
                }
                if (it == supervised.Count - 1)
                {
                    await ReportViewSupportAsync(n);
                    ReportViewCensus(views, supervised, deadViews, liveFraction,
                        keysPerView, lossPerView);
                    // Do not drop dead views permanently: after ConicScale=2^26 geometry is live,
                    // and ignoring end_idx in raster_backward is meant to revive them. Dropping
                    // removed 4-9 Truck views that still contribute loss (MEASURED).
                    if (deadViews.Count > 0)
                        Console.WriteLine(
                            $"[Train] keeping {deadViews.Count} dead-at-census views in the " +
                            "supervised set (not dropping); adam skips zero-grad splats.");
                    // supervised = DropDeadViews(supervised, deadViews, views);
                    if (PruneUnconstrainedAfterCycle)
                    {
                        var pruned = await PruneUnconstrainedAsync(packed, n);
                        if (pruned != null)
                        {
                            (packed, n) = pruned.Value;
                            var refreshed = await SplatBounds.ComputeAsync(accel, packed, n);
                            if (refreshed != null) box = refreshed.Value;
                        }
                    }
                }
                if (DensifyEveryIters > 0 && !McmcOption) _trainer.AccumulateDensifyStats(n, packed, cam);   // MCMC samples by opacity

                // Density control on an ITERATION schedule, like the reference: every 100
                // iterations from 500 until half way, then the model is left to settle.
                if (g >= DensifyFromIter)
                {
                    // Kerbl densify_until_iter is absolute 15_000, not half the run. A 7k
                    // checkpoint densifies for the whole 7k; gating on iterations*0.5 stopped
                    // growth (and the opacity resets that share this gate) halfway through.
                    bool stillGrowing = g < (McmcOption ? McmcUntilIter : DensifyUntilIter);
                    // Each schedule is checked on its OWN period. Nesting the reset inside the
                    // densify period would silently disable it whenever the two are not
                    // multiples of one another - a whitelist of one, in arithmetic form.
                    bool densifying = DensifyEveryIters > 0 && stillGrowing
                        && (g + 1) % DensifyEveryIters == 0;
                    // Skip an opacity reset that leaves less than one full interval to recover.
                    // MEASURED Truck 7K: reset at 6000 dropped held-out 16.51 -> 12.37 and
                    // COMPARE averaged the dip; Kerbl's 30k run has 9k settle after the last
                    // reset, a 7k run only has 1k. The reset still fires at 3000.
                    bool resetOpacity = !McmcOption && OpacityResetEveryIters > 0 && stillGrowing
                        && (g + 1) % OpacityResetEveryIters == 0
                        && (scheduleTotal - (g + 1)) >= OpacityResetEveryIters;
                    // In-training carve (&carveevery=N): census the photos and zero the floaters' opacity right before a
                    // densify step, whose faint-prune then removes them and leaves the scene time to re-fit the gap. Never
                    // on a reset iteration (every opacity is about to become faint).
                    if (densifying && !resetOpacity && CarveEveryIters > 0 && CarveFloaterShare > 0f
                        && (g + 1) % CarveEveryIters == 0)
                        await CarveDuringTrainingAsync(packed, n, views, supervised, box, w, h, g + 1, DepthCarveOption ? censusDepth : null);
                    if (densifying || resetOpacity)
                    {
                        // Do NOT RecalibrateGradientScales here from fixed-point stats.
                        // TrainStep already sizes ConicScale from float grad_c before scatter;
                        // re-fitting from post-scatter quanta at 25% target fought that and left
                        // conic live at ~0.1% (MEASURED truck7k-initcap). Densify only grows
                        // the model; scales stay where the last step put them.
                        if (CpuTimesOption)
                        {
                            // The CPU runs ahead of the GPU between sync points: drain first, so densify is timed alone.
                            long drain0 = System.Diagnostics.Stopwatch.GetTimestamp();
                            await accel.SynchronizeAsync();
                            cpuDrainMs += System.Diagnostics.Stopwatch.GetElapsedTime(drain0).TotalMilliseconds;
                        }
                        long dens0 = System.Diagnostics.Stopwatch.GetTimestamp();
                        if (densifying && !McmcOption && MultiViewDensifyViews > 0)
                            await GateDensifyByMultiViewErrorAsync(packed, n, views, targets, supervised, box, w, h, g + 1);
                        var grown = McmcOption
                            ? await McmcStepAsync(packed, n, (uint)(4321 + g))
                            : await DensifyAsync(
                                packed, n, rigRadius, densifying, resetOpacity,
                                DensifyProbeOption ? (views, targets, box, supervised) : null);
                        if (CpuTimesOption) cpuDensifyMs += System.Diagnostics.Stopwatch.GetElapsedTime(dens0).TotalMilliseconds;
                        if (grown != null)
                        {
                            (packed, n) = grown.Value;
                            var refreshed = await SplatBounds.ComputeAsync(accel, packed, n);
                            if (refreshed != null) box = refreshed.Value;
                        }
                    }
                }

                if (probeIterations.Contains(it))
                    await ReportGradientHealthAsync(n, vi);
                if (_trainer.LastOverflowed) overflowed++;

                if (!float.IsNaN(loss))
                {
                    // loss is the mean over LastLossSteps steps, so this sums the same per-step losses.
                    cycleSum += (double)loss * _trainer.LastLossSteps;
                    cycleN += _trainer.LastLossSteps;
                }
                if (it % supervised.Count == supervised.Count - 1)
                {
                    if (poseAdam != null && !RefineTestPosesOnly)
                    {
                        // Each supervised view was stepped once this cycle: one pose update each, from that gradient.
                        float decay = 1f - 0.9f * Math.Min(1f, (it + 1f) / iterations);
                        var pg = await _trainer.ReadPoseGradsAsync(views.Count);
                        int moved = 0; float rotSum = 0f, transSum = 0f;
                        foreach (int svi in supervised)
                        {
                            var (m, r, t) = poseAdam.Step(views[svi].Camera, pg.AsSpan(svi * 6, 6), svi,
                                PoseLrRotation * decay, PoseLrTranslation * poseSpread * decay);
                            if (m) { moved++; rotSum += r; transSum += t; }
                        }
                        int pc = (it + 1) / supervised.Count;
                        if (pc % 5 == 1 && moved > 0)
                            Console.WriteLine($"[Train] cycle {pc,4} poses: {moved} views stepped, mean {rotSum / moved * 180f / MathF.PI:F4} deg / {transSum / moved / poseSpread:P3} of spread");
                        // Never silently: c19 refined nothing for a whole run (the gradient buffer was freed on resize).
                        if (moved == 0 && geo != null)
                            Console.WriteLine($"[Train] WARNING cycle {pc,4}: camera refinement is on but no camera got a pose gradient");
                    }
                    double mean = cycleSum / cycleN;
                    if (double.IsNaN(firstCycle)) firstCycle = mean;
                    lastCycle = mean;
                    int cycle = (it + 1) / supervised.Count;
                    if (cycle % 5 == 1 || cycle == 1)
                    {
                        double secs = (DateTime.UtcNow - start).TotalSeconds;
                        Console.WriteLine(
                            $"[Train] cycle {cycle,4} mean loss {mean:F6} " +
                            $"({secs:F1}s, {(it + 1) / Math.Max(secs, 1e-6):F1} it/s)");
                        if (_trainer.ProfilePhases)
                            Console.WriteLine($"[Train] cycle {cycle,4} phases: {_trainer.TakePhaseProfile()}");
                        if (SplatTrainerGpu.GpuTimes)
                            Console.WriteLine($"[Train] cycle {cycle,4} gpu: {_trainer.TakeGpuTimes()}");
                        if (CpuTimesOption && cpuIters > 0)
                        {
                            double loopMs = System.Diagnostics.Stopwatch.GetElapsedTime(cpuLoopStart).TotalMilliseconds / cpuIters;
                            Console.WriteLine($"[Train] cycle {cycle,4} cpu: TrainStepAsync {cpuStepMs / Math.Max(1, cpuSteps):F2} ms " +
                                $"(steps without a loss read), loop {loopMs:F2} ms/step, yield {cpuDelayMs / cpuIters:F2} ms/step, " +
                                $"densify {cpuDensifyMs / cpuIters:F2} ms/step (of it the apply probe {_probeMs / cpuIters:F2}), drained before densify {cpuDrainMs / cpuIters:F2} ms/step");
                            if (_densifyStageMs.Count > 0)
                                Console.WriteLine($"[Train] cycle {cycle,4} densify stages (ms per step): " + string.Join(", ",
                                    _densifyStageMs.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key} {kv.Value / cpuIters:F2}")));
                            _densifyStageMs.Clear();
                            cpuStepMs = cpuDelayMs = cpuDensifyMs = cpuDrainMs = _probeMs = 0; cpuSteps = cpuIters = 0;
                            cpuLoopStart = System.Diagnostics.Stopwatch.GetTimestamp();
                        }
                    }

                    // Held-out PSNR DURING the run, not only at the ends.
                    //
                    // Bathroom starts at 12.41 dB held out and finishes at 10.81 while its
                    // supervised number climbs, and two endpoints cannot tell the difference
                    // between "peaks early then declines" and "degrades from the first step".
                    // Those want opposite responses - the first is early stopping, the second
                    // is a learning rate or a regulariser - so the curve is the measurement,
                    // and guessing between them without it is how a day gets spent on the
                    // wrong one.
                    // Densify BEFORE evaluating, so the reported number is of the scene that
                    // will keep training rather than the one that just stopped existing.
                    if (HeldOutEveryCycles > 0 && cycle % HeldOutEveryCycles == 0)
                    {
                        var sample = await EvaluateAsync(_trainer, packed, n, views, targets, box);
                        curve.Add(sample);
                        Console.WriteLine($"[Train] cycle {cycle,4} {sample.Describe()}");
                    }
                    cycleSum = 0; cycleN = 0;
                }

                if (System.Array.IndexOf(TrainingTimeEstimate.Marks, it + 1) >= 0)
                    runMarks[it + 1] = (DateTime.UtcNow - start).TotalSeconds / TrainingTimeEstimate.Megapixels(w, h);

                // Progress about once a second, and (project runs) a fresh display pack every two seconds so the
                // viewer shows the scene improving - training writes straight to the splat data and the viewer
                // draws a packed copy that is otherwise only rebuilt when training ends.
                if (onProgress != null || livePreview)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    long freq = System.Diagnostics.Stopwatch.Frequency;
                    if (onProgress != null && now - lastReportTicks >= freq)
                    {
                        lastReportTicks = now;
                        onProgress(new TrainProgress(it + 1, iterations, n, (DateTime.UtcNow - start).TotalSeconds));
                    }
                    if (livePreview && now - lastPreviewTicks >= 2 * freq)
                    {
                        lastPreviewTicks = now;
                        _gpuRenderer.RepackForDisplay();
                    }
                }

                // Yield to the browser. A tight await loop still starves rAF on some drivers,
                // and a starved page is a lost device.
                if (it % 4 == 3)
                {
                    long d0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    await Task.Delay(1);
                    if (CpuTimesOption) cpuDelayMs += System.Diagnostics.Stopwatch.GetElapsedTime(d0).TotalMilliseconds;
                }
                if (CpuTimesOption) cpuIters++;
            }
            double total = (DateTime.UtcNow - start).TotalSeconds;
            // Depth supervision is a training loss only: held-out refinement and scoring below run without it.
            _trainer.SetDepthTarget(null);
            _trainer.DepthLossWeight = 0f;
            _trainer.FreeSpaceWeight = 0f;
            _trainer.SolidSurfaceWeight = 0f;
            onProgress?.Invoke(new TrainProgress(itersDone, iterations, n, total));
            // Fewer iterations than one cycle (one pass over the supervised views: TruckFull 200 iters < 219 views) never
            // closes a cycle, and this printed "NaN -> NaN" as if training had diverged. Report the partial cycle instead.
            string lossText = !double.IsNaN(firstCycle) ? $"mean loss/cycle {firstCycle:F6} -> {lastCycle:F6}"
                : cycleN > 0 ? $"mean loss {cycleSum / cycleN:F6} over {itersDone} iters (under one {supervised.Count}-view cycle)"
                : "no finite loss";
            Console.WriteLine(
                $"[Train] {itersDone} iters in {total:F1}s ({itersDone / Math.Max(total, 1e-6):F1} it/s), {lossText}");
            if (runMarks.Count > 0)
            {
                TrainMarks = TrainingTimeEstimate.Merge(TrainMarks, runMarks);
                Console.WriteLine($"[Train] device time marks at {w}x{h} (s per training megapixel, the project page's estimate): " +
                    string.Join(", ", runMarks.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key}: {kv.Value:F1}")));
            }
            if (overflowed > 0)
                Console.WriteLine(
                    $"[Train] WARNING: {overflowed}/{iterations} iterations overflowed the key " +
                    $"buffer (keysPerSplat={_trainer.KeysPerSplat}) - those gradients are incomplete");

            // Held-out views carry SfM poses too: refine them against the finished scene (photometric, splats frozen -
            // zero learning rates) before scoring, as camera-refining pipelines evaluate, or the score measures how far
            // the refined training cameras moved from the unrefined test ones rather than the scene.
            if (poseAdam != null && geo is { } g1)
            {
                var frozen = g1 with { PositionLr = 0f, LogScaleLr = 0f, RotationLr = 0f };
                int refined = 0;
                // Over black, as the views are scored: a random background would only add noise to the pose gradient.
                bool randomBg = SplatTrainerGpu.RandomBackground;
                SplatTrainerGpu.RandomBackground = false;
                try
                {
                for (int hv = 0; hv < views.Count; hv++)
                {
                    if (views[hv].UsedForSupervision) continue;
                    var p0 = views[hv].Camera.Position;
                    var f0 = System.Numerics.Vector3.Normalize(views[hv].Camera.Forward);
                    float loss0 = float.NaN, loss1 = float.NaN;
                    for (int k = 0; k < PoseTestIterations; k++)
                    {
                        var hc = views[hv].Camera.ScaledTo(w, h);
                        var (hn, hf) = SplatBounds.DepthRangeFor(box, hc);
                        _trainer.SetTargetFrom(targets, hv);
                        bool readEnds = k == 0 || k == PoseTestIterations - 1;
                        float l = await _trainer.TrainStepAsync(packed, n, hc, hn, hf, colourLr: 0f, opacityLr: 0f, geometry: frozen,
                            readLoss: readEnds, poseSlot: hv);
                        if (k == 0) loss0 = l; else if (readEnds) loss1 = l;
                        var hg = await _trainer.ReadPoseGradsAsync(views.Count);
                        float d2 = 1f - 0.9f * k / Math.Max(1f, PoseTestIterations - 1f);
                        poseAdam.Step(views[hv].Camera, hg.AsSpan(hv * 6, 6), hv, PoseLrRotation * d2, PoseLrTranslation * poseSpread * d2);
                    }
                    // Per photo: how far the refinement moved it and what it bought (2026-10-13: one held-out Bathroom photo lost
                    // 2.5 dB with free space on and nothing in the logs said whether its pose went elsewhere).
                    var f1 = System.Numerics.Vector3.Normalize(views[hv].Camera.Forward);
                    float turnDeg = MathF.Acos(Math.Clamp(System.Numerics.Vector3.Dot(f0, f1), -1f, 1f)) * 180f / MathF.PI;
                    float moved = (views[hv].Camera.Position - p0).Length() / Math.Max(poseSpread, 1e-6f);
                    Console.WriteLine($"[Train] held-out pose {hv} {views[hv].ImageName}: turned {turnDeg:F2} deg, moved {moved:P1} of the " +
                        $"camera spread, step loss {loss0:G4} -> {loss1:G4}");
                    refined++;
                }
                }
                finally { SplatTrainerGpu.RandomBackground = randomBg; }
                Console.WriteLine($"[Train] held-out poses refined against the frozen scene: {refined} views x {PoseTestIterations} steps");
            }

            if (UseExposureGains)
            {
                await ReportExposureAsync(views, supervised);
                if (await _trainer.FoldMeanExposureAsync(packed, n, supervised) is { } fold)
                    Console.WriteLine($"[Train] exposure: the photos' mean folded into the scene (gains {fold.M00:F3}/{fold.M11:F3}/{fold.M22:F3}, " +
                        $"offsets {fold.B0:+0.000;-0.000}/{fold.B1:+0.000;-0.000}/{fold.B2:+0.000;-0.000}) - the viewer shows the average photo's exposure");
            }

            int bubbled = await CameraBubbleAsync(packed, n, views, supervised, "end")
                + await ViewSupportCarveAsync(packed, n, views, supervised, "end");
            if (await FloaterCensusAsync(packed, n, views, targets, box, w, h, censusDepth) || bubbled > 0)
            {
                // The end carve only zeroes opacity. Nothing densifies after it, so without this the scene was SAVED with
                // them: Bathroom 7K kept 113,942 of 705,744 splats (16%) at opacity 0 - file size and draw cost for nothing.
                var compacted = await DensifyAsync(packed, n, rigRadius, densify: false, resetOpacity: false, pruneOnly: true);
                if (compacted != null) (packed, n) = compacted.Value;
            }

            var fitted = await EvaluateAsync(_trainer, packed, n, views, targets, box, logPerView: true);
            WarnOnEvalOverflow(fitted, views.Count);
            if (DumpHeldOption) await DumpHeldEvalFramesAsync(packed, n, views, targets, box);
            if (DepthDumpOption > 0) await DumpDepthDiagnosticsAsync(packed, n, views, box);
            if (BlobPickOption) await BlobPickAsync(packed, n, views, supervised, targets, box);
            await ReportHeldOutFittedGainsAsync(_trainer, packed, n, views, targets, box);
            await ReportHeldOutCrossMatchAsync(_trainer, packed, n, views, targets, box);

            Console.WriteLine(
                $"[Train] trainer supervised PSNR {baseline.SupPsnr:F2} -> {fitted.SupPsnr:F2} dB, " +
                $"SSIM {baseline.SupSsim:F4} -> {fitted.SupSsim:F4}");
            Console.WriteLine(
                $"[Train] trainer HELD OUT   PSNR {baseline.HeldPsnr:F2} -> {fitted.HeldPsnr:F2} dB, " +
                $"SSIM {baseline.HeldSsim:F4} -> {fitted.HeldSsim:F4}");

            // The comparable number. Endpoints are single samples of an oscillation; this is
            // what an A/B should be read off.
            if (curve.Count >= 2)
                Console.WriteLine(
                    $"[Train] COMPARE: held-out mean over {curve.Count} samples - " +
                    $"PSNR {curve.Average(c => c.HeldPsnr):F3} dB, " +
                    $"SSIM {curve.Average(c => c.HeldSsim):F4} " +
                    $"(baseline before training: PSNR {baseline.HeldPsnr:F3}, SSIM {baseline.HeldSsim:F4})");

            ReportCurve(curve);

            // View-dependent colour: hand the viewer the SH bands the trainer learned, at the degree it reached.
            // It used to draw DC only - one colour per splat from every angle.
            _gpuRenderer.SetShRest(_trainer.CopyShRestForDisplay(n), _trainer.ActiveShDegree);
            if (ViewerShDegreeCap is int cap) _gpuRenderer.CapShDegree(cap);
            Console.WriteLine($"[Train] viewer SH degree {_gpuRenderer.ShDegree}");

            // The display renderer reads a packed vertex buffer built at upload time; training
            // wrote straight through to the splat data behind it.
            _gpuRenderer.RepackForDisplay();
            Console.WriteLine("[Train] DONE");
            return true;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Train] FAIL: {ex}");
            return false;
        }
    }

    /// <summary>
    /// &amp;carve=S: remove (opacity 0) every splat with at least share S of its blending weight in front of the photos'
    /// surfaces (SplatTrainerGpu.Floaters); 0 = census only. DEFAULT 0.9 with <see cref="CarveEveryIters"/> 1000 and
    /// <see cref="CarveUnseen"/> since 2026-10-07 (TJ: Bicycle "floaters EVERYWHERE" once the camera moves).
    /// MEASURED Bicycle360, COLMAP poses, 7K, 1024 px, llffhold=8, held out: no carve (e1) 25.01 dB / SSIM 0.7630 with
    /// 3.8% of all blending weight in front of the surfaces; end-only carve (e2) 24.85 / 0.7613; carve during training
    /// (e3) 24.97 / 0.7643 with 0.1% left in front, and off the photo path the sky drips and haze gone, trees intact.
    /// Share 0.8 (e4) 24.955 / 0.7634, no visible gain. An isolated opaque splat reads ~0.5 (its soft rim lies in front of
    /// what is behind it), so the share stays well above that.
    /// </summary>
    public static float CarveFloaterShare { get; set; } = 0.9f;
    /// <summary>&amp;carvemargin=M: in front = closer than (1 - M) x the photo's surface depth at that pixel.</summary>
    public static float CarveFrontMargin { get; set; } = 0.1f;
    /// <summary>&amp;carveevery=N: also carve floaters every N iterations while densifying (0 = only at the end).</summary>
    public static int CarveEveryIters { get; set; } = 1000;
    /// <summary>&amp;carveunseen=1: the end-of-training carve also removes splats with under 1 px of weight in every photo.</summary>
    public static bool CarveUnseen { get; set; } = true;
    /// <summary>&amp;carveunseenpx=W: "unseen" = under W pixels of blending weight summed over every photo (default 1).</summary>
    public static float CarveUnseenMinWeight { get; set; } = 1f;

    /// <summary>One in-training carve: census over the supervised views, floaters' opacity to 0 (the densify step that
    /// follows prunes them).</summary>
    /// <summary>
    /// FastGS's multi-view gate (<see cref="MultiViewDensifyViews"/>): count, over K supervised views sampled without replacement
    /// (seeded by the iteration, so a run repeats), the high-error pixels each splat blends into, then zero the densify gradient of
    /// every splat under (<see cref="MultiViewDensifyMinAvg"/> + 1) x K. The training loop sets its own target and renders afresh every
    /// step, so the views rendered here leave nothing behind.
    /// </summary>
    private async Task GateDensifyByMultiViewErrorAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets, IReadOnlyList<int> supervised,
        SplatBounds.Aabb box, int w, int h, int iter)
    {
        if (_trainer!.TrainableVolume != null || supervised.Count == 0) return;   // a partitioned block keeps its own growth rules
        var t0 = DateTime.UtcNow;
        int k = Math.Min(MultiViewDensifyViews, supervised.Count);
        var pool = supervised.ToList();
        var rng = new Random(7919 * iter + 17);
        _trainer.ResetErrorCount(n);
        for (int s = 0; s < k; s++)
        {
            int pick = rng.Next(pool.Count);
            int vi = pool[pick];
            pool.RemoveAt(pick);
            _trainer.SetTargetFrom(targets, vi);
            var cam = views[vi].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            await _trainer.AccumulateErrorCountAsync(packed, n, cam, near, far, MultiViewDensifyThreshold);
        }
        uint minTotal = (uint)((MultiViewDensifyMinAvg + 1) * k);
        _trainer.GateDensifyStatsByErrorCount(n, minTotal);
        if (MultiViewDensifyLogEvery > 0 && (++_mvGateCount % MultiViewDensifyLogEvery) == 1)
        {
            // CPU transfer: one diagnostic histogram per few densifies (how many splats the gate lets grow), not the scene.
            var counts = await _trainer.ReadErrorCountAsync(n);
            int pass = counts.Count(c => c >= minTotal);
            Console.WriteLine($"[MVDensify] iter {iter}: {k} views, {pass:N0} of {n:N0} splats ({(n > 0 ? pass / (double)n : 0):P1}) " +
                $"may grow (>= {minTotal} high-error px), {(DateTime.UtcNow - t0).TotalMilliseconds:F0} ms");
        }
    }
    int _mvGateCount;
    /// <summary>Print the gate's pass rate every Nth densify (0 = never; the read is a diagnostic).</summary>
    public static int MultiViewDensifyLogEvery { get; set; } = 10;

    private async Task CarveDuringTrainingAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, IReadOnlyList<int> supervised, SplatBounds.Aabb box, int w, int h, int iter,
        DepthFusionInit.DepthTargets? depthRef)
    {
        if (_trainer!.TrainableVolume != null) return;   // frozen context: see FloaterCensusAsync
        var t0 = DateTime.UtcNow;
        _trainer!.ResetFloaterCensus(n);
        foreach (int vi in supervised)
        {
            var cam = views[vi].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            var dref = CensusDepthFor(views[vi], depthRef);
            await _trainer.AccumulateFloaterCensusAsync(packed, n, cam, near, far, dref != null ? DepthCarveMargin : CarveFrontMargin, dref);
        }
        var r = await _trainer.ClassifyFloatersAsync(packed, n, CarveFloaterShare, minWeight: 1f, carve: true);
        await CameraBubbleAsync(packed, n, views, supervised, $"iter {iter}");
        await ViewSupportCarveAsync(packed, n, views, supervised, $"iter {iter}");
        Console.WriteLine($"[Floaters] iter {iter}{(depthRef != null ? " (vs photo depth)" : "")}: carved {r.Floaters:N0} of {n:N0} " +
            $"({(DateTime.UtcNow - t0).TotalSeconds:F1}s, {r.FloaterWeight / Math.Max(1e-9, r.WeightByFront.Sum()):P2} of the weight)");
    }

    /// <summary>
    /// The floater census over every supervised view, reported always; with <see cref="CarveFloaterShare"/> the floaters
    /// are removed and the supervised views scored before and after, so the carve's cost on the photos is on record.
    /// </summary>
    /// <summary>What the per-photo exposures learned: each photo's gain (mean of the diagonal) and colour cast.</summary>
    private async Task ReportExposureAsync(IReadOnlyList<TrainingView> views, IReadOnlyList<int> supervised)
    {
        var e = await _trainer!.ReadExposureAsync(views.Count);
        if (e.Length < views.Count * 12) return;
        var parts = new List<string>();
        var gains = new List<float>();
        foreach (int v in supervised)
        {
            int o = v * 12;
            float r = e[o], g = e[o + 5], b = e[o + 10], gain = (r + g + b) / 3f;
            gains.Add(gain);
            parts.Add($"{v}:{gain:F3}({r / gain:F2},{g / gain:F2},{b / gain:F2})+{(e[o + 3] + e[o + 7] + e[o + 11]) / 3f:+0.000;-0.000}");
        }
        Console.WriteLine($"[Train] exposure per photo, gain(r,g,b cast)+offset: gains {gains.Min():F3}..{gains.Max():F3}; " +
            string.Join(" ", parts));
    }

    /// <returns>True when splats were carved (opacity 0), so the caller compacts them away.</returns>
    private async Task<bool> FloaterCensusAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n, IReadOnlyList<TrainingView> views,
        MemoryBuffer1D<uint, Stride1D.Dense> targets, SplatBounds.Aabb box, int w, int h, DepthFusionInit.DepthTargets? photoDepth = null)
    {
        // A partitioned block's frozen context must come out exactly as it went in (as the unconstrained prune skips it).
        if (_trainer!.TrainableVolume != null) { Console.WriteLine("[Floaters] skipped: partitioned block (frozen context)"); return false; }
        // The measurement (TJ 2026-10-13: floaters never show in the depth maps): weight in front of the photos' own depth,
        // before the end carve and after it, whatever the carve measures against.
        if (photoDepth != null) await MeasureAgainstPhotoDepthAsync(packed, n, views, box, w, h, photoDepth, "before the end carve");
        var depthRef = DepthCarveOption ? photoDepth : null;
        var t0 = DateTime.UtcNow;
        _trainer!.ResetFloaterCensus(n);
        foreach (var v in views)
        {
            if (!v.UsedForSupervision) continue;
            var cam = v.Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            var dref = CensusDepthFor(v, depthRef);
            await _trainer.AccumulateFloaterCensusAsync(packed, n, cam, near, far, dref != null ? DepthCarveMargin : CarveFrontMargin, dref);
        }
        bool carve = CarveFloaterShare > 0f;
        // An isolated opaque splat reads ~0.5 (its soft rim lies in front of whatever is behind it - the trainer gate's
        // analytic box), so the report's floater line uses 0.9 when no carve share was asked for.
        float share = carve ? CarveFloaterShare : 0.9f;
        // The before/after scores are a measurement: only a run with held-out photos (&llffhold) pays the extra pass.
        bool measuring = views.Any(v => !v.UsedForSupervision);
        EvalScores? before = carve && measuring ? await EvaluateAsync(_trainer, packed, n, views, targets, box) : null;
        var report = await _trainer.ClassifyFloatersAsync(packed, n, share, minWeight: CarveUnseenMinWeight, carve, carve && CarveUnseen);
        Console.WriteLine($"[Floaters] census{(depthRef != null ? $" vs photo depth at {DepthCarveMargin:P0}," : "")} at {CarveFrontMargin:P0} in front, floater = front share >= {share:P0} " +
            $"({(DateTime.UtcNow - t0).TotalSeconds:F1}s): {report}");
        if (before is { } b)
        {
            var after = await EvaluateAsync(_trainer, packed, n, views, targets, box);
            Console.WriteLine($"[Floaters] CARVED {report.Floaters:N0} floaters{(CarveUnseen ? $" + {report.Unseen:N0} unseen" : "")}: supervised PSNR {b.SupPsnr:F3} -> {after.SupPsnr:F3} dB, " +
                $"SSIM {b.SupSsim:F4} -> {after.SupSsim:F4}; held out {b.HeldPsnr:F3} -> {after.HeldPsnr:F3} dB, " +
                $"SSIM {b.HeldSsim:F4} -> {after.HeldSsim:F4}");
        }
        // Carved splats have opacity 0 and paint nothing: the census now reads what the saved scene will hold.
        if (photoDepth != null && carve) await MeasureAgainstPhotoDepthAsync(packed, n, views, box, w, h, photoDepth, "after the end carve");
        // The independent one: the held-out photos' own depth maps, on the scene as it will be saved (no-op without held-out photos).
        if (photoDepth != null) await MeasureAgainstPhotoDepthAsync(packed, n, views, box, w, h, photoDepth, "(final scene)", heldOut: true);
        // Surface thickness of the scene as it will be saved (TJ 2026-12-07: a see-through pine cone and walls that are not
        // walls, which every measure above passed): the training photos' views, and the held-out photos' if there are any.
        var thSup = await MeasureSurfaceThicknessAsync(packed, n, views.Where(v => v.UsedForSupervision).Select(v => v.Camera.ScaledTo(w, h)), box);
        Console.WriteLine($"[Thickness] training photos (final scene): {thSup}");
        if (views.Any(v => !v.UsedForSupervision))
        {
            var thHeld = await MeasureSurfaceThicknessAsync(packed, n, views.Where(v => !v.UsedForSupervision).Select(v => v.Camera.ScaledTo(w, h)), box);
            Console.WriteLine($"[Thickness] held-out photos (final scene): {thHeld}");
        }
        return carve && (report.Floaters > 0 || (CarveUnseen && report.Unseen > 0));
    }

    /// <summary>
    /// Measure only: SURFACE THICKNESS (SplatTrainerGpu.SurfaceThickness) over <paramref name="cams"/>, each already scaled to
    /// the trainer's viewport. Resets the floater census (as <see cref="MeasureAgainstPhotoDepthAsync"/> does).
    /// </summary>
    private async Task<SplatTrainerGpu.SurfaceThickness> MeasureSurfaceThicknessAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IEnumerable<CameraParams> cams, SplatBounds.Aabb box)
    {
        _trainer!.ResetFloaterCensus(n);
        foreach (var cam in cams)
        {
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            await _trainer.AccumulateFloaterCensusAsync(packed, n, cam, near, far, CarveFrontMargin);
        }
        return await _trainer.ReadSurfaceThicknessAsync();
    }

    /// <summary>
    /// Measure only: the census of every supervised view against its photo's depth map, reported as the share of all
    /// blending weight in front of the photos' depth (the floater measure held-out PSNR cannot give: every held-out photo
    /// sits beside a training photo, where a floater lines up with what is behind it) and the per-pixel agreement of the
    /// render's surface with the maps (their scale check).
    /// <para>
    /// <paramref name="heldOut"/>: the HELD-OUT photos instead (TJ, 2026-10-13: "use the depth map from that held out
    /// image"). Their maps never reach training - free space and the depth loss train against the supervised photos'
    /// maps, so the supervised measure partly grades its own homework; this one does not. Still DAv3's estimate, not
    /// ground truth (a blown-out window, a mirror).
    /// </para>
    /// </summary>
    private async Task MeasureAgainstPhotoDepthAsync(MemoryBuffer1D<float, Stride1D.Dense> packed, int n, IReadOnlyList<TrainingView> views,
        SplatBounds.Aabb box, int w, int h, DepthFusionInit.DepthTargets photoDepth, string when, bool heldOut = false)
    {
        if (heldOut && !views.Any(v => !v.UsedForSupervision && CensusDepthFor(v, photoDepth) != null)) return;
        _trainer!.ResetFloaterCensus(n);
        foreach (var v in views)
        {
            if (v.UsedForSupervision == heldOut) continue;
            var dref = CensusDepthFor(v, photoDepth);
            if (dref == null) continue;
            var cam = v.Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            await _trainer.AccumulateFloaterCensusAsync(packed, n, cam, near, far, DepthCarveMargin, dref);
        }
        var agreement = await _trainer.ReadDepthAgreementAsync();
        var r = await _trainer.ClassifyFloatersAsync(packed, n, CarveFloaterShare > 0f ? CarveFloaterShare : 0.9f, minWeight: CarveUnseenMinWeight, carve: false);
        double all = r.WeightByFront.Sum();
        string tag = heldOut ? "HELD-OUT PHOTO DEPTH" : "PHOTO DEPTH";
        Console.WriteLine($"[Floaters] {tag} {when}: {(all > 0 ? r.FrontWeight / all : 0):P2} of all weight in front of the photos' depth " +
            $"(at {DepthCarveMargin:P0}, radius {DepthCarveRadius}); {r}");
        Console.WriteLine($"[Floaters] {tag} agreement {when}: {agreement}");
    }

    /// <summary>
    /// The oscillation is the point of the curve, so report its SPREAD rather than leaving six
    /// log lines to be compared by eye. MEASURED on Bathroom: held-out PSNR swings 2.74 dB
    /// within a run and 1.40 dB between two runs of the SAME configuration, which is larger
    /// than most of the differences anyone would want to read off the endpoints.
    /// </summary>
    private static void ReportCurve(IReadOnlyList<EvalScores> curve)
    {
        if (curve.Count < 2) return;

        // The MEAN is the comparison statistic, not the last value.
        //
        // Held-out oscillates - measured at 1.88 to 1.99 dB of spread within a single run - so
        // the final number is one sample of that oscillation, and two runs of the SAME
        // configuration differed by 1.52 dB. Comparing endpoints cannot resolve anything smaller
        // than the swing, and averaging whole extra runs to beat it costs GPU hours. The mean
        // over the samples already collected has roughly half the standard error of one of them,
        // for free.
        static string Line(string metric, IReadOnlyList<float> v) =>
            $"{metric} mean {v.Average():F4} (min {v.Min():F4} max {v.Max():F4} " +
            $"spread {v.Max() - v.Min():F4} last {v[^1]:F4})";

        var psnr = curve.Select(c => c.HeldPsnr).ToList();
        var ssim = curve.Select(c => c.HeldSsim).ToList();
        Console.WriteLine($"[Train] held-out curve over {curve.Count} samples: {Line("PSNR", psnr)}");
        Console.WriteLine($"[Train] held-out curve over {curve.Count} samples: {Line("SSIM", ssim)}");
    }

    /// <summary>
    /// A view that overflowed the key buffer during EVALUATION scored an incomplete render. The
    /// run summary only counts overflow during training iterations, so without this the two
    /// cases are indistinguishable in the log.
    /// </summary>
    private static void WarnOnEvalOverflow(EvalScores scores, int viewCount)
    {
        if (scores.Overflowed == 0) return;
        Console.WriteLine(
            $"[Train] WARNING: {scores.Overflowed} of {viewCount} views overflowed the key buffer " +
            "during evaluation - those scores are of an incomplete render, not of the scene");
    }

    /// <summary>
    /// Drop every splat no supervised view constrained over the first cycle.
    ///
    /// Returns the compacted buffer, or null when every splat already earned its place.
    /// </summary>
    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)?> PruneUnconstrainedAsync(
        MemoryBuffer1D<float, Stride1D.Dense> packed, int n)
    {
        if (_trainer!.TrainableVolume != null)
        {
            // Frozen context gets no gradient by design, so the census would call all of it unconstrained.
            Console.WriteLine("[Train] prune unconstrained: skipped (partitioned block - the rest of the scene is frozen context)");
            return null;
        }
        uint[] support = await _trainer!.ReadViewSupportCountsAsync(n);
        var plan = SplatDensityControl.PruneUnconstrained(support);
        if (plan.Remove.Count == 0)
        {
            Console.WriteLine("[Train] prune unconstrained: nothing to drop");
            return null;
        }
        if (plan.Remove.Count >= n)
        {
            // do NOT prune everything - a census that says the whole scene is dead is a
            // measurement bug or a dead-view cascade, not a cue to delete the reconstruction.
            Console.WriteLine(
                $"[Train] prune unconstrained REFUSED: would drop all {n:N0} splats " +
                "(support census says every splat is unconstrained)");
            return null;
        }

        Console.WriteLine(
            $"[Train] prune unconstrained: dropping {plan.Remove.Count:N0} of {n:N0} " +
            $"({plan.Remove.Count * 100.0 / n:F1}%) that no supervised view constrained");
        return await ApplySplatPlanAsync(packed, n, plan, resetOpacity: false, logTag: "Train");
    }

    /// <summary>
    /// Drop supervised views that produced no gradient in the census. Paying for their loss
    /// while their backward pass writes nothing is supervision in name only, and measured as
    /// half the Bathroom views today.
    /// </summary>
    static List<int> DropDeadViews(
        IReadOnlyList<int> supervised, IReadOnlyList<int> dead,
        IReadOnlyList<TrainingView> views)
    {
        if (dead.Count == 0) return supervised.ToList();
        var drop = new HashSet<int>(dead);
        var kept = supervised.Where(v => !drop.Contains(v)).ToList();
        if (kept.Count == 0)
        {
            Console.WriteLine(
                "[Train] dead-view drop REFUSED: every supervised view is dead - " +
                "keeping the original set so training still runs something");
            return supervised.ToList();
        }
        Console.WriteLine(
            $"[Train] dropping {dead.Count} dead supervised views, " +
            $"{kept.Count} remain. Dead: " +
            string.Join(", ", dead.Take(8).Select(v => $"{v}:{ShortName(views[v].ImageName)}")) +
            (dead.Count > 8 ? ", ..." : ""));
        return kept;
    }

    /// <summary>
    /// One MCMC density step (<see cref="McmcOption"/>, <see cref="GpuMcmc"/>): relocate the dead, grow 5% toward the cap,
    /// install the result like a densify. Null when there was nothing to do.
    /// </summary>
    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)?> McmcStepAsync(
        MemoryBuffer1D<float, Stride1D.Dense> packed, int n, uint seed)
    {
        int cap = Math.Min(MaxDensifiedSplats, _trainer!.MaxTrainableSplats(_trainer.KeysPerSplat));
        _gpuMcmc ??= new GpuMcmc(_gpuService.WebGPUAccelerator);
        var step = await _gpuMcmc.RunAsync(packed.View, n, cap, grow: true, seed, _trainer.TrainableVolume);
        _trainer.ResetDensifyStats();
        if (step == null) return null;
        var (r, s) = step.Value;
        try
        {
            return await InstallGrownSetAsync(r.Packed, n, r.Count, false, "MCMC", s.ToString(),
                (prior, grown, zeroSlot) => _trainer.CarryOptimizerRowsAsync(prior, grown, r.AdamSources, r.FeatureSources, zeroSlot));
        }
        finally
        {
            r.AdamSources.Dispose();
            r.FeatureSources.Dispose();
        }
    }

    /// <summary>
    /// One adaptive density control step: clone, split, prune, and rebuild the splat buffer.
    ///
    /// Returns the new buffer and count, or null when nothing changed.
    ///
    /// CPU transfer: the whole splat buffer, both ways. It is deliberate rather than a lapse.
    /// The decision changes the splat COUNT, so every trainer buffer has to be reallocated and
    /// the optimiser state reseeded regardless; at 80k splats the round trip is 4.5 MB against
    /// a step that already reallocates tens of megabytes, and it runs once every hundred
    /// iterations. A GPU clone/split needs a prefix sum and a compaction pass, and that is
    /// worth writing when the splat count makes it worth writing, not before it works at all.
    /// </summary>
    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)?> DensifyAsync(
        MemoryBuffer1D<float, Stride1D.Dense> packed, int n, float sceneExtent,
        bool densify, bool resetOpacity,
        (IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets,
         SplatBounds.Aabb box, IReadOnlyList<int> supervised)? probe = null, bool pruneOnly = false)
    {
        // On the device (GpuDensify): the host path read the whole scene back every densify, unpacked,
        // rebuilt and repacked it - four copies in the wasm heap - and threw OutOfMemoryException at ~2.0M
        // splats on Truck (MEASURED 2026-09-24). Only counters and an 8 KiB histogram cross now.
        int budget = Math.Min(MaxDensifiedSplats, _trainer!.MaxTrainableSplats(_trainer.KeysPerSplat));
        _gpuDensify ??= new GpuDensify(_gpuService.WebGPUAccelerator);
        DensifyStage("start");
        (int Far8, int Far16, int Far16Opaque) shellBefore = default;
        if (ShellLogOption && !pruneOnly && _rigSpread > 0f)
        {
            shellBefore = await CountShellsAsync(packed, n);
            if (_shellLastAfter16 >= 0)
            {
                _shellBetween16 += shellBefore.Far16 - _shellLastAfter16;
                _shellBetween8 += shellBefore.Far8 - _shellLastAfter8;
            }
        }
        var r = await _gpuDensify.RunAsync(packed.View, n, _trainer.DensifyStatsView, _trainer.MaxRadiusView,
            new GpuDensify.Options(sceneExtent, _hadOpacityReset, budget, resetOpacity && OpacityResetCaps,
                Seed: (uint)(1234 + n), NoOp: !pruneOnly && (DensifyNoOp || !densify), Trainable: _trainer.TrainableVolume,
                GrowOnlyInside: _trainer.GrowOnlyInside, PruneOnly: pruneOnly,
                FarCentre: _farPruneCentre, FarRadius: _trainer.TrainableVolume == null ? _farPruneRadius : 0f,
                FarGrowRadius: _trainer.TrainableVolume == null ? _farGrowRadius : 0f,
                SubtractPruned: RelocateOption && SplatDensityControl.BrushGrowth && !pruneOnly && _trainer.TrainableVolume == null));
        if (RelocateOption && SplatDensityControl.BrushGrowth && !pruneOnly && _trainer.TrainableVolume == null
            && r.PrunedFaint + r.PrunedBig > 0)
        {
            int pruned = r.PrunedFaint + r.PrunedBig;
            var r2 = await _gpuDensify.RunAsync(r.Packed.View, r.Count, _trainer.DensifyStatsView, _trainer.MaxRadiusView,
                new GpuDensify.Options(sceneExtent, _hadOpacityReset, budget, false, Seed: (uint)(4321 + n), RelocateCount: pruned));
            var adam = _gpuDensify.ComposeSources(r2.AdamSources, r2.Count, r.AdamSources);
            var feat = _gpuDensify.ComposeSources(r2.FeatureSources, r2.Count, r.FeatureSources);
            await _gpuService.WebGPUAccelerator.SynchronizeAsync();
            Console.WriteLine($"[Densify] relocated {r2.Count - r.Count:N0} of {pruned:N0} pruned onto survivors drawn by opacity");
            r.Packed.Dispose(); r.AdamSources.Dispose(); r.FeatureSources.Dispose();
            r2.AdamSources.Dispose(); r2.FeatureSources.Dispose();
            r = r with { Packed = r2.Packed, Count = r2.Count, AdamSources = adam, FeatureSources = feat, Cloned = r.Cloned + (r2.Count - r.Count) };
        }

        DensifyStage("plan (GpuDensify)");
        // Always report, including - especially including - when the answer is "nothing".
        Console.WriteLine(
            $"[Densify] signal: {r.Visible * 100.0 / n:F1}% of {n:N0} splats visible, {r.Candidates:N0} over the " +
            $"{SplatDensityControl.GradientThreshold:G3} gradient bar; plan: {r}");
        if (_trainer.TrainableVolume is { } frozenBox)
        {
            // Partitioned block: the frozen context must pass through densify untouched. CPU transfer: four counts.
            var a = _gpuService.WebGPUAccelerator;
            int pre = await _splatEditor.CountAsync(a, packed, n, SplatEditor.Volume.Rows(0, n)) - await _splatEditor.CountAsync(a, packed, n, frozenBox);
            int post = await _splatEditor.CountAsync(a, r.Packed, r.Count, SplatEditor.Volume.Rows(0, r.Count)) - await _splatEditor.CountAsync(a, r.Packed, r.Count, frozenBox);
            Console.WriteLine($"[Densify] frozen context (visible, outside the block's box): {pre:N0} before this step's plan, {post:N0} after" +
                (post < pre ? " - LOST CONTEXT" : ""));
            if (post < pre && DiagnoseFrozenDensify)
            {
                DiagnoseFrozenDensify = false;   // once: a ~35 MB readback
                // CPU transfer: diagnosis only (&frozendiag=1) - which frozen splats the plan dropped, and why.
                const int F = SplatFormat.Floats;
                var pin = await packed.CopyToHostAsync<float>(0, (long)n * F);
                var feat = await r.FeatureSources.CopyToHostAsync<int>(0, r.Count);
                var st = await _trainer.DensifyStatsView.SubView(0, (long)n * 2).CopyToHostAsync();
                var rad = await _trainer.MaxRadiusView.SubView(0, n).CopyToHostAsync();
                var kept = new bool[n];
                foreach (int s in feat) if (s >= 0) kept[s] = true;
                int shown = 0, missing = 0, insideCpu = 0;
                for (int i = 0; i < n; i++)
                {
                    int o = i * F;
                    if (kept[i] || pin[o + 9] <= 0f || SplatEditor.Inside(frozenBox, pin[o], pin[o + 1], pin[o + 2])) continue;
                    missing++;
                    if (shown++ < 8)
                        Console.WriteLine($"[Densify] dropped frozen splat {i}: pos ({pin[o]:G6}, {pin[o + 1]:G6}, {pin[o + 2]:G6}) " +
                            $"opacity {pin[o + 9]:G4} scale ({pin[o + 6]:G3}, {pin[o + 7]:G3}, {pin[o + 8]:G3}) " +
                            $"grad sum {st[i * 2]:G3} over {st[i * 2 + 1]} views, max radius {rad[i]:G3} px");
                }
                for (int i = 0; i < n; i++) if (!kept[i] && SplatEditor.Inside(frozenBox, pin[i * F], pin[i * F + 1], pin[i * F + 2])) insideCpu++;
                Console.WriteLine($"[Densify] frozen diagnosis: {missing:N0} frozen (CPU Inside) splats with no row in the plan; " +
                    $"{insideCpu:N0} inside ones removed (prunes + split parents)");
                // The same step on a FRESH GpuDensify: this one was first launched in the coarse run, with no volume.
                var fresh = new GpuDensify(a);
                var r2 = await fresh.RunAsync(packed.View, n, _trainer.DensifyStatsView, _trainer.MaxRadiusView,
                    new GpuDensify.Options(sceneExtent, _hadOpacityReset, budget, resetOpacity && OpacityResetCaps,
                        Seed: (uint)(1234 + n), NoOp: DensifyNoOp || !densify, Trainable: frozenBox));
                int post2 = await _splatEditor.CountAsync(a, r2.Packed, r2.Count, SplatEditor.Volume.Rows(0, r2.Count))
                    - await _splatEditor.CountAsync(a, r2.Packed, r2.Count, frozenBox);
                Console.WriteLine($"[Densify] frozen diagnosis: the same step on a fresh GpuDensify keeps {post2:N0} of {pre:N0} " +
                    $"frozen ({r2})");
                r2.Packed.Dispose(); r2.AdamSources.Dispose(); r2.FeatureSources.Dispose();
            }
        }

        if (r.Added == 0 && r.Removed == 0 && !resetOpacity && !DensifyNoOp)
        {
            r.Packed.Dispose(); r.AdamSources.Dispose(); r.FeatureSources.Dispose();
            _trainer.ResetDensifyStats();
            return null;
        }
        if (resetOpacity)
        {
            _hadOpacityReset = true;
            Console.WriteLine(
                $"[Densify] opacity reset to at most {SplatDensityControl.OpacityResetTo} " +
                "- every Gaussian now has to re-earn its place, and the size prunes are live");
        }

        // Score a few supervised views on either side of the apply. A clone renders as the same
        // Gaussian twice and a split as two smaller ones, so the image should barely move; a
        // large drop here is the APPLY path (remap, re-init, re-upload), not the plan.
        long probe0 = System.Diagnostics.Stopwatch.GetTimestamp();
        string before = probe != null
            ? await ProbeViewsAsync(_trainer, packed, n, probe.Value.views, probe.Value.targets,
                probe.Value.box, probe.Value.supervised)
            : "";
        _probeMs += System.Diagnostics.Stopwatch.GetElapsedTime(probe0).TotalMilliseconds;
        (MemoryBuffer1D<float, Stride1D.Dense> packed, int n)? result;
        try
        {
            result = await InstallGrownSetAsync(r.Packed, n, r.Count, resetOpacity && OpacityResetCaps, "Densify", r.ToString(),
                (prior, grown, zeroSlot) => _trainer.CarryOptimizerRowsAsync(prior, grown, r.AdamSources, r.FeatureSources, zeroSlot));
        }
        finally
        {
            r.AdamSources.Dispose();
            r.FeatureSources.Dispose();
        }
        if (probe != null && result != null)
        {
            long probe1 = System.Diagnostics.Stopwatch.GetTimestamp();
            string after = await ProbeViewsAsync(_trainer, result.Value.packed, result.Value.n,
                probe.Value.views, probe.Value.targets, probe.Value.box, probe.Value.supervised);
            _probeMs += System.Diagnostics.Stopwatch.GetElapsedTime(probe1).TotalMilliseconds;
            Console.WriteLine($"[Densify] apply probe (supervised PSNR): before {before} -> after {after}" +
                (DensifyNoOp ? " [NO-OP plan]" : ""));
        }
        if (ShellLogOption && !pruneOnly && _rigSpread > 0f)
        {
            var (packedAfter, nAfter) = result ?? (packed, n);
            var after = await CountShellsAsync(packedAfter, nAfter);
            _shellByDensify16 += after.Far16 - shellBefore.Far16;
            _shellByDensify8 += after.Far8 - shellBefore.Far8;
            _shellLastAfter16 = after.Far16; _shellLastAfter8 = after.Far8;
            _shellDensifies++;
            if (_shellDensifies % 5 == 1)
                Console.WriteLine($"[Shell] densify {_shellDensifies}: past 16 spreads {shellBefore.Far16:N0} -> {after.Far16:N0} " +
                    $"(opacity > 0.3: {after.Far16Opaque:N0}), past 8 {shellBefore.Far8:N0} -> {after.Far8:N0} of {nAfter:N0}; " +
                    $"so far past 16: +{_shellByDensify16:N0} by densify, {_shellBetween16:+#;-#;0} between; past 8: " +
                    $"+{_shellByDensify8:N0} by densify, {_shellBetween8:+#;-#;0} between");
        }
        return result;
    }

    /// <summary>
    /// Held-out forensics. MEASURED Truck 7K no-densify: supervised 10.59 -> 19.51 dB while
    /// HELD OUT went 10.57 -> 10.72, i.e. stayed at the untrained baseline, yet a free camera
    /// between the supervised poses rendered a photo-quality truck. A model that generalises to
    /// a free pose but scores at baseline on every held-out pose is being scored against the
    /// WRONG picture or from the WRONG pose. So: render each of the first three held-out views
    /// and score that one render against EVERY target. If the best match is not its own index,
    /// the view/target/pose bookkeeping is the bug, not the optimiser.
    /// </summary>
    static async Task ReportHeldOutCrossMatchAsync(
        SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets,
        SplatBounds.Aabb box)
    {
        var (w, h) = trainer.Size;
        int shown = 0;
        for (int i = 0; i < views.Count && shown < 3; i++)
        {
            if (views[i].UsedForSupervision) continue;
            shown++;
            var cam = views[i].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            await trainer.RenderForwardAsync(packed, n, cam, near, far, readback: false);
            double own = 0, best = double.NegativeInfinity; int bestJ = -1;
            for (int j = 0; j < views.Count; j++)
            {
                var (psnr, _) = await trainer.ScoreAgainstAsync(targets, j);
                if (j == i) own = psnr;
                if (psnr > best) { best = psnr; bestJ = j; }
            }
            Console.WriteLine(
                $"[Train] held-out cross-match: view {i} {ShortName(views[i].ImageName)} scores " +
                $"{own:F2} dB against its own target; best match is target {bestJ} " +
                $"{ShortName(views[bestJ].ImageName)} at {best:F2} dB " +
                (bestJ == i ? "(own - bookkeeping is right)" : "(NOT its own - view/target/pose mismatch)"));
        }
    }

    /// <summary>PSNR of the first three supervised views, as a compact string.</summary>
    static async Task<string> ProbeViewsAsync(
        SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets,
        SplatBounds.Aabb box, IReadOnlyList<int> supervised)
    {
        var (w, h) = trainer.Size;
        var parts = new List<string>(3);
        for (int k = 0; k < Math.Min(3, supervised.Count); k++)
        {
            int vi = supervised[k * Math.Max(1, supervised.Count / 3)];
            var cam = views[vi].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            await trainer.RenderForwardAsync(packed, n, cam, near, far, readback: false);
            var (psnr, _) = await trainer.ScoreAgainstAsync(targets, vi);
            parts.Add($"v{vi} {psnr:F2}");
        }
        return string.Join(" ", parts);
    }

    static SplatDensityControl.Splat[] UnpackSplats(float[] raw, int n)
    {
        var splats = new SplatDensityControl.Splat[n];
        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            splats[i] = new SplatDensityControl.Splat
            {
                PosX = raw[o], PosY = raw[o + 1], PosZ = raw[o + 2],
                ColR = raw[o + 3], ColG = raw[o + 4], ColB = raw[o + 5],
                ScaleX = raw[o + 6], ScaleY = raw[o + 7], ScaleZ = raw[o + 8],
                Opacity = raw[o + 9],
                QuatX = raw[o + 10], QuatY = raw[o + 11], QuatZ = raw[o + 12], QuatW = raw[o + 13],
            };
        }
        return splats;
    }

    /// <summary>
    /// Apply a clone/split/prune plan: compact, re-upload, resize the trainer, restore Adam.
    /// Shared by densification and the one-shot unconstrained prune.
    /// </summary>
    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)?> ApplySplatPlanAsync(
        MemoryBuffer1D<float, Stride1D.Dense> packed, int n, SplatDensityControl.Plan plan,
        bool resetOpacity, string logTag,
        (SplatDensityControl.Splat[] splats, float[] raw)? preloaded = null)
    {
        var accel = _gpuService.WebGPUAccelerator;
        SplatDensityControl.Splat[] splats;
        if (preloaded != null) splats = preloaded.Value.splats;
        else
        {
            float[] raw = await packed.CopyToHostAsync<float>(0, (long)n * SplatFormat.Floats);
            splats = UnpackSplats(raw, n);
        }

        // Build the plan BEFORE detaching optimizer rows - Decide is CPU-only on the packed
        // floats (~46 MB at 800k, fine). Adam/SH banks are hundreds of MB and must stay on GPU.
        var grown = SplatDensityControl.Apply(splats, plan, out var adamSurvivors, out var featureSources);

        if (resetOpacity)
        {
            var arr = grown.ToArray();
            SplatDensityControl.ResetOpacity(arr);
            grown = arr.ToList();
            _hadOpacityReset = true;
            Console.WriteLine(
                $"[{logTag}] opacity reset to at most {SplatDensityControl.OpacityResetTo} " +
                "- every Gaussian now has to re-earn its place, and the size prunes are live");
        }
        int m = grown.Count;
        if (m <= 0)
        {
            Console.WriteLine($"[{logTag}] plan would remove every splat - ignored");
            _trainer!.ResetDensifyStats();
            return null;
        }

        var outRaw = new float[(long)m * SplatFormat.Floats];
        for (int i = 0; i < m; i++)
        {
            var g = grown[i];
            int o = i * SplatFormat.Floats;
            outRaw[o] = g.PosX; outRaw[o + 1] = g.PosY; outRaw[o + 2] = g.PosZ;
            outRaw[o + 3] = g.ColR; outRaw[o + 4] = g.ColG; outRaw[o + 5] = g.ColB;
            outRaw[o + 6] = g.ScaleX; outRaw[o + 7] = g.ScaleY; outRaw[o + 8] = g.ScaleZ;
            outRaw[o + 9] = g.Opacity;
            outRaw[o + 10] = g.QuatX; outRaw[o + 11] = g.QuatY;
            outRaw[o + 12] = g.QuatZ; outRaw[o + 13] = g.QuatW;
        }

        var next = accel.Allocate1D<float>((long)m * SplatFormat.Floats);
        next.CopyFromCPU(outRaw);
        await accel.SynchronizeAsync();

        return await InstallGrownSetAsync(next, n, m, resetOpacity, logTag, plan.ToString(),
            (prior, grown, zeroSlot) => _trainer!.CarryOptimizerRowsAsync(prior, grown, adamSurvivors, featureSources, zeroSlot));
    }

    /// <summary>
    /// Hand a grown splat buffer to the renderer and the trainer: upload, carry the optimizer rows with
    /// <paramref name="carry"/>, resize, re-seed logits, restart the densify window. Shared by the host plan path
    /// and the device path (<see cref="GpuDensify"/>).
    /// </summary>
    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> packed, int n)?> InstallGrownSetAsync(
        MemoryBuffer1D<float, Stride1D.Dense> next, int n, int m, bool resetOpacity, string logTag, string planText,
        Func<int, int, int, Task> carry)
    {
        var accel = _gpuService.WebGPUAccelerator;
        DensifyStage("start");
        await _gpuRenderer.UploadSceneFromGpuBuffer(next, m);
        DensifyStage("viewer upload");
        var live = _gpuRenderer.PackedSplatBuffer;
        if (live == null)
        {
            Console.WriteLine($"[{logTag}] FAIL: renderer did not take the grown buffer");
            return null;
        }
        if (_sceneManager.ActiveScene != null) _sceneManager.ActiveScene.GpuSplatCount = m;

        var (w, h) = _trainer!.Size;
        int keys = _trainer.KeysPerSplat;
        await _trainer.SyncKeyDemandAsync();   // &deferkeys: deferred steps' demand is on the GPU
        if (_trainer.PeakKeyDemand > 0)
        {
            // From THIS window's measured demand, up or down. It used to only ever grow: a sparse start (21k
            // large splats from the BA cloud, ~80 tiles each) set ~100 per splat, and that was then applied to the
            // densified set, whose splats are far smaller (MEASURED: 673k x 115 keys lost the device).
            // No floor: a frame over capacity grows the buffers and re-emits (SplatTrainerGpu.TryGrowKeys), so measured
            // demand plus headroom is enough. The floor of 8 it replaces held ~350 B/splat, 26% of training memory
            // (b126: TruckFull 1.58M splats, 12.7M keys allocated).
            int needed = Math.Max(1, (int)Math.Ceiling(_trainer.PeakKeyDemand * 1.25 / Math.Max(1, n)));
            if (needed != keys || _trainer.KeyGrowths > 0)
            {
                Console.WriteLine(
                    $"[{logTag}] keysPerSplat {keys} -> {needed}: peak demand was " +
                    $"{_trainer.PeakKeyDemand:N0} keys for {n:N0} splats over this window" +
                    (_trainer.KeyGrowths > 0 ? $" ({_trainer.KeyGrowths} frames grew the key buffers)" : ""));
                keys = needed;
            }
        }

        // Carry the optimizer rows to the new set FIRST, one bank at a time with the old frame
        // buffers already released, then Resize keeps them. Detaching all five prior banks and
        // resizing on top of them held two full generations at once; that is what lost the
        // device on the first apply at 757k (Bathroom) and 912k (DrJohnson, 44/44 posed) while
        // 450k sailed through - see SplatTrainerGpu.CarryOptimizerRowsAsync for the numbers.
        // Adam and SH: GPU RemapFloatRows, one bank at a time (the old "GPU Adam remap killed opacity" was
        // the remap zeroing its own output - see RemapGpuFencedAsync; CarryGateAsync checks every bank).
        DensifyStage("key demand");
        await carry(n, m, resetOpacity ? 3 : -1);
        DensifyStage("carry Adam / SH");
        await _trainer.ResizeAsync(w, h, m, keys);
        // Wait for the device after Resize on its own, so a loss caused by the allocations is
        // reported here and not blamed on the first dispatch that follows.
        await accel.SynchronizeAsync();
        DensifyStage("resize"); 
        // Live GPU memory with the splat count: what a device memory budget has to cover (bytes per splat, measured).
        Console.WriteLine($"[{logTag}] resized trainer to {m:N0} splats; " +
            $"{SpawnDev.ILGPU.WebGPU.WebGPUBufferAccounting.LiveStorageBytes / 1048576.0:F0} MB live storage " +
            $"(trainer: {_trainer.MemoryBreakdown()})");
        _trainer.ResetPeakKeyDemand();
        // Logits and log scales come from the packed splats; the moments were just carried and
        // must NOT be zeroed here (InitOptimizerState would).
        _trainer.SeedLogits(live, m);
        await accel.SynchronizeAsync();
        _trainer.ResetDensifyStats();
        DensifyStage("seed logits");

        Console.WriteLine($"[{logTag}] {n:N0} -> {m:N0} splats: {planText}");
        return (live, m);
    }

    /// <summary>
    /// Which supervised views produced no gradient at all, and how much of the scene each one
    /// moves. A dead view is a photograph being paid for and ignored.
    /// </summary>
    static void ReportViewCensus(
        IReadOnlyList<TrainingView> views, IReadOnlyList<int> supervised,
        IReadOnlyList<int> dead, IReadOnlyList<float> liveFraction,
        IReadOnlyList<int> keysPerView, IReadOnlyList<float> lossPerView)
    {
        var sorted = liveFraction.Order().ToArray();
        Console.WriteLine(
            $"[Train] view census over {supervised.Count} supervised views: " +
            $"{dead.Count} produced NO gradient; live fraction per view " +
            $"min {sorted[0]:P2} median {sorted[sorted.Length / 2]:P2} max {sorted[^1]:P2}");

        if (dead.Count == 0) return;

        // Name them. "Some views are dead" is not actionable; a list of filenames is, because
        // the next question is always what those particular cameras have in common.
        var names = dead.Take(8).Select(v => $"{v}:{ShortName(views[v].ImageName)}");
        Console.WriteLine(
            $"[Train] ⚠ dead views ({dead.Count} of {supervised.Count}): {string.Join(", ", names)}" +
            (dead.Count > 8 ? ", ..." : "") +
            " - these contribute loss but no gradient, so they are supervision in name only");

        int shown = 0;
        for (int i = 0; i < supervised.Count && shown < 6; i++)
        {
            if (!dead.Contains(supervised[i])) continue;
            Console.WriteLine(
                $"[Train]   dead view {supervised[i]} {ShortName(views[supervised[i]].ImageName)}: " +
                $"{keysPerView[i]:N0} keys emitted, loss {lossPerView[i]:F4}");
            shown++;
        }

        // And a live one alongside, because a number means nothing without its counterpart.
        for (int i = 0; i < supervised.Count; i++)
        {
            if (dead.Contains(supervised[i]) || keysPerView[i] == 0) continue;
            Console.WriteLine(
                $"[Train]   live view {supervised[i]} {ShortName(views[supervised[i]].ImageName)} " +
                $"for comparison: {keysPerView[i]:N0} keys, loss {lossPerView[i]:F4}, " +
                $"{liveFraction[i]:P2} of splats moved");
            break;
        }
    }

    static string ShortName(string path)
    {
        int i = path.LastIndexOf('/');
        return i >= 0 ? path[(i + 1)..] : path;
    }

    /// <summary>
    /// How many views actually constrain each splat, after one full cycle.
    ///
    /// The number that decides whether any optimiser experiment on this project is worth
    /// running. Initialisation unprojects a monocular depth map per view, so N views produce N
    /// private shells; a splat that only ever receives a gradient from its own view is free to
    /// explain that view and nothing else. Supervised loss falls, held-out loss rises, and the
    /// cause is the parameterisation rather than the learning rate.
    /// </summary>
    private async Task ReportViewSupportAsync(int n)
    {
        var vs = await _trainer!.ReadViewSupportAsync(n);

        Console.WriteLine(
            $"[Train] view support over {vs.Views} views ({vs.Splats:N0} splats): " +
            $"never {vs.Unconstrained * 100.0 / n:F1}%, " +
            $"1 view {vs.OneView * 100.0 / n:F1}%, " +
            $"2 {vs.TwoViews * 100.0 / n:F1}%, " +
            $"3 {vs.ThreeViews * 100.0 / n:F1}%, " +
            $"4+ {vs.FourOrMore * 100.0 / n:F1}%  (mean {vs.MeanViews:F2} views/splat)");

        // Say what it MEANS, once, rather than leaving the reader to do the arithmetic at the
        // bottom of a thousand-line log. The threshold is a reporting choice, not a gate - it
        // decides which sentence prints, never what the run does.
        if (vs.SingleViewFraction > 0.9)
            Console.WriteLine(
                $"[Train] ⚠ {vs.SingleViewFraction:P1} of splats are constrained by AT MOST ONE " +
                "view. This reconstruction is a stack of per-view shells, not a shared scene: " +
                "every splat can fit its own view without ever being contradicted. Expect " +
                "supervised PSNR to rise and held-out PSNR to fall, and expect no optimiser " +
                "setting to change that - the parameterisation is the problem, not the step.");
        else
            Console.WriteLine(
                $"[Train] {1 - vs.SingleViewFraction:P1} of splats are seen by two or more views " +
                "and can therefore be contradicted - that is what makes generalisation possible.");
    }

    private async Task ReportGradientHealthAsync(int n, int viewIndex)
    {
        var st = await _trainer!.ReadGradientStatsAsync(n);

        if (st.ColourLive == 0 && st.CentreLive == 0 && st.ConicLive == 0)
        {
            // Every splat is counted now, so this is a measurement rather than a shrug. It used
            // to be reported as INCONCLUSIVE because the probe could not tell "nothing has a
            // gradient" from "I looked in the wrong place".
            Console.WriteLine(
                $"[Train] gradient health (view {viewIndex}): NO splat received a gradient " +
                "this step. The backward pass produced nothing for THIS view - which is a " +
                "property of the view, not of the run, unless every probe says the same.");
            return;
        }

        Console.WriteLine(
            $"[Train] gradient health (view {viewIndex}, all {n:N0} splats): " +
            $"colour {st.ColourLive * 100.0 / n:F1}% nonzero, " +
            $"centre {st.CentreLive * 100.0 / n:F1}%, conic {st.ConicLive * 100.0 / n:F1}%");

        var (p10, med, p90) = await _trainer!.ReadScaleHistogramAsync(n);
        Console.WriteLine(
            $"[Train] scale hist (linear): p10 {p10:G4}, median {med:G4}, p90 {p90:G4} " +
            $"(Truck points init median ~0.017)");

        // The premise of the stale-momentum question, as a number rather than an inference from
        // the round-robin structure. adam_geometry refuses to step a splat with no gradient;
        // adam_step does not, on the stated judgement that it is "harmless for colour".
        Console.WriteLine(
            $"[Train] {st.StaleColourFraction:P1} of splats will take a colour/opacity Adam step " +
            "on a gradient of exactly zero this iteration");

        // True f32 magnitudes: the accumulator is CAS-summed float, nothing to saturate or wrap.
        Console.WriteLine(
            $"[Train] centre |grad| mean {st.MeanCentreAbs:G3}, max {st.MaxCentreAbs:G3}; " +
            $"conic max {st.MaxConicAbs:G3}; colour max {st.MaxColourAbs:G3}");
    }

    /// <summary>
    /// Mean PSNR of the trainer's own forward render against the targets, split by whether the
    /// optimiser was allowed to fit to the view. Held-out is the number that matters; the
    /// supervised set is the control - if THAT does not improve, no gradient is reaching the
    /// parameters at all, and any held-out movement is noise.
    /// </summary>
    /// <summary>
    /// One evaluation pass: mean PSNR and mean SSIM, split by whether the optimiser was allowed
    /// to fit the view, plus how many views rendered incomplete.
    /// </summary>
    internal readonly record struct EvalScores(
        float SupPsnr, float SupSsim, float HeldPsnr, float HeldSsim, int Overflowed)
    {
        public string Describe() =>
            $"held out PSNR {HeldPsnr:F2} dB SSIM {HeldSsim:F4} | " +
            $"supervised PSNR {SupPsnr:F2} dB SSIM {SupSsim:F4}";
    }

    /// <summary>
    /// The fair held-out score for per-photo exposure (the reference's train_test_exp protocol, gains only): each held-out
    /// photo's per-channel gains are fitted on the LEFT half of the image (least squares, closed form: g = sum(r t) /
    /// sum(r r)) and PSNR is measured on the RIGHT half, as-is and with the gains - for EVERY run, so a run with
    /// &amp;exposure and one without are scored alike. Without it a scene that learned the photos' MEAN exposure is scored
    /// against photos exposed one by one (Bicycle h1: -0.22 dB vs no exposure, SSIM up). CPU transfer: the held-out
    /// renders and photos, evaluation only.
    /// </summary>
    static async Task ReportHeldOutFittedGainsAsync(SplatTrainerGpu trainer, MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views, MemoryBuffer1D<uint, Stride1D.Dense> targets, SplatBounds.Aabb box)
    {
        var (w, h) = trainer.Size;
        double rawSum = 0, fitSum = 0;
        int count = 0;
        var gains = new List<string>();
        for (int i = 0; i < views.Count; i++)
        {
            if (views[i].UsedForSupervision) continue;
            var cam = views[i].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);
            var r = await trainer.RenderForwardAsync(packed, n, cam, near, far, readback: true);
            trainer.SetTargetFrom(targets, i);
            var t = await trainer.ReadTargetAsync();
            if (r.Length != t.Length || r.Length == 0) continue;
            int half = w / 2;
            var g = new double[3];
            for (int c = 0; c < 3; c++)
            {
                double rt = 0, rr = 0;
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < half; x++) { int k = (y * w + x) * 3 + c; rt += r[k] * t[k]; rr += r[k] * r[k]; }
                g[c] = rr > 1e-9 ? rt / rr : 1.0;
            }
            double seRaw = 0, seFit = 0; long m = 0;
            for (int y = 0; y < h; y++)
                for (int x = half; x < w; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        int k = (y * w + x) * 3 + c;
                        double a = Math.Clamp(r[k], 0f, 1f) - t[k], b = Math.Clamp(r[k] * g[c], 0.0, 1.0) - t[k];
                        seRaw += a * a; seFit += b * b; m++;
                    }
            rawSum += 10 * Math.Log10(1.0 / Math.Max(seRaw / m, 1e-12));
            fitSum += 10 * Math.Log10(1.0 / Math.Max(seFit / m, 1e-12));
            count++;
            gains.Add($"{(g[0] + g[1] + g[2]) / 3:F3}");
        }
        if (count == 0) return;
        Console.WriteLine($"[Train] held out RIGHT HALF over {count} views: PSNR {rawSum / count:F3} dB as rendered, {fitSum / count:F3} dB with " +
            $"per-photo gains fitted on the left half (mean gains {string.Join(" ", gains.Take(12))})");
    }

    static async Task<EvalScores> EvaluateAsync(
        SplatTrainerGpu trainer,
        MemoryBuffer1D<float, Stride1D.Dense> packed, int n,
        IReadOnlyList<TrainingView> views,
        MemoryBuffer1D<uint, Stride1D.Dense> targets,
        SplatBounds.Aabb box, bool logPerView = false)
    {
        var (w, h) = trainer.Size;
        double supPsnr = 0, supSsim = 0, heldPsnr = 0, heldSsim = 0;
        int nSup = 0, nHeld = 0, overflowed = 0;

        for (int i = 0; i < views.Count; i++)
        {
            var cam = views[i].Camera.ScaledTo(w, h);
            var (near, far) = SplatBounds.DepthRangeFor(box, cam);

            // readback:false - the comparison happens on the GPU. Copying the render and the
            // target back to difference them in a loop was about 650 MB per pass on a 35-view
            // capture, to produce one number per view.
            await trainer.RenderForwardAsync(packed, n, cam, near, far, readback: false);
            var (psnr, ssim) = await trainer.ScoreAgainstAsync(targets, i);

            // A view that overflowed the key buffer rendered with splats missing, so its score
            // is of an incomplete image. Counting it here is what stops that reading as "that
            // pose is bad" rather than "that frame was truncated".
            if (trainer.LastOverflowed) overflowed++;

            // Per view, so a render captured by the VIEWER at the same pose can be put next to what
            // the TRAINER scored for it: two renderers of one buffer, and only this one is measured.
            if (logPerView)
                Console.WriteLine(
                    $"[Train] final view {i} {views[i].ImageName} " +
                    $"{(views[i].UsedForSupervision ? "sup" : "held")} PSNR {psnr:F2} SSIM {ssim:F4}" +
                    (trainer.LastOverflowed ? " (key overflow)" : ""));

            if (views[i].UsedForSupervision) { supPsnr += psnr; supSsim += ssim; nSup++; }
            else { heldPsnr += psnr; heldSsim += ssim; nHeld++; }
        }

        return new EvalScores(
            nSup > 0 ? (float)(supPsnr / nSup) : 0f,
            nSup > 0 ? (float)(supSsim / nSup) : 0f,
            nHeld > 0 ? (float)(heldPsnr / nHeld) : 0f,
            nHeld > 0 ? (float)(heldSsim / nHeld) : 0f,
            overflowed);
    }

    /// <summary>
    /// Decode one training photograph into <paramref name="dest"/> as RGB in [0,1].
    /// Matches how splat colour was created at import (byte/255), so the loss compares
    /// like with like.
    /// </summary>
    private async Task<bool> LoadTargetAsync(
        string url, bool fromProjectStore, int quarterTurns, int w, int h,
        MemoryBuffer1D<uint, Stride1D.Dense> stack, int viewIndex, TrainingTargets? streamStore = null)
    {
        try
        {
            // The photo as a JS Blob from its store (OPFS File / video frame / fetch) - never .NET bytes (Studio.PhotoSource).
            using var blob = await OpenPhotoBlobAsync(url, fromProjectStore);
            if (blob == null) return false;
            using var bitmap = await _js.CallAsync<Blob, ImageBitmap>("createImageBitmap", blob);

            // The turn was applied to the camera at generation time; the picture has to get the
            // same one or the loss compares a render of one framing against pixels from another.
            // The rotation happens at the TRAINER's resolution, not the capture's - turning a
            // 13 megapixel frame byte by byte in WASM before throwing 99% of it away is pure
            // waste, and DrawImage resamples on the GPU for free.
            int srcW = (quarterTurns % 2 == 0) ? w : h;
            int srcH = (quarterTurns % 2 == 0) ? h : w;

            float srcAspect = (float)bitmap.Width / (int)bitmap.Height;
            float wantAspect = (float)srcW / srcH;
            if (MathF.Abs(srcAspect - wantAspect) > 0.02f)
            {
                Console.WriteLine(
                    $"[Train] {url} is {bitmap.Width}x{bitmap.Height} (aspect {srcAspect:F3}), " +
                    $"but the camera says {srcW}x{srcH} (aspect {wantAspect:F3}) after " +
                    $"{quarterTurns} quarter turn(s) - resizing would distort it");
                return false;
            }

            // Rotate on the CANVAS, not in .NET. A quarter turn is a transform the 2D context
            // applies while resampling, so the upright image is produced in one draw and the
            // pixels never need to be touched a second time.
            using var osc = new OffscreenCanvas(w, h);
            using var ctx = osc.Get2DContext();
            if (quarterTurns != 0)
            {
                // Counter-clockwise, about the centre of the DESTINATION frame.
                ctx.Translate(w / 2.0, h / 2.0);
                ctx.Rotate(-quarterTurns * Math.PI / 2.0);
                ctx.Translate(-srcW / 2.0, -srcH / 2.0);
            }
            // Downsample with a prefilter, as the reference does (gsplat/3DGS: PIL BICUBIC). The canvas default ("low")
            // is bilinear with no prefilter: fine near 2x, but at a phone photo's ~4x (4000 -> 1024 px) it skips pixels
            // and the targets alias. MEASURED 2026-10-04 at 2x (TruckFull 1957 -> 979, GT poses): 23.63 dB vs 23.70 with
            // "low" - no change there; the larger factors are why it is set.
            ctx.ImageSmoothingEnabled = true;
            ctx.ImageSmoothingQuality = "high";
            ctx.DrawImage(bitmap, 0, 0, srcW, srcH);
            using var imageData = ctx.GetImageData(0, 0, w, h);
            using var dataArray = imageData.Data;

            // Straight from the canvas to the GPU: the pixels never enter the managed heap,
            // and a kernel expands them into the float stack.
            using var pixels = new Uint8Array(
                dataArray.Buffer, dataArray.ByteOffset, dataArray.Length);
            // Streamed: keep the pixels in browser memory; the view uploads into a GPU slot when it is used.
            if (streamStore != null) streamStore.Store(viewIndex, pixels);
            else _trainer!.UploadTargetFrom(stack, viewIndex, pixels);
            return true;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Train] target load failed for {url}: {ex.Message}");
            return false;
        }
    }
}
