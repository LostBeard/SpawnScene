using System.Numerics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using NUnit.Framework;
using SpawnDev.ILGPU;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// DepthFusionInit on a scene with a known answer: two cameras 0.5 apart looking at the plane z = 5, each depth map in its
/// own raw unit (view 0 stores depth / 2.5, view 1 depth / 5 - the per-chunk scale the pose pass leaves), SfM points on
/// the plane. Every seed must land on the plane; a seed exists only where both views see the plane (one agreeing view);
/// each overlap sample is emitted once, by view 0. Then view 1's right half is corrupted (depth 30% off): view 0's samples
/// that land there lose their only agreement and must disappear - the private-shell rejection.
/// </summary>
public class DepthFusionInitTests
{
    const int W = 64, H = 48;
    const float PlaneZ = 5f;

    static CameraParams Cam(float x) => new()
    {
        Width = W, Height = H, FocalX = 60, FocalY = 60, CenterX = 32, CenterY = 24,
        Position = new Vector3(x, 0, 0), Forward = Vector3.UnitZ, Up = Vector3.UnitY, Near = 0.1f, Far = 100,
    };

    static MemoryBuffer1D<float, Stride1D.Dense> Depth(Accelerator a, float rawUnit, Func<int, int, bool>? corrupt = null)
    {
        var d = new float[W * H];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                d[y * W + x] = PlaneZ / rawUnit * (corrupt != null && corrupt(x, y) ? 1.3f : 1f);
        return a.Allocate1D(d);
    }

    static List<Vector3> PlanePoints()
    {
        var pts = new List<Vector3>();
        for (int i = -10; i <= 10; i++) for (int j = -8; j <= 8; j++) pts.Add(new Vector3(i * 0.25f, j * 0.25f, PlaneZ));
        return pts;
    }

    static async Task<(float[] packed, int count)> Fuse(Accelerator a, MemoryBuffer1D<float, Stride1D.Dense> d0,
        MemoryBuffer1D<float, Stride1D.Dense> d1, int stride, bool keepUncontradicted = false)
    {
        var cams = new CameraParams?[] { Cam(0f), Cam(0.5f) };
        var depths = new DepthFusionInit.DepthMap?[] { new(d0, W, H), new(d1, W, H) };
        var r = await DepthFusionInit.FuseAsync(a, cams, depths, new[] { 0, 1 }, PlanePoints(), stride, 0.03f, 1f,
            keepUncontradicted: keepUncontradicted);
        Assert.That(r, Is.Not.Null, "both views should scale to the SfM points");
        var (buf, n, report) = r!.Value;
        TestContext.WriteLine($"scales {report.Scales}; {n} seeds from {report.Candidates} samples");
        var host = n > 0 ? buf.GetAsArray1D() : Array.Empty<float>();
        buf.Dispose();
        return (host, n);
    }

    /// <summary>Samples of view 0 (stride grid, as the kernel takes them) whose world point is inside view 1's frame.</summary>
    static int ExpectedOverlap(int stride, Func<int, int, bool>? corrupt1 = null)
    {
        int count = 0;
        var c0 = Cam(0f); var c1 = Cam(0.5f);
        for (int sy = 0; sy < (H + stride - 1) / stride; sy++)
            for (int sx = 0; sx < (W + stride - 1) / stride; sx++)
            {
                int px = Math.Min(sx * stride + stride / 2, W - 1), py = Math.Min(sy * stride + stride / 2, H - 1);
                var world = WorldSpaceGeometry.UnprojectPixel(c0, px + 0.5f, py + 0.5f, PlaneZ);
                if (!WorldSpaceGeometry.Project(c1, world, out float u, out float v, out _)) continue;
                if (u < 0 || v < 0 || u >= W || v >= H) continue;
                if (corrupt1 != null && corrupt1((int)u, (int)v)) continue;
                count++;
            }
        return count;
    }

    [Test]
    public async Task SeedsLandOnTheSurfaceOncePerAgreedSample()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        using var d0 = Depth(a, 2.5f);
        using var d1 = Depth(a, 5f);
        const int stride = 4;
        var (p, n) = await Fuse(a, d0, d1, stride);

        int expected = ExpectedOverlap(stride);
        Assert.That(expected, Is.GreaterThan(50).And.LessThan(W * H / (stride * stride)), "the views overlap in part");
        Assert.That(n, Is.EqualTo(expected), "one seed per view-0 sample view 1 also sees; none from view 1 (view 0 is first)");
        for (int i = 0; i < n; i++)
        {
            Assert.That(p[i * SplatFormat.Floats + 2], Is.EqualTo(PlaneZ).Within(1e-3f), $"seed {i} z");
            Assert.That(p[i * SplatFormat.Floats + SplatFormat.OffOpacity], Is.EqualTo(SparsePointCloudInit.InitialOpacity));
            // Spacing at depth 5, stride 4, focal 60.
            Assert.That(p[i * SplatFormat.Floats + SplatFormat.OffScale], Is.EqualTo(PlaneZ * stride / 60f).Within(1e-4f));
        }
    }

    [Test]
    public async Task ASampleNoOtherViewAgreesWithIsDropped()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        // A minority of view 1 (its right third): its scale still fits the SfM points (the median follows the majority).
        Func<int, int, bool> rightHalf = (x, y) => x >= 2 * W / 3;
        using var d0 = Depth(a, 2.5f);
        using var d1 = Depth(a, 5f, rightHalf);
        const int stride = 4;
        var (_, n) = await Fuse(a, d0, d1, stride);
        int expected = ExpectedOverlap(stride, rightHalf);
        Assert.That(expected, Is.LessThan(ExpectedOverlap(stride)), "the corruption must cover part of the overlap");
        // View 1's own scale still fits (most of it is right), and its corrupted samples agree with nobody; view 0's
        // samples landing on the corrupted third lose their only agreement.
        Assert.That(n, Is.EqualTo(expected));
    }

    /// <summary>Samples of a camera's stride grid whose world point (on the plane) lands inside the other camera's frame.</summary>
    static int InOther(CameraParams self, CameraParams other, int stride, Func<int, int, bool>? selfCorrupt = null, float corruptDepth = PlaneZ)
    {
        int count = 0;
        for (int sy = 0; sy < (H + stride - 1) / stride; sy++)
            for (int sx = 0; sx < (W + stride - 1) / stride; sx++)
            {
                int px = Math.Min(sx * stride + stride / 2, W - 1), py = Math.Min(sy * stride + stride / 2, H - 1);
                float z = selfCorrupt != null && selfCorrupt(px, py) ? corruptDepth : PlaneZ;
                var world = WorldSpaceGeometry.UnprojectPixel(self, px + 0.5f, py + 0.5f, z);
                if (!WorldSpaceGeometry.Project(other, world, out float u, out float v, out _)) continue;
                if (u < 0 || v < 0 || u >= W || v >= H) continue;
                count++;
            }
        return count;
    }

    /// <summary>
    /// Uncontradicted mode (&amp;depthinitmode=free, 2026-10-13): with clean depths every view-0 sample is a seed - also the
    /// ones view 1 never sees, which agreement mode drops - and view 1 adds only the samples view 0 cannot see (the rest
    /// agree with view 0, which emitted them). Red check in the same test: agreement mode gives the overlap only.
    /// </summary>
    [Test]
    public async Task UncontradictedModeKeepsWhatOnlyOneViewSees()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        using var d0 = Depth(a, 2.5f);
        using var d1 = Depth(a, 5f);
        const int stride = 4;
        int grid = ((W + stride - 1) / stride) * ((H + stride - 1) / stride);
        var (p, n) = await Fuse(a, d0, d1, stride, keepUncontradicted: true);
        int expected = grid + (grid - InOther(Cam(0.5f), Cam(0f), stride));
        Assert.That(n, Is.EqualTo(expected), "all of view 0, plus view 1's samples outside view 0");
        for (int i = 0; i < n; i++) Assert.That(p[i * SplatFormat.Floats + 2], Is.EqualTo(PlaneZ).Within(1e-3f), $"seed {i} z");
        var (_, nAgree) = await Fuse(a, d0, d1, stride);
        Assert.That(nAgree, Is.EqualTo(ExpectedOverlap(stride)).And.LessThan(n), "agreement mode: the overlap only");
    }

    /// <summary>
    /// A wrong NEAR depth is a floater: view 1's right third reads 30% too near, so view 0 - looking at the plane behind -
    /// sees through those samples and they must go; view 0's samples there are only occluded from view 1 (it reads a nearer
    /// surface), which is no evidence, so they stay.
    /// </summary>
    [Test]
    public async Task UncontradictedModeDropsWhatAnotherViewSeesThrough()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        Func<int, int, bool> rightThird = (x, y) => x >= 2 * W / 3;
        using var d0 = Depth(a, 2.5f);
        var near = new float[W * H];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) near[y * W + x] = PlaneZ / 5f * (rightThird(x, y) ? 0.7f : 1f);
        using var d1 = a.Allocate1D(near);
        const int stride = 4;
        int grid = ((W + stride - 1) / stride) * ((H + stride - 1) / stride);
        var (p, n) = await Fuse(a, d0, d1, stride, keepUncontradicted: true);
        int nearZ = 0;
        for (int i = 0; i < n; i++) if (MathF.Abs(p[i * SplatFormat.Floats + 2] - PlaneZ) > 0.1f) nearZ++;
        TestContext.WriteLine($"{n} seeds, {nearZ} off the plane");
        // View 1's near samples that view 0 can see (in its frame) are contradicted; the ones outside view 0 stay (nobody
        // can say) - count them on the grid at the corrupted depth.
        int nearOutside0 = 0;
        var c0 = Cam(0f); var c1 = Cam(0.5f);
        for (int sy = 0; sy < (H + stride - 1) / stride; sy++)
            for (int sx = 0; sx < (W + stride - 1) / stride; sx++)
            {
                int px = Math.Min(sx * stride + stride / 2, W - 1), py = Math.Min(sy * stride + stride / 2, H - 1);
                if (!rightThird(px, py)) continue;
                var world = WorldSpaceGeometry.UnprojectPixel(c1, px + 0.5f, py + 0.5f, PlaneZ * 0.7f);
                bool in0 = WorldSpaceGeometry.Project(c0, world, out float u, out float v, out _) && u >= 0 && v >= 0 && u < W && v < H;
                if (!in0) nearOutside0++;
            }
        Assert.That(nearZ, Is.EqualTo(nearOutside0), "near samples view 0 sees through are dropped; only the unseen ones stay");
        int onPlane = n - nearZ;
        Assert.That(onPlane, Is.GreaterThanOrEqualTo(grid), "every view-0 sample stays (occlusion is no evidence)");
    }

    /// <summary>
    /// The agreement maps kept beside the depth targets (DepthFusionInit.KeepAgreementMaps, &amp;solidagree): 1 where another view
    /// corroborates the map's depth and none sees through it. View 1 sees 40% FARTHER than the plane on its right third (as if
    /// through the wall there). Expected, pixel by pixel at the 16x12 targets: view 0 is 1 where its plane point lands in view
    /// 1's normal part, 0 where it lands in the far part (seen through) or outside view 1 (nobody corroborates); view 1's far
    /// pixels are 0 (view 0 reads a NEARER surface there - occluded, not corroborated).
    /// </summary>
    [Test]
    public async Task AgreementMapsMarkCorroboratedDepthAndDropWhatAnotherViewSeesThrough()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        Func<int, int, bool> rightThird = (x, y) => x >= 2 * W / 3;
        using var d0 = Depth(a, 2.5f);
        var far = new float[W * H];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) far[y * W + x] = PlaneZ / 5f * (rightThird(x, y) ? 1.4f : 1f);
        using var d1 = a.Allocate1D(far);
        var cams = new CameraParams?[] { Cam(0f), Cam(0.5f) };
        var depths = new DepthFusionInit.DepthMap?[] { new(d0, W, H), new(d1, W, H) };
        DepthFusionInit.DepthTargets? kept = null;
        DepthFusionInit.KeepAgreementMaps = true;
        try
        {
            var r = await DepthFusionInit.FuseAsync(a, cams, depths, new[] { 0, 1 }, PlanePoints(), 4, 0.03f, 1f,
                keepTargets: t => kept = t, targetLongSide: 16);
            Assert.That(r, Is.Not.Null);
            r!.Value.Packed.Dispose();
        }
        finally { DepthFusionInit.KeepAgreementMaps = false; }
        Assert.That(kept?.Agree, Is.Not.Null, "agreement maps were not kept");
        using (kept)
        {
            var agree = kept!.Agree!.GetAsArray1D();
            var c0 = Cam(0f); var c1 = Cam(0.5f);
            const int tw = 16, th = 12;
            int ones0 = 0, wrong = 0;
            for (int y = 0; y < th; y++)
                for (int x = 0; x < tw; x++)
                {
                    int px = Math.Min((int)((x + 0.5f) * W / tw), W - 1), py = Math.Min((int)((y + 0.5f) * H / th), H - 1);
                    // View 0: its plane point in view 1.
                    var world = WorldSpaceGeometry.UnprojectPixel(c0, px + 0.5f, py + 0.5f, PlaneZ);
                    bool in1 = WorldSpaceGeometry.Project(c1, world, out float u, out float v, out _) && u >= 0 && v >= 0 && u < W && v < H;
                    float expect0 = in1 && !rightThird((int)u, (int)v) ? 1f : 0f;
                    float got0 = agree[kept.Views[0].Offset + y * tw + x];
                    if (got0 != expect0) wrong++;
                    if (got0 == 1f) ones0++;
                    // View 1's far pixels: never corroborated.
                    if (rightThird(px, py) && agree[kept.Views[1].Offset + y * tw + x] != 0f) wrong++;
                }
            TestContext.WriteLine($"view 0: {ones0} of {tw * th} corroborated; {wrong} pixels differ from the expected map");
            Assert.That(wrong, Is.EqualTo(0));
            Assert.That(ones0, Is.GreaterThan(tw * th / 3), "most of view 0 is corroborated by view 1");
            Assert.That(ones0, Is.LessThan(tw * th), "some of view 0 is seen through or unseen");
        }
    }

    /// <summary>
    /// The agreement maps' own tolerance (DepthFusionInit.AgreementRelTol): view 1 reads its right third 10% FARTHER - the same
    /// wall, estimated a little off, as DAv3 does on an out-of-focus room. At 15% (the solid band, the default) view 0's
    /// pixels landing there are corroborated; at the fusion's 3% they are not. Each tolerance is the other's red check.
    /// </summary>
    [Test]
    public async Task AgreementToleranceDecidesWhetherASlightlyOffWallCounts()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        Func<int, int, bool> rightThird = (x, y) => x >= 2 * W / 3;
        async Task<(int inThird, int agreedInThird)> Run(float tol)
        {
            using var d0 = Depth(a, 2.5f);
            var off = new float[W * H];
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) off[y * W + x] = PlaneZ / 5f * (rightThird(x, y) ? 1.10f : 1f);
            using var d1 = a.Allocate1D(off);
            var cams = new CameraParams?[] { Cam(0f), Cam(0.5f) };
            var depths = new DepthFusionInit.DepthMap?[] { new(d0, W, H), new(d1, W, H) };
            DepthFusionInit.DepthTargets? kept = null;
            float was = DepthFusionInit.AgreementRelTol;
            DepthFusionInit.KeepAgreementMaps = true;
            DepthFusionInit.AgreementRelTol = tol;
            try
            {
                var r = await DepthFusionInit.FuseAsync(a, cams, depths, new[] { 0, 1 }, PlanePoints(), 4, 0.03f, 1f,
                    keepTargets: t => kept = t, targetLongSide: 16);
                r!.Value.Packed.Dispose();
            }
            finally { DepthFusionInit.KeepAgreementMaps = false; DepthFusionInit.AgreementRelTol = was; }
            using (kept)
            {
                var agree = kept!.Agree!.GetAsArray1D();
                var c0 = Cam(0f); var c1 = Cam(0.5f);
                int inThird = 0, agreed = 0;
                for (int y = 0; y < 12; y++)
                    for (int x = 0; x < 16; x++)
                    {
                        int px = Math.Min((int)((x + 0.5f) * W / 16), W - 1), py = Math.Min((int)((y + 0.5f) * H / 12), H - 1);
                        var world = WorldSpaceGeometry.UnprojectPixel(c0, px + 0.5f, py + 0.5f, PlaneZ);
                        if (!WorldSpaceGeometry.Project(c1, world, out float u, out float v, out _) || u < 0 || v < 0 || u >= W || v >= H) continue;
                        if (!rightThird((int)u, (int)v)) continue;
                        inThird++;
                        if (agree[kept.Views[0].Offset + y * 16 + x] == 1f) agreed++;
                    }
                return (inThird, agreed);
            }
        }
        var loose = await Run(0.15f);
        var strict = await Run(0.03f);
        TestContext.WriteLine($"view 0 pixels landing in view 1's 10%-off third: {loose.inThird}; corroborated at 15%: {loose.agreedInThird}, at 3%: {strict.agreedInThird}");
        Assert.That(loose.inThird, Is.GreaterThan(5));
        Assert.That(loose.agreedInThird, Is.EqualTo(loose.inThird), "at 15% a wall 10% off is the same wall");
        Assert.That(strict.agreedInThird, Is.EqualTo(0), "at 3% it is not");
    }

    /// <summary>
    /// The depth maps kept for training's depth supervision: every scaled view, resampled to the long-side budget, and
    /// map x scale = the scene's depth (the plane at 5) everywhere. View 1 is in raw units of 0.5, so its scale is 2.
    /// </summary>
    [Test]
    public async Task KeptTargetsAreResampledAndScaledToTheScene()
    {
        using var context = Context.Create(b => b.CPU().EnableAlgorithms());
        using var a = context.CreateCPUAccelerator(0);
        using var d0 = Depth(a, 1f);
        using var d1 = Depth(a, 0.5f);
        var cams = new CameraParams?[] { Cam(0f), Cam(0.5f) };
        var depths = new DepthFusionInit.DepthMap?[] { new(d0, W, H), new(d1, W, H) };
        DepthFusionInit.DepthTargets? kept = null;
        var r = await DepthFusionInit.FuseAsync(a, cams, depths, new[] { 0, 1 }, PlanePoints(), 4, 0.03f, 1f,
            keepTargets: t => kept = t, targetLongSide: 16);
        Assert.That(r, Is.Not.Null);
        r!.Value.Packed.Dispose();
        Assert.That(kept, Is.Not.Null, "keepTargets was not called");
        using (kept)
        {
            Assert.That(kept!.Views.Keys, Is.EquivalentTo(new[] { 0, 1 }));
            var maps = kept.Maps.GetAsArray1D();
            foreach (var (view, t) in kept.Views)
            {
                Assert.That(t.Width, Is.EqualTo(16));
                Assert.That(t.Height, Is.EqualTo(12));
                for (long k = 0; k < (long)t.Width * t.Height; k++)
                    Assert.That(maps[t.Offset + k] * t.Scale, Is.EqualTo(PlaneZ).Within(1e-3f), $"view {view} sample {k}");
            }
            Assert.That(kept.Views[1].Scale, Is.EqualTo(0.5f).Within(1e-4f), "raw unit 0.5 = depth 10 in the map: scale 0.5");
        }
    }
}
