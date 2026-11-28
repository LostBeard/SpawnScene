using System.Numerics;
using NUnit.Framework;
using SpawnScene.Models;
using SpawnScene.Services;

namespace SpawnScene.Tests;

/// <summary>
/// RigCompletion: a 360 frame's unplaced views get their pose from the frame's placed views and the known rig.
/// The expected poses are built a different way from the production code: each view's camera is the panorama's own camera
/// turned by (heading, pitch) with System.Numerics quaternions, not through ViewRotation's matrix rows.
/// Run: <c>dotnet test SpawnScene.Tests -c Release --filter RigCompletion</c>
/// </summary>
public class RigCompletionTests
{
    const int Size = 512;
    static readonly float Focal = (float)EquirectProjection.FocalForFov(Size, 90);

    /// <summary>
    /// Ground truth for one Ring10 view: the panorama looks along <paramref name="panoForward"/> with <paramref name="panoUp"/>;
    /// a view at (heading, pitch) is that camera yawed right by heading about the panorama's up, then pitched up by pitch.
    /// </summary>
    static CameraParams TrueView(Vector3 centre, Quaternion panoInWorld, double headingDeg, double pitchDeg)
    {
        // Camera-space axes: forward -Z, up +Y, right +X (CameraParams' convention).
        var yaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, (float)(-headingDeg * Math.PI / 180));   // heading +90 = to the right
        var pitch = Quaternion.CreateFromAxisAngle(Vector3.UnitX, (float)(pitchDeg * Math.PI / 180));    // pitch +90 = up
        var q = panoInWorld * yaw * pitch;
        return new CameraParams
        {
            FocalX = Focal, FocalY = Focal, CenterX = Size / 2f, CenterY = Size / 2f, Width = Size, Height = Size,
            Position = centre,
            Forward = Vector3.Normalize(Vector3.Transform(-Vector3.UnitZ, q)),
            Up = Vector3.Normalize(Vector3.Transform(Vector3.UnitY, q)),
        };
    }

    static (List<RigCompletion.RigView?> rig, CameraParams[] truth) Frame(string id, Vector3 centre, Quaternion panoInWorld)
    {
        var rig = new List<RigCompletion.RigView?>();
        var truth = new List<CameraParams>();
        foreach (var v in EquirectProjection.Ring10)
        {
            rig.Add(new RigCompletion.RigView(id, EquirectProjection.ViewRotation(v.HeadingDeg, v.PitchDeg)));
            truth.Add(TrueView(centre, panoInWorld, v.HeadingDeg, v.PitchDeg));
        }
        return (rig, truth.ToArray());
    }

    static double AngleDeg(Vector3 a, Vector3 b) => Math.Acos(Math.Clamp(Vector3.Dot(Vector3.Normalize(a), Vector3.Normalize(b)), -1f, 1f)) * 180 / Math.PI;

    [Test]
    public void MissingViewsGetTheRigPose_FromOnePlacedView()
    {
        var q = Quaternion.Normalize(new Quaternion(0.31f, -0.52f, 0.17f, 0.78f));   // an arbitrary world orientation
        var centre = new Vector3(1.5f, -0.4f, 3.2f);
        var (rig, truth) = Frame("f0", centre, q);
        var cams = new CameraParams?[truth.Length];
        cams[2] = truth[2];   // only h090 placed

        var r = RigCompletion.Complete(rig, cams);

        Assert.That(r.Filled, Is.EqualTo(9), r.Summary);
        for (int i = 0; i < truth.Length; i++)
        {
            Assert.That(cams[i], Is.Not.Null, $"view {EquirectProjection.Ring10[i].Name}");
            Assert.That(AngleDeg(cams[i]!.Forward, truth[i].Forward), Is.LessThan(1e-3), $"{EquirectProjection.Ring10[i].Name} forward");
            Assert.That(AngleDeg(cams[i]!.Up, truth[i].Up), Is.LessThan(1e-3), $"{EquirectProjection.Ring10[i].Name} up");
            Assert.That(Vector3.Distance(cams[i]!.Position, centre), Is.LessThan(1e-5));
            Assert.That(cams[i]!.FocalX, Is.EqualTo(Focal));
            Assert.That(cams[i]!.FilledByRig, Is.EqualTo(i != 2), "only the filled views are marked (Wander leaves them out)");
            Assert.That(cams[i]!.RigViewFromPano, Is.EqualTo(rig[i]!.ViewFromPano), "every rig view remembers its rotation (GravityUp)");
        }
    }

    [Test]
    public void PlacedViewsAreKept_AndNoisyPlacementsAverage()
    {
        var q = Quaternion.Normalize(new Quaternion(-0.2f, 0.4f, 0.6f, 0.66f));
        var centre = new Vector3(-2f, 0.7f, 0.1f);
        var (rig, truth) = Frame("f1", centre, q);
        var cams = new CameraParams?[truth.Length];
        // Horizon views placed with small independent rotation errors (as SfM's ~0.1-0.7 deg rig spread on Big Sur) and centre jitter.
        var rng = new Random(5);
        for (int i = 0; i < 8; i++)
        {
            var e = Quaternion.CreateFromAxisAngle(Vector3.Normalize(new Vector3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f)),
                (float)(0.3 * Math.PI / 180));
            var t = truth[i];
            cams[i] = new CameraParams
            {
                FocalX = t.FocalX, FocalY = t.FocalY, CenterX = t.CenterX, CenterY = t.CenterY, Width = t.Width, Height = t.Height,
                Position = t.Position + new Vector3(0.01f * (i - 4), 0, 0),
                Forward = Vector3.Transform(t.Forward, e), Up = Vector3.Transform(t.Up, e),
            };
        }
        var before = cams.Take(8).Select(c => (c!.Forward, c.Up)).ToArray();

        var r = RigCompletion.Complete(rig, cams);

        Assert.That(r.Filled, Is.EqualTo(2), r.Summary);
        for (int i = 0; i < 8; i++) Assert.That((cams[i]!.Forward, cams[i]!.Up), Is.EqualTo(before[i]), "a placed view must keep its SfM pose");
        Assert.That(r.WorstSpreadDeg, Is.GreaterThan(0.05).And.LessThan(1.0), r.Summary);
        // up / down: within the per-view noise of the truth (the mean of 8 noisy views is closer than any single one).
        for (int i = 8; i < 10; i++)
        {
            Assert.That(AngleDeg(cams[i]!.Forward, truth[i].Forward), Is.LessThan(0.3), $"{EquirectProjection.Ring10[i].Name} forward");
            Assert.That(AngleDeg(cams[i]!.Up, truth[i].Up), Is.LessThan(0.3), $"{EquirectProjection.Ring10[i].Name} up");
        }
        Assert.That(Vector3.Distance(cams[8]!.Position, centre + new Vector3(-0.005f, 0, 0)), Is.LessThan(1e-4), "centre = mean of the placed centres");
    }

    [Test]
    public void FramesWithoutAPlacedView_OrADisagreeingRig_AreLeftAlone()
    {
        var (rigA, truthA) = Frame("a", Vector3.Zero, Quaternion.Identity);
        var (rigB, truthB) = Frame("b", Vector3.One, Quaternion.CreateFromAxisAngle(Vector3.UnitY, 1f));
        var rig = rigA.Concat(rigB).ToList();
        var cams = new CameraParams?[rig.Count];
        // Frame a: nothing placed. Frame b: two views placed 10 degrees apart from where the rig puts them.
        cams[10] = truthB[0];
        var off = Quaternion.CreateFromAxisAngle(Vector3.UnitX, (float)(10 * Math.PI / 180));
        cams[12] = new CameraParams
        {
            FocalX = Focal, FocalY = Focal, CenterX = Size / 2f, CenterY = Size / 2f, Width = Size, Height = Size, Position = Vector3.One,
            Forward = Vector3.Transform(truthB[2].Forward, off), Up = Vector3.Transform(truthB[2].Up, off),
        };

        var r = RigCompletion.Complete(rig, cams, maxSpreadDeg: 2.0);

        Assert.That(r.Filled, Is.EqualTo(0), r.Summary);
        Assert.That(r.FramesWithoutAnchor, Is.EqualTo(1), r.Summary);
        Assert.That(r.WorstSpreadDeg, Is.GreaterThan(4.0), r.Summary);
        Assert.That(cams.Count(c => c != null), Is.EqualTo(2));
    }

    [Test]
    public void Ring10Names_MapToTheirViews()
    {
        var up = RigCompletion.FromRing10Name("bigsur_0706_003231_up.jpg");
        Assert.That(up, Is.Not.Null);
        Assert.That(up!.FrameId, Is.EqualTo("bigsur_0706_003231"));
        Assert.That(up.ViewFromPano, Is.EqualTo(EquirectProjection.ViewRotation(0, 90)));
        Assert.That(RigCompletion.FromRing10Name("bigsur_0706_003231_h135.jpg")!.ViewFromPano, Is.EqualTo(EquirectProjection.ViewRotation(135, 0)));
        Assert.That(RigCompletion.FromRing10Name("bigsur_0706_003231_h030.jpg"), Is.Null, "not a Ring10 heading");
        Assert.That(RigCompletion.FromRing10Name("room.png"), Is.Null);
    }

    /// <summary>
    /// Gravity on a filled Ring10 capture: an up/down view's own up is horizontal (the pair cancel), so camera ups agree only
    /// ~0.8 x the horizon's agreement - right at WorldSpaceGeometry.MinUpAgreement (Big Sur B arm: "80.0%", passed only through
    /// the secondary gate). With RigViewFromPano each view votes with its panorama's up and agreement is ~1.
    /// </summary>
    [Test]
    public void FilledRig_VotesWithThePanoramaUp_ForGravity()
    {
        var rng = new Random(9);
        var rig = new List<RigCompletion.RigView?>();
        var truth = new List<CameraParams>();
        for (int f = 0; f < 12; f++)
        {
            // Panoramas held upright (yaw only) with a little wobble, as a 360 camera on a stick or drone.
            var wobble = Quaternion.CreateFromAxisAngle(Vector3.Normalize(new Vector3((float)rng.NextDouble() - 0.5f, 0, (float)rng.NextDouble() - 0.5f)), (float)(2 * Math.PI / 180));
            var q = wobble * Quaternion.CreateFromAxisAngle(Vector3.UnitY, (float)(rng.NextDouble() * 2 * Math.PI));
            var (r, t) = Frame($"f{f}", new Vector3(f, 0, 0), q);
            rig.AddRange(r); truth.AddRange(t);
        }
        var cams = new CameraParams?[truth.Count];
        for (int i = 0; i < truth.Count; i++) if (i % 10 < 8) cams[i] = truth[i];   // SfM placed the horizon views only

        RigCompletion.Complete(rig, cams);

        var plain = cams.Select(c => new CameraParams { Position = c!.Position, Forward = c.Forward, Up = c.Up }).ToList();
        Assert.That(WorldSpaceGeometry.TryEstimateSceneUp(plain, out _, out float without), Is.True);   // via the secondary gate
        Assert.That(without, Is.LessThan(WorldSpaceGeometry.MinUpAgreement), "without the rig, the pole views' ups cancel: ~0.8 x");
        Assert.That(WorldSpaceGeometry.TryEstimateSceneUp(cams!, out var up, out float with), Is.True);
        Assert.That(with, Is.GreaterThan(0.99f), "with the rig, every view votes with its panorama's up");
        Assert.That(Vector3.Dot(up, Vector3.UnitY), Is.GreaterThan(MathF.Cos(1f * MathF.PI / 180)), "and that up is the true one");
    }
}
