using System.Numerics;
using SpawnScene.Models;

namespace SpawnScene.Services;

/// <summary>
/// Poses for the views of a 360 frame that SfM could not place, from the views of the same frame that it did.
///
/// A 360 (equirectangular) frame becomes several pinhole views that share one centre and differ by a KNOWN rotation
/// (<see cref="EquirectProjection.ViewRotation"/>; Research/360-video-2026-10-15.md). On the Big Sur drone set the unchanged
/// SfM placed 93 of 120 views and never an up or down view (sky; surf under a moving drone), so those directions trained on
/// nothing. Once any view of a frame is placed, the frame's orientation is known, and every other view of it follows exactly:
///
///   B = view-axes-in-world rows (right, down, forward)   [CameraParams: Right, -Up, Forward]
///   B_i = V_i P   with V_i = view_from_pano, P = pano_from_world
///   P   = chordal mean over the frame's placed views of V_i^T B_i  (sum, then the nearest rotation via SVD)
///   B_j = V_j P,  centre = mean of the placed views' centres,  intrinsics = a placed view's (same size and field of view)
///
/// Placed views keep their own SfM poses; only missing ones are filled. The spread of the placed views' P_i around the mean
/// is reported per frame: a large spread means SfM did not see one rigid rig and the filled views would inherit that error.
/// </summary>
public static class RigCompletion
{
    /// <summary>Which panorama frame a view came from, and its rotation inside that panorama (row-major 3x3 view_from_pano).</summary>
    public sealed record RigView(string FrameId, double[] ViewFromPano);

    public sealed record Result(int Filled, int FramesUsed, int FramesWithoutAnchor, double WorstSpreadDeg, string Summary);

    /// <summary>
    /// A Ring10 view from its file name, <c>&lt;frame&gt;_&lt;view&gt;.&lt;ext&gt;</c> as tools/equirect_to_views.py writes it (view = h000..h315,
    /// up, down). Only for sources DECLARED as Ring10 views (a dataset manifest's "rig": "ring10"): a user's "kitchen_up.jpg" is a photo.
    /// </summary>
    public static RigView? FromRing10Name(string fileName)
    {
        var stem = Path.GetFileNameWithoutExtension(fileName);
        int cut = stem.LastIndexOf('_');
        if (cut <= 0) return null;
        string frame = stem[..cut], view = stem[(cut + 1)..];
        foreach (var v in EquirectProjection.Ring10)
            if (v.Name == view) return new RigView(frame, EquirectProjection.ViewRotation(v.HeadingDeg, v.PitchDeg));
        return null;
    }

    /// <summary>
    /// Fills <paramref name="cams"/>[j] for every view j that has a <paramref name="rig"/> entry, no camera, and at least one placed
    /// view in the same frame. Frames whose placed views disagree by more than <paramref name="maxSpreadDeg"/> are left alone.
    /// </summary>
    public static Result Complete(IReadOnlyList<RigView?> rig, CameraParams?[] cams, double maxSpreadDeg = 2.0)
    {
        if (rig.Count != cams.Length) throw new ArgumentException($"rig has {rig.Count} entries for {cams.Length} cameras");
        var frames = new Dictionary<string, List<int>>();
        for (int i = 0; i < rig.Count; i++)
            if (rig[i] is { } r)
            {
                if (r.ViewFromPano.Length != 9) throw new ArgumentException($"view {i}: ViewFromPano needs 9 entries");
                if (!frames.TryGetValue(r.FrameId, out var list)) frames[r.FrameId] = list = new List<int>();
                list.Add(i);
            }

        int filled = 0, used = 0, noAnchor = 0, rejected = 0;
        double worst = 0;
        foreach (var (frameId, views) in frames)
        {
            var placed = views.Where(i => cams[i] != null).ToList();
            var missing = views.Where(i => cams[i] == null).ToList();
            if (missing.Count == 0) continue;
            if (placed.Count == 0) { noAnchor++; continue; }

            // P_i = V_i^T B_i for each placed view, summed for the chordal mean.
            var sum = new double[3, 3];
            var each = new List<double[,]>(placed.Count);
            var centre = Vector3.Zero;
            foreach (int i in placed)
            {
                var pi = Mul(Transpose(rig[i]!.ViewFromPano), Basis(cams[i]!));
                each.Add(pi);
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) sum[r, c] += pi[r, c];
                centre += cams[i]!.Position;
            }
            centre /= placed.Count;
            var p = NearestRotation(sum);

            double spread = 0;
            foreach (var pi in each) spread = Math.Max(spread, AngleDeg(pi, p));
            worst = Math.Max(worst, spread);
            if (spread > maxSpreadDeg) { rejected++; continue; }

            var template = cams[placed[0]]!;
            foreach (int j in missing)
            {
                var b = Mul(rig[j]!.ViewFromPano, p);
                cams[j] = new CameraParams
                {
                    FocalX = template.FocalX, FocalY = template.FocalY,
                    CenterX = template.CenterX, CenterY = template.CenterY,
                    Width = template.Width, Height = template.Height,
                    Near = template.Near, Far = template.Far,
                    Position = centre,
                    Forward = new Vector3((float)b[2, 0], (float)b[2, 1], (float)b[2, 2]),
                    Up = new Vector3((float)-b[1, 0], (float)-b[1, 1], (float)-b[1, 2]),
                    FilledByRig = true,
                };
                filled++;
            }
            used++;
        }
        // Every rig view with a pose remembers its place in the panorama, so gravity estimation can use the panorama's up
        // (CameraParams.GravityUp) instead of an up/down view's horizontal one.
        for (int i = 0; i < rig.Count; i++)
            if (rig[i] is { } rv && cams[i] is { } cam) cam.RigViewFromPano = rv.ViewFromPano;
        string summary = $"rig completion: filled {filled} view(s) from {used} frame(s); {noAnchor} frame(s) had no placed view; " +
            $"{rejected} frame(s) refused (placed views disagree > {maxSpreadDeg:F1} deg); worst rig spread {worst:F2} deg";
        return new Result(filled, used, noAnchor, worst, summary);
    }

    /// <summary>Rows right, down, forward of a camera, in world coordinates.</summary>
    static double[,] Basis(CameraParams c)
    {
        var r = c.Right; var d = -c.Up; var f = c.Forward;
        return new double[,] { { r.X, r.Y, r.Z }, { d.X, d.Y, d.Z }, { f.X, f.Y, f.Z } };
    }

    static double[,] Transpose(double[] m) => new double[,] { { m[0], m[3], m[6] }, { m[1], m[4], m[7] }, { m[2], m[5], m[8] } };

    static double[,] Mul(double[,] a, double[,] b)
    {
        var o = new double[3, 3];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) o[r, c] = a[r, 0] * b[0, c] + a[r, 1] * b[1, c] + a[r, 2] * b[2, c];
        return o;
    }

    static double[,] Mul(double[] a, double[,] b)
        => Mul(new double[,] { { a[0], a[1], a[2] }, { a[3], a[4], a[5] }, { a[6], a[7], a[8] } }, b);

    /// <summary>The rotation nearest (Frobenius) to <paramref name="m"/>: U diag(1, 1, det(U V^T)) V^T.</summary>
    static double[,] NearestRotation(double[,] m)
    {
        var (u, _, vt) = LinearAlgebra.SVD3x3(m);
        var r = Mul(u, vt);
        if (Det(r) < 0)
        {
            for (int k = 0; k < 3; k++) u[k, 2] = -u[k, 2];
            r = Mul(u, vt);
        }
        return r;
    }

    static double Det(double[,] m) =>
        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0]) + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]);

    /// <summary>Angle (degrees) of the rotation taking <paramref name="b"/> to <paramref name="a"/>: acos((tr(A B^T) - 1) / 2).</summary>
    static double AngleDeg(double[,] a, double[,] b)
    {
        double tr = 0;
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) tr += a[r, c] * b[r, c];
        return Math.Acos(Math.Clamp((tr - 1) / 2, -1, 1)) * 180 / Math.PI;
    }
}
