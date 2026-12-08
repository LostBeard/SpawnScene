using System.Numerics;

namespace SpawnScene.Models;

/// <summary>
/// Which horizontal directions a capture's photos face (PLANS 4, capture feedback). A room walked around with the camera
/// pointed at three walls has a fourth wall the scene never saw - from the middle of the room it is a hole, and the fix
/// is a few more photos facing it. The scene is turned upright after SfM (world up = +Y), so each photo's forward
/// direction, flattened to the horizontal plane, falls in one of 8 sectors of 45 degrees measured clockwise (seen from
/// above) from the FIRST photo's heading - the one direction a user can name ("behind my first photo"). Studio.Wander
/// logs the same per heading in the harness; this puts it on the scene card.
/// </summary>
public static class CaptureCoverage
{
    static readonly string[] Names = { "ahead", "ahead-right", "right", "back-right", "back", "back-left", "left", "ahead-left" };

    /// <summary>Photos per sector (8), or null when fewer than 2 cameras or the first looks straight up / down.</summary>
    public static int[]? FacingCounts(IReadOnlyList<CameraParams> cams)
    {
        if (cams.Count < 2) return null;
        var up = Vector3.UnitY;
        static Vector3 Flat(Vector3 f, Vector3 up)
        {
            var v = Vector3.Normalize(f);
            v -= up * Vector3.Dot(v, up);
            return v.LengthSquared() < 1e-4f ? Vector3.Zero : Vector3.Normalize(v);
        }
        var f0 = Flat(cams[0].Forward, up);
        if (f0 == Vector3.Zero) return null;
        var right0 = Vector3.Cross(f0, up);   // clockwise from above when +Y is up
        var counts = new int[8];
        foreach (var c in cams)
        {
            var f = Flat(c.Forward, up);
            if (f == Vector3.Zero) continue;   // straight up or down: no heading
            float angle = MathF.Atan2(Vector3.Dot(f, right0), Vector3.Dot(f, f0));   // 0 = ahead, +90 = right
            int sector = (int)MathF.Floor(((angle * 180f / MathF.PI) + 360f + 22.5f) % 360f / 45f) % 8;
            counts[sector]++;
        }
        return counts;
    }

    /// <summary>
    /// A direction with fewer photos than this is thin. Measured 2026-12-08 (hamamni-baths, turning around at a photo's
    /// seat): headings 1-2 photos face rendered as hair-like splinters and 0-1 as black voids, while 3 read as a wall and
    /// 10 as a clean one - with one or two views nothing fixes a surface's depth, and no trainer prior tried (needle
    /// regulariser, depth loss, view-support carve) made those headings read (Plans/solid-surface-2026-12-07.md).
    /// </summary>
    public const int ThinBelow = 3;

    /// <summary>
    /// The card's line: the directions few or no photos face (fewer than <see cref="ThinBelow"/>), relative to the first
    /// photo, or that every direction is covered. Null when coverage says nothing useful (a capture of one object from one
    /// side has 1-3 sectors and that is its intent only if all photos face roughly one way - then the gaps are not news).
    /// </summary>
    public static string? Describe(int[] counts)
    {
        if (counts.Length != 8 || counts.Sum() < 2) return null;
        var empty = Enumerable.Range(0, 8).Where(k => counts[k] == 0).ToList();
        // Everything within 90 degrees of one heading: a front-facing capture, not a 360 one - say nothing.
        if (empty.Count >= 5) return null;
        var thin = Enumerable.Range(0, 8).Where(k => counts[k] < ThinBelow).ToList();
        if (thin.Count == 0) return "Photos face every direction";
        if (thin.Count == 8) return "Few photos in every direction - take more all round";
        return "Few or no photos face " + string.Join(", ", thin.Select(k => Names[k])) + " of the first photo - take some there";
    }

    /// <summary>
    /// The scene card's short line (it has room for about 35 characters beside the thumbnail); the card's compass
    /// (<see cref="CompassCell"/>) shows WHICH directions. Null when <see cref="Describe"/> is.
    /// </summary>
    public static string? Short(int[] counts)
    {
        if (Describe(counts) is not { } full) return null;
        int thin = counts.Count(c => c < ThinBelow);
        return thin == 0 ? "Photos face every direction" : thin == 8 ? "Few photos in every direction" : $"Gaps in {thin} of 8 directions";
    }

    /// <summary>
    /// Where sector k sits in a 3x3 compass seen from above, the first photo's heading at the top (column, row; the centre
    /// cell is the capture position): ahead = top centre, then clockwise.
    /// </summary>
    public static (int Col, int Row) CompassCell(int sector) => sector switch
    {
        0 => (1, 0), 1 => (2, 0), 2 => (2, 1), 3 => (2, 2), 4 => (1, 2), 5 => (0, 2), 6 => (0, 1), _ => (0, 0),
    };
}
