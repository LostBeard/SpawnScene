using System.Numerics;
using SpawnScene.Models;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnScene.Services;

namespace SpawnScene.Pages;

public partial class Studio
{
    /// <summary>&amp;splatstats=1 (harness): after Generate, statistics of the trained splats, to compare with another
    /// trainer's PLY (tools/splat_stats.py; parity, Hamamni dark floaters 2026-10-08).</summary>
    public static bool SplatStatsOption { get; set; }

    /// <summary>
    /// Opacity, size (largest axis) and distance to the nearest training camera (both in units of the cameras' spread),
    /// and the dark opaque splats, as percentiles - the same numbers tools/splat_stats.py computes from a 3DGS PLY.
    /// CPU transfer: a diagnostic readback of the whole packed buffer, once.
    /// </summary>
    async Task LogSplatStatsAsync(GaussianScene scene)
    {
        var packed = _gpuRenderer.PackedSplatBuffer;
        int n = _gpuRenderer.SplatCount;
        if (packed == null || n <= 0 || scene.TrainingCameras.Count == 0) return;
        var rows = await packed.CopyToHostAsync<float>(0, (long)n * SplatFormat.Floats);
        var cams = scene.TrainingCameras.Select(c => c.Position).ToArray();
        var mean = cams.Aggregate(Vector3.Zero, (a, b) => a + b) / cams.Length;
        float spread = MathF.Sqrt(cams.Average(c => (c - mean).LengthSquared()));
        bool shDc = _gpuRenderer.ColoursAreShDc;
        var opac = new float[n]; var size = new float[n]; var aniso = new float[n]; var dist = new float[n]; var lum = new float[n];
        for (int i = 0; i < n; i++)
        {
            int o = i * SplatFormat.Floats;
            var p = new Vector3(rows[o], rows[o + 1], rows[o + 2]);
            float r = rows[o + 3], g = rows[o + 4], b = rows[o + 5];
            if (shDc) { r = 0.5f + 0.28209479f * r; g = 0.5f + 0.28209479f * g; b = 0.5f + 0.28209479f * b; }
            lum[i] = 0.299f * r + 0.587f * g + 0.114f * b;
            opac[i] = rows[o + SplatFormat.OffOpacity];
            size[i] = MathF.Max(rows[o + 6], MathF.Max(rows[o + 7], rows[o + 8])) / spread;
            // Largest / smallest axis: needles smear thin repeated structure (DrJohnson's radiator, parity 2026-10-09).
            aniso[i] = MathF.Max(rows[o + 6], MathF.Max(rows[o + 7], rows[o + 8]))
                / MathF.Max(1e-12f, MathF.Min(rows[o + 6], MathF.Min(rows[o + 7], rows[o + 8])));
            float best = float.MaxValue;
            foreach (var c in cams) best = MathF.Min(best, (p - c).LengthSquared());
            dist[i] = MathF.Sqrt(best) / spread;
        }
        string P(float[] a, params double[] q)
        {
            var s = (float[])a.Clone(); Array.Sort(s);
            return string.Join(" ", q.Select(x => $"p{x * 100:0}={s[(int)Math.Min(s.Length - 1, x * (s.Length - 1))]:G3}"));
        }
        // Opaque splats right at a camera (parity 2026-10-09: Kitchen's held-out DSCF0680/0720 lost 12-16 dB to dark blobs
        // in front of the camera that no training view removed). Nearest camera held out vs supervised, and how close.
        var views = scene.TrainingViews;
        var heldCams = views.Where(v => !v.UsedForSupervision).Select(v => v.Camera.Position).ToArray();
        var supCams = views.Where(v => v.UsedForSupervision).Select(v => v.Camera.Position).ToArray();
        int nearHeld = 0, nearSup = 0, nearHeldOnly = 0;
        if (heldCams.Length > 0 && supCams.Length > 0)
            for (int i = 0; i < n; i++)
            {
                if (opac[i] <= 0.5f || dist[i] >= 0.1f) continue;
                int o = i * SplatFormat.Floats;
                var p = new Vector3(rows[o], rows[o + 1], rows[o + 2]);
                float dh = heldCams.Min(c => (p - c).Length()) / spread, ds = supCams.Min(c => (p - c).Length()) / spread;
                if (dh < 0.1f) nearHeld++;
                if (ds < 0.1f) nearSup++;
                if (dh < 0.1f && ds >= 0.1f) nearHeldOnly++;
            }
        int dark = 0, darkNear = 0;
        for (int i = 0; i < n; i++)
            if (lum[i] < 0.2f && opac[i] > 0.5f) { dark++; if (dist[i] < 0.5f) darkNear++; }
        Console.WriteLine($"[Stats] {n:N0} splats, camera spread {spread:G4} (sizes and distances below are in spreads)");
        Console.WriteLine($"[Stats] opacity {P(opac, 0.1, 0.5, 0.9)}; > 0.5: {opac.Count(v => v > 0.5f) / (float)n:P1}");
        Console.WriteLine($"[Stats] size (largest axis) {P(size, 0.5, 0.9, 0.99, 0.999)}");
        Console.WriteLine($"[Stats] anisotropy (largest / smallest axis) {P(aniso, 0.5, 0.9, 0.99)}; > 10: {aniso.Count(v => v > 10f) / (float)n:P1}");
        Console.WriteLine($"[Stats] distance to nearest camera {P(dist, 0.01, 0.05, 0.5)}; < 0.25: {dist.Count(v => v < 0.25f) / (float)n:P2}, < 0.5: {dist.Count(v => v < 0.5f) / (float)n:P2}");
        Console.WriteLine($"[Stats] opaque (> 0.5) within 0.1 spreads of a camera: held out {nearHeld:N0}, supervised {nearSup:N0}, " +
            $"held out only {nearHeldOnly:N0} ({heldCams.Length} held-out, {supCams.Length} supervised cameras)");
        Console.WriteLine($"[Stats] dark opaque (luma < 0.2, opacity > 0.5): {dark / (float)n:P2}, of them within 0.5 spreads of a camera: {darkNear:N0}");
        // Radial: distance from the camera centroid in spreads (parity 2026-10-10: Train's held-out sky blobs are bright, far,
        // thinly-seen splats). Per shell: share, median opacity, bright (luma > 0.9) and bright opaque (also > 0.3).
        float[] edges = { 0, 1, 2, 4, 8, 16, float.PositiveInfinity };
        var shells = new List<string>();
        for (int e = 0; e + 1 < edges.Length; e++)
        {
            var idx = new List<int>();
            for (int i = 0; i < n; i++)
            {
                int o = i * SplatFormat.Floats;
                float r = (new Vector3(rows[o], rows[o + 1], rows[o + 2]) - mean).Length() / spread;
                if (r >= edges[e] && r < edges[e + 1]) idx.Add(i);
            }
            string range = $"{edges[e]:G}-{(float.IsInfinity(edges[e + 1]) ? "inf" : edges[e + 1].ToString("G"))}";
            if (idx.Count == 0) { shells.Add($"{range}: 0"); continue; }
            var op = idx.Select(i => opac[i]).OrderBy(v => v).ToArray();
            shells.Add($"{range}: {idx.Count / (float)n:P2} op50 {op[op.Length / 2]:F2} bright {idx.Count(i => lum[i] > 0.9f) / (float)idx.Count:P1} " +
                $"bright-opaque {idx.Count(i => lum[i] > 0.9f && opac[i] > 0.3f):N0}");
        }
        Console.WriteLine("[Stats] radial (spreads from the camera centroid) " + string.Join(" | ", shells));

        // NEEDLES along the line of sight (TJ 2026-12-07: the pine cone's room "a splatter painting", walls that are not walls).
        // In an orbit capture the room behind the subject is seen from roughly one direction - from the rig, outward - so a
        // splat there can stretch along that ray at no photometric cost and turns into a streak from anywhere else. Per shell:
        // the share of visible splats (opacity > 0.1) that are elongated (largest / smallest axis > 4) with the long axis within
        // 25 degrees of the radial direction from the camera centroid.
        var needleShells = new List<string>();
        for (int e = 0; e + 1 < edges.Length; e++)
        {
            int visible = 0, needles = 0;
            for (int i = 0; i < n; i++)
            {
                if (opac[i] <= 0.1f) continue;
                int o = i * SplatFormat.Floats;
                var pos = new Vector3(rows[o], rows[o + 1], rows[o + 2]);
                var rel = pos - mean;
                float r = rel.Length() / spread;
                if (r < edges[e] || r >= edges[e + 1] || rel.LengthSquared() < 1e-20f) continue;
                visible++;
                if (aniso[i] <= 4f) continue;
                float sx = rows[o + 6], sy = rows[o + 7], sz = rows[o + 8];
                var local = sx >= sy && sx >= sz ? Vector3.UnitX : sy >= sz ? Vector3.UnitY : Vector3.UnitZ;
                var q = new Quaternion(rows[o + SplatFormat.OffQuat], rows[o + SplatFormat.OffQuat + 1],
                    rows[o + SplatFormat.OffQuat + 2], rows[o + SplatFormat.OffQuat + 3]);
                if (q.LengthSquared() < 1e-12f) continue;
                var axis = Vector3.Transform(local, Quaternion.Normalize(q));
                if (MathF.Abs(Vector3.Dot(Vector3.Normalize(axis), Vector3.Normalize(rel))) > MathF.Cos(25f * MathF.PI / 180f)) needles++;
            }
            string range = $"{edges[e]:G}-{(float.IsInfinity(edges[e + 1]) ? "inf" : edges[e + 1].ToString("G"))}";
            needleShells.Add(visible == 0 ? $"{range}: -" : $"{range}: {needles / (float)visible:P1} of {visible:N0}");
        }
        Console.WriteLine("[Stats] needles along the radial line of sight (aniso > 4, long axis within 25 deg) " + string.Join(" | ", needleShells));

        // SHAPE (2026-12-07, hamamni-baths "splinter streaks"): largest / smallest cannot tell a flat disc (a proper surface patch:
        // two long axes, one short) from a NEEDLE (one long axis, two short) - and only the needle shows as a streak from the
        // side. Per shell, of the visible splats: needles (largest / middle > 4) and discs (middle / smallest > 4, largest /
        // middle < 2).
        var shapeShells = new List<string>();
        for (int e = 0; e + 1 < edges.Length; e++)
        {
            int visible = 0, needle = 0, disc = 0;
            for (int i = 0; i < n; i++)
            {
                if (opac[i] <= 0.1f) continue;
                int o = i * SplatFormat.Floats;
                float r = (new Vector3(rows[o], rows[o + 1], rows[o + 2]) - mean).Length() / spread;
                if (r < edges[e] || r >= edges[e + 1]) continue;
                visible++;
                float a = rows[o + 6], b = rows[o + 7], c = rows[o + 8];
                float hi = MathF.Max(a, MathF.Max(b, c)), lo = MathF.Min(a, MathF.Min(b, c)), mid = a + b + c - hi - lo;
                if (hi > 4f * MathF.Max(mid, 1e-12f)) needle++;
                else if (mid > 4f * MathF.Max(lo, 1e-12f) && hi < 2f * MathF.Max(mid, 1e-12f)) disc++;
            }
            string range = $"{edges[e]:G}-{(float.IsInfinity(edges[e + 1]) ? "inf" : edges[e + 1].ToString("G"))}";
            shapeShells.Add(visible == 0 ? $"{range}: -" : $"{range}: needles {needle / (float)visible:P1} discs {disc / (float)visible:P1} of {visible:N0}");
        }
        Console.WriteLine("[Stats] shape (visible splats; needle = largest/middle > 4, disc = middle/smallest > 4 and largest/middle < 2) " + string.Join(" | ", shapeShells));
    }
}
