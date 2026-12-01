using SpawnScene.Models;

namespace SpawnScene.Services;

/// <summary>
/// Nadir cap for 360 captures (<c>&amp;nadirmask=D</c>): the pixels whose ray points within D degrees of the PANORAMA's straight-down
/// direction get loss weight 0, so whatever rides under a 360 camera (the operator holding it, a tripod, a stick) supervises nothing.
/// The direction comes from each view's fixed rotation inside its panorama (<see cref="CameraParams.RigViewFromPano"/>), so the cap needs
/// no model: it is the classic nadir mask of 360 photogrammetry. A person-shaped mask (SAM 2, Research/splat-landscape-2026-11-28.md)
/// goes through the same weight - the target's alpha - and the two multiply.
///
/// This class is the host oracle of the shader (SplatTrainerGpu.PixelMask's masked unpack computes the same weight on the GPU; the
/// TrainerGate "nadir mask" case compares them), and builds each view's pano_from_pixel matrix.
/// </summary>
public static class NadirMask
{
    /// <summary>Half-width of the soft edge, degrees: weight 1 at cap + f, 0 at cap - f (a hard edge would print a seam into the splats).</summary>
    public const float FeatherDeg = 1f;

    /// <summary>
    /// pano_from_pixel = V^T K^-1 (row-major 3x3) for a view cut from a 360 frame, at the camera's own resolution: (x + 0.5, y + 0.5, 1)
    /// -> the ray in the panorama's frame (x right, y DOWN, z forward - EquirectProjection.ViewRotation). Null for an ordinary photo.
    /// </summary>
    public static float[]? PanoFromPixel(CameraParams cam)
    {
        if (cam.RigViewFromPano is not { Length: 9 } v) return null;
        double fx = cam.FocalX, fy = cam.FocalY, cx = cam.CenterX, cy = cam.CenterY;
        if (fx <= 0 || fy <= 0) return null;
        var kinv = new[] { 1 / fx, 0, -cx / fx, 0, 1 / fy, -cy / fy, 0, 0, 1.0 };
        var m = new float[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
            {
                double s = 0;
                for (int k = 0; k < 3; k++) s += v[k * 3 + r] * kinv[k * 3 + c];   // (V^T)[r,k] = V[k,r]
                m[r * 3 + c] = (float)s;
            }
        return m;
    }

    /// <summary>The cap's two cosines: weight is 1 - smoothstep(<c>Lo</c>, <c>Hi</c>, cos(angle to straight down)).</summary>
    public static (float Lo, float Hi) Cosines(float capDeg)
    {
        double toRad = Math.PI / 180;
        return ((float)Math.Cos((capDeg + FeatherDeg) * toRad), (float)Math.Cos(Math.Max(0, capDeg - FeatherDeg) * toRad));
    }

    /// <summary>The weight of pixel (<paramref name="x"/>, <paramref name="y"/>) - exactly the shader's arithmetic, in float.</summary>
    public static float Weight(float[] m, int x, int y, float lo, float hi)
    {
        float u = x + 0.5f, v = y + 0.5f;
        float dx = m[0] * u + m[1] * v + m[2];
        float dy = m[3] * u + m[4] * v + m[5];
        float dz = m[6] * u + m[7] * v + m[8];
        float c = dy / MathF.Sqrt(dx * dx + dy * dy + dz * dz);
        float t = Math.Clamp((c - lo) / (hi - lo), 0f, 1f);
        return 1f - t * t * (3f - 2f * t);
    }
}
