using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnScene.Services;

/// <summary>
/// Pinhole views of a 360 (equirectangular) frame on the GPU - the device twin of <see cref="EquirectProjection.RenderView"/>
/// (same convention, same bilinear sampling: x wraps across the longitude seam, y clamps at the poles). Input and output are packed
/// RGBA (one int a pixel, r in the low byte), the layout canvas ImageData uploads to and reads back from, so a panorama goes canvas ->
/// GPU -> views -> canvas without its pixels entering .NET (AGENTS.md Rule 4). Plans/360-in-browser-import.md, Design 3.
/// </summary>
public sealed class EquirectViewRenderer
{
    readonly Accelerator _accel;
    readonly Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, float> _kernel;
    readonly MemoryBuffer1D<float, Stride1D.Dense> _rotation;

    public EquirectViewRenderer(Accelerator accel)
    {
        _accel = accel;
        _kernel = accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, float>(RenderKernel);
        _rotation = accel.Allocate1D<float>(9);
    }

    /// <summary>
    /// Render the view <paramref name="viewFromPano"/> (row-major 3x3, <see cref="EquirectProjection.ViewRotation"/>) of the
    /// <paramref name="panoWidth"/> x <paramref name="panoHeight"/> panorama into <paramref name="view"/> (size x size, packed RGBA,
    /// alpha 255). Queued on the accelerator; the caller synchronizes before reading.
    /// </summary>
    public void Render(ArrayView1D<int, Stride1D.Dense> pano, int panoWidth, int panoHeight, double[] viewFromPano, int size, double fovDeg,
        ArrayView1D<int, Stride1D.Dense> view)
    {
        if (viewFromPano.Length != 9) throw new ArgumentException("viewFromPano needs 9 entries");
        if (pano.Length < (long)panoWidth * panoHeight) throw new ArgumentException("pano is smaller than width x height");
        if (view.Length < (long)size * size) throw new ArgumentException("view is smaller than size x size");
        // CPU transfer: 9 floats of rotation (a scalar parameter block).
        _rotation.View.CopyFromCPU(viewFromPano.Select(v => (float)v).ToArray());
        _kernel(size * size, pano, view, _rotation.View, panoWidth, panoHeight, size, (float)EquirectProjection.FocalForFov(size, fovDeg));
    }

    static void RenderKernel(Index1D index, ArrayView1D<int, Stride1D.Dense> pano, ArrayView1D<int, Stride1D.Dense> view,
        ArrayView1D<float, Stride1D.Dense> r, int w, int h, int size, float f)
    {
        int j = index / size, i = index - j * size;
        float rx = (i + 0.5f - 0.5f * size) / f, ry = (j + 0.5f - 0.5f * size) / f;   // ray (rx, ry, 1) in the view's frame
        // pano_dir = view_from_pano^T * ray
        float dx = r[0] * rx + r[3] * ry + r[6];
        float dy = r[1] * rx + r[4] * ry + r[7];
        float dz = r[2] * rx + r[5] * ry + r[8];
        float len = XMath.Sqrt(dx * dx + dy * dy + dz * dz);
        float lon = XMath.Atan2(dx, dz);
        float lat = XMath.Asin(XMath.Clamp(dy / len, -1f, 1f));
        // Continuous pixel coordinates with pixel centres at integers (EquirectProjection.PixelForDirection minus 0.5).
        float x = w * (0.5f + lon / (2f * XMath.PI)) - 0.5f;
        float y = h * (0.5f + lat / XMath.PI) - 0.5f;
        float fx = XMath.Floor(x), fy = XMath.Floor(y);
        float ax = x - fx, ay = y - fy;
        int x0 = (int)fx, y0 = (int)fy;
        int xa = ((x0 % w) + w) % w, xb = (((x0 + 1) % w) + w) % w;              // longitude wraps
        int ya = XMath.Clamp(y0, 0, h - 1), yb = XMath.Clamp(y0 + 1, 0, h - 1);   // the poles clamp
        int p00 = pano[ya * w + xa], p01 = pano[ya * w + xb], p10 = pano[yb * w + xa], p11 = pano[yb * w + xb];
        int outPx = 255 << 24;
        for (int c = 0; c < 3; c++)
        {
            int sh = 8 * c;
            float top = ((p00 >> sh) & 0xFF) * (1f - ax) + ((p01 >> sh) & 0xFF) * ax;
            float bottom = ((p10 >> sh) & 0xFF) * (1f - ax) + ((p11 >> sh) & 0xFF) * ax;
            int v = (int)(top * (1f - ay) + bottom * ay + 0.5f);
            outPx |= XMath.Clamp(v, 0, 255) << sh;
        }
        view[index] = outPx;
    }
}
