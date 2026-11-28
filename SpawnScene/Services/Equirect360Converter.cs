using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// A 360 (equirectangular, 2:1) frame -> the Ring10 pinhole views SfM and training use (Plans/360-in-browser-import.md), in the
/// browser and on the GPU: the frame is drawn once to a canvas, its pixels go to the GPU from JS, <see cref="EquirectViewRenderer"/>
/// renders each view, and each view comes back to a JS array -> canvas -> JPEG Blob. No pixel enters .NET (Rule 4). Every view
/// carries its rig (frame id + view_from_pano) so RigCompletion can pose the views SfM cannot place (sky, ground).
/// </summary>
public sealed class Equirect360Converter : IDisposable
{
    readonly GpuService _gpu;
    EquirectViewRenderer? _renderer;
    MemoryBuffer1D<int, Stride1D.Dense>? _pano, _view;
    OffscreenCanvas? _panoCanvas, _viewCanvas;
    CanvasRenderingContext2D? _panoCtx, _viewCtx;
    int _pw, _ph, _vs;

    public Equirect360Converter(GpuService gpu) => _gpu = gpu;

    /// <summary>A view of a converted frame: its file name (<c>&lt;frame&gt;_&lt;view&gt;.jpg</c>), JPEG (the caller owns it), size, rig.</summary>
    public sealed record View(string Name, Blob Jpeg, int Size, RigCompletion.RigView Rig);

    /// <summary>An equirectangular source: twice as wide as high (within 2 px - encoders round odd sizes).</summary>
    public static bool Is360(int width, int height) => height > 0 && Math.Abs(width - 2 * height) <= 2;

    /// <summary>
    /// Pixels a view gets: the panorama's own resolution over its 90-degree field (a quarter of its width), capped by
    /// <paramref name="maxView"/>. A 4K clip (3840x1920) gives 960 px views; an 8K still 1600 with the default cap.
    /// </summary>
    public static int ViewSize(int panoWidth, int maxView) => Math.Clamp(panoWidth / 4, 64, Math.Max(64, maxView));

    /// <summary>
    /// The Ring10 views of the frame <paramref name="source"/> (a video element at the sought time, an ImageBitmap, ...) whose size is
    /// <paramref name="srcWidth"/> x <paramref name="srcHeight"/>. <paramref name="maxPanoWidth"/> caps the panorama resolution drawn
    /// to the GPU; <paramref name="maxView"/> caps each view.
    /// </summary>
    public Task<List<View>> ConvertAsync(HTMLVideoElement source, int srcWidth, int srcHeight, string frameId,
        int maxPanoWidth = 4096, int maxView = 1600)
        => ConvertCoreAsync((ctx, w, h) => ctx.DrawImage(source, 0, 0, w, h), srcWidth, srcHeight, frameId, maxPanoWidth, maxView);

    /// <inheritdoc cref="ConvertAsync(HTMLVideoElement, int, int, string, int, int)"/>
    public Task<List<View>> ConvertAsync(ImageBitmap source, int srcWidth, int srcHeight, string frameId,
        int maxPanoWidth = 4096, int maxView = 1600)
        => ConvertCoreAsync((ctx, w, h) => ctx.DrawImage(source, 0, 0, w, h), srcWidth, srcHeight, frameId, maxPanoWidth, maxView);

    async Task<List<View>> ConvertCoreAsync(Action<CanvasRenderingContext2D, int, int> draw, int srcWidth, int srcHeight, string frameId,
        int maxPanoWidth, int maxView)
    {
        if (!Is360(srcWidth, srcHeight)) throw new ArgumentException($"{frameId}: {srcWidth}x{srcHeight} is not a 2:1 equirectangular frame");
        if (!_gpu.IsInitialized) await _gpu.InitializeAsync();
        var accel = _gpu.WebGPUAccelerator;
        int pw = Math.Min(srcWidth, maxPanoWidth) & ~1, ph = pw / 2;
        int vs = ViewSize(pw, maxView);
        Ensure(accel, pw, ph, vs);

        // The frame -> canvas -> GPU from JS (no .NET bytes).
        draw(_panoCtx!, pw, ph);
        var panoBuffer = _pano!.Buffer as IBrowserMemoryBuffer ?? throw new InvalidOperationException("the panorama buffer is not a browser GPU buffer");
        using (var image = _panoCtx!.GetImageData(0, 0, pw, ph))
        using (var pixels = image.Data)
            panoBuffer.CopyFromJS(pixels, 0);

        var viewBuffer = _view!.Buffer as IBrowserMemoryBuffer ?? throw new InvalidOperationException("the view buffer is not a browser GPU buffer");
        var views = new List<View>(EquirectProjection.Ring10.Count);
        try
        {
            foreach (var spec in EquirectProjection.Ring10)
            {
                var rot = EquirectProjection.ViewRotation(spec.HeadingDeg, spec.PitchDeg);
                _renderer!.Render(_pano.View, pw, ph, rot, vs, 90, _view.View);
                // GPU -> JS array -> canvas -> JPEG: the view's pixels stay in the browser.
                using var u8 = await viewBuffer.CopyToHostUint8ArrayAsync(0, (long)vs * vs * 4);
                using var ab = u8.Buffer;
                using var clamped = new Uint8ClampedArray(ab, u8.ByteOffset, (long)vs * vs * 4);
                using var image = new ImageData(clamped, vs, vs);
                _viewCtx!.PutImageData(image, 0, 0);
                var jpeg = await _viewCanvas!.ConvertToBlob(new ConvertToBlobOptions { Type = "image/jpeg", Quality = 0.95f });
                views.Add(new View($"{frameId}_{spec.Name}.jpg", jpeg, vs, new RigCompletion.RigView(frameId, rot)));
            }
            return views;
        }
        catch
        {
            foreach (var v in views) v.Jpeg.Dispose();
            throw;
        }
    }

    void Ensure(Accelerator accel, int pw, int ph, int vs)
    {
        _renderer ??= new EquirectViewRenderer(accel);
        if (pw != _pw || ph != _ph)
        {
            _pano?.Dispose(); _panoCtx?.Dispose(); _panoCanvas?.Dispose();
            _pano = accel.Allocate1D<int>((long)pw * ph);
            _panoCanvas = new OffscreenCanvas(pw, ph);
            _panoCtx = _panoCanvas.Get2DContext(new CanvasRenderingContext2DSettings { WillReadFrequently = true });
            (_pw, _ph) = (pw, ph);
        }
        if (vs != _vs)
        {
            _view?.Dispose(); _viewCtx?.Dispose(); _viewCanvas?.Dispose();
            _view = accel.Allocate1D<int>((long)vs * vs);
            _viewCanvas = new OffscreenCanvas(vs, vs);
            _viewCtx = _viewCanvas.Get2DContext();
            _vs = vs;
        }
    }

    public void Dispose()
    {
        _pano?.Dispose(); _view?.Dispose();
        _panoCtx?.Dispose(); _viewCtx?.Dispose(); _panoCanvas?.Dispose(); _viewCanvas?.Dispose();
    }
}
