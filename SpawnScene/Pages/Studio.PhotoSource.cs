using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS.JSObjects;
using SpawnScene.Models;
using SpawnScene.Services;
using File = SpawnDev.SpawnJS.JSObjects.File;

namespace SpawnScene.Pages;

/// <summary>
/// Photos as JS Blobs, end to end (AGENTS.md Rule 4: bulk bytes stay in JS; .NET only orchestrates). A photo goes from its store
/// (an OPFS project source, a URL, a picked file, a video frame) to <c>createImageBitmap</c> / the GPU / OPFS as a Blob, never
/// through a managed <c>byte[]</c>. Every path here used to read the whole file into .NET first (GetByteArrayAsync,
/// GetSourceAsync, IBrowserFile streams) only to wrap it in a new Blob again.
/// </summary>
public partial class Studio
{
    /// <summary>The Blob behind a training view's photo, or null (and a log line naming why). The caller disposes it.</summary>
    async Task<Blob?> OpenPhotoBlobAsync(string url, bool fromProjectStore)
    {
        if (fromProjectStore)
        {
            if (_activeProject == null) { Console.WriteLine($"[Photo] {url} is a project source but no project is open"); return null; }
            var file = await _projectService.GetSourceFileAsync(_activeProject.Id, url);
            if (file == null) Console.WriteLine($"[Photo] project source {url} is missing");
            return file;
        }
        if (url.StartsWith(VideoFrameStore.Prefix, StringComparison.Ordinal))
        {
            var frame = VideoFrameStore.Open(url);
            if (frame == null) Console.WriteLine($"[Photo] video frame {url} is not in the frame store");
            return frame;
        }
        return await FetchBlobAsync(url);
    }

    /// <summary>A URL's body as a Blob (the browser's fetch; relative URLs resolve against the page as HttpClient's did).</summary>
    async Task<Blob> FetchBlobAsync(string url)
    {
        using var response = await _js.Fetch(url);
        if (!response.Ok) throw new InvalidOperationException($"HTTP {response.Status} for {url}");
        return await response.Blob();
    }

    /// <summary>The browser's own File for a picked file (Services.PickedFiles) - never read into .NET.</summary>
    File? FindPickedFile(string name) => PickedFiles.Find(_js, name);

    /// <summary>
    /// EXIF focal length and exposure from the photo's first 256 KB (EXIF lives in the first APP1 segment): only that header prefix
    /// crosses into .NET, for a metadata parse - never the photo.
    /// </summary>
    async Task<(ExifReader.ExifFocalLength? Focal, float? ExposureStops)> ReadExifAsync(Blob photo)
    {
        using var head = photo.Slice(0, Math.Min(photo.Size, 256 * 1024));
        using var headBuf = await head.ArrayBuffer();
        using var headBytes = new Uint8Array(headBuf);
        var data = headBytes.ReadBytes();
        return (ExifReader.ExtractFocalLength(data), ExifReader.ExtractExposure(data)?.Stops);
    }

    /// <summary>
    /// A photo decoded straight to the GPU as packed RGBA (one int a pixel): the browser decodes, the canvas caps it to
    /// <paramref name="maxEdge"/> (0 = no cap) and turns it by <paramref name="quarterTurns"/> while resampling, and the canvas
    /// pixels go to the device from JS (MediaInterop.UploadToDevice) - never through .NET. The turn is the one LoadTargetAsync
    /// applies to training targets (counter-clockwise about the destination centre), i.e. ImageOrientation.RotateRgba's, so the
    /// camera turned by ImageOrientation.Rotate still matches. The caller owns the buffer.
    /// </summary>
    async Task<(MemoryBuffer1D<int, Stride1D.Dense> Rgba, int Width, int Height)> DecodePhotoToDeviceAsync(
        Blob photo, int maxEdge = 0, int quarterTurns = 0)
    {
        using var bitmap = await _js.CallAsync<Blob, ImageBitmap>("createImageBitmap", photo);
        int srcW = (int)bitmap.Width, srcH = (int)bitmap.Height;
        int w = srcW, h = srcH;
        if (maxEdge > 0 && Math.Max(srcW, srcH) > maxEdge)
        {
            float s = (float)maxEdge / Math.Max(srcW, srcH);
            w = Math.Max(1, (int)MathF.Round(srcW * s));
            h = Math.Max(1, (int)MathF.Round(srcH * s));
        }
        int turns = ((quarterTurns % 4) + 4) % 4;
        int outW = turns % 2 == 0 ? w : h, outH = turns % 2 == 0 ? h : w;
        using var osc = new OffscreenCanvas(outW, outH);
        using var ctx = osc.Get2DContext();
        if (turns != 0)
        {
            ctx.Translate(outW / 2.0, outH / 2.0);
            ctx.Rotate(-turns * Math.PI / 2.0);
            ctx.Translate(-w / 2.0, -h / 2.0);
        }
        ctx.DrawImage(bitmap, 0, 0, w, h);
        using var imageData = ctx.GetImageData(0, 0, outW, outH);
        using var pixels = imageData.Data;
        if (!_gpuService.IsInitialized) await _gpuService.InitializeAsync();
        var buf = _gpuService.WebGPUAccelerator.Allocate1D<int>((long)outW * outH);
        SpawnDev.ILGPU.ML.Preprocessing.MediaInterop.UploadToDevice(pixels, buf);
        return (buf, outW, outH);
    }

    /// <summary>An image Blob's pixel size (decoded by the browser; the pixels stay there).</summary>
    async Task<(int Width, int Height)> ImageSizeAsync(Blob blob)
    {
        using var bitmap = await _js.CallAsync<Blob, ImageBitmap>("createImageBitmap", blob);
        return ((int)bitmap.Width, (int)bitmap.Height);
    }

    /// <summary>
    /// The harness's hidden capture canvas <paramref name="id"/> (created on first use, off screen), sized
    /// <paramref name="w"/> x <paramref name="h"/>. tools/_cdp_dataset.js saves it as a PNG when the page logs its key. SpawnJS
    /// calls, not an eval'd script (AGENTS.md: never write raw JS).
    /// </summary>
    HTMLCanvasElement HarnessCanvas(string id, int w, int h)
    {
        using var document = _js.Get<Document>("document");
        var canvas = document.GetElementById<HTMLCanvasElement>(id);
        if (canvas == null)
        {
            canvas = document.CreateElement<HTMLCanvasElement>("canvas");
            canvas.Id = id;
            using var style = canvas.Style;
            style.SetProperty("position", "fixed");
            style.SetProperty("left", "-99999px");
            using var body = document.Body!;
            body.AppendChild(canvas);
        }
        canvas.Width = w;
        canvas.Height = h;
        return canvas;
    }

    /// <summary>
    /// RGBA pixels onto the harness canvas <paramref name="id"/>. A diagnostic FILE sink (the harness saves a PNG), which is the
    /// one place Rule 4 lets pixels cross; it runs only under harness flags.
    /// </summary>
    void PutHarnessCanvas(string id, byte[] rgba, int w, int h)
    {
        using var canvas = HarnessCanvas(id, w, h);
        using var ctx = canvas.Get2DContext();
        using var data = new Uint8ClampedArray(rgba);
        using var image = new ImageData(data, w, h);
        ctx.PutImageData(image, 0, 0);
    }

    /// <summary>An already-decoded bitmap onto the harness canvas <paramref name="id"/> (the pixels stay in the browser).</summary>
    void DrawHarnessCanvas(string id, ImageBitmap bitmap)
    {
        using var canvas = HarnessCanvas(id, (int)bitmap.Width, (int)bitmap.Height);
        using var ctx = canvas.Get2DContext();
        ctx.DrawImage(bitmap, 0, 0);
    }
}
