using System.Collections.Concurrent;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// Frames from a video, chosen for reconstruction: <c>count</c> evenly spaced slots across the clip, and in each
/// slot the SHARPEST of a few candidate frames (variance of the Laplacian on luma), so a handheld pan's motion-
/// blurred frames are skipped rather than trained on. Decoding is the browser's (&lt;video&gt; seek + canvas), so
/// any codec the browser plays works; each chosen frame is JPEG-encoded by the canvas and handed over as a JS Blob,
/// after which a video is just a set of photographs to the rest of the pipeline.
///
/// No script and no frame bytes in .NET (2026-11-28; it used to eval a JS block that did all of this and return every
/// frame's JPEG as a managed byte[]): the element and canvases are driven through SpawnJS, the sharpness score is two small
/// ILGPU kernels over the frame on the GPU (only three floats come back), and the JPEGs stay Blobs.
/// </summary>
public sealed class VideoFrameExtractor
{
    readonly SpawnJSRuntime _js;
    readonly GpuService _gpu;
    Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _rows;
    Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _total;

    public VideoFrameExtractor(SpawnJSRuntime js, GpuService gpu) { _js = js; _gpu = gpu; }

    /// <summary>One chosen frame: a file-like name, the JPEG as a JS Blob (never .NET bytes; the receiver owns and disposes it), size,
    /// its time in the clip, and its sharpness score.</summary>
    public sealed record Frame(string Name, Blob Jpeg, int Width, int Height, double TimeSeconds, double Sharpness,
        RigCompletion.RigView? Rig = null);

    /// <summary>
    /// An object URL for a file the user picked (by name, from any file input on the page), so a video is decoded
    /// straight from the browser's File - never copied into .NET memory. Empty when no such file is picked.
    /// Revoke it with <see cref="RevokeAsync"/>.
    /// </summary>
    public Task<string> UrlForPickedFileAsync(string fileName)
    {
        using var file = PickedFiles.Find(_js, fileName);
        return Task.FromResult(file == null ? "" : URL.CreateObjectURL(file));
    }

    public Task RevokeAsync(string url)
    {
        try { URL.RevokeObjectURL(url); } catch { }
        return Task.CompletedTask;
    }

    /// <summary>
    /// Extract <paramref name="count"/> frames from <paramref name="url"/> (an http(s) or blob: URL the page can
    /// load). <paramref name="candidatesPerSlot"/> frames are scored per slot; <paramref name="maxDimension"/> caps
    /// the longer side of the output.
    /// </summary>
    public async Task<List<Frame>> ExtractAsync(string url, int count, int candidatesPerSlot = 3,
        int maxDimension = 1600, Action<int, int>? progress = null)
    {
        count = Math.Max(1, count);
        candidatesPerSlot = Math.Max(1, candidatesPerSlot);
        maxDimension = Math.Max(64, maxDimension);
        if (!_gpu.IsInitialized) await _gpu.InitializeAsync();
        var accel = _gpu.WebGPUAccelerator;

        using var document = _js.Get<Document>("document");
        using var video = document.CreateElement<HTMLVideoElement>("video");
        video.Muted = true; video.PlaysInline = true; video.Preload = "auto"; video.CrossOrigin = "anonymous";
        // In the document, not detached: Chrome does not present seeked frames for a detached, paused element - every
        // drawImage returned the first frame (MEASURED: 126 identical frames from truck.mp4).
        using (var style = video.Style)
            foreach (var (k, v) in new[] { ("position", "fixed"), ("left", "0"), ("top", "0"), ("width", "2px"), ("height", "2px"),
                         ("opacity", "0.01"), ("pointer-events", "none"), ("z-index", "-1") })
                style.SetProperty(k, v);
        using (var body = document.Body!) body.AppendChild(video);

        // Seek within a blob, not the network: a server without HTTP Range support makes the element unseekable and every
        // seek snaps back to 0 (MEASURED: currentTime stayed 0.000 after seeking to 6.05 s on the dev server). A picked file
        // is already a blob: URL; anything else is fetched once into one (the browser holds the bytes).
        string? ownUrl = null;
        var frames = new List<Frame>(count);
        try
        {
            if (!url.StartsWith("blob:", StringComparison.Ordinal))
            {
                using var response = await _js.Fetch(url);
                if (!response.Ok) throw new InvalidOperationException($"video fetch failed: {response.Status} {url}");
                using var whole = await response.Blob();
                ownUrl = URL.CreateObjectURL(whole);
            }
            await WhenAsync(video, loaded: true, () => video.Src = ownUrl ?? url, url);

            double dur = video.Duration ?? 0;
            int W = video.VideoWidth, H = video.VideoHeight;
            if (!(dur > 0) || !(W > 0)) throw new InvalidOperationException($"video has no duration or size: {url}");
            double s = Math.Min(1.0, maxDimension / (double)Math.Max(W, H));
            int w = Math.Max(2, (int)Math.Round(W * s)), h = Math.Max(2, (int)Math.Round(H * s));
            using var canvas = new OffscreenCanvas(w, h);
            using var ctx = canvas.Get2DContext();
            // A 2:1 clip is 360 (equirectangular): each chosen frame becomes its Ring10 pinhole views on the GPU (Equirect360Converter),
            // each carrying its rig, instead of one picture SfM could not use (Plans/360-in-browser-import.md).
            bool is360 = Equirect360Converter.Is360(W, H);
            using var converter = is360 ? new Equirect360Converter(_gpu) : null;
            // Sharpness is judged at <= 480 px on the long side: cheap, and blur shows at any scale.
            double ss = Math.Min(1.0, 480.0 / Math.Max(w, h));
            int sw = Math.Max(8, (int)Math.Round(w * ss)), sh = Math.Max(8, (int)Math.Round(h * ss));
            using var small = new OffscreenCanvas(sw, sh);
            using var sctx = small.Get2DContext(new CanvasRenderingContext2DSettings { WillReadFrequently = true });
            // One region per candidate, so a slot's candidates are scored back to back and read back ONCE (was: a readback per
            // candidate plus a re-score of the winner - four GPU round trips a slot).
            int cand = candidatesPerSlot;
            using var smallRgba = accel.Allocate1D<int>((long)sw * sh * cand);
            using var partial = accel.Allocate1D<float>((long)sh * 3 * cand);
            using var stats = accel.Allocate1D<float>(3L * cand);

            const double eps = 1e-3;
            var signatures = new List<(float, float, float)>(count);
            for (int k = 0; k < count; k++)
            {
                double t0 = dur * k / count, t1 = dur * (k + 1) / count;
                var times = new double[cand];
                for (int j = 0; j < cand; j++)
                {
                    double t = times[j] = Math.Min(dur - eps, t0 + (t1 - t0) * (j + 0.5) / cand);
                    await SeekAsync(video, t);
                    if (t > 0.5 && video.CurrentTime < t * 0.5)
                        throw new InvalidOperationException($"video is not seekable here (asked for {t:F2} s, got {video.CurrentTime:F2} s)");
                    sctx.DrawImage(video, 0, 0, sw, sh);
                    Score(accel, sctx, sw, sh, j, smallRgba, partial, stats);
                }
                // CPU transfer: three sums per candidate (Laplacian, Laplacian^2, luma) - the only thing that leaves the GPU.
                var r = await stats.View.CopyToHostAsync();
                double n = Math.Max(1.0, (double)(sw - 2) * (sh - 2));
                int best = 0; double bestS = -1;
                for (int j = 0; j < cand; j++)
                {
                    double m = r[3 * j] / n, sc = r[3 * j + 1] / n - m * m;
                    if (sc > bestS) { bestS = sc; best = j; }
                }
                double bestT = times[best];
                // The winner's own sums identify the frame for the "decoder is not seeking" check below.
                signatures.Add((r[3 * best], r[3 * best + 1], r[3 * best + 2]));
                if (best != cand - 1) await SeekAsync(video, bestT);   // the last candidate is already on screen
                if (LogDisplayedFrameTimes) await LogDisplayedFrameAsync(video, k, bestT);
                if (converter != null)
                {
                    foreach (var v in await converter.ConvertAsync(video, W, H, $"frame_{k + 1:D4}"))
                        frames.Add(new Frame(v.Name, v.Jpeg, v.Size, v.Size, bestT, bestS, v.Rig));
                }
                else
                {
                    ctx.DrawImage(video, 0, 0, w, h);
                    var jpeg = await canvas.ConvertToBlob(new ConvertToBlobOptions { Type = "image/jpeg", Quality = 0.95f });
                    frames.Add(new Frame($"frame_{k + 1:D4}.jpg", jpeg, w, h, bestT, bestS));
                }
                progress?.Invoke(k + 1, count);
            }

            // Identical consecutive frames mean the decoder was not actually seeking - fail loudly rather than hand the
            // pipeline one picture 126 times (every pair matches completely and SfM runs out of memory).
            int same = 0;
            for (int i = 1; i < signatures.Count; i++) if (signatures[i] == signatures[i - 1]) same++;
            if (signatures.Count > 2 && same > signatures.Count / 2)
                throw new InvalidOperationException($"video frame extraction returned the same picture {same + 1} times - seeking did not update the frame");
            return frames;
        }
        catch
        {
            foreach (var f in frames) f.Jpeg.Dispose();
            throw;
        }
        finally
        {
            video.Src = null;
            video.Load();
            video.Remove();
            if (ownUrl != null) URL.RevokeObjectURL(ownUrl);
        }
    }

    /// <summary>Seek and wait for 'seeked'. MEASURED in this Chrome: the element already shows the sought frame then (waiting for
    /// requestVideoFrameCallback cost ~0.75 s a seek - it never fires for a frame already presented).</summary>
    /// <summary>
    /// <c>&amp;videoframetimes=1</c> (diagnostic): log, per slot, the presentation time of the frame the browser actually shows after the seek
    /// (requestVideoFrameCallback's mediaTime) - the frame an evaluation must compare against. A seek to t inside a frame interval may show
    /// either neighbour depending on the decoder; a pose check that assumes one rule can blame the pipeline for its own mapping.
    /// </summary>
    public static bool LogDisplayedFrameTimes { get; set; }

    /// <summary>Re-seek to <paramref name="t"/> (the same frame stays on screen) with a frame callback armed, and log its mediaTime.</summary>
    static async Task LogDisplayedFrameAsync(HTMLVideoElement video, int slot, double t)
    {
        if (!video.SupportsRequestVideoFrameCallback) { Console.WriteLine("[Video] displayed frame: requestVideoFrameCallback unsupported"); return; }
        var shown = new TaskCompletionSource<double>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var cb = new ActionCallback<double, VideoFrameMetadata>((now, meta) =>
        {
            using (meta) shown.TrySetResult(meta.MediaTime);
        });
        video.RequestVideoFrameCallback(cb);
        await SeekAsync(video, t);
        var done = await Task.WhenAny(shown.Task, Task.Delay(1500));
        Console.WriteLine($"[Video] slot {slot}: asked {t:F4} s, displayed frame mediaTime " +
            (done == shown.Task ? $"{shown.Task.Result:F4} s" : "n/a (no frame callback within 1.5 s)"));
    }

    static Task SeekAsync(HTMLVideoElement video, double t) => WhenAsync(video, loaded: false, () => video.CurrentTime = t, "");

    /// <summary>Run <paramref name="start"/> and wait for 'loadeddata' (or 'error') / 'seeked'.</summary>
    static async Task WhenAsync(HTMLVideoElement video, bool loaded, Action start, string url)
    {
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        void Ok(Event e) => done.TrySetResult();
        void Fail(Event e) => done.TrySetException(new InvalidOperationException($"video failed to load: {url}"));
        if (loaded) { video.OnLoadedData += Ok; video.OnError += Fail; } else video.OnSeeked += Ok;
        try
        {
            start();
            await done.Task;
        }
        finally
        {
            if (loaded) { video.OnLoadedData -= Ok; video.OnError -= Fail; } else video.OnSeeked -= Ok;
        }
    }

    /// <summary>
    /// Queue the sharpness sums of the small frame on <paramref name="sctx"/> into candidate slot <paramref name="j"/>: variance of the
    /// 4-neighbour Laplacian of its luma (0.299 r + 0.587 g + 0.114 b on 0..255, interior pixels) - high for crisp detail, low for motion
    /// blur. The frame goes canvas -> GPU from JS (no .NET bytes); nothing is read back here (the caller reads a slot's sums once).
    /// </summary>
    void Score(Accelerator accel, CanvasRenderingContext2D sctx, int sw, int sh, int j,
        MemoryBuffer1D<int, Stride1D.Dense> rgba, MemoryBuffer1D<float, Stride1D.Dense> partial, MemoryBuffer1D<float, Stride1D.Dense> stats)
    {
        long px = (long)sw * sh;
        var region = rgba.View.SubView(j * px, px);
        // JS -> GPU into this candidate's region (SpawnDev.ILGPU CopyFromJS: no .NET crossing; byte offset into the buffer).
        var browserBuffer = rgba.Buffer as IBrowserMemoryBuffer
            ?? throw new InvalidOperationException("the sharpness buffer is not a browser GPU buffer");
        using (var image = sctx.GetImageData(0, 0, sw, sh))
        using (var pixels = image.Data)
            browserBuffer.CopyFromJS(pixels, j * px * sizeof(int));
        _rows ??= accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(RowSumsKernel);
        _total ??= accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(TotalKernel);
        var rows = partial.View.SubView(j * 3L * sh, 3L * sh);
        _rows(sh, region, rows, sw, sh);
        _total(1, rows, stats.View.SubView(3L * j, 3), sh);
    }

    static float Luma(int p) => 0.299f * (p & 0xFF) + 0.587f * ((p >> 8) & 0xFF) + 0.114f * ((p >> 16) & 0xFF);

    /// <summary>One thread per row: that row's Laplacian sum and sum of squares (interior rows and columns) and its luma sum.</summary>
    static void RowSumsKernel(Index1D r, ArrayView1D<int, Stride1D.Dense> rgba, ArrayView1D<float, Stride1D.Dense> partial, int w, int h)
    {
        float sum = 0, sum2 = 0, luma = 0;
        int row = r * w;
        for (int c = 0; c < w; c++) luma += Luma(rgba[row + c]);
        if (r > 0 && r < h - 1)
            for (int c = 1; c < w - 1; c++)
            {
                int i = row + c;
                float l = Luma(rgba[i - 1]) + Luma(rgba[i + 1]) + Luma(rgba[i - w]) + Luma(rgba[i + w]) - 4f * Luma(rgba[i]);
                sum += l; sum2 += l * l;
            }
        partial[r * 3] = sum; partial[r * 3 + 1] = sum2; partial[r * 3 + 2] = luma;
    }

    static void TotalKernel(Index1D i, ArrayView1D<float, Stride1D.Dense> partial, ArrayView1D<float, Stride1D.Dense> stats, int h)
    {
        float a = 0, b = 0, c = 0;
        for (int r = 0; r < h; r++) { a += partial[r * 3]; b += partial[r * 3 + 1]; c += partial[r * 3 + 2]; }
        stats[0] = a; stats[1] = b; stats[2] = c;
    }
}

/// <summary>
/// Video frames by URL-like key (<c>video-frame:name</c>), so a frame can be fetched again as a training target
/// long after import, like a dataset photo is by URL. A <c>blob:</c> URL would do the same job, but HttpClient
/// does not accept that scheme.
/// </summary>
public static class VideoFrameStore
{
    public const string Prefix = "video-frame:";
    // JS Blobs (the canvas JPEGs), never .NET bytes (Rule 4).
    static readonly ConcurrentDictionary<string, Blob> Frames = new();

    /// <summary>Takes ownership of <paramref name="jpeg"/> (disposed by <see cref="Clear"/>).</summary>
    public static string Put(string name, Blob jpeg)
    {
        string key = Prefix + name;
        if (Frames.TryGetValue(key, out var old)) old.Dispose();
        Frames[key] = jpeg;
        return key;
    }

    /// <summary>A new Blob over the stored frame (Slice: the same browser data, no copy) that the caller disposes; null if absent.</summary>
    public static Blob? Open(string key) => Frames.TryGetValue(key, out var b) ? b.Slice(0, b.Size, "image/jpeg") : null;

    public static void Clear()
    {
        foreach (var b in Frames.Values) b.Dispose();
        Frames.Clear();
    }
}
