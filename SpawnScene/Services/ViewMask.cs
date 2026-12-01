using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnScene.Services;

/// <summary>
/// Per-view "something that is not the scene is here" masks (Plans/operator-masking.md): SAM 2's own 256 x 256 low-res mask of each
/// training view, kept on the GPU as one byte a pixel (p x 255; 64 KB a view, 15.7 MB for 240 views) and sampled bilinearly by the
/// masked unpack (SplatTrainerGpu.PixelMask), which multiplies the loss weight by (1 - p). Kept outside the target stack, so a streamed
/// stack's re-upload cannot erase it, and needing no mask files (360 views are JPEGs, which have no alpha).
///
/// This class is the host oracle of the shader's sampling (<see cref="Sample"/>; the TrainerGate "view mask" case compares) and holds
/// the ILGPU kernel that folds a SAM logit map into a view's mask (<see cref="AddLogits"/>: max of the probabilities, so several prompts
/// on one view - one per person box - add up).
/// </summary>
public static class ViewMask
{
    /// <summary>The mask side (SAM 2's low-res mask, <c>Sam2Segmenter.MaskSize</c>).</summary>
    public const int Size = 256;
    /// <summary>Bytes (= pixels) a view; also the per-view stride of the store.</summary>
    public const int PixelsPerView = Size * Size;
    /// <summary>u32 words a view (four bytes each).</summary>
    public const int WordsPerView = PixelsPerView / 4;

    /// <summary>
    /// The mask value at pixel (<paramref name="x"/>, <paramref name="y"/>) of a <paramref name="width"/> x <paramref name="height"/>
    /// view, in [0, 1]: bilinear on the 256 x 256 bytes with half-pixel centres (as SAM's own upsampling, align_corners = false), edges
    /// clamped - exactly the shader's arithmetic, in float.
    /// </summary>
    public static float Sample(byte[] mask, int x, int y, int width, int height)
    {
        float fx = (x + 0.5f) * Size / width - 0.5f, fy = (y + 0.5f) * Size / height - 0.5f;
        fx = Math.Clamp(fx, 0f, Size - 1f); fy = Math.Clamp(fy, 0f, Size - 1f);
        int x0 = (int)MathF.Floor(fx), y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, Size - 1), y1 = Math.Min(y0 + 1, Size - 1);
        float tx = fx - x0, ty = fy - y0;
        float a = mask[y0 * Size + x0], b = mask[y0 * Size + x1], c = mask[y1 * Size + x0], d = mask[y1 * Size + x1];
        float top = a + (b - a) * tx, bot = c + (d - c) * tx;
        return (top + (bot - top) * ty) / 255f;
    }

    /// <summary>The byte a logit becomes (sigmoid, x 255, rounded) - the kernel's arithmetic, for tests.</summary>
    public static byte ToByte(float logit) => (byte)Math.Min(255u, (uint)(255f * (1f / (1f + MathF.Exp(-logit))) + 0.5f));

    static Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, int>? _add;
    static Accelerator? _loadedFor;

    /// <summary>
    /// Fold <paramref name="logits"/> (one 256 x 256 plane of SAM's low-res logits, row-major) into view <paramref name="view"/> of
    /// <paramref name="store"/>: each byte becomes max(itself, sigmoid(logit) x 255). One thread per u32 word (four pixels), so no two
    /// threads write the same word.
    /// </summary>
    public static void AddLogits(Accelerator a, ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<uint, Stride1D.Dense> store, int view)
    {
        if (!ReferenceEquals(_loadedFor, a)) { _add = null; _loadedFor = a; }
        _add ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, int>(AddKernel);
        _add(WordsPerView, logits, store, view * WordsPerView);
    }

    static void AddKernel(Index1D i, ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<uint, Stride1D.Dense> store, int wordOffset)
    {
        uint word = store[wordOffset + i];
        uint result = 0;
        for (int k = 0; k < 4; k++)
        {
            float p = 1f / (1f + XMath.Exp(-logits[i * 4 + k]));
            uint b = XMath.Min(255u, (uint)(255f * p + 0.5f));
            uint old = (word >> (k * 8)) & 255u;
            result |= XMath.Max(old, b) << (k * 8);
        }
        store[wordOffset + i] = result;
    }
}
