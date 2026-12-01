using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// Per-pixel loss mask (<c>&amp;pixelmask=1</c>, opt-in): the photo's ALPHA is a weight w in [0, 1] per pixel, so a pixel that must not
/// supervise the scene (the operator under a 360 camera's stick, a passer-by) sets w = 0 when the photo is drawn into the target stack.
/// As gsplat / nerfstudio mask a loss: both the photo and the render are multiplied by w before L1 and D-SSIM, and dL/d(pixel) is
/// multiplied by w after them (the chain rule through render x w), so a masked pixel contributes no loss and no gradient. Photos without
/// alpha (every JPEG) are w = 1 everywhere: the mask changes nothing until a mask is drawn into the alpha.
/// The weight costs no memory in the stack (the RGBA8 target's alpha byte was unused) and one float a pixel for the working view.
/// TrainerGate "pixel mask": targets that differ ONLY under the mask give bit-identical gradients; without the mask they differ (red check).
/// </summary>
public sealed partial class SplatTrainerGpu
{
    /// <summary><c>&amp;pixelmask=1</c>: the target's alpha weights the loss (read when the pipelines are built).</summary>
    public static bool PixelMask { get; set; }

    /// <summary>
    /// <c>&amp;nadirmask=D</c> (implies the pixel mask): a 360 view's pixels within D degrees of its panorama's straight-down direction
    /// get weight 0 (<see cref="NadirMask"/>), multiplied into the alpha weight. 0 = off. Needs <see cref="SetViewPanoMatrices"/>.
    /// </summary>
    public static float NadirMaskDeg { get; set; }

    float[]?[]? _viewPano;   // per training view: pano_from_pixel at the trainer's resolution (NadirMask.PanoFromPixel), null = no cap
    GPUBuffer? _nadirBuf;    // 4 x vec4: the current view's three matrix rows, then (enabled, cos lo, cos hi, width)

    /// <summary>
    /// The views' pano_from_pixel matrices (<see cref="NadirMask.PanoFromPixel"/> of each camera scaled to the trainer's resolution), indexed
    /// like the target stack's views; a null entry (an ordinary photo) is not capped. Used when <see cref="NadirMaskDeg"/> &gt; 0.
    /// </summary>
    public void SetViewPanoMatrices(IReadOnlyList<float[]?>? matrices) => _viewPano = matrices?.ToArray();

    /// <summary>The working view's weights (tests: the TrainerGate's nadir case reads what the masked unpack wrote).</summary>
    public async Task<float[]> ReadPixelWeightsAsync()
    {
        if (!_maskBuilt) throw new InvalidOperationException("pixel mask is off (&pixelmask=1)");
        await _gpu.WebGPUAccelerator.SynchronizeAsync();
        return await _pixW!.CopyToHostAsync<float>(0, (long)_width * _height);
    }

    /// <summary>The nadir uniform for <paramref name="viewIndex"/> (a view index, not a streamed slot), before its unpack.</summary>
    void WriteNadirFor(int viewIndex)
    {
        _nadirBuf ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 64, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        var m = NadirMaskDeg > 0 && _viewPano != null && viewIndex >= 0 && viewIndex < _viewPano.Length ? _viewPano[viewIndex] : null;
        if (m == null) { WriteVec4(_nadirBuf, 0, 0, 0, 0, 48); return; }
        var (lo, hi) = NadirMask.Cosines(NadirMaskDeg);
        WriteVec4(_nadirBuf, m[0], m[1], m[2], 0, 0);
        WriteVec4(_nadirBuf, m[3], m[4], m[5], 0, 16);
        WriteVec4(_nadirBuf, m[6], m[7], m[8], 0, 32);
        WriteVec4(_nadirBuf, 1f, lo, hi, _width, 48);
    }

    GPUComputePipeline? _maskRender, _maskGrad;
    MemoryBuffer1D<float, Stride1D.Dense>? _pixW;   // 1 per pixel: the working view's weight (alpha / 255)
    GPUBuffer? _maskDims;                            // its own: the loss writes _lossDimsBuf just before L1
    bool _maskBuilt;

    /// <summary>Whether this trainer weights its loss by the target's alpha (set when the pipelines are built).</summary>
    public bool PixelMaskActive => _maskBuilt;

    void BuildPixelMask()
    {
        _maskBuilt = PixelMask || NadirMaskDeg > 0;
        if (!_maskBuilt) return;
        _maskRender = MakePipeline(MaskRenderWgsl, "mask_render");
        _maskGrad = MakePipeline(MaskGradWgsl, "mask_grad");
        _maskDims ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 16, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        Console.WriteLine("[Trainer] pixel mask: the target's alpha weights the loss" +
            (NadirMaskDeg > 0 ? $", times a nadir cap of {NadirMaskDeg:G4} deg on 360 views (NadirMask)" : ""));
    }

    /// <summary>The unpack shader: the plain one, or (pixel mask) the one that also writes the weight and pre-multiplies the photo.</summary>
    string UnpackTargetSource() => PixelMask || NadirMaskDeg > 0 ? UnpackTargetMaskedWgsl : SplatTrainerShaders.UnpackTarget;

    void EnsurePixelWeights()
    {
        long pixels = (long)_width * _height;
        if (_pixW == null || _pixW.Length < pixels)
        {
            _pixW?.Dispose();
            _pixW = _gpu.WebGPUAccelerator.Allocate1D<float>(pixels);
            // Weight 1 until a view writes its own: a float target set without weights must not read as fully masked.
            var ones = new float[pixels];
            System.Array.Fill(ones, 1f);
            _pixW.CopyFromCPU(ones);
        }
    }

    /// <summary>The extra binding of the masked unpack (its weight output).</summary>
    GPUBindGroupEntry[] UnpackMaskExtra(int viewIndex)
    {
        if (!_maskBuilt) return System.Array.Empty<GPUBindGroupEntry>();
        EnsurePixelWeights();
        WriteNadirFor(viewIndex);
        return new[] { Buf(3, _pixW!.GetGPUBuffer()!), Buf(4, _nadirBuf!) };
    }

    /// <summary>
    /// Set the working view's weights directly (tests, and a target uploaded as floats by <see cref="SetTarget"/>, which carries no
    /// alpha): <paramref name="weights"/> is one value a pixel; the float target is NOT pre-multiplied here, the loss passes do it.
    /// </summary>
    public void SetTargetWeights(float[] weights)
    {
        if (!_maskBuilt) throw new InvalidOperationException("pixel mask is off (&pixelmask=1)");
        if (weights.Length != _width * _height) throw new ArgumentException($"weights is {weights.Length}, expected {_width * _height}");
        EnsurePixelWeights();
        _pixW!.CopyFromCPU(weights);
    }

    /// <summary>Before the loss: render x w and photo x w (the photo again, so a float target set without the masked unpack is masked too).</summary>
    void DispatchMaskRender(int pixels)
    {
        EnsurePixelWeights();
        WriteU32x4(_maskDims!, (uint)pixels, 0u, 0u, 0u);
        DispatchLinear(_maskRender!, pixels, new[]
        {
            Buf(0, _outColour!.GetGPUBuffer()!), Buf(1, _target!.GetGPUBuffer()!), Buf(2, _pixW!.GetGPUBuffer()!), Buf(3, _maskDims!),
        }, groupSize: 256);
    }

    /// <summary>After L1 and D-SSIM: dL/d(pixel) x w.</summary>
    void DispatchMaskGrad(int pixels)
    {
        WriteU32x4(_maskDims!, (uint)pixels, 0u, 0u, 0u);
        DispatchLinear(_maskGrad!, pixels, new[]
        {
            Buf(0, _dLdPix!.GetGPUBuffer()!), Buf(1, _pixW!.GetGPUBuffer()!), Buf(2, _maskDims!),
        }, groupSize: 256);
    }

    void DisposePixelMask()
    {
        _pixW?.Dispose(); _pixW = null;
        _maskRender?.Dispose(); _maskGrad?.Dispose(); _maskDims?.Destroy(); _maskDims?.Dispose();
        _nadirBuf?.Destroy(); _nadirBuf?.Dispose(); _nadirBuf = null;
    }

    const string UnpackTargetMaskedWgsl = @"
@group(0) @binding(0) var<storage, read>       src  : array<u32>;   // packed RGBA, one per pixel
@group(0) @binding(1) var<storage, read_write> dst  : array<f32>;   // one frame of float RGB
@group(0) @binding(2) var<uniform>             dims : vec4<u32>;    // x=pixels y=dstOff z=srcOff
@group(0) @binding(3) var<storage, read_write> wout : array<f32>;   // the frame's weight: alpha / 255 (SplatTrainerGpu.PixelMask)
@group(0) @binding(4) var<uniform>             nad  : array<vec4<f32>, 4>;   // pano_from_pixel rows; (enabled, cos lo, cos hi, width) - NadirMask

@compute @workgroup_size(64)
fn unpack_target(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= dims.x) { return; }
    let v = src[dims.z + p];
    let o = dims.y + p * 3u;
    // The photo stays unweighted here (scores and dumps read it); mask_render multiplies it by w before the loss.
    dst[o + 0u] = f32(v & 255u) / 255.0;
    dst[o + 1u] = f32((v >> 8u) & 255u) / 255.0;
    dst[o + 2u] = f32((v >> 16u) & 255u) / 255.0;
    if (dims.y == 0u) {
        var k = f32((v >> 24u) & 255u) / 255.0;
        if (nad[3].x > 0.5) {
            // Nadir cap (NadirMask.Weight is the host oracle): the pixel's ray in its panorama, its cosine to straight down (+y).
            let wd = u32(nad[3].w);
            let q = vec3<f32>(f32(p % wd) + 0.5, f32(p / wd) + 0.5, 1.0);
            let d = vec3<f32>(dot(nad[0].xyz, q), dot(nad[1].xyz, q), dot(nad[2].xyz, q));
            let c = d.y / sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            let t = clamp((c - nad[3].y) / (nad[3].z - nad[3].y), 0.0, 1.0);
            k = k * (1.0 - t * t * (3.0 - 2.0 * t));
        }
        wout[p] = k;
    }
}
";

    const string MaskRenderWgsl = @"
@group(0) @binding(0) var<storage, read_write> render : array<f32>;   // 3 per pixel
@group(0) @binding(1) var<storage, read_write> photo  : array<f32>;   // 3 per pixel (the working target)
@group(0) @binding(2) var<storage, read>       w      : array<f32>;   // 1 per pixel
@group(0) @binding(3) var<uniform>             dims   : vec4<u32>;    // x = pixels

@compute @workgroup_size(256)
fn mask_render(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= dims.x) { return; }
    let k = w[p];
    for (var c = 0u; c < 3u; c = c + 1u) {
        render[p * 3u + c] = render[p * 3u + c] * k;
        photo[p * 3u + c] = photo[p * 3u + c] * k;
    }
}
";

    const string MaskGradWgsl = @"
@group(0) @binding(0) var<storage, read_write> dl : array<f32>;   // 3 per pixel: dL/d(pixel)
@group(0) @binding(1) var<storage, read>       w  : array<f32>;   // 1 per pixel
@group(0) @binding(2) var<uniform>             dims : vec4<u32>;  // x = pixels

@compute @workgroup_size(256)
fn mask_grad(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= dims.x) { return; }
    let k = w[p];
    for (var c = 0u; c < 3u; c = c + 1u) { dl[p * 3u + c] = dl[p * 3u + c] * k; }
}
";
}
