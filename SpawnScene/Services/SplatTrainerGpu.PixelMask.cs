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

    GPUComputePipeline? _maskRender, _maskGrad;
    MemoryBuffer1D<float, Stride1D.Dense>? _pixW;   // 1 per pixel: the working view's weight (alpha / 255)
    GPUBuffer? _maskDims;                            // its own: the loss writes _lossDimsBuf just before L1
    bool _maskBuilt;

    /// <summary>Whether this trainer weights its loss by the target's alpha (set when the pipelines are built).</summary>
    public bool PixelMaskActive => _maskBuilt;

    void BuildPixelMask()
    {
        _maskBuilt = PixelMask;
        if (!_maskBuilt) return;
        _maskRender = MakePipeline(MaskRenderWgsl, "mask_render");
        _maskGrad = MakePipeline(MaskGradWgsl, "mask_grad");
        _maskDims ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 16, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        Console.WriteLine("[Trainer] pixel mask: the target's alpha weights the loss");
    }

    /// <summary>The unpack shader: the plain one, or (pixel mask) the one that also writes the weight and pre-multiplies the photo.</summary>
    string UnpackTargetSource() => PixelMask ? UnpackTargetMaskedWgsl : SplatTrainerShaders.UnpackTarget;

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
    GPUBindGroupEntry[] UnpackMaskExtra()
    {
        if (!_maskBuilt) return System.Array.Empty<GPUBindGroupEntry>();
        EnsurePixelWeights();
        return new[] { Buf(3, _pixW!.GetGPUBuffer()!) };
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
    }

    const string UnpackTargetMaskedWgsl = @"
@group(0) @binding(0) var<storage, read>       src  : array<u32>;   // packed RGBA, one per pixel
@group(0) @binding(1) var<storage, read_write> dst  : array<f32>;   // one frame of float RGB
@group(0) @binding(2) var<uniform>             dims : vec4<u32>;    // x=pixels y=dstOff z=srcOff
@group(0) @binding(3) var<storage, read_write> wout : array<f32>;   // the frame's weight: alpha / 255 (SplatTrainerGpu.PixelMask)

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
    if (dims.y == 0u) { wout[p] = f32((v >> 24u) & 255u) / 255.0; }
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
