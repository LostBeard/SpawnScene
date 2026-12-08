using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnScene.Services;

/// <summary>
/// Two opacities per splat (&amp;dualopacity=1, TJ 2026-12-07 "go for two-opacity"; after StableGS, arXiv 2503.18458, paper only):
/// the rendered opacity is alpha x alpha'. The depth terms (free space, solid surface - SplatTrainerGpu.FreeSpace) reach ONLY the
/// geometric opacity alpha; the photometric loss reaches both. Where a depth map is wrong (a bright window behind a rack, Kitchen
/// 2026-12-07: &amp;solid=0.3 cost 31.54 -> 29.68 dB held out) the photos can keep what is SEEN right through alpha' while alpha
/// takes the prior; where the photos do not care (an out-of-focus room) alpha' stays near its start and the prior shows.
/// <para>
/// Not StableGS's second raster: the depth terms are measured on the one rendered image (as without this mode) and only their
/// gradient is routed. Per step, a two-walk pass (<see cref="DepthOpacityGradSource"/>, the census's walk rules) computes D, the
/// depth terms' share of each splat's dL/d(rendered opacity); the backward's total minus D is the photometric share P. Then
/// dL/d alpha = total x alpha' and dL/d alpha' = P x alpha (both through the logit). The packed row's opacity stays the RENDERED
/// one, so the viewer, the census, densify and the save are unchanged; alpha' rides through densify (children inherit it) and
/// alpha is re-derived as rendered / alpha' after every densify or reset.
/// </para>
/// </summary>
public sealed partial class SplatTrainerGpu
{
    /// <summary>Build and run the two-opacity mode (read when buffers are sized). &amp;dualopacity=1.</summary>
    public static bool DualOpacity { get; set; }

    /// <summary>alpha' at the start of training (and for any splat that has none yet). The paper gives no value.</summary>
    public static float AppearanceOpacityInit { get; set; } = 0.95f;

    MemoryBuffer1D<float, Stride1D.Dense>? _appLogit;     // 1 per splat: alpha' logit (carried from the parent)
    MemoryBuffer1D<float, Stride1D.Dense>? _appMoments;   // 2 per splat: Adam m, v of the alpha' logit (carried)
    MemoryBuffer1D<int, Stride1D.Dense>? _depthOpGrad;    // 1 per splat: f32 bits, D (cleared every step)
    GPUComputePipeline? _dualSeed, _depthOpGradPipe, _adamDual;
    GPUBuffer? _dualCfgBuf;

    /// <summary>True when this trainer runs the mode (its banks exist).</summary>
    public bool DualOpacityActive => _appLogit != null;

    /// <summary>Allocate the alpha' banks for <paramref name="splatCount"/> when the mode is on and they were not carried.</summary>
    void EnsureDualBanks(int splatCount, bool carried)
    {
        var accel = _gpu.WebGPUAccelerator;
        _depthOpGrad?.Dispose();
        _depthOpGrad = null;
        if (!DualOpacity) return;
        _depthOpGrad = accel.Allocate1D<int>(splatCount);
        if (carried && _appLogit != null && _appMoments != null) return;
        _appLogit?.Dispose(); _appMoments?.Dispose();
        _appLogit = accel.Allocate1D<float>(splatCount);
        _appMoments = accel.Allocate1D<float>((long)splatCount * 2);
        _appMoments.MemSetToZero();
        _dualNeedsInit = true;
    }
    bool _dualNeedsInit;

    /// <summary>
    /// After InitLogits: alpha = rendered / alpha' (clamped into (0, 1)), and on a fresh start alpha' = <see cref="AppearanceOpacityInit"/>
    /// for every splat (moments zeroed).
    /// </summary>
    void DualSeed(MemoryBuffer1D<float, Stride1D.Dense> splatBuf, int splatCount, bool freshStart)
    {
        if (_appLogit == null) return;
        _dualSeed ??= MakePipeline(DualSeedSource, "dual_seed");
        _dualCfgBuf ??= _device!.CreateBuffer(new GPUBufferDescriptor { Size = 16, Usage = GPUBufferUsage.Uniform | GPUBufferUsage.CopyDst });
        bool init = freshStart || _dualNeedsInit;
        if (init) _appMoments!.MemSetToZero();
        float a0 = Math.Clamp(AppearanceOpacityInit, 0.01f, 0.999f);
        WriteVec4(_dualCfgBuf, splatCount, MathF.Log(a0 / (1f - a0)), init ? 1f : 0f, 0f);
        _gpu.WebGPUAccelerator.FlushPendingCommands();
        DispatchLinear(_dualSeed, splatCount, new[]
        {
            Buf(0, splatBuf.GetGPUBuffer()!), Buf(1, _opacityLogit!.GetGPUBuffer()!), Buf(2, _appLogit.GetGPUBuffer()!), Buf(3, _dualCfgBuf),
        });
        _dualNeedsInit = false;
    }

    /// <summary>The depth terms' share D of every splat's opacity gradient, for this step's view (after the backward).</summary>
    void DispatchDepthOpacityGrad(MemoryBuffer1D<float, Stride1D.Dense> splatBuf)
    {
        if (_depthOpGrad == null || _freePx == null) return;
        _depthOpGradPipe ??= MakePipeline(DepthOpacityGradSource, "depth_opacity_grad");
        Dispatch(_depthOpGradPipe, _tilesX, _tilesY, new[]
        {
            Buf(0, _uniformBuf!), Buf(1, splatBuf.GetGPUBuffer()!), Buf(2, _ranges!.GetGPUBuffer()!), Buf(3, _values!.GetGPUBuffer()!),
            Buf(4, _depthOpGrad.GetGPUBuffer()!), Buf(5, _freePx.GetGPUBuffer()!), Buf(11, _splatColour!.GetGPUBuffer()!),
        });
    }

    /// <summary>Colour + both opacities (the Adam step with the cfg / flags already written).</summary>
    void DispatchAdamDual(GPUBuffer splatGpu, int splatCount)
    {
        _adamDual ??= MakePipeline(AdamDualSource, "adam_step");
        DispatchLinear(_adamDual, splatCount, new[]
        {
            Buf(0, splatGpu), Buf(1, _gradFixed!.GetGPUBuffer()!),
            Buf(2, _opacityLogit!.GetGPUBuffer()!), Buf(3, _adamM!.GetGPUBuffer()!),
            Buf(4, _adamV!.GetGPUBuffer()!), Buf(5, _adamCfgBuf!), Buf(6, _adamFlagsBuf!),
            Buf(7, _appLogit!.GetGPUBuffer()!), Buf(8, _appMoments!.GetGPUBuffer()!), Buf(9, _depthOpGrad!.GetGPUBuffer()!),
        });
    }

    /// <summary>Gate / diagnostics: alpha' and the geometric alpha of every splat (CPU transfer at gate scale).</summary>
    public async Task<(float[] Alpha, float[] AlphaApp)> ReadDualOpacitiesAsync(int splatCount)
    {
        var l = await _opacityLogit!.CopyToHostAsync<float>(0, splatCount);
        var a = await _appLogit!.CopyToHostAsync<float>(0, splatCount);
        static float S(float x) => 1f / (1f + MathF.Exp(-x));
        return (l.Select(S).ToArray(), a.Select(S).ToArray());
    }

    /// <summary>Gate: the last step's D per splat (f32 bits). CPU transfer at gate scale.</summary>
    public async Task<float[]> ReadDepthOpacityGradAsync(int splatCount)
    {
        var raw = await _depthOpGrad!.CopyToHostAsync<int>(0, splatCount);
        return raw.Select(BitConverter.Int32BitsToSingle).ToArray();
    }

    void DisposeDualBanks(bool keepOptimizerRows)
    {
        _depthOpGrad?.Dispose(); _depthOpGrad = null;
        if (keepOptimizerRows) return;
        _appLogit?.Dispose(); _appLogit = null;
        _appMoments?.Dispose(); _appMoments = null;
    }

    const string DualSeedSource = @"
@group(0) @binding(0) var<storage, read>       splats : array<f32>;          // 14 per splat; [9] = rendered opacity
@group(0) @binding(1) var<storage, read_write> opacity_logit : array<f32>;   // alpha logit (written)
@group(0) @binding(2) var<storage, read_write> app_logit : array<f32>;       // alpha' logit
@group(0) @binding(3) var<uniform>             cfg : vec4<f32>;              // x count, y alpha' init logit, z 1 = fresh start

@compute @workgroup_size(256)
fn dual_seed(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= u32(cfg.x)) { return; }
    if (cfg.z > 0.5) { app_logit[i] = cfg.y; }
    let ap = 1.0 / (1.0 + exp(-app_logit[i]));
    let a = clamp(splats[i * 14u + 9u] / max(ap, 1e-6), 1e-6, 1.0 - 1e-6);
    opacity_logit[i] = log(a / (1.0 - a));
}
";

    /// <summary>
    /// D per splat for one view: the free-space and solid-surface terms' dL/d(rendered opacity), summed over pixels with the
    /// backward's own walk rules (MIN_ALPHA skip, MIN_T stop, the alpha clamp: a clamped alpha has no opacity gradient). Walk 0
    /// finds T after the last splat in front of the photo's surface (T_f), after the last splat nearer than the far threshold
    /// (T_s), and T_final; walk 1 credits each splat g x dL/d alpha, exactly the //FREE: terms of raster_backward.
    /// </summary>
    static string DepthOpacityGradSource => SplatTrainerShaders.Common + @"
@group(0) @binding(2) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values : array<u32>;
@group(0) @binding(4) var<storage, read_write> dgrad : array<atomic<u32>>;   // f32 bits per splat
@group(0) @binding(5) var<storage, read> free_px : array<f32>;              // 4 per pixel: front 1/z, free weight, far 1/z, solid weight
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;

fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}

fn dgrad_add(i : u32, v : f32) {
    var old = atomicLoad(&dgrad[i]);
    loop {
        let r = atomicCompareExchangeWeak(&dgrad[i], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}

var<workgroup> sh_centre : array<vec2<f32>, 256>;
var<workgroup> sh_conic  : array<vec3<f32>, 256>;
var<workgroup> sh_opacity: array<f32, 256>;
var<workgroup> sh_depth  : array<f32, 256>;
var<workgroup> sh_index  : array<u32, 256>;
// Walk 1 sums each key's contributions over the tile's 256 pixels (tree reduction, the backward's pattern) and adds ONCE per key
// per tile: the first version added per pixel with a global CAS loop and ran Kitchen at 4.5 it/s instead of ~48 (2026-12-07).
var<workgroup> red : array<f32, 256>;
var<workgroup> any_flag : atomic<u32>;
var<workgroup> any_plain : u32;

@compute @workgroup_size(16, 16, 1)
fn depth_opacity_grad(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let tile = wg.y * u.tiles.x + wg.x;
    let px = wg.x * TILE + (li % TILE);
    let py = wg.y * TILE + (li / TILE);
    let inside = px < u32(u.viewport.x) && py < u32(u.viewport.y);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let range = ranges[tile];

    var free_thr = 0.0;
    var free_w = 0.0;
    var solid_thr = 0.0;
    var solid_w = 0.0;
    if (inside) {
        let o = py * u32(u.viewport.x) + px;
        free_thr = free_px[o * 4u];
        free_w = free_px[o * 4u + 1u];
        solid_thr = free_px[o * 4u + 2u];
        solid_w = free_px[o * 4u + 3u];
    }
    let any_term = inside && ((free_thr > 0.0 && free_w != 0.0) || solid_w != 0.0);

    var t_f = -1.0;      // T after the last splat in front of the photo's surface
    var t_s = -1.0;      // T after the last splat nearer than the far threshold
    var t_final = 1.0;
    for (var walk = 0u; walk < 2u; walk = walk + 1u) {
        var t = 1.0;
        var done = !any_term;
        // Cover mode (free weight < 0): the free term scaled by the opacity behind the splats in front, B = 1 - T_final / T_f.
        var b = 1.0;
        if (walk == 1u && free_w < 0.0 && t_f > 0.0) { b = clamp(1.0 - t_final / max(t_f, 1e-6), 0.0, 1.0); }
        var base = range.x;
        loop {
            if (base >= range.y) { break; }
            let batch = min(256u, range.y - base);
            if (li < batch) {
                let idx = values[base + li];
                let p = project(idx);
                sh_centre[li] = p.centre;
                sh_conic[li] = p.conic;
                sh_opacity[li] = select(0.0, p.opacity, p.valid);
                sh_depth[li] = p.depth;
                sh_index[li] = idx;
            }
            workgroupBarrier();
            if (walk == 0u) {
                if (!done) {
                    for (var k = 0u; k < batch; k = k + 1u) {
                        let g = splat_weight(sh_conic[k], sh_centre[k], pixel);
                        if (g <= 0.0) { continue; }
                        let alpha = min(MAX_ALPHA, sh_opacity[k] * g);
                        if (alpha < MIN_ALPHA) { continue; }
                        let test_t = t * (1.0 - alpha);
                        if (test_t < MIN_T) { done = true; break; }
                        let z = sh_depth[k];
                        if (free_thr > 0.0 && z > 0.0 && 1.0 / z > free_thr) { t_f = test_t; }
                        if (solid_w != 0.0 && z > 0.0 && 1.0 / z >= solid_thr) { t_s = test_t; }
                        t = test_t;
                    }
                }
            } else {
                // Uniform loop over the batch (every thread reaches every barrier); a thread past its own stop adds 0.
                for (var k = 0u; k < batch; k = k + 1u) {
                    var c = 0.0;
                    if (!done) {
                        let g = splat_weight(sh_conic[k], sh_centre[k], pixel);
                        let raw_alpha = sh_opacity[k] * g;
                        let alpha = min(MAX_ALPHA, raw_alpha);
                        let hit = g > 0.0 && alpha >= MIN_ALPHA;
                        let test_t = t * (1.0 - alpha);
                        if (hit && test_t < MIN_T) { done = true; }
                        if (hit && !done) {
                            let z = sh_depth[k];
                            let front = free_thr > 0.0 && z > 0.0 && 1.0 / z > free_thr;
                            let near_far = solid_w != 0.0 && z > 0.0 && 1.0 / z >= solid_thr;
                            var dl = 0.0;
                            if (front && t_f > 0.0) { dl = dl + abs(free_w) * b * t_f / max(1.0 - alpha, 1e-4); }
                            if (near_far && t_s > 0.0) { dl = dl - abs(solid_w) * t_s / max(1.0 - alpha, 1e-4); }
                            if (raw_alpha < MAX_ALPHA) { c = g * dl; }
                            t = test_t;
                        }
                    }
                    if (li == 0u) { atomicStore(&any_flag, 0u); }
                    workgroupBarrier();
                    if (c != 0.0) { atomicOr(&any_flag, 1u); }
                    red[li] = c;
                    workgroupBarrier();
                    if (li == 0u) { any_plain = atomicLoad(&any_flag); }
                    let any_c = workgroupUniformLoad(&any_plain);
                    if (any_c != 0u) {
                        var stride = 128u;
                        loop {
                            if (stride == 0u) { break; }
                            if (li < stride) { red[li] = red[li] + red[li + stride]; }
                            workgroupBarrier();
                            stride = stride / 2u;
                        }
                        if (li == 0u) { dgrad_add(sh_index[k], red[0]); }
                    }
                    workgroupBarrier();
                }
            }
            workgroupBarrier();
            base = base + batch;
        }
        if (walk == 0u) { t_final = t; }
    }
}
";

    /// <summary>adam_step (SplatTrainerShaders.AdamStep) with the opacity split: rendered = sigmoid(alpha logit) x sigmoid(alpha' logit).</summary>
    static string AdamDualSource => CheckedAdamDual(SplatTrainerShaders.AdamStep
        .Replace("@group(0) @binding(6) var<uniform>             flags      : vec4<f32>;        // x=skip zero-gradient splats, y=opacity reg / N",
            "@group(0) @binding(6) var<uniform>             flags      : vec4<f32>;        // x=skip zero-gradient splats, y=opacity reg / N\n" +
            "@group(0) @binding(7) var<storage, read_write> app_logit  : array<f32>;       // alpha' logit\n" +
            "@group(0) @binding(8) var<storage, read_write> app_mom    : array<f32>;       // 2 per splat: m, v\n" +
            "@group(0) @binding(9) var<storage, read>       depth_grad : array<u32>;       // D, f32 bits")
        .Replace(@"    // Opacity, optimised in logit space.
    let a = splats[o + 9u];
    let g_op = bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + 3u]);
    // MCMC's opacity regulariser (gsplat opacity_reg * mean(sigmoid(logit))): flags.y = reg / splat count.
    let g_logit = (g_op + flags.y) * a * (1.0 - a);
    var m3 = adam_m[i * ADAM_SLOTS + 3u];
    var v3 = adam_v[i * ADAM_SLOTS + 3u];
    let new_logit = adam(opacity_logit[i], g_logit, cfg.y, step, &m3, &v3);
    adam_m[i * ADAM_SLOTS + 3u] = m3;
    adam_v[i * ADAM_SLOTS + 3u] = v3;
    opacity_logit[i] = new_logit;
    splats[o + 9u] = 1.0 / (1.0 + exp(-new_logit));", @"    // Two opacities (SplatTrainerGpu.DualOpacity): rendered = alpha x alpha'. g_op is dL/d(rendered); D its depth-term share.
    let a = 1.0 / (1.0 + exp(-opacity_logit[i]));
    let ap = 1.0 / (1.0 + exp(-app_logit[i]));
    let g_op = bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + 3u]);
    let d = bitcast<f32>(depth_grad[i]);
    // alpha: everything (photos + depth terms), and MCMC's regulariser as before.
    let g_logit = (g_op * ap + flags.y) * a * (1.0 - a);
    var m3 = adam_m[i * ADAM_SLOTS + 3u];
    var v3 = adam_v[i * ADAM_SLOTS + 3u];
    let new_logit = adam(opacity_logit[i], g_logit, cfg.y, step, &m3, &v3);
    adam_m[i * ADAM_SLOTS + 3u] = m3;
    adam_v[i * ADAM_SLOTS + 3u] = v3;
    opacity_logit[i] = new_logit;
    // alpha': the photos only.
    let g_app = (g_op - d) * a * ap * (1.0 - ap);
    var ma = app_mom[i * 2u];
    var va = app_mom[i * 2u + 1u];
    let new_app = adam(app_logit[i], g_app, cfg.y, step, &ma, &va);
    app_mom[i * 2u] = ma;
    app_mom[i * 2u + 1u] = va;
    app_logit[i] = new_app;
    splats[o + 9u] = (1.0 / (1.0 + exp(-new_logit))) * (1.0 / (1.0 + exp(-new_app)));"));

    /// <summary>The two replacements above must both land: AdamStep changing under them would otherwise build a plain Adam.</summary>
    static string CheckedAdamDual(string src) =>
        src.Contains("var<storage, read_write> app_logit") && src.Contains("let g_app = (g_op - d)") ? src
            : throw new InvalidOperationException("AdamDualSource: SplatTrainerShaders.AdamStep changed - update the dual-opacity replacements");
}
