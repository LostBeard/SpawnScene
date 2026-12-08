namespace SpawnScene.Services;

/// <summary>
/// WGSL for the differentiable tile rasteriser used by the optimiser.
///
/// These kernels MUST reproduce <see cref="SplatRasterizer"/>, which is finite-difference
/// verified on CPU (SpawnScene.Tests/SplatRasterizerTests.cs). Where a constant appears in both,
/// it is named identically so a drift is visible on inspection.
///
/// This is a SEPARATE path from <see cref="GpuGaussianRenderer"/>'s display renderer, and has to
/// be: hardware alpha blending cannot report per-pixel final transmittance or which splat
/// contributed last, and the backward pass cannot run without both.
///
/// Design constraints that shaped this (see Research/README.md):
///  - WebGPU has NO f32 atomics, so gradient accumulation cannot scatter floats from pixels into
///    splats. The backward kernel is therefore GAUSSIAN-MAJOR: one workgroup per splat gathering
///    from the pixels it touched, needing no cross-thread atomics at all.
///  - 256 invocations per workgroup is the default ceiling, which is exactly a 16x16 tile, and
///    workgroup storage is 16 KB. Neither has headroom.
///  - A single long dispatch can trip TDR and lose the device, so the host submits a few
///    iterations per frame rather than a whole training run.
/// </summary>
internal static class SplatTrainerShaders
{
    /// <summary>Tile edge in pixels. 16x16 = 256 threads = the default workgroup ceiling.</summary>
    public const int TileSize = 16;

    /// <summary>Matches <see cref="SplatRasterizer.MinAlpha"/>.</summary>
    public const float MinAlpha = 1f / 255f;

    /// <summary>Matches <see cref="SplatRasterizer.MaxAlpha"/>.</summary>
    public const float MaxAlpha = 0.99f;

    /// <summary>Matches <see cref="SplatRasterizer.MinTransmittance"/>.</summary>
    public const float MinTransmittance = 1e-4f;

    /// <summary>
    /// Shared declarations: uniforms, the packed splat layout, and the projection.
    /// Concatenated ahead of each kernel so projection exists in exactly one place.
    /// </summary>
    // ---------------------------------------------------------------- &skymap (SplatTrainerGpu.Sky.cs)

    /// <summary>Equirectangular sky map size (texels) and the fixed-point scale of its gradient accumulator.</summary>
    public const int SkyW = 512, SkyH = 256;
    public const float SkyGradScale = 1073741824f;   // 2^30: a pixel's dL x T x weight is ~1e-7, ~100 quanta

    const string SkyCommon = @"
const SKY_W : u32 = 512u;
const SKY_H : u32 = 256u;
const SKY_SCALE : f32 = 1073741824.0;

// World-space ray through a pixel centre (camera space: x right, y UP, z forward; image y down - as project()).
fn sky_ray(px : u32, py : u32) -> vec3<f32> {
    let x = (f32(px) + 0.5 - u.principal.x) / u.focal.x;
    let y = (u.principal.y - (f32(py) + 0.5)) / u.focal.y;
    return normalize(u.cam_right.xyz * x + u.cam_up.xyz * y + u.cam_fwd.xyz);
}

// Equirect texel coordinates: column from the azimuth around world +Y, row from the polar angle from +Y.
fn sky_uv(d : vec3<f32>) -> vec2<f32> {
    let az = atan2(d.x, d.z);
    let pol = acos(clamp(d.y, -1.0, 1.0));
    return vec2<f32>((az / 6.28318531 + 0.5) * f32(SKY_W) - 0.5, pol / 3.14159265 * f32(SKY_H) - 0.5);
}

struct SkyTaps { i : vec4<u32>, w : vec4<f32>, }

// Bilinear taps: wrap in azimuth, clamp at the poles.
fn sky_taps(uv : vec2<f32>) -> SkyTaps {
    let fx = floor(uv.x);
    let fy = floor(uv.y);
    let ax = uv.x - fx;
    let ay = uv.y - fy;
    let n = i32(SKY_W);
    let x0 = u32(((i32(fx) % n) + n) % n);
    let x1 = (x0 + 1u) % SKY_W;
    let y0 = u32(clamp(i32(fy), 0, i32(SKY_H) - 1));
    let y1 = u32(clamp(i32(fy) + 1, 0, i32(SKY_H) - 1));
    var t : SkyTaps;
    t.i = vec4<u32>(y0 * SKY_W + x0, y0 * SKY_W + x1, y1 * SKY_W + x0, y1 * SKY_W + x1);
    t.w = vec4<f32>((1.0 - ax) * (1.0 - ay), ax * (1.0 - ay), (1.0 - ax) * ay, ax * ay);
    return t;
}
";

    /// <summary>After the forward: sample the sky along each pixel's ray, composite it behind the splats (T_final x sky)
    /// and keep the per-pixel sample for the backward.</summary>
    public static string SkyComposite => UniformsBlock + SkyCommon + @"
@group(0) @binding(1) var<storage, read> sky_map : array<f32>;
@group(0) @binding(2) var<storage, read_write> out_colour : array<f32>;
@group(0) @binding(3) var<storage, read> final_t : array<f32>;
@group(0) @binding(4) var<storage, read_write> sky_pix : array<f32>;

fn sky_rgb(i : u32) -> vec3<f32> { return vec3<f32>(sky_map[i * 3u], sky_map[i * 3u + 1u], sky_map[i * 3u + 2u]); }

@compute @workgroup_size(64)
fn sky_composite(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let o = gid.x + gid.y * nwg.x * 64u;
    let w = u32(u.viewport.x);
    if (o >= w * u32(u.viewport.y)) { return; }
    let tp = sky_taps(sky_uv(sky_ray(o % w, o / w)));
    let s = tp.w.x * sky_rgb(tp.i.x) + tp.w.y * sky_rgb(tp.i.y) + tp.w.z * sky_rgb(tp.i.z) + tp.w.w * sky_rgb(tp.i.w);
    let t = final_t[o];
    out_colour[o * 3u + 0u] = out_colour[o * 3u + 0u] + t * s.x;
    out_colour[o * 3u + 1u] = out_colour[o * 3u + 1u] + t * s.y;
    out_colour[o * 3u + 2u] = out_colour[o * 3u + 2u] + t * s.z;
    sky_pix[o * 3u + 0u] = s.x;
    sky_pix[o * 3u + 1u] = s.y;
    sky_pix[o * 3u + 2u] = s.z;
}
";

    /// <summary>After the loss, before the raster backward: dot(sky, dL) per pixel (the splats' alpha gradient term, as
    /// the uniform background's) and dL/dsky = dL x T_final scattered bilinearly into the map (fixed-point atomics).</summary>
    public static string SkyBackward => UniformsBlock + SkyCommon + @"
@group(0) @binding(1) var<storage, read> dL_dpix : array<f32>;
@group(0) @binding(2) var<storage, read> final_t : array<f32>;
@group(0) @binding(3) var<storage, read> sky_pix : array<f32>;
@group(0) @binding(4) var<storage, read_write> sky_dot : array<f32>;
@group(0) @binding(5) var<storage, read_write> sky_grad : array<atomic<i32>>;

fn add_tap(i : u32, g : vec3<f32>) {
    atomicAdd(&sky_grad[i * 3u + 0u], i32(round(g.x * SKY_SCALE)));
    atomicAdd(&sky_grad[i * 3u + 1u], i32(round(g.y * SKY_SCALE)));
    atomicAdd(&sky_grad[i * 3u + 2u], i32(round(g.z * SKY_SCALE)));
}

@compute @workgroup_size(64)
fn sky_backward(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let o = gid.x + gid.y * nwg.x * 64u;
    let w = u32(u.viewport.x);
    if (o >= w * u32(u.viewport.y)) { return; }
    let dl = vec3<f32>(dL_dpix[o * 3u + 0u], dL_dpix[o * 3u + 1u], dL_dpix[o * 3u + 2u]);
    let s = vec3<f32>(sky_pix[o * 3u + 0u], sky_pix[o * 3u + 1u], sky_pix[o * 3u + 2u]);
    sky_dot[o] = dot(s, dl);
    let t = final_t[o];
    if (t < 1e-4) { return; }
    let g = dl * t;
    let tp = sky_taps(sky_uv(sky_ray(o % w, o / w)));
    add_tap(tp.i.x, g * tp.w.x);
    add_tap(tp.i.y, g * tp.w.y);
    add_tap(tp.i.z, g * tp.w.z);
    add_tap(tp.i.w, g * tp.w.w);
}
";

    /// <summary>Adam on the sky map texels; reads and zeroes the fixed-point gradient.</summary>
    public const string SkyAdam = @"
struct SkyCfg { lr : f32, b1 : f32, b2 : f32, step : f32, count : u32, pad0 : u32, pad1 : u32, pad2 : u32, }
@group(0) @binding(0) var<uniform> c : SkyCfg;
@group(0) @binding(1) var<storage, read_write> sky_map : array<f32>;
@group(0) @binding(2) var<storage, read_write> sky_m : array<f32>;
@group(0) @binding(3) var<storage, read_write> sky_v : array<f32>;
@group(0) @binding(4) var<storage, read_write> sky_grad : array<atomic<i32>>;
const SKY_SCALE : f32 = 1073741824.0;

@compute @workgroup_size(64)
fn sky_adam(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= c.count) { return; }
    let g = f32(atomicExchange(&sky_grad[i], 0)) / SKY_SCALE;
    let m = c.b1 * sky_m[i] + (1.0 - c.b1) * g;
    let v = c.b2 * sky_v[i] + (1.0 - c.b2) * g * g;
    sky_m[i] = m;
    sky_v[i] = v;
    let mh = m / (1.0 - pow(c.b1, c.step));
    let vh = v / (1.0 - pow(c.b2, c.step));
    sky_map[i] = sky_map[i] - c.lr * mh / (sqrt(vh) + 1e-15);
}
";

    /// <summary>
    /// Camera and viewport, shared by every pass. Split out of <see cref="Common"/> because the
    /// optimiser kernels need the same uniforms with a WRITABLE splat buffer, and a binding
    /// cannot be declared twice.
    /// </summary>
    public const string UniformsBlock = @"
struct TrainUniforms {
    cam_right  : vec4<f32>,   // world-space camera basis; xyz used
    cam_up     : vec4<f32>,
    cam_fwd    : vec4<f32>,
    cam_pos    : vec4<f32>,
    focal      : vec2<f32>,   // fx, fy in pixels
    principal  : vec2<f32>,   // cx, cy in pixels
    viewport   : vec2<f32>,   // width, height in pixels
    tiles      : vec2<u32>,   // tile counts in x and y
    // Depth range of the scene from this view. The sort key quantises depth into 18 bits, so
    // it must be normalised against the ACTUAL range: a fixed scale (depth * 1024) spent only
    // ~400 of 262143 levels on a scene 0.4-0.8 deep, collapsing many splats onto the same key.
    // Ties then composite in whatever order the atomic allocator happened to hand out.
    depth_near : f32,
    depth_far  : f32,
    splat_count: u32,
    sh_degree  : u32,   // active SH degree 0..3 (Kerbl: +1 every 1000 iters)
    // Colour composited BEHIND the render: out = sum(T a c) + T_final * background. Zero except on training steps
    // with SplatTrainerGpu.RandomBackground (the reference's --random_background): over black, a half-transparent
    // wall matched the photos as well as a solid one, and from any other angle the black showed through as holes.
    background : vec4<f32>,
};

@group(0) @binding(0) var<uniform> u : TrainUniforms;

const FLOATS_PER_SPLAT : u32 = 14u;
// Gradient slots accumulated per splat: 3 colour, 1 opacity, 2 screen centre, 3 conic.
// Must match SplatTileRasterizer.GradsPerKey.
const GRADS_PER_SPLAT : u32 = 9u;
// Adam moment slots per splat: 3 colour, 1 opacity logit, 3 position, 3 log-scale, 4 quaternion.
const ADAM_SLOTS : u32 = 14u;
const ADAM_POS : u32 = 4u;
const ADAM_SCALE : u32 = 7u;
const ADAM_QUAT : u32 = 10u;
// Gradients are summed across tiles through integer atomics; WebGPU has no float ones, so
// every gradient crosses this boundary as a scaled i32 and the scale sets BOTH the range and
// the precision. One scale cannot serve all nine slots, because their bounds differ by orders
// of magnitude:
//
//   colour      |dL/dc| <= 1/3          - sum of |dL/d(pixel)| over the image is exactly 1/3
//   opacity     same order
//   screen xy   ~ 85*sigma/(W*H)        - about 0.03 for a 100px splat
//   conic       ~ 127*sigma^4/(W*H)     - about 4e4 for the same splat: grows with AREA
//
// So the conic keeps the coarse scale (it is the only one that can get large) and everything
// else gets 64x finer. That matters: dL/d(pixel) is 1/(3*W*H) ~ 1e-6, and at the coarse scale a
// small splat's POSITION gradient was 1.1 quanta - half of it was rounding, and only 1.4% of
// splats got a non-zero one at all.
// The scales are UNIFORMS now, not constants - see SplatTrainerGpu.GradientScales.
//
// These two values were consts, 2^20 and 2^26, and the comment above them claimed they left
// about 100x headroom over the largest value measured on a real scene. That was true of the only
// scenes that existed when it was written. MEASURED on drjohnson, a 14.5-unit room against
// Bathroom's 3.8:
//
//   centre |grad| mean 1.84E-08  ->  ONE quantum of 32. Position is rounded away entirely.
//   conic max      1.98E+03      ->  2.07e9 of 2.147e9, 96% of the i32 WRAP point.
//
// Wrong in opposite directions at the same time, on the same scene, and the atomic wraps
// rather than clamping so the conic ones are wrong rather than coarse. A scale chosen for one
// scene size cannot serve another: the conic gradient grows with a splat's screen AREA.
//
// fixed_scale_for() is gone with them. It was dead in every shader that included this block.
const EWA_FILTER_PX2 : f32 = 0.3;
";

    public const string Common = UniformsBlock + @"
// Packed splat source: SplatFormat.Floats (14) per splat.
//   0..2 pos   3..5 SH DC (rgb = C0*dc+0.5 at degree 0)   6..8 scale   9 opacity   10..13 quat
@group(0) @binding(1) var<storage, read> splats : array<f32>;
// 15 higher SH bands x RGB in three part buffers of 5 bands (SphericalHarmonics.Parts: one 45-float buffer capped a
// binding at 11.9M splats), zero until degree rises. Only emit_keys reads them (splat_rgb below); the raster passes
// read the colour it wrote. Bindings 12..14 avoid clashing with emit_keys (2..7) and the raster passes (2..11).
@group(0) @binding(12) var<storage, read> sh_rest0 : array<f32>;
@group(0) @binding(13) var<storage, read> sh_rest1 : array<f32>;
@group(0) @binding(14) var<storage, read> sh_rest2 : array<f32>;
" + SphericalHarmonics.WgslPartAccess + @"

const SH_REST_FLOATS : u32 = 45u;
const SH_C0 : f32 = 0.28209479177387814;
const SH_C1 : f32 = 0.4886025119029199;

const TILE : u32 = 16u;
const MIN_ALPHA : f32 = 0.00392156862;   // 1/255, matches SplatRasterizer.MinAlpha
const MAX_ALPHA : f32 = 0.99;            // matches SplatRasterizer.MaxAlpha
const MIN_T : f32 = 1e-4;                // matches SplatRasterizer.MinTransmittance
const SIGMA_CUTOFF : f32 = 3.0;
// Near-plane cull in scene units, matching the reference rasteriser (graphdeco-inria
// auxiliary.h in_frustum: p_view.z <= 0.2 -> culled) and SplatGeometryGradients.MinDepth.
// This used to be 1e-6, which is a behind-the-eye test, not a near plane. MEASURED on Truck
// (forensics probe, 7K f32-grad run): every one of the 5-9 dead views had splats at camera
// depth 5e-6..2e-4 sitting 3-25 m off to the side. At that depth invz ~ 1e5, the 2D covariance
// is ~1e15 px^2 and the footprint spans the whole frame; the per-pixel quadratic form is then
// f32 garbage, one splat clamps to MAX_ALPHA at 100% of pixels, the clamp's derivative is zero,
// and the view produces loss but no gradient. Culling at 0.2 removes the regime entirely.
const NEAR_PLANE : f32 = 0.2;

struct Projected {
    valid  : bool,
    centre : vec2<f32>,   // pixels
    conic  : vec3<f32>,   // inverse 2D covariance (a, b, c)
    depth  : f32,
    colour : vec3<f32>,
    opacity: f32,
    extent : vec2<f32>,   // half-extent of the 3-sigma footprint, pixels
};

// View-dependent RGB from SH DC + rest (graphdeco / cvlab-epfl gaussian-splatting-web).
" + SphericalHarmonics.WgslViewRgb + @"
fn eval_sh_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return sh_view_rgb(i, normalize(pos - u.cam_pos.xyz), dc, u.sh_degree);
}

// Project one splat to screen space. Mirrors SplatCovariance.Cov3DFromScaleQuat ->
// RotateToCamera -> ProjectCov2D, which are unit-tested against analytic answers.
fn project(i : u32) -> Projected {
    var p : Projected;
    p.valid = false;

    let o = i * FLOATS_PER_SPLAT;
    let pos = vec3<f32>(splats[o + 0u], splats[o + 1u], splats[o + 2u]);
    let dc = vec3<f32>(splats[o + 3u], splats[o + 4u], splats[o + 5u]);
    // Each module that includes this defines splat_rgb: emit_keys evaluates SH (and stores the result), the raster
    // passes read what emit_keys stored, so SH is evaluated once a splat a view instead of once per tile it touches.
    p.colour = splat_rgb(i, pos, dc);
    let scale = vec3<f32>(splats[o + 6u], splats[o + 7u], splats[o + 8u]);
    p.opacity = splats[o + 9u];
    let q = normalize(vec4<f32>(splats[o + 10u], splats[o + 11u], splats[o + 12u], splats[o + 13u]));

    // Camera space: x right, y UP, z forward and positive in front.
    let rel = pos - u.cam_pos.xyz;
    let cx = dot(u.cam_right.xyz, rel);
    let cy = dot(u.cam_up.xyz, rel);
    let cz = dot(u.cam_fwd.xyz, rel);
    if (cz <= NEAR_PLANE) { return p; }
    p.depth = cz;

    // Sigma_world = R S S^T R^T, columns of R pre-scaled.
    let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z;
    let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
    let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;
    let s = max(scale, vec3<f32>(1e-9, 1e-9, 1e-9));
    let m0 = vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)) * s.x;
    let m1 = vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)) * s.y;
    let m2 = vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)) * s.z;
    let M = mat3x3<f32>(m0, m1, m2);
    let sigma_world = M * transpose(M);

    // Into camera space: A rows are (right, up, fwd).
    let A = transpose(mat3x3<f32>(u.cam_right.xyz, u.cam_up.xyz, u.cam_fwd.xyz));
    let sc = A * sigma_world * transpose(A);

    // Perspective Jacobian of (fx*x/z, fy*y/z), evaluated at the reference's clamped (x/z, y/z) (forward.cu
    // computeCov2D, 1.3 x tan(fov/2)): unclamped, a splat far outside the frustum projects to a frame-covering
    // smear (MEASURED 2026-09-25: the whole trainer/viewer brightness gap came from those splats). The centre's own
    // projection is not clamped. SplatCovariance.ProjectCov2D(..., limX, limY) is the CPU twin.
    let invz = 1.0 / cz;
    let invz2 = invz * invz;
    let lim = 1.3 * 0.5 * u.viewport / u.focal;
    let cxc = clamp(cx * invz, -lim.x, lim.x) * cz;
    let cyc = clamp(cy * invz, -lim.y, lim.y) * cz;
    let j00 = u.focal.x * invz;
    let j02 = -u.focal.x * cxc * invz2;
    let j11 = u.focal.y * invz;
    let j12 = -u.focal.y * cyc * invz2;

    let s00 = sc[0][0]; let s01 = sc[1][0]; let s02 = sc[2][0];
    let s11 = sc[1][1]; let s12 = sc[2][1]; let s22 = sc[2][2];

    let a0 = j00 * s00 + j02 * s02;
    let a1 = j00 * s01 + j02 * s12;
    let a2 = j00 * s02 + j02 * s22;
    let b1 = j11 * s11 + j12 * s12;
    let b2 = j11 * s12 + j12 * s22;

    let cov_a = a0 * j00 + a2 * j02 + EWA_FILTER_PX2;
    let cov_b = a1 * j11 + a2 * j12;
    let cov_c = b1 * j11 + b2 * j12 + EWA_FILTER_PX2;

    let det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-20) { return p; }
    let inv_det = 1.0 / det;

    // Conic is the INVERSE covariance; the rasteriser consumes it directly.
    // In PIXEL axes (y down, as p.centre and every fragment offset): flipping y negates the off-diagonal, so the
    // conic's xy term is +cov_b/det. It was -cov_b/det - every tilted splat mirrored about the horizontal, in the
    // trainer AND the viewer (consistent with each other, so nothing looked wrong until a standard 3DGS scene came
    // in: gsplat's Truck drew as fur where gsplat drew it crisp, 2026-10-04). A per-view mirror is no 3D shape, so
    // the trainer could not fit thin splats across views either.
    p.conic = vec3<f32>(cov_c * inv_det, cov_b * inv_det, cov_a * inv_det);

    // Screen position. y is measured UP in camera space but DOWN in pixels.
    p.centre = vec2<f32>(
        u.focal.x * cx * invz + u.principal.x,
        u.principal.y - u.focal.y * cy * invz);

    // 3-sigma half-extent from the covariance eigenvalues, used for tile overlap.
    let mid = 0.5 * (cov_a + cov_c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let l1 = mid + disc;
    let r = SIGMA_CUTOFF * sqrt(max(l1, 1e-20));
    p.extent = vec2<f32>(r, r);

    p.valid = p.opacity > 0.0;
    return p;
}

// Gaussian weight at a pixel centre. Mirrors SplatRasterizer.Weight, including the
// power > 0 rejection - omitting it changes which splats contribute AND the gradient.
fn splat_weight(conic : vec3<f32>, centre : vec2<f32>, pixel : vec2<f32>) -> f32 {
    let d = pixel - centre;
    let power = -0.5 * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
    if (power > 0.0) { return 0.0; }
    return exp(power);
}
";

    /// <summary>
    /// Pass 1: emit one (tile, depth) key per overlapped tile.
    ///
    /// Slots are reserved with a single global <c>atomicAdd</c> per splat rather than a
    /// count pass plus a prefix sum. The WebGPU caution about atomics concerns ORDERING
    /// guarantees, and allocation needs none - the keys are sorted immediately afterwards, so
    /// only uniqueness matters, and the previous value returned by atomicAdd gives exactly that.
    /// This removes a kernel and a multi-level scan.
    ///
    /// The caller sizes <c>keys</c>/<c>values</c> for the worst case and checks the final
    /// counter; overflow is reported rather than silently truncating the scene.
    /// </summary>
    public const string EmitKeys = Common + @"
@group(0) @binding(2) var<storage, read_write> keys    : array<u32>;
@group(0) @binding(3) var<storage, read_write> values  : array<u32>;
@group(0) @binding(4) var<storage, read_write> counter : atomic<u32>;
@group(0) @binding(5) var<uniform>             caps    : vec4<u32>;   // x = key capacity
// This view's 3-sigma screen radius per splat: 0 unless it emits keys this step, so it is also the
// reference's `radii > 0` visibility (in frustum and on screen, occluded or not). The densify accumulate
// folds it into a running max, and in frustum mode counts the step as visible.
@group(0) @binding(6) var<storage, read_write> screen_radius : array<f32>;
// This view's display RGB per splat (3 floats), evaluated here once and read by both raster passes.
@group(0) @binding(7) var<storage, read_write> splat_colour : array<f32>;

fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> { return eval_sh_rgb(i, pos, dc); }

// Depth occupies the low bits; the tile id sits above it. 18 bits of depth leaves 14 for the
// tile, i.e. up to 16384 tiles - 2048x2048 pixels at 16px tiles.
const DEPTH_BITS : u32 = 18u;
const DEPTH_MAX : f32 = 262143.0;

// 2D workgroup grid - see the note on tile_ranges.
@compute @workgroup_size(64)
fn emit_keys(
    @builtin(workgroup_id) wg_ : vec3<u32>,
    @builtin(num_workgroups) nwg_ : vec3<u32>,
    @builtin(local_invocation_index) li_ : u32
) {
    let gid = vec3<u32>((wg_.y * nwg_.x + wg_.x) * 64u + li_, 0u, 0u);
    let i = gid.x;
    if (i >= u.splat_count) { return; }
    // Cleared every step before any early return: a stale radius from an earlier view would read as visible.
    screen_radius[i] = 0.0;

    let p = project(i);
    if (!p.valid) { return; }
    splat_colour[i * 3u + 0u] = p.colour.x;
    splat_colour[i * 3u + 1u] = p.colour.y;
    splat_colour[i * 3u + 2u] = p.colour.z;

    let lo = vec2<i32>(floor((p.centre - p.extent) / f32(TILE)));
    let hi = vec2<i32>(floor((p.centre + p.extent) / f32(TILE)));
    var x0 = max(lo.x, 0);
    var y0 = max(lo.y, 0);
    var x1 = min(hi.x, i32(u.tiles.x) - 1);
    var y1 = min(hi.y, i32(u.tiles.y) - 1);
    if (x1 < x0 || y1 < y0) { return; }
    // On screen by the 3-sigma square: densify's frustum denominator counts it (gsplat), painting or not (TrainerGate).
    screen_radius[i] = p.extent.x;
    // Keys: TIGHT (SplatTrainerGpu.TightTiles) bins only the tiles of the opacity-aware, per-axis footprint. The raster skips a
    // pixel where opacity x weight < 1/255, i.e. outside Mahalanobis^2 = 2 ln(255 opacity), so the box of THAT ellipse (k
    // sqrt(Sxx), k sqrt(Syy), k capped at the 3 sigma) holds every pixel that can be hit: only keys that paint nothing go.
    // Sigma from the conic: Sxx = conic.z / det(conic), Syy = conic.x / det(conic).
//TIGHT:    let det_c = p.conic.x * p.conic.z - p.conic.y * p.conic.y;
//TIGHT:    let k2 = 2.0 * log(max(255.0 * p.opacity, 1e-30));
//TIGHT:    if (k2 <= 0.0 || det_c <= 0.0) { return; }
//TIGHT:    let kk = min(SIGMA_CUTOFF, sqrt(k2));
//TIGHT:    let ext = min(p.extent, vec2<f32>(kk * sqrt(p.conic.z / det_c), kk * sqrt(p.conic.x / det_c)));
//TIGHT:    let tlo = vec2<i32>(floor((p.centre - ext) / f32(TILE)));
//TIGHT:    let thi = vec2<i32>(floor((p.centre + ext) / f32(TILE)));
//TIGHT:    x0 = max(tlo.x, 0); y0 = max(tlo.y, 0);
//TIGHT:    x1 = min(thi.x, i32(u.tiles.x) - 1); y1 = min(thi.y, i32(u.tiles.y) - 1);
//TIGHT:    if (x1 < x0 || y1 < y0) { return; }

    let n = u32((x1 - x0 + 1) * (y1 - y0 + 1));
    // Always count demand (host reports overflow from counter > capacity), but only WRITE
    // slots that fit. Returning without a write left holes filled with the PREVIOUS frame's
    // keys/values; sort then fed stale splat ids into raster - a plausible path to
    // RASTER_BACKWARD all-zero grads on high-key views (STAGE PROBE: keys live, gradPerKey=0).
    let base = atomicAdd(&counter, n);
    if (base >= caps.x) { return; }
    let n_write = min(n, caps.x - base);

    // Normalised into the full 18-bit range so distinct depths get distinct keys.
    // LOG depth across [near, far], not linear. Linear 18 bits over Truck's ~400-unit range is 1.5 mm a
    // step: overlapping splats on one surface share a key and composite in index order, not depth order -
    // noise in every gradient, and an order the viewer (0.1 mm keys) does not reproduce. Log spacing keeps
    // the same 18 bits at a relative 2.6e-5: 0.13 mm at 5 units, coarse only where it cannot matter.
    let ln_near = log(max(u.depth_near, NEAR_PLANE));
    let ln_far = max(log(max(u.depth_far, NEAR_PLANE)), ln_near + 1e-6);
    let dn = clamp((log(max(p.depth, NEAR_PLANE)) - ln_near) / (ln_far - ln_near), 0.0, 1.0);
    let dq = u32(dn * DEPTH_MAX);

    var slot = base;
    var written = 0u;
    for (var ty = y0; ty <= y1; ty = ty + 1) {
        for (var tx = x0; tx <= x1; tx = tx + 1) {
            if (written >= n_write) { return; }
            let tile = u32(ty) * u.tiles.x + u32(tx);
            keys[slot] = (tile << DEPTH_BITS) | dq;
            values[slot] = i;
            slot = slot + 1u;
            written = written + 1u;
        }
    }
}
";

    /// <summary>
    /// Pass 3: find where each tile's run begins and ends in the sorted key array, by looking
    /// for boundaries between adjacent keys.
    /// </summary>
    public const string TileRanges = @"
@group(0) @binding(0) var<storage, read>       keys   : array<u32>;
@group(0) @binding(1) var<storage, read_write> ranges : array<vec2<u32>>;  // start, end per tile
@group(0) @binding(2) var<uniform>             counts : vec4<u32>;         // x = key count

const DEPTH_BITS : u32 = 18u;

// The index comes from a 2D workgroup grid, not from global_invocation_id.x.
// maxComputeWorkgroupsPerDimension is 65535, so anything dispatched one-dimensionally caps out
// at 4.19M threads at 64 per group - and a 580k-splat room emits 7.5M keys. Going over does
// not clamp; the dispatch is rejected and the error surfaces later, from some other pass.
@compute @workgroup_size(64)
fn tile_ranges(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) nwg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let i = (wg.y * nwg.x + wg.x) * 64u + li;
    if (i >= counts.x) { return; }

    let tile = keys[i] >> DEPTH_BITS;
    if (i == 0u) {
        ranges[tile].x = 0u;
    } else {
        let prev = keys[i - 1u] >> DEPTH_BITS;
        if (prev != tile) {
            ranges[prev].y = i;
            ranges[tile].x = i;
        }
    }
    if (i == counts.x - 1u) {
        ranges[tile].y = counts.x;
    }
}
";

    /// <summary>
    /// Pass 4: forward rasterise. One workgroup per tile, one thread per pixel.
    ///
    /// Writes the colour AND the two things the backward pass needs and hardware blending
    /// cannot give: the final transmittance, and how far into the tile's list the forward got
    /// before saturating. Mirrors SplatRasterizer.Render, including the early-out.
    /// </summary>
    public const string RasterForward = Common + @"
@group(0) @binding(2) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values : array<u32>;
@group(0) @binding(4) var<storage, read_write> out_colour : array<f32>;   // 3 per pixel
@group(0) @binding(5) var<storage, read_write> out_final_t : array<f32>;  // 1 per pixel
@group(0) @binding(6) var<storage, read_write> out_end : array<u32>;      // 1 per pixel
// The display RGB emit_keys stored for this view (Common's project() calls this).
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
// Depth supervision (DepthVariant): the rendered inverse depth sum(w_i / z_i) into depth_io[0, pixels).
//DEPTH: @group(0) @binding(15) var<storage, read_write> depth_io : array<f32>;
fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}

// Staging for one batch of splats, shared by the whole tile. 256 entries x 32 bytes = 8 KB,
// inside the 16 KB workgroup budget with room to spare.
var<workgroup> sh_centre : array<vec2<f32>, 256>;
var<workgroup> sh_conic  : array<vec3<f32>, 256>;
var<workgroup> sh_colour : array<vec3<f32>, 256>;
var<workgroup> sh_opacity: array<f32, 256>;
//DEPTH: var<workgroup> sh_invz : array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn raster_forward(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let tile = wg.y * u.tiles.x + wg.x;
    let px = wg.x * TILE + (li % TILE);
    let py = wg.y * TILE + (li / TILE);
    let inside = px < u32(u.viewport.x) && py < u32(u.viewport.y);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    let range = ranges[tile];
    var t = 1.0;
    var acc = vec3<f32>(0.0);
//DEPTH:     var acc_inv = 0.0;
    var consumed = 0u;
    var done = !inside;

    var base = range.x;
    loop {
        if (base >= range.y) { break; }
        let batch = min(256u, range.y - base);

        // Cooperative load: every thread stages one splat for the whole tile.
        if (li < batch) {
            let p = project(values[base + li]);
            sh_centre[li] = p.centre;
            sh_conic[li] = p.conic;
            sh_colour[li] = p.colour;
            sh_opacity[li] = select(0.0, p.opacity, p.valid);
//DEPTH:             sh_invz[li] = select(0.0, 1.0 / max(p.depth, 1e-6), p.valid);
        }
        workgroupBarrier();

        if (!done) {
            for (var k = 0u; k < batch; k = k + 1u) {
                // Match the reference CUDA forward (graphdeco-inria forward.cu): reject the
                // splat that would push T below MIN_T, and do NOT count it as a contributor.
                // Counting it left end_idx one past the last applied splat; backward then
                // undid an alpha the forward never applied and zeroed opaque-view gradients
                // (STAGE PROBE: mean T == MIN_T, max|gradPerKey| == 0).
                let g = splat_weight(sh_conic[k], sh_centre[k], pixel);
                if (g <= 0.0) { consumed = consumed + 1u; continue; }
                let alpha = min(MAX_ALPHA, sh_opacity[k] * g);
                if (alpha < MIN_ALPHA) { consumed = consumed + 1u; continue; }
                let test_t = t * (1.0 - alpha);
                if (test_t < MIN_T) { done = true; break; }
                consumed = consumed + 1u;
                acc = acc + sh_colour[k] * alpha * t;
//DEPTH:                 acc_inv = acc_inv + sh_invz[k] * alpha * t;
                t = test_t;
            }
        }
        workgroupBarrier();
        base = base + batch;
        // NOTE: deliberately no per-thread break here. `done` is per-pixel, so breaking on it
        // would leave some invocations exiting the loop while others reach workgroupBarrier(),
        // and a barrier in non-uniform control flow is undefined behaviour in WGSL - a hang or
        // silently wrong results depending on the driver. The loop bound (`base`, `range.y`) is
        // uniform across the workgroup; saturated pixels just skip the inner work via `done`.
    }

    if (inside) {
        let o = py * u32(u.viewport.x) + px;
        out_colour[o * 3u + 0u] = acc.x + t * u.background.x;
        out_colour[o * 3u + 1u] = acc.y + t * u.background.y;
        out_colour[o * 3u + 2u] = acc.z + t * u.background.z;
        out_final_t[o] = t;
//DEPTH:         depth_io[o] = acc_inv;
        // Exclusive bound into this tile's list, matching SplatRasterizer.Forward.OrderEnd.
        out_end[o] = range.x + consumed;
    }
}
";

    /// <summary>
    /// Per-photo exposure (SplatTrainerGpu.Exposure), the reference 3DGS's appearance compensation: the render passes
    /// through the photo's own 3x4 affine colour transform before the loss, so a phone's auto exposure / white balance /
    /// HDR merge is explained by 12 numbers per photo instead of by floaters hugging the camera. Pass 1: keep the raw
    /// render, write the exposed one where the loss reads. Exposure rows: out_c = m[c].xyz . raw + m[c].w.
    /// Same 2D grid of 64-pixel workgroups as <see cref="LossL1"/> (dims x pixels, y workgroups per grid row).
    /// </summary>
    public const string ExposureApply = @"
@group(0) @binding(0) var<storage, read_write> colour : array<f32>;   // 3 per pixel: raw render in, exposed out
@group(0) @binding(1) var<storage, read_write> raw    : array<f32>;   // 3 per pixel: the raw render, for the gradient
@group(0) @binding(2) var<storage, read>       expo   : array<f32>;   // 12 per view
@group(0) @binding(3) var<uniform>             dims   : vec4<u32>;    // x pixels, y workgroups per grid row, z view slot

@compute @workgroup_size(64)
fn exposure_apply(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
    let p = (wid.y * dims.y + wid.x) * 64u + lid;
    if (p >= dims.x) { return; }
    let o = dims.z * 12u;
    let c = vec3<f32>(colour[p * 3u], colour[p * 3u + 1u], colour[p * 3u + 2u]);
    raw[p * 3u] = c.x; raw[p * 3u + 1u] = c.y; raw[p * 3u + 2u] = c.z;
    for (var r = 0u; r < 3u; r = r + 1u) {
        let m = vec4<f32>(expo[o + r * 4u], expo[o + r * 4u + 1u], expo[o + r * 4u + 2u], expo[o + r * 4u + 3u]);
        colour[p * 3u + r] = dot(m.xyz, c) + m.w;
    }
}
";

    /// <summary>
    /// Pass 2, after the loss and D-SSIM have written dL/d(exposed pixel): chain it back through the affine
    /// (dL/draw = M^T g, in place, before the rasteriser's backward reads it) and sum this workgroup's share of the
    /// exposure's own gradient, dL/dm[c][k] = g_c raw_k, dL/dm[c].w = g_c (12 per workgroup). Every invocation reaches
    /// the barriers; pixels past the end contribute 0.
    /// </summary>
    public const string ExposureBackward = @"
@group(0) @binding(0) var<storage, read_write> dL_dpix  : array<f32>;   // 3 per pixel: d/d(exposed) in, d/d(raw) out
@group(0) @binding(1) var<storage, read>       raw      : array<f32>;   // 3 per pixel
@group(0) @binding(2) var<storage, read>       expo     : array<f32>;   // 12 per view
@group(0) @binding(3) var<storage, read_write> partials : array<f32>;   // 12 per workgroup
@group(0) @binding(4) var<uniform>             dims     : vec4<u32>;    // x pixels, y workgroups per grid row, z slot, w workgroups

var<workgroup> red : array<f32, 768>;

@compute @workgroup_size(64)
fn exposure_backward(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
    let group = wid.y * dims.y + wid.x;
    let p = group * 64u + lid;
    let o = dims.z * 12u;
    var g = vec3<f32>(0.0);
    var c = vec3<f32>(0.0);
    if (p < dims.x) {
        g = vec3<f32>(dL_dpix[p * 3u], dL_dpix[p * 3u + 1u], dL_dpix[p * 3u + 2u]);
        c = vec3<f32>(raw[p * 3u], raw[p * 3u + 1u], raw[p * 3u + 2u]);
        let m0 = vec3<f32>(expo[o], expo[o + 1u], expo[o + 2u]);
        let m1 = vec3<f32>(expo[o + 4u], expo[o + 5u], expo[o + 6u]);
        let m2 = vec3<f32>(expo[o + 8u], expo[o + 9u], expo[o + 10u]);
        let back = m0 * g.x + m1 * g.y + m2 * g.z;   // M^T g
        dL_dpix[p * 3u] = back.x; dL_dpix[p * 3u + 1u] = back.y; dL_dpix[p * 3u + 2u] = back.z;
    }
    for (var r = 0u; r < 3u; r = r + 1u) {
        red[lid * 12u + r * 4u] = g[r] * c.x;
        red[lid * 12u + r * 4u + 1u] = g[r] * c.y;
        red[lid * 12u + r * 4u + 2u] = g[r] * c.z;
        red[lid * 12u + r * 4u + 3u] = g[r];
    }
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            for (var k = 0u; k < 12u; k = k + 1u) { red[lid * 12u + k] = red[lid * 12u + k] + red[(lid + s) * 12u + k]; }
        }
        workgroupBarrier();
    }
    if (lid == 0u && group < dims.w) {
        for (var k = 0u; k < 12u; k = k + 1u) { partials[group * 12u + k] = red[k]; }
    }
}
";

    /// <summary>
    /// Pass 3: total the workgroup partials and take one Adam step on this view's 12 exposure numbers (torch defaults:
    /// betas 0.9 / 0.999, eps 1e-8; bias correction from the view's own step count, steps[slot]).
    /// </summary>
    public const string ExposureAdam = @"
@group(0) @binding(0) var<storage, read>       partials : array<f32>;   // 12 per workgroup
@group(0) @binding(1) var<storage, read_write> expo     : array<f32>;   // 12 per view
@group(0) @binding(2) var<storage, read_write> moments  : array<f32>;   // 24 per view: m then v
@group(0) @binding(3) var<storage, read_write> steps    : array<f32>;   // 1 per view
@group(0) @binding(4) var<uniform>             cfg      : vec4<f32>;    // x partial count, y view slot, z learning rate, w 1 = gains only

var<workgroup> red : array<f32, 3072>;

@compute @workgroup_size(256)
fn exposure_adam(@builtin(local_invocation_index) li : u32) {
    let n = u32(cfg.x);
    var acc = array<f32, 12>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var j = li; j < n; j = j + 256u) {
        for (var k = 0u; k < 12u; k = k + 1u) { acc[k] = acc[k] + partials[j * 12u + k]; }
    }
    for (var k = 0u; k < 12u; k = k + 1u) { red[li * 12u + k] = acc[k]; }
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            for (var k = 0u; k < 12u; k = k + 1u) { red[li * 12u + k] = red[li * 12u + k] + red[(li + s) * 12u + k]; }
        }
        workgroupBarrier();
    }
    let slot = u32(cfg.y);
    let t = steps[slot] + 1.0;
    storageBarrier();   // every invocation has read steps[slot] before invocation 0 rewrites it
    // Gains only (cfg.w): just the diagonal m[c][c] (slots 0, 5, 10) moves; the cross terms and offsets stay at the
    // identity's 0. A per-channel gain folds into the scene exactly; an offset only where the scene is opaque.
    let gainsOnly = cfg.w > 0.5;
    if (li < 12u && (!gainsOnly || li == 0u || li == 5u || li == 10u)) {
        let g = red[li];
        let i = slot * 12u + li;
        if (g == g && abs(g) < 1e30) {   // NaN / inf guard: one bad frame must not wreck a photo's exposure
            let m = 0.9 * moments[slot * 24u + li] + 0.1 * g;
            let v = 0.999 * moments[slot * 24u + 12u + li] + 0.001 * g * g;
            moments[slot * 24u + li] = m;
            moments[slot * 24u + 12u + li] = v;
            let mh = m / (1.0 - pow(0.9, t));
            let vh = v / (1.0 - pow(0.999, t));
            expo[i] = expo[i] - cfg.z * mh / (sqrt(vh) + 1e-8);
        }
    }
    if (li == 0u) { steps[slot] = t; }
}
";

    /// <summary>
    /// Floater census, one workgroup per tile, over the keys and ranges the forward pass of the SAME view just built.
    /// Per pixel, first the SURFACE depth: the depth of the splat at which transmittance falls through 0.5 (the median
    /// of the blending weights along the ray); then every splat's blending weight w = alpha * T there, summed per splat
    /// (atomic, fixed point) as TOTAL, and as FRONT when the splat sits in front of that surface by more than
    /// cfg.x of its depth. A splat on a surface is never in front of what the photos saw at its own pixels; a floater
    /// in free space is in front of it in every photo that looks through it - that is how the photos could see past it,
    /// and why it stays faint enough to cost them nothing while it hangs in the air from anywhere else.
    /// Pixels that never turn opaque have no surface and add only to TOTAL.
    /// <para>
    /// With a depth map bound (dref.f.x = its scale to scene units &gt; 0) the surface is the PHOTO's depth instead (the
    /// minimum over a (2r+1)^2 neighbourhood of map pixels, r = dref.f.w, so a thin part or an edge the map blurs is never
    /// behind its own surface). The render's own surface cannot see an opaque floater: it IS the surface at its pixels
    /// (an isolated opaque splat reads ~0.5 against it), and a carve at 0.9 keeps it. The photo's depth map never had it
    /// (TJ, 2026-10-13: "thousands of floaters in the final results and none of them show up on the depth maps").
    /// Pixels where the map has no depth fall back to the render's surface. Every pixel with a map also adds to the
    /// agreement histogram (rendered surface / map depth, unfiltered), the scale check of the maps against the scene.
    /// </para>
    /// <para>
    /// SURFACE THICKNESS (agree[13..21], every pixel of every view, mapped or not; TJ 2026-12-07: the pine cone came out
    /// semi-transparent and the room "a splatter painting ... not even walls look like walls", and no measure we had could
    /// see it). In a room every ray ends on one solid surface, so the depth where the pixel is 10% covered (d10, T falls
    /// through 0.9) and where it is 90% covered (d90, T through 0.1) are the same place. A see-through object over a wall,
    /// a floater in front of one and a fuzzy wall all pull them apart. Bins: [13] nothing on the ray (T never below 0.9),
    /// [14] never 90% covered (see-through), then (d90 - d10) / d50 in [15] &lt; 2%, [16] 2-5%, [17] 5-10%, [18] 10-25%,
    /// [19] 25-50%, [20] 50-100%, [21] &gt;= 100%. It needs no photo and no depth map, so it scores views no photo was
    /// taken from (Studio.Wander) as well as the photos'.
    /// </para>
    /// </summary>
    public const string FloaterCensus = Common + @"
@group(0) @binding(2) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values : array<u32>;
@group(0) @binding(4) var<storage, read_write> census : array<atomic<u32>>;   // 2 per splat: total, front
@group(0) @binding(5) var<uniform> cfg : vec4<f32>;                          // x front margin, y fixed-point scale
@group(0) @binding(6) var<storage, read> depth_maps : array<f32>;
struct DepthRef {
    f : vec4<f32>,   // x = map scale to scene units (0 = no map: the render's own surface), y = map width, z = map height, w = min radius (map px)
    n : vec4<u32>,   // x = viewport width, y = viewport height, z = map offset (floats)
};
@group(0) @binding(7) var<uniform> dref : DepthRef;
// 13 bins per pixel with a map: rendered surface / map depth in < 0.5, 0.5-0.7, 0.7-0.8, 0.8-0.9, 0.9-0.95, 0.95-1.05,
// 1.05-1.1, 1.1-1.25, 1.25-1.5, 1.5-2, > 2; [11] the render has no surface there; [12] the map has no depth there.
@group(0) @binding(8) var<storage, read_write> agree : array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;

fn dref_at(x : i32, y : i32) -> f32 {
    let mw = i32(dref.f.y);
    let mh = i32(dref.f.z);
    return depth_maps[dref.n.z + u32(clamp(y, 0, mh - 1) * mw + clamp(x, 0, mw - 1))];
}

fn agree_bin(r : f32) -> u32 {
    if (r < 0.5) { return 0u; }
    if (r < 0.7) { return 1u; }
    if (r < 0.8) { return 2u; }
    if (r < 0.9) { return 3u; }
    if (r < 0.95) { return 4u; }
    if (r < 1.05) { return 5u; }
    if (r < 1.1) { return 6u; }
    if (r < 1.25) { return 7u; }
    if (r < 1.5) { return 8u; }
    if (r < 2.0) { return 9u; }
    return 10u;
}
fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}

var<workgroup> sh_centre : array<vec2<f32>, 256>;
var<workgroup> sh_conic  : array<vec3<f32>, 256>;
var<workgroup> sh_opacity: array<f32, 256>;
var<workgroup> sh_depth  : array<f32, 256>;
var<workgroup> sh_index  : array<u32, 256>;

@compute @workgroup_size(16, 16, 1)
fn floater_census(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let tile = wg.y * u.tiles.x + wg.x;
    let px = wg.x * TILE + (li % TILE);
    let py = wg.y * TILE + (li / TILE);
    let inside = px < u32(u.viewport.x) && py < u32(u.viewport.y);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let range = ranges[tile];

    // Two walks of the same front-to-back list with the forward pass's own rules (MIN_ALPHA, MAX_ALPHA, MIN_T stop):
    // walk 0 finds the surface depth, walk 1 credits the weights against it. The loop bounds are uniform across the
    // workgroup (as raster_forward's), so every barrier stays in uniform control flow.
    var surface = 3.0e38;
    var d10 = 3.0e38;   // walk 0: depth where T falls through 0.9 / 0.1 (SURFACE THICKNESS above)
    var d90 = 3.0e38;
    for (var walk = 0u; walk < 2u; walk = walk + 1u) {
        // Between the walks: the photo's depth replaces the render's surface where the map has one (per thread, no barrier).
        if (walk == 1u && inside && dref.f.x > 0.0) {
            let mx = i32(round((f32(px) + 0.5) * dref.f.y / f32(dref.n.x) - 0.5));
            let my = i32(round((f32(py) + 0.5) * dref.f.z / f32(dref.n.y) - 0.5));
            let r = i32(dref.f.w);
            var m = 3.0e38;   // stays > 0 only when every map pixel in the window has a depth
            for (var dy = -r; dy <= r; dy = dy + 1) {
                for (var dx = -r; dx <= r; dx = dx + 1) {
                    m = min(m, dref_at(mx + dx, my + dy));
                }
            }
            let centre = dref_at(mx, my) * dref.f.x;
            if (m > 0.0) {
                if (surface < 1.0e38) { atomicAdd(&agree[agree_bin(surface / centre)], 1u); }
                else { atomicAdd(&agree[11], 1u); }
                surface = m * dref.f.x;
            } else {
                atomicAdd(&agree[12], 1u);
            }
        }
        var t = 1.0;
        var done = !inside;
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
            if (!done) {
                for (var k = 0u; k < batch; k = k + 1u) {
                    let g = splat_weight(sh_conic[k], sh_centre[k], pixel);
                    if (g <= 0.0) { continue; }
                    let alpha = min(MAX_ALPHA, sh_opacity[k] * g);
                    if (alpha < MIN_ALPHA) { continue; }
                    let test_t = t * (1.0 - alpha);
                    if (test_t < MIN_T) { done = true; break; }
                    if (walk == 0u) {
                        // The surface is still the first crossing of 0.5; the walk now goes on to 0.1 for d90.
                        if (test_t < 0.9 && d10 > 1.0e38) { d10 = sh_depth[k]; }
                        if (test_t < 0.5 && surface > 1.0e38) { surface = sh_depth[k]; }
                        if (test_t < 0.1) { d90 = sh_depth[k]; done = true; break; }
                    } else {
                        let q = u32(alpha * t * cfg.y + 0.5);
                        if (q > 0u) {
                            let s = sh_index[k] * 2u;
                            atomicAdd(&census[s], q);
                            // No surface (the pixel never turned opaque): nothing is in front of anything. 🔴 Without the
                            // first test the 3e38 sentinel made EVERY splat on such a pixel 'in front' - a still-thin
                            // wall read as a floater and was carved (TJ's Bathroom: 'TONS of holes', 2026-10-07).
                            if (surface < 1.0e38 && sh_depth[k] < surface * (1.0 - cfg.x)) { atomicAdd(&census[s + 1u], q); }
                        }
                    }
                    t = test_t;
                }
            }
            workgroupBarrier();
            base = base + batch;
        }
        if (walk == 0u && inside) {
            var tb = 13u;
            if (d10 < 1.0e38) {
                tb = 14u;
                if (d90 < 1.0e38) {
                    // Sorted front to back by centre depth, so d90 >= d10; the abs guards a tie broken either way.
                    let rel = abs(d90 - d10) / max(surface, 1e-6);
                    if (rel < 0.02) { tb = 15u; } else if (rel < 0.05) { tb = 16u; } else if (rel < 0.1) { tb = 17u; }
                    else if (rel < 0.25) { tb = 18u; } else if (rel < 0.5) { tb = 19u; } else if (rel < 1.0) { tb = 20u; }
                    else { tb = 21u; }
                }
            }
            atomicAdd(&agree[tb], 1u);
        }
    }
}
";

    /// <summary>
    /// Fold one view's fixed-point census into the run's float totals and clear it for the next view. Per view the
    /// fixed-point sum is bounded by the pixel count times the scale (1024 x 680 px x 1024 &lt; 2^30), so it cannot
    /// wrap; across ~200 views it could, which is why it is folded every view.
    /// </summary>
    public const string FloaterFold = @"
@group(0) @binding(0) var<storage, read_write> census : array<u32>;   // 2 per splat, fixed point, cleared here
@group(0) @binding(1) var<storage, read_write> totals : array<f32>;   // 2 per splat: total, front
@group(0) @binding(2) var<uniform> dims : vec4<f32>;                  // x splat count, y fixed-point scale

@compute @workgroup_size(256)
fn floater_fold(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(dims.x)) { return; }
    let s = i * 2u;
    totals[s] = totals[s] + f32(census[s]) / dims.y;
    totals[s + 1u] = totals[s + 1u] + f32(census[s + 1u]) / dims.y;
    census[s] = 0u;
    census[s + 1u] = 0u;
}
";

    /// <summary>
    /// Classify each splat from the run's census: FLOATER when it was seen (total weight at least cfg.y) and at least
    /// cfg.x of its weight sat in front of the photos' surfaces. Writes opacity 0 into the packed row per the
    /// cfg.z mask (1 floaters, 2 unseen; the save keeps only splats with opacity, and a densify step right after prunes
    /// them), and always fills a histogram the host prints:
    /// hist[0..9] seen splats by front fraction (tenths), hist[10..19] the same weighted by total weight (x 10),
    /// hist[20] unseen splats, hist[21] floaters, hist[22] floaters' total weight (x 10), hist[23] seen splats' front weight (x 10).
    /// </summary>
    public const string FloaterClassify = @"
@group(0) @binding(0) var<storage, read_write> splats : array<f32>;   // 14 per splat
@group(0) @binding(1) var<storage, read>       totals : array<f32>;   // 2 per splat
@group(0) @binding(2) var<storage, read_write> hist   : array<atomic<u32>>;
@group(0) @binding(3) var<uniform>             cfg    : vec4<f32>;    // x front fraction, y min weight, z carve, w count

@compute @workgroup_size(256)
fn floater_classify(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= u32(cfg.w)) { return; }
    let total = totals[i * 2u];
    let front = totals[i * 2u + 1u];
    // cfg.z is a mask: 1 carves floaters, 2 carves the unseen (under cfg.y pixels of weight in every photo - nothing
    // vouches for them, and they can still show from a pose no photo was taken from).
    let mode = u32(cfg.z + 0.5);
    if (total < cfg.y) {
        atomicAdd(&hist[20], 1u);
        if ((mode & 2u) != 0u) { splats[i * 14u + 9u] = 0.0; }
        return;
    }
    let f = clamp(front / total, 0.0, 1.0);
    let b = min(u32(f * 10.0), 9u);
    let wq = u32(min(total * 10.0, 1.0e8));   // all weights sum to <= pixels x views (~1.4e8): x10 fits u32
    atomicAdd(&hist[b], 1u);
    atomicAdd(&hist[10u + b], wq);
    atomicAdd(&hist[23], u32(min(front * 10.0, 1.0e8)));   // all weight in front of the surfaces, floater or not
    if (f >= cfg.x) {
        atomicAdd(&hist[21], 1u);
        atomicAdd(&hist[22], wq);
        if ((mode & 1u) != 0u) { splats[i * 14u + 9u] = 0.0; }
    }
}
";

    /// <summary>
    /// Diagnostic: which splats paint ONE pixel, front to back - the forward pass's own walk (MIN_ALPHA, MAX_ALPHA, MIN_T)
    /// for the pixel cfg.xy, recording up to 16 contributors with blending weight at least cfg.z as (splat index bits,
    /// weight, alpha, depth). out[0] = count. One thread: a handful of pixels a run, never a training path.
    /// </summary>
    public const string PickPixel = Common + @"
@group(0) @binding(2) var<storage, read> ranges : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values : array<u32>;
@group(0) @binding(4) var<storage, read_write> picked : array<f32>;   // 1 + 16 x 4
@group(0) @binding(5) var<uniform> cfg : vec4<f32>;                  // x, y pixel; z min weight
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}

@compute @workgroup_size(1)
fn pick_pixel() {
    let px = u32(cfg.x);
    let py = u32(cfg.y);
    let tile = (py / TILE) * u.tiles.x + (px / TILE);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let range = ranges[tile];
    var t = 1.0;
    var count = 0u;
    for (var k = range.x; k < range.y; k = k + 1u) {
        let idx = values[k];
        let p = project(idx);
        if (!p.valid) { continue; }
        let g = splat_weight(p.conic, p.centre, pixel);
        if (g <= 0.0) { continue; }
        let alpha = min(MAX_ALPHA, p.opacity * g);
        if (alpha < MIN_ALPHA) { continue; }
        let test_t = t * (1.0 - alpha);
        if (test_t < MIN_T) { break; }
        let w = alpha * t;
        if (w >= cfg.z && count < 16u) {
            let o = 1u + count * 4u;
            picked[o] = bitcast<f32>(idx);
            picked[o + 1u] = w;
            picked[o + 2u] = alpha;
            picked[o + 3u] = p.depth;
            count = count + 1u;
        }
        t = test_t;
    }
    picked[0] = f32(count);
}
";

    /// <summary>
    /// Pass 5: backward for COLOUR and OPACITY, one workgroup per tile.
    ///
    /// The whole shape of this kernel is dictated by WebGPU having no f32 atomics, so a
    /// pixel-major scatter (each pixel atomically adding into every splat it touched) is not
    /// merely slow - it is unavailable. Instead:
    ///
    ///  - All 256 threads walk the tile's splat list BACK TO FRONT in LOCKSTEP. A thread whose
    ///    pixel never reached splat k simply contributes zero for it. Lockstep is what makes the
    ///    workgroup reduction below legal, and keeps every barrier in uniform control flow.
    ///  - For each splat the workgroup reduces its 256 per-pixel contributions to one value and
    ///    a single thread writes it to grad_per_key[k]. There is exactly one slot per
    ///    (tile, splat) pair, which is precisely what the sorted key array already enumerates,
    ///    so nothing is shared between workgroups and no atomics are needed here.
    ///  - A separate, much lighter scatter pass folds per-key gradients into per-splat totals.
    ///
    /// Transmittance is recovered the same way as the CPU oracle: start from the pixel's final
    /// T and divide out each splat's alpha walking backwards.
    /// </summary>
    public const string RasterBackward = Common + @"
@group(0) @binding(2) var<storage, read> ranges  : array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> values  : array<u32>;
@group(0) @binding(4) var<storage, read> final_t : array<f32>;   // 1 per pixel, from forward
@group(0) @binding(5) var<storage, read> end_idx : array<u32>;   // 1 per pixel, from forward
@group(0) @binding(6) var<storage, read> dL_dpix : array<f32>;   // 3 per pixel
// The display RGB emit_keys stored for this view (Common's project() calls this).
@group(0) @binding(11) var<storage, read> splat_colour : array<f32>;
fn splat_rgb(i : u32, pos : vec3<f32>, dc : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(splat_colour[i * 3u], splat_colour[i * 3u + 1u], splat_colour[i * 3u + 2u]);
}
// Nine gradients per KEY, split across THREE bindings of three.
//
// Not cosmetic: maxStorageBufferBindingSize is guaranteed to be only 128 MiB, and it applies
// per BINDING rather than per dispatch. As one buffer at 36 bytes a key the ceiling was about
// 3.7M keys, and a 580k-splat room wants 13 keys each - so it overflowed and lost gradients.
// Three bindings of 12 bytes each raise the same ceiling to about 11M.
@group(0) @binding(7) var<storage, read_write> grad_a : array<f32>;   // dR, dG, dB
@group(0) @binding(8) var<storage, read_write> grad_b : array<f32>;   // dOpacity, dCentre.x, dCentre.y
@group(0) @binding(9) var<storage, read_write> grad_c : array<f32>;   // dConic a, b, c
// AbsGS / gsplat absgrad: per splat and view, the SUM over its pixels of |dL/dmean2D| per axis - the
// abs taken PER PIXEL, before any sum, so opposite pulls inside one splat do not cancel (they do in
// the reference's signed sum: fine texture like grass under-densifies). Read by densify_accum when
// SplatTrainerGpu.AbsGrad is on. f32 bit patterns in u32 atomics, added by compare-exchange (WGSL has
// no float atomics); a splat's tiles are few, so the loop rarely spins.
@group(0) @binding(10) var<storage, read_write> densify_abs : array<atomic<u32>>; // 2 per splat: sum |dPx|,|dPy|
//SKY: @group(0) @binding(16) var<storage, read> sky_dot : array<f32>;   // &skymap: dot(sky behind the pixel, dL)
// Depth supervision (DepthVariant): reads dL/d(inverse depth) at depth_io[pixels + o], writes each key's dL/d(1/z) at
// depth_io[2 pixels + key]. Inverse depth blends exactly like a colour channel, so dL/d(alpha) gains the same term.
//DEPTH: @group(0) @binding(15) var<storage, read_write> depth_io : array<f32>;
// Free space (SplatTrainerGpu.FreeSpace, the //FREE: lines): per pixel the photo's surface as an inverse-depth
// threshold (0 = no map there) and the term's weight. Loss per pixel = the opacity piled up in front of the photo's
// surface, 1 - T_f (T_f = transmittance after the last splat in front of it); dL/d(alpha_i) = T_f / (1 - alpha_i) for
// every splat in front, 0 for the rest. Walking back to front, T_f is the transmittance the walk holds when it meets the
// first splat in front (the farthest of them), before undoing it. Same form as the background term below.
// A NEGATIVE weight is cover mode (SplatTrainerGpu.FreeSpaceCover): the term is scaled by B = 1 - T_final / T_f, the
// opacity BEHIND the splats in front (held constant in the step). A floater in front of a wall has B ~ 1 and gets the full
// push; splats in front of nothing (a blown-out window DAv3 calls far: Bathroom 2026-10-13, the push opened a see-through
// hole there) have B ~ 0 and keep their opacity.
// Solid surface (SplatTrainerGpu.SolidSurfaceWeight, TJ 2026-12-07: a see-through pine cone, walls that are not walls): the
// same map says the ray ENDS at the photo's surface, so the light left after the last splat nearer than (1 + margin) x that
// depth (T_s) is loss. A see-through object or a fog-thin wall leaves light through and pays; an opaque surface pays nothing.
// The true gradient: every splat nearer than the far threshold gets dL/dalpha = -w T_s / (1 - alpha).
//FREE: @group(0) @binding(17) var<storage, read> free_px : array<f32>;   // 4 per pixel: front 1/z, free weight, far 1/z, solid weight

fn densify_abs_add(i : u32, v : f32) {
    var old = atomicLoad(&densify_abs[i]);
    loop {
        let r = atomicCompareExchangeWeak(&densify_abs[i], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}

// Three tile-wide reductions, plus abs centre. 256*(16+16+4+8)=11 KB against 16 KB min.
// One pass rather than three sequential ones: the space is affordable and tripling the barrier
// count in the innermost loop is not.
var<workgroup> redA : array<vec4<f32>, 256>;   // dR, dG, dB, dOpacity
var<workgroup> redB : array<vec4<f32>, 256>;   // dCentreX, dCentreY, dConicA, dConicB
var<workgroup> redC : array<f32, 256>;         // dConicC
var<workgroup> redAbs : array<vec2<f32>, 256>; // |dCentreX|, |dCentreY| per pixel
//DEPTH: var<workgroup> redD : array<f32, 256>;   // dL/d(1/z) per pixel

// One batch of splats projected ONCE for the whole tile, as the forward does. Every thread used to
// call project() for every key - covariance, conic and SH colour 256 times over for one splat.
// 64 x (8 + 16 + 16 + 4) = 2.8 KB on top of the 11 KB above, inside the 16 KB minimum.
const BWD_BATCH : u32 = 64u;
var<workgroup> sb_centre : array<vec2<f32>, 64>;
var<workgroup> sb_conic  : array<vec3<f32>, 64>;
var<workgroup> sb_colour : array<vec3<f32>, 64>;
var<workgroup> sb_opacity: array<f32, 64>;   // 0 for an invalid projection: alpha 0 never hits
//DEPTH: var<workgroup> sb_invz : array<f32, 64>;
//FREE: var<workgroup> sb_z : array<f32, 64>;
// The furthest key any pixel of this tile reached (max end_idx). Keys behind it touch no pixel.
var<workgroup> tile_end_atomic : atomic<u32>;
var<workgroup> tile_end_plain : u32;

@compute @workgroup_size(16, 16, 1)
fn raster_backward(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let tile = wg.y * u.tiles.x + wg.x;
    let px = wg.x * TILE + (li % TILE);
    let py = wg.y * TILE + (li / TILE);
    let inside = px < u32(u.viewport.x) && py < u32(u.viewport.y);
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    let range = ranges[tile];

    var t = 1.0;
    var t_final = 1.0;
    var my_end = range.x;
    var dL = vec3<f32>(0.0);
//DEPTH:     var dLd = 0.0;
//FREE:     var free_thr = 0.0;
//FREE:     var free_w = 0.0;
//FREE:     var free_tf = -1.0;
//FREE:     var free_b = 1.0;
//FREE:     var solid_thr = 0.0;
//FREE:     var solid_w = 0.0;
//FREE:     var solid_ts = -1.0;
    var sky_term = 0.0;
    if (inside) {
        let o = py * u32(u.viewport.x) + px;
        t = final_t[o];
        t_final = t;
//SKY:         sky_term = sky_dot[o];
        // Clamp end_idx into this tile's key span. A stale/overflow-corrupted end past
        // range.y walked off the tile list; an end below range.x made reach never true
        // (STAGE PROBE: forward+loss live, max|gradPerKey|==0 on a subset of Truck views).
        // Forcing my_end=range.y fixed dead views (0/95) but cut supervised PSNR ~17→14
        // (MEASURED truck7k-endidfix) via bad T recovery past the MIN_T early-out - keep the
        // clamp. Dead views stay in the supervised set (Studio.Training) rather than dropping.
        my_end = min(max(end_idx[o], range.x), range.y);
        dL = vec3<f32>(dL_dpix[o * 3u + 0u], dL_dpix[o * 3u + 1u], dL_dpix[o * 3u + 2u]);
//DEPTH:         dLd = depth_io[u32(u.viewport.x) * u32(u.viewport.y) + o];
//FREE:         free_thr = free_px[o * 4u];
//FREE:         free_w = free_px[o * 4u + 1u];
//FREE:         solid_thr = free_px[o * 4u + 2u];
//FREE:         solid_w = free_px[o * 4u + 3u];
    }

    // Colour accumulated by everything BEHIND the splat currently being processed.
    var rec = vec3<f32>(0.0);
//DEPTH:     var rec_inv = 0.0;

    // Keys at or past every pixel's end were never applied by the forward: their gradients are
    // exactly zero. Write the zeros and start the walk at the furthest end instead of range.y.
    if (li == 0u) { atomicStore(&tile_end_atomic, range.x); }
    workgroupBarrier();
    if (inside) { atomicMax(&tile_end_atomic, my_end); }
    workgroupBarrier();
    if (li == 0u) { tile_end_plain = atomicLoad(&tile_end_atomic); }
    let tile_end = workgroupUniformLoad(&tile_end_plain);
    for (var z = tile_end + li; z < range.y; z = z + 256u) {
        grad_a[z * 3u + 0u] = 0.0; grad_a[z * 3u + 1u] = 0.0; grad_a[z * 3u + 2u] = 0.0;
        grad_b[z * 3u + 0u] = 0.0; grad_b[z * 3u + 1u] = 0.0; grad_b[z * 3u + 2u] = 0.0;
        grad_c[z * 3u + 0u] = 0.0; grad_c[z * 3u + 1u] = 0.0; grad_c[z * 3u + 2u] = 0.0;
//DEPTH:         depth_io[2u * u32(u.viewport.x) * u32(u.viewport.y) + z] = 0.0;
    }

    // Back to front, in lockstep, a batch at a time. tile_end and range.x are uniform, so every
    // barrier below is reached by every invocation.
    var hi = tile_end;
    loop {
        if (hi <= range.x) { break; }
        let lo = max(range.x, select(0u, hi - BWD_BATCH, hi >= BWD_BATCH));
        let count = hi - lo;
        if (li < count) {
            let q = project(values[lo + li]);
            sb_centre[li] = q.centre;
            sb_conic[li] = q.conic;
            sb_colour[li] = q.colour;
            sb_opacity[li] = select(0.0, q.opacity, q.valid);
//DEPTH:             sb_invz[li] = select(0.0, 1.0 / max(q.depth, 1e-6), q.valid);
//FREE:             sb_z[li] = select(0.0, q.depth, q.valid);
        }
        workgroupBarrier();

    var k = hi;
    loop {
        if (k <= lo) { break; }
        k = k - 1u;
        let s = k - lo;

        var contrib = vec4<f32>(0.0);
        var geom = vec4<f32>(0.0);
        var geom_cc = 0.0;
        var abs_c = vec2<f32>(0.0);
//DEPTH:         var contrib_d = 0.0;

        // Gates as BOOL LOCALS, then ONE branch. Nested `if (a) { if (b) { if (c) } }` on this
        // WebGPU path has dropped every thread with zero GPU errors before
        // (fb-wgsl-inline-predicate-drops-all; MEASURED Truck: 4-8/95 views forward+loss live,
        // max|gradPerKey|==0). A compound short-circuit inline is the same trap.
        let reach = inside && (k < my_end);
        var p : Projected;
        p.centre = sb_centre[s];
        p.conic = sb_conic[s];
        p.colour = sb_colour[s];
        p.opacity = sb_opacity[s];
        p.valid = p.opacity > 0.0;
        let g = select(0.0, splat_weight(p.conic, p.centre, pixel), reach && p.valid);
        let raw_alpha = p.opacity * g;
        let alpha = min(MAX_ALPHA, raw_alpha);
        let hit = reach && p.valid && (g > 0.0) && (alpha >= MIN_ALPHA);
        if (hit) {
            // Undo this splat to recover the transmittance it rendered against.
            // Floor the divisor so a 1-ulp disagreement at the MAX_ALPHA edge
            // cannot Inf and wipe the rest of the reverse recurrence. Cap the
            // recovered T so a long saturated reverse walk cannot NaN the tile.
//FREE:             let free_front = free_thr > 0.0 && sb_z[s] > 0.0 && 1.0 / sb_z[s] > free_thr;
//FREE:             let free_first = free_front && free_tf < 0.0;
//FREE:             free_tf = select(free_tf, t, free_first);
//FREE:             free_b = select(free_b, select(1.0, clamp(1.0 - t_final / max(t, 1e-6), 0.0, 1.0), free_w < 0.0), free_first);
//FREE:             let solid_in = solid_w != 0.0 && sb_z[s] > 0.0 && 1.0 / sb_z[s] >= solid_thr;
//FREE:             solid_ts = select(solid_ts, t, solid_in && solid_ts < 0.0);
            t = clamp(t / max(1.0 - alpha, 1e-4), 0.0, 1e4);
            let w = alpha * t;

            contrib = vec4<f32>(w * dL.x, w * dL.y, w * dL.z, 0.0);

            var op_extra = 0.0;   // an opacity-only gradient term (the //FREE: solid surface with &solidgeom=0)
            var dL_dalpha =
                (p.colour.x - rec.x) * t * dL.x +
                (p.colour.y - rec.y) * t * dL.y +
                (p.colour.z - rec.z) * t * dL.z;
            // The background behind the pixel is scaled by T_final = prod(1 - alpha_j): its share falls as this alpha
            // rises (the reference backward.cu's bg_dot_dpixel term). Exactly zero when background is zero.
            dL_dalpha = dL_dalpha - t_final / max(1.0 - alpha, 1e-4) * dot(u.background.xyz, dL);
            // &skymap: the learned sky behind the pixel is a per-pixel background (sky_dot = dot(sky, dL)).
            dL_dalpha = dL_dalpha - t_final / max(1.0 - alpha, 1e-4) * sky_term;
//FREE:             dL_dalpha = dL_dalpha + select(0.0, abs(free_w) * free_b * free_tf / max(1.0 - alpha, 1e-4), free_front);
//FREE:             let solid_d = select(0.0, abs(solid_w) * solid_ts / max(1.0 - alpha, 1e-4), solid_in);
//FREE:             dL_dalpha = dL_dalpha - select(solid_d, 0.0, solid_w < 0.0);
//FREE:             op_extra = -select(0.0, solid_d, solid_w < 0.0);   // &solidgeom=0: the opacity only, never the geometry
//DEPTH:             dL_dalpha = dL_dalpha + (sb_invz[s] - rec_inv) * t * dLd;
//DEPTH:             contrib_d = w * dLd;

            // A CLAMPED alpha is constant in opacity, so its derivative is zero.
            // Dropping this guard produces a phantom gradient that drives opacity
            // up without bound. select(), not a nested if - same WebGPU trap as above.
            let soft = raw_alpha < MAX_ALPHA;
            contrib.w = select(0.0, g * (dL_dalpha + op_extra), soft);

            // Geometry, at the 2D level. The chain on to position, scale and
            // rotation is linear in these and depends only on the splat and the
            // view, so it runs ONCE PER SPLAT after the scatter - not per pixel.
            // Mirrors SplatRasterizer.Backward, which is finite-difference
            // verified, and SplatTileRasterizer.Backward, which the GPU gate
            // compares against.
            let d = pixel - p.centre;
            let dL_dpower = select(0.0, p.opacity * dL_dalpha * g, soft);
            let dCx = dL_dpower * (p.conic.x * d.x + p.conic.y * d.y);
            let dCy = dL_dpower * (p.conic.z * d.y + p.conic.y * d.x);
            geom = vec4<f32>(
                dCx,
                dCy,
                dL_dpower * (-0.5 * d.x * d.x),
                dL_dpower * (-d.x * d.y));
            geom_cc = dL_dpower * (-0.5 * d.y * d.y);
            // AbsGS: take abs PER PIXEL before the tile sum. |sum| cancels.
            abs_c = vec2<f32>(abs(dCx), abs(dCy));

            rec = alpha * p.colour + (1.0 - alpha) * rec;
//DEPTH:             rec_inv = alpha * sb_invz[s] + (1.0 - alpha) * rec_inv;
        }

        // Reduce this contribution across the tile's 256 pixels.
        redA[li] = contrib;
        redB[li] = geom;
        redC[li] = geom_cc;
        redAbs[li] = abs_c;
//DEPTH:         redD[li] = contrib_d;
        workgroupBarrier();
        var stride = 128u;
        loop {
            if (stride == 0u) { break; }
            if (li < stride) {
                redA[li] = redA[li] + redA[li + stride];
                redB[li] = redB[li] + redB[li + stride];
                redC[li] = redC[li] + redC[li + stride];
                // SUM of per-pixel |dCentre| (AbsGS). The earlier MAX dated from a pixel-unit,
                // fixed-point bar (Truck 7K: 828 splits, 0 clones); with the reference's NDC scaling
                // and gsplat's 8e-4 absgrad bar the sum is the published criterion.
                redAbs[li] = redAbs[li] + redAbs[li + stride];
//DEPTH:                 redD[li] = redD[li] + redD[li + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (li == 0u) {
            let b3 = k * 3u;
            grad_a[b3 + 0u] = redA[0].x;
            grad_a[b3 + 1u] = redA[0].y;
            grad_a[b3 + 2u] = redA[0].z;
            grad_b[b3 + 0u] = redA[0].w;
            grad_b[b3 + 1u] = redB[0].x;
            grad_b[b3 + 2u] = redB[0].y;
            grad_c[b3 + 0u] = redB[0].z;
            grad_c[b3 + 1u] = redB[0].w;
            grad_c[b3 + 2u] = redC[0];
//DEPTH:             depth_io[2u * u32(u.viewport.x) * u32(u.viewport.y) + k] = redD[0];

            // This tile's sum of per-pixel |dCentre| into the splat's per-view total.
            let splat = values[k];
            if (redAbs[0].x != 0.0) { densify_abs_add(splat * 2u, redAbs[0].x); }
            if (redAbs[0].y != 0.0) { densify_abs_add(splat * 2u + 1u, redAbs[0].y); }
        }
        workgroupBarrier();
    }
        hi = lo;
    }
}
";


    /// <summary>
    /// <see cref="RasterBackward"/> with the per-key tile reduction done by subgroup operations (WebGPU <c>subgroups</c>):
    /// each subgroup sums its pixels' gradients with <c>subgroupAdd</c>, one lane per subgroup parks the partial in a slot,
    /// and thread 0 adds the (256 / subgroup size) partials - ONE workgroup barrier a key instead of the tree's nine.
    /// The slots are double-buffered by key parity: thread 0 reads buffer k&amp;1 before it reaches key k-1's barrier, and no
    /// thread writes that buffer again until key k-2. The backward + scatter were 56% of a Counter step (parity
    /// 2026-10-09; Brush does a subgroup add per splat). Opt-in, <see cref="SplatTrainerGpu.UseSubgroupBackward"/>, and
    /// only on a device created with the feature. Float sums in another order: last-bit differences only.
    /// </summary>
    public static string SubgroupBackward(string rasterBackward)
    {
        // The span from the reduction to the end of the key loop is replaced whole (thread 0's write-out moves after it).
        int a = rasterBackward.IndexOf(RedOld, StringComparison.Ordinal);
        int b = rasterBackward.IndexOf(TailOld, StringComparison.Ordinal);
        if (!rasterBackward.Contains(DeclOld) || a < 0 || b < a)
            throw new InvalidOperationException("SubgroupBackward: RasterBackward changed - update the subgroup reduction");
        string body = rasterBackward.Substring(0, a) + SpanNew + rasterBackward.Substring(b + TailOld.Length);
        return "enable subgroups;" + Environment.NewLine + "diagnostic(off, subgroup_uniformity);" + Environment.NewLine + body.Replace(DeclOld, DeclNew);
    }


    /// <summary>
    /// <see cref="SubgroupBackward"/> with the scatter pass folded in (<c>&amp;fusescatter=1</c>): the end-of-batch write-out
    /// adds each key's nine gradients straight into the per-splat totals (f32 compare-exchange, the scatter's rules: zero
    /// and non-finite skipped, same slots) instead of writing per-key buffers for a second pass to read. Binding 7 is the
    /// totals; 8 and 9 are gone. Not for the depth-supervised build (it keeps per-key dL/d(1/z) and the scatter).
    /// </summary>
    public static string FusedScatterBackward(string rasterBackward)
    {
        string s = SubgroupBackward(rasterBackward);
        foreach (var (old, nu) in new[] { (FuseBindOld, FuseBindNew), (FuseZeroOld, ""), (FuseOutOld, FuseOutNew) })
        {
            if (!s.Contains(old)) throw new InvalidOperationException("FusedScatterBackward: RasterBackward changed - update the fusion");
            s = s.Replace(old, nu);
        }
        return s;
    }
    const string FuseBindOld = @"@group(0) @binding(7) var<storage, read_write> grad_a : array<f32>;   // dR, dG, dB
@group(0) @binding(8) var<storage, read_write> grad_b : array<f32>;   // dOpacity, dCentre.x, dCentre.y
@group(0) @binding(9) var<storage, read_write> grad_c : array<f32>;   // dConic a, b, c
";
    const string FuseBindNew = @"@group(0) @binding(7) var<storage, read_write> grad_fixed : array<atomic<u32>>; // f32 bits, 9 per splat (FusedScatterBackward)
const FINITE_MAX : f32 = 3.0e38;
fn grad_add(idx : u32, v : f32) {
    if (v == 0.0 || !(abs(v) <= FINITE_MAX)) { return; }
    var old = atomicLoad(&grad_fixed[idx]);
    loop {
        let r = atomicCompareExchangeWeak(&grad_fixed[idx], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}
";
    const string FuseZeroOld = @"    for (var z = tile_end + li; z < range.y; z = z + 256u) {
        grad_a[z * 3u + 0u] = 0.0; grad_a[z * 3u + 1u] = 0.0; grad_a[z * 3u + 2u] = 0.0;
        grad_b[z * 3u + 0u] = 0.0; grad_b[z * 3u + 1u] = 0.0; grad_b[z * 3u + 2u] = 0.0;
        grad_c[z * 3u + 0u] = 0.0; grad_c[z * 3u + 1u] = 0.0; grad_c[z * 3u + 2u] = 0.0;
//DEPTH:         depth_io[2u * u32(u.viewport.x) * u32(u.viewport.y) + z] = 0.0;
    }
";
    const string FuseOutOld = @"            let kk = lo + li;
            let b3 = kk * 3u;
            grad_a[b3 + 0u] = bA[li].x;
            grad_a[b3 + 1u] = bA[li].y;
            grad_a[b3 + 2u] = bA[li].z;
            grad_b[b3 + 0u] = bA[li].w;
            grad_b[b3 + 1u] = bB[li].x;
            grad_b[b3 + 2u] = bB[li].y;
            grad_c[b3 + 0u] = bB[li].z;
            grad_c[b3 + 1u] = bB[li].w;
            grad_c[b3 + 2u] = bC[li];
";
    const string FuseOutNew = @"            let kk = lo + li;
            let o9 = values[kk] * 9u;
            grad_add(o9 + 0u, bA[li].x); grad_add(o9 + 1u, bA[li].y); grad_add(o9 + 2u, bA[li].z);
            grad_add(o9 + 3u, bA[li].w); grad_add(o9 + 4u, bB[li].x); grad_add(o9 + 5u, bB[li].y);
            grad_add(o9 + 6u, bB[li].z); grad_add(o9 + 7u, bB[li].w); grad_add(o9 + 8u, bC[li]);
";

    const string DeclOld = @"var<workgroup> redA : array<vec4<f32>, 256>;   // dR, dG, dB, dOpacity
var<workgroup> redB : array<vec4<f32>, 256>;   // dCentreX, dCentreY, dConicA, dConicB
var<workgroup> redC : array<f32, 256>;         // dConicC
var<workgroup> redAbs : array<vec2<f32>, 256>; // |dCentreX|, |dCentreY| per pixel
//DEPTH: var<workgroup> redD : array<f32, 256>;   // dL/d(1/z) per pixel
";
    const string RedOld = @"        // Reduce this contribution across the tile's 256 pixels.
        redA[li] = contrib;
        redB[li] = geom;
        redC[li] = geom_cc;
        redAbs[li] = abs_c;
//DEPTH:         redD[li] = contrib_d;
        workgroupBarrier();
        var stride = 128u;
        loop {
            if (stride == 0u) { break; }
            if (li < stride) {
                redA[li] = redA[li] + redA[li + stride];
                redB[li] = redB[li] + redB[li + stride];
                redC[li] = redC[li] + redC[li + stride];
                // SUM of per-pixel |dCentre| (AbsGS). The earlier MAX dated from a pixel-unit,
                // fixed-point bar (Truck 7K: 828 splits, 0 clones); with the reference's NDC scaling
                // and gsplat's 8e-4 absgrad bar the sum is the published criterion.
                redAbs[li] = redAbs[li] + redAbs[li + stride];
//DEPTH:                 redD[li] = redD[li] + redD[li + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (li == 0u) {";
    const string TailOld = @"            if (redAbs[0].x != 0.0) { densify_abs_add(splat * 2u, redAbs[0].x); }
            if (redAbs[0].y != 0.0) { densify_abs_add(splat * 2u + 1u, redAbs[0].y); }
        }
        workgroupBarrier();
    }
        hi = lo;";
    const string SpanNew = @"        // Reduce this contribution across the tile's 256 pixels: within each subgroup in hardware, then the partials.
        // A subgroup none of whose pixels this splat touches has nothing to add: skip its reduction (gsplat skips such
        // warps the same way). Most keys cover a fraction of a 16x16 tile. subgroupAny is uniform within the subgroup,
        // which is all the subgroup operations below need (diagnostic(off, subgroup_uniformity) at the top).
        let par = k & 1u;
        if (subgroupAny(hit)) {
            let rA = subgroupAdd(contrib);
            let rB = subgroupAdd(geom);
            let rC = subgroupAdd(geom_cc);
            let rAbs = subgroupAdd(abs_c);
//DEPTH:             let rD = subgroupAdd(contrib_d);
            if (subgroupElect()) {
                let slot = par * 64u + atomicAdd(&sg_count[par], 1u);
                sgA[slot] = rA; sgB[slot] = rB; sgC[slot] = rC; sgAbs[slot] = rAbs;
//DEPTH:                 sgD[slot] = rD;
            }
        }
        workgroupBarrier();

        // Thread 0 only parks the key's totals; the global writes and AbsGS atomics happen after the batch, one key an
        // invocation - they used to sit on every key's critical path with 255 invocations waiting.
        if (li == 0u) {
            let n = atomicLoad(&sg_count[par]);
            atomicStore(&sg_count[par], 0u);
            var tA = vec4<f32>(0.0); var tB = vec4<f32>(0.0); var tC = 0.0; var tAbs = vec2<f32>(0.0);
//DEPTH:             var tD = 0.0;
            for (var j = 0u; j < n; j = j + 1u) {
                let q = par * 64u + j;
                tA = tA + sgA[q]; tB = tB + sgB[q]; tC = tC + sgC[q]; tAbs = tAbs + sgAbs[q];
//DEPTH:                 tD = tD + sgD[q];
            }
            bA[s] = tA; bB[s] = tB; bC[s] = tC; bAbs[s] = tAbs;
//DEPTH:             bD[s] = tD;
        }
    }
        // The batch's totals out in parallel.
        workgroupBarrier();
        if (li < count) {
            let kk = lo + li;
            let b3 = kk * 3u;
            grad_a[b3 + 0u] = bA[li].x;
            grad_a[b3 + 1u] = bA[li].y;
            grad_a[b3 + 2u] = bA[li].z;
            grad_b[b3 + 0u] = bA[li].w;
            grad_b[b3 + 1u] = bB[li].x;
            grad_b[b3 + 2u] = bB[li].y;
            grad_c[b3 + 0u] = bB[li].z;
            grad_c[b3 + 1u] = bB[li].w;
            grad_c[b3 + 2u] = bC[li];
//DEPTH:             depth_io[2u * u32(u.viewport.x) * u32(u.viewport.y) + kk] = bD[li];
            let splat = values[kk];
            if (bAbs[li].x != 0.0) { densify_abs_add(splat * 2u, bAbs[li].x); }
            if (bAbs[li].y != 0.0) { densify_abs_add(splat * 2u + 1u, bAbs[li].y); }
        }
        hi = lo;";
    const string DeclNew = @"// Subgroup partials (SubgroupBackward): 2 buffers (key parity) x up to 64 subgroups (256 / the smallest size, 4).
var<workgroup> sgA : array<vec4<f32>, 128>;   // dR, dG, dB, dOpacity
var<workgroup> sgB : array<vec4<f32>, 128>;   // dCentreX, dCentreY, dConicA, dConicB
var<workgroup> sgC : array<f32, 128>;         // dConicC
var<workgroup> sgAbs : array<vec2<f32>, 128>; // sum |dCentreX|, |dCentreY|
//DEPTH: var<workgroup> sgD : array<f32, 128>;  // dL/d(1/z)
var<workgroup> sg_count : array<atomic<u32>, 2>;
// One batch's per-key totals (thread 0 fills them key by key), written out by the whole tile after the batch.
var<workgroup> bA : array<vec4<f32>, 64>;
var<workgroup> bB : array<vec4<f32>, 64>;
var<workgroup> bC : array<f32, 64>;
var<workgroup> bAbs : array<vec2<f32>, 64>;
//DEPTH: var<workgroup> bD : array<f32, 64>;
";
    /// <summary>
    /// Pass 6: fold per-(tile, splat) gradients into per-splat totals.
    ///
    /// This is the only place atomics are needed, and the traffic is one add per KEY rather
    /// than one per (pixel, splat) - smaller by roughly the pixel count of a tile.
    ///
    /// The accumulator holds IEEE f32 bit patterns and is summed with a compare-exchange loop.
    /// WebGPU has no float atomicAdd, and the fixed-point substitute that used to live here was
    /// the root cause of the soft Truck reconstructions: with one i32 scale per slot, either the
    /// conic wrapped (wrong sign), rounded to zero (no scale/rotation learning), or was hard
    /// clamped per key at +-1e5 quanta (MEASURED 2026-09-22: p50 of conic keys sat AT the
    /// clamp). The clamp is not a uniform attenuation Adam can undo - it turns each of the three
    /// conic components into a sign count, and adam_geometry then chains a distorted a:b:c ratio
    /// into scale and rotation. Twelve 2K gates in one day were spent fitting that scale.
    /// Float accumulation has no scale to fit and nothing to wrap.
    /// </summary>
    public const string ScatterGradients = @"
@group(0) @binding(0) var<storage, read>       grad_a     : array<f32>;   // dR, dG, dB
@group(0) @binding(1) var<storage, read>       grad_b     : array<f32>;   // dOpacity, dCentre.xy
@group(0) @binding(2) var<storage, read>       grad_c     : array<f32>;   // dConic a, b, c
@group(0) @binding(3) var<storage, read>       values     : array<u32>;
@group(0) @binding(4) var<storage, read_write> grad_fixed : array<atomic<u32>>; // f32 bits, 9 per splat
@group(0) @binding(5) var<uniform>             counts     : vec4<u32>;   // x = key count, y = 2 x pixels (DepthVariant)
// Depth supervision (DepthVariant): each key's dL/d(1/z) (depth_io[counts.y + key]) summed per splat.
//DEPTH: @group(0) @binding(6) var<storage, read> depth_io : array<f32>;
//DEPTH: @group(0) @binding(7) var<storage, read_write> grad_invz : array<atomic<u32>>;
//DEPTH: fn atomic_add_invz(idx : u32, v : f32) {
//DEPTH:     var old = atomicLoad(&grad_invz[idx]);
//DEPTH:     loop {
//DEPTH:         let r = atomicCompareExchangeWeak(&grad_invz[idx], old, bitcast<u32>(bitcast<f32>(old) + v));
//DEPTH:         if (r.exchanged) { break; }
//DEPTH:         old = r.old_value;
//DEPTH:     }
//DEPTH: }

const GRADS_PER_SPLAT : u32 = 9u;
// abs(v) <= FINITE_MAX is false for NaN (unordered) and for +-Inf.
const FINITE_MAX : f32 = 3.0e38;

// Float atomic add emulated on the u32 bit pattern. The loop retries only when another key
// landed on the same splat slot between the load and the exchange; a splat is touched by tens
// to hundreds of keys, spread over the whole dispatch, so contention is short-lived.
fn atomic_add_f32(idx : u32, v : f32) {
    var old = atomicLoad(&grad_fixed[idx]);
    loop {
        let nw = bitcast<u32>(bitcast<f32>(old) + v);
        let r = atomicCompareExchangeWeak(&grad_fixed[idx], old, nw);
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}

// 2D workgroup grid - see the note on tile_ranges.
@compute @workgroup_size(64)
fn scatter_gradients(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) nwg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let k = (wg.y * nwg.x + wg.x) * 64u + li;
    if (k >= counts.x) { return; }

    let splat = values[k];
    let b3 = k * 3u;
    let out = splat * GRADS_PER_SPLAT;

    // Densify absgrad is accumulated in raster_backward (per-pixel |dCentre|), not here:
    // |sum over tile| still cancels opposing pixels inside one key.
    // Zero keys are skipped so they cost no CAS traffic; most keys carry some gradient.
    // Non-finite keys are skipped too: one NaN would otherwise poison the splat's total for
    // this step (the i32 path dropped them by accident at i32(round(NaN))). The stage probe
    // counts NaN keys so this cannot hide a NaN source.
    for (var c = 0u; c < 3u; c = c + 1u) {
        let va = grad_a[b3 + c];
        if (va != 0.0 && abs(va) <= FINITE_MAX) { atomic_add_f32(out + c, va); }

        let vb = grad_b[b3 + c];
        if (vb != 0.0 && abs(vb) <= FINITE_MAX) { atomic_add_f32(out + 3u + c, vb); }

        let vc = grad_c[b3 + c];
        if (vc != 0.0 && abs(vc) <= FINITE_MAX) { atomic_add_f32(out + 6u + c, vc); }
    }
//DEPTH:     let vd = depth_io[counts.y + k];
//DEPTH:     if (vd != 0.0 && abs(vd) <= FINITE_MAX) { atomic_add_invz(splat, vd); }
}
";

    /// <summary>
    /// Pass 7: L1 loss and its gradient w.r.t. the rendered image, in one pass.
    ///
    /// The forward's colour buffer is compared against the target image and dL/d(pixel) is
    /// written for the backward kernel. Weighted by <c>weights.x</c> (= ImageQuality.LambdaL1)
    /// so the D-SSIM term can add the remaining share into the same buffer.
    ///
    /// The loss is reduced per workgroup in float and summed by <see cref="LossReduce"/> (WebGPU has no float atomics,
    /// and a per-pixel fixed-point atomic rounded every pixel's share to nothing at high resolution).
    /// </summary>
    public const string LossL1 = @"
@group(0) @binding(0) var<storage, read>       rendered : array<f32>;   // 3 per pixel
// 'target' is a RESERVED KEYWORD in WGSL; the binding has to be named something else.
@group(0) @binding(1) var<storage, read>       ref_image : array<f32>;  // 3 per pixel
@group(0) @binding(2) var<storage, read_write> dL_dpix  : array<f32>;   // 3 per pixel
@group(0) @binding(3) var<storage, read_write> loss_partial : array<f32>; // one per workgroup: sum of |d| over its pixels
@group(0) @binding(4) var<uniform>             dims     : vec4<u32>;    // x = pixels, y = workgroups per grid row, z = workgroups
@group(0) @binding(5) var<uniform>             weights  : vec4<f32>;    // x = L1 weight (0.8)

var<workgroup> wg_sum : array<f32, 64>;

// A 2D grid of 64-pixel workgroups (one dimension caps at 65,535 workgroups = 4.2 MP). Every invocation reaches the
// barriers; out-of-range pixels contribute 0.
@compute @workgroup_size(64)
fn loss_l1(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
    let group = wid.y * dims.y + wid.x;
    let p = group * 64u + lid;
    let n = f32(dims.x * 3u);
    let w = weights.x;
    var total = 0.0;
    if (p < dims.x) {
        for (var c = 0u; c < 3u; c = c + 1u) {
            let i = p * 3u + c;
            let d = rendered[i] - ref_image[i];
            total = total + abs(d);
            // d|x|/dx = sign(x), averaged over every channel of every pixel, scaled by lambda_L1.
            dL_dpix[i] = w * sign(d) / n;
        }
    }
    wg_sum[lid] = total;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
        workgroupBarrier();
    }
    if (lid == 0u && group < dims.z) { loss_partial[group] = wg_sum[0]; }
}
";

    /// <summary>
    /// Pass 7b: the step's L1 loss from <see cref="LossL1"/>'s per-workgroup partial sums, added (float) to the running
    /// sum the host reads every so many steps. One workgroup.
    /// </summary>
    /// <remarks>
    /// 🔴 The loss used to be added per PIXEL into an int32 in 2^20 fixed point: w * |d| / (3 * pixels) * 2^20, rounded.
    /// At 1200x1600 a typical pixel's share is ~0.03 and rounded to 0, so the reported loss was 0.000000 for the whole
    /// run, and lower resolutions read biased low late in training (MEASURED 2026-10-02, Bathroom: 0.0035 at 720,
    /// 0.00014 at 1024, 0 at 1600). Only the REPORT was wrong; the gradients are separate.
    /// </remarks>
    public const string LossReduce = @"
@group(0) @binding(0) var<storage, read>       loss_partial : array<f32>;
@group(0) @binding(1) var<storage, read_write> loss_sum     : array<f32>;   // [0] = sum of per-step losses since the last read
@group(0) @binding(2) var<uniform>             dims         : vec4<u32>;    // x = pixels, z = partial count
@group(0) @binding(3) var<uniform>             weights      : vec4<f32>;    // x = L1 weight

var<workgroup> red : array<f32, 256>;

@compute @workgroup_size(256)
fn loss_reduce(@builtin(local_invocation_index) lid : u32) {
    var s = 0.0;
    for (var i = lid; i < dims.z; i = i + 256u) { s = s + loss_partial[i]; }
    red[lid] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid < k) { red[lid] = red[lid] + red[lid + k]; }
        workgroupBarrier();
    }
    if (lid == 0u) { loss_sum[0] = loss_sum[0] + weights.x * red[0] / f32(dims.x * 3u); }
}
";

    /// <summary>
    /// Depth supervision (the reference 3DGS's <c>-d</c>): L1 between the rendered inverse depth sum(w_i / z_i) and the
    /// photo's monocular depth, scaled to the scene by DepthFusionInit (median ratio to the SfM points), as inverse depth.
    /// The map covers the whole photo at the depth model's resolution and is sampled bilinearly at the training pixel's
    /// normalised position. dL/d(inverse depth) = lambda sign(diff) / pixels into depth_io[pixels + p]; a pixel whose four
    /// map samples are not all positive gets 0. Per-workgroup |diff| sums into loss_partial for <see cref="LossReduce"/>.
    /// </summary>
    public const string InvDepthL1 = @"
struct DepthCfg {
    f : vec4<f32>,   // x = lambda, y = depth scale, z = map width, w = map height
    n : vec4<u32>,   // x = viewport width, y = viewport height, z = map offset (floats) in depth_maps
};
@group(0) @binding(0) var<storage, read_write> depth_io     : array<f32>;
@group(0) @binding(1) var<storage, read>       depth_maps   : array<f32>;
@group(0) @binding(2) var<storage, read_write> loss_partial : array<f32>;
@group(0) @binding(3) var<uniform>             dims         : vec4<u32>;   // x = pixels, y = workgroups per grid row, z = workgroups
@group(0) @binding(4) var<uniform>             cfg          : DepthCfg;

var<workgroup> wg_sum : array<f32, 64>;

fn map_at(x : i32, y : i32) -> f32 {
    let mw = i32(cfg.f.z);
    let mh = i32(cfg.f.w);
    return depth_maps[cfg.n.z + u32(clamp(y, 0, mh - 1) * mw + clamp(x, 0, mw - 1))];
}

@compute @workgroup_size(64)
fn inv_depth_l1(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
    let group = wid.y * dims.y + wid.x;
    let p = group * 64u + lid;
    let pixels = dims.x;
    var total = 0.0;
    if (p < pixels) {
        let px = p % cfg.n.x;
        let py = p / cfg.n.x;
        let fx = (f32(px) + 0.5) * cfg.f.z / f32(cfg.n.x) - 0.5;
        let fy = (f32(py) + 0.5) * cfg.f.w / f32(cfg.n.y) - 0.5;
        let x0 = i32(floor(fx));
        let y0 = i32(floor(fy));
        let ax = fx - f32(x0);
        let ay = fy - f32(y0);
        let d00 = map_at(x0, y0);
        let d10 = map_at(x0 + 1, y0);
        let d01 = map_at(x0, y0 + 1);
        let d11 = map_at(x0 + 1, y0 + 1);
        var g = 0.0;
        if (min(min(d00, d10), min(d01, d11)) > 0.0) {
            let d = mix(mix(d00, d10, ax), mix(d01, d11, ax), ay) * cfg.f.y;
            let diff = depth_io[p] - 1.0 / d;
            total = abs(diff);
            g = cfg.f.x * sign(diff) / f32(pixels);
        }
        depth_io[pixels + p] = g;
    }
    wg_sum[lid] = total;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
        workgroupBarrier();
    }
    if (lid == 0u && group < dims.z) { loss_partial[group] = wg_sum[0]; }
}
";

    /// <summary>
    /// Free space (SplatTrainerGpu.FreeSpace): per pixel of the current view, the photo's surface as an inverse-depth
    /// threshold for the backward's //FREE: lines - 1 / ((1 - margin) x the nearest map depth within the radius x the
    /// map's scale) - and the term's weight. Pixel to map exactly as the floater census maps them (FloaterCensus), so the
    /// census measures the same loss (its front weight summed per pixel is 1 - T_f). No map or no depth: 0, 0.
    /// </summary>
    public const string FreeSpacePrep = @"
struct FreeCfg {
    f : vec4<f32>,   // x = map scale (0 = no map), y = map width, z = map height, w = min radius (map px)
    g : vec4<f32>,   // x = 1 - margin, y = weight per pixel, z = 1: cover mode (the weight is written negative), w = far cut (world; 0 = none)
    h : vec4<f32>,   // x = 1 + solid margin, y = solid-surface weight per pixel, z/w = detail gate lo/hi (w <= z: no gate)
    e : vec4<f32>,   // x = depth-edge guard radius (map px; 0 = off), y = max/min depth ratio above which the solid push is off, z = 1: agreement map, w = 1: opacity only
    n : vec4<u32>,   // x = viewport width, y = viewport height, z = map offset (floats), w = 1: free space only where the agreement map corroborates
};
@group(0) @binding(0) var<storage, read> depth_maps : array<f32>;
@group(0) @binding(1) var<storage, read_write> free_px : array<f32>;   // 4 per pixel (SplatTrainerShaders backward //FREE:)
@group(0) @binding(3) var<storage, read> target_rgb : array<f32>;     // the step's photo, 3 per pixel (the detail gate)
@group(0) @binding(4) var<storage, read> agree_maps : array<f32>;     // DepthFusionInit agreement, the maps' layout (cfg.e.z)

fn lum_at(x : i32, y : i32) -> f32 {
    let w = i32(cfg.n.x);
    let h = i32(cfg.n.y);
    let q = u32(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)) * 3u;
    return 0.299 * target_rgb[q] + 0.587 * target_rgb[q + 1u] + 0.114 * target_rgb[q + 2u];
}

// Local detail of the photo at a pixel: |Laplacian| of luminance averaged over 3x3. Shifting a surface by a pixel changes
// the image only where there is detail, so the solid-surface push costs the photos little where this is small (an
// out-of-focus room, a plain wall) and is gated off where it is large (Lego, foliage: Kitchen / Bicycle 2026-12-07).
fn detail_at(x : i32, y : i32) -> f32 {
    var e = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx = x + dx;
            let cy = y + dy;
            e = e + abs(4.0 * lum_at(cx, cy) - lum_at(cx - 1, cy) - lum_at(cx + 1, cy) - lum_at(cx, cy - 1) - lum_at(cx, cy + 1));
        }
    }
    return e / 9.0;
}
@group(0) @binding(2) var<uniform> cfg : FreeCfg;

fn map_at(x : i32, y : i32) -> f32 {
    let mw = i32(cfg.f.y);
    let mh = i32(cfg.f.z);
    return depth_maps[cfg.n.z + u32(clamp(y, 0, mh - 1) * mw + clamp(x, 0, mw - 1))];
}

@compute @workgroup_size(256)
fn free_space_prep(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= cfg.n.x * cfg.n.y) { return; }
    var thr = 0.0;
    var far = 0.0;
    if (cfg.f.x > 0.0) {
        let px = p % cfg.n.x;
        let py = p / cfg.n.x;
        let mx = i32(round((f32(px) + 0.5) * cfg.f.y / f32(cfg.n.x) - 0.5));
        let my = i32(round((f32(py) + 0.5) * cfg.f.z / f32(cfg.n.y) - 0.5));
        let r = i32(cfg.f.w);
        var m = 3.0e38;
        var mm = 0.0;   // the FARTHEST map depth in the window: at an edge the ray may end on either side
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let d = map_at(mx + dx, my + dy);
                m = min(m, d);
                mm = max(mm, d);
            }
        }
        // Far cut (&freespacefar): no free space where even the nearest map depth in the window lies past g.w - the far field,
        // where monocular depth has no parallax to check it and a capped splat cannot sit (Bigsur360 2026-12-08: black blotches
        // along the horizon, free space off removed them and cut the photometric loss 4x).
        if (m > 0.0 && (cfg.g.w <= 0.0 || m * cfg.f.x <= cfg.g.w)) { thr = 1.0 / (cfg.g.x * m * cfg.f.x); }
        if (m > 0.0) { far = 1.0 / (cfg.h.x * mm * cfg.f.x); }
        // Agreement (&freespaceagree): trust the map for free space only where another view corroborates it (DepthFusionInit
        // agreement). Bigsur360 2026-12-08: DAv3 put the sea horizon at ~3-5 rig radii (the sky nearer still); no placement there
        // fits every 360 view, free space forbade anything nearer, and the band went black in the training photos themselves.
        if (thr > 0.0 && cfg.n.w == 1u) {
            let aq = cfg.n.z + u32(clamp(my, 0, i32(cfg.f.z) - 1) * i32(cfg.f.y) + clamp(mx, 0, i32(cfg.f.y) - 1));
            if (agree_maps[aq] < 0.5) { thr = 0.0; }
        }
    }
    free_px[p * 4u] = thr;
    free_px[p * 4u + 1u] = select(0.0, select(cfg.g.y, -cfg.g.y, cfg.g.z > 0.5), thr > 0.0);
    free_px[p * 4u + 2u] = far;
    var sw = select(0.0, cfg.h.y, far > 0.0);
    // Depth-edge guard (2026-12-07, Kitchen held out 31.54 -> 29.68 at &solid=0.3: the added error sat in the gaps of thin
    // things in front of far ones - a rack before a bright window, chair slats - which the 384 px map cannot resolve, so the
    // push filled them). Near a depth edge in the map the ray may end on either side: no push there.
    // Agreement (&solidagree): push only where another view corroborates the map and none sees through it.
    if (sw > 0.0 && cfg.e.z > 0.5) {
        let ax = i32(round((f32(p % cfg.n.x) + 0.5) * cfg.f.y / f32(cfg.n.x) - 0.5));
        let ay = i32(round((f32(p / cfg.n.x) + 0.5) * cfg.f.z / f32(cfg.n.y) - 0.5));
        let aw = i32(cfg.f.y);
        let ah = i32(cfg.f.z);
        let aq = cfg.n.z + u32(clamp(ay, 0, ah - 1) * aw + clamp(ax, 0, aw - 1));
        if (agree_maps[aq] < 0.5) { sw = 0.0; }
    }
    if (sw > 0.0 && cfg.e.x > 0.0) {
        let px = p % cfg.n.x;
        let py = p / cfg.n.x;
        let ex = i32(round((f32(px) + 0.5) * cfg.f.y / f32(cfg.n.x) - 0.5));
        let ey = i32(round((f32(py) + 0.5) * cfg.f.z / f32(cfg.n.y) - 0.5));
        let er = i32(cfg.e.x);
        var lo = 3.0e38;
        var hi = 0.0;
        for (var dy = -er; dy <= er; dy = dy + 1) {
            for (var dx = -er; dx <= er; dx = dx + 1) {
                let d = map_at(ex + dx, ey + dy);
                lo = min(lo, d);
                hi = max(hi, d);
            }
        }
        if (!(lo > 0.0) || hi > cfg.e.y * lo) { sw = 0.0; }
    }
    if (sw > 0.0 && cfg.h.w > cfg.h.z) {
        sw = sw * (1.0 - smoothstep(cfg.h.z, cfg.h.w, detail_at(i32(p % cfg.n.x), i32(p / cfg.n.x))));
    }
    free_px[p * 4u + 3u] = select(sw, -sw, cfg.e.w > 0.5);   // negative: the solid term reaches the opacity only (&solidgeom=0)
}
";

    /// <summary>The depth-supervised build of a raster / scatter / geometry shader: its <c>//DEPTH: </c> lines switched
    /// on. Without them the default pipelines are exactly what they were (no extra binding, no extra work).</summary>
    public static string DepthVariant(string wgsl) => wgsl.Replace("//DEPTH: ", "");

    /// <summary>
    /// Pass 8: Adam on colour and opacity.
    ///
    /// Parameterisation matches the reference implementation, because the published learning
    /// rates mean nothing otherwise: opacity is stored as a LOGIT and read through a sigmoid,
    /// so the incoming gradient is chained by d(sigmoid)/d(logit) = a(1-a). Bias correction is
    /// included; without it the first steps are tiny and read as a wrong learning rate.
    ///
    /// Gradients arrive from the scatter pass as f32 bit patterns in a u32 buffer.
    /// </summary>
    public const string AdamStep = @"
@group(0) @binding(0) var<storage, read_write> splats     : array<f32>;       // 14 per splat
@group(0) @binding(1) var<storage, read>       grad_fixed : array<u32>;       // f32 bits, 9 per splat
@group(0) @binding(2) var<storage, read_write> opacity_logit : array<f32>;    // 1 per splat
@group(0) @binding(3) var<storage, read_write> adam_m     : array<f32>;       // 14 per splat
@group(0) @binding(4) var<storage, read_write> adam_v     : array<f32>;       // 14 per splat
@group(0) @binding(5) var<uniform>             cfg        : vec4<f32>;        // x=colourLr y=opacityLr z=step w=splatCount
@group(0) @binding(6) var<uniform>             flags      : vec4<f32>;        // x=skip zero-gradient splats, y=opacity reg / N

const FLOATS_PER_SPLAT : u32 = 14u;
const GRADS_PER_SPLAT : u32 = 9u;
const ADAM_SLOTS : u32 = 14u;
const SH_C0 : f32 = 0.28209479177387814;
const BETA1 : f32 = 0.9;
const BETA2 : f32 = 0.999;
const EPS : f32 = 1e-15;

fn adam(value : f32, grad : f32, lr : f32, step : f32, m : ptr<function, f32>, v : ptr<function, f32>) -> f32 {
    *m = BETA1 * (*m) + (1.0 - BETA1) * grad;
    *v = BETA2 * (*v) + (1.0 - BETA2) * grad * grad;
    let m_hat = *m / (1.0 - pow(BETA1, step));
    let v_hat = *v / (1.0 - pow(BETA2, step));
    return value - lr * m_hat / (sqrt(v_hat) + EPS);
}

@compute @workgroup_size(64)
fn adam_step(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(cfg.w)) { return; }

    let o = i * FLOATS_PER_SPLAT;
    let step = cfg.z;

    // A splat this view never touched has no gradient. Stepping it anyway lets stale momentum
    // drag a parameter that nothing is currently constraining - adam_geometry has always
    // refused to do that for position, and this is the same argument for colour and opacity.
    //
    // It matters more at batch size 1 than the original 'harmless for colour' allowed: a splat
    // visible in one view of 26 takes about 25 zero-gradient steps per cycle, and opacity is
    // optimised in LOGIT space, so stale momentum walks splats in and out of visibility.
    //
    // Behind a flag because its effect on the held-out curve is a measurement, not an
    // assumption. flags.x != 0 enables it.
    if (flags.x != 0.0) {
        let gz0 = grad_fixed[i * GRADS_PER_SPLAT];
        let gz1 = grad_fixed[i * GRADS_PER_SPLAT + 1u];
        let gz2 = grad_fixed[i * GRADS_PER_SPLAT + 2u];
        let gz3 = grad_fixed[i * GRADS_PER_SPLAT + 3u];
        if (gz0 == 0u && gz1 == 0u && gz2 == 0u && gz3 == 0u) { return; }
    }

    // SH DC: raster backward is w.r.t. displayed RGB; dc parameter is rgb = SH_C0*dc + sh_rest(...) + 0.5.
    for (var c = 0u; c < 3u; c = c + 1u) {
        let g = bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + c]) * SH_C0;
        var m = adam_m[i * ADAM_SLOTS + c];
        var v = adam_v[i * ADAM_SLOTS + c];
        let updated = adam(splats[o + 3u + c], g, cfg.x, step, &m, &v);
        adam_m[i * ADAM_SLOTS + c] = m;
        adam_v[i * ADAM_SLOTS + c] = v;
        splats[o + 3u + c] = updated;
    }

    // Opacity, optimised in logit space.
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
    splats[o + 9u] = 1.0 / (1.0 + exp(-new_logit));
}
";

    /// <summary>
    /// Sum of squared error between the render and one target, for PSNR.
    ///
    /// The evaluation used to read BOTH the rendered image and the target back to the host and
    /// difference them in a loop: about 650 MB of GPU-to-CPU traffic on a 35-view capture, to
    /// produce one number per view. This reduces on the GPU and returns one partial sum per
    /// workgroup - a few KB - which the host adds up.
    ///
    /// Partial sums in f32, not a fixed-point atomic: a per-pixel squared error is around 1e-4
    /// and there are a million of them, so any single shared scale either overflows on the
    /// total or quantises every term to zero. Summing per workgroup first keeps both ends of
    /// that range representable.
    /// </summary>
    public const string EvalSse = @"
@group(0) @binding(0) var<storage, read>       rendered  : array<f32>;   // 3 per pixel
@group(0) @binding(1) var<storage, read>       ref_image : array<f32>;   // the whole target stack
@group(0) @binding(2) var<storage, read_write> partials  : array<f32>;   // 1 per workgroup
@group(0) @binding(3) var<uniform>             dims      : vec4<u32>;    // x=pixels, y=target float offset

var<workgroup> acc : array<f32, 256>;

@compute @workgroup_size(256)
fn eval_sse(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let p = gid.x;
    var e = 0.0;
    if (p < dims.x) {
        for (var c = 0u; c < 3u; c = c + 1u) {
            let i = p * 3u + c;
            // The render is the raw SH colour and can pass 1 (a blown-out window); a picture, the viewer and every
            // other scorer (8-bit PNGs) clamp it. Unclamped, Bathroom's HDR window photo scored 13.88 dB while the
            // same render against the same target is 16.52 dB (2026-10-14, HELD-EVAL), and free space's brighter
            // window read as a 0.6 dB loss that was only overshoot. The gate's PSNR case guards it.
            let d = clamp(rendered[i], 0.0, 1.0) - ref_image[dims.y + i];
            e = e + d * d;
        }
    }
    acc[li] = e;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { acc[li] = acc[li] + acc[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (li == 0u) { partials[wg.x] = acc[0]; }
}
";

    /// <summary>
    /// Gradient health over EVERY splat, reduced to a few KB.
    ///
    /// This replaces a readback. The probe used to copy the whole accumulator to the host -
    /// 725k splats is 6.5M ints, 26 MB - to report what FRACTION of splats have a gradient, and
    /// when that was cut to a 65,536-splat prefix it started reading zeros: the merged splat
    /// buffer is VIEW-MAJOR, so a prefix is the top ~9% of view 0's depth map in raster order,
    /// which can legitimately be all zero while the buffer is full. A prefix of a view-major
    /// buffer is not a sample. A reduction needs the same amount of code, covers every splat,
    /// and moves 6 KB instead of 26 MB.
    ///
    /// Fixed 256 workgroups with a grid-stride loop, so the readback size does not depend on the
    /// scene. Values stay in QUANTA - the raw fixed-point integers - because the fixed-point
    /// scales live in the host and this shader should not hold a second copy of them.
    ///
    /// ⚠ Slots 0-3 are SUMS and slots 4-5 are MAXES. Two reduction operators share one array,
    /// which is a foot-gun; the read side says so too.
    /// </summary>
    public const string GradStats = @"
@group(0) @binding(0) var<storage, read>       grad_fixed : array<u32>;   // f32 bits, 9 per splat
@group(0) @binding(1) var<storage, read_write> partials   : array<f32>;   // 7 per workgroup
@group(0) @binding(2) var<uniform>             dims       : vec4<u32>;    // x = splat count

const SLOTS : u32 = 7u;
const GRADS_PER_SPLAT : u32 = 9u;
const THREADS : u32 = 65536u;   // 256 workgroups x 256

var<workgroup> acc : array<f32, 1792>;   // 256 threads x 7 slots

@compute @workgroup_size(256)
fn grad_stats(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    var colourLive = 0.0;
    var centreLive = 0.0;
    var conicLive = 0.0;
    var sumCentre = 0.0;
    var maxCentre = 0.0;
    var maxConic = 0.0;
    var maxColour = 0.0;

    for (var i = gid.x; i < dims.x; i = i + THREADS) {
        let b = i * GRADS_PER_SPLAT;

        // Magnitudes are the true float gradients now - no quanta, no ceiling to watch.
        let col = max(max(abs(bitcast<f32>(grad_fixed[b])), abs(bitcast<f32>(grad_fixed[b + 1u]))),
                      max(abs(bitcast<f32>(grad_fixed[b + 2u])), abs(bitcast<f32>(grad_fixed[b + 3u]))));
        if (col > 0.0) { colourLive = colourLive + 1.0; }
        maxColour = max(maxColour, col);

        let cen = max(abs(bitcast<f32>(grad_fixed[b + 4u])), abs(bitcast<f32>(grad_fixed[b + 5u])));
        if (cen > 0.0) { centreLive = centreLive + 1.0; sumCentre = sumCentre + cen; }
        maxCentre = max(maxCentre, cen);

        let con = max(abs(bitcast<f32>(grad_fixed[b + 6u])),
                      max(abs(bitcast<f32>(grad_fixed[b + 7u])), abs(bitcast<f32>(grad_fixed[b + 8u]))));
        if (con > 0.0) { conicLive = conicLive + 1.0; }
        maxConic = max(maxConic, con);
    }

    let o = li * SLOTS;
    acc[o] = colourLive; acc[o + 1u] = centreLive; acc[o + 2u] = conicLive;
    acc[o + 3u] = sumCentre; acc[o + 4u] = maxCentre; acc[o + 5u] = maxConic;
    acc[o + 6u] = maxColour;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) {
            let a = li * SLOTS;
            let b2 = (li + stride) * SLOTS;
            acc[a] = acc[a] + acc[b2];
            acc[a + 1u] = acc[a + 1u] + acc[b2 + 1u];
            acc[a + 2u] = acc[a + 2u] + acc[b2 + 2u];
            acc[a + 3u] = acc[a + 3u] + acc[b2 + 3u];
            acc[a + 4u] = max(acc[a + 4u], acc[b2 + 4u]);
            acc[a + 5u] = max(acc[a + 5u], acc[b2 + 5u]);
            acc[a + 6u] = max(acc[a + 6u], acc[b2 + 6u]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (li == 0u) {
        let d = wg.x * SLOTS;
        partials[d] = acc[0]; partials[d + 1u] = acc[1]; partials[d + 2u] = acc[2];
        partials[d + 3u] = acc[3]; partials[d + 4u] = acc[4]; partials[d + 5u] = acc[5];
        partials[d + 6u] = acc[6];
    }
}
";

    /// <summary>
    /// Largest magnitude in an arbitrary float buffer, as a reduction.
    ///
    /// A stage probe. Gradients pass through dL/d(pixel), then per-key gradients, then the
    /// fixed-point per-splat accumulator, and when the last one comes back empty for a view
    /// whose loss is plainly non-zero, the question is which stage dropped it. Reading a PREFIX
    /// would not answer it - a prefix of a view-major buffer is not a sample, which this project
    /// has already learned the expensive way.
    /// </summary>
    public const string MaxMagnitude = @"
@group(0) @binding(0) var<storage, read>       src      : array<f32>;
@group(0) @binding(1) var<storage, read_write> partials : array<f32>;   // 1 per workgroup
@group(0) @binding(2) var<uniform>             dims     : vec4<u32>;    // x = element count

const THREADS : u32 = 65536u;   // 256 workgroups x 256

var<workgroup> acc : array<f32, 256>;

@compute @workgroup_size(256)
fn max_magnitude(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    var m = 0.0;
    for (var i = gid.x; i < dims.x; i = i + THREADS) {
        m = max(m, abs(src[i]));
    }
    acc[li] = m;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { acc[li] = max(acc[li], acc[li + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (li == 0u) { partials[wg.x] = acc[0]; }
}
";

    /// <summary>
    /// Gather up to N strided floats for host percentile Fit. Avoids copying multi-million
    /// grad_c buffers every TrainStep (RetargetScalesFromFloatGradsAsync).
    /// dims: x = sample count, y = stride, z = source element count.
    /// </summary>
    public const string SampleStride = @"
@group(0) @binding(0) var<storage, read>       src    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out_s  : array<f32>;
@group(0) @binding(2) var<uniform>             dims   : vec4<u32>;

@compute @workgroup_size(256)
fn sample_stride(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= dims.x) { return; }
    let idx = i * dims.y;
    out_s[i] = select(0.0, src[idx], idx < dims.z);
}
";

    /// <summary>
    /// Accumulate the densify signal: this view's |dL/dmean2D| in NDC units - the reference's signed sum over the
    /// splat's pixels, or (dims.w bit 2, SplatTrainerGpu.AbsGrad) AbsGS's sum of per-pixel magnitudes.
    /// </summary>
    public const string DensifyAccum = @"
@group(0) @binding(0) var<storage, read>       grad_fixed : array<u32>;   // f32 bits, 9 per splat
@group(0) @binding(1) var<storage, read_write> accum      : array<f32>;   // 2 per splat
@group(0) @binding(2) var<uniform>             dims       : vec4<u32>;    // x=count y=width z=height w=denominator mode
@group(0) @binding(3) var<storage, read>       screen_radius : array<f32>; // this view, from emit_keys (0 = not emitted)
@group(0) @binding(4) var<storage, read_write> max_radius : array<f32>;   // running max over the window
@group(0) @binding(5) var<storage, read>       densify_abs : array<u32>;  // f32 bits, 2 per splat: sum |dPx|, |dPy|
// Pixel-GS depth scaling (Zhang et al. 2024): this view's camera centre (xyz) + 1 / (gamma * radius) (w), forward (xyz)
// + enabled (w). Off (w = 0) unless SplatTrainerGpu.PixelGsDepthGamma > 0.
@group(0) @binding(6) var<uniform>             depth_cfg  : array<vec4<f32>, 2>;
@group(0) @binding(7) var<storage, read>       splat_rows : array<f32>;   // 14 per splat (positions only read)

const GRADS_PER_SPLAT : u32 = 9u;

@compute @workgroup_size(256)
fn densify_accum(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= dims.x) { return; }

    // The reference criterion (Kerbl train.py add_densification_stats): the norm of this
    // view's dL/dmean2D, which is the SIGNED sum over every pixel the splat touched - exactly
    // what scatter_gradients has just accumulated into slots 4 and 5. The reference backward
    // scales that gradient by 0.5*W and 0.5*H (ddelx_dx / ddely_dy in backward.cu) before the
    // atomicAdd, so the published 2e-4 bar is in NDC units; do the same here.
    //
    // The peak-per-pixel |dCentre| alternative that used to feed this pass was a workaround for
    // fixed-point centre gradients that rounded to zero or saturated. With exact f32 sums the
    // reference quantity is available directly.
    let b = i * GRADS_PER_SPLAT;
    let abs_mode = (dims.w & 2u) != 0u;
    let px = select(bitcast<f32>(grad_fixed[b + 4u]), bitcast<f32>(densify_abs[i * 2u]), abs_mode);
    let py = select(bitcast<f32>(grad_fixed[b + 5u]), bitcast<f32>(densify_abs[i * 2u + 1u]), abs_mode);
    // Which steps count toward the average (the denominator):
    //   w = 0: steps where the splat received a centre gradient (contributed to a pixel).
    //   w = 1: the reference's visibility_filter, radii > 0 - emitted keys this step, even if fully
    //          occluded (a zero gradient then lowers its average, as in add_densification_stats).
    if ((dims.w & 1u) == 1u) {
        if (screen_radius[i] <= 0.0) { return; }
    } else if (px == 0.0 && py == 0.0) { return; }
    // Contributed or emitted this step, so screen_radius[i] is this view's.
    max_radius[i] = max(max_radius[i], screen_radius[i]);

    let gx = px * 0.5 * f32(dims.y);
    let gy = py * 0.5 * f32(dims.z);

    // Pixel-GS: a splat close to the camera covers many pixels and collects a large screen-space gradient from them, so
    // it keeps cloning into the near-camera haze that shows as floaters from any other pose. Scale this view's term by
    // clip((depth / (gamma * radius))^2, 0, 1) - densification only, the optimiser's gradient is untouched.
    var f = 1.0;
    if (depth_cfg[1].w > 0.5) {
        let o = i * 14u;
        let rel = vec3<f32>(splat_rows[o], splat_rows[o + 1u], splat_rows[o + 2u]) - depth_cfg[0].xyz;
        let z = dot(rel, depth_cfg[1].xyz);
        let r = z * depth_cfg[0].w;
        f = clamp(r * r, 0.0, 1.0);
    }

    // &growmax (dims.w bit 4): Brush's refine weight - the MAX over views of this norm (stats.rs max_pair), still divided
    // by the visible count when densify reads it (above_threshold). Default: the sum (the reference's average).
    if ((dims.w & 4u) != 0u) { accum[i * 2u] = max(accum[i * 2u], f * sqrt(gx * gx + gy * gy)); }
    else { accum[i * 2u] = accum[i * 2u] + f * sqrt(gx * gx + gy * gy); }
    accum[i * 2u + 1u] = accum[i * 2u + 1u] + 1.0;
}
";

    /// <summary>
    /// Count, per splat, how many DISTINCT views have ever given it a gradient.
    ///
    /// This is the question underneath every optimiser experiment on this project. The
    /// initialisation unprojects a monocular depth map PER VIEW, so 44 views give 44 private
    /// depth shells stacked in one world. If a splat is only ever constrained by the single
    /// view it came from, then training is not a reconstruction at all - it is 44 independent
    /// per-view fits sharing a buffer, every one of which can lower its own view's loss while
    /// explaining nothing about a view nobody trained on. Supervised PSNR would rise, held-out
    /// PSNR would fall, and no learning rate, momentum guard or loss term could change that,
    /// because the parameterisation itself is degenerate.
    ///
    /// One thread per splat, run after each step of a full cycle. A gradient of exactly zero
    /// means the splat did not affect that view's render; anything else means it did.
    /// </summary>
    public const string AccumulateSupport = @"
@group(0) @binding(0) var<storage, read>       grad_fixed : array<u32>;   // f32 bits, 9 per splat
@group(0) @binding(1) var<storage, read_write> support    : array<u32>;   // 1 per splat
@group(0) @binding(2) var<uniform>             dims       : vec4<u32>;    // x = splat count

const GRADS_PER_SPLAT : u32 = 9u;

@compute @workgroup_size(256)
fn accumulate_support(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= dims.x) { return; }

    let b = i * GRADS_PER_SPLAT;
    var live = false;
    for (var c = 0u; c < GRADS_PER_SPLAT; c = c + 1u) {
        if (grad_fixed[b + c] != 0u) { live = true; }
    }

    // One increment per CALL, and the caller calls once per view, so this counts views rather
    // than steps. No atomic: one thread owns one splat.
    if (live) { support[i] = support[i] + 1u; }
}
";

    /// <summary>
    /// Histogram the per-splat view-support counts into buckets the host can print.
    ///
    /// Every slot is a SUM - unlike grad_stats, which mixes sums and maxes - so the tree
    /// reduction below has exactly one operator and needs no warning.
    /// </summary>
    public const string SupportHistogram = @"
@group(0) @binding(0) var<storage, read>       support  : array<u32>;   // 1 per splat
@group(0) @binding(1) var<storage, read_write> partials : array<f32>;   // 6 per workgroup
@group(0) @binding(2) var<uniform>             dims     : vec4<u32>;    // x = splat count

const SLOTS : u32 = 6u;
const THREADS : u32 = 65536u;   // 256 workgroups x 256

var<workgroup> acc : array<f32, 1536>;   // 256 threads x 6 slots

@compute @workgroup_size(256)
fn support_histogram(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    // Buckets: never constrained, one view only, two, three, four or more; plus the total so
    // the host can report a mean without a second pass.
    var c0 = 0.0; var c1 = 0.0; var c2 = 0.0; var c3 = 0.0; var c4 = 0.0; var total = 0.0;

    for (var i = gid.x; i < dims.x; i = i + THREADS) {
        let v = support[i];
        total = total + f32(v);
        if (v == 0u) { c0 = c0 + 1.0; }
        else if (v == 1u) { c1 = c1 + 1.0; }
        else if (v == 2u) { c2 = c2 + 1.0; }
        else if (v == 3u) { c3 = c3 + 1.0; }
        else { c4 = c4 + 1.0; }
    }

    let o = li * SLOTS;
    acc[o] = c0; acc[o + 1u] = c1; acc[o + 2u] = c2;
    acc[o + 3u] = c3; acc[o + 4u] = c4; acc[o + 5u] = total;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) {
            let a = li * SLOTS;
            let b2 = (li + stride) * SLOTS;
            for (var k = 0u; k < SLOTS; k = k + 1u) {
                acc[a + k] = acc[a + k] + acc[b2 + k];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (li == 0u) {
        let d = wg.x * SLOTS;
        for (var k = 0u; k < SLOTS; k = k + 1u) { partials[d + k] = acc[k]; }
    }
}
";

    /// <summary>
    /// SSIM, horizontal half. One thread per (window column, source row); writes the five
    /// filtered channels a window needs: a, b, a*a, b*b, a*b.
    ///
    /// Separable because the 2-D window is an outer product of a NORMALISED 1-D Gaussian
    /// (see <c>ImageQuality.GaussianKernel1D</c>). Fusing it into one 121-tap pass would read
    /// about 1.1 GB per view at 720x540 against roughly 100 MB this way.
    ///
    /// ⭐ This shader contains no SSIM CONSTANTS. The luma coefficients, the stabilisers and all
    /// eleven Gaussian taps arrive in <c>cfg</c>, written by the host from
    /// <c>ImageQuality</c>. The one duplicated value is WINDOW, which sizes the loop, and the
    /// host asserts it against <c>ImageQuality.WindowSize</c>. A GPU kernel that keeps its own
    /// copy of a rule its CPU oracle also implements WILL drift - that already happened once in
    /// this codebase, to the consistency screen.
    /// </summary>
    public const string SsimRows = @"
struct SsimCfg {
    luma   : vec4<f32>,            // Rec.601 R, G, B, unused
    consts : vec4<f32>,            // C1, C2, unused, unused
    w      : array<vec4<f32>, 3>,  // 11 Gaussian taps, padded to 12
};

@group(0) @binding(0) var<storage, read>       rendered  : array<f32>;   // 3 per pixel
@group(0) @binding(1) var<storage, read>       ref_image : array<f32>;   // the whole target stack
@group(0) @binding(2) var<storage, read_write> rows      : array<f32>;   // 5 per (x, y)
@group(0) @binding(3) var<uniform>             dims      : vec4<u32>;    // wx, wy, srcW, target float offset
@group(0) @binding(4) var<uniform>             cfg       : SsimCfg;

const WINDOW : u32 = 11u;

// Explicit rather than cfg.w[t/4u][t%4u]: dynamic indexing INTO a vector is the part of WGSL
// most likely to be refused by a driver, and this loop is eleven iterations.
fn weight(t : u32) -> f32 {
    let v = cfg.w[t / 4u];
    let m = t % 4u;
    if (m == 0u) { return v.x; }
    if (m == 1u) { return v.y; }
    if (m == 2u) { return v.z; }
    return v.w;
}

fn luma_at(base : u32) -> f32 {
    return rendered[base] * cfg.luma.x
         + rendered[base + 1u] * cfg.luma.y
         + rendered[base + 2u] * cfg.luma.z;
}

fn luma_ref(base : u32) -> f32 {
    return ref_image[base] * cfg.luma.x
         + ref_image[base + 1u] * cfg.luma.y
         + ref_image[base + 2u] * cfg.luma.z;
}

@compute @workgroup_size(64)
fn ssim_rows(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let wx = dims.x;
    let srcH = dims.y + WINDOW - 1u;
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= wx * srcH) { return; }

    let y = i / wx;
    let x = i - y * wx;

    var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0;
    for (var t = 0u; t < WINDOW; t = t + 1u) {
        let wt = weight(t);
        let p = (y * dims.z + x + t) * 3u;
        let va = luma_at(p);
        let vb = luma_ref(dims.w + p);
        sa = sa + wt * va;
        sb = sb + wt * vb;
        saa = saa + wt * va * va;
        sbb = sbb + wt * vb * vb;
        sab = sab + wt * va * vb;
    }

    let o = i * 5u;
    rows[o] = sa; rows[o + 1u] = sb; rows[o + 2u] = saa;
    rows[o + 3u] = sbb; rows[o + 4u] = sab;
}
";

    /// <summary>
    /// SSIM, vertical half plus the formula, reduced per workgroup exactly as <c>eval_sse</c>
    /// does so the host reads a few KB rather than a per-window image.
    ///
    /// The variances here are the BIASED ones, <c>E[a^2] - E[a]^2</c>, and on a flat window that
    /// can come out very slightly negative through cancellation. The reference implementation in
    /// <c>tools/score_novel_view.py</c> does not clamp it, so this must not either: a
    /// <c>max(sa, 0)</c> would be a silent disagreement with the definition rather than a
    /// safety measure.
    /// </summary>
    public const string SsimReduce = @"
struct SsimCfg {
    luma   : vec4<f32>,
    consts : vec4<f32>,
    w      : array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<storage, read>       rows     : array<f32>;   // 5 per (x, y)
@group(0) @binding(1) var<storage, read_write> partials : array<f32>;   // 1 per workgroup
@group(0) @binding(2) var<uniform>             dims     : vec4<u32>;    // wx, wy, srcW, target float offset
@group(0) @binding(3) var<uniform>             cfg      : SsimCfg;

const WINDOW : u32 = 11u;

var<workgroup> acc : array<f32, 256>;

fn weight(t : u32) -> f32 {
    let v = cfg.w[t / 4u];
    let m = t % 4u;
    if (m == 0u) { return v.x; }
    if (m == 1u) { return v.y; }
    if (m == 2u) { return v.z; }
    return v.w;
}

@compute @workgroup_size(256)
fn ssim_reduce(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_index) li : u32
) {
    let wx = dims.x;
    let wy = dims.y;
    let j = gid.x;

    var v = 0.0;
    if (j < wx * wy) {
        let y = j / wx;
        let x = j - y * wx;

        var m0 = 0.0; var m1 = 0.0; var m2 = 0.0; var m3 = 0.0; var m4 = 0.0;
        for (var t = 0u; t < WINDOW; t = t + 1u) {
            let wt = weight(t);
            let o = ((y + t) * wx + x) * 5u;
            m0 = m0 + wt * rows[o];
            m1 = m1 + wt * rows[o + 1u];
            m2 = m2 + wt * rows[o + 2u];
            m3 = m3 + wt * rows[o + 3u];
            m4 = m4 + wt * rows[o + 4u];
        }

        let mu_a = m0;
        let mu_b = m1;
        let sa = m2 - mu_a * mu_a;
        let sb = m3 - mu_b * mu_b;
        let sab = m4 - mu_a * mu_b;

        let c1 = cfg.consts.x;
        let c2 = cfg.consts.y;
        let num = (2.0 * mu_a * mu_b + c1) * (2.0 * sab + c2);
        let den = (mu_a * mu_a + mu_b * mu_b + c1) * (sa + sb + c2);
        v = num / den;
    }

    acc[li] = v;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { acc[li] = acc[li] + acc[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (li == 0u) { partials[wg.x] = acc[0]; }
}
";

    /// <summary>
    /// D-SSIM backward, pass 1: per valid window, write dL/d(M0..M4) where M are the
    /// vertically-filtered row moments. Loss contribution is <c>weights.x * (1 - S) / N</c>,
    /// so dL/dS = -weights.x / N. Matches <see cref="ImageQuality.AddMeanSsimLumaGradient"/>.
    /// </summary>
    public const string SsimWinGrad = @"
struct SsimCfg {
    luma   : vec4<f32>,
    consts : vec4<f32>,
    w      : array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<storage, read>       rows     : array<f32>;   // 5 per (x, y)
@group(0) @binding(1) var<storage, read_write> win_grad : array<f32>;   // 5 per window
@group(0) @binding(2) var<uniform>             dims     : vec4<u32>;    // wx, wy, srcW, unused
@group(0) @binding(3) var<uniform>             cfg      : SsimCfg;
@group(0) @binding(4) var<uniform>             weights  : vec4<f32>;    // x = lambda_dssim

const WINDOW : u32 = 11u;

fn weight(t : u32) -> f32 {
    let v = cfg.w[t / 4u];
    let m = t % 4u;
    if (m == 0u) { return v.x; }
    if (m == 1u) { return v.y; }
    if (m == 2u) { return v.z; }
    return v.w;
}

@compute @workgroup_size(256)
fn ssim_win_grad(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let wx = dims.x;
    let wy = dims.y;
    let j = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (j >= wx * wy) { return; }

    let y = j / wx;
    let x = j - y * wx;

    var m0 = 0.0; var m1 = 0.0; var m2 = 0.0; var m3 = 0.0; var m4 = 0.0;
    for (var t = 0u; t < WINDOW; t = t + 1u) {
        let wt = weight(t);
        let o = ((y + t) * wx + x) * 5u;
        m0 = m0 + wt * rows[o];
        m1 = m1 + wt * rows[o + 1u];
        m2 = m2 + wt * rows[o + 2u];
        m3 = m3 + wt * rows[o + 3u];
        m4 = m4 + wt * rows[o + 4u];
    }

    let mu1 = m0;
    let mu2 = m1;
    let s1 = m2 - mu1 * mu1;
    let s2 = m3 - mu2 * mu2;
    let s12 = m4 - mu1 * mu2;

    let c1 = cfg.consts.x;
    let c2 = cfg.consts.y;
    let A = mu1 * mu1 + mu2 * mu2 + c1;
    let B = s1 + s2 + c2;
    let C = 2.0 * mu1 * mu2 + c1;
    let D = 2.0 * s12 + c2;
    let den = A * B;

    // L = lambda * mean(1 - S) ⇒ dL/dS = -lambda / N
    let dLdS = -weights.x / f32(wx * wy);

    let dCdM0 = 2.0 * mu2; let dDdM0 = -2.0 * mu2;
    let dAdM0 = 2.0 * mu1; let dBdM0 = -2.0 * mu1;
    let dSdM0 = ((dCdM0 * D + C * dDdM0) * den - C * D * (dAdM0 * B + A * dBdM0)) / (den * den);

    let dCdM1 = 2.0 * mu1; let dDdM1 = -2.0 * mu1;
    let dAdM1 = 2.0 * mu2; let dBdM1 = -2.0 * mu2;
    let dSdM1 = ((dCdM1 * D + C * dDdM1) * den - C * D * (dAdM1 * B + A * dBdM1)) / (den * den);

    let dSdM2 = -C * D * A / (den * den);
    let dSdM3 = -C * D * A / (den * den);
    let dSdM4 = 2.0 * C / den;

    let o = j * 5u;
    win_grad[o] = dLdS * dSdM0;
    win_grad[o + 1u] = dLdS * dSdM1;
    win_grad[o + 2u] = dLdS * dSdM2;
    win_grad[o + 3u] = dLdS * dSdM3;
    win_grad[o + 4u] = dLdS * dSdM4;
}
";

    /// <summary>
    /// D-SSIM backward, pass 2: vertical-filter adjoint into the row buffer (gather, no atomics).
    /// </summary>
    public const string SsimRowsBwd = @"
struct SsimCfg {
    luma   : vec4<f32>,
    consts : vec4<f32>,
    w      : array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<storage, read>       win_grad : array<f32>;   // 5 per window
@group(0) @binding(1) var<storage, read_write> d_rows   : array<f32>;   // 5 per (x, y)
@group(0) @binding(2) var<uniform>             dims     : vec4<u32>;    // wx, wy, srcH, unused
@group(0) @binding(3) var<uniform>             cfg      : SsimCfg;

const WINDOW : u32 = 11u;

fn weight(t : u32) -> f32 {
    let v = cfg.w[t / 4u];
    let m = t % 4u;
    if (m == 0u) { return v.x; }
    if (m == 1u) { return v.y; }
    if (m == 2u) { return v.z; }
    return v.w;
}

@compute @workgroup_size(256)
fn ssim_rows_bwd(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let wx = dims.x;
    let wy = dims.y;
    let srcH = dims.z;
    let i = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= wx * srcH) { return; }

    let y = i / wx;
    let x = i - y * wx;

    var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0; var g4 = 0.0;
    // Windows whose vertical span covers this row: wy_start = y - t for t in 0..10.
    for (var t = 0u; t < WINDOW; t = t + 1u) {
        if (y < t) { continue; }
        let wy_start = y - t;
        if (wy_start >= wy) { continue; }
        let wt = weight(t);
        let o = (wy_start * wx + x) * 5u;
        g0 = g0 + wt * win_grad[o];
        g1 = g1 + wt * win_grad[o + 1u];
        g2 = g2 + wt * win_grad[o + 2u];
        g3 = g3 + wt * win_grad[o + 3u];
        g4 = g4 + wt * win_grad[o + 4u];
    }

    let o = i * 5u;
    d_rows[o] = g0;
    d_rows[o + 1u] = g1;
    d_rows[o + 2u] = g2;
    d_rows[o + 3u] = g3;
    d_rows[o + 4u] = g4;
}
";

    /// <summary>
    /// D-SSIM backward, pass 3: horizontal-filter adjoint into RGB dL/d(pixel), ADDED onto the
    /// L1 gradient already written by loss_l1.
    /// </summary>
    public const string SsimPixBwd = @"
struct SsimCfg {
    luma   : vec4<f32>,
    consts : vec4<f32>,
    w      : array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<storage, read>       rendered : array<f32>;   // 3 per pixel (image A)
@group(0) @binding(1) var<storage, read>       ref_image : array<f32>;  // 3 per pixel (image B)
@group(0) @binding(2) var<storage, read>       d_rows   : array<f32>;   // 5 per (x, y)
@group(0) @binding(3) var<storage, read_write> dL_dpix  : array<f32>;   // 3 per pixel
@group(0) @binding(4) var<uniform>             dims     : vec4<u32>;    // wx, srcW, srcH, unused
@group(0) @binding(5) var<uniform>             cfg      : SsimCfg;

const WINDOW : u32 = 11u;

fn weight(t : u32) -> f32 {
    let v = cfg.w[t / 4u];
    let m = t % 4u;
    if (m == 0u) { return v.x; }
    if (m == 1u) { return v.y; }
    if (m == 2u) { return v.z; }
    return v.w;
}

@compute @workgroup_size(256)
fn ssim_pix_bwd(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let wx = dims.x;
    let srcW = dims.y;
    let srcH = dims.z;
    let p = gid.x + gid.y * nwg.x * 256u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= srcW * srcH) { return; }

    let py = p / srcW;
    let px = p - py * srcW;

    // Gather from every horizontal window column that covers this pixel.
    var dLuma = 0.0;
    for (var t = 0u; t < WINDOW; t = t + 1u) {
        if (px < t) { continue; }
        let x = px - t;
        if (x >= wx) { continue; }
        let wt = weight(t);
        let o = (py * wx + x) * 5u;
        let dSa = d_rows[o];
        let dSaa = d_rows[o + 2u];
        let dSab = d_rows[o + 4u];
        let base = p * 3u;
        let va = rendered[base] * cfg.luma.x
               + rendered[base + 1u] * cfg.luma.y
               + rendered[base + 2u] * cfg.luma.z;
        let vb = ref_image[base] * cfg.luma.x
               + ref_image[base + 1u] * cfg.luma.y
               + ref_image[base + 2u] * cfg.luma.z;
        dLuma = dLuma + wt * (dSa + 2.0 * dSaa * va + dSab * vb);
    }

    let base = p * 3u;
    dL_dpix[base] = dL_dpix[base] + dLuma * cfg.luma.x;
    dL_dpix[base + 1u] = dL_dpix[base + 1u] + dLuma * cfg.luma.y;
    dL_dpix[base + 2u] = dL_dpix[base + 2u] + dLuma * cfg.luma.z;
}
";

    /// <summary>
    /// Expand one target photograph from packed RGBA bytes into the float stack.
    ///
    /// The pixels arrive from the canvas as a JS typed array and are written straight to the
    /// GPU; they never enter the managed heap. Before this, each target was read into a .NET
    /// byte[], converted by a per-pixel CPU loop into a .NET float[] and uploaded - the
    /// "CPU packing loop plus upload" anti-pattern, at a million pixels a view.
    ///
    /// Byte order is the canvas's: R in the low byte of each u32 on a little-endian machine,
    /// which is every machine that runs WebGPU.
    /// </summary>
    public const string UnpackTarget = @"
@group(0) @binding(0) var<storage, read>       src  : array<u32>;   // packed RGBA, one per pixel
@group(0) @binding(1) var<storage, read_write> dst  : array<f32>;   // one frame of float RGB
@group(0) @binding(2) var<uniform>             dims : vec4<u32>;    // x=pixels y=dstOff z=srcOff

@compute @workgroup_size(64)
fn unpack_target(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let p = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (p >= dims.x) { return; }
    let v = src[dims.z + p];
    let o = dims.y + p * 3u;
    dst[o + 0u] = f32(v & 255u) / 255.0;
    dst[o + 1u] = f32((v >> 8u) & 255u) / 255.0;
    dst[o + 2u] = f32((v >> 16u) & 255u) / 255.0;
}
";

    /// <summary>Seed the logit buffer from the splats' current opacity, once before training.</summary>
    /// <summary>Once per run: linear RGB in packed colour slots -> SH DC coefficients.</summary>
    public const string InitRgbToDc = @"
@group(0) @binding(0) var<storage, read_write> splats : array<f32>;
@group(0) @binding(1) var<uniform>             cfg   : vec4<u32>; // x = splat count
const FLOATS_PER_SPLAT : u32 = 14u;
const SH_C0 : f32 = 0.28209479177387814;

@compute @workgroup_size(64)
fn init_rgb_to_dc(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= cfg.x) { return; }
    let o = i * FLOATS_PER_SPLAT;
    for (var c = 0u; c < 3u; c = c + 1u) {
        splats[o + 3u + c] = (splats[o + 3u + c] - 0.5) / SH_C0;
    }
}
";

    public const string InitLogits = @"
@group(0) @binding(0) var<storage, read>       splats        : array<f32>;
@group(0) @binding(1) var<storage, read_write> opacity_logit : array<f32>;
@group(0) @binding(2) var<uniform>             cfg           : vec4<u32>;   // x = splat count
@group(0) @binding(3) var<storage, read_write> log_scale     : array<f32>;  // 3 per splat

const FLOATS_PER_SPLAT : u32 = 14u;
const MIN_SCALE : f32 = 1e-7;

@compute @workgroup_size(64)
fn init_logits(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= cfg.x) { return; }
    let o = i * FLOATS_PER_SPLAT;

    let a = clamp(splats[o + 9u], 1e-6, 1.0 - 1e-6);
    opacity_logit[i] = log(a / (1.0 - a));

    // Scale is optimised in LOG space, as the reference does. The published learning rate is
    // meaningless in any other parameterisation, and it keeps a scale from going negative.
    for (var c = 0u; c < 3u; c = c + 1u) {
        log_scale[i * 3u + c] = log(max(splats[o + 6u + c], MIN_SCALE));
    }
}
";

    /// <summary>
    /// Pass 9: carry the 2D gradients back to GEOMETRY, and step it.
    ///
    /// The rasteriser produces dL/d(screen centre) and dL/d(conic). Turning those into
    /// dL/d(position, scale, rotation) is a chain that depends only on the splat and the view -
    /// not on the pixel - so it runs once per splat here rather than once per pixel in the
    /// backward or once per key in the scatter. That is the whole reason the tile rasteriser
    /// only ever accumulates nine numbers per splat.
    ///
    /// This is a line-for-line transcription of <see cref="SplatGeometryGradients.Backward"/>,
    /// which is verified against central finite differences of its own forward. The GPU gate
    /// compares this kernel back against that oracle on real data.
    ///
    /// Parameterisation matches the reference implementation or the published learning rates
    /// mean nothing: scale in log space, rotation as a quaternion normalised on use.
    /// </summary>
    /// <summary>
    /// Mip-Splatting's 3D smoothing filter as a per-splat scale floor: the highest sampling rate nu = focal / depth over
    /// the training cameras that see the splat (centre in front, within 15% of the frame), and floor = filter / nu - the
    /// smallest detail those photos resolve there (Yu et al. 2024 use variance (filter / nu)^2 with filter 0.2). Thin
    /// splats below it are what turn into needles and streaks when the viewer gets closer than the photos did.
    /// </summary>
    /// <summary>
    /// Photometric camera refinement: the loss gradient w.r.t. one view's camera pose, from the per-splat position
    /// gradients adam_geometry already wrote (geom_out, dL/dp). Moving the camera by delta is moving every splat by
    /// -delta, so dL/d(delta) = -sum g; turning it by omega about its centre turns every splat by -omega, so
    /// dL/d(omega) = sum g x (p - c). Workgroup partial sums here, the total in <see cref="PoseGradFinal"/>.
    /// Own SfM poses at 1024 px fit BA to ~1.5 px where COLMAP is sub-pixel, and bicycle lost 5 dB held-out to it.
    /// </summary>
    public const string PoseGradPartial = @"
@group(0) @binding(0) var<storage, read>       splats   : array<f32>;   // 14 per splat
@group(0) @binding(1) var<storage, read>       geom_out : array<f32>;   // 10 per splat: dL/dp xyz first
@group(0) @binding(2) var<storage, read_write> partials : array<f32>;   // 6 per workgroup
@group(0) @binding(3) var<uniform>             cfg      : vec4<f32>;    // x splat count, yzw camera centre

var<workgroup> red : array<f32, 1536>;

@compute @workgroup_size(256)
fn pose_partial(@builtin(global_invocation_id) gid : vec3<u32>,
                @builtin(local_invocation_index) li : u32,
                @builtin(workgroup_id) wg : vec3<u32>) {
    let i = gid.x;
    var t = vec3<f32>(0.0);
    var w = vec3<f32>(0.0);
    if (i < u32(cfg.x)) {
        let g = vec3<f32>(geom_out[i * 10u], geom_out[i * 10u + 1u], geom_out[i * 10u + 2u]);
        let r = vec3<f32>(splats[i * 14u], splats[i * 14u + 1u], splats[i * 14u + 2u]) - cfg.yzw;
        if (all(g == g) && all(abs(g) < vec3<f32>(1e30))) {   // NaN / inf guard: one bad splat must not move a camera
            t = -g;
            w = cross(g, r);
        }
    }
    red[li * 6u] = t.x; red[li * 6u + 1u] = t.y; red[li * 6u + 2u] = t.z;
    red[li * 6u + 3u] = w.x; red[li * 6u + 4u] = w.y; red[li * 6u + 5u] = w.z;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) {
            for (var k = 0u; k < 6u; k = k + 1u) { red[li * 6u + k] = red[li * 6u + k] + red[(li + stride) * 6u + k]; }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (li == 0u) {
        for (var k = 0u; k < 6u; k = k + 1u) { partials[wg.x * 6u + k] = red[k]; }
    }
}
";

    /// <summary>Sums <see cref="PoseGradPartial"/>'s workgroup totals into one view's 6-float slot.</summary>
    public const string PoseGradFinal = @"
@group(0) @binding(0) var<storage, read>       partials : array<f32>;   // 6 per workgroup
@group(0) @binding(1) var<storage, read_write> pose     : array<f32>;   // 6 per view
@group(0) @binding(2) var<uniform>             cfg      : vec4<f32>;    // x partial count, y view slot

var<workgroup> red : array<f32, 1536>;

@compute @workgroup_size(256)
fn pose_final(@builtin(local_invocation_index) li : u32) {
    let n = u32(cfg.x);
    var acc = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var j = li; j < n; j = j + 256u) {
        for (var k = 0u; k < 6u; k = k + 1u) { acc[k] = acc[k] + partials[j * 6u + k]; }
    }
    for (var k = 0u; k < 6u; k = k + 1u) { red[li * 6u + k] = acc[k]; }
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) {
            for (var k = 0u; k < 6u; k = k + 1u) { red[li * 6u + k] = red[li * 6u + k] + red[(li + stride) * 6u + k]; }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (li == 0u) {
        let slot = u32(cfg.y);
        for (var k = 0u; k < 6u; k = k + 1u) { pose[slot * 6u + k] = red[k]; }
    }
}
";

    public const string MipScaleFloor = @"
@group(0) @binding(0) var<storage, read>       splats    : array<f32>;        // 14 per splat
@group(0) @binding(1) var<storage, read>       cams      : array<vec4<f32>>;  // 4 per camera: pos|fx, right|fy, up|halfW, fwd|halfH
@group(0) @binding(2) var<storage, read_write> floor_out : array<f32>;        // 1 per splat
@group(0) @binding(3) var<uniform>             cfg       : vec4<f32>;         // x splat count, y camera count, z filter size

@compute @workgroup_size(64)
fn mip_floor(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(cfg.x)) { return; }
    let p = vec3<f32>(splats[i * 14u], splats[i * 14u + 1u], splats[i * 14u + 2u]);
    var nu = 0.0;
    for (var c = 0u; c < u32(cfg.y); c = c + 1u) {
        let a = cams[c * 4u];
        let r = cams[c * 4u + 1u];
        let up = cams[c * 4u + 2u];
        let f = cams[c * 4u + 3u];
        let rel = p - a.xyz;
        let z = dot(f.xyz, rel);
        if (z <= 0.2) { continue; }
        let x = dot(r.xyz, rel) / z * a.w;
        let y = dot(up.xyz, rel) / z * r.w;
        if (abs(x) > 1.15 * up.w || abs(y) > 1.15 * f.w) { continue; }
        nu = max(nu, a.w / z);
    }
    floor_out[i] = select(0.0, cfg.z / nu, nu > 0.0);
}
";

    /// <summary>
    /// Partitioned training's frozen context: zero the step's gradient totals of every splat OUTSIDE the trainable
    /// volume (SplatEditor.Inside, same test), after the scatter and before any Adam pass. Colour, opacity, SH and
    /// geometry all read these totals, so the rest of the scene renders - and explains its own pixels - but never
    /// moves, and densification (an average of zero) never grows it.
    /// </summary>
    public const string FreezeOutside = @"
// The splat count is a real u32, not int bits stored in an f32: a count like 1,079,598 is a DENORMAL as f32 bits,
// and the load may flush it to zero - the kernel then returned for every splat and froze nothing (2026-10-05).
struct FreezeBox {
    cols  : array<vec4<f32>, 4>,   // the volume matrix's columns: dot with (x, y, z, 1)
    xy    : vec4<f32>,             // x0 x1 y0 y1
    z     : vec2<f32>,             // z0 z1
    count : u32,
    pad   : u32,
};
@group(0) @binding(0) var<storage, read>       splats     : array<f32>;   // 14 per splat
@group(0) @binding(1) var<storage, read_write> grad_fixed : array<u32>;   // f32 bits, 9 per splat
@group(0) @binding(2) var<uniform>             box        : FreezeBox;

@compute @workgroup_size(64)
fn freeze_outside(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= box.count) { return; }
    let p = vec4<f32>(splats[i * 14u], splats[i * 14u + 1u], splats[i * 14u + 2u], 1.0);
    let w = dot(box.cols[3], p);
    var inside = w > 1e-7;
    if (inside) {
        let q = vec3<f32>(dot(box.cols[0], p), dot(box.cols[1], p), dot(box.cols[2], p)) / w;
        inside = q.x >= box.xy.x && q.x <= box.xy.y && q.y >= box.xy.z && q.y <= box.xy.w
            && q.z >= box.z.x && q.z <= box.z.y;
    }
    if (inside) { return; }
    for (var k = 0u; k < 9u; k = k + 1u) { grad_fixed[i * 9u + k] = 0u; }
}
";

    public const string GeometryAdam = UniformsBlock + @"
@group(0) @binding(1) var<storage, read_write> splats     : array<f32>;   // 14 per splat
@group(0) @binding(2) var<storage, read>       grad_fixed : array<u32>;   // f32 bits, 9 per splat
@group(0) @binding(3) var<storage, read_write> log_scale  : array<f32>;   // 3 per splat
@group(0) @binding(4) var<storage, read_write> adam_m     : array<f32>;   // 14 per splat
@group(0) @binding(5) var<storage, read_write> adam_v     : array<f32>;   // 14 per splat

struct GeomCfg {
    lr    : vec4<f32>,   // x = position, y = log-scale, z = rotation, w = Adam step number
    limit : vec4<f32>,   // x = splat count, y = max scale, z = min scale, w = 1: dense Adam (step untouched splats)
    reg   : vec4<f32>,   // x = MCMC scale regulariser / (3 x splat count): d/d(log s) of reg * mean(s) is that times s;
                         // y = needle regulariser weight / splat count, z = its largest/middle ratio threshold (&anisoreg)
};
@group(0) @binding(6) var<uniform> g : GeomCfg;
// 10 per splat: dL/d(pos xyz, scale xyz, quat xyzw), written before the step.
// The GPU gate compares these against SplatGeometryGradients.Backward, and density control
// will read the screen-space position gradient that feeds them.
@group(0) @binding(7) var<storage, read_write> geom_out : array<f32>;
// Per-splat minimum scale (world units) - the Mip-Splatting 3D filter as a floor: no axis thinner than the finest
// detail any training camera resolves at this splat (MipScaleFloor). 0 = no floor.
@group(0) @binding(8) var<storage, read>       scale_floor : array<f32>;
// Depth supervision (DepthVariant): dL/d(1/z) per splat (f32 bits); 1/z = 1/tz, so it reaches tz as -g / tz^2.
//DEPTH: @group(0) @binding(9) var<storage, read>       grad_invz : array<u32>;

const BETA1 : f32 = 0.9;
const BETA2 : f32 = 0.999;
const EPS : f32 = 1e-15;
const NEAR_PLANE : f32 = 0.2;   // same cull as project() in Common; this module has no Common

fn adam(value : f32, grad : f32, lr : f32, step : f32,
        m : ptr<function, f32>, v : ptr<function, f32>) -> f32 {
    *m = BETA1 * (*m) + (1.0 - BETA1) * grad;
    *v = BETA2 * (*v) + (1.0 - BETA2) * grad * grad;
    let m_hat = *m / (1.0 - pow(BETA1, step));
    let v_hat = *v / (1.0 - pow(BETA2, step));
    return value - lr * m_hat / (sqrt(v_hat) + EPS);
}

// Dense Adam for a splat with no gradient this step: m and v decay and the parameter moves by the momentum
// it still carries, exactly as a zero gradient does in torch Adam. Same clamps and renormalisation as a
// real step.
fn dense_zero_step(i : u32, o : u32) {
    let step = g.lr.w;
    let ab = i * ADAM_SLOTS;
    let gb_out = i * 10u;
    for (var k = 0u; k < 10u; k = k + 1u) { geom_out[gb_out + k] = 0.0; }
    for (var c = 0u; c < 3u; c = c + 1u) {
        var m = adam_m[ab + ADAM_POS + c];
        var v = adam_v[ab + ADAM_POS + c];
        splats[o + c] = adam(splats[o + c], 0.0, g.lr.x, step, &m, &v);
        adam_m[ab + ADAM_POS + c] = m;
        adam_v[ab + ADAM_POS + c] = v;
    }
    for (var c = 0u; c < 3u; c = c + 1u) {
        var m = adam_m[ab + ADAM_SCALE + c];
        var v = adam_v[ab + ADAM_SCALE + c];
        let updated = adam(log_scale[i * 3u + c], g.reg.x * exp(log_scale[i * 3u + c]), g.lr.y, step, &m, &v);
        adam_m[ab + ADAM_SCALE + c] = m;
        adam_v[ab + ADAM_SCALE + c] = v;
        let lo = min(log(max(g.limit.z, scale_floor[i])), log(g.limit.y));
        let bounded = clamp(updated, lo, log(g.limit.y));
        log_scale[i * 3u + c] = bounded;
        splats[o + 6u + c] = exp(bounded);
    }
    var qn = vec4<f32>(0.0);
    for (var c = 0u; c < 4u; c = c + 1u) {
        var m = adam_m[ab + ADAM_QUAT + c];
        var v = adam_v[ab + ADAM_QUAT + c];
        qn[c] = adam(splats[o + 10u + c], 0.0, g.lr.z, step, &m, &v);
        adam_m[ab + ADAM_QUAT + c] = m;
        adam_v[ab + ADAM_QUAT + c] = v;
    }
    let ql = length(qn);
    let qout = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), qn / ql, ql > 1e-12);
    splats[o + 10u] = qout.x;
    splats[o + 11u] = qout.y;
    splats[o + 12u] = qout.z;
    splats[o + 13u] = qout.w;
}

@compute @workgroup_size(64)
fn adam_geometry(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(g.limit.x)) { return; }

    let gb = i * GRADS_PER_SPLAT;
    let up_cx = bitcast<f32>(grad_fixed[gb + 4u]);
    let up_cy = bitcast<f32>(grad_fixed[gb + 5u]);
    let up_ca = bitcast<f32>(grad_fixed[gb + 6u]);
    // dL/d(conic.y); conic.y = +cov_b/det in pixel axes (project()), the formulas below are for -cov_b/det: negate.
    let up_cb = -bitcast<f32>(grad_fixed[gb + 7u]);
    let up_cc = bitcast<f32>(grad_fixed[gb + 8u]);
    var up_invz = 0.0;
//DEPTH:     up_invz = bitcast<f32>(grad_invz[i]);

    // A splat this view never touched has no gradient. By default it takes no step: stale momentum would
    // drag geometry that nothing is currently constraining. The reference's default optimiser is torch
    // Adam, which steps EVERY parameter every iteration (m and v decay, the parameter keeps moving by
    // m_hat / sqrt(v_hat)); g.limit.w = 1 does that, so the two can be measured against each other.
    let o = i * FLOATS_PER_SPLAT;
    if (up_cx == 0.0 && up_cy == 0.0 && up_ca == 0.0 && up_cb == 0.0 && up_cc == 0.0 && up_invz == 0.0) {
        if (g.limit.w == 0.0) { return; }
        dense_zero_step(i, o);
        return;
    }

    let pos = vec3<f32>(splats[o + 0u], splats[o + 1u], splats[o + 2u]);
    let s_raw = vec3<f32>(splats[o + 6u], splats[o + 7u], splats[o + 8u]);
    let q_raw = vec4<f32>(splats[o + 10u], splats[o + 11u], splats[o + 12u], splats[o + 13u]);

    // ---- forward again, keeping the intermediates ----
    let rel = pos - u.cam_pos.xyz;
    let tx = dot(u.cam_right.xyz, rel);
    let ty = dot(u.cam_up.xyz, rel);
    let tz = dot(u.cam_fwd.xyz, rel);
    if (tz <= NEAR_PLANE) { return; }

    let qlen = length(q_raw);
    if (qlen < 1e-20) { return; }
    let q = q_raw / qlen;

    let sc3 = max(s_raw, vec3<f32>(1e-9, 1e-9, 1e-9));
    let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z;
    let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
    let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;

    let r00 = 1.0 - 2.0 * (yy + zz); let r01 = 2.0 * (xy - wz); let r02 = 2.0 * (xz + wy);
    let r10 = 2.0 * (xy + wz); let r11 = 1.0 - 2.0 * (xx + zz); let r12 = 2.0 * (yz - wx);
    let r20 = 2.0 * (xz - wy); let r21 = 2.0 * (yz + wx); let r22 = 1.0 - 2.0 * (xx + yy);

    let m00 = r00 * sc3.x; let m01 = r01 * sc3.y; let m02 = r02 * sc3.z;
    let m10 = r10 * sc3.x; let m11 = r11 * sc3.y; let m12 = r12 * sc3.z;
    let m20 = r20 * sc3.x; let m21 = r21 * sc3.y; let m22 = r22 * sc3.z;

    let M = mat3x3<f32>(
        vec3<f32>(m00, m10, m20),
        vec3<f32>(m01, m11, m21),
        vec3<f32>(m02, m12, m22));
    let sigma_world = M * transpose(M);
    let A = transpose(mat3x3<f32>(u.cam_right.xyz, u.cam_up.xyz, u.cam_fwd.xyz));
    let sc = A * sigma_world * transpose(A);

    let S00 = sc[0][0]; let S01 = sc[1][0]; let S02 = sc[2][0];
    let S11 = sc[1][1]; let S12 = sc[2][1]; let S22 = sc[2][2];

    let invz = 1.0 / tz;
    let invz2 = invz * invz;
    // Same Jacobian clamp as project(); see SplatGeometryGradients.Backward for the derivative it implies.
    let lim = 1.3 * 0.5 * u.viewport / u.focal;
    let clamp_x = abs(tx * invz) > lim.x;
    let clamp_y = abs(ty * invz) > lim.y;
    let txc = clamp(tx * invz, -lim.x, lim.x) * tz;
    let tyc = clamp(ty * invz, -lim.y, lim.y) * tz;
    let j00 = u.focal.x * invz;
    let j02 = -u.focal.x * txc * invz2;
    let j11 = u.focal.y * invz;
    let j12 = -u.focal.y * tyc * invz2;

    let cov_a = j00 * j00 * S00 + 2.0 * j00 * j02 * S02 + j02 * j02 * S22 + EWA_FILTER_PX2;
    let cov_b = j00 * j11 * S01 + j00 * j12 * S02 + j02 * j11 * S12 + j02 * j12 * S22;
    let cov_c = j11 * j11 * S11 + 2.0 * j11 * j12 * S12 + j12 * j12 * S22 + EWA_FILTER_PX2;

    let det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-20) { return; }
    let iD = 1.0 / det;
    let iD2 = iD * iD;

    // ---- 1. conic = Sigma_2D^-1 ----
    let gA = up_ca * (-cov_c * cov_c * iD2)
           + up_cb * (cov_b * cov_c * iD2)
           + up_cc * (iD - cov_a * cov_c * iD2);
    let gB = up_ca * (2.0 * cov_b * cov_c * iD2)
           + up_cb * (-iD - 2.0 * cov_b * cov_b * iD2)
           + up_cc * (2.0 * cov_a * cov_b * iD2);
    let gC = up_ca * (iD - cov_a * cov_c * iD2)
           + up_cb * (cov_a * cov_b * iD2)
           + up_cc * (-cov_a * cov_a * iD2);

    // ---- 2. Sigma_2D = J Sigma_cam J^T ----
    let gS00 = gA * j00 * j00;
    let gS01 = gB * j00 * j11;
    let gS02 = gA * 2.0 * j00 * j02 + gB * j00 * j12;
    let gS11 = gC * j11 * j11;
    let gS12 = gB * j02 * j11 + gC * 2.0 * j11 * j12;
    let gS22 = gA * j02 * j02 + gB * j02 * j12 + gC * j12 * j12;

    let gj00 = gA * 2.0 * (j00 * S00 + j02 * S02) + gB * (j11 * S01 + j12 * S02);
    let gj02 = gA * 2.0 * (j00 * S02 + j02 * S22) + gB * (j11 * S12 + j12 * S22);
    let gj11 = gB * (j00 * S01 + j02 * S12) + gC * 2.0 * (j11 * S11 + j12 * S12);
    let gj12 = gB * (j00 * S02 + j02 * S22) + gC * 2.0 * (j11 * S12 + j12 * S22);

    // ---- 3. Sigma_cam = A Sigma_world A^T, so dL/dSigma_world = A^T (dL/dSigma_cam) A ----
    // Unique-component gradients become a full symmetric matrix by HALVING the off-diagonals.
    // The result of A^T G A is already a matrix, so it must NOT be halved again on the way out -
    // doing so scales every scale and rotation gradient by a view-dependent 1.2 to 1.3.
    let h01 = 0.5 * gS01; let h02 = 0.5 * gS02; let h12 = 0.5 * gS12;
    let G = mat3x3<f32>(
        vec3<f32>(gS00, h01, h02),
        vec3<f32>(h01, gS11, h12),
        vec3<f32>(h02, h12, gS22));
    let W = transpose(A) * G * A;

    // ---- 4. Sigma_world = M M^T ----
    let dM = 2.0 * W * M;
    let gsx = dM[0][0] * r00 + dM[0][1] * r10 + dM[0][2] * r20;
    let gsy = dM[1][0] * r01 + dM[1][1] * r11 + dM[1][2] * r21;
    let gsz = dM[2][0] * r02 + dM[2][1] * r12 + dM[2][2] * r22;

    let gr00 = dM[0][0] * sc3.x; let gr10 = dM[0][1] * sc3.x; let gr20 = dM[0][2] * sc3.x;
    let gr01 = dM[1][0] * sc3.y; let gr11 = dM[1][1] * sc3.y; let gr21 = dM[1][2] * sc3.y;
    let gr02 = dM[2][0] * sc3.z; let gr12 = dM[2][1] * sc3.z; let gr22 = dM[2][2] * sc3.z;

    // ---- 5. R from the NORMALISED quaternion, then back through the normalisation ----
    let gnx = 2.0 * q.y * (gr01 + gr10) + 2.0 * q.z * (gr02 + gr20)
            - 4.0 * q.x * (gr11 + gr22) + 2.0 * q.w * (gr21 - gr12);
    let gny = -4.0 * q.y * (gr00 + gr22) + 2.0 * q.x * (gr01 + gr10)
            + 2.0 * q.w * (gr02 - gr20) + 2.0 * q.z * (gr12 + gr21);
    let gnz = -4.0 * q.z * (gr00 + gr11) + 2.0 * q.w * (gr10 - gr01)
            + 2.0 * q.x * (gr02 + gr20) + 2.0 * q.y * (gr12 + gr21);
    let gnw = 2.0 * q.z * (gr10 - gr01) + 2.0 * q.y * (gr02 - gr20)
            + 2.0 * q.x * (gr21 - gr12);

    let gn = vec4<f32>(gnx, gny, gnz, gnw);
    let gq = (gn - dot(gn, q) * q) / qlen;

    // ---- 6. Camera-space position: through the screen centre AND through J ----
    var gt = vec3<f32>(
        up_cx * u.focal.x * invz,
        up_cy * (-u.focal.y * invz),
        up_cx * (-u.focal.x * tx * invz2) + up_cy * (u.focal.y * ty * invz2));

    // Clamped: J02 no longer depends on tx, and its z derivative halves (it is -fx * (+-lim) / z).
    if (!clamp_x) { gt.x = gt.x + gj02 * (-u.focal.x * invz2); }
    if (!clamp_y) { gt.y = gt.y + gj12 * (-u.focal.y * invz2); }
    gt.z = gt.z
         + gj00 * (-u.focal.x * invz2)
         + gj02 * (select(2.0, 1.0, clamp_x) * u.focal.x * txc * invz2 * invz)
         + gj11 * (-u.focal.y * invz2)
         + gj12 * (select(2.0, 1.0, clamp_y) * u.focal.y * tyc * invz2 * invz);
    gt.z = gt.z - up_invz * invz2;   // the rendered inverse depth's own path (0 unless DepthVariant)

    let gpos = u.cam_right.xyz * gt.x + u.cam_up.xyz * gt.y + u.cam_fwd.xyz * gt.z;

    let gb_out = i * 10u;
    geom_out[gb_out + 0u] = gpos.x;
    geom_out[gb_out + 1u] = gpos.y;
    geom_out[gb_out + 2u] = gpos.z;
    geom_out[gb_out + 3u] = select(0.0, gsx, s_raw.x > 1e-9);
    geom_out[gb_out + 4u] = select(0.0, gsy, s_raw.y > 1e-9);
    geom_out[gb_out + 5u] = select(0.0, gsz, s_raw.z > 1e-9);
    geom_out[gb_out + 6u] = gq.x;
    geom_out[gb_out + 7u] = gq.y;
    geom_out[gb_out + 8u] = gq.z;
    geom_out[gb_out + 9u] = gq.w;

    // ---- Adam ----
    let step = g.lr.w;
    let ab = i * ADAM_SLOTS;

    for (var c = 0u; c < 3u; c = c + 1u) {
        var m = adam_m[ab + ADAM_POS + c];
        var v = adam_v[ab + ADAM_POS + c];
        let updated = adam(splats[o + c], gpos[c], g.lr.x, step, &m, &v);
        adam_m[ab + ADAM_POS + c] = m;
        adam_v[ab + ADAM_POS + c] = v;
        splats[o + c] = updated;
    }

    // Scale in log space. d/d(log s) = s * d/ds. A clamped scale contributed nothing to the
    // forward, so it gets no gradient either - see SplatGeometryGradients.
    let gs = vec3<f32>(gsx, gsy, gsz);
    // Needle regulariser (&anisoreg=W,R; 2026-12-08, hamamni-baths 'splinter streaks': 48-53% of visible splats had largest /
    // middle axis > 4 vs Kitchen's 32-36%). Loss W x mean over splats of max(0, largest / middle - R): above R it pushes the
    // largest axis's log scale down and the middle one's up, by W/N x ratio (the photos see a needle side-on as a streak).
    var gani = array<f32, 3>(0.0, 0.0, 0.0);
    if (g.reg.y > 0.0) {
        let s0 = sc3[0]; let s1 = sc3[1]; let s2 = sc3[2];
        let hi = select(select(2u, 1u, s1 >= s2), 0u, s0 >= s1 && s0 >= s2);
        let lo = select(select(2u, 1u, s1 <= s2), 0u, s0 < s1 && s0 <= s2);
        let md = 3u - hi - lo;
        let ratio = sc3[hi] / max(sc3[md], 1e-12);
        if (hi != lo && ratio > g.reg.z) {
            gani[hi] = g.reg.y * ratio;
            gani[md] = -g.reg.y * ratio;
        }
    }
    for (var c = 0u; c < 3u; c = c + 1u) {
        let live = select(0.0, 1.0, s_raw[c] > 1e-9);
        var m = adam_m[ab + ADAM_SCALE + c];
        var v = adam_v[ab + ADAM_SCALE + c];
        let updated = adam(log_scale[i * 3u + c], (gs[c] * live + g.reg.x) * sc3[c] + gani[c], g.lr.y, step, &m, &v);
        adam_m[ab + ADAM_SCALE + c] = m;
        adam_v[ab + ADAM_SCALE + c] = v;
        let lo = min(log(max(g.limit.z, scale_floor[i])), log(g.limit.y));
        let bounded = clamp(updated, lo, log(g.limit.y));
        log_scale[i * 3u + c] = bounded;
        splats[o + 6u + c] = exp(bounded);
    }

    var qn = vec4<f32>(0.0);
    for (var c = 0u; c < 4u; c = c + 1u) {
        var m = adam_m[ab + ADAM_QUAT + c];
        var v = adam_v[ab + ADAM_QUAT + c];
        qn[c] = adam(q_raw[c], gq[c], g.lr.z, step, &m, &v);
        adam_m[ab + ADAM_QUAT + c] = m;
        adam_v[ab + ADAM_QUAT + c] = v;
    }
    // Renormalise. The gradient is already orthogonal to q, so the length only drifts through
    // Adam curvature - but letting it drift makes the effective rotation rate depend on how
    // long the splat has been training.
    let ql = length(qn);
    let qout = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), qn / ql, ql > 1e-12);
    splats[o + 10u] = qout.x;
    splats[o + 11u] = qout.y;
    splats[o + 12u] = qout.z;
    splats[o + 13u] = qout.w;
}
";

    /// <summary>
    /// MCMC's position noise (gsplat inject_noise_to_position), after the optimiser step: each centre moves by its own
    /// covariance times a standard normal, times <c>cfg.x</c> = position lr x noise lr, gated by
    /// <c>sigmoid(-100 (opacity - 0.005))</c> - so it explores with the nearly dead and leaves the opaque alone.
    /// The RNG is GpuMcmc's hash with Box-Muller, so the gate can reproduce it on the host.
    /// </summary>
    public const string McmcNoise = @"
@group(0) @binding(0) var<storage, read_write> splats : array<f32>;   // 14 per splat
@group(0) @binding(1) var<uniform>             cfg    : vec4<f32>;    // x = scaler, y = splat count, z = seed

fn hash(x_in : u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u); x = x * 0x7feb352du;
    x = x ^ (x >> 15u); x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn normal(seed : u32, i : u32, slot : u32) -> f32 {
    let h1 = hash(seed ^ hash(i * 8u + slot * 2u));
    let h2 = hash(seed ^ hash(i * 8u + slot * 2u + 1u) ^ 0x9e3779b9u);
    let u1 = (f32(h1) + 1.0) * (1.0 / 4294967296.0);
    let u2 = f32(h2) * (1.0 / 4294967296.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530718 * u2);
}

@compute @workgroup_size(64)
fn mcmc_noise(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(cfg.y)) { return; }
    let o = i * 14u;
    let a = splats[o + 9u];
    let gate = 1.0 / (1.0 + exp(-100.0 * ((1.0 - a) - 0.995)));
    if (gate < 1e-12) { return; }

    let ql = length(vec4<f32>(splats[o + 10u], splats[o + 11u], splats[o + 12u], splats[o + 13u]));
    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (ql > 1e-20) { q = vec4<f32>(splats[o + 10u], splats[o + 11u], splats[o + 12u], splats[o + 13u]) / ql; }
    let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z;
    let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
    let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;
    // Columns of R.
    let R = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)));
    let s = vec3<f32>(splats[o + 6u], splats[o + 7u], splats[o + 8u]);
    let seed = u32(cfg.z);
    let e = vec3<f32>(normal(seed, i, 0u), normal(seed, i, 1u), normal(seed, i, 2u)) * (gate * cfg.x);
    // cov e = R S^2 R^T e
    let d = R * ((transpose(R) * e) * s * s);
    splats[o + 0u] = splats[o + 0u] + d.x;
    splats[o + 1u] = splats[o + 1u] + d.y;
    splats[o + 2u] = splats[o + 2u] + d.z;
}
";

    /// <summary>Fold dL/dRGB into dL/d(SH rest) using the same basis as <c>eval_sh_rgb</c>.</summary>
    // UniformsBlock already declares FLOATS_PER_SPLAT / GRADS_PER_SPLAT; do not redeclare.
    public const string ScatterShGrad = UniformsBlock + @"
@group(0) @binding(1) var<storage, read>       splats     : array<f32>;
@group(0) @binding(2) var<storage, read>       grad_fixed : array<u32>;   // f32 bits
// Plain f32, no atomics: one thread owns one splat's 45 slots. The i32 fixed-point version
// quantised at the colour scale for no reason - nothing else ever adds into this buffer.
// Three part buffers of 15 (SphericalHarmonics.Parts), the layout of sh_rest0..2.
@group(0) @binding(3) var<storage, read_write> grad_sh0   : array<f32>;
@group(0) @binding(4) var<uniform>             cfg        : vec4<f32>; // w=splat count
@group(0) @binding(5) var<storage, read_write> grad_sh1   : array<f32>;
@group(0) @binding(6) var<storage, read_write> grad_sh2   : array<f32>;

const SH_PART_FLOATS : u32 = 15u;

fn put_grad_sh(i : u32, k : u32, v : f32) {
    let o = i * SH_PART_FLOATS + k % SH_PART_FLOATS;
    if (k < SH_PART_FLOATS) { grad_sh0[o] = v; }
    else if (k < 2u * SH_PART_FLOATS) { grad_sh1[o] = v; }
    else { grad_sh2[o] = v; }
}

@compute @workgroup_size(64)
fn scatter_sh_grad(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(cfg.w)) { return; }
    if (u.sh_degree < 1u) { return; }

    let o = i * FLOATS_PER_SPLAT;
    let pos = vec3<f32>(splats[o], splats[o + 1u], splats[o + 2u]);
    let dir = normalize(pos - u.cam_pos.xyz);
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;

    let gr = vec3<f32>(
        bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + 0u]),
        bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + 1u]),
        bitcast<f32>(grad_fixed[i * GRADS_PER_SPLAT + 2u]));
    if (gr.x == 0.0 && gr.y == 0.0 && gr.z == 0.0) { return; }


    if (u.sh_degree >= 1u) {
        let b1 = -y * 0.4886025119029199;
        let b2 = z * 0.4886025119029199;
        let b3 = -x * 0.4886025119029199;
        for (var c = 0u; c < 3u; c = c + 1u) {
            let gc = gr[c];
            if (gc != 0.0) {
                put_grad_sh(i, 0u + c, gc * b1);
                put_grad_sh(i, 3u + c, gc * b2);
                put_grad_sh(i, 6u + c, gc * b3);
            }
        }
    }
    if (u.sh_degree >= 2u) {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let bs = array<f32, 5>(
            1.0925484305920792 * xy,
            -1.0925484305920792 * yz,
            0.31539156525252005 * (2.0 * zz - xx - yy),
            -1.0925484305920792 * xz,
            0.5462742152960396 * (xx - yy));
        for (var k = 0u; k < 5u; k = k + 1u) {
            let bk = bs[k];
            for (var c = 0u; c < 3u; c = c + 1u) {
                let gc = gr[c];
                if (gc != 0.0) {
                    put_grad_sh(i, 9u + k * 3u + c, gc * bk);
                }
            }
        }
    }
    if (u.sh_degree >= 3u) {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let bs = array<f32, 7>(
            -0.5900435899266435 * y * (3.0 * xx - yy),
            2.890611442640554 * xy * z,
            -0.4570457994644658 * y * (4.0 * zz - xx - yy),
            0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            -0.4570457994644658 * x * (4.0 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3.0 * yy));
        for (var k = 0u; k < 7u; k = k + 1u) {
            let bk = bs[k];
            for (var c = 0u; c < 3u; c = c + 1u) {
                let gc = gr[c];
                if (gc != 0.0) {
                    put_grad_sh(i, 24u + k * 3u + c, gc * bk);
                }
            }
        }
    }
}
";

    public const string AdamShRest = @"
@group(0) @binding(0) var<storage, read_write> sh_rest    : array<f32>;
@group(0) @binding(1) var<storage, read>       grad_sh    : array<f32>;
@group(0) @binding(2) var<storage, read_write> adam_m     : array<u32>; // bfloat16 pairs, low half first
@group(0) @binding(3) var<storage, read_write> adam_v     : array<u32>;
@group(0) @binding(4) var<uniform>             cfg        : vec4<f32>; // x=lr y=part z=step w=count

// One SH part per dispatch (SphericalHarmonics.Parts): 15 floats and 8 moment words a splat in each binding.
const SH_REST_FLOATS : u32 = 15u;
const SH_MOMENT_WORDS : u32 = 8u;
const BETA1 : f32 = 0.9;
const BETA2 : f32 = 0.999;
const EPS : f32 = 1e-15;

fn adam(value : f32, grad : f32, lr : f32, step : f32, m : ptr<function, f32>, v : ptr<function, f32>) -> f32 {
    *m = BETA1 * (*m) + (1.0 - BETA1) * grad;
    *v = BETA2 * (*v) + (1.0 - BETA2) * grad * grad;
    let m_hat = *m / (1.0 - pow(BETA1, step));
    let v_hat = *v / (1.0 - pow(BETA2, step));
    return value - lr * m_hat / (sqrt(v_hat) + EPS);
}

fn hash_u32(x : u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return h;
}

fn from_bf16(h : u32) -> f32 { return bitcast<f32>(h << 16u); }

// Stochastic rounding to bfloat16: add uniform noise below the kept 16 bits, then truncate, so the magnitude rounds up
// with probability equal to the dropped fraction and the stored value is right ON AVERAGE. Round-to-nearest would
// freeze the second moment: v changes ~0.1% a step (BETA2 = 0.999), under bf16's ~0.4% resolution, so every update
// would round back to the old value. A value that came from bf16 has zero low bits and is stored exactly.
fn to_bf16_sr(x : f32, noise : u32) -> u32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7f800000u) == 0x7f800000u) { return b >> 16u; } // inf / nan: no noise
    return (b + (noise & 0xffffu)) >> 16u;
}

@compute @workgroup_size(64)
fn adam_sh_rest(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= u32(cfg.w)) { return; }
    let step = cfg.z;
    let lr = cfg.x;
    let base = i * SH_REST_FLOATS;
    let wbase = i * SH_MOMENT_WORDS;
    // cfg.y = this dispatch's SH part, so the three parts draw independent rounding noise.
    let seed = hash_u32((i * 0x9e3779b9u) ^ (u32(step) * 0x85ebca6bu) ^ (u32(cfg.y) * 0x632be5abu));
    for (var w = 0u; w < SH_MOMENT_WORDS; w = w + 1u) {
        let j0 = 2u * w;
        let j1 = j0 + 1u;
        let g0 = grad_sh[base + j0];
        var g1 = 0.0;
        if (j1 < SH_REST_FLOATS) { g1 = grad_sh[base + j1]; }
        if (g0 == 0.0 && g1 == 0.0) { continue; }
        let mw = adam_m[wbase + w];
        let vw = adam_v[wbase + w];
        var m0 = from_bf16(mw & 0xffffu);
        var m1 = from_bf16(mw >> 16u);
        var v0 = from_bf16(vw & 0xffffu);
        var v1 = from_bf16(vw >> 16u);
        if (g0 != 0.0) { sh_rest[base + j0] = adam(sh_rest[base + j0], g0, lr, step, &m0, &v0); }
        if (g1 != 0.0) { sh_rest[base + j1] = adam(sh_rest[base + j1], g1, lr, step, &m1, &v1); }
        let r = hash_u32(seed ^ (w * 0x27d4eb2du));
        let r2 = hash_u32(r);
        adam_m[wbase + w] = to_bf16_sr(m0, r) | (to_bf16_sr(m1, r >> 16u) << 16u);
        adam_v[wbase + w] = to_bf16_sr(v0, r2) | (to_bf16_sr(v1, r2 >> 16u) << 16u);
    }
}
";

    /// <summary>
    /// Densify remap: copy float rows from prior[src] into next[i], or leave zeros when
    /// sources[i] &lt; 0. Used for Adam moments and SH rest so densify never CopyToHost the
    /// whole moment bank (MEASURED OOM at 831k splats on WASM via ReadAdamStateAsync).
    /// </summary>
    public const string RemapFloatRows = @"
// u32, not f32: a bit copy. Packed bfloat16 pairs (the SH moments) read as f32 can be subnormal, and a GPU may flush
// those to zero on load or store; the f32 banks copy bit-exactly too.
@group(0) @binding(0) var<storage, read>       prior   : array<u32>;
@group(0) @binding(1) var<storage, read_write> next    : array<u32>;
@group(0) @binding(2) var<storage, read>       sources : array<i32>;
@group(0) @binding(3) var<uniform>             cfg     : vec4<u32>; // x=newCount y=stride z=oldCount w=zeroSlotOr!0

@compute @workgroup_size(64)
fn remap_float_rows(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;   // 2D past 65535 groups (DispatchLinear)
    if (i >= cfg.x) { return; }
    let src = sources[i];
    let stride = cfg.y;
    let dst = i * stride;
    if (src >= 0 && u32(src) < cfg.z) {
        let s = u32(src) * stride;
        for (var j = 0u; j < stride; j = j + 1u) {
            next[dst + j] = prior[s + j];
        }
    }
    // Optional: zero one slot after copy (opacity-reset kills opacity momentum).
    if (cfg.w < stride) {
        next[dst + cfg.w] = 0u; // the bits of 0.0
    }
}
";
}
