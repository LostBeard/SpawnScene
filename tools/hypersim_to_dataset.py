"""Convert an Apple Hypersim scene (CC BY-SA 3.0) into a SpawnScene dataset WITH ground-truth depth.

    python tools/hypersim_to_dataset.py <hypersim_root> <scene> <DatasetName> [--out F:/data/hypersim_ss] [--cams cam_00,cam_01]
                                        [--every N] [--points 150000]

Input (as tools' hypersim download writes it, e.g. F:/data/hypersim/ai_050_005/):
    _detail/metadata_scene.csv                      meters_per_asset_unit
    _detail/cam_XX/camera_keyframe_orientations.hdf5  N x 3 x 3, world-from-camera (+x right, +y up, +z BACK)
    _detail/cam_XX/camera_keyframe_positions.hdf5     N x 3, asset units
    images/scene_cam_XX_final_hdf5/frame.IIII.color.hdf5           linear HDR, H x W x 3
    images/scene_cam_XX_geometry_hdf5/frame.IIII.depth_meters.hdf5 EUCLIDEAN distance to the optical centre (not planar)

Output:
    <out>/<scene>/images/<cam>_<IIII>.png   tone-mapped with ONE exposure for the whole scene (a per-image auto exposure, like
                                            Hypersim's own previews, makes the views disagree photometrically)
    <out>/<scene>/depth/<cam>_<IIII>.f16    PLANAR depth (camera z, meters), little-endian float16, H x W row-major; 0 = none
    SpawnScene/wwwroot/datasets/<DatasetName>/manifest.json, poses.par (Middlebury: K, world-to-camera R, t; OpenCV axes,
    meters), points3d.bin (from the ground-truth depth - real surface points, not a reconstruction)

WHY: every real-capture measurement mixes our poses, the photos' coverage and the trainer, and nothing says what is really in the
room - floaters were judged by eye (TJ, 2026-12-07/08). Here the depth at every frame is the truth: opacity in front of it is a
floater, transmittance through it is see-through, and the poses are exact, so trainer error separates from SfM error.

Only scenes without lens / tilt shift, vignetting or depth of field are accepted for a pinhole (the scenes picked 2026-12-08:
ai_050_005, ai_016_009, ai_029_005 - checked against contrib/mikeroberts3000/metadata_camera_parameters.csv).
"""
import argparse
import csv
import json
import math
import os
import struct
import sys

import h5py
import numpy as np
from PIL import Image

W, H = 1024, 768
FOV_X = 1.0471975511965976   # 60 deg: settings_camera_fov of every scene picked
FX = (W / 2) / math.tan(FOV_X / 2)
FY = FX                       # square pixels; Hypersim's vertical fov follows the aspect
CX, CY = W / 2, H / 2         # COLMAP convention (pixel centres at +0.5), as colmap_to_dataset.py writes
GAMMA = 2.2
# NYU40 labels (Hypersim's semantic.hdf5) whose depth is NOT what the photo shows: the depth stops at the glass / mirror while the
# pixel shows the garden behind or a reflection. Scored as "no ground truth" (depth 0) when the semantic map was downloaded.
NO_TRUTH_LABELS = (9, 19)   # window, mirror


def h5(path):
    with h5py.File(path, "r") as f:
        return np.array(f["dataset"])


def meters_per_unit(scene_dir):
    with open(os.path.join(scene_dir, "_detail", "metadata_scene.csv"), newline="") as f:
        for row in csv.DictReader(f):
            if row["parameter_name"] == "meters_per_asset_unit":
                return float(row["parameter_value"])
    sys.exit("no meters_per_asset_unit in metadata_scene.csv")


def planar_from_distance(dist):
    """Hypersim depth_meters is the distance to the optical centre; camera z = d / |(x, y, 1)| per pixel."""
    u = (np.arange(W) + 0.5 - CX) / FX
    v = (np.arange(H) + 0.5 - CY) / FY
    norm = np.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)
    z = dist / norm
    return np.where(np.isfinite(z) & (z > 0), z, 0.0).astype(np.float32)


def world_to_cv(R_wc, pos_m):
    """Hypersim camera (+y up, +z back) -> OpenCV (+y down, +z forward): flip y and z. Returns world-to-camera R, t."""
    flip = np.diag([1.0, -1.0, -1.0])
    R = flip @ R_wc.T
    t = -R @ pos_m
    return R, t


def unproject(z, R, t, step):
    vs, us = np.mgrid[0:H:step, 0:W:step]
    zz = z[vs, us]
    ok = zz > 0
    x = (us[ok] + 0.5 - CX) / FX * zz[ok]
    y = (vs[ok] + 0.5 - CY) / FY * zz[ok]
    pc = np.stack([x, y, zz[ok]], 1)
    return (pc - t) @ R, vs[ok], us[ok]   # world = R^T (pc - t)


def project(Pw, R, t):
    pc = Pw @ R.T + t
    z = pc[:, 2]
    u = pc[:, 0] / np.maximum(z, 1e-9) * FX + CX - 0.5
    v = pc[:, 1] / np.maximum(z, 1e-9) * FY + CY - 0.5
    return u, v, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("scene")
    ap.add_argument("name")
    ap.add_argument("--out", default="F:/data/hypersim_ss")
    ap.add_argument("--cams", default="", help="comma list (default: every cam_XX in _detail)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--points", type=int, default=150000)
    args = ap.parse_args()

    sd = os.path.join(args.root, args.scene)
    mpu = meters_per_unit(sd)
    cams = [c for c in sorted(os.listdir(os.path.join(sd, "_detail"))) if c.startswith("cam_")]
    if args.cams:
        cams = [c for c in cams if c in args.cams.split(",")]
    frames = []   # (name, color path, depth path, R, t)
    for cam in cams:
        Rs = h5(os.path.join(sd, "_detail", cam, "camera_keyframe_orientations.hdf5"))
        Ps = h5(os.path.join(sd, "_detail", cam, "camera_keyframe_positions.hdf5")) * mpu
        cdir = os.path.join(sd, "images", f"scene_{cam}_final_hdf5")
        ddir = os.path.join(sd, "images", f"scene_{cam}_geometry_hdf5")
        if not os.path.isdir(cdir) or not os.path.isdir(ddir):
            print(f"{cam}: images missing - skipped")
            continue
        idx = sorted(int(f.split(".")[1]) for f in os.listdir(cdir) if f.endswith(".color.hdf5"))
        for i in idx[:: max(1, args.every)]:
            dp = os.path.join(ddir, f"frame.{i:04d}.depth_meters.hdf5")
            if not os.path.isfile(dp) or i >= len(Rs):
                continue
            R, t = world_to_cv(Rs[i].astype(np.float64), Ps[i].astype(np.float64))
            frames.append((f"{cam}_{i:04d}", os.path.join(cdir, f"frame.{i:04d}.color.hdf5"), dp, R, t))
    if len(frames) < 2:
        sys.exit("fewer than two frames with colour and depth")
    print(f"{args.scene}: {len(frames)} frames from {len(cams)} camera paths, {mpu:.4g} m per asset unit")

    # -- Convention check: frame A's depth, unprojected and projected into a neighbour B, must land on B's depth. --
    errs = []
    for a in range(0, len(frames) - 1, max(1, len(frames) // 12)):
        b = a + 1
        if frames[a][0][:6] != frames[b][0][:6]:
            continue
        za = planar_from_distance(h5(frames[a][2]))
        zb = planar_from_distance(h5(frames[b][2]))
        Pw, _, _ = unproject(za, frames[a][3], frames[a][4], 8)
        u, v, z = project(Pw, frames[b][3], frames[b][4])
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        zb_at = zb[vi[ok], ui[ok]]
        good = zb_at > 0
        rel = np.abs(z[ok][good] - zb_at[good]) / zb_at[good]
        if rel.size > 100:
            errs.append(float(np.median(rel)))
    if not errs:
        sys.exit("no neighbouring frame pairs to check the pose convention with")
    med = float(np.median(errs))
    print(f"convention check: neighbour reprojection median relative depth error {med:.4f} over {len(errs)} pairs")
    if med > 0.02:
        sys.exit(f"reprojection error {med:.3f} is too high - the pose / depth convention is read wrongly; nothing written")

    # -- One exposure for the scene: the 90th percentile luminance over a sample of frames maps to 0.8 after gamma. --
    lum = []
    for f in frames[:: max(1, len(frames) // 24)]:
        c = h5(f[1]).astype(np.float32)
        l = 0.3 * c[..., 0] + 0.59 * c[..., 1] + 0.11 * c[..., 2]
        lum.append(l[np.isfinite(l)][::17])
    p90 = float(np.percentile(np.concatenate(lum), 90))
    scale = (0.8 ** GAMMA) / max(p90, 1e-6)
    print(f"tone map: one exposure for the scene, linear x {scale:.4g} (p90 luminance {p90:.4g}), gamma {GAMMA}")

    out = os.path.join(args.out, args.scene)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "depth"), exist_ok=True)
    per_frame = max(1, args.points // len(frames))
    rng = np.random.default_rng(1208)
    pts = []
    masked_px, sem_frames = 0, 0
    for k, (name, cp, dp, R, t) in enumerate(frames):
        c = h5(cp).astype(np.float32)
        c = np.where(np.isfinite(c), c, 0.0)
        img = np.clip(np.power(np.clip(c * scale, 0, None), 1 / GAMMA), 0, 1)
        rgb8 = (img * 255 + 0.5).astype(np.uint8)
        Image.fromarray(rgb8).save(os.path.join(out, "images", name + ".png"))
        z = planar_from_distance(h5(dp))
        sp = dp.replace(".depth_meters.hdf5", ".semantic.hdf5")
        if os.path.isfile(sp):
            sem = h5(sp)
            masked = np.isin(sem, NO_TRUTH_LABELS)
            z = np.where(masked, 0.0, z).astype(np.float32)
            masked_px += int(masked.sum()); sem_frames += 1
        z.astype("<f2").tofile(os.path.join(out, "depth", name + ".f16"))
        vs = rng.integers(0, H, per_frame * 3)
        us = rng.integers(0, W, per_frame * 3)
        sel = z[vs, us] > 0
        vs, us = vs[sel][:per_frame], us[sel][:per_frame]
        zz = z[vs, us]
        pc = np.stack([(us + 0.5 - CX) / FX * zz, (vs + 0.5 - CY) / FY * zz, zz], 1)
        Pw = (pc - t) @ R
        pts.append(np.concatenate([Pw, rgb8[vs, us].astype(np.float64)], 1))
        if k % 100 == 0:
            print(f"  {k}/{len(frames)} frames written")
    pts = np.concatenate(pts)
    print(f"windows / mirrors: {sem_frames} of {len(frames)} frames had a semantic map; "
          f"{masked_px / max(1, sem_frames * W * H):.1%} of their pixels marked 'no ground truth'")

    ds = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SpawnScene", "wwwroot", "datasets", args.name))
    os.makedirs(ds, exist_ok=True)
    with open(os.path.join(ds, "poses.par"), "w") as f:
        f.write(f"{len(frames)}\n")
        for name, _, _, R, t in frames:
            vals = [FX, 0, CX, 0, FY, CY, 0, 0, 1] + list(R.flatten()) + list(t)
            f.write(f"{name}.png " + " ".join(f"{v:.9g}" for v in vals) + "\n")
    with open(os.path.join(ds, "points3d.bin"), "wb") as f:
        f.write(struct.pack("<i", len(pts)))
        for x, y, z, r, g, b in pts:
            f.write(struct.pack("<fffBBBB", x, y, z, int(r), int(g), int(b), 255))
    manifest = dict(
        name=args.name, source=os.path.abspath(out), imageDir="images", images=[fr[0] + ".png" for fr in frames],
        width=W, height=H, poses="poses.par", points="points3d.bin", pointCount=len(pts),
        groundTruthDepth=dict(dir="depth", ext=".f16", format="float16 little-endian, planar camera z in meters, H x W row-major, 0 = none"),
        license="Apple Hypersim, CC BY-SA 3.0 (https://github.com/apple/ml-hypersim) - internal benchmark; attribution + share-alike if published",
        note=f"Converted from Hypersim {args.scene} by tools/hypersim_to_dataset.py: exact poses (meters), one scene exposure, "
             f"points from ground-truth depth. Images are mounted from source, not copied.",
    )
    with open(os.path.join(ds, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {ds}: {len(frames)} frames, {len(pts):,} ground-truth points; images + depth in {out}")


if __name__ == "__main__":
    main()
