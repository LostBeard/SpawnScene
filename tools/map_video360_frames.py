"""Map a 360 video run's frame names (frame_NNNN_<view>.jpg) back to the stills the clip was made from, so compare_pano_poses.py can
score them against COLMAP. The clip (_data360/bigsur_video/bigsur360_4k.mp4) is the sorted stills, 0.1 s each; with one candidate per
slot the extractor took slot k at t = dur * (k + 0.5) / count, i.e. still floor(10 t).

    python tools/map_video360_frames.py <our_colmap_dir> <stills dir> <count> <duration s> <out_dir> [<clip.mp4>: map by pixel match]

Writes <out_dir>/images.txt (renamed) and <out_dir>/rig.json (Ring10 for every mapped frame)."""
import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))

colmap_dir, stills_dir, count, dur, out_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
clip = sys.argv[6] if len(sys.argv) > 6 else None
stills = sorted(f[:-4] for f in os.listdir(stills_dir) if f.lower().endswith(".jpg"))
name_of = {}
if os.environ.get("MAP_MEDIA_TIMES"):
    # The frames the browser really showed (VideoFrameExtractor &videoframetimes=1 logs each slot's mediaTime): the still at mediaTime x 10.
    # The extractor does NOT take t = dur (k + 0.5) / count (2026-11-30: its times were 0.50, 1.00, 1.40, 2.50 ... s, up to 3 stills off).
    for k, mt in enumerate(float(x) for x in os.environ["MAP_MEDIA_TIMES"].split(",")):
        name_of[f"frame_{k + 1:04d}"] = stills[min(len(stills) - 1, int(round(mt * 10)))]
elif clip:
    # The still each slot's decoded frame really is, by pixel match (tools/match_video_frames_to_stills.py). The timestamp guess
    # floor(10 t) is off by one for 8 of 12 slots of the wide clip (2026-11-30): harmless on consecutive stills, wrong on a wide path.
    out = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "match_video_frames_to_stills.py"), clip, stills_dir,
                          str(count), str(dur)], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        m = re.match(r"slot\s+(\d+) .* best\s+\d+ (\S+)", line)
        if m:
            name_of[f"frame_{int(m.group(1)) + 1:04d}"] = m.group(2)
    assert len(name_of) == count, out
if not name_of:
    for k in range(count):
        t = dur * (k + 0.5) / count
        name_of[f"frame_{k + 1:04d}"] = stills[min(len(stills) - 1, int(math.floor(t * 10)))]

os.makedirs(out_dir, exist_ok=True)
lines = open(os.path.join(colmap_dir, "images.txt"), encoding="utf-8").read().split("\n")
out = []
for ln in lines:
    parts = ln.split()
    m = re.match(r"^(?:.*_)?(frame_\d{4})_([a-z0-9]+)\.jpg$", parts[-1]) if len(parts) >= 10 else None
    if m:   # frame_NNNN_<view>.jpg, optionally behind the clip's name (the user path prefixes it: <clip>_frame_NNNN_<view>.jpg)
        parts[-1] = f"{name_of[m.group(1)]}_{m.group(2)}.jpg"
        ln = " ".join(parts)
    out.append(ln)
open(os.path.join(out_dir, "images.txt"), "w", encoding="utf-8").write("\n".join(out))


def view_rotation(heading_deg, pitch_deg):   # EquirectProjection.ViewRotation
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    fwd = [math.cos(p) * math.sin(h), -math.sin(p), math.cos(p) * math.cos(h)]
    right = [math.cos(h), 0.0, -math.sin(h)]
    down = [fwd[1] * right[2] - fwd[2] * right[1], fwd[2] * right[0] - fwd[0] * right[2], fwd[0] * right[1] - fwd[1] * right[0]]
    return right + down + fwd


ring10 = {f"h{k * 45:03d}": view_rotation(k * 45, 0) for k in range(8)}
ring10["up"] = view_rotation(0, 90)
ring10["down"] = view_rotation(0, -90)
rig = {"fov": 90.0, "views": "ring10", "frames": {name_of[f]: ring10 for f in name_of}}
json.dump(rig, open(os.path.join(out_dir, "rig.json"), "w"), indent=0)
print("mapped", len(name_of), "frames:", ", ".join(f"{k}->{v}" for k, v in list(name_of.items())[:3]), "...")
