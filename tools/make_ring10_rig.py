"""Write a rig.json for compare_pano_poses.py: Ring10 views (EquirectProjection.ViewRotation) for each named frame.

    python tools/make_ring10_rig.py <out rig.json> <frame stem> [<frame stem> ...]"""
import json
import math
import sys


def view_rotation(heading_deg, pitch_deg):   # EquirectProjection.ViewRotation (same as map_video360_frames.py)
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    fwd = [math.cos(p) * math.sin(h), -math.sin(p), math.cos(p) * math.cos(h)]
    right = [math.cos(h), 0.0, -math.sin(h)]
    down = [fwd[1] * right[2] - fwd[2] * right[1], fwd[2] * right[0] - fwd[0] * right[2], fwd[0] * right[1] - fwd[1] * right[0]]
    return right + down + fwd


ring10 = {f"h{k * 45:03d}": view_rotation(k * 45, 0) for k in range(8)}
ring10["up"] = view_rotation(0, 90)
ring10["down"] = view_rotation(0, -90)
out, stems = sys.argv[1], sys.argv[2:]
json.dump({"fov": 90.0, "views": "ring10", "frames": {s: ring10 for s in stems}}, open(out, "w"), indent=0)
print(f"rig for {len(stems)} frames -> {out}")
