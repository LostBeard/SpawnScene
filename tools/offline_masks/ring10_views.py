"""Cut Ring10 views (EquirectProjection convention: pano x right, y DOWN, z forward; lon = atan2(x, z), lat = asin(y)) out of one
equirect frame, 90 deg FOV, for looking at where a 360 operator lands. usage: ring10_views.py <equirect.jpg> <out dir> [size]"""
import math, sys, os
import numpy as np
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 512
os.makedirs(out, exist_ok=True)
pano = np.asarray(Image.open(src).convert('RGB')).astype(np.float32)
H, W = pano.shape[:2]

def rot(h, p):
    h, p = math.radians(h), math.radians(p)
    fwd = np.array([math.cos(p) * math.sin(h), -math.sin(p), math.cos(p) * math.cos(h)])
    right = np.array([math.cos(h), 0.0, -math.sin(h)])
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd])          # view_from_pano rows

f = 0.5 * size / math.tan(math.radians(45))
ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
cam = np.stack([(xs + 0.5 - size / 2) / f, (ys + 0.5 - size / 2) / f, np.ones_like(xs)], -1)
views = {f"h{k * 45:03d}": (k * 45, 0) for k in range(8)}
views["down"] = (0, -90)
for name, (h, p) in views.items():
    d = cam @ rot(h, p)                           # pano = V^T cam, row-vector form
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2]); lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    u = ((lon / (2 * math.pi) + 0.5) * W) % W; v = np.clip((lat / math.pi + 0.5) * H, 0, H - 1)
    img = pano[v.astype(int), u.astype(int) % W]
    Image.fromarray(img.astype(np.uint8)).save(os.path.join(out, f"{name}.jpg"), quality=88)
print("wrote", len(views), "views to", out)
