"""Per-pixel temporal spread of a 360 clip's equirect frames: what stays fixed to the camera (operator, mount) has a low spread.
usage: pano_variance.py <video> <out.png> [frames] [width]"""
import subprocess, sys
import numpy as np
from PIL import Image
import imageio_ffmpeg

video, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
w = int(sys.argv[4]) if len(sys.argv) > 4 else 960
h = w // 2
ff = imageio_ffmpeg.get_ffmpeg_exe()
dur = 30.0
frames = []
for k in range(n):
    t = dur * (k + 0.5) / n
    raw = subprocess.run([ff, '-loglevel', 'error', '-ss', f'{t:.3f}', '-i', video, '-frames:v', '1', '-vf', f'scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    frames.append(np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.float32))
st = np.stack(frames)                                   # n, h, w, 3
med = np.median(st, axis=0)
spread = np.median(np.abs(st - med).mean(-1), axis=0)   # robust per-pixel deviation (0..255)
print('spread percentiles 5/25/50/75/95:', np.percentile(spread, [5, 25, 50, 75, 95]).round(1))
low = spread < np.percentile(spread, 10)
rows = np.where(low.any(1))[0]
print('low-spread (bottom 10%) share by latitude band (deg below horizon):')
for a, b in [(-90, -45), (-45, 0), (0, 30), (30, 60), (60, 90)]:
    r0, r1 = int((0.5 + a / 180) * h), int((0.5 + b / 180) * h)
    print(f'  {a:+4d}..{b:+4d}: {low[r0:r1].mean() * 100:5.1f}% of pixels')
vis = np.concatenate([med.astype(np.uint8), np.repeat(np.clip(spread * 4, 0, 255).astype(np.uint8)[..., None], 3, -1)], 0)
Image.fromarray(vis).save(out)
print('wrote', out)
