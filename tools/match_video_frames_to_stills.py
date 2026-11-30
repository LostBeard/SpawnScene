"""Which still did each extracted video frame really come from? Decodes the clip at the times the extractor takes (slot k of count:
t = dur * (k + 0.5) / count) and matches each decoded frame to the stills by downscaled pixel difference - independent of any pose.

    python tools/match_video_frames_to_stills.py <clip.mp4> <stills dir> <count> <duration s>

Prints, per slot, the time, the still the timestamp mapping assumes (floor(10 t)), the best-matching still and its margin."""
import math
import os
import subprocess
import sys
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image

clip, stills_dir, count, dur = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
ff = imageio_ffmpeg.get_ffmpeg_exe()
names = sorted(f for f in os.listdir(stills_dir) if f.lower().endswith(".jpg"))
SIZE = (128, 64)


def small(img):
    return np.asarray(img.convert("L").resize(SIZE, Image.BILINEAR), dtype=np.float32) / 255.0


stills = [small(Image.open(os.path.join(stills_dir, n))) for n in names]
reader = imageio_ffmpeg.read_frames(clip)
fps = float(next(reader)["fps"])
reader.close()
with tempfile.TemporaryDirectory() as tmp:
    for k in range(count):
        t = dur * (k + 0.5) / count
        out = os.path.join(tmp, f"f{k}.png")
        # A browser seek shows the frame being DISPLAYED at t: the last one starting at or before t. ffmpeg's -ss (after -i) returns the
        # first frame starting at or after t - the next frame whenever t falls inside one (2026-11-30: that read +1 for 8 of 12 slots and
        # was wrong). So seek to the displayed frame's own start time.
        start = math.floor(t * fps + 1e-6) / fps
        subprocess.run([ff, "-loglevel", "error", "-i", clip, "-ss", f"{start:.6f}", "-frames:v", "1", "-y", out], check=True)
        f = small(Image.open(out))
        d = np.array([np.mean((f - s) ** 2) for s in stills])
        best = int(np.argmin(d))
        second = float(np.partition(d, 1)[1])
        assumed = min(len(names) - 1, int(math.floor(t * 10)))
        print(f"slot {k:2d} t={t:6.3f}s  assumed {assumed:2d} {names[assumed][:-4]}  best {best:2d} {names[best][:-4]}  "
              f"offset {best - assumed:+d}  mse {d[best]:.5f} (next {second:.5f})")
