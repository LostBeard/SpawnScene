"""Person boxes from D-FINE-S (onnxruntime CPU) on a folder of views, as DetrDetectionPipeline preprocesses: stretch to 640, [0,1], no
mean/std; sigmoid logits; class 0 = person. Draws the boxes onto a contact sheet. usage: dfine_people.py <model.onnx> <views dir> <out.jpg>"""
import os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

model, vdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
sess = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
names = ['h000', 'h045', 'h090', 'h135', 'h180', 'h225', 'h270', 'h315', 'down']
tiles = []
for n in names:
    im = Image.open(os.path.join(vdir, n + '.jpg')).convert('RGB')
    x = np.asarray(im.resize((640, 640), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
    logits, boxes = sess.run(None, {'pixel_values': x})
    p = 1 / (1 + np.exp(-logits[0, :, 0]))
    keep = np.where(p > 0.3)[0]
    d = ImageDraw.Draw(im)
    W, H = im.size
    found = []
    for q in keep[np.argsort(-p[keep])]:
        cx, cy, w, h = boxes[0, q]
        b = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
        d.rectangle(b, outline=(255, 0, 0), width=3)
        d.text((b[0] + 3, b[1] + 3), f'{p[q]:.2f}', fill=(255, 0, 0))
        found.append(f'{p[q]:.2f} box ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})')
    print(n, 'person:', found if found else 'none')
    tiles.append(im)
s = tiles[0].size[0]
sheet = Image.new('RGB', (s * 5, s * 2), 'white')
for i, im in enumerate(tiles): sheet.paste(im, ((i % 5) * s, (i // 5) * s))
sheet.save(out, quality=85)
print('wrote', out)
