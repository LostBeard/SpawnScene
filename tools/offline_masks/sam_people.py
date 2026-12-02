"""D-FINE person boxes -> SAM 2.1 tiny box prompts (onnxruntime CPU) on a folder of Ring10 views; overlays the best mask in red.
usage: sam_people.py <dfine.onnx> <sam dir> <views dir> <out.jpg> [bar]"""
import os, sys, json
import numpy as np
import onnxruntime as ort
from PIL import Image

dfine_path, sam_dir, vdir, out = sys.argv[1:5]
bar = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
cpu = ['CPUExecutionProvider']
det = ort.InferenceSession(dfine_path, providers=cpu)
enc = ort.InferenceSession(os.path.join(sam_dir, 'onnx/vision_encoder.onnx'), providers=cpu)
dec = ort.InferenceSession(os.path.join(sam_dir, 'onnx/prompt_encoder_mask_decoder.onnx'), providers=cpu)
pp = json.load(open(os.path.join(sam_dir, 'preprocessor_config.json')))
mean = np.array(pp['image_mean'], np.float32)[:, None, None]; std = np.array(pp['image_std'], np.float32)[:, None, None]

names = ['h000', 'h045', 'h090', 'h135', 'h180', 'h225', 'h270', 'h315', 'down']
tiles = []
for n in names:
    im = Image.open(os.path.join(vdir, n + '.jpg')).convert('RGB')
    W, H = im.size
    x = np.asarray(im.resize((640, 640), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
    logits, boxes = det.run(None, {'pixel_values': x})
    p = 1 / (1 + np.exp(-logits[0, :, 0]))
    keep = np.where(p > bar)[0]
    over = np.asarray(im, np.float32).copy()
    if len(keep):
        px = (np.asarray(im.resize((1024, 1024), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
        e0, e1, e2 = enc.run(None, {'pixel_values': px[None].astype(np.float32)})
        union = np.zeros((256, 256), np.float32)
        info = []
        for q in keep:
            cx, cy, bw, bh = boxes[0, q]
            b = np.array([[[(cx - bw / 2) * 1024, (cy - bh / 2) * 1024, (cx + bw / 2) * 1024, (cy + bh / 2) * 1024]]], np.float32)
            iou, masks, obj = dec.run(None, {'input_points': np.zeros((1, 1, 0, 2), np.float32), 'input_labels': np.zeros((1, 1, 0), np.int64),
                                             'input_boxes': b, 'image_embeddings.0': e0, 'image_embeddings.1': e1, 'image_embeddings.2': e2})
            best = int(np.argmax(iou[0, 0]))
            m = 1 / (1 + np.exp(-masks[0, 0, best]))
            union = np.maximum(union, m)
            info.append(f'box {p[q]:.2f} iou {iou[0, 0, best]:.2f} obj {obj[0, 0, 0]:+.1f} mask {100 * (m > 0.5).mean():.1f}%')
        up = np.asarray(Image.fromarray((union * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255.0
        over[..., 0] = over[..., 0] * (1 - up) + 255 * up
        over[..., 1:] *= (1 - 0.6 * up)[..., None]
        print(n, '; '.join(info))
    else:
        print(n, 'no person')
    tiles.append(Image.fromarray(over.clip(0, 255).astype(np.uint8)))
s = tiles[0].size[0]
sheet = Image.new('RGB', (s * 5, s * 2), 'white')
for i, t in enumerate(tiles): sheet.paste(t, ((i % 5) * s, (i // 5) * s))
sheet.save(out, quality=85)
print('wrote', out)
