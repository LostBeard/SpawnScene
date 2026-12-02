# Offline operator-mask checks (Bones, 2026-12-01)

CPU-only scripts that reproduce what `&personmask=1` does in the app (Plans/operator-masking.md), using onnxruntime and the SAME ONNX files
the app loads. Tuvok proved ML's SAM 2 port exact against onnxruntime, so these show what the app will mask - without the GPU.
Run with the user Python and `-P` (numpy / onnxruntime / Pillow live in user site-packages, which `-I` hides; `-P` still keeps the data
folder off the import path).

| script | what it does |
|---|---|
| `ring10_views.py <equirect.jpg> <out dir> [size]` | cuts the 9 Ring10 views (8 ring + down; EquirectProjection convention) out of one 2:1 frame |
| `dfine_people.py <dfine.onnx> <views dir> <out.jpg>` | D-FINE-S person boxes (the pipeline's preprocessing) drawn on a contact sheet |
| `sam_people.py <dfine.onnx> <sam dir> <views dir> <out.jpg> [bar]` | D-FINE boxes -> SAM 2.1 tiny box prompts, best mask overlaid in red; prints IoU / object score / mask % |
| `pano_variance.py <video> <out.png> [frames] [width]` | per-pixel temporal spread of a 360 clip (the REJECTED "fixed to the camera" cue; kept to show why) |

Models (not in git; mirrored on models.spawndev.com): `D:\users\tj\Projects\_data360\models\dfine_s\model.onnx`
(`onnx-community/dfine_s_coco-ONNX`) and `D:\users\tj\Projects\_data360\models\sam21t\` (`onnx-community/sam2.1-hiera-tiny-ONNX`:
`onnx/vision_encoder.onnx(+_data)`, `onnx/prompt_encoder_mask_decoder.onnx(+_data)`, `preprocessor_config.json`).
Footage: `D:\users\tj\Projects\_data360\commons\moscow_metro_360.webm` (CC0, Wikimedia Commons, Svetlov Artem).

Example (one Moscow frame):
```
python -P tools/offline_masks/ring10_views.py moscow_t15.jpg ring10 384
python -P tools/offline_masks/sam_people.py D:/users/tj/Projects/_data360/models/dfine_s/model.onnx D:/users/tj/Projects/_data360/models/sam21t ring10 ring10_sam.jpg 0.3
```
Note `sam_people.py` does NOT apply PersonBoxFilter (min 3% of a view); the app does.
