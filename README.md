# SyncNet — Modernized Python 3 Package

Modernized version of [joonson/syncnet_python](https://github.com/joonson/syncnet_python).

**Same pretrained weights. Modern codebase.**

---

## What changed vs the original

| Area | Original | This version |
|---|---|---|
| Python | 2/3 mixed | Python 3.10+ only |
| Device | Hardcoded `.cuda()` | Auto-detects CUDA / MPS / CPU |
| Audio loading | `scipy.io.wavfile` | `torchaudio` |
| Weight loading | Manual string surgery | Clean `load_state_dict` with diagnostics |
| Scene detection | `scenedetect` old API | `scenedetect >= 0.6` (fixes tuple bug) |
| Model definition | Same (weight-compatible) | Same (weight-compatible) |
| Package structure | Flat scripts | `syncnet/` package + `scripts/` |

---

## Setup

```bash
# 1. Clone / copy this repo
cd syncnet_python

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download pretrained weights
bash download_model.sh data/
```

This downloads:
- `data/syncnet_v2.model` — SyncNet weights
- `data/sfd_face.pth` — S3FD face detector weights

---

## Usage

### Full pipeline (detect faces → crop → evaluate)

```bash
# Step 1: preprocess video (scene detect, face track, crop)
python scripts/run_pipeline.py \
    --videofile /path/to/video.mp4 \
    --reference my_video \
    --data_dir /path/to/output

# Step 2: run SyncNet evaluation
python scripts/run_syncnet.py \
    --videofile /path/to/video.mp4 \
    --reference my_video \
    --data_dir /path/to/output \
    --initial_model data/syncnet_v2.model
```

Results are written to `<data_dir>/pywork/<reference>/offsets.txt`.

### Python API

```python
from syncnet import SyncNetInstance

# Load model (auto-selects CUDA / MPS / CPU)
model = SyncNetInstance(device="auto")
model.load_parameters("data/syncnet_v2.model")

# Evaluate a preprocessed face-crop AVI
result = model.evaluate(opt, videofile="path/to/crop.avi")

print(f"AV offset:   {result.offset:+d} frames")
print(f"Confidence:  {result.confidence:.4f}")
print(f"Min dist:    {result.min_dist:.4f}")
```

---

## Output directory structure

```
<data_dir>/
  pyavi/<reference>/          # intermediate AVI files
  pytmp/audio.wav             # extracted audio
  pywork/<reference>/
    scene.pckl                # detected scene cuts
    tracks.pckl               # face track bounding boxes
    crops.pckl                # paths to cropped face AVIs
    offsets.txt               # final AV offset results
  pycrop/<reference>/
    00000.avi                 # cropped face track 0
    00001.avi                 # cropped face track 1
    ...
```

---

## Weight compatibility

The `syncnet/model.py` class `S` is **architecturally identical** to the
original `SyncNetModel.py`. Layer names and `nn.Sequential` indices are
preserved exactly, so `syncnet_v2.model` loads without any modification.

To verify:
```python
import torch
from syncnet import SyncNetInstance

m = SyncNetInstance()
m.load_parameters("data/syncnet_v2.model")
# Should print: "Loaded 72/72 parameters from data/syncnet_v2.model"
```

---

## Citation

```bibtex
@InProceedings{Chung16a,
  author       = "Chung, J.~S. and Zisserman, A.",
  title        = "Out of time: automated lip sync in the wild",
  booktitle    = "Workshop on Multi-view Lip-reading, ACCV",
  year         = "2016",
}
```
