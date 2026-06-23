# Bói Chỉ Tay — Palm Reading App

A local Streamlit app that uses your trained `best.pt` (SmallUNet, 6-class palm-line
segmentation) to read the three main palm lines — **Sinh đạo** (life line),
**Trí đạo** (head line), **Tâm đạo** (heart line) — from a live webcam capture,
and renders a Vietnamese reading in a lofi / liquid-glass UI.

## How capture works

Streamlit's browser-based camera widget can't do a true native "live feed +
press spacebar" interaction, so capture is handled by a small **separate OpenCV
window** (`camera_capture.py`), launched as a subprocess when you click
**"Mở camera & chụp"**:

- A live feed opens in its own window with a guide oval.
- Press **SPACE** to capture the current frame.
- Press **ESC** to cancel.
- The window closes automatically and control returns to the Streamlit app,
  which loads the captured frame and runs the model.

## Folder contents

```
palmistry_app/
├── app.py              Streamlit UI (run this)
├── camera_capture.py    OpenCV live-feed capture window (spacebar trigger)
├── palm_engine.py       Image diagnostics, palm crop, pseudo-mask, model inference, Vietnamese reading
├── model.py             SmallUNet architecture + checkpoint loader
├── best.pt              Your trained model checkpoint
├── requirements.txt
└── README.md
```

## Setup

1. Make sure you have Python 3.9+ and a working webcam.
2. (Recommended) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate        # on Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   If you have an NVIDIA GPU and want CUDA acceleration, instead install the
   matching CUDA build of torch from https://pytorch.org/get-started/locally/
   before/instead of the line in `requirements.txt`.

## Run

```bash
streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`).

1. Click **"📷 Mở camera & chụp"**.
2. A separate window opens with your live webcam feed. Place your open palm
   inside the oval guide, facing the camera.
3. Press **SPACE** to capture (or **ESC** to cancel).
4. The window closes and the app analyzes the photo automatically.
5. You'll see the cropped/aligned palm, the detected lines overlaid in color,
   and either:
   - a Vietnamese reading of the lines that were detected with high confidence, or
   - a "cần chụp lại" (please retake) message that names the specific issue
     (too dark, blurry, hand not found, etc.) and how to fix it.

Click **"↺ Làm mới"** to clear the result and capture again.

## Notes on the model

- The checkpoint was trained as a `SmallUNet(num_classes=6, base=32)` at
  `input_size=512`, matching the metadata stored inside `best.pt` itself
  (`base`, `input_size`, `model_size`, `class_map`, `validation_scores`).
- `palm_engine.py` is a trimmed, inference-only port of
  `palmistry_strict_auto_onefile.py`'s `predict_image` pipeline: the same
  quality gate, palm auto-crop, classical-CV pseudo-mask cross-check, strict
  acceptance thresholds, and Vietnamese reading generator — just without the
  dataset-building/training code paths, which the app doesn't need.
- Everything runs **locally** — no images or model data leave your machine.

## Troubleshooting

- **"Không mở được camera"** — another app may be using the webcam, or the
  camera index is wrong. Edit `--cam 0` to `--cam 1` (etc.) in the
  `run_camera_capture()` call inside `app.py` if you have multiple cameras.
- **Model loads slowly the first time** — this is normal; it's cached after
  the first run for the rest of the session (`st.cache_resource`).
- **Always says "cần chụp lại"** — check lighting (even, no strong shadows),
  distance (palm filling ~60–80% of frame), and focus (hold steady).
