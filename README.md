<<<<<<< HEAD
# 🎭 Real-Time Emotion Detection System

A production-quality real-time emotion detection system built with Python, OpenCV, and DeepFace (FER2013 CNN). Detects multiple faces simultaneously and classifies emotions with confidence scores.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎥 Live webcam feed | via OpenCV `VideoCapture` |
| 👤 Multi-face detection | OpenCV Haar Cascade |
| 🧠 Emotion classification | DeepFace CNN (FER2013-trained) |
| 😀 7 emotions | Happy, Neutral, Sad, Angry, Surprise, Fear, Disgust |
| 📊 Confidence scores | Shown per face + sidebar bars |
| 🖥️ Tkinter GUI | Dark-themed app with live probability bars |
| ⚡ Performance | Frame-skipping for real-time analysis |
| 📷 Camera selector | Choose from multiple webcam indices |

---

## 📁 Project Structure

```
AI_PROJECT/
├── main.py              ← Entry point (GUI or headless)
├── emotion_detector.py  ← Core detection engine
├── gui_app.py           ← Tkinter GUI application
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

---

## 🔧 Installation

### Step 1 – Make sure you have Python 3.10+

```bash
python --version
# Should output: Python 3.10.x or higher
```

> Download from https://www.python.org/downloads/ if needed. ✅ Make sure to check **"Add Python to PATH"** during install.

---

### Step 2 – Create a virtual environment (recommended)

```bash
cd d:\AI_PROJECT

# Create venv
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Windows CMD)
venv\Scripts\activate.bat
```

---

### Step 3 – Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⏳ This may take 3–5 minutes. TensorFlow + OpenCV are large packages.

---

### Step 4 – First-run model download

On the **very first run**, DeepFace will automatically download the FER2013 emotion model (~75 MB) from the internet. Subsequent runs are **fully offline**.

---

## 🚀 Running the Project

### Option A — GUI Mode (recommended)

```bash
python main.py
```

Click **▶ Start** in the window to begin detection.

### Option B — Headless / Plain OpenCV window

```bash
python main.py --headless
```

Press **Q** or **ESC** to quit.

### Option C — Use a different camera

```bash
python main.py --cam 1        # Use camera index 1
python main.py --headless --cam 2
```

---

## 🧠 How It Works

```
Webcam Frame
     │
     ▼
┌─────────────────────┐
│  Grayscale + CLAHE  │  ← Contrast normalisation
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Haar Cascade Face  │  ← Fast, CPU-friendly detection
│  Detector           │
└─────────────────────┘
     │  (bounding boxes)
     ▼
┌─────────────────────┐
│  Crop + Pad ROI     │  ← Extract each face with 10% padding
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  DeepFace Emotion   │  ← CNN trained on FER2013 dataset
│  Analyser           │    7-class softmax output
└─────────────────────┘
     │  {emotion: confidence%}
     ▼
┌─────────────────────┐
│  Render Overlay     │  ← Rounded box + pill label + bar
└─────────────────────┘
     │
     ▼
Display (OpenCV / Tkinter)
```

---

## 📊 Emotions Classified

| Emotion   | Colour       |
|-----------|-------------|
| 😊 Happy   | Amber/Gold   |
| 😐 Neutral | Light Grey   |
| 😮 Surprise| Cyan         |
| 😢 Sad     | Blue         |
| 😠 Angry   | Red          |
| 😨 Fear    | Purple       |
| 🤢 Disgust | Green        |

---

## ⚙️ Performance Tuning

Open `emotion_detector.py` and adjust these constants at the top:

```python
# Run DeepFace model every N frames (higher = faster, less smooth)
ANALYSIS_EVERY_N_FRAMES = 3     # default: 3

# Minimum confidence to show a label (else "Uncertain")
CONFIDENCE_THRESHOLD = 30.0     # percent
```

| Hardware | Recommended `ANALYSIS_EVERY_N_FRAMES` |
|---|---|
| Modern GPU | 1 (every frame) |
| Mid-range CPU | 3–5 |
| Low-power CPU | 8–10 |

---

## 🐛 Troubleshooting

### Camera not opening
- Make sure no other app (Zoom, Teams, OBS) is using the webcam
- Try `--cam 1` or `--cam 2` for external cameras

### `ModuleNotFoundError: No module named 'cv2'`
```bash
pip install opencv-python
```

### `ModuleNotFoundError: No module named 'deepface'`
```bash
pip install deepface
```

### TensorFlow GPU errors on CPU-only systems
DeepFace falls back to CPU automatically — no action needed.

### PowerShell execution policy error (venv)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 📦 Key Dependencies

| Library | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8 | Video capture, face detection, rendering |
| `deepface` | ≥ 0.0.93 | FER2013 CNN emotion model |
| `tensorflow` | ≥ 2.13 | Backend for DeepFace model inference |
| `Pillow` | ≥ 10.0 | Image conversion for Tkinter display |
| `numpy` | ≥ 1.24 | Array processing |

---

## 📄 License

MIT — free to use, modify, and distribute.
=======
# AI_PROJECTS
>>>>>>> 5c88bbf089941cc382033b7ad23c5f43efa6edd0
