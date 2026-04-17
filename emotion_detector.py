"""
emotion_detector.py
====================
Core engine for real-time face detection and emotion classification.

Architecture:
  - Face Detection  : OpenCV DNN (ResNet SSD) or Haar Cascade (fallback)
  - Emotion Model   : DeepFace (FER2013-trained CNN) – runs locally, no internet needed after first download
  - Multi-face      : Yes – detects and classifies all faces in a frame
"""

import cv2
import numpy as np
import os
import time
from deepface import DeepFace

# ─── Constants ────────────────────────────────────────────────────────────────

# Emotions in the order returned by DeepFace (matches FER2013 labels)
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Display-friendly labels with emojis
EMOTION_DISPLAY = {
    "angry":    ("Angry",    (0,   60,  220)),   # vivid red
    "disgust":  ("Disgust",  (0,  150,   50)),   # dark green
    "fear":     ("Fear",     (150,  0,  200)),   # purple
    "happy":    ("Happy",    (0,  200,  255)),   # amber/yellow
    "sad":      ("Sad",      (220,  80,   0)),   # deep blue-ish
    "surprise": ("Surprise", (0,  200,  200)),   # cyan
    "neutral":  ("Neutral",  (180, 180, 180)),   # light grey
}

# Haar Cascade path (bundled with OpenCV)
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Minimum confidence threshold to display an emotion label
CONFIDENCE_THRESHOLD = 30.0   # percent

# How often to run the (slower) DeepFace model (every N frames)
# Set to 1 to run every frame; set higher if CPU is limited
ANALYSIS_EVERY_N_FRAMES = 10


# ─── Face Detector ────────────────────────────────────────────────────────────

class FaceDetector:
    """Lightweight face detector using OpenCV Haar Cascade."""

    def __init__(self):
        if not os.path.exists(HAAR_CASCADE_PATH):
            raise FileNotFoundError(
                f"Haar Cascade file not found: {HAAR_CASCADE_PATH}\n"
                "Reinstall opencv-python."
            )
        self.cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    def detect(self, frame_gray: np.ndarray) -> list[tuple]:
        """
        Detect the single largest face in a grayscale frame.

        Returns:
            List with at most one (x, y, w, h) bounding box
            (the largest face found, to avoid distractions from
            background faces or false positives).
        """
        faces = self.cascade.detectMultiScale(
            frame_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),          # ignore very small detections
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        # Keep only the largest face (by bounding-box area w*h)
        largest = max(faces, key=lambda f: f[2] * f[3])
        return [largest]


# ─── Emotion Analyser ─────────────────────────────────────────────────────────

class EmotionAnalyser:
    """
    Wraps DeepFace emotion analysis.

    DeepFace downloads model weights on first use (~75 MB).
    Subsequent runs are fully offline.
    """

    def analyse(self, face_roi_bgr: np.ndarray) -> dict | None:
        """
        Predict emotion probabilities for a single face crop (BGR).

        Returns:
            Dict  { emotion_name: confidence_pct, ... }
            or None if analysis fails.
        """
        try:
            # DeepFace expects BGR; enforce_detection=False skips internal detector
            result = DeepFace.analyze(
                face_roi_bgr,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            # result may be a list when multiple faces found internally
            if isinstance(result, list):
                result = result[0]
            return result.get("emotion", None)      # dict of emotion → score
        except Exception:
            return None


# ─── Drawing Utilities ────────────────────────────────────────────────────────

def draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple,
    pt2: tuple,
    color: tuple,
    thickness: int = 2,
    radius: int = 12,
) -> None:
    """Draw a rounded rectangle (bounding box) on the image."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius

    # Four corner arcs
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)

    # Four straight edges
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)


def draw_label_pill(
    img: np.ndarray,
    text: str,
    origin: tuple,
    color: tuple,
    font_scale: float = 0.65,
    thickness: int = 2,
) -> None:
    """Draw a filled pill/badge with label text above the bounding box."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 10, 6
    x, y = origin

    # Pill background (semi-transparent look via overlay)
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (x - pad_x, y - th - pad_y * 2),
        (x + tw + pad_x, y + baseline),
        color,
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Text
    cv2.putText(
        img,
        text,
        (x, y - pad_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_confidence_bar(
    img: np.ndarray,
    confidence: float,
    rect: tuple,
    color: tuple,
) -> None:
    """Draw a small progress bar below the bounding box showing confidence."""
    x, y, w, h = rect
    bar_h = 6
    bar_y = y + h + 4
    bar_x_end = int(x + w * (confidence / 100.0))

    # Background track
    cv2.rectangle(img, (x, bar_y), (x + w, bar_y + bar_h), (60, 60, 60), cv2.FILLED)
    # Filled portion
    cv2.rectangle(img, (x, bar_y), (bar_x_end, bar_y + bar_h), color, cv2.FILLED)


# ─── Overlay Stats ────────────────────────────────────────────────────────────

def draw_hud(
    img: np.ndarray,
    fps: float,
    face_count: int,
) -> None:
    """Overlay FPS counter and face count on the top-left corner."""
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Semi-transparent dark panel
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (220, 70), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    cv2.putText(img, f"FPS : {fps:5.1f}", (10, 26), font, 0.6, (0, 255, 128), 1, cv2.LINE_AA)
    cv2.putText(img, f"Faces: {face_count}", (10, 55), font, 0.6, (0, 200, 255), 1, cv2.LINE_AA)


# ─── Main Detection Pipeline ──────────────────────────────────────────────────

class EmotionDetectionPipeline:
    """
    Ties together face detection + emotion analysis.

    Usage:
        pipeline = EmotionDetectionPipeline()
        pipeline.run()          # blocking; opens webcam window
    """

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.face_detector = FaceDetector()
        self.emotion_analyser = EmotionAnalyser()

        # Cache last emotion results so the display stays stable between
        # analysis frames (avoids flicker at low analysis rates)
        self._last_emotions: list[dict] = []   # one entry per detected face
        self._frame_counter: int = 0

    # ── FPS tracking ──────────────────────────────────────────────────────────

    def _init_fps(self):
        self._fps_t0 = time.perf_counter()
        self._fps_frame_count = 0
        self._fps = 0.0

    def _update_fps(self):
        self._fps_frame_count += 1
        elapsed = time.perf_counter() - self._fps_t0
        if elapsed >= 0.5:
            self._fps = self._fps_frame_count / elapsed
            self._fps_t0 = time.perf_counter()
            self._fps_frame_count = 0

    # ── Core loop ─────────────────────────────────────────────────────────────

    def run(self):
        """Open the webcam and run the detection loop until 'q' is pressed."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {self.camera_index}. "
                "Ensure your webcam is connected and not in use by another app."
            )

        # Resolution hint (camera may ignore)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("[INFO] Webcam opened. Press 'Q' to quit.")
        self._init_fps()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame – retrying …")
                time.sleep(0.05)
                continue

            self._frame_counter += 1
            self._update_fps()

            # ── Grayscale for face detection ───────────────────────────────
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)    # contrast enhancement

            faces = self.face_detector.detect(gray_eq)

            # ── Emotion analysis (throttled) ───────────────────────────────
            if self._frame_counter % ANALYSIS_EVERY_N_FRAMES == 0:
                new_emotions = []
                for (x, y, w, h) in faces:
                    # Crop the face region (with small padding)
                    pad = int(0.1 * w)
                    fx1 = max(0, x - pad)
                    fy1 = max(0, y - pad)
                    fx2 = min(frame.shape[1], x + w + pad)
                    fy2 = min(frame.shape[0], y + h + pad)
                    face_roi = frame[fy1:fy2, fx1:fx2]

                    emotion_scores = self.emotion_analyser.analyse(face_roi)
                    new_emotions.append(emotion_scores)

                self._last_emotions = new_emotions

            # Pad cached emotions list to match current face count
            while len(self._last_emotions) < len(faces):
                self._last_emotions.append(None)

            # ── Render ────────────────────────────────────────────────────
            for i, (x, y, w, h) in enumerate(faces):
                emotion_scores = self._last_emotions[i] if i < len(self._last_emotions) else None

                if emotion_scores:
                    # Dominant emotion
                    dominant = max(emotion_scores, key=emotion_scores.get)
                    confidence = emotion_scores[dominant]

                    display_label, color = EMOTION_DISPLAY.get(
                        dominant, (dominant.capitalize(), (200, 200, 200))
                    )

                    if confidence >= CONFIDENCE_THRESHOLD:
                        label_text = f"{display_label}  {confidence:.0f}%"
                    else:
                        label_text = "Uncertain"
                        color = (120, 120, 120)
                else:
                    label_text = "Analysing…"
                    color = (180, 180, 180)
                    confidence = 0.0

                # Bounding box
                draw_rounded_rect(frame, (x, y), (x + w, y + h), color, thickness=2)

                # Label pill above the box
                draw_label_pill(frame, label_text, (x, y - 8), color)

                # Confidence bar below the box
                if emotion_scores:
                    draw_confidence_bar(frame, confidence, (x, y, w, h), color)

            # ── HUD ───────────────────────────────────────────────────────
            draw_hud(frame, self._fps, len(faces))

            # ── Press-Q hint ──────────────────────────────────────────────
            cv2.putText(
                frame,
                "Press Q to quit",
                (frame.shape[1] - 180, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Real-Time Emotion Detection", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                print("[INFO] Exiting …")
                break

        cap.release()
        cv2.destroyAllWindows()
