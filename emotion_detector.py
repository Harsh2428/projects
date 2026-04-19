import cv2
import numpy as np
import os
import time
from deepface import DeepFace

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

EMOTION_DISPLAY = {
    "angry": ("Angry", (0, 60, 220)),
    "disgust": ("Disgust", (0, 150, 50)),
    "fear": ("Fear", (150, 0, 200)),
    "happy": ("Happy", (0, 200, 255)),
    "sad": ("Sad", (220, 80, 0)),
    "surprise": ("Surprise", (0, 200, 200)),
    "neutral": ("Neutral", (180, 180, 180)),
}

HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

CONFIDENCE_THRESHOLD = 30.0
ANALYSIS_EVERY_N_FRAMES = 10


class FaceDetector:
    def __init__(self):
        if not os.path.exists(HAAR_CASCADE_PATH):
            raise FileNotFoundError(
                f"Haar Cascade file not found: {HAAR_CASCADE_PATH}\n"
                "Reinstall opencv-python."
            )
        self.cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        # CLAHE gives better local contrast than global equalizeHist
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def preprocess(self, gray: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement before detection."""
        return self._clahe.apply(gray)

    def detect(self, frame_gray: np.ndarray) -> list[tuple]:
        """Detect faces; scaleFactor 1.05 and minNeighbors 6 reduce false positives."""
        faces = self.cascade.detectMultiScale(
            frame_gray,
            scaleFactor=1.05,   # was 1.1 — finer pyramid = more accurate
            minNeighbors=6,     # was 5 — stricter = fewer false positives
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        largest = max(faces, key=lambda f: f[2] * f[3])
        return [largest]


class EmotionAnalyser:
    """
    Wraps DeepFace emotion analysis with temporal averaging.

    Accuracy improvements vs. the naive single-frame approach:
      • align=True  — corrects head tilt before the CNN sees the face
      • history_len — averages scores across recent frames to suppress
                      per-frame noise and reduce flickering misclassifications
    """

    def __init__(self, history_len: int = 5):
        self._history: list[dict] = []
        self._history_len = history_len

    def analyse(self, face_roi_bgr: np.ndarray) -> dict | None:
        try:
            result = DeepFace.analyze(
                face_roi_bgr,
                actions=["emotion"],
                enforce_detection=False,
                align=True,         # face alignment improves CNN accuracy
                silent=True,
            )
            if isinstance(result, list):
                result = result[0]
            scores = result.get("emotion", None)
        except Exception:
            scores = None

        if scores:
            self._history.append(scores)
            if len(self._history) > self._history_len:
                self._history.pop(0)

        if not self._history:
            return None

        # Weighted average: more recent frames contribute more
        weights = list(range(1, len(self._history) + 1))  # [1, 2, 3, …]
        total_w = sum(weights)
        averaged: dict[str, float] = {}
        for emo in EMOTIONS:
            averaged[emo] = (
                sum(w * h.get(emo, 0.0) for w, h in zip(weights, self._history))
                / total_w
            )
        return averaged


def draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple,
    pt2: tuple,
    color: tuple,
    thickness: int = 2,
    radius: int = 12,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius

    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)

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
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 10, 6
    x, y = origin

    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (x - pad_x, y - th - pad_y * 2),
        (x + tw + pad_x, y + baseline),
        color,
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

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
    x, y, w, h = rect
    bar_h = 6
    bar_y = y + h + 4
    bar_x_end = int(x + w * (confidence / 100.0))

    cv2.rectangle(img, (x, bar_y), (x + w, bar_y + bar_h), (60, 60, 60), cv2.FILLED)
    cv2.rectangle(img, (x, bar_y), (bar_x_end, bar_y + bar_h), color, cv2.FILLED)


def draw_hud(
    img: np.ndarray,
    fps: float,
    face_count: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (220, 70), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    cv2.putText(img, f"FPS : {fps:5.1f}", (10, 26), font, 0.6, (0, 255, 128), 1, cv2.LINE_AA)
    cv2.putText(img, f"Faces: {face_count}", (10, 55), font, 0.6, (0, 200, 255), 1, cv2.LINE_AA)


class EmotionDetectionPipeline:
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.face_detector = FaceDetector()
        self.emotion_analyser = EmotionAnalyser()
        self._last_emotions: list[dict] = []
        self._frame_counter: int = 0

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

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {self.camera_index}. "
                "Ensure your webcam is connected and not in use by another app."
            )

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

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_clahe = self.face_detector.preprocess(gray)  # CLAHE enhancement

            faces = self.face_detector.detect(gray_clahe)

            if self._frame_counter % ANALYSIS_EVERY_N_FRAMES == 0:
                new_emotions = []
                for (x, y, w, h) in faces:
                    pad = int(0.25 * w)  # was 0.1 — more context improves accuracy
                    fx1 = max(0, x - pad)
                    fy1 = max(0, y - pad)
                    fx2 = min(frame.shape[1], x + w + pad)
                    fy2 = min(frame.shape[0], y + h + pad)
                    face_roi = frame[fy1:fy2, fx1:fx2]

                    emotion_scores = self.emotion_analyser.analyse(face_roi)
                    new_emotions.append(emotion_scores)

                self._last_emotions = new_emotions

            while len(self._last_emotions) < len(faces):
                self._last_emotions.append(None)

            for i, (x, y, w, h) in enumerate(faces):
                emotion_scores = self._last_emotions[i] if i < len(self._last_emotions) else None

                if emotion_scores:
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

                draw_rounded_rect(frame, (x, y), (x + w, y + h), color, thickness=2)
                draw_label_pill(frame, label_text, (x, y - 8), color)

                if emotion_scores:
                    draw_confidence_bar(frame, confidence, (x, y, w, h), color)

            draw_hud(frame, self._fps, len(faces))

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

            if cv2.waitKey(5000) & 0xFF in (ord("q"), ord("Q"), 27):
                print("[INFO] Exiting …")
                break

        cap.release()
        cv2.destroyAllWindows()