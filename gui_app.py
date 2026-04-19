import cv2
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import numpy as np

from emotion_detector import (
    FaceDetector,
    EmotionAnalyser,
    draw_rounded_rect,
    draw_label_pill,
    draw_confidence_bar,
    EMOTION_DISPLAY,
    CONFIDENCE_THRESHOLD,
    ANALYSIS_EVERY_N_FRAMES,
)

COLORS = {
    "bg": "#0F1117",
    "surface": "#1A1D27",
    "surface2": "#232635",
    "accent": "#6C63FF",
    "accent2": "#00D4AA",
    "text": "#E8EAF6",
    "text_dim": "#7B7E9E",
    "border": "#2E3150",
    "green": "#00C896",
    "red": "#FF5370",
    "yellow": "#FFD740",
    "bar_bg": "#2A2D3E",
}

EMOTION_BAR_COLORS = {
    "angry": "#FF5370",
    "disgust": "#4CAF50",
    "fear": "#CE93D8",
    "happy": "#FFD740",
    "sad": "#42A5F5",
    "surprise": "#26C6DA",
    "neutral": "#90A4AE",
}

EMOTIONS_ORDER = ["happy", "neutral", "surprise", "sad", "angry", "fear", "disgust"]


class EmotionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Real-Time Emotion Detector")
        self.root.configure(bg=COLORS["bg"])
        self.root.minsize(1100, 680)

        self._running = False
        self._cap = None
        self._frame_counter = 0
        self._fps = 0.0
        self._fps_t0 = 0.0
        self._fps_n = 0
        self._thread = None
        self._last_emotions_cache: list[dict] = []

        self._face_detector: FaceDetector | None = None
        self._analyser: EmotionAnalyser | None = None

        self._smoothed: dict[str, float] = {e: 0.0 for e in EMOTIONS_ORDER}

        self._cam_label_to_index: dict[str, int] = {}
        self._probe_cameras()

        self._build_ui()
        self._apply_styles()

    def _build_ui(self):
        header = tk.Frame(self.root, bg=COLORS["surface"], height=60)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="🎭  Real-Time Emotion Detector",
            font=("Segoe UI", 16, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["text"],
        ).pack(side="left", padx=20, pady=10)

        self._status_dot = tk.Label(
            header,
            text="⬤",
            font=("Segoe UI", 14),
            bg=COLORS["surface"],
            fg=COLORS["red"],
        )
        self._status_dot.pack(side="right", padx=(0, 10), pady=10)

        self._btn_toggle = tk.Button(
            header,
            text="  ▶  Start  ",
            font=("Segoe UI", 11, "bold"),
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            cursor="hand2",
            bd=0,
            padx=12,
            pady=6,
            command=self._toggle_camera,
        )
        self._btn_toggle.pack(side="right", padx=10, pady=10)

        tk.Label(
            header,
            text="📷  Camera:",
            bg=COLORS["surface"],
            fg=COLORS["text_dim"],
            font=("Segoe UI", 10),
        ).pack(side="right", padx=(0, 4))

        labels = list(self._cam_label_to_index.keys())
        default_label = labels[0] if labels else "No camera found"
        self._cam_var = tk.StringVar(value=default_label)

        self._cam_combo = ttk.Combobox(
            header,
            textvariable=self._cam_var,
            values=labels,
            width=26,
            state="readonly",
        )
        self._cam_combo.pack(side="right", pady=10, padx=(0, 6))

        if not labels:
            self._btn_toggle.config(state="disabled")

        tk.Frame(self.root, bg=COLORS["border"], height=2).pack(fill="x")

        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=10)

        video_frame = tk.Frame(body, bg=COLORS["surface"], bd=0)
        video_frame.pack(side="left", fill="both", expand=True)

        self._video_label = tk.Label(
            video_frame,
            bg=COLORS["surface"],
            text="Camera feed will appear here\nafter you press  ▶ Start",
            font=("Segoe UI", 13),
            fg=COLORS["text_dim"],
        )
        self._video_label.pack(fill="both", expand=True, padx=4, pady=4)

        sidebar = tk.Frame(body, bg=COLORS["surface"], width=260)
        sidebar.pack(side="right", fill="y", padx=(10, 0))
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar,
            text="DOMINANT EMOTION",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["text_dim"],
        ).pack(anchor="w", padx=14, pady=(16, 2))

        self._dominant_label = tk.Label(
            sidebar,
            text="—",
            font=("Segoe UI", 28, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["text"],
        )
        self._dominant_label.pack(anchor="w", padx=14)

        self._confidence_label = tk.Label(
            sidebar,
            text="Confidence: —",
            font=("Segoe UI", 10),
            bg=COLORS["surface"],
            fg=COLORS["text_dim"],
        )
        self._confidence_label.pack(anchor="w", padx=14, pady=(0, 10))

        tk.Frame(sidebar, bg=COLORS["border"], height=1).pack(fill="x", padx=10)

        tk.Label(
            sidebar,
            text="EMOTION PROBABILITIES",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["text_dim"],
        ).pack(anchor="w", padx=14, pady=(12, 4))

        self._bar_frames = {}
        self._bar_fill = {}
        self._bar_pct_label = {}

        for emo in EMOTIONS_ORDER:
            row = tk.Frame(sidebar, bg=COLORS["surface"])
            row.pack(fill="x", padx=14, pady=3)

            tk.Label(
                row,
                text=emo.capitalize(),
                font=("Segoe UI", 9),
                bg=COLORS["surface"],
                fg=COLORS["text"],
                width=9,
                anchor="w",
            ).pack(side="left")

            track = tk.Frame(row, bg=COLORS["bar_bg"], height=12)
            track.pack(side="left", fill="x", expand=True, padx=(4, 6))
            track.pack_propagate(False)

            fill = tk.Frame(track, bg=EMOTION_BAR_COLORS[emo], height=12, width=0)
            fill.place(x=0, y=0, relheight=1.0)

            self._bar_fill[emo] = fill
            self._bar_frames[emo] = track

            pct = tk.Label(
                row,
                text="0%",
                font=("Segoe UI", 8),
                bg=COLORS["surface"],
                fg=COLORS["text_dim"],
                width=4,
                anchor="e",
            )
            pct.pack(side="right")
            self._bar_pct_label[emo] = pct

        tk.Frame(sidebar, bg=COLORS["border"], height=1).pack(fill="x", padx=10, pady=8)

        tk.Label(
            sidebar,
            text="STATS",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["text_dim"],
        ).pack(anchor="w", padx=14, pady=(0, 6))

        stats_grid = tk.Frame(sidebar, bg=COLORS["surface"])
        stats_grid.pack(fill="x", padx=14)

        def stat_row(parent, label_text):
            f = tk.Frame(parent, bg=COLORS["surface"])
            f.pack(fill="x", pady=2)
            tk.Label(
                f,
                text=label_text,
                font=("Segoe UI", 9),
                bg=COLORS["surface"],
                fg=COLORS["text_dim"],
                width=10,
                anchor="w",
            ).pack(side="left")
            val = tk.Label(
                f,
                text="—",
                font=("Segoe UI", 9, "bold"),
                bg=COLORS["surface"],
                fg=COLORS["accent2"],
            )
            val.pack(side="right")
            return val

        self._stat_fps = stat_row(stats_grid, "FPS")
        self._stat_faces = stat_row(stats_grid, "Faces")
        self._stat_frames = stat_row(stats_grid, "Frames")

        status_bar = tk.Frame(self.root, bg=COLORS["surface2"], height=28)
        status_bar.pack(fill="x", side="bottom")
        status_bar.pack_propagate(False)

        self._status_label = tk.Label(
            status_bar,
            text="Ready — press Start to begin.",
            font=("Segoe UI", 9),
            bg=COLORS["surface2"],
            fg=COLORS["text_dim"],
            anchor="w",
        )
        self._status_label.pack(side="left", padx=10)

        tk.Label(
            status_bar,
            text="Model: DeepFace  •  FER2013  •  OpenCV Haar Cascade",
            font=("Segoe UI", 8),
            bg=COLORS["surface2"],
            fg=COLORS["text_dim"],
        ).pack(side="right", padx=10)

    def _apply_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["surface2"],
            background=COLORS["surface2"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["accent"],
            bordercolor=COLORS["border"],
        )

    def _probe_cameras(self):
        friendly_names = {
            0: "Camera 0  —  Default",
            1: "Camera 1  —  Built-in / Webcam",
            2: "Camera 2  —  External / USB",
        }
        for idx in range(3):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                self._cam_label_to_index[friendly_names[idx]] = idx
                cap.release()

        if not self._cam_label_to_index:
            self._cam_label_to_index["Camera 0  —  Default"] = 0

    def _toggle_camera(self):
        if self._running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        selected_label = self._cam_var.get()
        cam_idx = self._cam_label_to_index.get(selected_label, 0)
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            messagebox.showerror(
                "Camera Error",
                f"Cannot open camera index {cam_idx}.\n"
                "Make sure your webcam is connected and not in use.",
            )
            return

        if self._face_detector is None:
            self._status_label.config(text="Loading models …")
            self.root.update_idletasks()
            self._face_detector = FaceDetector()
            self._analyser = EmotionAnalyser()

        self._cap = cap
        self._running = True
        self._frame_counter = 0
        self._fps_t0 = time.perf_counter()
        self._fps_n = 0
        self._last_emotions_cache = []

        self._cam_combo.config(state="disabled")
        self._btn_toggle.config(text="  ■  Stop  ", bg=COLORS["red"])
        self._status_dot.config(fg=COLORS["green"])
        self._status_label.config(text=f"Camera running — {selected_label} …")

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Background capture loop (runs in daemon thread)
    # ------------------------------------------------------------------
    def _capture_loop(self):
        """Grab frames from the webcam and schedule UI updates on the main thread."""
        alpha = 0.25  # smoothing factor for emotion bars

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            self._frame_counter += 1

            # ---- FPS calculation ----
            self._fps_n += 1
            elapsed = time.perf_counter() - self._fps_t0
            if elapsed >= 0.5:
                self._fps = self._fps_n / elapsed
                self._fps_t0 = time.perf_counter()
                self._fps_n = 0

            # ---- Face detection + emotion analysis (every N frames) ----
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_clahe = self._face_detector.preprocess(gray)  # CLAHE enhancement
            faces = self._face_detector.detect(gray_clahe)

            if self._frame_counter % ANALYSIS_EVERY_N_FRAMES == 0:
                new_emotions: list[dict] = []
                for (x, y, w, h) in faces:
                    pad = int(0.25 * w)  # wider crop = more facial context
                    fx1 = max(0, x - pad)
                    fy1 = max(0, y - pad)
                    fx2 = min(frame.shape[1], x + w + pad)
                    fy2 = min(frame.shape[0], y + h + pad)
                    face_roi = frame[fy1:fy2, fx1:fx2]
                    emotion_scores = self._analyser.analyse(face_roi)
                    new_emotions.append(emotion_scores or {})
                self._last_emotions_cache = new_emotions

            # Pad cache length so indexing is always safe
            while len(self._last_emotions_cache) < len(faces):
                self._last_emotions_cache.append({})

            # ---- Draw overlays on frame ----
            for i, (x, y, w, h) in enumerate(faces):
                emotion_scores = (
                    self._last_emotions_cache[i]
                    if i < len(self._last_emotions_cache)
                    else {}
                )

                if emotion_scores:
                    dominant = max(emotion_scores, key=emotion_scores.get)
                    confidence = emotion_scores[dominant]
                    display_label, color = EMOTION_DISPLAY.get(
                        dominant, (dominant.capitalize(), (200, 200, 200))
                    )
                    label_text = (
                        f"{display_label}  {confidence:.0f}%"
                        if confidence >= CONFIDENCE_THRESHOLD
                        else "Uncertain"
                    )
                    if confidence < CONFIDENCE_THRESHOLD:
                        color = (120, 120, 120)
                else:
                    label_text = "Analysing…"
                    color = (180, 180, 180)
                    confidence = 0.0

                draw_rounded_rect(frame, (x, y), (x + w, y + h), color, thickness=2)
                draw_label_pill(frame, label_text, (x, y - 8), color)
                if emotion_scores:
                    draw_confidence_bar(frame, confidence, (x, y, w, h), color)

            # ---- Smooth sidebar bars using the first detected face ----
            if self._last_emotions_cache:
                scores = self._last_emotions_cache[0]
                for emo in EMOTIONS_ORDER:
                    target = scores.get(emo, 0.0)
                    self._smoothed[emo] += alpha * (target - self._smoothed[emo])
            else:
                for emo in EMOTIONS_ORDER:
                    self._smoothed[emo] += alpha * (0.0 - self._smoothed[emo])

            # ---- Convert frame for Tkinter ----
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)

            # Schedule GUI update on main thread (thread-safe)
            self.root.after(
                0,
                self._update_ui,
                img,
                len(faces),
                dict(self._smoothed),
                self._fps,
                self._frame_counter,
            )

            time.sleep(0.001)  # yield CPU slightly

    # ------------------------------------------------------------------
    # GUI update (called on main thread via root.after)
    # ------------------------------------------------------------------
    def _update_ui(
        self,
        img: "Image.Image",
        face_count: int,
        smoothed: dict,
        fps: float,
        frame_no: int,
    ):
        """Update all Tkinter widgets with the latest frame data."""
        if not self._running:
            return

        # ---- Video feed ----
        lw = self._video_label.winfo_width() or 640
        lh = self._video_label.winfo_height() or 480
        if lw > 10 and lh > 10:
            img.thumbnail((lw, lh), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self._video_label.config(image=imgtk, text="")
        self._video_label.imgtk = imgtk  # prevent GC

        # ---- Dominant emotion ----
        dominant_emo = max(smoothed, key=smoothed.get)
        dominant_val = smoothed[dominant_emo]
        display_label, _ = EMOTION_DISPLAY.get(
            dominant_emo, (dominant_emo.capitalize(), (0, 0, 0))
        )
        self._dominant_label.config(
            text=display_label if face_count > 0 else "—"
        )
        self._confidence_label.config(
            text=f"Confidence: {dominant_val:.1f}%" if face_count > 0 else "Confidence: —"
        )

        # ---- Probability bars ----
        for emo in EMOTIONS_ORDER:
            val = smoothed.get(emo, 0.0)
            track = self._bar_frames[emo]
            track_w = track.winfo_width()
            fill_w = max(0, int(track_w * val / 100.0))
            self._bar_fill[emo].place(x=0, y=0, relheight=1.0, width=fill_w)
            self._bar_pct_label[emo].config(text=f"{val:.0f}%")

        # ---- Stats ----
        self._stat_fps.config(text=f"{fps:.1f}")
        self._stat_faces.config(text=str(face_count))
        self._stat_frames.config(text=str(frame_no))

    def _stop_camera(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._cam_combo.config(state="readonly")
        self._btn_toggle.config(text="  ▶  Start  ", bg=COLORS["accent"])
        self._status_dot.config(fg=COLORS["red"])
        self._status_label.config(text="Camera stopped.")
        self._video_label.config(
            image="",
            text="Camera feed will appear here\nafter you press  ▶ Start",
        )
        self._video_label.imgtk = None

    def on_close(self):
        self._running = False
        if self._cap:
            self._cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = EmotionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()