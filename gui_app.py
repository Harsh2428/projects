"""
gui_app.py
===========
Tkinter-based GUI wrapper for the real-time emotion detection system.

Layout:
┌───────────────────────────────────────────────────┐
│  🎭 Real-Time Emotion Detector         [●] [Start] │  ← Header
├─────────────────────────────────────┬─────────────┤
│                                     │  Emotion Bar│  ← Sidebar
│        Live Video Feed              │  Chart      │
│                                     │             │
│                                     │  Stats      │
└─────────────────────────────────────┴─────────────┘
│  Status bar                                        │
└────────────────────────────────────────────────────┘
"""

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


# ─── Theme / Palette ──────────────────────────────────────────────────────────

COLORS = {
    "bg":           "#0F1117",   # near-black background
    "surface":      "#1A1D27",   # card/panel background
    "surface2":     "#232635",   # slightly lighter panel
    "accent":       "#6C63FF",   # purple accent
    "accent2":      "#00D4AA",   # teal accent
    "text":         "#E8EAF6",   # primary text
    "text_dim":     "#7B7E9E",   # secondary text
    "border":       "#2E3150",   # subtle borders
    "green":        "#00C896",
    "red":          "#FF5370",
    "yellow":       "#FFD740",
    "bar_bg":       "#2A2D3E",
}

# Tkinter-compatible bar colours per emotion
EMOTION_BAR_COLORS = {
    "angry":    "#FF5370",
    "disgust":  "#4CAF50",
    "fear":     "#CE93D8",
    "happy":    "#FFD740",
    "sad":      "#42A5F5",
    "surprise": "#26C6DA",
    "neutral":  "#90A4AE",
}

EMOTIONS_ORDER = ["happy", "neutral", "surprise", "sad", "angry", "fear", "disgust"]


# ─── GUI Application ──────────────────────────────────────────────────────────

class EmotionApp:
    """Main Tkinter application window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Real-Time Emotion Detector")
        self.root.configure(bg=COLORS["bg"])
        self.root.minsize(1100, 680)

        # State
        self._running = False
        self._cap = None
        self._frame_counter = 0
        self._fps = 0.0
        self._fps_t0 = 0.0
        self._fps_n = 0
        self._thread = None
        self._last_emotions_cache: list[dict] = []

        # Models (lazy-loaded on first start)
        self._face_detector: FaceDetector | None = None
        self._analyser: EmotionAnalyser | None = None

        # Per-emotion smoothed confidence (for sidebar bars)
        self._smoothed: dict[str, float] = {e: 0.0 for e in EMOTIONS_ORDER}

        # Camera probe: maps display-label → integer device index
        self._cam_label_to_index: dict[str, int] = {}
        self._probe_cameras()

        self._build_ui()
        self._apply_styles()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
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

        # Status indicator (coloured circle label)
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

        # Camera selector  ───────────────────────────────────────────────────
        tk.Label(
            header, text="📷  Camera:",
            bg=COLORS["surface"], fg=COLORS["text_dim"],
            font=("Segoe UI", 10),
        ).pack(side="right", padx=(0, 4))

        labels = list(self._cam_label_to_index.keys())
        default_label = labels[0] if labels else "No camera found"
        self._cam_var = tk.StringVar(value=default_label)

        self._cam_combo = ttk.Combobox(
            header,
            textvariable=self._cam_var,
            values=labels,
            width=26,          # wide enough to show the full label
            state="readonly",
        )
        self._cam_combo.pack(side="right", pady=10, padx=(0, 6))

        # Disable Start if no cameras were found
        if not labels:
            self._btn_toggle.config(state="disabled")

        # Separator line
        tk.Frame(self.root, bg=COLORS["border"], height=2).pack(fill="x")

        # ── Body ──────────────────────────────────────────────────────────────
        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=10)

        # Left: video feed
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

        # Right: sidebar
        sidebar = tk.Frame(body, bg=COLORS["surface"], width=260)
        sidebar.pack(side="right", fill="y", padx=(10, 0))
        sidebar.pack_propagate(False)

        # ── Sidebar: Dominant Emotion ──────────────────────────────────────
        tk.Label(
            sidebar, text="DOMINANT EMOTION",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"], fg=COLORS["text_dim"],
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

        # ── Sidebar: Emotion Bars ──────────────────────────────────────────
        tk.Label(
            sidebar, text="EMOTION PROBABILITIES",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"], fg=COLORS["text_dim"],
        ).pack(anchor="w", padx=14, pady=(12, 4))

        self._bar_frames: dict[str, tk.Frame] = {}
        self._bar_fill: dict[str, tk.Frame] = {}
        self._bar_pct_label: dict[str, tk.Label] = {}

        for emo in EMOTIONS_ORDER:
            row = tk.Frame(sidebar, bg=COLORS["surface"])
            row.pack(fill="x", padx=14, pady=3)

            # Emotion name
            tk.Label(
                row,
                text=emo.capitalize(),
                font=("Segoe UI", 9),
                bg=COLORS["surface"],
                fg=COLORS["text"],
                width=9,
                anchor="w",
            ).pack(side="left")

            # Bar track
            track = tk.Frame(row, bg=COLORS["bar_bg"], height=12)
            track.pack(side="left", fill="x", expand=True, padx=(4, 6))
            track.pack_propagate(False)

            fill = tk.Frame(track, bg=EMOTION_BAR_COLORS[emo], height=12, width=0)
            fill.place(x=0, y=0, relheight=1.0)
            self._bar_fill[emo] = fill
            self._bar_frames[emo] = track

            # Percentage label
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

        # ── Sidebar: Stats ─────────────────────────────────────────────────
        tk.Label(
            sidebar, text="STATS",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"], fg=COLORS["text_dim"],
        ).pack(anchor="w", padx=14, pady=(0, 6))

        stats_grid = tk.Frame(sidebar, bg=COLORS["surface"])
        stats_grid.pack(fill="x", padx=14)

        def stat_row(parent, label_text):
            f = tk.Frame(parent, bg=COLORS["surface"])
            f.pack(fill="x", pady=2)
            tk.Label(f, text=label_text, font=("Segoe UI", 9),
                     bg=COLORS["surface"], fg=COLORS["text_dim"],
                     width=10, anchor="w").pack(side="left")
            val = tk.Label(f, text="—", font=("Segoe UI", 9, "bold"),
                           bg=COLORS["surface"], fg=COLORS["accent2"])
            val.pack(side="right")
            return val

        self._stat_fps = stat_row(stats_grid, "FPS")
        self._stat_faces = stat_row(stats_grid, "Faces")
        self._stat_frames = stat_row(stats_grid, "Frames")

        # ── Status bar ────────────────────────────────────────────────────────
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

    # ── Styling ───────────────────────────────────────────────────────────────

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

    # ── Camera probe ──────────────────────────────────────────────────────────

    def _probe_cameras(self):
        """
        Try opening camera indices 0, 1, 2 and build a human-readable
        label → index mapping for the ones that actually work.

        Labels:
            Index 0  →  "Camera 0 — Default"
            Index 1  →  "Camera 1 — Built-in / Webcam"
            Index 2  →  "Camera 2 — External / USB"
        """
        friendly_names = {
            0: "Camera 0  —  Default",
            1: "Camera 1  —  Built-in / Webcam",
            2: "Camera 2  —  External / USB",
        }
        for idx in range(3):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)   # CAP_DSHOW is faster on Windows
            if cap.isOpened():
                self._cam_label_to_index[friendly_names[idx]] = idx
                cap.release()

        if not self._cam_label_to_index:
            # Absolute fallback – just expose index 0
            self._cam_label_to_index["Camera 0  —  Default"] = 0

    # ── Camera toggle ─────────────────────────────────────────────────────────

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

        # Load models (first run triggers DeepFace model download)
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

        self._cam_combo.config(state="disabled")   # lock selector while live
        self._btn_toggle.config(text="  ■  Stop  ", bg=COLORS["red"])
        self._status_dot.config(fg=COLORS["green"])
        self._status_label.config(text=f"Camera running — {selected_label} …")

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _stop_camera(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._cam_combo.config(state="readonly")   # unlock selector
        self._btn_toggle.config(text="  ▶  Start  ", bg=COLORS["accent"])
        self._status_dot.config(fg=COLORS["red"])
        self._status_label.config(text="Camera stopped.")
        self._video_label.config(
            image="",
            text="Camera feed will appear here\nafter you press  ▶ Start",
        )
        self._video_label.imgtk = None

    # ── Capture / Processing loop (background thread) ─────────────────────────

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            self._frame_counter += 1

            # FPS
            self._fps_n += 1
            elapsed = time.perf_counter() - self._fps_t0
            if elapsed >= 0.5:
                self._fps = self._fps_n / elapsed
                self._fps_t0 = time.perf_counter()
                self._fps_n = 0

            # Grayscale + equalise
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)

            faces = self._face_detector.detect(gray_eq)

            # Throttled emotion analysis
            if self._frame_counter % ANALYSIS_EVERY_N_FRAMES == 0:
                new_cache = []
                for (x, y, w, h) in faces:
                    pad = int(0.1 * w)
                    fx1, fy1 = max(0, x - pad), max(0, y - pad)
                    fx2 = min(frame.shape[1], x + w + pad)
                    fy2 = min(frame.shape[0], y + h + pad)
                    roi = frame[fy1:fy2, fx1:fx2]
                    scores = self._analyser.analyse(roi)
                    new_cache.append(scores)
                self._last_emotions_cache = new_cache

            while len(self._last_emotions_cache) < len(faces):
                self._last_emotions_cache.append(None)

            # Render on frame
            for i, (x, y, w, h) in enumerate(faces):
                scores = self._last_emotions_cache[i] if i < len(self._last_emotions_cache) else None
                if scores:
                    dominant = max(scores, key=scores.get)
                    conf = scores[dominant]
                    display_label, color = EMOTION_DISPLAY.get(dominant, (dominant.capitalize(), (200, 200, 200)))
                    label_text = f"{display_label}  {conf:.0f}%" if conf >= CONFIDENCE_THRESHOLD else "Uncertain"
                    color_use = color if conf >= CONFIDENCE_THRESHOLD else (120, 120, 120)
                else:
                    label_text, color_use, conf = "Analysing…", (180, 180, 180), 0.0

                draw_rounded_rect(frame, (x, y), (x + w, y + h), color_use, 2)
                draw_label_pill(frame, label_text, (x, y - 8), color_use)
                if scores:
                    draw_confidence_bar(frame, conf, (x, y, w, h), color_use)

            # Sidebar update (schedule on main thread)
            best_scores = self._last_emotions_cache[0] if self._last_emotions_cache else None
            self.root.after(0, self._update_sidebar, best_scores, len(faces))

            # Convert BGR → RGB → PhotoImage and push to label
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)

            # Fit to label size
            lw = self._video_label.winfo_width() or 800
            lh = self._video_label.winfo_height() or 600
            img.thumbnail((lw, lh), Image.LANCZOS)

            photo = ImageTk.PhotoImage(image=img)
            self.root.after(0, self._update_video_label, photo)

        # Thread done
        self.root.after(0, lambda: self._status_label.config(text="Camera stopped."))

    # ── Scheduled UI updates (main thread) ───────────────────────────────────

    def _update_video_label(self, photo):
        self._video_label.config(image=photo, text="")
        self._video_label.imgtk = photo

    def _update_sidebar(self, scores: dict | None, face_count: int):
        # Stats
        self._stat_fps.config(text=f"{self._fps:.1f}")
        self._stat_faces.config(text=str(face_count))
        self._stat_frames.config(text=str(self._frame_counter))

        if scores:
            dominant = max(scores, key=scores.get)
            conf = scores[dominant]
            display_label, _ = EMOTION_DISPLAY.get(dominant, (dominant.capitalize(), None))
            self._dominant_label.config(
                text=display_label,
                fg=EMOTION_BAR_COLORS.get(dominant, COLORS["text"]),
            )
            self._confidence_label.config(text=f"Confidence: {conf:.1f}%")

            # Smooth bars with exponential moving average
            alpha = 0.3
            for emo in EMOTIONS_ORDER:
                raw = scores.get(emo, 0.0)
                self._smoothed[emo] = alpha * raw + (1 - alpha) * self._smoothed[emo]
                pct = self._smoothed[emo]

                track = self._bar_frames[emo]
                track_w = track.winfo_width()
                if track_w > 1:
                    fill_w = max(1, int(track_w * pct / 100.0))
                    self._bar_fill[emo].place(x=0, y=0, width=fill_w, relheight=1.0)
                self._bar_pct_label[emo].config(text=f"{pct:.0f}%")
        else:
            self._dominant_label.config(text="—", fg=COLORS["text"])
            self._confidence_label.config(text="Confidence: —")

    # ── Window close ──────────────────────────────────────────────────────────

    def on_close(self):
        self._running = False
        if self._cap:
            self._cap.release()
        self.root.destroy()


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app = EmotionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
