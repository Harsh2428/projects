"""
main.py
========
Entry point – launches the GUI or falls back to the headless OpenCV window.

Usage:
    python main.py            # Tkinter GUI (recommended)
    python main.py --headless # Plain OpenCV window (no GUI)
    python main.py --cam 1    # Use camera index 1
"""

import argparse
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Emotion Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Tkinter GUI (plain OpenCV window)",
    )
    parser.add_argument(
        "--cam",
        type=int,
        default=0,
        metavar="INDEX",
        help="Camera device index (default: 0)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.headless:
        # ── Headless / OpenCV-only mode ────────────────────────────────────
        from emotion_detector import EmotionDetectionPipeline
        print("=" * 50)
        print("  Real-Time Emotion Detector  (headless mode)")
        print("=" * 50)
        print("  Press  Q  or  ESC  to quit.\n")
        pipeline = EmotionDetectionPipeline(camera_index=args.cam)
        pipeline.run()
    else:
        # ── GUI mode ───────────────────────────────────────────────────────
        try:
            import tkinter as tk
        except ImportError:
            print(
                "[ERROR] Tkinter is not available on this Python installation.\n"
                "        Run with --headless flag to use the OpenCV window instead.\n"
                "        Example:  python main.py --headless"
            )
            sys.exit(1)

        from gui_app import main as gui_main
        print("=" * 50)
        print("  Real-Time Emotion Detector  (GUI mode)")
        print("=" * 50)
        gui_main()


if __name__ == "__main__":
    main()
