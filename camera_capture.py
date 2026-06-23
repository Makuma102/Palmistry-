"""
camera_capture.py
Standalone OpenCV window: live webcam feed, SPACE captures the current frame,
ESC cancels. Designed to be launched as its own process from the Streamlit
app (Streamlit's script reruns make an in-process cv2.VideoCapture loop
awkward, so we isolate it here and hand the result back over the filesystem).

Usage:
    python camera_capture.py --out captured.png --cam 0

On success: writes the captured frame to --out and prints "CAPTURED" to stdout.
On cancel:  prints "CANCELLED" to stdout and writes nothing.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np


def draw_overlay_text(frame, text, y, scale=0.62, color=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_guide_oval(frame):
    h, w = frame.shape[:2]
    center = (w // 2, h // 2)
    axes = (int(w * 0.22), int(h * 0.34))
    cv2.ellipse(frame, center, axes, 0, 0, 360, (210, 190, 140), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Path to write the captured frame (PNG/JPG)")
    ap.add_argument("--cam", type=int, default=0, help="Camera index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--mirror", action="store_true", default=True, help="Mirror preview (selfie-style)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("CAMERA_ERROR", file=sys.stderr)
        sys.exit(2)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window_name = "Palm Capture - SPACE to take photo, ESC to cancel"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    flash_until = 0.0
    result = "CANCELLED"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("READ_ERROR", file=sys.stderr)
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            display = frame.copy()
            draw_guide_oval(display)
            draw_overlay_text(display, "Dat long ban tay vao khung oval", 36)
            draw_overlay_text(display, "SPACE: chup anh   |   ESC: huy", display.shape[0] - 24)

            if time.time() < flash_until:
                white = np.full_like(display, 255)
                display = cv2.addWeighted(display, 0.3, white, 0.7, 0)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                result = "CANCELLED"
                break
            if key == 32:  # SPACE
                # Save the clean (non-overlaid) mirrored frame, convert BGR->RGB on save side.
                cv2.imwrite(args.out, frame)
                flash_until = time.time() + 0.12
                cv2.imshow(window_name, display)
                cv2.waitKey(120)
                result = "CAPTURED"
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(result)
    sys.exit(0 if result == "CAPTURED" else 1)


if __name__ == "__main__":
    main()
