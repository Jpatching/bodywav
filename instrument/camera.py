"""Camera capture module — grabs frames from webcam or external camera."""

import cv2
import numpy as np


class Camera:
    def __init__(self, device_id: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(device_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {device_id}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> tuple[bool, np.ndarray]:
        """Read a single frame. Returns (success, frame)."""
        return self.cap.read()

    def release(self):
        """Release the camera."""
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
