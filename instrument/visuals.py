"""Visual overlay — draws skeleton, parameter meters, and effects on the camera feed."""

import cv2
import numpy as np
import mediapipe as mp


# Color scheme (BGR)
COLORS = {
    "bg": (20, 20, 20),
    "skeleton": (0, 255, 200),       # Cyan
    "left_hand": (255, 100, 50),     # Orange
    "right_hand": (50, 100, 255),    # Blue
    "meter_bg": (40, 40, 40),
    "meter_fill": (0, 255, 200),
    "text": (220, 220, 220),
    "muted": (0, 0, 200),
    "active": (0, 255, 100),
    "trail": (0, 200, 180),
}


class VisualOverlay:
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands

        # Hand position trail (last N positions)
        self.trail_length = 20
        self.left_trail = []
        self.right_trail = []

    def draw(self, frame: np.ndarray, tracked: dict, musical: dict) -> np.ndarray:
        """Draw overlays on the frame and return it."""
        overlay = frame.copy()

        # Draw pose skeleton
        if tracked.get("pose_results") and tracked["pose_results"].pose_landmarks:
            self.mp_drawing.draw_landmarks(
                overlay,
                tracked["pose_results"].pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=COLORS["skeleton"], thickness=2, circle_radius=3
                ),
                connection_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=COLORS["skeleton"], thickness=2
                ),
            )

        h, w = frame.shape[:2]

        if tracked.get("detected"):
            # Update and draw hand trails
            lx = int(tracked["left_hand_x"] * w)
            ly = int((1 - tracked["left_hand_y"]) * h)
            rx = int(tracked["right_hand_x"] * w)
            ry = int((1 - tracked["right_hand_y"]) * h)

            self.left_trail.append((lx, ly))
            self.right_trail.append((rx, ry))
            if len(self.left_trail) > self.trail_length:
                self.left_trail.pop(0)
            if len(self.right_trail) > self.trail_length:
                self.right_trail.pop(0)

            # Draw trails with fading opacity
            for i, (trail, color) in enumerate([
                (self.left_trail, COLORS["left_hand"]),
                (self.right_trail, COLORS["right_hand"]),
            ]):
                for j in range(1, len(trail)):
                    alpha = j / len(trail)
                    thickness = max(1, int(alpha * 4))
                    c = tuple(int(v * alpha) for v in color)
                    cv2.line(overlay, trail[j - 1], trail[j], c, thickness)

            # Draw hand circles
            cv2.circle(overlay, (lx, ly), 12, COLORS["left_hand"], -1)
            cv2.circle(overlay, (rx, ry), 12, COLORS["right_hand"], -1)

        # Draw parameter meters on the right side
        self._draw_meters(overlay, musical, w, h)

        # Draw status
        self._draw_status(overlay, tracked, musical, w, h)

        # Blend overlay with original (semi-transparent)
        alpha = 0.85
        result = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        return result

    def _draw_meters(self, frame: np.ndarray, musical: dict, w: int, h: int):
        """Draw parameter value meters on the right edge."""
        meters = [
            ("PITCH", musical.get("pitch", 60), 24, 96),
            ("AMP", musical.get("amplitude", 0), 0, 1),
            ("FILTER", musical.get("filter_cutoff", 2000), 200, 8000),
            ("REVERB", musical.get("reverb_mix", 0.3), 0, 0.8),
        ]

        meter_x = w - 140
        meter_w = 100
        meter_h = 20
        padding = 35

        for i, (label, value, min_v, max_v) in enumerate(meters):
            y = 40 + i * padding

            # Normalize value to 0-1
            norm = np.clip((value - min_v) / (max_v - min_v), 0, 1)

            # Background
            cv2.rectangle(frame, (meter_x, y), (meter_x + meter_w, y + meter_h), COLORS["meter_bg"], -1)
            # Fill
            fill_w = int(norm * meter_w)
            cv2.rectangle(frame, (meter_x, y), (meter_x + fill_w, y + meter_h), COLORS["meter_fill"], -1)
            # Border
            cv2.rectangle(frame, (meter_x, y), (meter_x + meter_w, y + meter_h), COLORS["text"], 1)
            # Label
            cv2.putText(frame, label, (meter_x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["text"], 1)

    def _draw_status(self, frame: np.ndarray, tracked: dict, musical: dict, w: int, h: int):
        """Draw status indicators."""
        # Title
        cv2.putText(frame, "AI CAMERA INSTRUMENT", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["text"], 2)

        # Detection status
        if tracked.get("detected"):
            status = "TRACKING"
            color = COLORS["active"]
        else:
            status = "NO BODY DETECTED"
            color = COLORS["muted"]

        cv2.putText(frame, status, (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Mute/active indicator
        if musical.get("mute"):
            cv2.putText(frame, "MUTED (hands together to unmute)", (20, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["muted"], 1)
        elif musical.get("swell"):
            cv2.putText(frame, ">>> SWELL <<<", (20, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["active"], 2)

        # Controls hint
        cv2.putText(frame, "Q: quit | R: reset | M: mapping", (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
