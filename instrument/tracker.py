"""Body and hand tracking using MediaPipe — extracts pose landmarks and converts to musical parameters."""

import time
import mediapipe as mp
import numpy as np


class BodyTracker:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Previous frame data for velocity calculation
        self._prev_landmarks = {}
        self._prev_time = time.time()

    def process(self, frame_rgb: np.ndarray) -> dict:
        """Process a frame and return tracked parameters.

        Returns a dict like:
        {
            "left_hand_x": 0.0-1.0,
            "left_hand_y": 0.0-1.0,
            "right_hand_x": 0.0-1.0,
            "right_hand_y": 0.0-1.0,
            "left_hand_velocity": 0.0+,
            "right_hand_velocity": 0.0+,
            "hands_distance": 0.0-1.0+,
            "detected": True/False,
            "pose_results": <raw pose results for drawing>,
            "hand_results": <raw hand results for drawing>,
        }
        """
        now = time.time()
        dt = max(now - self._prev_time, 0.001)
        self._prev_time = now

        pose_results = self.pose.process(frame_rgb)
        hand_results = self.hands.process(frame_rgb)

        params = {
            "detected": False,
            "left_hand_x": 0.5,
            "left_hand_y": 0.5,
            "right_hand_x": 0.5,
            "right_hand_y": 0.5,
            "left_hand_velocity": 0.0,
            "right_hand_velocity": 0.0,
            "hands_distance": 0.5,
            "pose_results": pose_results,
            "hand_results": hand_results,
        }

        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark
            params["detected"] = True

            # Use wrist landmarks as hand positions (more stable than hand tracking for music)
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]

            # Invert Y so that hand up = high value (more intuitive for pitch)
            params["left_hand_x"] = np.clip(left_wrist.x, 0, 1)
            params["left_hand_y"] = np.clip(1.0 - left_wrist.y, 0, 1)
            params["right_hand_x"] = np.clip(right_wrist.x, 0, 1)
            params["right_hand_y"] = np.clip(1.0 - right_wrist.y, 0, 1)

            # Calculate hand distance (normalized by frame)
            dx = left_wrist.x - right_wrist.x
            dy = left_wrist.y - right_wrist.y
            params["hands_distance"] = np.sqrt(dx * dx + dy * dy)

            # Calculate velocities
            for name, (x, y) in [
                ("left_hand", (left_wrist.x, left_wrist.y)),
                ("right_hand", (right_wrist.x, right_wrist.y)),
            ]:
                if name in self._prev_landmarks:
                    px, py = self._prev_landmarks[name]
                    vx = (x - px) / dt
                    vy = (y - py) / dt
                    params[f"{name}_velocity"] = np.sqrt(vx * vx + vy * vy)
                self._prev_landmarks[name] = (x, y)

        return params

    def release(self):
        self.pose.close()
        self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
