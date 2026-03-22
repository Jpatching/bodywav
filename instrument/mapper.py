"""Maps tracked body parameters to musical parameters using configurable mappings."""

import numpy as np
import yaml


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class ParameterMapper:
    def __init__(self, config_path: str = "configs/default.yaml"):
        self.config = load_config(config_path)
        self.mappings = self.config["mappings"]
        self.gestures = self.config["gestures"]
        self.synth_config = self.config["synth"]

        # Smoothed values (exponential moving average)
        self._smoothed = {}

    def map(self, tracked: dict) -> dict:
        """Map tracked body params to musical params.

        Input: raw tracking data from BodyTracker
        Output: musical parameters ready for the synth engine
        """
        if not tracked.get("detected"):
            return {
                "pitch": 60,
                "amplitude": 0.0,
                "filter_cutoff": 1000,
                "reverb_mix": 0.3,
                "trigger": False,
                "mute": True,
                "swell": False,
            }

        musical = {}

        # Map continuous parameters
        for param_name, mapping in self.mappings.items():
            if param_name == "hand_velocity":
                # Velocity is handled separately as a trigger
                continue

            raw_value = tracked.get(param_name, 0.5)
            target = mapping["target"]
            min_val = mapping["min_value"]
            max_val = mapping["max_value"]
            smoothing = mapping.get("smoothing", 0.3)

            # Linear interpolation from 0-1 range to target range
            mapped = min_val + raw_value * (max_val - min_val)

            # Apply smoothing (exponential moving average)
            if target in self._smoothed:
                mapped = self._smoothed[target] * smoothing + mapped * (1 - smoothing)
            self._smoothed[target] = mapped

            musical[target] = mapped

        # Quantize pitch to scale if configured
        if "pitch" in musical:
            musical["pitch"] = self._quantize_to_scale(
                musical["pitch"],
                self.config["instrument"].get("scale", "chromatic"),
                self.config["instrument"].get("root_note", 48),
            )

        # Handle velocity trigger
        vel_config = self.mappings.get("hand_velocity", {})
        threshold = vel_config.get("threshold", 0.15)
        left_vel = tracked.get("left_hand_velocity", 0)
        right_vel = tracked.get("right_hand_velocity", 0)
        max_vel = max(left_vel, right_vel)
        musical["trigger"] = max_vel > threshold

        # Handle gestures
        hands_dist = tracked.get("hands_distance", 0.5)

        # Mute when hands are close together
        mute_threshold = self.gestures["hands_together"]["distance_threshold"]
        musical["mute"] = hands_dist < mute_threshold

        # Swell when arms are spread wide
        swell_threshold = self.gestures["arms_wide"]["distance_threshold"]
        musical["swell"] = hands_dist > swell_threshold

        return musical

    def _quantize_to_scale(self, midi_note: float, scale: str, root: int) -> int:
        """Snap a MIDI note to the nearest note in the given scale."""
        scales = {
            "chromatic": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            "major": [0, 2, 4, 5, 7, 9, 11],
            "minor": [0, 2, 3, 5, 7, 8, 10],
            "minor_pentatonic": [0, 3, 5, 7, 10],
            "major_pentatonic": [0, 2, 4, 7, 9],
            "blues": [0, 3, 5, 6, 7, 10],
            "dorian": [0, 2, 3, 5, 7, 9, 10],
        }

        intervals = scales.get(scale, scales["chromatic"])
        note = int(round(midi_note))

        # Find nearest note in scale
        best = note
        best_dist = 999
        for octave_offset in range(-1, 2):
            for interval in intervals:
                candidate = root + (octave_offset * 12) + interval
                # Check multiple octaves
                for oct in range(0, 8):
                    n = candidate + (oct * 12) - (root % 12 * 0)
                    # Simpler approach: just check if note degree is in scale
                    pass

        # Simple approach: snap to nearest scale degree
        degree = note % 12
        root_degree = root % 12
        relative = (degree - root_degree) % 12

        # Find closest interval
        closest = min(intervals, key=lambda i: min(abs(relative - i), 12 - abs(relative - i)))
        snapped_degree = (root_degree + closest) % 12
        octave = note // 12
        result = octave * 12 + snapped_degree

        return max(24, min(96, result))  # Clamp to reasonable MIDI range
