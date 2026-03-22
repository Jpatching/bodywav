#!/usr/bin/env python3
"""AI Camera Instrument — Main entry point.

Your body is the instrument. Move to make music.

Controls:
    Q       - Quit
    R       - Reset synth
    M       - Cycle through mapping presets (TODO)
    SPACE   - Toggle audio on/off

Usage:
    python run.py              # Run with defaults (webcam 0)
    python run.py --camera 1   # Use camera device 1
    python run.py --no-audio   # Visual tracking only, no sound
    python run.py --config configs/default.yaml
"""

import argparse
import sys
import time

import cv2

from instrument.camera import Camera
from instrument.tracker import BodyTracker
from instrument.mapper import ParameterMapper
from instrument.visuals import VisualOverlay


def parse_args():
    parser = argparse.ArgumentParser(description="AI Camera Instrument")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--no-audio", action="store_true", help="Run without audio (visual tracking only)")
    parser.add_argument("--width", type=int, default=1280, help="Camera width")
    parser.add_argument("--height", type=int, default=720, help="Camera height")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 50)
    print("  AI CAMERA INSTRUMENT — jpatchedit")
    print("=" * 50)
    print(f"  Camera: device {args.camera}")
    print(f"  Config: {args.config}")
    print(f"  Audio:  {'OFF' if args.no_audio else 'ON'}")
    print("=" * 50)
    print()

    # Initialize components
    print("[1/4] Starting camera...")
    camera = Camera(device_id=args.camera, width=args.width, height=args.height)

    print("[2/4] Loading body tracker...")
    tracker = BodyTracker()

    print("[3/4] Loading parameter mapper...")
    mapper = ParameterMapper(config_path=args.config)

    synth = None
    if not args.no_audio:
        print("[4/4] Starting audio engine...")
        try:
            from instrument.synth import SynthEngine
            synth = SynthEngine(mapper.synth_config)
            synth.start()
            print("  Audio engine running!")
        except Exception as e:
            print(f"  WARNING: Audio failed to start: {e}")
            print("  Running in visual-only mode.")
            synth = None
    else:
        print("[4/4] Audio disabled, visual-only mode.")

    print()
    print("Ready! Move your body to make music.")
    print("Press Q to quit.")
    print()

    visuals = VisualOverlay()
    audio_enabled = synth is not None

    # FPS tracking
    fps_time = time.time()
    fps_count = 0
    fps_display = 0

    try:
        while True:
            # 1. Capture frame
            success, frame = camera.read()
            if not success:
                print("Camera read failed!")
                break

            # Flip horizontally for mirror effect (more intuitive)
            frame = cv2.flip(frame, 1)

            # 2. Track body
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tracked = tracker.process(rgb)

            # 3. Map to musical parameters
            musical = mapper.map(tracked)

            # 4. Update synth
            if audio_enabled:
                synth.update(musical)

            # 5. Draw visuals
            display = visuals.draw(frame, tracked, musical)

            # FPS counter
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps_display = fps_count
                fps_count = 0
                fps_time = time.time()
            cv2.putText(display, f"{fps_display} FPS", (display.shape[1] - 100, display.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

            # Show
            cv2.imshow("AI Camera Instrument", display)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                print("Reset!")
                visuals = VisualOverlay()
            elif key == ord(" "):
                if synth:
                    audio_enabled = not audio_enabled
                    state = "ON" if audio_enabled else "OFF"
                    print(f"Audio: {state}")

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        camera.release()
        tracker.release()
        if synth:
            synth.shutdown()
        cv2.destroyAllWindows()

    print("Done.")


if __name__ == "__main__":
    main()
