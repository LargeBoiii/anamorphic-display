"""Interactive calibration tool for the fisheye head tracker.

Run with the project venv:
    fyp-prototype/bin/python tools/calibrate_camera.py [--config PATH]
    fyp-prototype/bin/python tools/calibrate_camera.py --auto

The raw fisheye frame is shown on the left, with the active image circle
overlaid, and a rectified perspective view + YuNet detections on the right.
Adjust the circle/FOV/yaw until the fisheye circle hugs the circular image and
the face is detected cleanly, then press S to save `camera_calibration.json`.

Controls:
    C          auto-detect active fisheye circle from the current frame
    arrows     move circle centre (SHIFT = faster)
    [ / ]      shrink / grow circle radius
    - / =      decrease / increase FOV
    Q / E      rotate image yaw around the vertical axis
    Z / X      lower / raise camera lens height (world units)
    U / I      lower / raise eye-height prior (world units)
    , / .      decrease / increase physical world-unit length (5 mm)
    N / P      preview previous / next perspective view
    0          re-zero yaw using the currently tracked head direction
    S          save calibration JSON
    ESC        quit
"""

import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyray as pr  # noqa: E402

import tracking  # noqa: E402


def render_panel(frame, calib, engine, preview_view, latest_eye, status):
    """Compose a 1280x720 BGR preview image."""
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    if frame is None:
        cv2.putText(canvas, "waiting for camera...", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2,
                    cv2.LINE_AA)
        return canvas

    h, w = frame.shape[:2]
    left = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_LINEAR)
    cx = calib.circle_center[0] * 800.0
    cy = calib.circle_center[1] * 450.0
    rad = calib.circle_radius * min(800.0, 450.0)
    cv2.circle(left, (int(round(cx)), int(round(cy))), int(round(rad)),
               (0, 255, 0), 2, cv2.LINE_AA)
    cv2.drawMarker(left, (int(round(cx)), int(round(cy))), (0, 255, 0),
                   cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
    cv2.putText(left, f"{w}x{h}", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                cv2.LINE_AA)
    canvas[0:450, 0:800] = left

    # right-hand rectified view
    if engine.views:
        idx = max(0, min(preview_view, len(engine.views) - 1))
        view = engine.views[idx]
        view_img = cv2.remap(frame, view.map_x, view.map_y,
                             cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
        if engine.detector is not None:
            for det in engine.detector.detect(view_img):
                x, y, bw, bh = (int(round(v)) for v in det[:4])
                cv2.rectangle(view_img, (x, y), (x + bw, y + bh),
                              (0, 255, 0), 1)
                lm = det[4:14].reshape(5, 2).astype(int)
                for px, py in lm:
                    cv2.circle(view_img, (int(px), int(py)), 2,
                               (0, 0, 255), -1)
                cv2.putText(view_img, f"{det[14]:.2f}", (x, max(12, y - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1,
                            cv2.LINE_AA)
        sz = view.size
        canvas[10:10 + sz, 880:880 + sz] = view_img
        cv2.putText(canvas, f"view {idx}", (880, 10 + sz + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 200), 1,
                    cv2.LINE_AA)

    cam_h_mm = calib.camera_pos[1] * calib.world_unit_m * 1000.0
    eye_h_mm = calib.eye_height_world * calib.world_unit_m * 1000.0
    lines = [
        f"circle centre ({calib.circle_center[0]:.3f}, "
        f"{calib.circle_center[1]:.3f})"
        f"  radius {calib.circle_radius:.3f}",
        f"fov {calib.fov_deg:.1f} deg  projection {calib.projection}"
        f"  yaw {calib.yaw_deg:+.1f} deg",
        f"camera y {calib.camera_pos[1]:.2f} ({cam_h_mm:.0f} mm)"
        f"  world_unit {calib.world_unit_m * 1000:.0f} mm"
        f"  eye_height {eye_h_mm:.0f} mm",
        f"tracker: {status.get('state', '?')}"
        f"  score {status.get('score', 0.0):.2f}"
        f"  cam {status.get('camera_fps', 0.0):.0f} fps",
        "eye: " + ("None" if latest_eye is None else
                   str(tuple(round(v, 2) for v in latest_eye)))
        + f"  depth {status.get('depth_source', '')}",
        "C auto-circle | arrows move | [ ] radius | - = fov | Q/E yaw",
        "Z/X cam height | U/I eye height | , . world_unit | 0 zero yaw",
        "N/P view | S save | ESC quit",
    ]
    y = 485
    for line in lines:
        cv2.putText(canvas, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (220, 225, 235), 1, cv2.LINE_AA)
        y += 25
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None,
                        help="calibration JSON path "
                             "(default: camera_calibration.json)")
    parser.add_argument("--auto", action="store_true",
                        help="auto-detect the active circle, save and exit")
    args = parser.parse_args()
    config_path = (args.config or os.environ.get("FYP_CAMERA_CONFIG")
                   or tracking.DEFAULT_CALIBRATION_PATH)

    calib = tracking.CameraCalibration.load(config_path)
    stream = tracking.CameraStream(calib)
    try:
        stream.start()
    except Exception as exc:
        raise SystemExit(f"camera error: {exc}")

    if args.auto:
        results = []
        last_seq = -1
        deadline = time.monotonic() + 2.0
        while len(results) < 6 and time.monotonic() < deadline:
            item = stream.read_latest(last_seq, timeout=0.1)
            if item is None:
                continue
            frame, _ts, last_seq = item
            found = tracking.detect_active_circle(frame)
            if found is not None:
                results.append(found)
        stream.close()
        if not results:
            raise SystemExit("could not detect the fisheye circle")
        arr = np.asarray(results, dtype=float)
        med = np.median(arr, axis=0)
        calib.circle_center = (float(med[0]), float(med[1]))
        calib.circle_radius = float(med[2])
        calib.validate()
        calib.save(config_path)
        print(f"auto-detected circle: centre={calib.circle_center} "
              f"radius={calib.circle_radius:.4f} (median of {len(results)})")
        print(f"saved {config_path}")
        return

    pr.init_window(1280, 720,
                   "FYP camera calibration - C circle, S save, ESC quit")
    pr.set_target_fps(60)
    image = pr.gen_image_color(1280, 720, (0, 0, 0, 255))
    texture = pr.load_texture_from_image(image)

    engine = tracking.FaceTrackEngine(calib)
    preview_view = 0
    last_frame = None
    last_seq = -1
    status = engine.status()
    latest_eye = None
    try:
        while not pr.window_should_close():
            if pr.is_key_pressed(pr.KEY_ESCAPE):
                break
            item = stream.read_latest(last_seq, timeout=0.001)
            if item is not None:
                last_frame, ts, last_seq = item
                engine.process_frame(last_frame, ts)
                status = engine.status(camera_fps=stream.fps)
                latest_eye = engine.get_eye()
                if engine._last_view is not None:
                    preview_view = engine._last_view

            rebuild = False
            changed = False
            if pr.is_key_pressed(pr.KEY_C) and last_frame is not None:
                found = tracking.detect_active_circle(last_frame)
                if found is not None:
                    calib.circle_center = (float(found[0]), float(found[1]))
                    calib.circle_radius = float(found[2])
                    changed = rebuild = True
                    print(f"auto circle: {calib.circle_center} "
                          f"r={calib.circle_radius:.4f}")
            step = 0.006 if pr.is_key_down(pr.KEY_LEFT_SHIFT) else 0.002
            if last_frame is not None:
                fh, fw = last_frame.shape[:2]
                dx = 0.0
                dy = 0.0
                if pr.is_key_down(pr.KEY_LEFT):
                    dx -= step
                if pr.is_key_down(pr.KEY_RIGHT):
                    dx += step
                if pr.is_key_down(pr.KEY_UP):
                    dy -= step * fw / max(fh, 1)
                if pr.is_key_down(pr.KEY_DOWN):
                    dy += step * fw / max(fh, 1)
                if dx or dy:
                    cx = calib.circle_center[0] + dx
                    cy = calib.circle_center[1] + dy
                    calib.circle_center = (cx, cy)
                    changed = rebuild = True
            if pr.is_key_pressed(pr.KEY_LEFT_BRACKET):
                calib.circle_radius = max(0.02, calib.circle_radius - 0.005)
                changed = rebuild = True
            if pr.is_key_pressed(pr.KEY_RIGHT_BRACKET):
                calib.circle_radius = min(0.48, calib.circle_radius + 0.005)
                changed = rebuild = True
            if pr.is_key_pressed(pr.KEY_MINUS):
                calib.fov_deg = max(30.0, calib.fov_deg - 2.0)
                changed = rebuild = True
            if pr.is_key_pressed(pr.KEY_EQUAL):
                calib.fov_deg = min(190.0, calib.fov_deg + 2.0)
                changed = rebuild = True
            if pr.is_key_pressed(pr.KEY_Q):
                calib.yaw_deg -= 5.0
                changed = True
            if pr.is_key_pressed(pr.KEY_E):
                calib.yaw_deg += 5.0
                changed = True
            if pr.is_key_pressed(pr.KEY_Z):
                pos = list(calib.camera_pos)
                pos[1] = max(0.2, pos[1] - 0.05)
                calib.camera_pos = tuple(pos)
                changed = True
            if pr.is_key_pressed(pr.KEY_X):
                pos = list(calib.camera_pos)
                pos[1] = min(8.0, pos[1] + 0.05)
                calib.camera_pos = tuple(pos)
                changed = True
            if pr.is_key_pressed(pr.KEY_U):
                calib.eye_height_world = max(0.5,
                                             calib.eye_height_world - 0.1)
                changed = True
            if pr.is_key_pressed(pr.KEY_I):
                calib.eye_height_world = min(10.0,
                                             calib.eye_height_world + 0.1)
                changed = True
            if pr.is_key_pressed(pr.KEY_COMMA):
                calib.world_unit_m = max(0.005, calib.world_unit_m - 0.005)
                changed = True
            if pr.is_key_pressed(pr.KEY_PERIOD):
                calib.world_unit_m = min(0.5, calib.world_unit_m + 0.005)
                changed = True
            if pr.is_key_pressed(pr.KEY_N) and engine.views:
                preview_view = (preview_view - 1) % len(engine.views)
            if pr.is_key_pressed(pr.KEY_P) and engine.views:
                preview_view = (preview_view + 1) % len(engine.views)
            if pr.is_key_pressed(pr.KEY_ZERO) and latest_eye is not None:
                az = math.degrees(math.atan2(latest_eye[0], latest_eye[2]))
                calib.yaw_deg -= az
                print(f"zero yaw: adjusted by {-az:+.1f} deg -> "
                      f"{calib.yaw_deg:.1f}")
                changed = True
            if pr.is_key_pressed(pr.KEY_S):
                try:
                    calib.save(config_path)
                    print(f"saved calibration to {config_path}")
                except Exception as exc:
                    print(f"could not save calibration: {exc}")
            if changed:
                try:
                    calib.validate()
                except Exception as exc:
                    print(f"invalid calibration: {exc}")
                if rebuild:
                    engine.configure(calib)
                    latest_eye = None

            if last_frame is not None:
                panel = render_panel(last_frame, calib, engine, preview_view,
                                     latest_eye, status)
                rgba = cv2.cvtColor(panel, cv2.COLOR_BGR2RGBA)
                raw = rgba.tobytes()
                pr.ffi.memmove(image.data, raw, len(raw))
                pr.update_texture(texture, image.data)
            pr.begin_drawing()
            pr.clear_background((12, 14, 18, 255))
            pr.draw_texture(texture, 0, 0, pr.WHITE)
            pr.end_drawing()
    finally:
        stream.close()
        pr.unload_texture(texture)
        pr.unload_image(image)
        pr.close_window()


if __name__ == "__main__":
    main()
