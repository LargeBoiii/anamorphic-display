"""Real-time face tracking for real-mirror mode.

The camera is mounted on the mirror axis above the cylinder, looking straight
up with a fisheye lens (a webcam behind a door-peephole lens).  A single
camera cannot measure depth directly, so the pipeline is:

  1. capture frames from the camera in a background thread
  2. cut the circular fisheye image into upright perspective views
  3. detect a face with OpenCV YuNet in those views (bounding box + 5
     landmarks, including both eyes)
  4. turn the eye landmarks into camera rays and estimate depth from the
     apparent angular separation of the eyes (IPD) fused with an eye-height
     prior
  5. smooth the resulting world-space eye position with a constant-velocity
     Kalman filter

Everything is expressed in the same world frame as `main.py`: the origin is
the mirror axis on the screen plane (y = 0), +y is up, and the mirror radius
and height are `MIRROR_R` / `MIRROR_H` world units.  Calibration lives in
`camera_calibration.json` next to this file (override with
`FYP_CAMERA_CONFIG`).

The fisheye image circle is stored as normalised coordinates in the config:
`circle_center` is (x / frame_width, y / frame_height) and `circle_radius`
is relative to min(frame_width, frame_height).
"""

from __future__ import annotations

import glob
import json
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from typing import Any

import cv2
import numpy as np

from pose import PoseProvider


def _limit_opencv_threads() -> None:
    # YuNet runs on tiny 288x288 perspective views.  OpenCV's default one
    # worker per CPU core burns several cores in spin-waits for negligible
    # speed-up, starving the raylib render loop.  Two workers keep detection
    # latency low while leaving CPU for rendering.
    try:
        cpus = os.cpu_count() or 2
        cv2.setNumThreads(max(1, min(2, cpus)))
    except Exception:
        pass


_limit_opencv_threads()

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIBRATION_PATH = os.path.join(ROOT_DIR, "camera_calibration.json")
DEFAULT_MODEL_PATH = os.path.join(
    ROOT_DIR, "models_data", "face_detection_yunet_2023mar.onnx")

PROJECTION_MODES = ("equidistant", "equisolid", "stereographic")


@dataclass
class CameraCalibration:
    """Tunable parameters for the fisheye camera and viewer mapping."""

    device: str | None = None          # e.g. "/dev/video2" or "2"; None=auto
    device_name_hint: str = "C270"
    frame_width: int = 1280
    frame_height: int = 720
    fps: int = 30

    # fisheye active circle: centre normalised to frame size, radius relative
    # to min(width, height)
    circle_center: tuple[float, float] = (0.5, 0.5)
    circle_radius: float = 0.29
    fov_deg: float = 180.0
    projection: str = "equidistant"

    # camera mounted on mirror axis: world position and image yaw relative to
    # the screen/world axes (0 = image top points toward world +z)
    camera_pos: tuple[float, float, float] = (0.0, 3.0, 0.0)
    yaw_deg: float = 0.0

    # physical scale: 1 world unit = MIRROR_R physical radius / 0.5
    world_unit_m: float = 0.06
    ipd_m: float = 0.063
    face_width_m: float = 0.14
    eye_height_world: float = 2.2
    size_weight: float = 1.0
    height_weight: float = 0.0
    adaptive_eye_height: bool = True

    # plausible eye region, same units/bounds as the manual provider
    min_height: float = 0.3
    max_height: float = 10.0
    min_radius: float = 0.6
    max_radius: float = 15.0

    # perspective views used to rectify the fisheye image before detection
    view_count: int = 8
    view_polar_deg: float = 65.0
    view_fov_deg: float = 90.0
    view_size: int = 288

    # detector / tracker tuning
    score_threshold: float = 0.55
    nms_threshold: float = 0.3
    hold_timeout_s: float = 0.6
    kalman_accel_std: float = 4.0
    kalman_measurement_std: float = 0.45

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)

    @property
    def camera_pos_np(self) -> np.ndarray:
        return np.array(self.camera_pos, dtype=float)

    @property
    def ipd_world(self) -> float:
        return self.ipd_m / max(self.world_unit_m, 1e-9)

    @property
    def face_width_world(self) -> float:
        return self.face_width_m / max(self.world_unit_m, 1e-9)

    def local_ray_to_world(self, ray_local: np.ndarray) -> np.ndarray:
        """Convert a camera-local ray (x=image right, y=image down,
        z=optical axis/up) to the world frame."""
        a = self.yaw_rad
        e_right = np.array((math.cos(a), 0.0, -math.sin(a)))
        e_down = np.array((-math.sin(a), 0.0, -math.cos(a)))
        e_up = np.array((0.0, 1.0, 0.0))
        r = (ray_local[0] * e_right + ray_local[1] * e_down
             + ray_local[2] * e_up)
        n = float(np.linalg.norm(r))
        return r / n if n > 1e-9 else r

    def world_to_local_ray(self, ray_world: np.ndarray) -> np.ndarray:
        a = self.yaw_rad
        e_right = np.array((math.cos(a), 0.0, -math.sin(a)))
        e_down = np.array((-math.sin(a), 0.0, -math.cos(a)))
        e_up = np.array((0.0, 1.0, 0.0))
        r = np.array((float(np.dot(ray_world, e_right)),
                      float(np.dot(ray_world, e_down)),
                      float(np.dot(ray_world, e_up))))
        n = float(np.linalg.norm(r))
        return r / n if n > 1e-9 else r

    @classmethod
    def load(cls, path: str | None = None) -> "CameraCalibration":
        path = path or os.environ.get("FYP_CAMERA_CONFIG",
                                      DEFAULT_CALIBRATION_PATH)
        if not os.path.exists(path):
            return cls()
        try:
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("calibration file must contain a JSON object")
            known = {f.name for f in fields(cls)}
            kwargs = {k: v for k, v in data.items() if k in known}
            if "circle_center" in kwargs:
                kwargs["circle_center"] = tuple(kwargs["circle_center"])
            if "camera_pos" in kwargs:
                kwargs["camera_pos"] = tuple(kwargs["camera_pos"])
            calib = cls(**kwargs)
            calib.validate()
            return calib
        except Exception as exc:
            print(f"[camera] could not load {path}: {exc}; using defaults")
            return cls()

    def save(self, path: str | None = None) -> None:
        path = path or os.environ.get("FYP_CAMERA_CONFIG",
                                      DEFAULT_CALIBRATION_PATH)
        self.validate()
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    def validate(self) -> None:
        if self.projection not in PROJECTION_MODES:
            raise ValueError(f"unknown projection {self.projection!r}")
        if self.circle_radius <= 0.0:
            raise ValueError("circle_radius must be positive")
        if not (10.0 < self.fov_deg <= 200.0):
            raise ValueError("fov_deg must be in (10, 200]")
        if self.view_count < 1 or self.view_size < 32:
            raise ValueError("invalid perspective view settings")
        if self.view_fov_deg <= 10.0 or self.view_fov_deg >= 170.0:
            raise ValueError("view_fov_deg must be in (10, 170)")
        if self.world_unit_m <= 0.0 or self.ipd_m <= 0.0:
            raise ValueError("physical scale values must be positive")
        if self.min_height >= self.max_height:
            raise ValueError("min_height must be below max_height")
        if self.min_radius >= self.max_radius:
            raise ValueError("min_radius must be below max_radius")


# ------------------------------------------------------------ fisheye optics
class FisheyeLens:
    """Maps the circular fisheye image to/from camera-local unit rays.

    Local ray coordinates: x = image right, y = image down, z = optical axis
    (world up when the camera points straight up).
    """

    def __init__(self, width: int, height: int, calib: CameraCalibration):
        self.width = width
        self.height = height
        self.cx = calib.circle_center[0] * width
        self.cy = calib.circle_center[1] * height
        self.radius = calib.circle_radius * min(width, height)
        self.theta_max = math.radians(calib.fov_deg * 0.5)
        self.projection = calib.projection
        self._sin_half_max = math.sin(min(self.theta_max, math.pi) * 0.5)
        self._tan_half_max = math.tan(min(self.theta_max, math.pi - 1e-6)
                                      * 0.5)

    def _theta_to_q(self, theta):
        if self.projection == "equidistant":
            return theta / self.theta_max
        if self.projection == "equisolid":
            return np.sin(theta * 0.5) / max(self._sin_half_max, 1e-9)
        return np.tan(theta * 0.5) / max(self._tan_half_max, 1e-9)

    def _q_to_theta(self, q):
        if self.projection == "equidistant":
            return q * self.theta_max
        if self.projection == "equisolid":
            v = np.clip(q * self._sin_half_max, -1.0, 1.0)
            return 2.0 * np.arcsin(v)
        v = q * self._tan_half_max
        return 2.0 * np.arctan(v)

    def pixel_to_local_ray(self, u: float, v: float) -> np.ndarray:
        dx = (u - self.cx) / max(self.radius, 1e-9)
        dy = (v - self.cy) / max(self.radius, 1e-9)
        q = math.hypot(dx, dy)
        if q < 1e-12:
            return np.array((0.0, 0.0, 1.0))
        theta = float(self._q_to_theta(min(q, 1.0)))
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        return np.array((sin_t * dx / q, sin_t * dy / q, cos_t))

    def local_ray_to_pixel(self, ray: np.ndarray) -> tuple[float, float, bool]:
        ray = np.asarray(ray, dtype=float)
        n = float(np.linalg.norm(ray))
        if n < 1e-12:
            return self.cx, self.cy, True
        x, y, z = ray / n
        theta = math.acos(max(-1.0, min(1.0, float(z))))
        if theta > self.theta_max + 1e-6:
            return self.cx, self.cy, False
        q = float(self._theta_to_q(theta))
        xy = math.hypot(x, y)
        if xy < 1e-12:
            return self.cx, self.cy, True
        return (self.cx + self.radius * q * x / xy,
                self.cy + self.radius * q * y / xy, q <= 1.0 + 1e-6)

    def local_rays_to_pixels(self, rays: np.ndarray) -> tuple[np.ndarray,
                                                              np.ndarray]:
        """Vectorised inverse projection for remap grids."""
        d = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True),
                              1e-12)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        theta = np.arccos(np.clip(z, -1.0, 1.0))
        q = self._theta_to_q(theta)
        xy = np.hypot(x, y)
        valid = ((z > -1e-6) & (theta <= self.theta_max + 1e-6)
                 & (q <= 1.0 + 1e-6))
        safe_xy = np.where(xy > 1e-9, xy, 1.0)
        map_x = self.cx + self.radius * q * x / safe_xy
        map_y = self.cy + self.radius * q * y / safe_xy
        map_x = np.where(valid & (xy > 1e-9), map_x, self.cx).astype(
            np.float32)
        map_y = np.where(valid & (xy > 1e-9), map_y, self.cy).astype(
            np.float32)
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0
        return map_x, map_y


class PerspectiveView:
    """One rectified upright view of part of the fisheye hemisphere."""

    __slots__ = ("index", "fwd", "right", "up", "f_px", "cx", "cy",
                 "size", "map_x", "map_y")

    def __init__(self, index: int, forward: np.ndarray, right: np.ndarray,
                 up: np.ndarray, size: int, fov_deg: float,
                 lens: FisheyeLens):
        self.index = index
        self.fwd = forward / np.linalg.norm(forward)
        self.right = right / np.linalg.norm(right)
        self.up = up / np.linalg.norm(up)
        self.size = size
        self.cx = (size - 1) * 0.5
        self.cy = (size - 1) * 0.5
        self.f_px = (size * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
        xs = np.arange(size, dtype=np.float64) - self.cx
        ys = np.arange(size, dtype=np.float64) - self.cy
        rays = (self.fwd[None, None, :]
                + (xs[None, :, None] / self.f_px) * self.right[None, None, :]
                - (ys[:, None, None] / self.f_px) * self.up[None, None, :])
        self.map_x, self.map_y = lens.local_rays_to_pixels(rays)

    def ray_from_pixel(self, u: float, v: float) -> np.ndarray:
        x = (u - self.cx) / self.f_px
        y = (v - self.cy) / self.f_px
        d = self.fwd + x * self.right - y * self.up
        return d / max(float(np.linalg.norm(d)), 1e-9)


def build_views(lens: FisheyeLens,
                calib: CameraCalibration) -> list[PerspectiveView]:
    views = []
    polar = math.radians(calib.view_polar_deg)
    for i in range(calib.view_count):
        az = 2.0 * math.pi * i / calib.view_count
        fwd = np.array((math.sin(polar) * math.cos(az),
                        math.sin(polar) * math.sin(az),
                        math.cos(polar)))
        zenith = np.array((0.0, 0.0, 1.0))
        up = zenith - float(np.dot(zenith, fwd)) * fwd
        n = float(np.linalg.norm(up))
        if n < 1e-6:
            up = np.array((0.0, 1.0, 0.0))
        else:
            up = up / n
        right = np.cross(up, fwd)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        views.append(PerspectiveView(i, fwd, right, up, calib.view_size,
                                     calib.view_fov_deg, lens))
    return views


def detect_active_circle(
        frame: np.ndarray) -> tuple[float, float, float] | None:
    """Best-effort Hough detection of the circular fisheye image region.

    Returns normalised (cx, cy, radius) matching CameraCalibration fields,
    or None if no plausible circle was found.
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 640.0 / max(w, 1))
    small_w = max(32, int(round(w * scale)))
    small_h = max(32, int(round(h * scale)))
    small = cv2.resize(gray, (small_w, small_h))
    small = cv2.GaussianBlur(small, (9, 9), 2.0)
    min_dim = min(small_w, small_h)
    circles = None
    for p2 in (42, 32, 24):
        circles = cv2.HoughCircles(
            small, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(8.0, small_w / 6.0),
            param1=80, param2=p2,
            minRadius=max(10, int(0.14 * min_dim)),
            maxRadius=max(12, int(0.46 * min_dim)))
        if circles is not None and len(circles[0]):
            break
    if circles is None or not len(circles[0]):
        return None
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    expected = 0.29 * min_dim
    best = None
    for cx, cy, r in circles[0]:
        if r <= 1.0:
            continue
        ang = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        px = np.clip((cx + r * np.cos(ang)).astype(int), 0, small_w - 1)
        py = np.clip((cy + r * np.sin(ang)).astype(int), 0, small_h - 1)
        edge = float(mag[py, px].mean())
        centre_cost = math.hypot((cx - small_w * 0.5) / small_w,
                                 (cy - small_h * 0.5) / small_h)
        radius_cost = abs(r - expected) / max(expected, 1e-6)
        score = edge / 50.0 - 2.0 * centre_cost - 0.8 * radius_cost
        if best is None or score > best[0]:
            best = (score, cx, cy, r)
    if best is None:
        return None
    _, cx, cy, r = best
    return (cx / small_w, cy / small_h, r / min_dim)


# ------------------------------------------------------------------ camera IO
def _list_video_devices() -> list[tuple[str, str]]:
    devices = []
    for path in sorted(glob.glob("/dev/video*")):
        name = ""
        try:
            num = os.path.basename(path)[len("video"):]
            with open(f"/sys/class/video4linux/video{num}/name") as f:
                name = f.read().strip()
        except OSError:
            pass
        devices.append((path, name))
    return devices


def _select_devices(calib: CameraCalibration) -> list[str]:
    if calib.device is not None:
        return [str(calib.device)]
    devices = _list_video_devices()
    hint = calib.device_name_hint.lower()
    if hint:
        # Never silently fall back to the laptop webcam when a specific
        # camera name is requested; report unavailable instead.
        return [p for p, n in devices if hint in n.lower()]
    return [p for p, _ in devices]


class CameraStream:
    """Background V4L2/OpenCV capture with a latest-frame slot."""

    def __init__(self, calib: CameraCalibration):
        self.calib = calib
        self.device_path: str | None = None
        self._cap = None
        self._frame = None
        self._seq = -1
        self._ts = 0.0
        self._last_frame_ts = 0.0
        self._fps = 0.0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._open()
        self._thread = threading.Thread(target=self._reader, name="camera-io",
                                        daemon=True)
        self._thread.start()

    def _open(self) -> None:
        last_err = None
        for dev in _select_devices(self.calib):
            targets = [dev]
            if dev.isdigit():
                targets = [int(dev)]
            elif dev.startswith("/dev/video"):
                suffix = dev[len("/dev/video"):]
                if suffix.isdigit():
                    targets.append(int(suffix))
            for target in targets:
                cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap.release()
                    last_err = f"could not open {dev}"
                    continue
                cap.set(cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.calib.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.calib.frame_height)
                cap.set(cv2.CAP_PROP_FPS, self.calib.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._cap = cap
                    self.device_path = dev
                    self._publish(frame, time.monotonic())
                    return
                cap.release()
                last_err = f"no frames from {dev}"
        raise RuntimeError(last_err or "no camera device found")

    def _publish(self, frame: np.ndarray, ts: float) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._ts = ts
            if self._last_frame_ts:
                dt = ts - self._last_frame_ts
                if 0.001 < dt < 1.0:
                    inst = 1.0 / dt
                    self._fps = inst if self._fps <= 0 else (
                        0.9 * self._fps + 0.1 * inst)
            self._last_frame_ts = ts
            self._cond.notify_all()

    def _reader(self) -> None:
        while not self._stop.is_set():
            if self._cap is None:
                try:
                    self._open()
                except Exception:
                    self._stop.wait(0.5)
                continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None
                self._stop.wait(0.2)
                continue
            self._publish(frame, time.monotonic())

    def read_latest(self, after_seq: int = -1, timeout: float = 0.05):
        with self._cond:
            if self._seq <= after_seq:
                self._cond.wait(timeout)
            if self._seq <= after_seq or self._frame is None:
                return None
            return self._frame, self._ts, self._seq

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


# ------------------------------------------------------------------- tracker
class YuNetDetector:
    def __init__(self, model_path: str, input_size: int,
                 score_threshold: float, nms_threshold: float):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YuNet model not found: {model_path}")
        self.model_path = model_path
        self.input_size = input_size
        self.score_threshold = score_threshold
        self._last_size = None
        self._det = cv2.FaceDetectorYN.create(
            model_path, "", (input_size, input_size),
            score_threshold, nms_threshold, 5000)

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        h, w = image.shape[:2]
        if image.ndim == 3 and image.shape[2] == 3:
            bgr = image
        else:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if self._last_size != (w, h):
            self._det.setInputSize((w, h))
            self._last_size = (w, h)
        _, faces = self._det.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        return [np.asarray(f, dtype=float) for f in faces
                if float(f[-1]) >= self.score_threshold]


class Kalman3D:
    """Constant-velocity 3D Kalman filter for the world eye position."""

    def __init__(self, accel_std: float = 6.0, meas_std: float = 0.15):
        self.accel_std = max(accel_std, 1e-3)
        self.meas_std = max(meas_std, 1e-3)
        self.x = np.zeros(6, dtype=float)
        self.P = np.eye(6, dtype=float)
        self.initialized = False

    def reset(self, pos: np.ndarray,
              meas_std: float | None = None) -> None:
        ms = self.meas_std if meas_std is None else max(float(meas_std), 1e-3)
        self.x = np.zeros(6, dtype=float)
        self.x[:3] = pos
        self.P = np.diag([ms ** 2] * 3 + [4.0] * 3)
        self.initialized = True

    def update(self, pos: np.ndarray, dt: float,
               meas_std: float | None = None) -> np.ndarray:
        pos = np.asarray(pos, dtype=float)
        if not self.initialized:
            self.reset(pos, meas_std)
            return self.x[:3].copy()
        ms = self.meas_std if meas_std is None else max(float(meas_std), 1e-3)
        dt = min(max(float(dt), 1e-3), 0.5)
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        a2 = self.accel_std ** 2
        q = np.zeros((6, 6))
        for i in range(3):
            q[i, i] = a2 * dt ** 4 / 4.0
            q[i, i + 3] = q[i + 3, i] = a2 * dt ** 3 / 2.0
            q[i + 3, i + 3] = a2 * dt ** 2
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.eye(3) * (ms ** 2)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q
        y = pos - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x[:3].copy()


class FaceTrackEngine:
    """Turns camera frames into a smoothed world-space eye position."""

    def __init__(self, calib: CameraCalibration,
                 model_path: str | None = None):
        self.calib = calib
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.lens: FisheyeLens | None = None
        self.views: list[PerspectiveView] = []
        self.frames_size: tuple[int, int] | None = None
        self.detector: YuNetDetector | None = None
        self.kalman = Kalman3D(calib.kalman_accel_std,
                               calib.kalman_measurement_std)
        self._last_eye: tuple[float, float, float] | None = None
        self._last_seen = 0.0
        self._last_measure_time = 0.0
        self._last_confidence = 0.0
        self._last_view: int | None = None
        self._last_depth_source = ""
        self._last_detection = None
        self._search_cursor = 0
        self._eye_height_prior = float(calib.eye_height_world)
        self._reject_count = 0
        self._state = "searching"
        self._error = ""
        self.frames_processed = 0
        self._process_fps = 0.0
        self._last_process_ts = 0.0

    def configure(self, calib: CameraCalibration) -> None:
        self.calib = calib
        self.kalman.accel_std = max(calib.kalman_accel_std, 1e-3)
        self.kalman.meas_std = max(calib.kalman_measurement_std, 1e-3)
        self._eye_height_prior = float(calib.eye_height_world)
        self.frames_size = None
        self._last_eye = None
        self._last_view = None
        self._last_seen = 0.0
        self._last_confidence = 0.0
        self._last_depth_source = ""
        self._last_detection = None
        self._search_cursor = 0
        self._state = "searching"
        self._error = ""
        self.kalman.initialized = False

    def _ensure_views(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.frames_size == (w, h) and self.views:
            return
        self.lens = FisheyeLens(w, h, self.calib)
        self.views = build_views(self.lens, self.calib)
        self.detector = YuNetDetector(
            self.model_path, self.calib.view_size,
            self.calib.score_threshold, self.calib.nms_threshold)
        self.frames_size = (w, h)

    def _candidate_from_detection(self, det: np.ndarray,
                                  view: PerspectiveView):
        x, y, bw, bh = (float(v) for v in det[:4])
        score = float(det[14])
        if bw <= 1.0 or bh <= 1.0:
            return None
        margin = min(x, y, view.size - (x + bw), view.size - (y + bh))
        landmarks = np.asarray(det[4:14], dtype=float).reshape(5, 2)
        p0, p1 = landmarks[0], landmarks[1]
        r0w = self.calib.local_ray_to_world(
            view.ray_from_pixel(float(p0[0]), float(p0[1])))
        r1w = self.calib.local_ray_to_world(
            view.ray_from_pixel(float(p1[0]), float(p1[1])))
        eye_angle = math.acos(max(-1.0, min(1.0, float(np.dot(r0w, r1w)))))
        eye_size_ok = 0.004 < eye_angle < 0.7
        size_depth = None
        ray_world = None
        if eye_size_ok:
            size_depth = self.calib.ipd_world / (2.0 * math.tan(eye_angle
                                                                 * 0.5))
            mid = r0w + r1w
            n = float(np.linalg.norm(mid))
            if n < 1e-6:
                return None
            ray_world = mid / n
        face_depth = None
        if not eye_size_ok:
            ey = y + 0.42 * bh
            lray = self.calib.local_ray_to_world(
                view.ray_from_pixel(x, ey))
            rray = self.calib.local_ray_to_world(
                view.ray_from_pixel(x + bw, ey))
            face_angle = math.acos(max(-1.0,
                                       min(1.0, float(np.dot(lray, rray)))))
            if 0.004 < face_angle < 1.3:
                face_depth = (self.calib.face_width_world
                              / (2.0 * math.tan(face_angle * 0.5)))
                ray_world = self.calib.local_ray_to_world(
                    view.ray_from_pixel(x + bw * 0.5, ey))
        if ray_world is None:
            return None
        if float(ray_world[1]) <= 0.02:
            return None

        d_size = size_depth if size_depth is not None else face_depth
        d_height = None
        if ray_world[1] > 0.05:
            cam_y = float(self.calib.camera_pos[1])
            prior = self._eye_height_prior
            if prior > cam_y:
                dh = (prior - cam_y) / float(ray_world[1])
                if 0.05 < dh < 50.0:
                    d_height = dh
        ws = max(float(self.calib.size_weight), 0.0)
        wh = max(float(self.calib.height_weight), 0.0)
        if d_size is not None and d_height is not None and (ws + wh) > 0:
            depth = (ws * d_size + wh * d_height) / (ws + wh)
            depth_src = "hybrid"
        elif d_size is not None:
            depth = d_size
            depth_src = "size"
        elif d_height is not None:
            depth = d_height
            depth_src = "height"
        else:
            return None
        if not (0.05 < depth < 50.0):
            return None
        if eye_size_ok:
            rel_err = 0.004 / max(eye_angle, 0.015)
        elif face_depth is not None:
            rel_err = 0.015 / max(face_angle, 0.03)
        else:
            rel_err = 0.05
        meas_std = min(5.0, max(self.calib.kalman_measurement_std,
                                depth * rel_err))
        pos = self.calib.camera_pos_np + depth * ray_world
        rho = math.hypot(float(pos[0]), float(pos[2]))
        if not (self.calib.min_radius <= rho <= self.calib.max_radius):
            return None
        if not (self.calib.min_height <= float(pos[1])
                <= self.calib.max_height):
            return None
        confidence = score
        if not eye_size_ok:
            confidence *= 0.8 if face_depth is not None else 0.45
        if margin < 0.03 * view.size:
            confidence *= 0.85
        return {
            "eye": pos,
            "score": confidence,
            "raw_score": score,
            "meas_std": meas_std,
            "depth_source": depth_src,
            "eye_size_ok": eye_size_ok,
            "measured_y": float(pos[1]),
            "view": view.index,
            "margin": margin,
            "bbox": (x, y, bw, bh),
            "landmarks": landmarks.copy(),
        }

    def _choose_best(self, candidates: list[dict],
                     reference: np.ndarray | None) -> dict | None:
        if not candidates:
            return None
        best = None
        best_rank = -1e9
        for cand in candidates:
            rank = cand["score"]
            if reference is not None:
                dist = float(np.linalg.norm(cand["eye"] - reference))
                rank -= 0.12 * min(dist / 2.0, 1.0)
            if rank > best_rank:
                best_rank = rank
                best = cand
        return best

    def process_frame(self, frame: np.ndarray,
                      timestamp: float | None = None) -> None:
        now = time.monotonic() if timestamp is None else float(timestamp)
        self._ensure_views(frame)
        if self._last_process_ts > 0:
            dt = now - self._last_process_ts
            if 0.001 < dt < 2.0:
                inst = 1.0 / dt
                self._process_fps = inst if self._process_fps <= 0 else (
                    0.9 * self._process_fps + 0.1 * inst)
        self._last_process_ts = now
        self.frames_processed += 1

        recent = (self._last_eye is not None
                  and (now - self._last_seen) <= self.calib.hold_timeout_s)
        reference = self._last_eye if recent else None
        if reference is not None:
            reference = np.asarray(reference, dtype=float)
        def detect_in_view(vi):
            view = self.views[vi]
            img = cv2.remap(frame, view.map_x, view.map_y,
                            cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))
            cands = []
            for det in self.detector.detect(img):
                c = self._candidate_from_detection(det, view)
                if c is not None:
                    cands.append(c)
            return cands

        selected = None
        checked_last = False
        if recent and self._last_view is not None:
            checked_last = True
            view = self.views[self._last_view]
            cands = detect_in_view(self._last_view)
            selected = self._choose_best(cands, reference)
            if selected is not None and (
                    selected["margin"] < 0.03 * view.size
                    or selected["score"] < self.calib.score_threshold):
                selected = None

        if selected is None:
            order = [i for i in range(len(self.views))
                     if not (checked_last and i == self._last_view)]
            all_cands = []
            if order:
                start = self._search_cursor % len(order)
                count = min(4, len(order))
                batch = [order[(start + k) % len(order)]
                         for k in range(count)]
                self._search_cursor = (start + count) % len(order)
                for vi in batch:
                    all_cands.extend(detect_in_view(vi))
            selected = self._choose_best(all_cands, reference)

        if selected is not None:
            eye = selected["eye"]
            accepted = True
            if self.kalman.initialized and self._last_eye is not None:
                dt_gate = max(now - self._last_seen, 1.0 / 30.0)
                max_jump = 1.2 + 12.0 * min(dt_gate, 0.5)
                jump = float(np.linalg.norm(
                    eye - np.asarray(self._last_eye, dtype=float)))
                if jump > max_jump:
                    accepted = False
                    self._reject_count += 1
                    if self._reject_count >= 5:
                        self.kalman.initialized = False
                        self._reject_count = 0
                        accepted = True
                else:
                    self._reject_count = 0
            if accepted:
                self._search_cursor = 0
                if (not self.kalman.initialized
                        or now - self._last_measure_time > 2.0
                        * self.calib.hold_timeout_s):
                    self.kalman.reset(eye, selected.get("meas_std"))
                    self._last_eye = tuple(float(v) for v in eye)
                else:
                    dt = now - self._last_measure_time
                    smooth = self.kalman.update(eye, dt,
                                                selected.get("meas_std"))
                    x, y, z = (float(v) for v in smooth)
                    y = min(self.calib.max_height,
                            max(self.calib.min_height, y))
                    rho = math.hypot(x, z)
                    if rho < self.calib.min_radius and rho > 1e-9:
                        f = self.calib.min_radius / rho
                        x, z = x * f, z * f
                    elif rho > self.calib.max_radius:
                        f = self.calib.max_radius / rho
                        x, z = x * f, z * f
                    self._last_eye = (x, y, z)
                self._last_seen = now
                self._last_measure_time = now
                self._last_confidence = float(selected["score"])
                self._last_view = int(selected["view"])
                self._last_depth_source = selected["depth_source"]
                self._last_detection = {
                    "view": int(selected["view"]),
                    "bbox": tuple(float(v) for v in selected["bbox"]),
                    "landmarks": np.asarray(selected["landmarks"],
                                            dtype=float).copy(),
                    "score": float(selected["raw_score"]),
                }
                self._state = "tracking"
                if (self.calib.adaptive_eye_height
                        and selected["eye_size_ok"]):
                    target = float(selected["measured_y"])
                    if (self.calib.min_height <= target
                            <= self.calib.max_height):
                        self._eye_height_prior = (
                            0.98 * self._eye_height_prior + 0.02 * target)
                return

        if self._last_eye is not None:
            age = now - self._last_seen
            if age <= self.calib.hold_timeout_s:
                self._state = "holding"
            else:
                self._state = "searching"
                self._last_eye = None
                self._last_detection = None
        else:
            self._state = "searching"

    def render_debug_panel(self, frame: np.ndarray) -> np.ndarray:
        """960x360 BGR debug image: raw fisheye + active rectified view."""
        canvas = np.zeros((360, 960, 3), dtype=np.uint8)
        h, w = frame.shape[:2]
        sx, sy = 640.0 / max(w, 1), 360.0 / max(h, 1)
        left = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
        if self.lens is not None:
            cx = int(round(self.lens.cx * sx))
            cy = int(round(self.lens.cy * sy))
            rad = int(round(self.lens.radius * min(sx, sy)))
            cv2.circle(left, (cx, cy), rad, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.drawMarker(left, (cx, cy), (0, 255, 0),
                           cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.putText(left, "raw fisheye", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    cv2.LINE_AA)
        canvas[:, 0:640] = left

        det = self._last_detection
        view_idx = 0
        if det is not None:
            view_idx = int(det["view"])
        elif self._last_view is not None:
            view_idx = int(self._last_view)
        if self.views:
            view_idx %= len(self.views)
            view = self.views[view_idx]
            view_img = cv2.remap(frame, view.map_x, view.map_y,
                                 cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
            if det is not None and int(det["view"]) == view_idx:
                x, y, bw, bh = (int(round(v)) for v in det["bbox"])
                cv2.rectangle(view_img, (x, y), (x + bw, y + bh),
                              (0, 255, 0), 1)
                for px, py in det["landmarks"]:
                    cv2.circle(view_img, (int(round(px)), int(round(py))),
                               2, (0, 0, 255), -1)
            if view_img.shape[0] != 288 or view_img.shape[1] != 288:
                view_img = cv2.resize(view_img, (288, 288))
            canvas[36:324, 650:938] = view_img
            cv2.putText(canvas, f"view {view_idx}", (650, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 225, 235), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "no views", (650, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 225, 235), 1, cv2.LINE_AA)
        eye = self._last_eye
        eye_txt = ("eye None" if eye is None else
                   f"eye {eye[0]:+.2f} {eye[1]:+.2f} {eye[2]:+.2f}")
        cv2.putText(canvas, f"{self._state}  conf {self._last_confidence:.2f}",
                    (650, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, eye_txt, (650, 356),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (220, 225, 235), 1, cv2.LINE_AA)
        return canvas

    def get_eye(self, now: float | None = None):
        if self._last_eye is None:
            return None
        now = time.monotonic() if now is None else now
        if now - self._last_seen > self.calib.hold_timeout_s:
            return None
        return self._last_eye

    def status(self, camera_fps: float = 0.0,
               now: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now is None else now
        age = None if self._last_seen <= 0 else max(0.0, now - self._last_seen)
        return {
            "state": self._state,
            "score": self._last_confidence,
            "eye": self._last_eye,
            "age_s": age,
            "depth_source": self._last_depth_source,
            "view": self._last_view,
            "process_fps": self._process_fps,
            "camera_fps": camera_fps,
            "error": self._error,
        }


class TrackedPoseProvider(PoseProvider):
    """`PoseProvider` backed by the fisheye camera face tracker."""

    def __init__(self, calibration: CameraCalibration | None = None,
                 model_path: str | None = None):
        self.calibration = calibration or CameraCalibration.load()
        self.available = False
        self.error = ""
        self._stream: CameraStream | None = None
        self._engine: FaceTrackEngine | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._eye: tuple[float, float, float] | None = None
        self._eye_ts = 0.0
        self._debug_enabled = False
        self._debug_panel = None
        self._debug_seq = 0
        self._preview_enabled = False
        self._preview_proc = None
        self._preview_conn = None
        self._preview_server = None
        self._preview_accept_thread = None
        self._preview_last_send = 0.0
        self._status: dict[str, Any] = {
            "state": "starting", "score": 0.0, "eye": None,
            "age_s": None, "depth_source": "", "view": None,
            "process_fps": 0.0, "camera_fps": 0.0, "error": "",
        }
        try:
            self.calibration.validate()
            self._stream = CameraStream(self.calibration)
            self._stream.start()
            self._engine = FaceTrackEngine(self.calibration, model_path)
            self._thread = threading.Thread(target=self._run,
                                             name="face-tracker",
                                             daemon=True)
            self._thread.start()
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self._status["state"] = "unavailable"
            self._status["error"] = self.error
            if self._stream is not None:
                self._stream.close()
            self._stream = None

    def _run(self) -> None:
        last_seq = -1
        while not self._stop.is_set():
            if self._stream is None or self._engine is None:
                break
            item = self._stream.read_latest(last_seq, timeout=0.05)
            if item is None:
                with self._lock:
                    if (self._status.get("state") in ("tracking", "holding")
                            and time.monotonic() - self._eye_ts
                            > self.calibration.hold_timeout_s):
                        self._status["state"] = "searching"
                continue
            frame, ts, seq = item
            last_seq = seq
            try:
                self._engine.process_frame(frame, ts)
                self._engine._error = ""
            except Exception as exc:
                self._engine._error = str(exc)
                self._stop.wait(0.05)
            status = self._engine.status(camera_fps=self._stream.fps)
            status["error"] = self._engine._error or self.error
            eye = self._engine.get_eye()
            panel = None
            now_send = time.monotonic()
            with self._lock:
                conn = self._preview_conn
                proc = self._preview_proc
                if (proc is not None and proc.poll() is not None):
                    self._preview_enabled = False
                    self._debug_enabled = False
                    self._preview_conn = None
                    conn = None
                want_panel = (self._debug_enabled and self._preview_enabled
                              and conn is not None)
            if (want_panel
                    and now_send - self._preview_last_send >= 1.0 / 10.0):
                panel = self._engine.render_debug_panel(frame)
            with self._lock:
                self._status = status
                if eye is not None:
                    self._eye = tuple(float(v) for v in eye)
                    self._eye_ts = time.monotonic()
                if panel is not None:
                    self._debug_panel = panel
                    self._debug_seq += 1
            if panel is not None:
                ok, encoded = cv2.imencode(
                    ".jpg", panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    payload = encoded.tobytes()
                    with self._lock:
                        conn = self._preview_conn
                    if conn is not None:
                        try:
                            conn.sendall(struct.pack("!I", len(payload))
                                         + payload)
                            self._preview_last_send = now_send
                        except Exception:
                            with self._lock:
                                if self._preview_conn is conn:
                                    self._preview_conn = None
                            try:
                                conn.close()
                            except Exception:
                                pass

    @property
    def preview_open(self) -> bool:
        with self._lock:
            proc = self._preview_proc
            return proc is not None and proc.poll() is None

    def start_preview(self) -> bool:
        with self._lock:
            if (self._preview_proc is not None
                    and self._preview_proc.poll() is None):
                self._preview_enabled = True
                self._debug_enabled = True
                return True
            stale = (self._preview_proc is not None
                     or self._preview_server is not None
                     or self._preview_conn is not None)
        if stale:
            self.stop_preview()
        try:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            proc = subprocess.Popen(
                [sys.executable,
                 os.path.join(ROOT_DIR, "camera_preview.py"),
                 "--port", str(port)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            print(f"[camera] could not start preview window: {exc}")
            try:
                server.close()
            except Exception:
                pass
            return False
        with self._lock:
            self._preview_server = server
            self._preview_proc = proc
            self._preview_conn = None
            self._preview_enabled = True
            self._debug_enabled = True
            self._preview_last_send = 0.0

        def accept_loop():
            conn = None
            deadline = time.monotonic() + 5.0
            server.settimeout(0.2)
            while (not self._stop.is_set()
                   and time.monotonic() < deadline
                   and proc.poll() is None):
                try:
                    conn, _ = server.accept()
                    break
                except socket.timeout:
                    continue
                except OSError:
                    break
            if conn is not None:
                conn.settimeout(0.25)
                with self._lock:
                    if self._preview_server is server:
                        self._preview_conn = conn
                    else:
                        try:
                            conn.close()
                        except Exception:
                            pass

        thread = threading.Thread(target=accept_loop,
                                  name="preview-accept", daemon=True)
        with self._lock:
            self._preview_accept_thread = thread
        thread.start()
        return True

    def stop_preview(self) -> None:
        with self._lock:
            self._debug_enabled = False
            self._preview_enabled = False
            conn = self._preview_conn
            server = self._preview_server
            proc = self._preview_proc
            thread = self._preview_accept_thread
            self._preview_conn = None
            self._preview_server = None
            self._preview_proc = None
            self._preview_accept_thread = None
            self._debug_panel = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if server is not None:
            try:
                server.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=0.5)

    def set_debug_enabled(self, enabled: bool) -> None:
        self._debug_enabled = bool(enabled)

    def get_debug_panel(self):
        with self._lock:
            return self._debug_seq, self._debug_panel

    def update(self, s: float, cx: float, cy: float) -> None:
        # The camera calibration is already expressed in the world frame;
        # the screen mapping does not change the tracked physical eye.
        return

    def get_eye(self):
        with self._lock:
            if self._eye is None:
                return None
            if (time.monotonic() - self._eye_ts
                    > self.calibration.hold_timeout_s):
                return None
            return self._eye

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def close(self) -> None:
        self.stop_preview()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None
