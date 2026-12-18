"""Viewer-pose providers for real-mirror mode.

`PoseProvider` is the single integration point that supplies the viewer's
eye position, in world units relative to the mirror axis (the same frame
as `EYE` in main.py). `ManualPoseProvider` moves the eye with the keyboard;
`TrackedPoseProvider` in `tracking.py` supplies the same interface from
the fisheye camera face tracker. The screen <-> world mapping helpers below
remain available for providers that work in screen pixels.
"""

import math

import pyray as pr

MANUAL_STEP_PX = 10.0       # eye movement per keypress frame, screen pixels
MANUAL_STEP_PX_FAST = 40.0  # ... with SHIFT held
MANUAL_STEP_Y = 0.05        # height step, world units
MANUAL_STEP_Y_FAST = 0.2    # ... with SHIFT held


class PoseProvider:
    """Source of the viewer's eye position.

    `update` receives the current real-mode screen mapping so providers
    can translate input into world space; `get_eye` returns the eye
    (x, y, z) or None when no valid pose is available (e.g. a tracker
    that has lost its target).
    """

    def update(self, s, cx, cy):
        """Per-frame input hook; default no-op."""

    def get_eye(self):
        """Current eye position (x, y, z) or None."""
        raise NotImplementedError

    def get_status(self):
        """Optional status snapshot for the HUD; None for simple providers."""
        return None

    def close(self):
        """Optional cleanup hook (camera/thread release)."""


def world_to_screen(p, s, cx, cy):
    """Real-mode mapping: world point -> (px, py) screen coordinates.

    `s` is the signed pixels-per-unit scale (negative when the painting
    is flipped 180 deg). Height (p[1]) has no screen mapping.
    """
    return (cx + p[0] * s, cy + p[2] * s)


def screen_to_world_xz(px, py, s, cx, cy):
    """Inverse of `world_to_screen` for the horizontal plane."""
    return ((px - cx) / s, (py - cy) / s)


class ManualPoseProvider(PoseProvider):
    """Keyboard-controlled eye for real-mirror mode.

    IJKL move the eye in the screen plane (so the on-screen target marker
    follows the keys regardless of the painting flip), U/O change the
    height and H resets to the start position. SHIFT moves faster. The
    eye is clamped to the physically meaningful region: above the table,
    outside the cylinder wall, within a sane distance.
    """

    def __init__(self, start, mirror_r, min_height=0.3, max_height=6.0,
                 max_radius=4.0):
        self.start = tuple(start)
        self.min_height = min_height
        self.max_height = max_height
        self.min_radius = mirror_r + 0.15  # stay outside the cylinder
        self.max_radius = max_radius
        self.eye = [start[0], start[1], start[2]]

    def _clamp(self):
        x, y, z = self.eye
        y = min(self.max_height, max(self.min_height, y))
        rad = math.hypot(x, z)
        if rad < self.min_radius:
            f = self.min_radius / max(rad, 1e-9)
            x, z = x * f, z * f
        elif rad > self.max_radius:
            f = self.max_radius / rad
            x, z = x * f, z * f
        self.eye = [x, y, z]

    def update(self, s, cx, cy):
        px, py = world_to_screen(self.eye, s, cx, cy)
        step = (MANUAL_STEP_PX_FAST if pr.is_key_down(pr.KEY_LEFT_SHIFT)
                else MANUAL_STEP_PX)
        if pr.is_key_down(pr.KEY_J):
            px -= step
        if pr.is_key_down(pr.KEY_L):
            px += step
        if pr.is_key_down(pr.KEY_I):
            py -= step
        if pr.is_key_down(pr.KEY_K):
            py += step
        x, z = screen_to_world_xz(px, py, s, cx, cy)
        self.eye[0], self.eye[2] = x, z

        step_y = (MANUAL_STEP_Y_FAST if pr.is_key_down(pr.KEY_LEFT_SHIFT)
                  else MANUAL_STEP_Y)
        if pr.is_key_down(pr.KEY_U):
            self.eye[1] += step_y
        if pr.is_key_down(pr.KEY_O):
            self.eye[1] -= step_y
        if pr.is_key_pressed(pr.KEY_H):
            self.eye = list(self.start)
        self._clamp()

    def get_eye(self):
        return tuple(self.eye)

    def set_eye(self, eye):
        """Move the simulated eye (used when switching from tracking)."""
        self.eye = [float(c) for c in eye]
        self._clamp()
