"""One-off benchmark: immediate-mode triangle throughput + solver speed.

Run with the project venv:  ../fyp-prototype/bin/python bench.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyray as pr  # noqa: E402

from main import solve_anamorphic  # noqa: E402

EYE = (0.0, 2.2, 2.8)
R, H = 0.5, 1.0

# --- solver throughput -------------------------------------------------
n = 5000
pts = [(0.3 * math.cos(i * 0.31), 0.25 + 0.2 * math.sin(i * 0.17),
        0.3 * math.sin(i * 0.37)) for i in range(n)]
t0 = time.perf_counter()
solved = 0
for p in pts:
    if solve_anamorphic(p, EYE, R, H) is not None:
        solved += 1
dt = time.perf_counter() - t0
print(f"solve_anamorphic: {n} calls in {dt*1e3:.1f} ms "
      f"({dt/n*1e6:.2f} us/call, {solved} solved)")

# --- immediate-mode draw throughput ------------------------------------
for ntri in (3000, 6000, 12000):
    pr.init_window(800, 600, f"bench {ntri}")
    pr.set_target_fps(0)  # uncapped: measure raw throughput
    cam = pr.Camera3D((0.0, 1.5, 3.0), (0.0, 0.2, 0.0), (0.0, 1.0, 0.0),
                      55.0, pr.CAMERA_PERSPECTIVE)
    tris = []
    for i in range(ntri):
        x = (i % 100) * 0.05 - 2.5
        z = (i // 100) * 0.05
        y = 0.001
        tris.append(((x, y, z), (x + 0.04, y, z), (x, y, z + 0.04)))
    frames = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0 and not pr.window_should_close():
        pr.begin_drawing()
        pr.clear_background((0, 0, 0, 255))
        pr.begin_mode_3d(cam)
        for a, b, c in tris:
            pr.draw_triangle_3d(a, b, c, (95, 165, 240, 255))
        pr.end_mode_3d()
        pr.end_drawing()
        frames += 1
    elapsed = time.perf_counter() - t0
    print(f"draw: {ntri} tris/frame -> {frames / elapsed:.0f} fps "
          f"({elapsed * 1000 / frames:.1f} ms/frame)")
    pr.close_window()
