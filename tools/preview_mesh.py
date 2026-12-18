"""Preview a loaded model's raw mesh from a 3/4 view (no anamorphosis).

    fyp-prototype/bin/python tools/preview_mesh.py [key] [out.png]

Default key 2 = teapot. Screenshots go to `shots/`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyray as pr  # noqa: E402

from models import load_models  # noqa: E402

KEY = int(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT = sys.argv[2] if len(sys.argv) > 2 else None

mesh, _ = load_models()[KEY]
out = OUT or f"shots/{KEY:02d}_{mesh.name}_mesh.png"
os.makedirs(os.path.dirname(out), exist_ok=True)

pr.init_window(800, 600, f"mesh preview: {mesh.name}")
camera = pr.Camera3D((1.0, 0.7, 0.9), (0.0, 0.2, 0.0), (0.0, 1.0, 0.0),
                     45.0, pr.CAMERA_PERSPECTIVE)

frame = 0
while not pr.window_should_close():
    pr.begin_drawing()
    pr.clear_background((38, 40, 46, 255))
    pr.begin_mode_3d(camera)
    pr.draw_grid(20, 0.5)
    for fi, face in enumerate(mesh.faces):
        pts = [mesh.vertices[i] for i in face]
        base, _ = mesh.face_paint(fi)
        for k in range(1, len(pts) - 1):
            pr.draw_triangle_3d(pts[0], pts[k], pts[k + 1],
                                (*base, 255))
    for a, b in mesh.edges:
        pr.draw_line_3d(mesh.vertices[a], mesh.vertices[b],
                        (25, 27, 33, 255))
    pr.end_mode_3d()
    pr.draw_text(f"{mesh.name}: {len(mesh.vertices)} verts, "
                 f"{len(mesh.faces)} faces", 10, 10, 20, (255, 255, 255, 255))
    pr.end_drawing()
    frame += 1
    if frame >= 90:
        pr.take_screenshot(out)
        print(f"captured {out}")
        break

pr.close_window()
