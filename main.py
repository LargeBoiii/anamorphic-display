"""
FYP prototype: cylindrical-mirror anamorphosis with a free camera
(raylib 6 / pyray).

Scene
-----
* A flat plane lying on its side like a monitor (screen facing up): dark
  glass surface, faint pixel grid, bezel.
* A chrome cylinder ("mirror") standing in the middle of the plane.
* A test model (slowly spinning) anamorphically distorted onto the
  monitor plane so that its reflection in the cylinder, seen from the
  fixed design viewpoint (marked with a yellow dot), looks like the
  model itself standing on the flat plane at the centre of the mirror.

Math
----
For each virtual cube point V and the fixed eye E the mirror point M on
the cylinder (radius r, height h, axis +Y) is chosen so that:

  * V, M, E are collinear     -> the eye sees the image of V at M
  * D, M, E' are collinear    -> law of reflection, where E' is E mirrored
                                 across the cylinder tangent plane at M
                                 and D is the floor point on the monitor
                                 plane (y = 0) that must be painted there.

The first condition is a sinusoid with closed-form roots:

    g(psi) = A cos(psi) + B sin(psi) + C
    psi    = phi +- acos(-C/R),   R = sqrt(A^2 + B^2)

The distortion is recomputed every frame while the model spins (the closed
form makes this cheap). In the 3D preview it is always derived for the
fixed eye E: moving the camera never changes the anamorphic transform.
In real-mirror mode the eye itself is movable, and the transform is
recomputed for the current viewer position.

Controls
--------
  WASD          move around
  Q / E         move down / up
  SHIFT         move faster
  right-drag    look around
  F             snap back to the design viewpoint
  G             toggle the ghost (target) model
  SPACE         pause / resume the spin
  1 - 7         swap the projected model (monkey, teapot, cube,
                sphere, pyramid, human, minifig)
  M             toggle real-mirror mode: paint only, for a physical
                chrome cylinder standing on the screen. [ ] zoom the
                painting, arrow keys nudge it, R resets it, F flips it
                180 deg, IJKL move the viewing eye in the screen plane,
                U/O raise/lower the eye, H resets it to the design
                viewpoint; T toggles between manual eye control and
                camera face tracking
  ESC           quit
"""

import math
import os
import time

import numpy as np
import pyray as pr

from models import load_models
from pose import ManualPoseProvider, world_to_screen

try:
    from tracking import CameraCalibration, TrackedPoseProvider
    _TRACKING_IMPORT_ERROR = ""
except Exception as _exc:  # keep the prototype usable without CV deps
    CameraCalibration = None
    TrackedPoseProvider = None
    _TRACKING_IMPORT_ERROR = str(_exc)


# Guard against running with an old/unrelated pyray binding: this project
# needs raylib 6 (venv: fyp-prototype/bin/python main.py).
if not hasattr(pr, "set_config_flags"):
    raise SystemExit(
        "Incompatible pyray/raylib found. Run with the project venv:\n"
        "    fyp-prototype/bin/python main.py"
    )

# ---------------------------------------------------------------- scene size
SCREEN_W, SCREEN_H = 1280, 720

MIRROR_R = 0.5          # mirror radius (1 world unit = 6 cm; radius = 3 cm)
MIRROR_H = 12.5 / 6.0   # mirror height (12.5 cm tall physical cylinder)
EYE = (0.0, 2.2, 2.8)   # fixed design viewpoint of the anamorphosis

MON_W, MON_D = 9.6, 5.4  # monitor plane: width (x) x depth (z), top at y = 0

SPIN_DEG_S = 40.0        # spin speed of the model, degrees per second

FACE_N = 12              # quad grid samples per side (faces > FACE_THRESH)
TRI_N = 3                # triangle subdivision level (faces > FACE_THRESH)
EDGE_S = 48              # edge polyline samples (edges > EDGE_POLY_THRESH)
FACE_THRESH = 0.15       # faces larger than this get subdivided
EDGE_POLY_THRESH = 0.3   # edges longer than this are drawn as sampled curves
EYE_RECOMPUTE_EPS = 0.02  # deadband for eye-driven projection updates

# ----------------------------------------------------------------- geometry
def solve_anamorphic(v, eye, r, h):
    """Map virtual point V to (M, D).

    M: point on the mirror wall where the reflection happens.
    D: distorted image point on the monitor plane (y = 0).
    Returns None if V cannot be seen reflected from `eye`.
    """
    vx, vy, vz = v
    ex, ey, ez = eye

    # g(psi) = (r cos psi - ex)(vz - ez) - (r sin psi - ez)(vx - ex) = 0
    #        = A cos psi + B sin psi + C
    a = r * (vz - ez)
    b = -r * (vx - ex)
    c = ez * (vx - ex) - ex * (vz - ez)
    rr = math.hypot(a, b)
    if rr < 1e-12 or abs(c / rr) > 1.0:
        return None
    phi = math.atan2(b, a)
    ac = math.acos(max(-1.0, min(1.0, -c / rr)))

    for psi in (phi + ac, phi - ac):
        cp, sp = math.cos(psi), math.sin(psi)
        mx, mz = r * cp, r * sp

        # M = E + lam * (V - E)  with lam in (0, 1): V beyond M seen from E
        if abs(vx - ex) > 1e-9:
            lam = (mx - ex) / (vx - ex)
        elif abs(vz - ez) > 1e-9:
            lam = (mz - ez) / (vz - ez)
        else:
            continue
        if not 1e-6 < lam < 1.0:
            continue
        my = ey + lam * (vy - ey)
        if not 0.0 <= my <= h:
            continue

        # E' = mirror image of the eye across the tangent plane at M
        e_perp = (ex * cp + ez * sp) - r
        ep = (ex - 2.0 * e_perp * cp, ey, ez - 2.0 * e_perp * sp)

        # D: ray through M and E' hits the floor y = 0 behind M
        denom = ep[1] - my
        if abs(denom) < 1e-9:
            continue
        u = -my / denom
        d = (mx + u * (ep[0] - mx), 0.0, mz + u * (ep[2] - mz))
        if math.hypot(d[0], d[2]) <= r + 1e-9:
            continue  # hidden under the mirror footprint

        # light path D -> M must not pass through the cylinder interior
        ux, uz = mx - d[0], mz - d[2]
        a2 = ux * ux + uz * uz
        if a2 > 1e-12:
            b2 = 2.0 * (d[0] * ux + d[2] * uz)
            c2 = d[0] * d[0] + d[2] * d[2] - r * r
            dsc = b2 * b2 - 4.0 * a2 * c2
            if dsc >= 0.0:
                sq = math.sqrt(dsc)
                t1 = (-b2 - sq) / (2.0 * a2)
                t2 = (-b2 + sq) / (2.0 * a2)
                other = t1 if abs(t2 - 1.0) < abs(t1 - 1.0) else t2
                if 1e-6 < other < 1.0 - 1e-6:
                    continue
        return (mx, my, mz), d
    return None


def bilinear(p00, p10, p11, p01, u, v):
    return tuple(
        p00[i] * (1 - u) * (1 - v) + p10[i] * u * (1 - v)
        + p11[i] * u * v + p01[i] * (1 - u) * v
        for i in range(3)
    )


def lerp3(p, q, t):
    return tuple(p[i] + (q[i] - p[i]) * t for i in range(3))


def dist3(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
                     + (p[2] - q[2]) ** 2)


def rot_y(p, angle):
    """Rotate a point about the +Y axis (leaves the height unchanged)."""
    c, s = math.cos(angle), math.sin(angle)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def triangle_normal(p1, p2, p3):
    u = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    v = (p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2])
    n = (u[1] * v[2] - u[2] * v[1],
         u[2] * v[0] - u[0] * v[2],
         u[0] * v[1] - u[1] * v[0])
    length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (n[0] / length, n[1] / length, n[2] / length)


LIGHT = (0.45, 0.85, 0.40)  # fixed light direction for the flat shading


def shade(base, n, ambient, diffuse):
    if n[1] < 0.0:  # double-sided: make the normal point up-ish
        n = (-n[0], -n[1], -n[2])
    d = max(0.0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2])
    b = ambient + diffuse * d
    return (min(255, int(base[0] * b)),
            min(255, int(base[1] * b)),
            min(255, int(base[2] * b)),
            255)


FLOOR_Y = 0.0025                # lift the drawing above the screen plane
EDGE_Y = 0.006
MIRROR_SCALE_FACE = 1.002       # draw reflection just outside the wall
GHOST_BASE = (0, 210, 130)      # solid ghost fill colour
MIRROR_SCALE_EDGE = 1.005


def compute_anamorphic(mesh, eye, r, h, yaw=0.0):
    """Anamorphically project an arbitrary mesh (floor painting + mirror
    image). Works for any triangle/quad/n-gon soup: straight edges do not
    map to straight edges under this transform, so faces larger than
    `FACE_THRESH` are subdivided, while small faces are projected
    vertex-by-vertex (each unique vertex is solved once and cached).

    `yaw` rotates the virtual mesh about +Y; the transform is always
    derived for the fixed `eye`.
    """
    verts = mesh.vertices
    if yaw:
        verts = [rot_y(p, yaw) for p in verts]

    solved = {}

    def solve_ref(ref):
        if isinstance(ref, int):
            if ref not in solved:
                solved[ref] = solve_anamorphic(verts[ref], eye, r, h)
            return solved[ref]
        return solve_anamorphic(ref, eye, r, h)

    floor_tris, mirror_tris = [], []

    def add_solved(sa, sb, sc, base_color, mirror_color):
        if sa is None or sb is None or sc is None:
            return
        d1, d2, d3 = sa[1], sb[1], sc[1]
        floor_tris.append((d1, d2, d3,
                           shade(base_color,
                                 triangle_normal(d1, d2, d3), 0.42, 0.58)))
        m1, m2, m3 = sa[0], sb[0], sc[0]
        mirror_tris.append((m1, m2, m3,
                            shade(mirror_color,
                                  triangle_normal(m1, m2, m3), 0.38, 0.50)))

    def add_refs(a, b, c, base_color, mirror_color):
        add_solved(solve_ref(a), solve_ref(b), solve_ref(c),
                   base_color, mirror_color)

    def emit_tri(i0, i1, i2, base_color, mirror_color):
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        if max(dist3(p0, p1), dist3(p1, p2), dist3(p2, p0)) <= FACE_THRESH:
            add_refs(i0, i1, i2, base_color, mirror_color)
            return
        grid = []
        for j in range(TRI_N + 1):
            v = j / TRI_N
            row = []
            for i in range(TRI_N + 1 - j):
                u = i / TRI_N
                w = 1.0 - u - v
                pt = (w * p0[0] + u * p1[0] + v * p2[0],
                      w * p0[1] + u * p1[1] + v * p2[1],
                      w * p0[2] + u * p1[2] + v * p2[2])
                row.append(solve_anamorphic(pt, eye, r, h))
            grid.append(row)
        for j in range(TRI_N):
            for i in range(TRI_N - j):
                add_solved(grid[j][i], grid[j][i + 1], grid[j + 1][i],
                           base_color, mirror_color)
                if i < TRI_N - j - 1:
                    add_solved(grid[j][i + 1], grid[j + 1][i + 1],
                               grid[j + 1][i], base_color, mirror_color)

    def emit_quad(i0, i1, i2, i3, base_color, mirror_color):
        p0, p1, p2, p3 = verts[i0], verts[i1], verts[i2], verts[i3]
        if max(dist3(p0, p1), dist3(p1, p2),
               dist3(p2, p3), dist3(p3, p0)) <= FACE_THRESH:
            add_refs(i0, i1, i2, base_color, mirror_color)
            add_refs(i0, i2, i3, base_color, mirror_color)
            return
        sols = {}
        for j in range(FACE_N + 1):
            for i in range(FACE_N + 1):
                sols[(i, j)] = solve_anamorphic(
                    bilinear(p0, p1, p2, p3, i / FACE_N, j / FACE_N),
                    eye, r, h)
        for j in range(FACE_N):
            for i in range(FACE_N):
                add_solved(sols[(i, j)], sols[(i + 1, j)],
                           sols[(i + 1, j + 1)], base_color, mirror_color)
                add_solved(sols[(i, j)], sols[(i + 1, j + 1)],
                           sols[(i, j + 1)], base_color, mirror_color)

    face_items = list(enumerate(mesh.faces))
    if mesh.face_colors is not None:
        # Coloured faces can overlap in the projection (front/back of the
        # head, an arm in front of the torso). Draw far faces first so the
        # nearest face from the viewing eye wins the painter's order.
        def face_depth(item):
            face = item[1]
            n = len(face)
            cx = sum(verts[i][0] for i in face) / n
            cy = sum(verts[i][1] for i in face) / n
            cz = sum(verts[i][2] for i in face) / n
            return ((cx - eye[0]) ** 2 + (cy - eye[1]) ** 2
                    + (cz - eye[2]) ** 2)
        face_items.sort(key=face_depth, reverse=True)

    for fi, face in face_items:
        base_color, mirror_color = mesh.face_paint(fi)
        n = len(face)
        if n == 3:
            emit_tri(*face, base_color, mirror_color)
        elif n == 4:
            emit_quad(*face, base_color, mirror_color)
        else:
            for k in range(1, n - 1):  # fan-triangulate larger n-gons
                emit_tri(face[0], face[k], face[k + 1],
                         base_color, mirror_color)

    floor_edges, mirror_edges = [], []
    # wireframe edges only for sparse meshes: dense triangle meshes are
    # already outlined by their shaded triangles, and drawing thousands of
    # extra line segments per frame is not worth it
    if len(mesh.edges) <= 1200:
        for a, b in mesh.edges:
            pa, pb = verts[a], verts[b]
            if dist3(pa, pb) <= EDGE_POLY_THRESH:
                sa, sb = solve_ref(a), solve_ref(b)
                if sa is not None and sb is not None:
                    floor_edges.append([sa[1], sb[1]])
                    mirror_edges.append([sa[0], sb[0]])
                continue
            fl, ml = [], []
            for i in range(EDGE_S + 1):
                sol = solve_anamorphic(lerp3(pa, pb, i / EDGE_S), eye, r, h)
                if sol is None:
                    continue
                fl.append(sol[1])
                ml.append(sol[0])
            if len(fl) >= 2:
                floor_edges.append(fl)
                mirror_edges.append(ml)

    extent = 0.0  # farthest painted point from the mirror axis
    for tri in floor_tris:
        for p in tri[:3]:
            extent = max(extent, math.hypot(p[0], p[2]))
    for poly in floor_edges:
        for p in poly:
            extent = max(extent, math.hypot(p[0], p[2]))

    return {"floor_tris": floor_tris, "mirror_tris": mirror_tris,
            "floor_edges": floor_edges, "mirror_edges": mirror_edges,
            "verts": verts, "edges": mesh.edges, "extent": extent}


def fit_real_scale(data):
    """Pixels per world unit that fits the painting on the screen with a
    margin, for real-mirror mode."""
    extent = data.get("extent", 2.0)
    fit = min(pr.get_screen_width(), pr.get_screen_height())
    return max(10.0, (fit / 2.0 - 80.0) / max(extent, 1e-6))


# --------------------------------------------------- fast floor-projection
# Real-mirror mode only draws the floor painting, and the eye changes every
# frame while tracking.  The topology below is built once per mesh in local
# coordinates and rotated without rebuilding; each eye update then solves
# all sample points with NumPy in one pass.
def _solve_anamorphic_many(points, eye, r, h):
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return (np.zeros((0, 3)), np.zeros((0, 3)),
                np.zeros(0, dtype=bool))
    vx, vy, vz = pts[:, 0], pts[:, 1], pts[:, 2]
    ex, ey, ez = eye
    out_m = np.zeros((len(pts), 3), dtype=float)
    out_d = np.zeros((len(pts), 3), dtype=float)
    out_valid = np.zeros(len(pts), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = r * (vz - ez)
        b = -r * (vx - ex)
        c = ez * (vx - ex) - ex * (vz - ez)
        rr = np.hypot(a, b)
        safe_rr = np.where(rr > 1e-12, rr, 1.0)
        base_valid = (rr >= 1e-12) & (np.abs(c) <= rr)
        phi = np.arctan2(b, a)
        ac = np.arccos(np.clip(-c / safe_rr, -1.0, 1.0))
        use_x = np.abs(vx - ex) > 1e-9
        use_z = (~use_x) & (np.abs(vz - ez) > 1e-9)
        denx = np.where(use_x, vx - ex, 1.0)
        denz = np.where(use_z, vz - ez, 1.0)
        for sign in (1.0, -1.0):
            psi = phi + sign * ac
            cp = np.cos(psi)
            sp = np.sin(psi)
            mx = r * cp
            mz = r * sp
            lam = np.where(use_x, (mx - ex) / denx, (mz - ez) / denz)
            valid = (base_valid & (use_x | use_z)
                     & (lam > 1e-6) & (lam < 1.0))
            my = ey + lam * (vy - ey)
            valid &= (my >= 0.0) & (my <= h)
            e_perp = (ex * cp + ez * sp) - r
            epx = ex - 2.0 * e_perp * cp
            epz = ez - 2.0 * e_perp * sp
            denom = ey - my
            safe_denom = np.where(np.abs(denom) >= 1e-9, denom, 1.0)
            u = -my / safe_denom
            dx = mx + u * (epx - mx)
            dz = mz + u * (epz - mz)
            valid &= np.abs(denom) >= 1e-9
            valid &= np.hypot(dx, dz) > r + 1e-9
            ux, uz = mx - dx, mz - dz
            a2 = ux * ux + uz * uz
            b2 = 2.0 * (dx * ux + dz * uz)
            c2 = dx * dx + dz * dz - r * r
            dsc = b2 * b2 - 4.0 * a2 * c2
            safe_a2 = np.where(a2 > 1e-12, a2, 1.0)
            sq = np.sqrt(np.maximum(dsc, 0.0))
            t1 = (-b2 - sq) / (2.0 * safe_a2)
            t2 = (-b2 + sq) / (2.0 * safe_a2)
            other = np.where(np.abs(t2 - 1.0) < np.abs(t1 - 1.0), t1, t2)
            blocked = ((a2 > 1e-12) & (dsc >= 0.0)
                       & (other > 1e-6) & (other < 1.0 - 1e-6))
            valid &= ~blocked
            take = valid & (~out_valid)
            if np.any(take):
                out_m[take, 0] = mx[take]
                out_m[take, 1] = my[take]
                out_m[take, 2] = mz[take]
                out_d[take, 0] = dx[take]
                out_d[take, 1] = 0.0
                out_d[take, 2] = dz[take]
                out_valid |= take
    return out_m, out_d, out_valid


class _FloorTopology:
    __slots__ = ("points", "palette", "tri_indices", "tri_color_idx",
                 "face_start", "face_end", "face_centroids", "colored",
                 "edge_flat_idx", "edge_ranges", "verts", "edges")

    def __init__(self):
        self.points = np.zeros((0, 3), dtype=float)
        self.palette = np.zeros((0, 3), dtype=float)
        self.tri_indices = np.zeros((0, 3), dtype=np.int32)
        self.tri_color_idx = np.zeros(0, dtype=np.int32)
        self.face_start = np.zeros(0, dtype=np.int32)
        self.face_end = np.zeros(0, dtype=np.int32)
        self.face_centroids = np.zeros((0, 3), dtype=float)
        self.colored = False
        self.edge_flat_idx = np.zeros(0, dtype=np.int32)
        self.edge_ranges = []
        self.verts = []
        self.edges = []


_FLOOR_TOPOLOGY_CACHE = {}


def _floor_topology(mesh):
    key = id(mesh)
    topo = _FLOOR_TOPOLOGY_CACHE.get(key)
    if topo is not None:
        return topo
    # Topology is built in mesh-local coordinates.  Rotation preserves all
    # edge lengths used by the subdivision thresholds, so spinning only
    # rotates the cached sample points instead of rebuilding the mesh.
    verts = list(mesh.vertices)
    points = list(verts)
    tris = []
    tri_colors = []
    palette = []
    palette_map = {}

    def color_index(color):
        if color in palette_map:
            return palette_map[color]
        idx = len(palette)
        palette_map[color] = idx
        palette.append(color)
        return idx

    def add_point(pt):
        points.append(pt)
        return len(points) - 1

    def add_tri(a, b, c, ci):
        tris.append((a, b, c))
        tri_colors.append(ci)

    face_start = [0] * len(mesh.faces)
    face_end = [0] * len(mesh.faces)
    face_centroids = []

    for fi, face in enumerate(mesh.faces):
        face_start[fi] = len(tris)
        base_color, _ = mesh.face_paint(fi)
        ci = color_index(tuple(base_color))
        nv = len(face)
        c_x = sum(verts[i][0] for i in face) / nv
        c_y = sum(verts[i][1] for i in face) / nv
        c_z = sum(verts[i][2] for i in face) / nv
        face_centroids.append((c_x, c_y, c_z))

        if nv == 3:
            emit_verts = [face]
            kinds = ["tri"]
        elif nv == 4:
            emit_verts = [face]
            kinds = ["quad"]
        else:
            emit_verts = [(face[0], face[k], face[k + 1])
                          for k in range(1, nv - 1)]
            kinds = ["tri"] * len(emit_verts)

        for verts_ref, kind in zip(emit_verts, kinds):
            if kind == "tri":
                i0, i1, i2 = verts_ref
                p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                if max(dist3(p0, p1), dist3(p1, p2),
                       dist3(p2, p0)) <= FACE_THRESH:
                    add_tri(i0, i1, i2, ci)
                    continue
                grid = []
                for j in range(TRI_N + 1):
                    v = j / TRI_N
                    row = []
                    for i in range(TRI_N + 1 - j):
                        u = i / TRI_N
                        w = 1.0 - u - v
                        pt = (w * p0[0] + u * p1[0] + v * p2[0],
                              w * p0[1] + u * p1[1] + v * p2[1],
                              w * p0[2] + u * p1[2] + v * p2[2])
                        row.append(add_point(pt))
                    grid.append(row)
                for j in range(TRI_N):
                    for i in range(TRI_N - j):
                        add_tri(grid[j][i], grid[j][i + 1],
                                grid[j + 1][i], ci)
                        if i < TRI_N - j - 1:
                            add_tri(grid[j][i + 1], grid[j + 1][i + 1],
                                    grid[j + 1][i], ci)
            else:
                i0, i1, i2, i3 = verts_ref
                p0, p1, p2, p3 = (verts[i0], verts[i1],
                                  verts[i2], verts[i3])
                if max(dist3(p0, p1), dist3(p1, p2),
                       dist3(p2, p3), dist3(p3, p0)) <= FACE_THRESH:
                    add_tri(i0, i1, i2, ci)
                    add_tri(i0, i2, i3, ci)
                    continue
                grid = [[0] * (FACE_N + 1) for _ in range(FACE_N + 1)]
                for j in range(FACE_N + 1):
                    for i in range(FACE_N + 1):
                        pt = bilinear(p0, p1, p2, p3,
                                      i / FACE_N, j / FACE_N)
                        grid[i][j] = add_point(pt)
                for j in range(FACE_N):
                    for i in range(FACE_N):
                        add_tri(grid[i][j], grid[i + 1][j],
                                grid[i + 1][j + 1], ci)
                        add_tri(grid[i][j], grid[i + 1][j + 1],
                                grid[i][j + 1], ci)
        face_end[fi] = len(tris)

    edge_indices = []
    edge_ranges = []
    if len(mesh.edges) <= 1200:
        for a, b in mesh.edges:
            pa, pb = verts[a], verts[b]
            start = len(edge_indices)
            if dist3(pa, pb) <= EDGE_POLY_THRESH:
                edge_indices.extend((a, b))
            else:
                edge_indices.extend(
                    add_point(lerp3(pa, pb, i / EDGE_S))
                    for i in range(EDGE_S + 1))
            edge_ranges.append((start, len(edge_indices)))

    topo = _FloorTopology()
    topo.points = np.asarray(points, dtype=float)
    topo.palette = np.asarray(palette, dtype=float)
    topo.tri_indices = np.asarray(tris, dtype=np.int32)
    topo.tri_color_idx = np.asarray(tri_colors, dtype=np.int32)
    topo.face_start = np.asarray(face_start, dtype=np.int32)
    topo.face_end = np.asarray(face_end, dtype=np.int32)
    topo.face_centroids = np.asarray(face_centroids, dtype=float)
    topo.colored = mesh.face_colors is not None
    topo.edge_flat_idx = np.asarray(edge_indices, dtype=np.int32)
    topo.edge_ranges = edge_ranges
    topo.verts = verts
    topo.edges = mesh.edges
    _FLOOR_TOPOLOGY_CACHE[key] = topo
    if len(_FLOOR_TOPOLOGY_CACHE) > 6:
        _FLOOR_TOPOLOGY_CACHE.pop(next(iter(_FLOOR_TOPOLOGY_CACHE)))
    return topo


def compute_floor_painting(mesh, eye, r, h, yaw=0.0):
    """Fast floor-only projection used by real-mirror mode."""
    topo = _floor_topology(mesh)
    pts = topo.points
    face_centroids = topo.face_centroids
    verts = topo.verts
    if yaw:
        c, s = math.cos(yaw), math.sin(yaw)
        pts = np.empty_like(topo.points)
        pts[:, 0] = topo.points[:, 0] * c + topo.points[:, 2] * s
        pts[:, 1] = topo.points[:, 1]
        pts[:, 2] = -topo.points[:, 0] * s + topo.points[:, 2] * c
        if topo.colored and len(face_centroids):
            face_centroids = np.empty_like(topo.face_centroids)
            face_centroids[:, 0] = (topo.face_centroids[:, 0] * c
                                    + topo.face_centroids[:, 2] * s)
            face_centroids[:, 1] = topo.face_centroids[:, 1]
            face_centroids[:, 2] = (-topo.face_centroids[:, 0] * s
                                    + topo.face_centroids[:, 2] * c)
        verts = [rot_y(p, yaw) for p in verts]
    _m, d, valid = _solve_anamorphic_many(pts, eye, r, h)
    tri_idx = topo.tri_indices
    color_idx = topo.tri_color_idx
    if topo.colored and len(tri_idx):
        dist2 = np.sum((face_centroids - np.asarray(eye)) ** 2,
                       axis=1)
        face_order = sorted(range(len(dist2)),
                            key=lambda fi: dist2[fi], reverse=True)
        order = []
        for fi in face_order:
            start, end = int(topo.face_start[fi]), int(topo.face_end[fi])
            if end > start:
                order.extend(range(start, end))
        order = np.asarray(order, dtype=np.int32)
        tri_idx = tri_idx[order]
        color_idx = color_idx[order]
    valid_tris = valid[tri_idx].all(axis=1)
    floor_xz = []
    floor_colors = []
    extent = 0.0
    if np.any(valid_tris):
        chosen = tri_idx[valid_tris]
        d3 = d[chosen]  # (K, 3, 3)
        base = topo.palette[color_idx[valid_tris]]
        ux = d3[:, 1, 0] - d3[:, 0, 0]
        uy = d3[:, 1, 1] - d3[:, 0, 1]
        uz = d3[:, 1, 2] - d3[:, 0, 2]
        vx = d3[:, 2, 0] - d3[:, 0, 0]
        vy = d3[:, 2, 1] - d3[:, 0, 1]
        vz = d3[:, 2, 2] - d3[:, 0, 2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = np.sqrt(nx * nx + ny * ny + nz * nz)
        degenerate = length < 1e-9
        inv = np.where(degenerate, 0.0, 1.0 / np.maximum(length, 1e-12))
        nx *= inv
        ny *= inv
        nz *= inv
        if np.any(degenerate):
            nx[degenerate] = 0.0
            ny[degenerate] = 1.0
            nz[degenerate] = 0.0
        down = ny < 0.0
        nx[down] = -nx[down]
        ny[down] = -ny[down]
        nz[down] = -nz[down]
        lx, ly, lz = LIGHT
        light = np.maximum(0.0, nx * lx + ny * ly + nz * lz)
        bright = 0.42 + 0.58 * light
        rgb = np.minimum(255, (base * bright[:, None]).astype(np.int64))
        rgb = rgb.astype(np.uint8)
        floor_xz = d3[:, :, [0, 2]].ravel().tolist()
        floor_colors = [(r_, g_, b_, 255)
                        for r_, g_, b_ in rgb.tolist()]
        extent = float(np.max(np.hypot(d3[:, :, 0], d3[:, :, 2])))

    floor_edges = []
    if len(topo.edge_flat_idx):
        flat_pts = d[topo.edge_flat_idx]
        flat_valid = valid[topo.edge_flat_idx]
        flat_list = flat_pts.tolist()
        flat_valid_list = flat_valid.tolist()
        if any(flat_valid_list):
            ext = float(np.max(np.hypot(flat_pts[flat_valid, 0],
                                        flat_pts[flat_valid, 2])))
            if ext > extent:
                extent = ext
        prefix = [0] * (len(flat_valid_list) + 1)
        running = 0
        for idx, ok in enumerate(flat_valid_list):
            if ok:
                running += 1
            prefix[idx + 1] = running
        for start, end in topo.edge_ranges:
            count = prefix[end] - prefix[start]
            if count >= 2:
                seg = flat_list[start:end]
                if count == end - start:
                    floor_edges.append(seg)
                else:
                    floor_edges.append([
                        pt for pt, ok in
                        zip(seg, flat_valid_list[start:end]) if ok])

    return {"floor_tris_xz": floor_xz, "floor_tri_colors": floor_colors,
            "mirror_tris": [], "floor_edges": floor_edges,
            "mirror_edges": [], "verts": verts, "edges": topo.edges,
            "extent": extent}




# ---------------------------------------------------------------- textures
def make_screen_texture(w=512, h=288):
    """Dark monitor glass: pixel grid, faint windows, bezel."""
    img = pr.gen_image_color(w, h, (12, 16, 26, 255))
    step = 16
    for x in range(0, w, step):          # vertical grid lines
        for y in range(h):
            pr.image_draw_pixel(img, x, y, (18, 23, 35, 255))
    for y in range(0, h, step):          # horizontal grid lines
        for x in range(w):
            pr.image_draw_pixel(img, x, y, (18, 23, 35, 255))
    # a couple of "windows" so it reads as a desktop screen
    pr.image_draw_rectangle(img, 48, 36, 200, 130, (17, 22, 34, 255))
    pr.image_draw_rectangle(img, 52, 40, 192, 122, (24, 30, 44, 255))
    pr.image_draw_rectangle(img, 272, 60, 180, 150, (17, 22, 34, 255))
    pr.image_draw_rectangle(img, 276, 64, 172, 142, (24, 30, 44, 255))
    # bezel border
    pr.image_draw_rectangle_lines_ex(img, pr.Rectangle(3, 3, w - 6, h - 6),
                                     6, (44, 50, 66, 255))
    texture = pr.load_texture_from_image(img)
    pr.unload_image(img)
    return texture


def make_chrome_texture(w=256, h=256):
    """Vertical stripes + bright streaks: chrome-tube look."""
    img = pr.gen_image_color(w, h, (255, 255, 255, 255))
    for y in range(h):
        vv = y / (h - 1)
        rim = 1.0 - 0.28 * abs(2.0 * vv - 1.0)  # darken toward top/bottom
        for x in range(w):
            u = x / (w - 1)
            val = (0.40 + 0.16 * math.cos(2.0 * math.pi * 3.0 * u)
                   + 0.10 * math.cos(2.0 * math.pi * 6.0 * u + 1.1))
            val += 0.50 * math.exp(-((u - 0.22) / 0.05) ** 2)
            val += 0.32 * math.exp(-((u - 0.72) / 0.045) ** 2)
            val *= rim
            val = max(0.0, min(1.0, val))
            pr.image_draw_pixel(img, x, y,
                                (int(232 * val), int(238 * val),
                                 int(255 * val), 255))
    texture = pr.load_texture_from_image(img)
    pr.unload_image(img)
    return texture


# ---------------------------------------------------------------- camera
class FlyCamera:
    """Free-fly camera: WASD/QE movement, right-button drag look."""

    def __init__(self, position, target, fovy=55.0):
        self.home_pos = position
        self.home_target = target
        self.fovy = fovy
        self.reset()

    def reset(self):
        self.pos = list(self.home_pos)
        f = self._norm(tuple(t - s for s, t in
                             zip(self.home_pos, self.home_target)))
        self.yaw = math.atan2(f[0], f[2])
        self.pitch = math.asin(f[1])

    @staticmethod
    def _norm(v):
        length = math.sqrt(sum(x * x for x in v))
        return tuple(x / length for x in v)

    def forward(self):
        cp = math.cos(self.pitch)
        return (cp * math.sin(self.yaw), math.sin(self.pitch),
                cp * math.cos(self.yaw))

    def right(self):
        return (-math.cos(self.yaw), 0.0, math.sin(self.yaw))

    def update(self):
        dt = pr.get_frame_time()
        speed = 12.0 if pr.is_key_down(pr.KEY_LEFT_SHIFT) else 4.0
        f, r = self.forward(), self.right()

        if pr.is_key_down(pr.KEY_W):
            self.pos = [self.pos[i] + f[i] * speed * dt for i in range(3)]
        if pr.is_key_down(pr.KEY_S):
            self.pos = [self.pos[i] - f[i] * speed * dt for i in range(3)]
        if pr.is_key_down(pr.KEY_A):
            self.pos = [self.pos[i] - r[i] * speed * dt for i in range(3)]
        if pr.is_key_down(pr.KEY_D):
            self.pos = [self.pos[i] + r[i] * speed * dt for i in range(3)]
        if pr.is_key_down(pr.KEY_E):
            self.pos[1] += speed * dt
        if pr.is_key_down(pr.KEY_Q):
            self.pos[1] -= speed * dt

        if pr.is_mouse_button_down(pr.MOUSE_BUTTON_RIGHT):
            delta = pr.get_mouse_delta()
            self.yaw -= delta.x * 0.0032
            self.pitch = max(-1.53, min(1.53, self.pitch - delta.y * 0.0032))

        if pr.is_key_pressed(pr.KEY_F):
            self.reset()

    def camera3d(self):
        f = self.forward()
        target = (self.pos[0] + f[0], self.pos[1] + f[1], self.pos[2] + f[2])
        return pr.Camera3D(tuple(self.pos), target, (0.0, 1.0, 0.0),
                           self.fovy, pr.CAMERA_PERSPECTIVE)


# ------------------------------------------------------------------- main
def main():
    pr.set_config_flags(pr.FLAG_WINDOW_RESIZABLE)
    pr.init_window(SCREEN_W, SCREEN_H,
                   "FYP: cylindrical-mirror anamorphosis")
    pr.set_target_fps(60)

    # --- models (swap with the number keys) -------------------------------
    models = load_models()
    print("test models - press the number key to project:")
    for key in sorted(models):
        m, _ = models[key]
        print(f"  [{key}] {m.name:8s}  {len(m.vertices):5d} verts  "
              f"{len(m.faces):5d} faces  {len(m.edges):5d} edges")
    current = 3                 # start on the cube, like the original
    mesh, yaw0 = models[current]
    angle = yaw0
    data = compute_anamorphic(mesh, EYE, MIRROR_R, MIRROR_H, angle)
    print(f"projecting '{mesh.name}': {len(data['floor_tris'])} floor "
          f"triangles, {len(data['mirror_tris'])} mirror triangles "
          f"(viewpoint {EYE}, spin {SPIN_DEG_S} deg/s)")
    pr.set_window_title(
        f"FYP: cylindrical-mirror anamorphosis - {mesh.name}")

    # --- monitor plane: textured screen on a slab -------------------------
    screen_tex = make_screen_texture()
    screen_model = pr.load_model_from_mesh(
        pr.gen_mesh_plane(MON_W, MON_D, 1, 1))
    pr.set_material_texture(screen_model.materials[0],
                            pr.MATERIAL_MAP_ALBEDO, screen_tex)

    # --- mirror: chrome-textured cylinder ---------------------------------
    chrome_tex = make_chrome_texture()
    mirror_model = pr.load_model_from_mesh(
        pr.gen_mesh_cylinder(MIRROR_R, MIRROR_H, 48))
    pr.set_material_texture(mirror_model.materials[0],
                            pr.MATERIAL_MAP_ALBEDO, chrome_tex)

    camera = FlyCamera(EYE, (0.0, 0.45, 0.0))
    show_ghost = False
    spin = 0.0          # accumulated spin angle, degrees
    spin_paused = False

    # real-mirror mode state: painting only, for a physical cylinder
    # standing on the screen (scale = pixels per world unit). `real_flip`
    # rotates the painting 180 deg so the viewer stands at the top (hinge)
    # edge of the screen, away from the laptop's keyboard.
    real_mode = False
    real_scale = 200.0
    real_off = [0.0, 0.0]
    real_flip = True

    # viewer pose: the eye the anamorphosis is currently computed for.
    # ManualPoseProvider is the keyboard fallback; TrackedPoseProvider uses
    # the fisheye camera when tracking is available.
    manual_pose = ManualPoseProvider(EYE, MIRROR_R)
    tracked_pose = None
    use_tracking = False
    tracking_error = ""
    pose = manual_pose
    data_eye = EYE
    data_floor_only = False
    real_s = 0.0
    real_cx = 0.0
    real_cy = 0.0

    def project_data(eye, ang):
        nonlocal data_floor_only
        data_floor_only = real_mode
        if real_mode:
            return compute_floor_painting(mesh, eye, MIRROR_R, MIRROR_H, ang)
        return compute_anamorphic(mesh, eye, MIRROR_R, MIRROR_H, ang)

    def open_preview():
        if tracked_pose is None:
            return False
        if tracked_pose.preview_open:
            return True
        ok = tracked_pose.start_preview()
        if ok:
            try:
                pr.set_window_focused()
            except Exception:
                pass
        return ok

    def close_preview():
        if tracked_pose is not None:
            tracked_pose.stop_preview()

    def ensure_tracking():
        nonlocal tracked_pose, use_tracking, tracking_error, pose
        if tracked_pose is not None and tracked_pose.available:
            pose = tracked_pose
            use_tracking = True
            return True
        if TrackedPoseProvider is None:
            tracking_error = _TRACKING_IMPORT_ERROR or "tracking unavailable"
            print(f"camera tracking unavailable: {tracking_error}")
            return False
        try:
            calib = CameraCalibration.load()
            tracked_pose = TrackedPoseProvider(calib)
        except Exception as exc:
            tracking_error = str(exc)
            tracked_pose = None
            print(f"camera tracking unavailable: {tracking_error}")
            return False
        if not tracked_pose.available:
            tracking_error = tracked_pose.error or "camera unavailable"
            print(f"camera tracking unavailable: {tracking_error}")
            tracked_pose.close()
            tracked_pose = None
            return False
        tracking_error = ""
        pose = tracked_pose
        use_tracking = True
        dev = getattr(getattr(tracked_pose, "_stream", None),
                      "device_path", None)
        print(f"camera face tracking enabled ({dev or 'camera'}); "
              f"circle={tuple(round(v, 3) for v in calib.circle_center)} "
              f"r={calib.circle_radius:.3f} fov={calib.fov_deg:.0f} "
              f"yaw={calib.yaw_deg:.0f}")
        open_preview()
        return True

    def stop_tracking():
        nonlocal tracked_pose, use_tracking, pose
        close_preview()
        if tracked_pose is not None:
            tracked_pose.close()
            tracked_pose = None
        use_tracking = False
        pose = manual_pose

    # optional capture mode: FYP_SHOTS=1 renders every model for a moment
    # from the design viewpoint and saves a screenshot of each
    shots = os.environ.get("FYP_SHOTS")
    shot_keys = list(models) if shots else None
    shot_idx = 0
    shot_frame = 0
    if shot_keys is not None:
        show_ghost = True
        spin_paused = True  # capture every model in its base pose
        current = shot_keys[0]
        mesh, yaw0 = models[current]
        angle = yaw0
        data = compute_anamorphic(mesh, EYE, MIRROR_R, MIRROR_H, angle)
        camera.reset()
        print("capture mode: rendering each model from the design viewpoint")
        for key in shot_keys:
            m, y0 = models[key]
            t0 = time.perf_counter()
            d = compute_anamorphic(m, EYE, MIRROR_R, MIRROR_H, y0)
            print(f"  compute {m.name:8s}: {len(d['floor_tris'])} floor tris, "
                  f"{(time.perf_counter() - t0) * 1e3:6.1f} ms")

    while not pr.window_should_close():
        camera.update()
        if pr.is_key_pressed(pr.KEY_G):
            show_ghost = not show_ghost
        if pr.is_key_pressed(pr.KEY_SPACE):
            spin_paused = not spin_paused
        for key in models:  # keys 1-7 -> raylib KEY_ONE..KEY_SEVEN
            if pr.is_key_pressed(pr.KEY_ZERO + key):
                current = key
                mesh, yaw0 = models[current]
                spin = 0.0
                angle = yaw0
                spin_paused = True  # show the base pose; SPACE resumes the spin
                data = project_data(data_eye, angle)
                pr.set_window_title(
                    f"FYP: cylindrical-mirror anamorphosis - {mesh.name}")
                print(f"model -> '{mesh.name}' ({len(mesh.vertices)} verts, "
                      f"{len(mesh.faces)} faces)")
        if pr.is_key_pressed(pr.KEY_M):
            real_mode = not real_mode
            if real_mode:
                data = project_data(data_eye, angle)
                real_scale = fit_real_scale(data)
                real_off = [0.0, 0.0]
                ensure_tracking()
                peye = pose.get_eye() or data_eye
                print(f"real-mirror mode: scale {real_scale:.0f} px/unit, "
                      f"footprint radius {MIRROR_R * real_scale:.0f} px, "
                      f"eye {peye[2] * real_scale:.0f} px in front, "
                      f"{peye[1] * real_scale:.0f} px above the screen")
            else:
                camera.reset()
                stop_tracking()
                if data_eye != EYE or data_floor_only:
                    data_eye = EYE  # 3D preview always shows the fixed eye
                    data = project_data(data_eye, angle)
        if real_mode:
            if pr.is_key_pressed(pr.KEY_P):
                if tracked_pose is not None and tracked_pose.preview_open:
                    close_preview()
                else:
                    open_preview()
            if pr.is_key_pressed(pr.KEY_T):
                if use_tracking:
                    manual_pose.set_eye(data_eye)
                    use_tracking = False
                    pose = manual_pose
                    print("eye control -> manual")
                elif ensure_tracking():
                    print("eye control -> camera face tracking")
            if pr.is_key_pressed(pr.KEY_LEFT_BRACKET):
                real_scale *= 0.95
            if pr.is_key_pressed(pr.KEY_RIGHT_BRACKET):
                real_scale *= 1.05
            step = 4.0 if pr.is_key_down(pr.KEY_LEFT_SHIFT) else 1.0
            if pr.is_key_down(pr.KEY_LEFT):
                real_off[0] -= step
            if pr.is_key_down(pr.KEY_RIGHT):
                real_off[0] += step
            if pr.is_key_down(pr.KEY_UP):
                real_off[1] -= step
            if pr.is_key_down(pr.KEY_DOWN):
                real_off[1] += step
            if pr.is_key_pressed(pr.KEY_R):
                real_scale = fit_real_scale(data)
                real_off = [0.0, 0.0]
            if pr.is_key_pressed(pr.KEY_F):
                real_flip = not real_flip

            # move the viewing eye (screen-plane steps so the marker moves
            # the way the keys feel, whatever the flip) and recompute the
            # painting whenever the eye changed
            real_s = real_scale * (-1.0 if real_flip else 1.0)
            real_cx = pr.get_screen_width() / 2.0 + real_off[0]
            real_cy = pr.get_screen_height() / 2.0 + real_off[1]
            pose.update(real_s, real_cx, real_cy)
            eye = pose.get_eye()
            if eye is not None and any(
                    abs(a - b) > EYE_RECOMPUTE_EPS
                    for a, b in zip(eye, data_eye)):
                data_eye = eye
                data = project_data(data_eye, angle)
        if not spin_paused:
            spin += pr.get_frame_time() * SPIN_DEG_S
            new_angle = yaw0 + math.radians(spin)
            if abs(new_angle - angle) > 1e-9:
                angle = new_angle
                data = project_data(data_eye, angle)

        pr.begin_drawing()
        if real_mode:
            # ---- real-mirror mode: only the anamorphic painting, sized so
            # the empty centre matches the physical cylinder on the screen
            pr.clear_background((10, 12, 16, 255))
            cx = real_cx
            cy = real_cy
            s = real_s
            xz = data["floor_tris_xz"]
            for idx, color in enumerate(data["floor_tri_colors"]):
                j = idx * 6
                pr.draw_triangle(
                    (cx + xz[j] * s, cy + xz[j + 1] * s),
                    (cx + xz[j + 2] * s, cy + xz[j + 3] * s),
                    (cx + xz[j + 4] * s, cy + xz[j + 5] * s), color)
            for poly in data["floor_edges"]:
                for k in range(len(poly) - 1):
                    pr.draw_line(int(cx + poly[k][0] * s),
                                 int(cy + poly[k][2] * s),
                                 int(cx + poly[k + 1][0] * s),
                                 int(cy + poly[k + 1][2] * s),
                                 (80, 100, 130, 255))
            footprint = MIRROR_R * real_scale
            pr.draw_circle_lines(int(cx), int(cy), footprint,
                                 (80, 96, 118, 255))
            pr.draw_line(int(cx - 14), int(cy), int(cx + 14), int(cy),
                         (80, 96, 118, 255))
            pr.draw_line(int(cx), int(cy - 14), int(cx), int(cy + 14),
                         (80, 96, 118, 255))

            # target marker: where the viewer's head must sit in the
            # screen plane (height shown in the HUD); yellow to match the
            # design-viewpoint dot of the 3D preview
            eye_px, eye_py = world_to_screen(data_eye, s, cx, cy)
            pr.draw_circle_lines(int(eye_px), int(eye_py), 12,
                                 (255, 214, 51, 255))
            pr.draw_circle(int(eye_px), int(eye_py), 2.0,
                           (255, 214, 51, 255))
            pr.draw_line(int(eye_px - 18), int(eye_py),
                         int(eye_px + 18), int(eye_py), (255, 214, 51, 255))
            pr.draw_line(int(eye_px), int(eye_py - 18),
                         int(eye_px), int(eye_py + 18), (255, 214, 51, 255))
            pr.draw_fps(10, 10)
            pr.draw_text("REAL-MIRROR MODE (M returns to the 3D preview)",
                         10, 34, 20, (255, 214, 51, 255))
            side = ("screen-top edge toward you" if real_flip
                    else "screen-bottom edge toward you")
            pr.draw_text(f"lay the screen flat, {side}; "
                         f"cylinder on the centre circle",
                         10, 56, 20, (200, 205, 215, 255))
            pr.draw_text(f"scale {real_scale:.0f} px/unit | [ ] zoom | "
                         f"arrows nudge | R reset | F flip",
                         10, 78, 20, (200, 205, 215, 255))
            pr.draw_text("IJKL move | U/O height | H reset eye | "
                         "T tracking | P camera", 10, 100, 20,
                         (200, 205, 215, 255))
            pr.draw_text(f"mirror footprint radius {footprint:.0f} px",
                         10, 122, 20, (200, 205, 215, 255))
            pr.draw_text(f"eye (world): x {data_eye[0]:+.2f}  "
                         f"z {data_eye[2]:+.2f}  y {data_eye[1]:+.2f}",
                         10, 144, 20, (200, 205, 215, 255))
            pr.draw_text(f"put head at {eye_px:.0f}, {eye_py:.0f} px | "
                         f"height {data_eye[1] * real_scale:.0f} px above "
                         f"screen",
                         10, 166, 20, (255, 214, 51, 255))
            pr.draw_text(f"model: {mesh.name} | SPACE spin | 1-7 model",
                         10, 188, 20, (200, 205, 215, 255))
            tracking_line = "tracking: MANUAL | T camera tracking"
            tracking_col = (200, 205, 215, 255)
            if use_tracking and tracked_pose is not None:
                st = pose.get_status() or {}
                state = str(st.get("state", "searching"))
                if state == "tracking":
                    tracking_line = (
                        f"tracking: TRACKING  conf {st.get('score', 0.0):.2f}"
                        f"  cam {st.get('camera_fps', 0.0):.0f} fps | T manual")
                    tracking_col = (120, 235, 150, 255)
                elif state == "holding":
                    tracking_line = (
                        f"tracking: HOLDING  conf {st.get('score', 0.0):.2f}"
                        f" | T manual")
                    tracking_col = (255, 214, 51, 255)
                elif state == "unavailable":
                    err = str(st.get("error") or tracking_error or "camera")
                    tracking_line = f"tracking: UNAVAILABLE ({err[:46]})"
                    tracking_col = (235, 120, 120, 255)
                else:
                    tracking_line = (
                        f"tracking: SEARCHING  cam "
                        f"{st.get('camera_fps', 0.0):.0f} fps | T manual")
                    tracking_col = (255, 214, 51, 255)
            elif tracking_error:
                tracking_line = f"tracking: UNAVAILABLE ({tracking_error[:46]})"
                tracking_col = (235, 120, 120, 255)
            pr.draw_text(tracking_line, 10, 210, 20, tracking_col)
        else:
            pr.clear_background((17, 19, 24, 255))
            pr.begin_mode_3d(camera.camera3d())

            # room floor under the monitor
            pr.draw_plane((0.0, -0.12, 0.0), (60.0, 60.0), (24, 26, 31, 255))

            # monitor slab + screen plane (y = 0)
            pr.draw_cube((0.0, -0.035, 0.0), MON_W, 0.07, MON_D,
                         (28, 31, 38, 255))
            pr.draw_model(screen_model, (0.0, 0.0, 0.0), 1.0, pr.WHITE)
            # standby LED on the monitor bezel
            pr.draw_sphere((MON_W / 2 - 0.08, 0.008, MON_D / 2 - 0.08), 0.022,
                           (60, 255, 120, 255))

            # anamorphic model painted on the monitor
            for p1, p2, p3, color in data["floor_tris"]:
                pr.draw_triangle_3d(
                    (p1[0], FLOOR_Y, p1[2]), (p2[0], FLOOR_Y, p2[2]),
                    (p3[0], FLOOR_Y, p3[2]), color)
            for poly in data["floor_edges"]:
                for k in range(len(poly) - 1):
                    pr.draw_line_3d((poly[k][0], EDGE_Y, poly[k][2]),
                                    (poly[k + 1][0], EDGE_Y, poly[k + 1][2]),
                                    (18, 30, 52, 255))

            # bezel outline around the screen edge
            hw, hd = MON_W / 2, MON_D / 2
            pr.draw_line_3d((-hw, EDGE_Y, -hd), (hw, EDGE_Y, -hd),
                            (90, 100, 125, 255))
            pr.draw_line_3d((hw, EDGE_Y, -hd), (hw, EDGE_Y, hd),
                            (90, 100, 125, 255))
            pr.draw_line_3d((hw, EDGE_Y, hd), (-hw, EDGE_Y, hd),
                            (90, 100, 125, 255))
            pr.draw_line_3d((-hw, EDGE_Y, hd), (-hw, EDGE_Y, -hd),
                            (90, 100, 125, 255))

            # the mirror cylinder
            pr.draw_model(mirror_model, (0.0, 0.0, 0.0), 1.0, pr.WHITE)

            # model reflection drawn on the mirror wall (correct from EYE)
            for p1, p2, p3, color in data["mirror_tris"]:
                pr.draw_triangle_3d(
                    (p1[0] * MIRROR_SCALE_FACE, p1[1],
                     p1[2] * MIRROR_SCALE_FACE),
                    (p2[0] * MIRROR_SCALE_FACE, p2[1],
                     p2[2] * MIRROR_SCALE_FACE),
                    (p3[0] * MIRROR_SCALE_FACE, p3[1],
                     p3[2] * MIRROR_SCALE_FACE),
                    color)
            for poly in data["mirror_edges"]:
                for k in range(len(poly) - 1):
                    pr.draw_line_3d(
                        (poly[k][0] * MIRROR_SCALE_EDGE, poly[k][1],
                         poly[k][2] * MIRROR_SCALE_EDGE),
                        (poly[k + 1][0] * MIRROR_SCALE_EDGE, poly[k + 1][1],
                         poly[k + 1][2] * MIRROR_SCALE_EDGE),
                        (205, 220, 245, 255))

            # mirror base ring and top rim
            pr.draw_cylinder((0.0, 0.014, 0.0), MIRROR_R + 0.035,
                             MIRROR_R + 0.035, 0.028, 64, (200, 205, 215, 255))
            pr.draw_cylinder((0.0, MIRROR_H - 0.008, 0.0), MIRROR_R + 0.012,
                             MIRROR_R + 0.012, 0.016, 64, (175, 180, 190, 255))

            # reference: centre axis of the mirror
            pr.draw_line_3d((0.0, -0.02, 0.0), (0.0, MIRROR_H + 0.4, 0.0),
                            (80, 86, 100, 255))

            # design viewpoint marker + sight line
            pr.draw_sphere(EYE, 0.045, (255, 214, 51, 255))
            pr.draw_line_3d(EYE, (0.0, MIRROR_H * 0.85, 0.0),
                            (140, 120, 40, 255))

            pr.end_mode_3d()

            # ghost (target) model shown where the reflection makes it
            # appear; projected to screen space after the 3D pass so it
            # draws on top of the mirror without touching the rlgl state.
            # Faces are filled back-to-front with opaque paint (painter's
            # algorithm), so the model reads as a solid and the back never
            # shows through the front.
            if show_ghost:
                cam = camera.camera3d()
                fwd = camera.forward()
                cpos = tuple(camera.pos)
                pts = []
                for vert in data["verts"]:
                    to_cam = (vert[0] - camera.pos[0],
                              vert[1] - camera.pos[1],
                              vert[2] - camera.pos[2])
                    if sum(to_cam[i] * fwd[i] for i in range(3)) < 0.0:
                        pts.append(None)  # behind the camera plane
                    else:
                        pts.append(pr.get_world_to_screen(vert, cam))
                order = []
                for fi, face in enumerate(mesh.faces):
                    nv = len(face)
                    if nv < 3 or any(pts[i] is None for i in face):
                        continue
                    cx = sum(data["verts"][i][0] for i in face) / nv
                    cy = sum(data["verts"][i][1] for i in face) / nv
                    cz = sum(data["verts"][i][2] for i in face) / nv
                    order.append(((cpos[0] - cx) ** 2 + (cpos[1] - cy) ** 2
                                  + (cpos[2] - cz) ** 2, fi))
                order.sort(reverse=True)  # farthest faces first
                for _, fi in order:
                    face = mesh.faces[fi]
                    nv = len(face)
                    nrm = triangle_normal(data["verts"][face[0]],
                                          data["verts"][face[1]],
                                          data["verts"][face[2]])
                    col = shade(GHOST_BASE, nrm, 0.35, 0.65)
                    poly = [pts[i] for i in face]
                    for k in range(1, nv - 1):
                        pr.draw_triangle(poly[0], poly[k], poly[k + 1], col)

            pr.draw_fps(10, 10)
            pr.draw_text("WASD move | Q/E down/up | SHIFT faster | RMB-drag look",
                         10, 34, 18, (200, 205, 215, 255))
            pr.draw_text("F viewpoint | G ghost | SPACE spin | 1-7 model | "
                         "M real mirror",
                         10, 54, 18, (200, 205, 215, 255))
            pr.draw_text("1 monkey | 2 teapot | 3 cube | 4 sphere | "
                         "5 pyramid | 6 human | 7 minifig",
                         10, 76, 18, (200, 205, 215, 255))
            pr.draw_text(f"model: {mesh.name}", 10, 96, 18, (255, 214, 51, 255))
        pr.end_drawing()

        # capture mode bookkeeping (after drawing so the shot is complete)
        if shot_keys is not None:
            shot_frame += 1
            if shot_frame >= 90:
                path = f"shots/{shot_idx + 1:02d}_{mesh.name}.png"
                pr.take_screenshot(path)
                print(f"captured {path} ({pr.get_fps():.0f} fps)")
                shot_idx += 1
                shot_frame = 0
                if shot_idx >= len(shot_keys):
                    print("capture mode done")
                    break
                current = shot_keys[shot_idx]
                mesh, yaw0 = models[current]
                spin = 0.0
                angle = yaw0
                data = compute_anamorphic(mesh, EYE, MIRROR_R, MIRROR_H,
                                          angle)
                camera.reset()
    close_preview()
    if tracked_pose is not None:
        tracked_pose.close()
    pr.unload_texture(screen_tex)
    pr.unload_texture(chrome_tex)
    pr.unload_model(screen_model)
    pr.unload_model(mirror_model)
    pr.close_window()


if __name__ == "__main__":
    main()