"""3D model library for the cylindrical-mirror anamorphosis prototype.

Everything the projection needs from a model is a plain `Mesh`:

  * vertices  - list of (x, y, z) tuples
  * faces     - list of index tuples; triangles, quads and larger n-gons
                are all supported
  * edges     - unique undirected vertex-index pairs (built automatically)

Procedural meshes are built directly (cube, pyramid, sphere, lego
minifigure). Arbitrary OBJ files can be loaded with `load_obj` (used for
the monkey head, the Utah teapot and the human figure). A mesh can also
carry a solid colour per face for multi-coloured procedural models. The
projection in `main.py` never assumes anything about a specific model,
so any OBJ dropped into `models_data/` can be tested the same way.
"""
import math
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "models_data")

# ------------------------------------------------------------------ Mesh
def _lighten(color, amount=0.35):
    return tuple(min(255, int(c + (255 - c) * amount)) for c in color)


class Mesh:
    __slots__ = ("name", "vertices", "faces", "edges", "base", "mirror",
                 "face_colors", "face_mirrors")

    def __init__(self, name, vertices, faces, base, mirror,
                 face_colors=None):
        self.name = name
        self.vertices = [tuple(v) for v in vertices]
        self.faces = [tuple(f) for f in faces]
        self.edges = build_edges(self.faces)
        self.base = tuple(base)      # painted color on the monitor
        self.mirror = tuple(mirror)  # color of the reflection on the wall
        if face_colors is None:
            self.face_colors = None
            self.face_mirrors = None
        else:
            if len(face_colors) != len(self.faces):
                raise ValueError("face_colors must have one entry per face")
            self.face_colors = [tuple(c) for c in face_colors]
            self.face_mirrors = [_lighten(c) for c in self.face_colors]

    def face_paint(self, index):
        """(monitor_color, mirror_color) for a face."""
        if self.face_colors is None:
            return self.base, self.mirror
        return self.face_colors[index], self.face_mirrors[index]


def build_edges(faces):
    """Unique undirected edges shared by the faces."""
    seen = set()
    edges = []
    for face in faces:
        n = len(face)
        for k in range(n):
            a, b = face[k], face[(k + 1) % n]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key not in seen:
                seen.add(key)
                edges.append(key)
    return edges


# ------------------------------------------------------------------ OBJ
def load_obj(path, max_verts=None):
    """Minimal Wavefront OBJ reader: positions + faces (v/vt/vn format,
    negative indices, triangles/quads/n-gons). Returns (vertices, faces).
    If `max_verts` is set, very dense meshes are simplified first with a
    vertex-clustering pass so they stay interactive.
    """
    vertices = []
    faces = []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]),
                                 float(parts[3])))
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(vertices) + i)
                faces.append(tuple(idx))
    if max_verts is not None and len(vertices) > max_verts:
        vertices, faces = simplify(vertices, faces, max_verts)
    return vertices, faces


def simplify(vertices, faces, max_verts):
    """Coarse vertex-clustering decimation until <= max_verts remain."""
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    span = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
                     + (max(zs) - min(zs)) ** 2)
    cell = span / 80.0
    for _ in range(20):
        out_v, out_f = _cluster(vertices, faces, cell)
        if len(out_v) <= max_verts:
            return out_v, out_f
        cell *= 1.7
    return out_v, out_f


def _cluster(vertices, faces, cell):
    grid = {}
    for i, (x, y, z) in enumerate(vertices):
        key = (math.floor(x / cell), math.floor(y / cell),
               math.floor(z / cell))
        grid.setdefault(key, []).append(i)
    remap = {}
    new_vertices = []
    for idxs in grid.values():
        n = len(idxs)
        new_vertices.append(tuple(sum(vertices[i][k] for i in idxs) / n
                                  for k in range(3)))
        new_idx = len(new_vertices) - 1
        for i in idxs:
            remap[i] = new_idx
    new_faces = []
    seen = set()
    for face in faces:
        mf = tuple(remap[i] for i in face)
        if len(set(mf)) < 3:
            continue
        if mf in seen:
            continue
        seen.add(mf)
        new_faces.append(mf)
    return new_vertices, new_faces


# ------------------------------------------------------------- normalize
def normalize(mesh, height):
    """Scale the mesh so it is `height` tall, stand it on y = 0 and centre
    it over the mirror axis. Modifies vertices in place."""
    vs = mesh.vertices
    ys = [v[1] for v in vs]
    xs = [v[0] for v in vs]
    zs = [v[2] for v in vs]
    lo, hi = min(ys), max(ys)
    if hi <= lo:
        return mesh
    s = height / (hi - lo)
    cx = (min(xs) + max(xs)) * 0.5
    cz = (min(zs) + max(zs)) * 0.5
    mesh.vertices = [((x - cx) * s, (y - lo) * s, (z - cz) * s)
                     for x, y, z in vs]
    return mesh


# ------------------------------------------------------------ procedural
def make_cube(half=0.25, base=0.0, top=0.5):
    """Unit-ish cube: the same geometry the prototype always used."""
    corners = [
        (-half, base, -half), (half, base, -half),
        (half, base, half), (-half, base, half),
        (-half, top, -half), (half, top, -half),
        (half, top, half), (-half, top, half),
    ]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (2, 6, 7, 3),
             (0, 4, 5, 1), (3, 7, 4, 0), (1, 5, 6, 2)]
    return corners, faces


def make_pyramid(half=0.25, top=0.5):
    """Square pyramid standing on its base."""
    corners = [
        (-half, 0.0, -half), (half, 0.0, -half),
        (half, 0.0, half), (-half, 0.0, half),
        (0.0, top, 0.0),
    ]
    faces = [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    return corners, faces


def make_sphere(radius=0.25, lon=24, lat=16):
    """UV sphere centred at (0, radius, 0), quads + triangle caps."""
    cy = radius
    vertices = [(0.0, 0.0, 0.0), (0.0, 2.0 * radius, 0.0)]  # poles
    rings = []
    for j in range(1, lat):
        phi = j / lat * math.pi
        y = cy - radius * math.cos(phi)
        rr = radius * math.sin(phi)
        ring = []
        for i in range(lon):
            th = i / lon * 2.0 * math.pi
            ring.append((rr * math.cos(th), y, rr * math.sin(th)))
        rings.append(ring)
    for ring in rings:
        vertices.extend(ring)
    faces = []
    # quads between neighbouring rings
    for j in range(len(rings) - 1):
        a, b = rings[j], rings[j + 1]
        off_a = 2 + j * lon
        off_b = 2 + (j + 1) * lon
        for i in range(lon):
            faces.append((off_a + i, off_a + (i + 1) % lon,
                          off_b + (i + 1) % lon, off_b + i))
    # caps
    top, bottom = 1, 0
    off_bottom = 2
    off_top = 2 + (len(rings) - 1) * lon
    for i in range(lon):
        faces.append((bottom, off_bottom + i, off_bottom + (i + 1) % lon))
        faces.append((top, off_top + (i + 1) % lon, off_top + i))
    return vertices, faces


def _add_box(verts, faces, colors, bottom, top, y0, y1, color,
             nx=1, ny=1, nz=1):
    """Axis-aligned box or frustum, optionally split into a quad grid.

    `bottom` and `top` are (x0, x1, z0, z1) extents at y0 and y1. Splitting
    keeps face edges short so the projection does not subdivide large flat
    sides.
    """
    xb0, xb1, zb0, zb1 = bottom
    xt0, xt1, zt0, zt1 = top
    off = len(verts)

    def vid(ix, iy, iz):
        return off + iy * (nx + 1) * (nz + 1) + ix * (nz + 1) + iz

    for iy in range(ny + 1):
        t = iy / ny
        y = y0 + (y1 - y0) * t
        x0 = xb0 + (xt0 - xb0) * t
        x1 = xb1 + (xt1 - xb1) * t
        z0 = zb0 + (zt0 - zb0) * t
        z1 = zb1 + (zt1 - zb1) * t
        for ix in range(nx + 1):
            x = x0 + (x1 - x0) * ix / nx
            for iz in range(nz + 1):
                z = z0 + (z1 - z0) * iz / nz
                verts.append((x, y, z))

    def quad(a, b, c, d):
        faces.append((a, b, c, d))
        colors.append(color)

    for ix in range(nx):
        for iz in range(nz):
            quad(vid(ix, 0, iz), vid(ix + 1, 0, iz),
                 vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1))
            quad(vid(ix, ny, iz), vid(ix, ny, iz + 1),
                 vid(ix + 1, ny, iz + 1), vid(ix + 1, ny, iz))
    for ix in range(nx):
        for iy in range(ny):
            quad(vid(ix, iy, nz), vid(ix + 1, iy, nz),
                 vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz))
            quad(vid(ix, iy, 0), vid(ix, iy + 1, 0),
                 vid(ix + 1, iy + 1, 0), vid(ix + 1, iy, 0))
    for iy in range(ny):
        for iz in range(nz):
            quad(vid(nx, iy, iz), vid(nx, iy + 1, iz),
                 vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1))
            quad(vid(0, iy, iz), vid(0, iy, iz + 1),
                 vid(0, iy + 1, iz + 1), vid(0, iy + 1, iz))


def _add_lathe(verts, faces, colors, profile, segments, color,
               cx=0.0, cz=0.0):
    """Vertical surface of revolution from a bottom-to-top (y, radius)
    profile, closed with flat caps."""
    rings = []
    for y, radius in profile:
        off = len(verts)
        for i in range(segments):
            th = i / segments * 2.0 * math.pi
            verts.append((cx + radius * math.cos(th), y,
                          cz + radius * math.sin(th)))
        rings.append(off)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((a + i, b + i, b + j, a + j))
            colors.append(color)
    faces.append(tuple(rings[0] + i for i in range(segments)))
    colors.append(color)
    faces.append(tuple(rings[-1] + i for i in range(segments - 1, -1, -1)))
    colors.append(color)


def _add_tube(verts, faces, colors, p0, p1, r0, r1, segments, color):
    """Cylinder/frustum between two arbitrary points."""
    ax = tuple(p1[k] - p0[k] for k in range(3))
    length = math.sqrt(sum(c * c for c in ax))
    if length < 1e-9:
        return
    ax = tuple(c / length for c in ax)
    ref = (0.0, 1.0, 0.0) if abs(ax[1]) < 0.9 else (1.0, 0.0, 0.0)
    ux = ax[1] * ref[2] - ax[2] * ref[1]
    uy = ax[2] * ref[0] - ax[0] * ref[2]
    uz = ax[0] * ref[1] - ax[1] * ref[0]
    ul = math.sqrt(ux * ux + uy * uy + uz * uz)
    u = (ux / ul, uy / ul, uz / ul)
    v = (ax[1] * u[2] - ax[2] * u[1],
         ax[2] * u[0] - ax[0] * u[2],
         ax[0] * u[1] - ax[1] * u[0])
    off_a = len(verts)
    for i in range(segments):
        th = i / segments * 2.0 * math.pi
        c, s = math.cos(th), math.sin(th)
        verts.append(tuple(p0[k] + r0 * (u[k] * c + v[k] * s)
                           for k in range(3)))
    off_b = len(verts)
    for i in range(segments):
        th = i / segments * 2.0 * math.pi
        c, s = math.cos(th), math.sin(th)
        verts.append(tuple(p1[k] + r1 * (u[k] * c + v[k] * s)
                           for k in range(3)))
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((off_a + i, off_a + j, off_b + j, off_b + i))
        colors.append(color)
    faces.append(tuple(off_a + i for i in range(segments - 1, -1, -1)))
    colors.append(color)
    faces.append(tuple(off_b + i for i in range(segments)))
    colors.append(color)


def _add_arc_ring(verts, faces, colors, center, r_in, r_out, half_depth,
                  start_deg, end_deg, segments, color):
    """C-shaped clip in the XY plane (a minifigure hand)."""
    cx, cy, cz = center
    off = len(verts)
    for i in range(segments + 1):
        th = math.radians(start_deg + (end_deg - start_deg) * i / segments)
        c, s = math.cos(th), math.sin(th)
        for rad, z in ((r_in, cz - half_depth), (r_out, cz - half_depth),
                       (r_out, cz + half_depth), (r_in, cz + half_depth)):
            verts.append((cx + rad * c, cy + rad * s, z))

    def vid(i, corner):
        return off + i * 4 + corner

    for i in range(segments):
        j = i + 1
        faces.append((vid(i, 3), vid(i, 2), vid(j, 2), vid(j, 3)))
        colors.append(color)
        faces.append((vid(i, 0), vid(j, 0), vid(j, 1), vid(i, 1)))
        colors.append(color)
        faces.append((vid(i, 1), vid(j, 1), vid(j, 2), vid(i, 2)))
        colors.append(color)
        faces.append((vid(i, 0), vid(i, 3), vid(j, 3), vid(j, 0)))
        colors.append(color)
    faces.append((vid(0, 0), vid(0, 1), vid(0, 2), vid(0, 3)))
    colors.append(color)
    faces.append((vid(segments, 3), vid(segments, 2),
                  vid(segments, 1), vid(segments, 0)))
    colors.append(color)


def make_lego_minifig():
    """Blocky lego guy: yellow head and hands, red torso and arms, blue
    hips and legs. Returns (vertices, faces, face_colors)."""
    yellow = (246, 205, 58)
    red = (206, 46, 46)
    blue = (36, 92, 176)
    black = (26, 26, 32)

    verts, faces, colors = [], [], []

    # hips and legs
    _add_box(verts, faces, colors, (-0.62, 0.62, -0.38, 0.38),
             (-0.62, 0.62, -0.38, 0.38), 0.98, 1.20, blue, nx=2)
    for side in (-1.0, 1.0):
        xa, xb = side * 0.07, side * 0.58
        x0, x1 = min(xa, xb), max(xa, xb)
        _add_box(verts, faces, colors, (x0, x1, -0.38, 0.38),
                 (x0, x1, -0.38, 0.38), 0.22, 0.98, blue)
        _add_box(verts, faces, colors, (x0, x1, -0.34, 0.52),
                 (x0, x1, -0.34, 0.52), 0.0, 0.24, blue)

    # torso
    _add_box(verts, faces, colors, (-0.62, 0.62, -0.36, 0.36),
             (-0.75, 0.75, -0.40, 0.40), 1.20, 2.48, red, nx=2, ny=2)

    # neck
    _add_lathe(verts, faces, colors,
               [(2.48, 0.30), (2.62, 0.30)], 12, yellow)

    # head, rounded top and stud
    _add_lathe(verts, faces, colors, [
        (2.62, 0.46), (2.68, 0.52), (3.40, 0.52), (3.48, 0.49),
        (3.53, 0.42), (3.53, 0.28), (3.66, 0.28), (3.69, 0.24),
    ], 20, yellow)

    # eyes and simple smile on the +z face
    for ex in (-0.17, 0.17):
        zf = math.sqrt(0.52 ** 2 - ex ** 2) + 0.025
        _add_box(verts, faces, colors,
                 (ex - 0.045, ex + 0.045, zf - 0.065, zf),
                 (ex - 0.045, ex + 0.045, zf - 0.065, zf),
                 3.12, 3.22, black)
    for sx, sy in ((-0.19, 2.985), (-0.10, 2.935), (0.0, 2.915),
                   (0.10, 2.935), (0.19, 2.985)):
        zf = math.sqrt(0.52 ** 2 - sx ** 2) + 0.025
        _add_box(verts, faces, colors,
                 (sx - 0.055, sx + 0.055, zf - 0.065, zf),
                 (sx - 0.055, sx + 0.055, zf - 0.065, zf),
                 sy - 0.020, sy + 0.020, black)

    # arms and C-shaped hands
    for side in (-1.0, 1.0):
        shoulder = (side * 0.79, 2.30, 0.0)
        elbow = (side * 0.98, 1.93, 0.10)
        wrist = (side * 0.88, 1.72, 0.32)
        _add_tube(verts, faces, colors, shoulder, elbow, 0.16, 0.15, 10, red)
        _add_tube(verts, faces, colors, elbow, wrist, 0.15, 0.14, 10, red)
        if side > 0:
            start, end = 235.0, 485.0   # gap faces the torso
        else:
            start, end = 55.0, 305.0
        _add_arc_ring(verts, faces, colors, (side * 0.86, 1.62, 0.37),
                      0.085, 0.165, 0.075, start, end, 12, yellow)

    return verts, faces, colors


# ------------------------------------------------------- the model zoo
CUBE_YAW = math.pi / 4.0  # cube reads as a diamond, like the prototype
# classic 3/4 pose: spout toward the viewer's left, handle back-right, so the
# teapot reads unambiguously upright from the design viewpoint
TEAPOT_YAW = math.radians(-135.0)

_KEYS = (1, 2, 3, 4, 5, 6, 7)


def load_models():
    """Number-key registry: every model normalized to sit on the monitor
    plane, centred on the mirror axis. Returns {key: (mesh, base_yaw)}."""
    cube = Mesh("cube", *make_cube(), (95, 165, 240), (150, 196, 250))
    pyramid = Mesh("pyramid", *make_pyramid(), (238, 192, 92), (255, 224, 158))
    sphere = Mesh("sphere", *make_sphere(), (110, 214, 148), (164, 236, 192))

    monkey = Mesh("monkey", *load_obj(os.path.join(DATA_DIR, "suzanne.obj")),
                  (208, 148, 92), (232, 190, 148))
    normalize(monkey, 0.5)

    teapot = Mesh("teapot", *load_obj(os.path.join(DATA_DIR, "teapot.obj")),
                  (232, 116, 148), (255, 170, 200))
    normalize(teapot, 0.4)

    human = Mesh("human", *load_obj(os.path.join(DATA_DIR, "human.obj"),
                                    max_verts=700),
                 (152, 142, 232), (198, 192, 252))
    normalize(human, 0.6)

    lego_verts, lego_faces, lego_colors = make_lego_minifig()
    minifig = Mesh("minifig", lego_verts, lego_faces,
                   (206, 46, 46), (236, 125, 125),
                   face_colors=lego_colors)
    normalize(minifig, 0.6)

    return {
        1: (monkey, 0.0),
        2: (teapot, TEAPOT_YAW),
        3: (cube, CUBE_YAW),
        4: (sphere, 0.0),
        5: (pyramid, 0.0),
        6: (human, 0.0),
        7: (minifig, 0.0),
    }
