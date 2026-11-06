"""3D model library for the cylindrical-mirror anamorphosis prototype.

Everything the projection needs from a model is a plain `Mesh`:

  * vertices  - list of (x, y, z) tuples
  * faces     - list of index tuples; triangles, quads and larger n-gons
                are all supported
  * edges     - unique undirected vertex-index pairs (built automatically)

Procedural meshes are built directly (cube, pyramid, sphere). Arbitrary
OBJ files can be loaded with `load_obj` (used for the monkey head, the
Utah teapot and the human figure). The projection in `main.py` never
assumes anything about a specific model, so any OBJ dropped into
`models_data/` can be tested the same way.
"""
import math
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "models_data")

# ------------------------------------------------------------------ Mesh
class Mesh:
    __slots__ = ("name", "vertices", "faces", "edges", "base", "mirror")

    def __init__(self, name, vertices, faces, base, mirror):
        self.name = name
        self.vertices = [tuple(v) for v in vertices]
        self.faces = [tuple(f) for f in faces]
        self.edges = build_edges(self.faces)
        self.base = tuple(base)      # painted color on the monitor
        self.mirror = tuple(mirror)  # color of the reflection on the wall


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


# ------------------------------------------------------- the model zoo
CUBE_YAW = math.pi / 4.0  # cube reads as a diamond, like the prototype
# classic 3/4 pose: spout toward the viewer's left, handle back-right, so the
# teapot reads unambiguously upright from the design viewpoint
TEAPOT_YAW = math.radians(-135.0)

_KEYS = (1, 2, 3, 4, 5, 6)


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

    return {
        1: (monkey, 0.0),
        2: (teapot, TEAPOT_YAW),
        3: (cube, CUBE_YAW),
        4: (sphere, 0.0),
        5: (pyramid, 0.0),
        6: (human, 0.0),
    }
