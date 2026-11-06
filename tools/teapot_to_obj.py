"""Convert the classic GLUT Utah-teapot patch data to an OBJ file.

The teapot in GLUT is defined by 10 bicubic Bezier patches (`patchdata`
indices into `cpdata` control points). GLUT's `teapot()` evaluates each
patch several times with mirrored control nets to build the full object:

    p : raw control net
    q : v-reversed net with y negated
    r : v-reversed net with x negated          (patches 0..5 only)
    s : raw net with x and y negated           (patches 0..5 only)

and then applies  RotX(270 deg) . Scale(0.5) . Translate(0,0,-1.5).
This script replicates that exactly and writes a triangulated OBJ.

Source of the patch data:
    https://raw.githubusercontent.com/markkilgard/glut/master/lib/glut/glut_teapot.c
(the data itself originates from the original SGI OpenGL teapot demo).

Usage:
    fyp-prototype/bin/python tools/teapot_to_obj.py [grid] [out.obj]
"""
import re
import sys

GRID = int(sys.argv[1]) if len(sys.argv) > 1 else 7
OUT = sys.argv[2] if len(sys.argv) > 2 else "models_data/teapot.obj"


def int_rows(text, name):
    """Parse `static const int name[][16] = { {..}, {..}, ... };`"""
    m = re.search(r"static const int %s\[\]\[16\]\s*=\s*\{(.*?)\};" % name,
                  text, re.S)
    if not m:
        raise SystemExit(f"could not find {name} in teapot source")
    return [[int(x) for x in re.findall(r"-?\d+", row)]
            for row in re.findall(r"\{([^}]*)\}", m.group(1), re.S)]


def float_rows(text):
    m = re.search(r"static const float cpdata\[\]\[3\]\s*=\s*\{(.*?)\};",
                  text, re.S)
    if not m:
        raise SystemExit("could not find cpdata in teapot source")
    num = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    return [[float(x) for x in re.findall(num, row)]
            for row in re.findall(r"\{([^}]*)\}", m.group(1), re.S)]


def bernstein(t, i):
    if i == 0:
        return (1.0 - t) ** 3
    if i == 1:
        return 3.0 * t * (1.0 - t) ** 2
    if i == 2:
        return 3.0 * t * t * (1.0 - t)
    return t ** 3


def eval_patch(ctrl, u, v):
    """Bicubic Bezier: ctrl[j][k] with j, k each in 0..3."""
    x = y = z = 0.0
    for j in range(4):
        bu = bernstein(u, j)
        for k in range(4):
            b = bu * bernstein(v, k)
            x += b * ctrl[j][k][0]
            y += b * ctrl[j][k][1]
            z += b * ctrl[j][k][2]
    return (x, y, z)


def world_transform(p):
    """GLUT's teapot model transform: RotX(270) . Scale(0.5) . Translate(-1.5z)."""
    return (0.5 * p[0], 0.5 * (p[2] - 1.5), -0.5 * p[1])


def main():
    text = open("tools/glut_teapot.c").read()
    patches = int_rows(text, "patchdata")
    cp = float_rows(text)
    print(f"parsed {len(patches)} patches, {len(cp)} control points")

    dedupe = {}
    v_out = []

    def vertex(p):
        key = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
        idx = dedupe.get(key)
        if idx is None:
            idx = len(v_out)
            dedupe[key] = idx
            v_out.append(key)
        return idx + 1  # OBJ is 1-based

    faces = []

    def emit_net(net, n):
        ids = [[0] * (n + 1) for _ in range(n + 1)]
        for j in range(n + 1):
            for k in range(n + 1):
                ids[j][k] = vertex(world_transform(
                    eval_patch(net, j / n, k / n)))
        for j in range(n):
            for k in range(n):
                tri1 = (ids[j][k], ids[j + 1][k], ids[j + 1][k + 1])
                tri2 = (ids[j][k], ids[j + 1][k + 1], ids[j][k + 1])
                if len(set(tri1)) == 3:
                    faces.append(tri1)
                if len(set(tri2)) == 3:
                    faces.append(tri2)

    for i, row in enumerate(patches):
        # control nets exactly as GLUT's teapot() builds them
        p = [[cp[row[j * 4 + k]] for k in range(4)] for j in range(4)]
        q = [[list(cp[row[j * 4 + (3 - k)]]) for k in range(4)]
             for j in range(4)]
        for j in range(4):
            for k in range(4):
                q[j][k][1] *= -1.0
        nets = [p, q]
        if i < 6:
            r = [[list(cp[row[j * 4 + (3 - k)]]) for k in range(4)]
                 for j in range(4)]
            s = [[list(cp[row[j * 4 + k]]) for k in range(4)]
                 for j in range(4)]
            for j in range(4):
                for k in range(4):
                    r[j][k][0] *= -1.0
                    s[j][k][0] *= -1.0
                    s[j][k][1] *= -1.0
            nets.extend((r, s))
        for net in nets:
            emit_net(net, GRID)

    with open(OUT, "w") as f:
        f.write("# Utah teapot, generated from GLUT patch data "
                "(p/q/r/s mirrored nets + GLUT transform)\n")
        f.write(f"# {len(v_out)} vertices, {len(faces)} triangles\n")
        for x, y, z in v_out:
            f.write(f"v {x} {y} {z}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")
    print(f"wrote {OUT}: {len(v_out)} vertices, {len(faces)} triangles")


if __name__ == "__main__":
    main()
