"""Writes penguin.stl: a closed surface in the shape of a penguin, as the
level set of a smooth union of ellipsoids, cut out with marching tetrahedra.
Usage: python3 samples/make_penguin.py [OUT.stl] [GRID_STEP]"""
import struct
import sys

import numpy as np

# center, radii, rotation about the x axis in degrees
PARTS = [
    ((0.00, 0.00, 0.47), (0.30, 0.31, 0.46), 0.0),      # body
    ((0.03, 0.00, 1.00), (0.20, 0.20, 0.19), 0.0),      # head
    ((0.25, 0.00, 0.98), (0.11, 0.055, 0.05), 0.0),     # beak
    ((0.00, 0.33, 0.52), (0.10, 0.055, 0.27), -14.0),    # flippers
    ((0.00, -0.33, 0.52), (0.10, 0.055, 0.27), 14.0),
    ((0.13, 0.15, 0.03), (0.17, 0.09, 0.05), 0.0),      # feet
    ((0.13, -0.15, 0.03), (0.17, 0.09, 0.05), 0.0),
    ((-0.27, 0.00, 0.13), (0.13, 0.08, 0.06), 0.0),     # tail
]
BLEND = 0.05


def field(p):
    """Below zero inside the penguin."""
    d = None
    for center, radii, turn in PARTS:
        q = p - np.array(center)
        if turn:
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            q = np.stack([q[..., 0], c * q[..., 1] + s * q[..., 2], -s * q[..., 1] + c * q[..., 2]], axis=-1)
        e = (np.linalg.norm(q / np.array(radii), axis=-1) - 1.0) * min(radii)
        if d is None:
            d = e
        else:
            h = np.clip(0.5 + 0.5 * (e - d) / BLEND, 0.0, 1.0)
            d = e * (1 - h) + d * h - BLEND * h * (1 - h)
    return d


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "penguin.stl"
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0125
    lo = np.array([-0.50, -0.50, -0.09])
    hi = np.array([0.46, 0.50, 1.27])
    n = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(n[a]) for a in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    value = field(grid).ravel()
    # A value of zero at a grid point would leave triangles without area there.
    value = np.where(np.abs(value) < 1e-4 * step, 1e-4 * step, value)
    points = grid.reshape(-1, 3)

    def node(i, j, k):
        return (i * n[1] + j) * n[2] + k

    i, j, k = np.meshgrid(np.arange(n[0] - 1), np.arange(n[1] - 1), np.arange(n[2] - 1), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    corner = lambda a, b, c: node(i + a, j + b, k + c)
    # Six tetrahedra round the diagonal of each cube: the same on both sides of every face.
    orders = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for order in orders:
        at = [0, 0, 0]
        nodes = [corner(*at)]
        for axis in order:
            at[axis] = 1
            nodes.append(corner(*at))
        tets.append(np.stack(nodes, axis=1))
    tets = np.concatenate(tets)
    inside = value[tets] < 0
    count = inside.sum(axis=1)
    tris = []
    # One corner apart from the other three: a triangle.
    for lone_inside in (True, False):
        sel = tets[count == (1 if lone_inside else 3)]
        ins = inside[count == (1 if lone_inside else 3)]
        lone = np.argmax(ins if lone_inside else ~ins, axis=1)
        rows = np.arange(len(sel))
        a = sel[rows, lone]
        others = np.stack([sel[rows, (lone + s) % 4] for s in (1, 2, 3)], axis=1)
        tris.append(np.stack([np.stack([a, others[:, s]], axis=1) for s in range(3)], axis=1))
    # Two and two: a quadrilateral, as two triangles.
    sel = tets[count == 2]
    ins = inside[count == 2]
    order = np.argsort(~ins, axis=1, kind="stable")
    rows = np.arange(len(sel))[:, None]
    s = sel[rows, order]
    a, b, c, d = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    e = lambda p, q: np.stack([p, q], axis=1)
    tris.append(np.stack([e(a, c), e(a, d), e(b, d)], axis=1))
    tris.append(np.stack([e(a, c), e(b, d), e(b, c)], axis=1))
    edges = np.concatenate(tris).reshape(-1, 2)
    edges.sort(axis=1)
    key = edges[:, 0].astype(np.int64) * len(points) + edges[:, 1]
    unique, index = np.unique(key, return_inverse=True)
    p, q = unique // len(points), unique % len(points)
    t = value[p] / (value[p] - value[q])
    vertex = points[p] + t[:, None] * (points[q] - points[p])
    tri = index.reshape(-1, 3)
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    # Faces look out of the penguin: along the growth of the field.
    normal = np.cross(vertex[tri[:, 1]] - vertex[tri[:, 0]], vertex[tri[:, 2]] - vertex[tri[:, 0]])
    mid = vertex[tri].mean(axis=1)
    h = 1e-4
    grad = np.stack([field(mid + h * np.eye(3)[a]) - field(mid - h * np.eye(3)[a]) for a in range(3)], axis=1)
    flip = (normal * grad).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    normal[flip] = -normal[flip]
    with open(out, "wb") as f:
        f.write(b"penguin".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for face, nrm in zip(tri, normal):
            length = np.linalg.norm(nrm)
            f.write(struct.pack("<3f", *(nrm / length if length else nrm)))
            for v in face:
                f.write(struct.pack("<3f", *vertex[v]))
            f.write(b"\0\0")
    print(f"wrote {out}: {len(vertex)} points, {len(tri)} triangles")


main()
