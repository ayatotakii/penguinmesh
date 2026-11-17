#!/usr/bin/env python3
"""Write samples/box_cylinder.stl: a box with a cylindrical boss on top.

The triangulation imitates what a CAD system exports: points only where the
shape needs them, so flat faces get a few large triangles and the cylinder
gets long thin ones. It is input geometry, not a computational mesh.

Usage: python3 samples/make_box_cylinder.py [segments]
"""

import math
import sys
from pathlib import Path

LX, LY, LZ = 2.0, 1.0, 1.0  # box size
CX, CY, RADIUS, TOP = 1.0, 0.5, 0.3, 1.7  # cylinder axis, radius, top height


def build(segments):
    """Return outward-oriented triangles as tuples of three (x, y, z) points."""
    assert segments % 4 == 0, "segments must be a multiple of 4"
    quarter = segments // 4
    corners = [(0.0, 0.0), (LX, 0.0), (LX, LY), (0.0, LY)]  # counter-clockwise
    circle = [
        (
            round(CX + RADIUS * math.cos(2 * math.pi * i / segments), 9),
            round(CY + RADIUS * math.sin(2 * math.pi * i / segments), 9),
        )
        for i in range(segments)
    ]

    def at(point, z):
        return (point[0], point[1], z)

    def wall(loop, z0, z1):
        """Outward side faces of a counter-clockwise loop between two heights."""
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            yield at(a, z0), at(b, z0), at(b, z1)
            yield at(a, z0), at(b, z1), at(a, z1)

    tris = []
    # Box bottom, facing down.
    tris.append((at(corners[0], 0.0), at(corners[3], 0.0), at(corners[2], 0.0)))
    tris.append((at(corners[0], 0.0), at(corners[2], 0.0), at(corners[1], 0.0)))
    # Box sides and cylinder side.
    tris.extend(wall(corners, 0.0, LZ))
    tris.extend(wall(circle, LZ, TOP))
    # Box top around the cylinder: each corner fans over a quarter of the
    # circle, and one triangle per box edge closes the gaps between fans.
    # The fan of corner k covers circle points start..start + quarter.
    fan_start = {2: 0, 3: quarter, 0: 2 * quarter, 1: 3 * quarter}
    for k, start in fan_start.items():
        for i in range(start, start + quarter):
            a, b = circle[i % segments], circle[(i + 1) % segments]
            tris.append((at(corners[k], LZ), at(b, LZ), at(a, LZ)))
        tris.append((at(corners[(k - 1) % 4], LZ), at(corners[k], LZ), at(circle[start], LZ)))
    # Cylinder top, a fan from one rim point.
    for i in range(1, segments - 1):
        tris.append((at(circle[0], TOP), at(circle[i], TOP), at(circle[i + 1], TOP)))
    return tris


def normal(a, b, c):
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    length = math.sqrt(sum(x * x for x in n))
    return [x / length + 0.0 for x in n]


def main():
    segments = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    tris = build(segments)
    lines = ["solid box_cylinder"]
    for tri in tris:
        lines.append("facet normal {:.6g} {:.6g} {:.6g}".format(*normal(*tri)))
        lines.append(" outer loop")
        lines.extend("  vertex {!r} {!r} {!r}".format(*p) for p in tri)
        lines.append(" endloop")
        lines.append("endfacet")
    lines.append("endsolid box_cylinder")
    out = Path(__file__).with_name("box_cylinder.stl")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(tris)} triangles)")


if __name__ == "__main__":
    main()
