#!/usr/bin/env python3
"""Write the test shapes (tests/cases/*.stl).

Most shapes imitate what a CAD system exports: points only where the shape
needs them, so flat faces get a few large triangles and curved faces get
long thin ones. The cases and what each one checks are listed in
cases.json. The files are committed; run this again only to change a
shape, and check the shapes test afterwards.

Usage: python3 tests/cases/make_cases.py
"""

import math
from pathlib import Path


def flat_square():
    """Unit square in z = 0 from two triangles, facing +z."""
    a, b, c, d = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)
    return [(a, b, c), (a, c, d)]


def notched_plate():
    """A plate in z = 0, facing +z, whose top edge runs down to a point, a
    little up to the next, and on along a straight line: the plate turns by
    more than a half turn at the first and by a little less at the second,
    and one triangle lies on these two points and the one after them, as on
    a face without points inside that closes a border.
    """
    left, low = (0.0, -2.0, 0.0), (4.0, -2.0, 0.0)
    start, down, up, on, end = (
        (0.0, 0.2, 0.0),
        (1.0, -0.002, 0.0),
        (1.5, 0.0, 0.0),
        (2.5, 0.0, 0.0),
        (4.0, 0.0, 0.0),
    )
    return [
        (down, on, up),
        (start, left, down),
        (down, left, low),
        (down, low, on),
        (on, low, end),
    ]


def bent_side_plate():
    """A plate in z = 0, facing +z, over the segment from (0, 0) to (1, 0)
    and 1 high. Its left side goes straight up to 0.03 and leans by 30
    degrees from there on: layers along the bottom that are thicker than
    0.03 end against a side that bends within their thickness.
    """
    bend, lean = 0.03, math.tan(math.radians(30.0))
    left = lambda y: lean * max(y - bend, 0.0)
    rows, n = [0.0, bend, 0.25, 0.5, 0.75, 1.0], 4
    p = lambda i, j: (left(rows[j]) + (1.0 - left(rows[j])) * i / n, rows[j], 0.0)
    tris = []
    for j in range(len(rows) - 1):
        for i in range(n):
            tris.append((p(i, j), p(i + 1, j), p(i + 1, j + 1)))
            tris.append((p(i, j), p(i + 1, j + 1), p(i, j + 1)))
    return tris


def folded_plate():
    """A plate over the segment from (0, 0) to (1, 0), facing +z, 1 wide
    from that segment as measured along it: flat in z = 0 up to 0.0004
    from the segment and folded up by 25 degrees from there on. The row of
    triangles along the segment is 0.0004 wide: layers along the segment
    that are higher than that start in the plane of these triangles and
    reach past the fold.
    """
    strip, fold = 0.0004, math.radians(25.0)
    rows, n = [0.0, strip, 0.25, 0.5, 0.75, 1.0], 4

    def p(i, j):
        beyond = max(rows[j] - strip, 0.0)
        return (i / n, min(rows[j], strip) + beyond * math.cos(fold), beyond * math.sin(fold))

    tris = []
    for j in range(len(rows) - 1):
        for i in range(n):
            tris.append((p(i, j), p(i + 1, j), p(i + 1, j + 1)))
            tris.append((p(i, j), p(i + 1, j + 1), p(i, j + 1)))
    return tris


def fan_on_border(around, radius=0.05, at=0.2):
    """A plate in z = 0, facing +z, 4 wide and 2 high. Its lower border has
    one point between its ends, with `around` small triangles about it:
    their other corners lie on a half circle of `radius` about the point.
    """
    v, nxt, prev = (at, 0.0, 0.0), (2.0, 0.0, 0.0), (-2.0, 0.0, 0.0)
    ring = [
        (
            at + radius * math.cos(math.pi * (i + 1) / around),
            radius * math.sin(math.pi * (i + 1) / around),
            0.0,
        )
        for i in range(around - 1)
    ]
    tris = [(v, nxt, ring[0]), (v, ring[-1], prev)]
    tris += [(v, ring[i], ring[i + 1]) for i in range(len(ring) - 1)]
    hub = (at, 1.0, 0.0)
    outline = [nxt, (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0), prev] + ring[::-1]
    tris += [(hub, outline[i], outline[(i + 1) % len(outline)]) for i in range(len(outline))]
    return tris


def grid_square(n):
    """Unit square in z = 0 from an n x n grid of squares, each cut into two
    triangles. Unlike CAD output, it has points inside the face."""
    p = lambda i, j: (i / n, j / n, 0.0)
    tris = []
    for i in range(n):
        for j in range(n):
            tris.append((p(i, j), p(i + 1, j), p(i + 1, j + 1)))
            tris.append((p(i, j), p(i + 1, j + 1), p(i, j + 1)))
    return tris


def box(lx, ly, lz):
    """Box [0, lx] x [0, ly] x [0, lz], two triangles per face, facing out."""
    p = [(x, y, z) for z in (0.0, lz) for y in (0.0, ly) for x in (0.0, lx)]
    # Each face as four corners, counter-clockwise seen from outside.
    faces = [
        (0, 2, 3, 1),  # z = 0
        (4, 5, 7, 6),  # z = lz
        (0, 1, 5, 4),  # y = 0
        (2, 6, 7, 3),  # y = ly
        (0, 4, 6, 2),  # x = 0
        (1, 3, 7, 5),  # x = lx
    ]
    tris = []
    for a, b, c, d in faces:
        tris.append((p[a], p[b], p[c]))
        tris.append((p[a], p[c], p[d]))
    return tris


def sphere(levels):
    """Unit sphere: an icosahedron with each triangle split into four
    `levels` times, the new points pushed out onto the sphere."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    points = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    tris = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    def unit(p):
        length = math.sqrt(sum(x * x for x in p))
        return tuple(x / length for x in p)

    points = [unit(p) for p in points]
    for _ in range(levels):
        middle = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in middle:
                points.append(unit(tuple((a + b) / 2 for a, b in zip(points[i], points[j]))))
                middle[key] = len(points) - 1
            return middle[key]

        finer = []
        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        tris = finer
    return [tuple(points[i] for i in tri) for tri in tris]


def slender_plane(strips):
    """Unit square in z = 0 cut into `strips` strips across, each of two
    triangles, so every triangle is `strips` times longer than wide.
    The bottom and top edges get points that are not grid points."""
    tris = []
    for i in range(strips):
        x0, x1 = i / strips, (i + 1) / strips
        b0, b1 = (x0, 0.0, 0.0), (x1, 0.0, 0.0)
        t0, t1 = (x0, 1.0, 0.0), (x1, 1.0, 0.0)
        tris.append((b0, b1, t1))
        tris.append((b0, t1, t0))
    return tris


def naca_wing(points_per_side, span):
    """Wing of the NACA 0012 section with a sharp trailing edge, chord 1,
    extruded along z by `span` and closed by flat end faces."""

    def thickness(x):
        # NACA 4-digit half thickness, with the closed trailing edge coefficient.
        return 0.12 / 0.2 * (
            0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
        )

    # Cosine spacing: fine at the leading and trailing edges.
    xs = [0.5 * (1.0 - math.cos(math.pi * i / points_per_side)) for i in range(points_per_side + 1)]
    # Counter-clockwise seen from +z: from the trailing edge along the upper
    # side to the leading edge, then back along the lower side.
    upper = [(x, thickness(x)) for x in reversed(xs)]
    lower = [(x, -thickness(x)) for x in xs[1:-1]]
    loop = [(round(x, 9), round(y, 9)) for x, y in upper + lower]

    def at(p, z):
        return (p[0], p[1], z)

    tris = []
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        tris.append((at(a, 0.0), at(b, 0.0), at(b, span)))
        tris.append((at(a, 0.0), at(b, span), at(a, span)))
    # End faces: fans from the trailing edge. The section is convex, so
    # every fan triangle is inside it.
    for i in range(1, n - 1):
        tris.append((at(loop[0], span), at(loop[i], span), at(loop[i + 1], span)))
        tris.append((at(loop[0], 0.0), at(loop[i + 1], 0.0), at(loop[i], 0.0)))
    return tris


def quarter_cylinder(segments):
    """A quarter of a solid cylinder of radius 1 and height 1 about the z
    axis, between the planes x = 0 and y = 0. Its curved face is cut into
    `segments` long thin strips and has four sides, as have its two flat
    sides; its top and bottom have three."""
    arc = [
        (round(math.cos(0.5 * math.pi * i / segments), 9), round(math.sin(0.5 * math.pi * i / segments), 9))
        for i in range(segments + 1)
    ]
    # Counter-clockwise seen from +z: the axis, then along the arc.
    loop = [(0.0, 0.0)] + arc

    def at(p, z):
        return (p[0], p[1], z)

    tris = []
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        tris.append((at(a, 0.0), at(b, 0.0), at(b, 1.0)))
        tris.append((at(a, 0.0), at(b, 1.0), at(a, 1.0)))
    for i in range(segments):
        tris.append((at(loop[0], 1.0), at(arc[i], 1.0), at(arc[i + 1], 1.0)))
        tris.append((at(loop[0], 0.0), at(arc[i + 1], 0.0), at(arc[i], 0.0)))
    return tris


def arched_block(segments, height):
    """A block 2 wide and `height` high whose back wall, from (2, 1) to
    (0, 1), is an arc bulging 0.3 outwards, in `segments` strips. Its top
    and bottom have four sides, one of them the arc, and are cut into a fan
    of triangles from the first point on the arc, as a CAD system may do:
    most of the triangles have all three corners on the arc."""
    radius = (1.0 + 0.3 * 0.3) / (2 * 0.3)
    center = (1.0, 1.3 - radius)
    half = math.asin(1.0 / radius)
    arc = [
        (
            center[0] + radius * math.sin(half - 2 * half * i / segments),
            center[1] + radius * math.cos(half - 2 * half * i / segments),
        )
        for i in range(1, segments)
    ]
    # Counter-clockwise seen from +z.
    loop = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0)] + arc + [(0.0, 1.0)]

    def at(p, z):
        return (p[0], p[1], z)

    tris = []
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        tris.append((at(a, 0.0), at(b, 0.0), at(b, height)))
        tris.append((at(a, 0.0), at(b, height), at(a, height)))
    fan = 3
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        if fan in (i, (i + 1) % n):
            continue
        tris.append((at(loop[fan], height), at(a, height), at(b, height)))
        tris.append((at(loop[fan], 0.0), at(b, 0.0), at(a, 0.0)))
    return tris


def twisted_prism(across, up, twist, height):
    """A square prism, side 1 and `height` high along z, whose square turns
    by `twist` degrees about the z axis from the bottom to the top, as a
    blade is twisted. Its four sides are not flat and cannot be laid flat
    without stretching; each is cut into `across` by `up` cells of two
    triangles, and its corners are lines turning round the axis. The top
    and bottom are flat squares, cut into a fan of triangles from their
    center to the points of the sides on their border."""
    corners = [(0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]

    def at(k, u, j):
        (x0, y0), (x1, y1) = corners[k % 4], corners[(k + 1) % 4]
        x, y = x0 + u * (x1 - x0), y0 + u * (y1 - y0)
        a = math.radians(twist * j / up)
        return (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), height * j / up)

    tris = []
    for k in range(4):
        for j in range(up):
            for i in range(across):
                a0, b0 = at(k, i / across, j), at(k, (i + 1) / across, j)
                a1, b1 = at(k, i / across, j + 1), at(k, (i + 1) / across, j + 1)
                tris.append((a0, b0, b1))
                tris.append((a0, b1, a1))
    # The border of the top and of the bottom, counter-clockwise seen from +z.
    for j, up_facing in ((0, False), (up, True)):
        ring = [at(k, i / across, j) for k in range(4) for i in range(across)]
        center = (0.0, 0.0, height * j / up)
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            tris.append((center, a, b) if up_facing else (center, b, a))
    return tris


def doubled_point(tris):
    """The shape with one of its points twice, as files have it where two of
    their points coincide: the two triangles at the first edge of the first
    triangle, each with that point between the ends of the edge, which
    makes two triangles without area, with two corners at one point.
    """
    a, b = tris[0][0], tris[0][1]
    extra = []
    for tri in tris:
        for k in range(3):
            p, q = tri[k], tri[(k + 1) % 3]
            if {p, q} == {a, b}:
                extra.append((p, a, q))
    return tris + extra


def normal(a, b, c):
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    length = math.sqrt(sum(x * x for x in n))
    # A triangle without area has no normal: files have zeros there.
    return [x / length + 0.0 for x in n] if length > 0.0 else [0.0, 0.0, 0.0]


def write(name, tris):
    tris = [tuple(tuple(round(x, 12) + 0.0 for x in p) for p in tri) for tri in tris]
    lines = [f"solid {name}"]
    for tri in tris:
        lines.append("facet normal {:.6g} {:.6g} {:.6g}".format(*normal(*tri)))
        lines.append(" outer loop")
        lines.extend("  vertex {!r} {!r} {!r}".format(*p) for p in tri)
        lines.append(" endloop")
        lines.append("endfacet")
    lines.append(f"endsolid {name}")
    out = Path(__file__).with_name(f"{name}.stl")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(tris)} triangles)")


def main():
    write("flat_square", flat_square())
    write("grid_square", grid_square(10))
    write("notched_plate", notched_plate())
    write("plate_fan_on_border", fan_on_border(40))
    write("bent_side_plate", bent_side_plate())
    write("folded_plate", folded_plate())
    write("cube", box(1.0, 1.0, 1.0))
    write("cube_doubled_point", doubled_point(box(1.0, 1.0, 1.0)))
    write("sphere", sphere(2))
    write("thin_plate", box(1.0, 1.0, 0.02))
    write("slender_plane", slender_plane(50))
    write("naca_wing", naca_wing(40, 0.5))
    write("quarter_cylinder", quarter_cylinder(24))
    write("arched_block", arched_block(8, 0.5))
    write("twisted_prism", twisted_prism(8, 24, 90.0, 2.0))
    # Parts whose borders lie on each other (ADR 0018): a cube as all but
    # its top and its top, and a quarter cylinder without its side in
    # x = 0, which closes with its mirror image.
    on_top = lambda tri: all(p[2] == 1.0 for p in tri)
    write("cube_pot", [tri for tri in box(1.0, 1.0, 1.0) if not on_top(tri)])
    write("cube_lid", [tri for tri in box(1.0, 1.0, 1.0) if on_top(tri)])
    in_plane = lambda tri: all(p[0] == 0.0 for p in tri)
    write("quarter_cylinder_open", [tri for tri in quarter_cylinder(24) if not in_plane(tri)])


if __name__ == "__main__":
    main()
