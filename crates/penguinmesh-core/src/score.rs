//! Scoring a line into a surface: its triangles are split so that points
//! of the surface lie along the line, joined by edges. Nothing is taken
//! away and the shape stays as it is; the surface only gets points where
//! it had none, for ridges to run through.
//!
//! The line goes through places on the surface. Between two of them it
//! follows the surface in a plane: the plane through both and the eye that
//! looks at them, or through both along a direction of sight. On which
//! side of the plane a point lies is decided exactly; a point is in the
//! plane if the plane passes within the rounding of its coordinates.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use robust::Coord3D;

use crate::bvh::{Bvh, Region, nearest_with_region};
use crate::math::{Vec3, dot, norm, sub};
use crate::{Error, TriMesh};

/// A place on a surface that a scored line goes through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Place {
    /// A point of the surface.
    Point(u32),
    /// On the edge between two points of the surface, this part of the way
    /// from the first to the second (between 0 and 1).
    Edge(u32, u32, f64),
    /// In a triangle of the surface, at this position.
    Face(u32, Vec3),
}

impl Place {
    /// The place of `mesh` nearest to the position `p`: a point or an edge
    /// of the nearest triangle if `p` is nearest to that, and else the
    /// position in the triangle. `tree` holds the triangles of `mesh`.
    pub fn near(mesh: &TriMesh, tree: &Bvh, p: Vec3) -> Option<Place> {
        let (_, _, t) = tree.nearest_triangle(p)?;
        Some(Place::in_triangle(mesh, t, p))
    }

    /// [`Place::near`], with a place closer than `snap` to a point of its
    /// triangle at that point, the nearest of them, and else one closer
    /// than `snap` to an edge of its triangle on that edge.
    pub fn near_within(mesh: &TriMesh, tree: &Bvh, p: Vec3, snap: f64) -> Option<Place> {
        let (_, _, t) = tree.nearest_triangle(p)?;
        let place = Place::in_triangle(mesh, t, p);
        let ids = mesh.triangles[t as usize];
        let corners = ids.map(|v| mesh.points[v as usize]);
        let at = match place {
            Place::Point(_) => return Some(place),
            Place::Edge(a, b, part) => {
                let (from, to) = (mesh.points[a as usize], mesh.points[b as usize]);
                [0, 1, 2].map(|k| from[k] + part * (to[k] - from[k]))
            }
            Place::Face(_, at) => at,
        };
        let nearest = (0..3)
            .map(|k| (norm(sub(corners[k], at)), k))
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .expect("a triangle has three corners");
        if nearest.0 < snap {
            return Some(Place::Point(ids[nearest.1]));
        }
        if let Place::Face(..) = place {
            let mut best: Option<(f64, Place)> = None;
            for k in 0..3 {
                let (from, to) = (corners[k], corners[(k + 1) % 3]);
                let along = sub(to, from);
                let part = (dot(sub(at, from), along) / dot(along, along)).clamp(0.0, 1.0);
                let foot = [0, 1, 2].map(|i| from[i] + part * along[i]);
                let away = norm(sub(at, foot));
                if away < snap && best.is_none_or(|(least, _)| away < least) {
                    best = Some((away, Place::Edge(ids[k], ids[(k + 1) % 3], part)));
                }
            }
            if let Some((_, on_edge)) = best {
                return Some(on_edge);
            }
        }
        Some(place)
    }

    /// The place of triangle `t` of `mesh` nearest to the position `p`: a
    /// corner or an edge of it if `p` is nearest to that, and else the
    /// position in the triangle.
    pub fn in_triangle(mesh: &TriMesh, t: u32, p: Vec3) -> Place {
        let ids = mesh.triangles[t as usize];
        let corners = ids.map(|v| mesh.points[v as usize]);
        let (at, region) = nearest_with_region(p, &corners);
        if let Some(k) = corners.iter().position(|&corner| is_at(at, corner)) {
            return Place::Point(ids[k]);
        }
        match region {
            Region::Corner(k) => Place::Point(ids[k]),
            Region::Edge(k) => {
                let (a, b) = (ids[k], ids[(k + 1) % 3]);
                let (from, to) = (corners[k], corners[(k + 1) % 3]);
                Place::Edge(a, b, norm(sub(at, from)) / norm(sub(to, from)))
            }
            Region::Face => Place::Face(t, at),
        }
    }
}

/// Whether two positions are the same as far as their coordinates can
/// tell: no coordinate of one is further from the other's than the next
/// number.
fn is_at(a: Vec3, b: Vec3) -> bool {
    (0..3).all(|k| a[k].next_down() <= b[k] && b[k] <= a[k].next_up())
}

/// How the pieces of a scored line are seen, which gives the plane each
/// one lies in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sight {
    /// From this position: a piece lies in the plane through its two ends
    /// and the position.
    From(Vec3),
    /// Along this direction: a piece lies in the plane through its two
    /// ends that holds the direction.
    Along(Vec3),
}

/// One look along a line that is drawn over a surface as it is seen: the
/// direction of sight, and the place where the surface is seen there, if
/// it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glance {
    pub direction: Vec3,
    pub place: Option<Place>,
}

impl Glance {
    /// Look at `mesh` from `eye` along `direction`: the place is where the
    /// line of sight first meets a triangle.
    pub fn at(mesh: &TriMesh, eye: Vec3, direction: Vec3) -> Glance {
        let mut first: Option<(f64, u32)> = None;
        for (t, ids) in mesh.triangles.iter().enumerate() {
            // Möller and Trumbore: the triangle in the coordinates of two
            // of its edges and the line of sight.
            let [a, b, c] = ids.map(|v| mesh.points[v as usize]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let h = crate::math::cross(direction, ac);
            let det = dot(ab, h);
            if det == 0.0 {
                continue;
            }
            let from = sub(eye, a);
            let u = dot(from, h) / det;
            let q = crate::math::cross(from, ab);
            let v = dot(direction, q) / det;
            let distance = dot(ac, q) / det;
            let inside = u >= 0.0 && v >= 0.0 && u + v <= 1.0 && distance > 0.0;
            if inside && first.is_none_or(|(least, _)| distance < least) {
                first = Some((distance, t as u32));
            }
        }
        let place = first.map(|(distance, t)| {
            let at = [0, 1, 2].map(|k| eye[k] + distance * direction[k]);
            Place::in_triangle(mesh, t, at)
        });
        Glance { direction, place }
    }

    /// The looks along a straight piece of a line, from the direction
    /// `from` to the direction `to` in `steps` equal steps, both ends
    /// included.
    pub fn along(mesh: &TriMesh, eye: Vec3, from: Vec3, to: Vec3, steps: usize) -> Vec<Glance> {
        let steps = steps.max(1);
        (0..=steps)
            .map(|i| {
                let part = i as f64 / steps as f64;
                let direction = [0, 1, 2].map(|k| from[k] + part * (to[k] - from[k]));
                Glance::at(mesh, eye, direction)
            })
            .collect()
    }
}

/// A surface with a line scored into it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scored {
    /// The points of the surface that was scored come first, with their
    /// numbers, then the points made.
    pub mesh: TriMesh,
    /// For every triangle of `mesh`, the triangle it is, or is a piece of.
    /// The triangles of the surface that was scored keep their numbers,
    /// each for one of its pieces.
    pub from: Vec<u32>,
    /// The edges that were split, in the order they were: the two ends of
    /// the edge and the point made between them.
    pub splits: Vec<[u32; 3]>,
    /// The lines that were scored: each is points of `mesh` from one end
    /// to the other, every one joined to the next by an edge. A line that
    /// is closed ends at the point it starts at. A line drawn over the
    /// surface as it is seen makes several where it leaves the surface and
    /// comes back, and so does a line cut through all of the surface under
    /// it.
    pub lines: Vec<Vec<u32>>,
    /// The stretches of such a line that could not be scored.
    pub skipped: usize,
}

impl Scored {
    /// A line through points of the surface that was scored, with the
    /// points made on its edges put in: `points` are joined by edges of
    /// that surface, and the line returned by edges of `mesh`.
    pub fn follow(&self, points: &[u32]) -> Vec<u32> {
        let mut line = points.to_vec();
        for &[a, b, m] in &self.splits {
            let mut i = 0;
            while i + 1 < line.len() {
                if (line[i], line[i + 1]) == (a, b) || (line[i], line[i + 1]) == (b, a) {
                    line.insert(i + 1, m);
                    i += 1;
                }
                i += 1;
            }
        }
        line
    }

    /// Whether the triangle `t` of the surface that was scored is left
    /// whole.
    pub fn is_whole(&self, t: u32) -> bool {
        self.from.iter().filter(|&&from| from == t).count() == 1
    }
}

/// How far a position is from the plane through three positions, in no
/// unit; its sign is exact. A point made where an edge crosses a plane
/// has coordinates that are rounded, and is seldom exactly in the plane
/// again: a position counts as in the plane (0) if the plane passes
/// between the numbers next to its coordinates, that is, if it lies in
/// the plane as far as its coordinates can tell. Else a line drawn over
/// such a point would make another one beside it, closer than they can be
/// told apart.
fn side_of(plane: &[Vec3; 3], at: Vec3) -> f64 {
    let coord = |p: Vec3| Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    };
    let [o, p, q] = plane.map(coord);
    let here = robust::orient3d(o, p, q, coord(at));
    let apart = (0..8).all(|corner| {
        let next = [0, 1, 2].map(|k| {
            if corner >> k & 1 == 0 {
                at[k].next_down()
            } else {
                at[k].next_up()
            }
        });
        let there = robust::orient3d(o, p, q, coord(next));
        (here > 0.0 && there > 0.0) || (here < 0.0 && there < 0.0)
    });
    if apart { here } else { 0.0 }
}

/// [`side_of`], with a position closer to the plane than `snap` in it as
/// well (Botsch and Kobbelt 2001, section 4: a point closer to the plane
/// than a bound is on it, and no edge at it is cut). The line then goes
/// through the point, and does not pass beside it so closely that the
/// triangles between them are left almost without area.
fn side_within(plane: &[Vec3; 3], at: Vec3, snap: f64) -> f64 {
    let side = side_of(plane, at);
    if side == 0.0 || snap.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return side;
    }
    let across = crate::math::cross(sub(plane[1], plane[0]), sub(plane[2], plane[0]));
    let away = dot(across, sub(at, plane[0])).abs() / norm(across);
    if away < snap { 0.0 } else { side }
}

fn coord(p: Vec3) -> Coord3D<f64> {
    Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    }
}

/// 1 for a number above 0, -1 for one below it, and 0 for 0.
fn sign(x: f64) -> i8 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// How far a position is seen from the direction `from` towards the
/// direction `to`, as the angle at `eye` in the plane across `across`
/// (which the two directions lie in): 0 along `from`, growing towards
/// `to`.
fn seen_along(eye: Vec3, from: Vec3, to: Vec3, across: Vec3) -> impl Fn(Vec3) -> f64 {
    use crate::math::cross;
    let turn = if dot(cross(from, to), across) < 0.0 {
        across.map(|x| -x)
    } else {
        across
    };
    let turn = turn.map(|x| x / norm(turn));
    move |at: Vec3| {
        let seen = sub(at, eye);
        dot(cross(from, seen), turn).atan2(dot(from, seen))
    }
}

/// A way on from a point of a line: across the edge between two points,
/// or to a point, and the position the line comes to.
type Way = (Option<(u32, u32)>, u32, Vec3);

/// The surface while it is scored.
struct Work {
    points: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    from: Vec<u32>,
    /// The triangles at every point.
    around: Vec<Vec<u32>>,
    splits: Vec<[u32; 3]>,
    /// A point closer to the plane of a piece of the line than this is in
    /// the plane.
    snap: f64,
}

impl Work {
    fn new(mesh: &TriMesh, snap: f64) -> Work {
        let mut around = vec![Vec::new(); mesh.points.len()];
        for (t, corners) in mesh.triangles.iter().enumerate() {
            for &v in corners {
                around[v as usize].push(t as u32);
            }
        }
        Work {
            points: mesh.points.clone(),
            triangles: mesh.triangles.clone(),
            from: (0..mesh.triangles.len() as u32).collect(),
            around,
            splits: Vec::new(),
            snap,
        }
    }

    fn at(&self, v: u32) -> Vec3 {
        self.points[v as usize]
    }

    /// The triangles with the edge between `a` and `b`, in their order.
    fn with_edge(&self, a: u32, b: u32) -> Vec<u32> {
        let mut found: Vec<u32> = self.around[a as usize]
            .iter()
            .copied()
            .filter(|&t| self.triangles[t as usize].contains(&b))
            .collect();
        found.sort_unstable();
        found
    }

    fn add_point(&mut self, at: Vec3) -> u32 {
        self.points.push(at);
        self.around.push(Vec::new());
        self.points.len() as u32 - 1
    }

    /// Put triangle `t` (new, or with other corners than before) at its
    /// corners.
    fn set(&mut self, t: u32, corners: [u32; 3]) {
        if let Some(old) = self.triangles.get(t as usize).copied() {
            for v in old {
                self.around[v as usize].retain(|&other| other != t);
            }
            self.triangles[t as usize] = corners;
        } else {
            self.triangles.push(corners);
        }
        for v in corners {
            self.around[v as usize].push(t);
        }
    }

    fn add_triangle(&mut self, corners: [u32; 3], from: u32) {
        let t = self.triangles.len() as u32;
        self.from.push(from);
        self.set(t, corners);
    }

    /// Split the edge between `a` and `b` at the position `at`: every
    /// triangle with the edge becomes two, which go around as it did.
    fn split_edge(&mut self, a: u32, b: u32, at: Vec3) -> u32 {
        let m = self.add_point(at);
        for t in self.with_edge(a, b) {
            let corners = self.triangles[t as usize];
            let swap = |from: u32, to: u32| corners.map(|v| if v == from { to } else { v });
            self.set(t, swap(b, m));
            self.add_triangle(swap(a, m), self.from[t as usize]);
        }
        self.splits.push([a, b, m]);
        m
    }

    /// Put a point into triangle `t` at the position `at`: the triangle
    /// becomes three, which go around as it did.
    fn split_face(&mut self, t: u32, at: Vec3) -> u32 {
        let m = self.add_point(at);
        let [a, b, c] = self.triangles[t as usize];
        let from = self.from[t as usize];
        self.set(t, [a, b, m]);
        self.add_triangle([b, c, m], from);
        self.add_triangle([c, a, m], from);
        m
    }

    /// The point of the surface at a place, which is made if the place is
    /// not a point. Places are told by the points and triangles of the
    /// surface before it was scored; what was split since is followed.
    fn point_at(&mut self, place: Place, triangles: usize, points: usize) -> Result<u32, Error> {
        let unknown = |what: &str| Error::InvalidInput(format!("the surface has no {what}"));
        match place {
            Place::Point(v) => {
                if v as usize >= points {
                    return Err(unknown(&format!("point {v}")));
                }
                Ok(v)
            }
            Place::Edge(a, b, part) => {
                if a.max(b) as usize >= points || a == b {
                    return Err(unknown(&format!("edge from point {a} to point {b}")));
                }
                if part.partial_cmp(&0.0) != Some(Ordering::Greater) {
                    return Ok(a);
                }
                if part.partial_cmp(&1.0) != Some(Ordering::Less) {
                    return Ok(b);
                }
                let (from, to) = (self.at(a), self.at(b));
                let whole = norm(sub(to, from));
                // The piece of the edge that is left around the place.
                let (mut low, mut high) = (a, b);
                for i in 0..self.splits.len() {
                    let [x, y, m] = self.splits[i];
                    if (x, y) != (low, high) && (y, x) != (low, high) {
                        continue;
                    }
                    let made = norm(sub(self.at(m), from)) / whole;
                    match made.partial_cmp(&part) {
                        Some(Ordering::Greater) => high = m,
                        Some(Ordering::Less) => low = m,
                        _ => return Ok(m),
                    }
                }
                if self.with_edge(low, high).is_empty() {
                    return Err(unknown(&format!("edge from point {a} to point {b}")));
                }
                let at = [0, 1, 2].map(|k| from[k] + part * (to[k] - from[k]));
                Ok(self.split_edge(low, high, at))
            }
            Place::Face(t, p) => {
                if t as usize >= triangles {
                    return Err(unknown(&format!("triangle {t}")));
                }
                // The piece of the triangle the position lies in.
                let mut best: Option<(f64, u32, Vec3, Region)> = None;
                for piece in 0..self.triangles.len() as u32 {
                    if self.from[piece as usize] != t {
                        continue;
                    }
                    let corners = self.triangles[piece as usize].map(|v| self.at(v));
                    let (at, region) = nearest_with_region(p, &corners);
                    let distance = norm(sub(at, p));
                    if best.is_none_or(|(least, ..)| distance < least) {
                        best = Some((distance, piece, at, region));
                    }
                }
                let (_, piece, at, region) = best.expect("a triangle is left as a piece at least");
                let ids = self.triangles[piece as usize];
                if let Some(k) = ids.iter().position(|&v| is_at(at, self.at(v))) {
                    return Ok(ids[k]);
                }
                Ok(match region {
                    Region::Corner(k) => ids[k],
                    Region::Edge(k) => self.split_edge(ids[k], ids[(k + 1) % 3], at),
                    Region::Face => self.split_face(piece, at),
                })
            }
        }
    }

    /// The points of the surface on the line of sight from `eye` to a
    /// corner of a line that is scored through all of the surface: where
    /// the line of sight meets a triangle in front of the eye, a point is
    /// made in it, or on its edge, unless it meets a point that is there.
    /// Whether it passes inside a triangle, through an edge or through a
    /// point is decided exactly. A corner that was taken to a point or an
    /// edge of the surface has that as its place, told by the points of
    /// the surface before it was scored: the line of sight is taken to
    /// meet the surface there.
    fn pierce(
        &mut self,
        eye: Vec3,
        corner: &Glance,
        triangles: usize,
        points: usize,
    ) -> Result<Vec<u32>, Error> {
        let far = [0, 1, 2].map(|k| eye[k] + corner.direction[k]);
        let mut found = Vec::new();
        let mut taken = Vec::new();
        if let Some(place @ (Place::Point(_) | Place::Edge(..))) = corner.place {
            let p = self.point_at(place, triangles, points)?;
            taken = self.around[p as usize].clone();
            found.push(p);
        }
        let mut in_faces: Vec<(u32, Vec3)> = Vec::new();
        let mut on_edges: BTreeMap<(u32, u32), Vec3> = BTreeMap::new();
        for t in 0..self.triangles.len() as u32 {
            if taken.contains(&t) {
                continue;
            }
            let ids = self.triangles[t as usize];
            let corners = ids.map(|v| self.at(v));
            let [a, b, c] = corners.map(coord);
            // On which side of each edge the line of sight passes.
            let passes = [(a, b), (b, c), (c, a)]
                .map(|(p, q)| sign(robust::orient3d(coord(eye), coord(far), p, q)));
            let beside = passes.contains(&1) && passes.contains(&-1);
            let through = passes.iter().filter(|&&side| side == 0).count();
            if beside || through == 3 {
                continue; // past the triangle, or along its plane
            }
            // In front of the eye, and how far.
            let (near, beyond) = (
                robust::orient3d(a, b, c, coord(eye)),
                robust::orient3d(a, b, c, coord(far)),
            );
            let part = near / (near - beyond);
            if !part.is_finite() || part.partial_cmp(&0.0) != Some(Ordering::Greater) {
                continue;
            }
            if through == 2 {
                // Through the corner between the two edges.
                let k = (0..3)
                    .find(|&k| passes[k] == 0 && passes[(k + 1) % 3] == 0)
                    .expect("two edges that follow each other");
                found.push(ids[(k + 1) % 3]);
                continue;
            }
            // The position in the triangle, to the rounding of its
            // coordinates: on an edge or at a corner if it is rounded
            // there.
            let hit = [0, 1, 2].map(|k| eye[k] + part * corner.direction[k]);
            let (at, region) = nearest_with_region(hit, &corners);
            let edge = match (passes.iter().position(|&side| side == 0), region) {
                (Some(k), _) => Some(k),
                (None, Region::Edge(k)) => Some(k),
                (None, Region::Corner(k)) => {
                    found.push(ids[k]);
                    continue;
                }
                (None, Region::Face) => None,
            };
            if let Some(k) = corners.iter().position(|&corner| is_at(at, corner)) {
                found.push(ids[k]);
                continue;
            }
            let Some(k) = edge else {
                in_faces.push((t, at));
                continue;
            };
            // On an edge: the position on it nearest to the one found, told
            // from the end with the smaller number, so that it is the same
            // from both triangles at the edge.
            let (u, w) = (ids[k], ids[(k + 1) % 3]);
            let (low, high) = (u.min(w), u.max(w));
            let (from, to) = (self.at(low), self.at(high));
            let along = sub(to, from);
            let part = dot(sub(at, from), along) / dot(along, along);
            let at = [0, 1, 2]
                .map(|k| (from[k] + part * along[k]).clamp(from[k].min(to[k]), from[k].max(to[k])));
            if is_at(at, from) {
                found.push(low);
            } else if is_at(at, to) {
                found.push(high);
            } else {
                on_edges.entry((low, high)).or_insert(at);
            }
        }
        for (t, at) in in_faces {
            found.push(self.split_face(t, at));
        }
        for ((low, high), at) in on_edges {
            found.push(self.split_edge(low, high, at));
        }
        found.sort_unstable();
        found.dedup();
        Ok(found)
    }

    /// The ways on along a plane across the edge from `u` to `w`, whose
    /// points are `su` and `sw` from the plane: to an end that lies in the
    /// plane, or across the edge where the plane crosses it.
    fn edge_ways(&self, (u, su): (u32, f64), (w, sw): (u32, f64), ways: &mut Vec<Way>) {
        if su == 0.0 {
            ways.push((None, u, self.at(u)));
        }
        if sw == 0.0 {
            ways.push((None, w, self.at(w)));
        }
        if (su < 0.0 && sw > 0.0) || (su > 0.0 && sw < 0.0) {
            // From the end with the smaller number, so that the point is
            // the same whichever triangle it is found in.
            let ((a, sa), (b, sb)) = if u < w {
                ((u, su), (w, sw))
            } else {
                ((w, sw), (u, su))
            };
            let part = sa / (sa - sb);
            let (pa, pb) = (self.at(a), self.at(b));
            let at = [0, 1, 2].map(|k| {
                (pa[k] + part * (pb[k] - pa[k])).clamp(pa[k].min(pb[k]), pa[k].max(pb[k]))
            });
            // A crossing that falls on an end of the edge is that point:
            // no point is made on top of another.
            ways.push(if at == pa {
                (None, a, at)
            } else if at == pb {
                (None, b, at)
            } else {
                (Some((a, b)), u32::MAX, at)
            });
        }
    }

    /// The ways on from the point `current` along a plane, each with the
    /// triangle it leads through: not back to the point `before`. The
    /// points of `known` lie in the plane; `side` tells for the others.
    fn ways(
        &self,
        current: u32,
        before: Option<u32>,
        known: &[u32],
        side: &impl Fn(Vec3) -> f64,
    ) -> Vec<(Way, u32)> {
        let sign = |v: u32| {
            if known.contains(&v) {
                0.0
            } else {
                side(self.at(v))
            }
        };
        let mut found = Vec::new();
        let mut fan = self.around[current as usize].clone();
        fan.sort_unstable();
        for t in fan {
            let ids = self.triangles[t as usize];
            let k = ids
                .iter()
                .position(|&v| v == current)
                .expect("at the point");
            let (u, w) = (ids[(k + 1) % 3], ids[(k + 2) % 3]);
            if Some(u) == before || Some(w) == before {
                continue;
            }
            let mut ways = Vec::new();
            self.edge_ways((u, sign(u)), (w, sign(w)), &mut ways);
            found.extend(ways.into_iter().map(|way| (way, t)));
        }
        found
    }

    /// The piece of triangle `t` of the surface before it was scored that
    /// the position `p` lies in, or is nearest to.
    fn piece_at(&self, t: u32, p: Vec3) -> u32 {
        let mut best = (f64::INFINITY, t);
        for piece in 0..self.triangles.len() as u32 {
            if self.from[piece as usize] == t {
                let corners = self.triangles[piece as usize].map(|v| self.at(v));
                let distance = norm(sub(nearest_with_region(p, &corners).0, p));
                if distance < best.0 {
                    best = (distance, piece);
                }
            }
        }
        best.1
    }

    /// Whether triangle `t` faces the position `eye` (1), faces away from
    /// it (-1) or is seen edge on (0), decided exactly.
    fn facing(&self, t: u32, eye: Vec3) -> i8 {
        let coord = |p: Vec3| Coord3D {
            x: p[0],
            y: p[1],
            z: p[2],
        };
        let [a, b, c] = self.triangles[t as usize].map(|v| coord(self.at(v)));
        let seen = robust::orient3d(a, b, c, coord(eye));
        if seen > 0.0 {
            1
        } else if seen < 0.0 {
            -1
        } else {
            0
        }
    }

    /// Follow the surface from the position `p` in triangle `t` of the
    /// surface before it was scored, in the plane through `plane`, away
    /// towards the line of sight `limit` from `eye`, as far as the surface
    /// is seen as it is at `p`: to its border, to where it turns away from
    /// the eye, or to the last edge before `limit`. Returns the point the
    /// line comes to, which is made on an edge the plane crosses, or
    /// `None` if it crosses no edge on the way. No point is made at `p`.
    fn walk_out(
        &mut self,
        (t, p): (u32, Vec3),
        plane: [Vec3; 3],
        eye: Vec3,
        limit: Vec3,
    ) -> Option<u32> {
        let snap = self.snap;
        let side = |at: Vec3| side_within(&plane, at, snap);
        let across = crate::math::cross(sub(plane[1], plane[0]), sub(plane[2], plane[0]));
        // How far a position is seen from `p` towards `limit`, as an
        // angle at the eye.
        let towards = seen_along(eye, sub(p, eye), limit, across);
        let end = towards([0, 1, 2].map(|k| eye[k] + limit[k]));
        let within = |at: Vec3| towards(at) < end;
        let piece = self.piece_at(t, p);
        let seen = self.facing(piece, eye);
        // Out of the triangle the position is in.
        let ids = self.triangles[piece as usize];
        let mut first = Vec::new();
        for k in 0..3 {
            let (u, w) = (ids[k], ids[(k + 1) % 3]);
            self.edge_ways((u, side(self.at(u))), (w, side(self.at(w))), &mut first);
        }
        let choose = |ways: Vec<Way>, here: Vec3| {
            let mut best: Option<(f64, Way)> = None;
            for way in ways {
                let forward = (towards(way.2) - towards(here)) / norm(sub(way.2, here));
                if forward.partial_cmp(&0.0) == Some(Ordering::Greater)
                    && within(way.2)
                    && best.is_none_or(|(most, _)| forward > most)
                {
                    best = Some((forward, way));
                }
            }
            best.map(|(_, way)| way)
        };
        let (way, to, at) = choose(first, p)?;
        let mut current = match way {
            Some((a, b)) => self.split_edge(a, b, at),
            None => to,
        };
        let mut known = vec![current];
        let mut before = None;
        for _ in 0..=2 * self.triangles.len() {
            // On through the triangles that are seen as the first one is.
            let ways: Vec<Way> = (self.ways(current, before, &known, &side).into_iter())
                .filter(|&(_, t)| self.facing(t, eye) == seen)
                .map(|(way, _)| way)
                .collect();
            let Some((way, to, at)) = choose(ways, self.at(current)) else {
                break;
            };
            let next = match way {
                Some((a, b)) => self.split_edge(a, b, at),
                None => to,
            };
            known.push(next);
            (before, current) = (Some(current), next);
        }
        Some(current)
    }

    /// Follow the surface from point `start` to point `end` in the plane
    /// through `plane`, which both lie in, and add the points on the way
    /// to `line`, `end` included. Where the plane crosses an edge, the
    /// edge is split. `along` tells how far along the line a position is,
    /// as the line is seen: it grows from `start` to `end`.
    fn walk(
        &mut self,
        (start, end): (u32, u32),
        plane: [Vec3; 3],
        along: &impl Fn(Vec3) -> f64,
        line: &mut Vec<u32>,
    ) -> Result<(), String> {
        let snap = self.snap;
        let whole = along(self.at(end));
        // A point close to the plane is in it only between the two ends,
        // as the line is seen: one past the end would be taken for the
        // way on, and the end missed.
        let side = |at: Vec3| {
            let far = along(at);
            let between = far > 0.0 && far < whole;
            side_within(&plane, at, if between { snap } else { 0.0 })
        };
        let mut current = start;
        let mut before = None;
        // On the way: the points of the line, which lie in the plane as
        // they were made in it.
        let mut on_the_way = vec![start, end];
        for _ in 0..=2 * self.triangles.len() {
            if self.around[current as usize]
                .iter()
                .any(|&t| self.triangles[t as usize].contains(&end))
            {
                line.push(end);
                return Ok(());
            }
            let here = self.at(current);
            // The ways on from here: to a point in the plane, or across
            // an edge the plane crosses. The one that gets on along the
            // line most directly is taken.
            let mut best: Option<(f64, Way)> = None;
            for (way, _) in self.ways(current, before, &on_the_way, &side) {
                let forward = (along(way.2) - along(here)) / norm(sub(way.2, here));
                if forward.partial_cmp(&0.0) == Some(Ordering::Greater)
                    && best.is_none_or(|(most, _)| forward > most)
                {
                    best = Some((forward, way));
                }
            }
            let Some((_, (way, to, at))) = best else {
                return Err("the surface ends or turns away from the line there".into());
            };
            let next = match way {
                Some((a, b)) => self.split_edge(a, b, at),
                None => to,
            };
            if along(self.at(next)) > whole {
                return Err("the line along the surface passes its end without meeting it".into());
            }
            on_the_way.push(next);
            line.push(next);
            (before, current) = (Some(current), next);
        }
        Err("the line along the surface does not come to its end".into())
    }
}

/// Score a line through `places` into `mesh`, each piece of it in the
/// plane that `sight` gives. Places that follow each other at the same
/// point count once. Triangles keep the way they go around.
///
/// A piece that cannot be followed from one place to the next along the
/// surface is an error, and so is a piece that is seen end on: the surface
/// must go on between its ends without a border or a fold away from the
/// eye.
pub fn score(mesh: &TriMesh, places: &[Place], sight: Sight) -> Result<Scored, Error> {
    score_within(mesh, places, sight, 0.0)
}

/// [`score`], with the points of the surface closer than `snap` to the
/// plane of a piece of the line taken to be in it: the line goes through
/// them.
pub fn score_within(
    mesh: &TriMesh,
    places: &[Place],
    sight: Sight,
    snap: f64,
) -> Result<Scored, Error> {
    if places.len() < 2 {
        return Err(Error::InvalidInput(
            "a line to score needs two places at least".into(),
        ));
    }
    let (points, triangles) = (mesh.points.len(), mesh.triangles.len());
    let mut work = Work::new(mesh, snap);
    let mut line: Vec<u32> = Vec::new();
    for (i, &place) in places.iter().enumerate() {
        let next = work.point_at(place, triangles, points)?;
        let Some(&last) = line.last() else {
            line.push(next);
            continue;
        };
        if next == last {
            continue;
        }
        let (a, b) = (work.at(last), work.at(next));
        let plane = match sight {
            Sight::From(eye) => [eye, a, b],
            Sight::Along(direction) => [a, b, [0, 1, 2].map(|k| a[k] + direction[k])],
        };
        let across = crate::math::cross(sub(plane[1], plane[0]), sub(plane[2], plane[0]));
        if norm(across).partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(Error::InvalidInput(format!(
                "the line is seen end on between its places {i} and {}",
                i + 1
            )));
        }
        // How far along the line a position is, as it is seen.
        let heading = sub(b, a);
        let along: Box<dyn Fn(Vec3) -> f64> = match sight {
            Sight::From(eye) => Box::new(seen_along(eye, sub(a, eye), sub(b, eye), across)),
            Sight::Along(direction) => {
                // Across the direction of sight.
                let off = dot(heading, direction) / dot(direction, direction);
                let seen = [0, 1, 2].map(|k| heading[k] - off * direction[k]);
                Box::new(move |at: Vec3| dot(sub(at, a), seen))
            }
        };
        work.walk((last, next), plane, &along, &mut line)
            .map_err(|why| {
                Error::InvalidInput(format!(
                    "the line cannot be scored between its places {i} and {}: {why}",
                    i + 1
                ))
            })?;
    }
    if line.len() < 2 {
        return Err(Error::InvalidInput(
            "the places of the line are all at one point".into(),
        ));
    }
    Ok(Scored {
        mesh: TriMesh {
            points: work.points,
            triangles: work.triangles,
        },
        from: work.from,
        splits: work.splits,
        lines: vec![line],
        skipped: 0,
    })
}

/// Score a line into `mesh` as it is drawn over the surface seen from
/// `eye`: wherever the line lies over the surface that is seen, and only
/// there. The line is in straight `pieces`, each given by looks along it
/// from its start to its end, close enough to each other to tell where
/// the surface is seen under the line; the last look of a piece is the
/// first of the next.
///
/// Under a piece, the line runs through every stretch of looks that see
/// the surface. Where the piece starts or ends on the surface, the line
/// has a point there. Where it comes onto the surface from beside it, or
/// leaves it, the line reaches the border of the surface, or the edge
/// where the surface turns away from the eye, or the last edge before
/// the look that does not see the surface: no point is made inside a
/// triangle there. A stretch along which the surface does not go on from
/// one end to the other is left out and counted.
pub fn score_seen(mesh: &TriMesh, eye: Vec3, pieces: &[Vec<Glance>]) -> Result<Scored, Error> {
    let (points, triangles) = (mesh.points.len(), mesh.triangles.len());
    let mut work = Work::new(mesh, 0.0);
    let mut lines: Vec<Vec<u32>> = Vec::new();
    let mut skipped = 0;
    for piece in pieces {
        let Some((first, last)) = piece.first().zip(piece.last()) else {
            continue;
        };
        let towards = |direction: Vec3| [0, 1, 2].map(|k| eye[k] + direction[k]);
        let plane = [eye, towards(first.direction), towards(last.direction)];
        let across = crate::math::cross(first.direction, last.direction);
        if norm(across).partial_cmp(&0.0) != Some(Ordering::Greater) {
            continue;
        }
        let mut i = 0;
        while i < piece.len() {
            if piece[i].place.is_none() {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < piece.len() && piece[j + 1].place.is_some() {
                j += 1;
            }
            // The end of the stretch at look `k`: the place itself where
            // the piece ends there, and else as far out towards the look
            // `beyond` as the surface is seen.
            let end = |work: &mut Work, k: usize, beyond: Option<usize>| {
                let place = piece[k].place.expect("a look that sees the surface");
                if let (Some(beyond), Place::Face(t, p)) = (beyond, place)
                    && let Some(v) = work.walk_out((t, p), plane, eye, piece[beyond].direction)
                {
                    return Ok(v);
                }
                work.point_at(place, triangles, points)
            };
            let start = end(&mut work, i, i.checked_sub(1))?;
            let finish = end(&mut work, j, Some(j + 1).filter(|&k| k < piece.len()))?;
            i = j + 1;
            if start == finish {
                continue;
            }
            // A stretch that starts where the last one ended goes on with
            // its line; any other starts a line.
            let mut line = match lines.last() {
                Some(line) if line.last() == Some(&start) => lines.pop().expect("the last"),
                _ => vec![start],
            };
            let so_far = line.len();
            let along = seen_along(eye, first.direction, last.direction, across);
            if work
                .walk((start, finish), plane, &along, &mut line)
                .is_err()
            {
                line.truncate(so_far);
                skipped += 1;
            }
            if line.len() > 1 {
                lines.push(line);
            }
        }
    }
    if lines.is_empty() {
        return Err(Error::InvalidInput(match skipped {
            0 => "the line does not lie over the surface as it is seen".into(),
            _ => "the surface does not go on under the line from where it is first seen to \
                  where it is last seen"
                .into(),
        }));
    }
    Ok(Scored {
        mesh: TriMesh {
            points: work.points,
            triangles: work.triangles,
        },
        from: work.from,
        splits: work.splits,
        lines,
        skipped,
    })
}

/// The lines that edges make, each edge given at both its points in
/// `next`: from a point where a line ends or lines meet to the next such
/// point, and the closed lines that are left, each from its point with the
/// smallest number.
fn lines_along(next: &BTreeMap<u32, Vec<u32>>) -> Vec<Vec<u32>> {
    let mut used: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut lines = Vec::new();
    for ends_only in [true, false] {
        for (&start, ways) in next {
            if ends_only && ways.len() == 2 {
                continue;
            }
            for &to in ways {
                if !used.insert((start.min(to), start.max(to))) {
                    continue;
                }
                let mut line = vec![start, to];
                let (mut before, mut current) = (start, to);
                while current != start
                    && let [a, b] = next[&current][..]
                {
                    let on = if a == before { b } else { a };
                    if !used.insert((current.min(on), current.max(on))) {
                        break;
                    }
                    line.push(on);
                    (before, current) = (current, on);
                }
                lines.push(line);
            }
        }
    }
    lines
}

/// Score a line into `mesh` as it is drawn over it seen from `eye`,
/// through all of the surface under the line: what is seen, and what lies
/// behind it. The line is in straight pieces between `corners`, each the
/// direction of sight to a corner of the line. A corner that was taken to
/// a point or an edge of the surface has that as its place, and the line
/// goes through it; a place in a triangle is not used.
///
/// A piece of the line lies in the plane through its two ends and the
/// eye, and is seen over the part of that plane between the lines of
/// sight to its ends. Every edge that crosses that part of the plane is
/// split where it does, which joins the points made by edges. Where the
/// line of sight to a corner meets a triangle, a point is made in it, for
/// the line to end at or to turn at. Whether an edge crosses within the
/// piece is decided exactly, from the side of the line of sight to each
/// end that the edge passes on. The pieces are scored one after another,
/// each into the surface with the pieces before it, so that a line that
/// crosses itself gets a point there.
pub fn score_through(mesh: &TriMesh, eye: Vec3, corners: &[Glance]) -> Result<Scored, Error> {
    score_through_within(mesh, eye, corners, 0.0)
}

/// [`score_through`], with the points of the surface closer than `snap`
/// to the plane of a piece of the line taken to be in it.
pub fn score_through_within(
    mesh: &TriMesh,
    eye: Vec3,
    corners: &[Glance],
    snap: f64,
) -> Result<Scored, Error> {
    use crate::math::cross;
    if corners.len() < 2 {
        return Err(Error::InvalidInput(
            "a line to score needs two places at least".into(),
        ));
    }
    let (points, triangles) = (mesh.points.len(), mesh.triangles.len());
    let mut work = Work::new(mesh, snap);
    let towards = |direction: Vec3| [0, 1, 2].map(|k| eye[k] + direction[k]);
    // The points on the line of sight to each corner, once they are made.
    let mut at_corner: Vec<Option<Vec<u32>>> = vec![None; corners.len()];
    // For the points of the line, the pieces they lie on.
    let mut on: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    // A point made on an edge between two points of a piece lies on that
    // piece too.
    let mut told = 0;
    let mut pass_on = |work: &Work, on: &mut BTreeMap<u32, Vec<usize>>| {
        for &[a, b, m] in &work.splits[told..] {
            if let (Some(x), Some(y)) = (on.get(&a), on.get(&b)) {
                let both: Vec<usize> = x.iter().copied().filter(|k| y.contains(k)).collect();
                if !both.is_empty() {
                    on.entry(m).or_default().extend(both);
                }
            }
        }
        told = work.splits.len();
    };
    for k in 0..corners.len() - 1 {
        let (first, last) = (corners[k].direction, corners[k + 1].direction);
        let across = cross(first, last);
        if norm(across).partial_cmp(&0.0) != Some(Ordering::Greater) {
            continue; // a piece without length
        }
        let mut known = Vec::new();
        for j in [k, k + 1] {
            if at_corner[j].is_none() {
                at_corner[j] = Some(work.pierce(eye, &corners[j], triangles, points)?);
                pass_on(&work, &mut on);
            }
            known.extend(at_corner[j].iter().flatten().copied());
        }
        known.sort_unstable();
        let ends = [towards(first), towards(last)];
        let plane = [eye, ends[0], ends[1]];
        // A position of the plane within the piece, and a line across the
        // plane through it: the piece lies on the side of the line of
        // sight to each of its ends that this line passes on.
        let within = [0, 1, 2].map(|i| eye[i] + first[i] + last[i]);
        let off = across.map(|x| x * norm(first) / norm(across));
        let out = [-1.0, 1.0].map(|way| [0, 1, 2].map(|i| within[i] + way * off[i]));
        let [o, p, q] = plane.map(coord);
        let from_side = sign(robust::orient3d(o, p, q, coord(out[0])));
        let passes = |end: Vec3, a: Vec3, b: Vec3, side_of_a: i8| {
            sign(robust::orient3d(coord(eye), coord(end), coord(a), coord(b))) * side_of_a
        };
        let inner = ends.map(|end| passes(end, out[0], out[1], from_side));
        if from_side == 0 || inner.contains(&0) {
            continue;
        }
        // The same for a point in the plane: its side of the plane
        // through the line of sight that stands on the piece's plane.
        let walls = ends.map(|end| [eye, end, [0, 1, 2].map(|i| end[i] + off[i])]);
        let inside = walls.map(|wall| sign(side_of(&wall, within)));
        let side: Vec<f64> = (0..work.points.len() as u32)
            .map(|v| match known.binary_search(&v) {
                Ok(_) => 0.0,
                Err(_) => side_within(&plane, work.at(v), work.snap),
            })
            .collect();
        let mut piece: Vec<u32> = known.clone();
        for v in 0..work.points.len() as u32 {
            if side[v as usize] == 0.0 && known.binary_search(&v).is_err() {
                let at = work.at(v);
                let seen = (0..2).all(|j| {
                    let here = sign(side_of(&walls[j], at));
                    here == 0 || here == inside[j]
                });
                if seen {
                    piece.push(v);
                }
            }
        }
        // The edges the plane crosses, each once.
        let mut crossed: Vec<(u32, u32)> = Vec::new();
        for ids in &work.triangles {
            for i in 0..3 {
                let (u, w) = (ids[i], ids[(i + 1) % 3]);
                if sign(side[u as usize]) * sign(side[w as usize]) < 0 {
                    crossed.push((u.min(w), u.max(w)));
                }
            }
        }
        crossed.sort_unstable();
        crossed.dedup();
        for (a, b) in crossed {
            let (sa, sb) = (side[a as usize], side[b as usize]);
            let (pa, pb) = (work.at(a), work.at(b));
            if (0..2).any(|j| passes(ends[j], pa, pb, sign(sa)) != inner[j]) {
                continue; // beside the piece, or at a corner of the line
            }
            let part = sa / (sa - sb);
            let at = [0, 1, 2].map(|i| {
                (pa[i] + part * (pb[i] - pa[i])).clamp(pa[i].min(pb[i]), pa[i].max(pb[i]))
            });
            // A crossing that falls on an end of the edge is that point.
            piece.push(if at == pa {
                a
            } else if at == pb {
                b
            } else {
                work.split_edge(a, b, at)
            });
        }
        for v in piece {
            let pieces = on.entry(v).or_default();
            if !pieces.contains(&k) {
                pieces.push(k);
            }
        }
        pass_on(&work, &mut on);
    }
    // The edges between two points of one piece make the lines.
    let mut next: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for ids in &work.triangles {
        for i in 0..3 {
            let (u, w) = (ids[i], ids[(i + 1) % 3]);
            if let (Some(x), Some(y)) = (on.get(&u), on.get(&w))
                && x.iter().any(|k| y.contains(k))
            {
                next.entry(u).or_default().push(w);
                next.entry(w).or_default().push(u);
            }
        }
    }
    for ways in next.values_mut() {
        ways.sort_unstable();
        ways.dedup();
    }
    let lines = lines_along(&next);
    if lines.is_empty() {
        return Err(Error::InvalidInput(
            "the line does not lie over the surface as it is seen".into(),
        ));
    }
    Ok(Scored {
        mesh: TriMesh {
            points: work.points,
            triangles: work.triangles,
        },
        from: work.from,
        splits: work.splits,
        lines,
        skipped: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::cross;

    /// The unit square in z = 0 as `n` by `n` squares of two triangles.
    fn square(n: usize) -> TriMesh {
        let mut mesh = TriMesh::default();
        for j in 0..=n {
            for i in 0..=n {
                mesh.points
                    .push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
            }
        }
        let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..n {
            for i in 0..n {
                mesh.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                mesh.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        mesh
    }

    fn area(mesh: &TriMesh) -> f64 {
        mesh.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| mesh.points[v as usize]);
                0.5 * norm(cross(sub(b, a), sub(c, a)))
            })
            .sum()
    }

    /// Every pair of points that follow each other in `line` is an edge.
    fn is_joined(mesh: &TriMesh, line: &[u32]) -> bool {
        line.windows(2).all(|w| {
            mesh.triangles
                .iter()
                .any(|t| t.contains(&w[0]) && t.contains(&w[1]))
        })
    }

    fn place(mesh: &TriMesh, p: Vec3) -> Place {
        let tree = Bvh::new(
            mesh.triangles
                .iter()
                .map(|t| t.map(|v| mesh.points[v as usize]))
                .collect(),
        );
        Place::near(mesh, &tree, p).unwrap()
    }

    // A line across a flat square, seen from above: its points lie on the
    // line and are joined by edges, every triangle faces up as before and
    // the area is the same.
    #[test]
    fn a_line_is_scored_across_triangles() {
        let mesh = square(4);
        let (from, to) = ([0.1, 0.15, 0.0], [0.9, 0.62, 0.0]);
        let places = [place(&mesh, from), place(&mesh, to)];
        assert!(matches!(places[0], Place::Face(..)));
        let scored = score(&mesh, &places, Sight::Along([0.0, 0.0, -1.0])).unwrap();
        assert!(scored.lines[0].len() > 4, "{:?}", scored.lines[0]);
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        assert_eq!(scored.mesh.points[scored.lines[0][0] as usize], from);
        assert_eq!(
            *scored.lines[0].last().unwrap() as usize,
            mesh.points.len() + 1
        );
        let along = sub(to, from);
        let mut before = 0.0;
        for &v in &scored.lines[0] {
            let p = sub(scored.mesh.points[v as usize], from);
            assert!(norm(cross(p, along)) < 1e-15, "point {v} is off the line");
            let way = dot(p, along);
            assert!(way >= before);
            before = way;
        }
        for t in &scored.mesh.triangles {
            let [a, b, c] = t.map(|v| scored.mesh.points[v as usize]);
            assert!(cross(sub(b, a), sub(c, a))[2] > 0.0);
        }
        assert!((area(&scored.mesh) - 1.0).abs() < 1e-12);
        // The triangles of the square keep their numbers for one piece.
        assert_eq!(scored.from[..mesh.triangles.len()], scored.from[..32]);
        assert!((0..32).all(|t| scored.from[t] == t as u32));
        assert!(scored.is_whole(31) && !scored.is_whole(0));
    }

    // A line from a point of the surface through a point on an edge to
    // another point: it uses the points and edges that are there, and
    // the same line a second time changes nothing more.
    #[test]
    fn a_line_uses_the_points_and_edges_there_are() {
        let mesh = square(2);
        // Along the diagonal of the first square: an edge already.
        let scored = score(
            &mesh,
            &[Place::Point(0), Place::Point(4)],
            Sight::Along([0.0, 0.0, -1.0]),
        )
        .unwrap();
        assert_eq!(scored.mesh, mesh);
        assert_eq!(scored.lines[0], [0, 4]);
        // From the corner to the middle of the far side of the square:
        // through the point in the middle of the diagonal edge.
        let scored = score(
            &mesh,
            &[Place::Point(0), Place::Edge(5, 8, 0.5)],
            Sight::Along([0.0, 0.0, -1.0]),
        )
        .unwrap();
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        let end = *scored.lines[0].last().unwrap();
        assert_eq!(scored.mesh.points[end as usize], [1.0, 0.75, 0.0]);
        assert_eq!(scored.follow(&[5, 8]), [5, end, 8]);
        let again = score(
            &scored.mesh,
            &[Place::Point(0), Place::Point(end)],
            Sight::Along([0.0, 0.0, -1.0]),
        )
        .unwrap();
        assert_eq!(again.mesh, scored.mesh);
        assert_eq!(again.lines[0], scored.lines[0]);
    }

    // Several places in one triangle, as a line drawn by hand has: the
    // later ones are found in the pieces the earlier ones left.
    // A line that passes points of the surface closely: on its own it
    // makes points beside them, with triangles almost without area
    // between; with a distance to snap within, it goes through them
    // (Botsch and Kobbelt 2001, section 4).
    #[test]
    fn a_line_goes_through_the_points_it_passes_closer_than_the_snap() {
        let mesh = square(4);
        // Across the diagonals of the squares, a little beside the points
        // where they meet.
        let (from, to) = ([0.1, 0.90001, 0.0], [0.9, 0.10001, 0.0]);
        let places = [place(&mesh, from), place(&mesh, to)];
        let sight = Sight::Along([0.0, 0.0, 1.0]);
        let least = |mesh: &TriMesh| {
            (mesh.triangles.iter())
                .map(|t| {
                    let [a, b, c] = t.map(|v| mesh.points[v as usize]);
                    0.5 * norm(cross(sub(b, a), sub(c, a)))
                })
                .fold(f64::INFINITY, f64::min)
        };
        // The points of the square that the line passes.
        let passed = [16, 12, 8];

        let beside = score(&mesh, &places, sight).unwrap();
        assert!(passed.iter().all(|v| !beside.lines[0].contains(v)));
        assert!(least(&beside.mesh) < 1e-5, "{}", least(&beside.mesh));

        let through = score_within(&mesh, &places, sight, 1e-4).unwrap();
        let line = &through.lines[0];
        assert!(passed.iter().all(|v| line.contains(v)), "{line:?}");
        assert!(is_joined(&through.mesh, line));
        assert!((area(&through.mesh) - 1.0).abs() < 1e-12);
        assert!(least(&through.mesh) > 1e-3, "{}", least(&through.mesh));
        // The two places and the middles of four diagonals are new points.
        assert_eq!(through.mesh.points.len(), mesh.points.len() + 6);
    }

    // A point close to the plane of the line, but past its end, is not
    // taken for the way on: the line ends at its place.
    #[test]
    fn a_line_does_not_snap_to_a_point_past_its_end() {
        let mesh = square(4);
        let (from, to) = ([0.6, 0.50001, 0.0], [0.7499, 0.50002, 0.0]);
        let places = [place(&mesh, from), place(&mesh, to)];
        let scored = score_within(&mesh, &places, Sight::Along([0.0, 0.0, 1.0]), 5e-5).unwrap();
        let line = &scored.lines[0];
        assert!(!line.contains(&13), "{line:?}");
        let end = scored.mesh.points[*line.last().unwrap() as usize];
        assert!(norm(sub(end, to)) < 1e-12, "{end:?}");
        assert!(is_joined(&scored.mesh, line));
    }

    // A place closer to a point than the snap is that point, and else one
    // closer to an edge is on the edge.
    #[test]
    fn a_place_snaps_to_a_point_or_an_edge_near_it() {
        let mesh = square(4);
        let tree = Bvh::new(
            (mesh.triangles.iter())
                .map(|t| t.map(|v| mesh.points[v as usize]))
                .collect(),
        );
        let near = |p: Vec3, snap: f64| Place::near_within(&mesh, &tree, p, snap).unwrap();
        let beside_point = [0.50002, 0.50001, 0.0];
        assert!(matches!(near(beside_point, 0.0), Place::Face(..)));
        assert_eq!(near(beside_point, 1e-4), Place::Point(12));
        let beside_edge = [0.6, 0.50001, 0.0];
        assert!(matches!(near(beside_edge, 0.0), Place::Face(..)));
        match near(beside_edge, 1e-4) {
            Place::Edge(a, b, part) => {
                assert_eq!([a.min(b), a.max(b)], [12, 13]);
                let part = if a == 12 { part } else { 1.0 - part };
                assert!((part - 0.4).abs() < 1e-12, "{part}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn places_in_one_triangle_follow_what_was_split() {
        let mesh = square(1);
        let through = [[0.5, 0.1, 0.0], [0.7, 0.2, 0.0], [0.8, 0.5, 0.0]];
        let places = through.map(|p| Place::Face(0, p));
        let scored = score(&mesh, &places, Sight::From([0.5, 0.5, 3.0])).unwrap();
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        for p in through {
            let near = |q: &Vec3| norm(sub(*q, p)) < 1e-15;
            assert!(scored.mesh.points.iter().any(near), "no point at {p:?}");
        }
        assert!((area(&scored.mesh) - 1.0).abs() < 1e-12);
    }

    // A line over the fold of two faces, seen from a side from which both
    // show: it goes on across the fold in the plane of sight.
    #[test]
    fn a_line_goes_on_over_a_fold() {
        // Two unit squares: one in z = 0, one standing on its far edge.
        let mut mesh = square(1);
        mesh.points.extend([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]);
        mesh.triangles.extend([[2, 3, 5], [2, 5, 4]]);
        let eye = [0.5, -3.0, 4.0];
        let places = [
            Place::Face(0, [0.6, 0.3, 0.0]),
            Place::Face(2, [0.4, 1.0, 0.6]),
        ];
        let scored = score(&mesh, &places, Sight::From(eye)).unwrap();
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        // One of its points is on the fold.
        assert!(scored.lines[0].iter().any(|&v| {
            let p = scored.mesh.points[v as usize];
            p[1] == 1.0 && p[2] == 0.0
        }));
    }

    // A line drawn across a square from beside it to beside it, seen from
    // above: it is scored from border to border, with points on the edges
    // it crosses only.
    #[test]
    fn a_line_drawn_from_beside_the_surface_reaches_its_borders() {
        let mesh = square(4);
        let eye = [0.5, 0.5, 10.0];
        let look = |x: f64, y: f64| sub([x, y, 0.0], eye);
        let piece = Glance::along(&mesh, eye, look(-0.5, 0.3), look(1.5, 0.45), 40);
        assert!(piece[0].place.is_none() && piece[40].place.is_none());
        let scored = score_seen(&mesh, eye, &[piece]).unwrap();
        assert_eq!(scored.skipped, 0);
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        let ends = [scored.lines[0][0], *scored.lines[0].last().unwrap()];
        let xs = ends.map(|v| scored.mesh.points[v as usize][0]);
        assert_eq!(xs, [0.0, 1.0], "the line ends on the borders");
        // Every point made is on an edge of the square's triangles: none
        // inside one, so every triangle touched is cut in two or three.
        for &v in &scored.lines[0] {
            let p = scored.mesh.points[v as usize];
            let on_grid = |x: f64| (x * 4.0).fract() == 0.0;
            let across = (p[0] - p[1]) * 4.0;
            let on_diagonal = (across - across.round()).abs() < 1e-12;
            assert!(on_grid(p[0]) || on_grid(p[1]) || on_diagonal, "{p:?}");
        }
        assert!((area(&scored.mesh) - 1.0).abs() < 1e-12);
    }

    // A line that starts on the surface and ends beside it has a point
    // where it starts; a line over a cube from beside it reaches the
    // edges where the cube turns away from the eye, and leaves the faces
    // behind alone.
    #[test]
    fn a_line_drawn_over_a_body_ends_where_it_turns_away() {
        let mesh = square(2);
        let eye = [0.5, 0.5, 10.0];
        let look = |x: f64, y: f64| sub([x, y, 0.0], eye);
        let piece = Glance::along(&mesh, eye, look(0.3, 0.2), look(1.4, 0.3), 30);
        let scored = score_seen(&mesh, eye, &[piece]).unwrap();
        let start = scored.mesh.points[scored.lines[0][0] as usize];
        assert!(norm(sub(start, [0.3, 0.2, 0.0])) < 1e-12);
        assert_eq!(
            scored.mesh.points[*scored.lines[0].last().unwrap() as usize][0],
            1.0
        );
        // A unit cube seen from above its top, a little to the side: the
        // line across the top stops at the edges of the top.
        let cube = crate::primitive::box_surface([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let eye = [0.5, 0.5, 6.0];
        let look = |x: f64, y: f64| sub([x, y, 1.0], eye);
        let piece = Glance::along(&cube, eye, look(-0.4, 0.37), look(1.4, 0.61), 60);
        let scored = score_seen(&cube, eye, &[piece]).unwrap();
        assert!(is_joined(&scored.mesh, &scored.lines[0]));
        for &v in &scored.lines[0] {
            assert_eq!(scored.mesh.points[v as usize][2], 1.0);
        }
        let ends = [scored.lines[0][0], *scored.lines[0].last().unwrap()];
        assert_eq!(ends.map(|v| scored.mesh.points[v as usize][0]), [0.0, 1.0]);
        // Beside the surface altogether, nothing is scored.
        let off = Glance::along(&cube, eye, look(-3.0, 0.0), look(-2.0, 0.5), 10);
        let none = score_seen(&cube, eye, &[off]);
        assert!(none.unwrap_err().to_string().contains("does not lie over"));
    }

    #[test]
    fn lines_that_cannot_be_scored_are_refused() {
        let mesh = square(2);
        let down = Sight::Along([0.0, 0.0, -1.0]);
        let one = score(&mesh, &[Place::Point(0)], down);
        assert!(one.unwrap_err().to_string().contains("two places"));
        let same = score(&mesh, &[Place::Point(0), Place::Point(0)], down);
        assert!(same.unwrap_err().to_string().contains("all at one point"));
        let missing = score(&mesh, &[Place::Point(0), Place::Point(99)], down);
        assert!(missing.unwrap_err().to_string().contains("no point 99"));
        // Seen along the line itself.
        let end_on = score(
            &mesh,
            &[Place::Point(0), Place::Point(8)],
            Sight::Along([1.0, 1.0, 0.0]),
        );
        assert!(end_on.unwrap_err().to_string().contains("end on"));
        // Two squares apart: the line would have to leave the surface.
        let mut apart = square(1);
        let shifted: Vec<Vec3> = apart
            .points
            .iter()
            .map(|p| [p[0] + 3.0, p[1], 0.0])
            .collect();
        apart.points.extend(shifted);
        apart.triangles.extend([[4, 5, 7], [4, 7, 6]]);
        let off = score(&apart, &[Place::Point(0), Place::Point(7)], down);
        assert!(off.unwrap_err().to_string().contains("cannot be scored"));
    }

    /// The cube from 0 to 1, two triangles a side, facing out.
    fn cube() -> TriMesh {
        let points = (0..8)
            .map(|i| [(i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2 & 1) as f64])
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let triangles = quads
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        TriMesh { points, triangles }
    }

    fn volume(mesh: &TriMesh) -> f64 {
        mesh.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| mesh.points[v as usize]);
                dot(a, cross(b, c)) / 6.0
            })
            .sum()
    }

    /// Every edge has two triangles, which pass it in opposite ways.
    fn is_closed(mesh: &TriMesh) -> bool {
        let mut sides = BTreeMap::new();
        for t in &mesh.triangles {
            for i in 0..3 {
                *sides.entry((t[i], t[(i + 1) % 3])).or_insert(0) += 1;
            }
        }
        sides
            .iter()
            .all(|(&(a, b), &n)| n == 1 && sides.get(&(b, a)) == Some(&1))
    }

    fn corner(eye: Vec3, at: Vec3) -> Glance {
        Glance {
            direction: sub(at, eye),
            place: None,
        }
    }

    // A line drawn across a cube from beside it to beside it, cut through:
    // it goes all around the cube, over the faces that are seen and those
    // behind, as one closed line in the plane of the line and the eye.
    #[test]
    fn a_line_through_a_body_goes_all_round_it() {
        let mesh = cube();
        let eye = [0.5, -8.0, 0.4];
        let line = [[-1.0, 0.0, 0.3], [2.0, 0.0, 0.45]].map(|at| corner(eye, at));
        let scored = score_through(&mesh, eye, &line).unwrap();
        assert_eq!(scored.lines.len(), 1, "{:?}", scored.lines);
        let round = &scored.lines[0];
        assert_eq!(round.first(), round.last());
        assert!(is_joined(&scored.mesh, round));
        // Over the front and the back, and the two sides between.
        let at = |v: &u32| scored.mesh.points[*v as usize];
        for (axis, value) in [(1, 0.0), (1, 1.0), (0, 0.0), (0, 1.0)] {
            assert!(round.iter().any(|v| at(v)[axis] == value));
        }
        let plane = [eye, [-1.0, 0.0, 0.3], [2.0, 0.0, 0.45]];
        for v in round {
            assert_eq!(side_of(&plane, at(v)), 0.0, "{:?}", at(v));
        }
        // The shape is what it was.
        assert!(is_closed(&scored.mesh));
        assert!((volume(&scored.mesh) - 1.0).abs() < 1e-12);
        assert!((area(&scored.mesh) - 6.0).abs() < 1e-12);
        // What is seen only is cut by the other knife: the front alone.
        let seen: Vec<Vec<Glance>> = vec![Glance::along(
            &mesh,
            eye,
            line[0].direction,
            line[1].direction,
            50,
        )];
        let front = score_seen(&mesh, eye, &seen).unwrap();
        assert!(front.mesh.points.len() < scored.mesh.points.len());
        // The same line again finds its points and makes none.
        let again = score_through(&scored.mesh, eye, &line).unwrap();
        assert_eq!(again.mesh, scored.mesh);
        assert_eq!(again.lines, scored.lines);
    }

    // A line that ends over the body, cut through: it has an end in the
    // face that is seen there and one in the face behind it, and goes
    // from one to the other around the side the line came from.
    #[test]
    fn a_line_through_a_body_ends_in_the_faces_under_its_end() {
        let mesh = cube();
        let eye = [0.5, -8.0, 0.4];
        let line = [[-1.0, 0.0, 0.3], [0.6, 0.0, 0.35]].map(|at| corner(eye, at));
        let scored = score_through(&mesh, eye, &line).unwrap();
        assert_eq!(scored.lines.len(), 1, "{:?}", scored.lines);
        let open = &scored.lines[0];
        assert!(is_joined(&scored.mesh, open));
        let at = |v: u32| scored.mesh.points[v as usize];
        let mut ends = [at(open[0]), at(*open.last().unwrap())];
        ends.sort_by(|a, b| a[1].total_cmp(&b[1]));
        // In the front face where the line was drawn to, and behind it.
        assert_eq!(ends[0], [0.6, 0.0, 0.35]);
        assert_eq!(ends[1][1], 1.0);
        let behind = sub(ends[1], eye);
        let sight = line[1].direction;
        assert!(norm(cross(behind, sight)) < 1e-12 * norm(behind) * norm(sight));
        // Around the side at x = 0, not the one at x = 1.
        assert!(open.iter().any(|&v| at(v)[0] == 0.0));
        assert!(open.iter().all(|&v| at(v)[0] < 1.0));
        assert!(is_closed(&scored.mesh));
        assert!((volume(&scored.mesh) - 1.0).abs() < 1e-12);
    }

    // A line with a corner over the body, and one that crosses itself: the
    // points at the corner and at the crossing are points of the lines.
    #[test]
    fn a_line_through_a_body_turns_and_crosses_itself() {
        let mesh = cube();
        let eye = [0.5, -8.0, 0.4];
        let turn = [[-1.0, 0.0, 0.3], [0.6, 0.0, 0.35], [0.7, 0.0, 2.0]];
        let scored = score_through(&mesh, eye, &turn.map(|at| corner(eye, at))).unwrap();
        let at = |scored: &Scored, v: u32| scored.mesh.points[v as usize];
        assert_eq!(scored.lines.len(), 1, "{:?}", scored.lines);
        let line = &scored.lines[0];
        assert!(is_joined(&scored.mesh, line));
        assert!(line.iter().any(|&v| at(&scored, v) == [0.6, 0.0, 0.35]));
        // From the side at x = 0 around to the top, at the front and behind.
        assert!(line.iter().any(|&v| at(&scored, v)[0] == 0.0));
        assert!(line.iter().filter(|&&v| at(&scored, v)[2] == 1.0).count() >= 2);
        assert!(is_closed(&scored.mesh));
        assert!((volume(&scored.mesh) - 1.0).abs() < 1e-12);

        let cross_over = [
            [-1.0, 0.0, 0.3],
            [2.0, 0.0, 0.5],
            [0.5, 0.0, 2.0],
            [0.4, 0.0, -1.0],
        ];
        let scored = score_through(&mesh, eye, &cross_over.map(|at| corner(eye, at))).unwrap();
        assert!(is_closed(&scored.mesh));
        assert!((volume(&scored.mesh) - 1.0).abs() < 1e-12);
        for line in &scored.lines {
            assert!(is_joined(&scored.mesh, line));
        }
        // The first and the third piece go all around and cross at the
        // front and behind: lines meet at those points, four at each.
        let mut ends: BTreeMap<u32, usize> = BTreeMap::new();
        for line in &scored.lines {
            for v in [line[0], *line.last().unwrap()] {
                *ends.entry(v).or_insert(0) += 1;
            }
        }
        let crossings: Vec<Vec3> = ends
            .iter()
            .filter(|&(_, &n)| n == 4)
            .map(|(&v, _)| at(&scored, v))
            .collect();
        assert_eq!(crossings.len(), 2, "{ends:?}");
        assert!(crossings.iter().any(|p| p[1] == 0.0));
        assert!(crossings.iter().any(|p| p[1] == 1.0));
    }

    // A corner of the line taken to a point of the surface: the line goes
    // through that point, and makes none beside it.
    #[test]
    fn a_line_through_a_body_passes_a_point_it_was_taken_to() {
        let mesh = cube();
        let eye = [0.3, -8.0, 0.4];
        // To the corner of the cube at (1, 0, 1), which is point 5.
        let to_point = Glance {
            direction: {
                let seen = sub(mesh.points[5], eye);
                seen.map(|x| x / norm(seen))
            },
            place: Some(Place::Point(5)),
        };
        let line = [corner(eye, [-1.0, 0.0, 0.3]), to_point];
        let scored = score_through(&mesh, eye, &line).unwrap();
        assert!(scored.lines.iter().any(|line| line.contains(&5)));
        for line in &scored.lines {
            assert!(is_joined(&scored.mesh, line));
        }
        // No two points of the surface are closer than they can be drawn.
        let points = &scored.mesh.points;
        for (i, a) in points.iter().enumerate() {
            for b in &points[..i] {
                assert!(norm(sub(*a, *b)) > 1e-6, "{a:?} {b:?}");
            }
        }
        assert!(is_closed(&scored.mesh));
        assert!((volume(&scored.mesh) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_line_through_beside_the_surface_is_refused() {
        let mesh = cube();
        let eye = [0.5, -8.0, 0.4];
        let beside = [[-3.0, 0.0, 0.3], [-2.0, 0.0, 0.9]].map(|at| corner(eye, at));
        let why = score_through(&mesh, eye, &beside).unwrap_err().to_string();
        assert!(why.contains("does not lie over the surface"), "{why}");
        assert!(score_through(&mesh, eye, &beside[..1]).is_err());
    }
}
