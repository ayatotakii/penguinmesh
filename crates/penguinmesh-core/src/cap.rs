//! Closing a surface where it is open: the borders of a surface, and faces
//! that fill those that lie in a plane across an axis, as a cut leaves
//! them (see [`crate::knife`]).
//!
//! The borders in one plane are filled together: what lies inside an odd
//! number of them. The border of a hole inside another border so stays a
//! hole in the face. The face is made of triangles between the points of
//! the borders alone, none added, so that it shares its edges with the
//! surface it closes.

use std::collections::{BTreeMap, BTreeSet};

use robust::{Coord, incircle, orient2d};

use crate::math::Vec3;
use crate::topology::{same_edge, sorted_sides};
use crate::{Error, TriMesh};

/// A border of a surface: edges with one triangle that hang together.
#[derive(Debug, Clone, PartialEq)]
pub struct Border {
    /// Its edges, each the other way around than its triangle goes: the way
    /// a face that closes the border goes around it.
    pub edges: Vec<(u32, u32)>,
    /// The axis and the coordinate of the plane across an axis that all
    /// its points lie in, if there is one.
    pub plane: Option<(usize, f64)>,
}

impl Border {
    /// The smallest and largest coordinates of its points.
    pub fn bounds(&self, mesh: &TriMesh) -> (Vec3, Vec3) {
        let points = self.edges.iter().map(|edge| mesh.points[edge.0 as usize]);
        points.fold(
            ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(lo, hi), p| {
                (
                    std::array::from_fn(|k| lo[k].min(p[k])),
                    std::array::from_fn(|k| hi[k].max(p[k])),
                )
            },
        )
    }
}

/// The borders of `mesh`, in the order of their first points.
pub fn borders(mesh: &TriMesh) -> Vec<Border> {
    let edges: Vec<(u32, u32)> = sorted_sides(mesh)
        .chunk_by(same_edge)
        .filter(|sides| sides.len() == 1)
        .map(|sides| {
            let (low, high, _, forward) = sides[0];
            if forward { (high, low) } else { (low, high) }
        })
        .collect();
    // Edges that share a point belong to one border, which is told by its
    // first point.
    let mut points: Vec<u32> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
    points.sort_unstable();
    points.dedup();
    let place = |v: u32| points.binary_search(&v).expect("a point of an edge");
    let mut first: Vec<usize> = (0..points.len()).collect();
    fn root(first: &mut [usize], mut v: usize) -> usize {
        while first[v] != v {
            first[v] = first[first[v]];
            v = first[v];
        }
        v
    }
    for &(a, b) in &edges {
        let (a, b) = (root(&mut first, place(a)), root(&mut first, place(b)));
        first[a.max(b)] = a.min(b);
    }
    let mut found: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
    for &edge in &edges {
        let border = root(&mut first, place(edge.0));
        found.entry(border).or_default().push(edge);
    }
    found
        .into_values()
        .map(|edges| {
            let first = mesh.points[edges[0].0 as usize];
            let plane = (0..3).find_map(|axis| {
                let flat = |edge: &(u32, u32)| mesh.points[edge.0 as usize][axis] == first[axis];
                edges.iter().all(flat).then_some((axis, first[axis] + 0.0))
            });
            Border { edges, plane }
        })
        .collect()
}

/// Faces that close borders.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Filled {
    /// The faces, with points of their own at the places of the points of
    /// the borders.
    pub mesh: TriMesh,
    /// The edges of the borders, as they were given, that the faces go
    /// around the same way as the triangle of the surface there: the
    /// surface faces the other way there than at the outermost borders,
    /// which the faces follow.
    pub against: Vec<(u32, u32)>,
}

/// Fill `borders`, borders of `mesh` that each lie in a plane across an
/// axis: those in one plane together, with triangles that go around the
/// outermost borders the other way than the surface does there. A surface
/// inside them that bounds the same region faces the other way if it is
/// turned as a body by itself is, to its outside: the edges there are told
/// (see [`Filled::against`]). Fails if a border
/// lies in no such plane, or if the borders in a plane cross or touch each
/// other or do not close.
pub fn fill(mesh: &TriMesh, borders: &[&Border]) -> Result<Filled, Error> {
    let mut planes: BTreeMap<(usize, u64), Vec<&Border>> = BTreeMap::new();
    for border in borders {
        let (axis, at) = border.plane.ok_or_else(|| {
            let (lo, hi) = border.bounds(mesh);
            Error::InvalidInput(format!(
                "the border between {lo:?} and {hi:?} does not lie in a plane across an axis: \
                 only such borders can be filled"
            ))
        })?;
        planes.entry((axis, at.to_bits())).or_default().push(border);
    }
    let mut filled = Filled::default();
    let mut number: BTreeMap<u32, u32> = BTreeMap::new();
    for ((axis, _), borders) in planes {
        let edges: Vec<(u32, u32)> = borders
            .iter()
            .flat_map(|border| border.edges.iter().copied())
            .collect();
        let (triangles, against) = fill_plane(mesh, axis, &edges, &[])?;
        filled.against.extend(against);
        for triangle in triangles {
            filled.mesh.triangles.push(triangle.map(|v| {
                *number.entry(v).or_insert_with(|| {
                    filled.mesh.points.push(mesh.points[v as usize]);
                    filled.mesh.points.len() as u32 - 1
                })
            }));
        }
    }
    Ok(filled)
}

/// The triangles that fill what lies inside an odd number of the closed
/// lines that `edges` make, edges of `mesh` in one plane across `axis`, and
/// the edges that they go around the other way than given. They go around
/// the outermost lines as given. `more` are points of `mesh` in the plane,
/// on none of the lines, that the triangles are to have as corners too
/// where they lie in what is filled.
#[allow(clippy::type_complexity)]
pub(crate) fn fill_plane(
    mesh: &TriMesh,
    axis: usize,
    edges: &[(u32, u32)],
    more: &[u32],
) -> Result<(Vec<[u32; 3]>, Vec<(u32, u32)>), Error> {
    // The points of the edges, and where they lie in the plane: seen from
    // the side the axis points to, with the other two axes in their order.
    let mut global: Vec<u32> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
    global.extend_from_slice(more);
    global.sort_unstable();
    global.dedup();
    let local = |v: u32| global.binary_search(&v).expect("a point of the edges") as u32;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let points: Vec<[f64; 2]> = global
        .iter()
        .map(|&p| {
            let p = mesh.points[p as usize];
            [p[u], p[v]]
        })
        .collect();
    let mut plane = Triangulation::new(points);
    plane.insert_all()?;
    let edges: Vec<(u32, u32)> = edges.iter().map(|&(a, b)| (local(a), local(b))).collect();
    for &(a, b) in &edges {
        plane.recover(a, b)?;
    }
    let depth = plane.depths(&edges)?;
    let inside = |t: u32| t != NONE && plane.alive[t as usize] && depth[t as usize] % 2 == 1;
    // Which way the triangles go around the edges: all of them, and those
    // of the outermost lines.
    let directed: BTreeSet<(u32, u32)> = edges.iter().copied().collect();
    let (mut with, mut against) = ([0usize; 2], [0usize; 2]);
    let mut triangles = Vec::new();
    for t in (0..plane.triangles.len() as u32).filter(|&t| inside(t)) {
        let [a, b, c] = plane.triangles[t as usize];
        for (k, side) in [(b, c), (c, a), (a, b)].into_iter().enumerate() {
            let other = plane.neighbors[t as usize][k];
            let outermost = depth[t as usize] == 1 && other != NONE && depth[other as usize] == 0;
            let agrees = usize::from(directed.contains(&side));
            let differs = usize::from(directed.contains(&(side.1, side.0)));
            with[0] += agrees;
            against[0] += differs;
            if outermost {
                with[1] += agrees;
                against[1] += differs;
            }
        }
        triangles.push([a, b, c]);
    }
    // As the outermost lines say; if they do not agree, as most edges say.
    let turn = match against[1].cmp(&with[1]) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => against[0] > with[0],
    };
    if turn {
        for triangle in &mut triangles {
            triangle.swap(1, 2);
        }
    }
    let sides: BTreeSet<(u32, u32)> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .collect();
    let wrong: Vec<(u32, u32)> = edges
        .iter()
        .filter(|&&(a, b)| sides.contains(&(b, a)))
        .map(|&(a, b)| (global[a as usize], global[b as usize]))
        .collect();
    let triangles = triangles
        .into_iter()
        .map(|t| t.map(|v| global[v as usize]))
        .collect();
    Ok((triangles, wrong))
}

const NONE: u32 = u32::MAX;

/// A triangulation of points in a plane, all inside one large triangle
/// whose three corners are the last points.
struct Triangulation {
    points: Vec<[f64; 2]>,
    /// The triangles, going around counterclockwise. Those taken out again
    /// stay in the list, not `alive`.
    triangles: Vec<[u32; 3]>,
    /// For every triangle, the triangle across the edge opposite each of
    /// its corners.
    neighbors: Vec<[u32; 3]>,
    alive: Vec<bool>,
    /// A triangle at every point.
    at_point: Vec<u32>,
    /// How many of the points are given: the others are the corners of the
    /// large triangle.
    given: u32,
}

fn duplicate() -> Error {
    Error::InvalidInput("two points of the borders lie at the same place".into())
}

fn crossing() -> Error {
    Error::InvalidInput("the borders cross or touch each other".into())
}

impl Triangulation {
    fn new(mut points: Vec<[f64; 2]>) -> Self {
        let given = points.len() as u32;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &points {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let middle = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        let size = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0);
        let far = 64.0 * size;
        points.extend([
            [middle[0] - far, middle[1] - far],
            [middle[0] + far, middle[1] - far],
            [middle[0], middle[1] + far],
        ]);
        Triangulation {
            at_point: vec![0; points.len()],
            points,
            triangles: vec![[given, given + 1, given + 2]],
            neighbors: vec![[NONE; 3]],
            alive: vec![true],
            given,
        }
    }

    fn coord(&self, v: u32) -> Coord<f64> {
        let [x, y] = self.points[v as usize];
        Coord { x, y }
    }

    /// Positive if `c` lies left of the line from `a` to `b`.
    fn orient(&self, a: u32, b: u32, c: u32) -> f64 {
        orient2d(self.coord(a), self.coord(b), self.coord(c))
    }

    /// Insert the given points, in an order that is spread over the plane
    /// and always the same.
    fn insert_all(&mut self) -> Result<(), Error> {
        let mut order: Vec<u32> = (0..self.given).collect();
        order.sort_by_key(|&v| (u64::from(v) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut near = 0;
        for v in order {
            near = self.insert(v, near)?;
        }
        Ok(())
    }

    /// The triangle that holds the point `p`, found from the triangle
    /// `from`.
    fn locate(&self, p: u32, from: u32) -> u32 {
        let mut t = from;
        'walk: for _ in 0..4 * self.triangles.len() + 16 {
            let [a, b, c] = self.triangles[t as usize];
            for (k, (from, to)) in [(b, c), (c, a), (a, b)].into_iter().enumerate() {
                let next = self.neighbors[t as usize][k];
                if next != NONE && self.orient(from, to, p) < 0.0 {
                    t = next;
                    continue 'walk;
                }
            }
            return t;
        }
        // The walk went around: look at every triangle.
        (0..self.triangles.len() as u32)
            .find(|&t| {
                let [a, b, c] = self.triangles[t as usize];
                self.alive[t as usize]
                    && [(b, c), (c, a), (a, b)]
                        .into_iter()
                        .all(|(from, to)| self.orient(from, to, p) >= 0.0)
            })
            .expect("the large triangle holds every point")
    }

    /// Insert the point `p`: the triangles whose circles hold it are taken
    /// out and the hole they leave is joined to it. Returns one of the new
    /// triangles.
    fn insert(&mut self, p: u32, near: u32) -> Result<u32, Error> {
        let first = self.locate(p, near);
        if self.triangles[first as usize]
            .iter()
            .any(|&v| self.points[v as usize] == self.points[p as usize])
        {
            return Err(duplicate());
        }
        let mut hole = vec![first];
        let mut taken: BTreeSet<u32> = [first].into();
        // The edges around the hole, each with the triangle outside it.
        let mut rim: Vec<(u32, u32, u32)> = Vec::new();
        let mut next = 0;
        while next < hole.len() {
            let t = hole[next];
            next += 1;
            let [a, b, c] = self.triangles[t as usize];
            for (k, (from, to)) in [(b, c), (c, a), (a, b)].into_iter().enumerate() {
                let other = self.neighbors[t as usize][k];
                if other != NONE && taken.contains(&other) {
                    continue;
                }
                let inside = other != NONE && {
                    let [x, y, z] = self.triangles[other as usize].map(|v| self.coord(v));
                    incircle(x, y, z, self.coord(p)) > 0.0
                };
                if inside {
                    taken.insert(other);
                    hole.push(other);
                } else {
                    rim.push((from, to, other));
                }
            }
        }
        for &t in &hole {
            self.alive[t as usize] = false;
        }
        // One new triangle on every edge of the rim.
        let base = self.triangles.len() as u32;
        let mut starts: Vec<(u32, u32)> = Vec::with_capacity(rim.len());
        let mut ends: Vec<(u32, u32)> = Vec::with_capacity(rim.len());
        for (i, &(from, to, outside)) in rim.iter().enumerate() {
            let t = base + i as u32;
            self.triangles.push([p, from, to]);
            self.neighbors.push([outside, NONE, NONE]);
            self.alive.push(true);
            if outside != NONE {
                let corners = self.triangles[outside as usize];
                let k = (0..3).find(|&k| corners[k] != from && corners[k] != to);
                self.neighbors[outside as usize][k.expect("a third corner")] = t;
            }
            self.at_point[from as usize] = t;
            starts.push((from, t));
            ends.push((to, t));
        }
        self.at_point[p as usize] = base;
        starts.sort_unstable();
        ends.sort_unstable();
        let with = |list: &[(u32, u32)], v: u32| {
            let at = list.binary_search_by_key(&v, |&(point, _)| point);
            list[at.expect("the rim is closed")].1
        };
        for (i, &(from, to, _)) in rim.iter().enumerate() {
            let t = base + i as u32;
            // Across the edge from `to` to the point, and from the point
            // to `from`.
            self.neighbors[t as usize][1] = with(&starts, to);
            self.neighbors[t as usize][2] = with(&ends, from);
        }
        Ok(base)
    }

    /// The place of the corner `v` in the triangle `t`.
    fn corner(&self, t: u32, v: u32) -> usize {
        let corners = self.triangles[t as usize];
        (0..3)
            .find(|&k| corners[k] == v)
            .expect("a corner of the triangle")
    }

    /// The triangles around the point `v`, counterclockwise, each with the
    /// place of `v` in it.
    fn around(&self, v: u32) -> Vec<(u32, usize)> {
        let first = self.at_point[v as usize];
        let mut found = Vec::new();
        let mut t = first;
        loop {
            let k = self.corner(t, v);
            found.push((t, k));
            // Across the edge from the corner before `v` to `v`.
            t = self.neighbors[t as usize][(k + 1) % 3];
            if t == first || t == NONE || found.len() > self.triangles.len() {
                return found;
            }
        }
    }

    /// Whether the open line between the points `a` and `b` and that
    /// between `c` and `d` cross in one point inside both.
    fn cross(&self, a: u32, b: u32, c: u32, d: u32) -> bool {
        self.orient(a, b, c) * self.orient(a, b, d) < 0.0
            && self.orient(c, d, a) * self.orient(c, d, b) < 0.0
    }

    /// Make the line between the points `a` and `b` an edge, by turning
    /// the edges it crosses over until none does.
    fn recover(&mut self, a: u32, b: u32) -> Result<(), Error> {
        let mut crossed: Vec<(u32, u32)> = Vec::new();
        // The triangle at `a` that the line leaves through.
        let mut through = None;
        for (t, k) in self.around(a) {
            let corners = self.triangles[t as usize];
            let (right, left) = (corners[(k + 1) % 3], corners[(k + 2) % 3]);
            if right == b || left == b {
                return Ok(());
            }
            let (r, l) = (self.orient(a, b, right), self.orient(a, b, left));
            if r < 0.0 && l > 0.0 {
                through = Some((t, right, left));
            }
        }
        // No triangle at `a` is left through an edge: the line passes a
        // point.
        let (mut t, mut right, mut left) = through.ok_or_else(crossing)?;
        loop {
            crossed.push((right, left));
            let k = (0..3)
                .find(|&k| {
                    let corner = self.triangles[t as usize][k];
                    corner != right && corner != left
                })
                .expect("a third corner");
            let next = self.neighbors[t as usize][k];
            if next == NONE {
                return Err(crossing());
            }
            let beyond = *self.triangles[next as usize]
                .iter()
                .find(|&&v| v != right && v != left)
                .expect("a third corner");
            if beyond == b {
                break;
            }
            let side = self.orient(a, b, beyond);
            if side == 0.0 {
                return Err(crossing());
            }
            if side > 0.0 {
                left = beyond;
            } else {
                right = beyond;
            }
            t = next;
        }
        let mut turns = 0;
        let most = 16 * (crossed.len() + 4) * (crossed.len() + 4);
        while let Some((u, w)) = crossed.pop() {
            turns += 1;
            if turns > most {
                return Err(crossing());
            }
            // The two triangles at the edge, and their corners across it.
            let t = self
                .around(u)
                .into_iter()
                .map(|(t, _)| t)
                .find(|&t| {
                    let k = self.corner(t, u);
                    self.triangles[t as usize][(k + 1) % 3] == w
                })
                .ok_or_else(crossing)?;
            let i = (self.corner(t, u) + 2) % 3;
            let s = self.neighbors[t as usize][i];
            let (x1, x2) = (self.triangles[t as usize][i], {
                let corners = self.triangles[s as usize];
                *corners
                    .iter()
                    .find(|&&v| v != u && v != w)
                    .expect("a third corner")
            });
            if !self.cross(x1, x2, u, w) {
                // Not a quadrilateral that an edge can be turned over in
                // yet: later.
                crossed.insert(0, (u, w));
                continue;
            }
            self.flip(t, i);
            if x1 != a && x1 != b && x2 != a && x2 != b && self.cross(a, b, x1, x2) {
                crossed.insert(0, (x1, x2));
            }
        }
        Ok(())
    }

    /// Turn over the edge opposite the corner at place `i` of the
    /// triangle `t`: the two triangles at it become the two at the other
    /// diagonal of their quadrilateral.
    fn flip(&mut self, t: u32, i: usize) {
        let s = self.neighbors[t as usize][i];
        let [x1, u, w] = [0, 1, 2].map(|k| self.triangles[t as usize][(i + k) % 3]);
        let j = self.corner(s, w);
        // In `s` the corners go `w`, `u`, `x2`.
        let x2 = self.triangles[s as usize][(j + 2) % 3];
        let beyond_w = self.neighbors[s as usize][j]; // across u - x2
        let beyond_u = self.neighbors[s as usize][(j + 1) % 3]; // across x2 - w
        let t_u = self.neighbors[t as usize][(i + 1) % 3]; // across w - x1
        let t_w = self.neighbors[t as usize][(i + 2) % 3]; // across x1 - u
        self.triangles[t as usize] = [x1, u, x2];
        self.neighbors[t as usize] = [beyond_w, s, t_w];
        self.triangles[s as usize] = [x1, x2, w];
        self.neighbors[s as usize] = [beyond_u, t_u, t];
        for (outside, was, now) in [(beyond_w, s, t), (t_u, t, s)] {
            if outside != NONE {
                let k = (0..3).find(|&k| self.neighbors[outside as usize][k] == was);
                self.neighbors[outside as usize][k.expect("a neighbor")] = now;
            }
        }
        for (v, at) in [(x1, t), (u, t), (x2, t), (w, s)] {
            self.at_point[v as usize] = at;
        }
    }

    /// For every triangle, how many of the closed lines that `edges` make
    /// it lies inside. Fails if they do not close.
    fn depths(&self, edges: &[(u32, u32)]) -> Result<Vec<u32>, Error> {
        let open = || Error::InvalidInput("the borders do not close".into());
        let lines: BTreeSet<(u32, u32)> =
            edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        let is_line = |a: u32, b: u32| lines.contains(&(a.min(b), a.max(b)));
        let mut depth: Vec<u32> = vec![NONE; self.triangles.len()];
        // From a triangle at a corner of the large triangle, which lies
        // outside every line: first all that is reached without crossing a
        // line, then what lies across one line, and so on.
        let mut level = vec![self.at_point[self.given as usize]];
        depth[level[0] as usize] = 0;
        let mut d = 0;
        while !level.is_empty() {
            let mut deeper = Vec::new();
            let mut next = 0;
            while next < level.len() {
                let t = level[next];
                next += 1;
                let [a, b, c] = self.triangles[t as usize];
                for (k, (from, to)) in [(b, c), (c, a), (a, b)].into_iter().enumerate() {
                    let other = self.neighbors[t as usize][k];
                    if other == NONE {
                        continue;
                    }
                    let line = is_line(from, to);
                    let there = depth[other as usize];
                    if there == NONE {
                        if line {
                            deeper.push(other);
                        } else {
                            depth[other as usize] = d;
                            level.push(other);
                        }
                    } else if (there == d) == line && there <= d {
                        // Reached without crossing a line, and across one.
                        return Err(open());
                    }
                }
            }
            d += 1;
            deeper.retain(|&t| depth[t as usize] == NONE);
            deeper.sort_unstable();
            deeper.dedup();
            for &t in &deeper {
                depth[t as usize] = d;
            }
            level = deeper;
        }
        // The large triangle lies outside.
        let outside = |t: usize| self.triangles[t].iter().any(|&v| v >= self.given);
        if (0..self.triangles.len()).any(|t| self.alive[t] && outside(t) && depth[t] != 0) {
            return Err(open());
        }
        Ok(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knife::{Cut, cut};
    use crate::primitive::{box_surface, sphere_surface};
    use crate::topology::analyze_topology;

    /// `mesh` with the faces of `filled` added, their points joined to
    /// those at the same places.
    fn closed(mesh: &TriMesh, filled: &Filled) -> TriMesh {
        let mut all = mesh.clone();
        let place = |p: Vec3| p.map(|x| (x + 0.0).to_bits());
        let at: BTreeMap<[u64; 3], u32> = (mesh.points.iter().zip(0..))
            .map(|(&p, v)| (place(p), v))
            .collect();
        let number = |v: u32| at[&place(filled.mesh.points[v as usize])];
        all.triangles
            .extend(filled.mesh.triangles.iter().map(|t| t.map(number)));
        all
    }

    fn area(mesh: &TriMesh) -> f64 {
        (0..mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = mesh.corners(t);
                let (u, v): (Vec3, Vec3) = (
                    std::array::from_fn(|k| b[k] - a[k]),
                    std::array::from_fn(|k| c[k] - a[k]),
                );
                0.5 * crate::math::norm(crate::math::cross(u, v))
            })
            .sum()
    }

    // A sphere cut in half and closed again in the plane: the border has
    // many points, some of them along one line.
    #[test]
    fn a_cut_sphere_is_closed_in_its_plane() {
        let sphere = sphere_surface([0.0; 3], 1.0, 3).unwrap();
        for (axis, at, keep_above) in [(0, 0.0, true), (1, 0.3, false), (2, -0.5, true)] {
            let half = cut(
                &sphere,
                &Cut {
                    axis,
                    at,
                    keep_above,
                    within: 0.0,
                },
            )
            .mesh;
            let found = borders(&half);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].plane, Some((axis, at)));
            let filled = fill(&half, &[&found[0]]).unwrap();
            assert!(filled.against.is_empty());
            // No point is added: the face has the points of the border.
            assert_eq!(filled.mesh.points.len(), found[0].edges.len());
            let all = closed(&half, &filled);
            let topology = analyze_topology(&all, 30.0);
            assert!(topology.watertight, "{topology:?}");
            assert_eq!(topology.misoriented_edges, 0);
            assert_eq!(topology.degenerate_triangles, 0);
            // About the disc of the sphere in the plane.
            let disc = std::f64::consts::PI * (1.0 - at * at);
            assert!((area(&filled.mesh) / disc - 1.0).abs() < 0.02);
        }
    }

    // A box inside a box, both cut by one plane: the face between the two
    // borders has the inner one as a hole.
    #[test]
    fn a_border_inside_another_stays_a_hole_in_the_face() {
        let mut both = box_surface([-2.0; 3], [2.0; 3]).unwrap();
        let inner = box_surface([-1.0, -0.5, -0.5], [1.0, 0.5, 0.5]).unwrap();
        let first = both.points.len() as u32;
        both.points.extend(&inner.points);
        // The inner box bounds the region from inside: turned over.
        both.triangles.extend(
            inner
                .triangles
                .iter()
                .map(|&[a, b, c]| [a + first, c + first, b + first]),
        );
        let half = cut(
            &both,
            &Cut {
                axis: 0,
                at: 0.0,
                keep_above: true,
                within: 0.0,
            },
        )
        .mesh;
        let found = borders(&half);
        assert_eq!(found.len(), 2);
        let all: Vec<&Border> = found.iter().collect();
        let filled = fill(&half, &all).unwrap();
        assert!(filled.against.is_empty());
        assert!((area(&filled.mesh) - (16.0 - 1.0)).abs() < 1e-12);
        let whole = closed(&half, &filled);
        let topology = analyze_topology(&whole, 30.0);
        assert!(topology.watertight, "{topology:?}");
        assert_eq!(topology.misoriented_edges, 0);
        // One border alone is filled all over.
        let outer = fill(&half, &[&found[0]]).unwrap();
        assert!((area(&outer.mesh) - 16.0).abs() < 1e-12);

        // With the inner box turned to its outside, as a body by itself
        // is, the face follows the outer border, and the edges of the
        // inner one are told.
        let mut outward = both.clone();
        for triangle in &mut outward.triangles[12..] {
            triangle.swap(1, 2);
        }
        let half = cut(
            &outward,
            &Cut {
                axis: 0,
                at: 0.0,
                keep_above: true,
                within: 0.0,
            },
        )
        .mesh;
        let found = borders(&half);
        let all: Vec<&Border> = found.iter().collect();
        let filled = fill(&half, &all).unwrap();
        assert_eq!(filled.against, found[1].edges);
        assert!(!found[1].edges.is_empty());
        let topology = analyze_topology(&closed(&half, &filled), 30.0);
        assert!(topology.watertight);
        assert_eq!(topology.misoriented_edges, found[1].edges.len());
    }

    // What cannot be filled is told.
    #[test]
    fn borders_that_cannot_be_filled_are_refused() {
        // The border of a sheet that is not flat across an axis.
        let bent = TriMesh {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.5], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        let found = borders(&bent);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].plane, None);
        let error = fill(&bent, &[&found[0]]).unwrap_err().to_string();
        assert!(error.contains("does not lie in a plane"), "{error}");
        // A closed surface has no border.
        assert!(borders(&box_surface([0.0; 3], [1.0; 3]).unwrap()).is_empty());
    }
}
