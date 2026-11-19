//! Delaunay tetrahedralization of a set of points by inserting them one by
//! one (theory guide, volume meshing 2.2 and 6.2 step 2).

use std::cmp::Ordering;
use std::collections::HashMap;

use super::predicates::{in_sphere, orient};
use crate::Error;
use crate::math::Vec3;

/// Marks a face of a tetrahedron that has no neighbour: it lies on the
/// outside of the box.
pub const NONE: u32 = u32::MAX;

/// Number of corners of the box around the points.
pub const BOX_CORNERS: usize = 8;

/// Tetrahedra that fill a box around a set of points.
///
/// Every tetrahedron is positive (see [`orient`]). The points are the given
/// ones, in the given order, followed by the eight corners of the box.
#[derive(Debug, Clone, PartialEq)]
pub struct Tetrahedralization {
    pub points: Vec<Vec3>,
    pub tets: Vec<[u32; 4]>,
    /// For every tetrahedron, the tetrahedron across the face opposite each
    /// of its corners, or [`NONE`].
    pub neighbors: Vec<[u32; 4]>,
    /// Number of given points; the corners of the box follow them.
    pub given_points: usize,
}

impl Tetrahedralization {
    pub fn corners(&self, tet: usize) -> [Vec3; 4] {
        self.tets[tet].map(|v| self.points[v as usize])
    }

    /// Whether no tetrahedron has the far corner of a neighbour inside its
    /// sphere. This holds for every pair of neighbours exactly when it
    /// holds for all points.
    pub fn is_delaunay(&self) -> bool {
        let numbered = |v: u32| (self.points[v as usize], v);
        self.tets.iter().zip(&self.neighbors).all(|(tet, around)| {
            around.iter().filter(|&&n| n != NONE).all(|&n| {
                let far = self.tets[n as usize]
                    .into_iter()
                    .find(|v| !tet.contains(v))
                    .expect("neighbours differ in one corner");
                let [a, b, c, d] = tet.map(numbered);
                in_sphere(a, b, c, d, numbered(far)) == Ordering::Less
            })
        })
    }
}

/// The Delaunay tetrahedralization of `points` and of the corners of a box
/// around them.
///
/// The result depends on the points and their order alone. Points that lie
/// on one sphere are decided by their numbers (section 6.3), and no flat
/// tetrahedron is made.
pub fn delaunay(points: &[Vec3]) -> Result<Tetrahedralization, Error> {
    delaunay_watched(points, &mut |_, _| true)
}

/// As [`delaunay`], telling `watch` now and then how many points are in
/// and how many tetrahedra there are. When `watch` returns false the work
/// stops with [`Error::Cancelled`].
pub fn delaunay_watched(
    points: &[Vec3],
    watch: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<Tetrahedralization, Error> {
    if let Some(i) = points.iter().position(|p| p.iter().any(|x| !x.is_finite())) {
        return Err(Error::InvalidInput(format!("point {i} is not finite")));
    }
    let mut builder = Builder::around(points)?;
    for (done, point) in insertion_order(points).into_iter().enumerate() {
        if done % 4096 == 0 && !watch(done, builder.tets.len() - builder.free.len()) {
            return Err(Error::Cancelled);
        }
        builder.insert(point)?;
    }
    Ok(builder.finish(points.len()))
}

/// The points in the order of a space-filling curve, so that each point is
/// near the one before it (section 6.2 step 2). Points in the same cell of
/// the curve go by their numbers.
fn insertion_order(points: &[Vec3]) -> Vec<u32> {
    const BITS: u32 = 20;
    let Some((min, max)) = bounds(points) else {
        return Vec::new();
    };
    let cells = f64::from((1u32 << BITS) - 1);
    let mut keyed: Vec<(u64, u32)> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let cell: [u32; 3] = std::array::from_fn(|k| {
                let size = max[k] - min[k];
                if size > 0.0 {
                    ((p[k] - min[k]) / size * cells) as u32
                } else {
                    0
                }
            });
            (hilbert_index(cell, BITS), i as u32)
        })
        .collect();
    keyed.sort_unstable();
    keyed.into_iter().map(|(_, i)| i).collect()
}

/// The position along the Hilbert curve of a cell of a grid with
/// `2^bits` cells a side (Skilling's algorithm).
fn hilbert_index(mut x: [u32; 3], bits: u32) -> u64 {
    let top = 1u32 << (bits - 1);
    let mut q = top;
    while q > 1 {
        let low = q - 1;
        for i in 0..3 {
            if x[i] & q != 0 {
                x[0] ^= low;
            } else {
                let t = (x[0] ^ x[i]) & low;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    for i in 1..3 {
        x[i] ^= x[i - 1];
    }
    let mut t = 0;
    let mut q = top;
    while q > 1 {
        if x[2] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    let x = x.map(|v| v ^ t);
    let mut index = 0u64;
    for bit in (0..bits).rev() {
        for v in x {
            index = (index << 1) | u64::from((v >> bit) & 1);
        }
    }
    index
}

fn bounds(points: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let first = *points.first()?;
    Some(points.iter().fold((first, first), |(min, max), p| {
        (
            std::array::from_fn(|k| min[k].min(p[k])),
            std::array::from_fn(|k| max[k].max(p[k])),
        )
    }))
}

/// A tetrahedralization that points are being inserted into.
struct Builder {
    points: Vec<Vec3>,
    tets: Vec<[u32; 4]>,
    neighbors: Vec<[u32; 4]>,
    alive: Vec<bool>,
    /// Tetrahedra that were removed and can be used again, last first.
    free: Vec<u32>,
    /// For every tetrahedron, the insertion that last found it in conflict.
    in_cavity: Vec<u32>,
    insertions: u32,
    /// A tetrahedron of the last insertion, where the next search begins.
    last: u32,
    /// Scratch space of one insertion.
    cavity: Vec<u32>,
    open_faces: HashMap<(u32, u32), (u32, u8)>,
}

impl Builder {
    /// A box around `points`, split into six tetrahedra. The corners of the
    /// box are numbered after the points.
    fn around(points: &[Vec3]) -> Result<Self, Error> {
        let (min, max) = bounds(points).unwrap_or(([0.0; 3], [0.0; 3]));
        // The box leaves room on every side, so that every point is inside.
        let diagonal = (0..3)
            .map(|k| (max[k] - min[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let margin = if diagonal > 0.0 { diagonal } else { 1.0 };
        let lower = min.map(|x| x - margin);
        let upper = max.map(|x| x + margin);
        if lower.iter().chain(&upper).any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("the points are too far apart".into()));
        }
        // The corners in an order whose first four do not lie in a plane.
        const CORNERS: [[usize; 3]; BOX_CORNERS] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        // The corners lie on one sphere. These are the tetrahedra that
        // their numbers decide (section 6.3): each corner in turn is joined
        // to the faces it sees of the ones before it.
        const TETS: [[u32; 4]; 6] = [
            [0, 1, 2, 3],
            [4, 1, 2, 3],
            [5, 4, 1, 3],
            [6, 4, 2, 3],
            [6, 5, 4, 3],
            [7, 6, 5, 4],
        ];
        let mut all = points.to_vec();
        all.extend(CORNERS.map(|c| std::array::from_fn(|k| [lower[k], upper[k]][c[k]])));
        let first = points.len() as u32;
        let tets: Vec<[u32; 4]> = TETS
            .iter()
            .map(|t| {
                let mut t = t.map(|v| v + first);
                let [a, b, c, d] = t.map(|v| all[v as usize]);
                if orient(a, b, c, d) == Ordering::Less {
                    t.swap(0, 1);
                }
                t
            })
            .collect();
        let neighbors = neighbors_of(&tets);
        Ok(Builder {
            points: all,
            alive: vec![true; tets.len()],
            in_cavity: vec![0; tets.len()],
            tets,
            neighbors,
            free: Vec::new(),
            insertions: 0,
            last: 0,
            cavity: Vec::new(),
            open_faces: HashMap::new(),
        })
    }

    fn numbered(&self, v: u32) -> (Vec3, u32) {
        (self.points[v as usize], v)
    }

    /// The tetrahedron that contains the point `p`, found by walking from
    /// the last insertion towards the point.
    fn locate(&self, p: Vec3) -> Result<u32, Error> {
        let mut tet = self.last;
        // A walk in a Delaunay tetrahedralization never comes back to a
        // tetrahedron, so this bound is not reached.
        for _ in 0..=self.tets.len() {
            let corners = self.tets[tet as usize].map(|v| self.points[v as usize]);
            let beyond = (0..4).find(|&i| {
                let mut q = corners;
                q[i] = p;
                orient(q[0], q[1], q[2], q[3]) == Ordering::Less
            });
            match beyond {
                None => return Ok(tet),
                Some(i) => tet = self.neighbors[tet as usize][i],
            }
            if tet == NONE {
                break;
            }
        }
        Err(Error::Failed(
            "a point was not found in the tetrahedra".into(),
        ))
    }

    /// Insert the point numbered `p`: remove the tetrahedra whose spheres
    /// contain it and join the point to the faces of the hole (section 2.2).
    fn insert(&mut self, p: u32) -> Result<(), Error> {
        let point = self.points[p as usize];
        let start = self.locate(point)?;
        if let Some(&twin) = self.tets[start as usize]
            .iter()
            .find(|&&v| self.points[v as usize] == point)
        {
            return Err(Error::InvalidInput(format!(
                "points {} and {p} are at the same place",
                twin.min(p)
            )));
        }
        self.insertions += 1;
        let stamp = self.insertions;

        // The hole: the tetrahedra in conflict, reached from the one that
        // contains the point.
        self.cavity.clear();
        self.cavity.push(start);
        self.in_cavity[start as usize] = stamp;
        let mut next = 0;
        while next < self.cavity.len() {
            let tet = self.cavity[next];
            next += 1;
            for n in self.neighbors[tet as usize] {
                if n == NONE || self.in_cavity[n as usize] == stamp {
                    continue;
                }
                let [a, b, c, d] = self.tets[n as usize].map(|v| self.numbered(v));
                if in_sphere(a, b, c, d, (point, p)) == Ordering::Greater {
                    self.in_cavity[n as usize] = stamp;
                    self.cavity.push(n);
                }
            }
        }

        // One new tetrahedron on every face of the hole.
        self.open_faces.clear();
        for at in 0..self.cavity.len() {
            let old = self.cavity[at];
            for i in 0..4 {
                let outside = self.neighbors[old as usize][i];
                if outside != NONE && self.in_cavity[outside as usize] == stamp {
                    continue;
                }
                let mut tet = self.tets[old as usize];
                tet[i] = p;
                let [a, b, c, d] = tet.map(|v| self.points[v as usize]);
                if orient(a, b, c, d) != Ordering::Greater {
                    return Err(Error::Failed(format!(
                        "point {p} does not see a face of the hole around it"
                    )));
                }
                let new = self.add(tet);
                self.neighbors[new as usize][i] = outside;
                if outside != NONE {
                    let back = self.neighbors[outside as usize]
                        .iter()
                        .position(|&n| n == old)
                        .expect("neighbours know each other");
                    self.neighbors[outside as usize][back] = new;
                }
                // The other three faces meet new tetrahedra, each along an
                // edge of the face of the hole.
                for j in (0..4).filter(|&j| j != i) {
                    let mut edge = [0u32; 2];
                    let mut k = 0;
                    for (slot, &v) in tet.iter().enumerate() {
                        if slot != i && slot != j {
                            edge[k] = v;
                            k += 1;
                        }
                    }
                    let key = (edge[0].min(edge[1]), edge[0].max(edge[1]));
                    match self.open_faces.remove(&key) {
                        Some((other, slot)) => {
                            self.neighbors[new as usize][j] = other;
                            self.neighbors[other as usize][slot as usize] = new;
                        }
                        None => {
                            self.open_faces.insert(key, (new, j as u8));
                        }
                    }
                }
                self.last = new;
            }
        }
        if !self.open_faces.is_empty() {
            return Err(Error::Failed(format!(
                "the hole around point {p} is not closed"
            )));
        }
        // The removed tetrahedra can be used again from the next insertion on.
        for at in 0..self.cavity.len() {
            let old = self.cavity[at];
            self.alive[old as usize] = false;
            self.free.push(old);
        }
        Ok(())
    }

    fn add(&mut self, tet: [u32; 4]) -> u32 {
        // Tetrahedra of the hole being filled are not free yet.
        match self.free.pop() {
            Some(id) => {
                self.tets[id as usize] = tet;
                self.neighbors[id as usize] = [NONE; 4];
                self.alive[id as usize] = true;
                id
            }
            None => {
                self.tets.push(tet);
                self.neighbors.push([NONE; 4]);
                self.alive.push(true);
                self.in_cavity.push(0);
                (self.tets.len() - 1) as u32
            }
        }
    }

    /// The tetrahedra that are left, renumbered without gaps.
    fn finish(self, given_points: usize) -> Tetrahedralization {
        let mut number = vec![NONE; self.tets.len()];
        let mut count = 0;
        for (tet, alive) in self.alive.iter().enumerate() {
            if *alive {
                number[tet] = count;
                count += 1;
            }
        }
        let kept = |tet: &usize| self.alive[*tet];
        Tetrahedralization {
            tets: (0..self.tets.len())
                .filter(kept)
                .map(|t| self.tets[t])
                .collect(),
            neighbors: (0..self.tets.len())
                .filter(kept)
                .map(|t| {
                    self.neighbors[t].map(|n| if n == NONE { NONE } else { number[n as usize] })
                })
                .collect(),
            points: self.points,
            given_points,
        }
    }
}

/// For every tetrahedron, the tetrahedron across the face opposite each of
/// its corners, or [`NONE`].
pub fn neighbors_of(tets: &[[u32; 4]]) -> Vec<[u32; 4]> {
    let mut faces: Vec<([u32; 3], u32, u8)> = Vec::with_capacity(tets.len() * 4);
    for (t, tet) in tets.iter().enumerate() {
        for i in 0..4 {
            let mut face = [tet[(i + 1) % 4], tet[(i + 2) % 4], tet[(i + 3) % 4]];
            face.sort_unstable();
            faces.push((face, t as u32, i as u8));
        }
    }
    faces.sort_unstable();
    let mut neighbors = vec![[NONE; 4]; tets.len()];
    for pair in faces.windows(2) {
        if pair[0].0 == pair[1].0 {
            neighbors[pair[0].1 as usize][pair[0].2 as usize] = pair[1].1;
            neighbors[pair[1].1 as usize][pair[1].2 as usize] = pair[0].1;
        }
    }
    neighbors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::quality::tet_volume;

    /// Points that repeat for a seed, without a random number library.
    fn scattered(count: usize, seed: u64) -> Vec<Vec3> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..count).map(|_| [next(), next(), next()]).collect()
    }

    fn grid(n: usize) -> Vec<Vec3> {
        let mut points = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    points.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        points
    }

    /// The checks every result must pass.
    fn check(result: &Tetrahedralization) {
        // Every tetrahedron is positive, exactly.
        for tet in 0..result.tets.len() {
            let [a, b, c, d] = result.corners(tet);
            assert_eq!(orient(a, b, c, d), Ordering::Greater, "tetrahedron {tet}");
        }
        // The neighbours are the ones the corners give.
        assert_eq!(result.neighbors, neighbors_of(&result.tets));
        // The tetrahedra fill the box: no gap and no overlap.
        let corners = &result.points[result.given_points..];
        let size: Vec3 = std::array::from_fn(|k| corners[7][k] - corners[0][k]);
        let volume: f64 = (0..result.tets.len())
            .map(|t| tet_volume(&result.corners(t)))
            .sum();
        let whole = size[0] * size[1] * size[2];
        assert!(
            (volume - whole).abs() <= 1e-9 * whole,
            "{volume} against {whole}"
        );
        // Every point is a corner of some tetrahedron.
        let mut used = vec![false; result.points.len()];
        for tet in &result.tets {
            for &v in tet {
                used[v as usize] = true;
            }
        }
        assert!(used.iter().all(|&u| u));
        assert!(result.is_delaunay());
    }

    #[test]
    fn the_box_alone_is_split_as_its_numbers_decide() {
        let result = delaunay(&[]).unwrap();
        assert_eq!(result.tets.len(), 6);
        check(&result);
    }

    #[test]
    fn scattered_points_give_a_delaunay_tetrahedralization() {
        let points = scattered(300, 7);
        let result = delaunay(&points).unwrap();
        check(&result);
        // No point at all lies inside the sphere of a tetrahedron.
        for tet in &result.tets {
            let [a, b, c, d] = tet.map(|v| (result.points[v as usize], v));
            for (v, &p) in result.points.iter().enumerate() {
                if !tet.contains(&(v as u32)) {
                    assert_eq!(in_sphere(a, b, c, d, (p, v as u32)), Ordering::Less);
                }
            }
        }
    }

    #[test]
    fn points_on_planes_and_spheres_give_no_flat_tetrahedron() {
        // The points of a grid lie on common planes and common spheres in
        // very many ways.
        let result = delaunay(&grid(6)).unwrap();
        check(&result);
        // Points on one sphere.
        let mut sphere = Vec::new();
        for i in 1..12 {
            for j in 0..16 {
                let (theta, phi) = (i as f64 * 0.26, j as f64 * 0.39);
                sphere.push([
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                ]);
            }
        }
        check(&delaunay(&sphere).unwrap());
        // Points in one plane, and one point alone.
        let plane: Vec<Vec3> = (0..25)
            .map(|i| [(i % 5) as f64, (i / 5) as f64, 0.0])
            .collect();
        check(&delaunay(&plane).unwrap());
        check(&delaunay(&[[0.5, 0.5, 0.5]]).unwrap());
    }

    #[test]
    fn the_same_points_give_the_same_result() {
        let points = grid(5);
        assert_eq!(delaunay(&points).unwrap(), delaunay(&points).unwrap());
    }

    #[test]
    fn bad_points_are_reported() {
        let twice = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        match delaunay(&twice) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("points 0 and 2"), "{message}")
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            delaunay(&[[f64::NAN, 0.0, 0.0]]),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn the_curve_visits_neighbouring_cells_in_turn() {
        // Along the Hilbert curve consecutive cells share a face.
        let bits = 3;
        let mut cells = Vec::new();
        for x in 0..8u32 {
            for y in 0..8u32 {
                for z in 0..8u32 {
                    cells.push((hilbert_index([x, y, z], bits), [x, y, z]));
                }
            }
        }
        cells.sort_unstable();
        for (i, pair) in cells.windows(2).enumerate() {
            assert_eq!(pair[0].0 + 1, pair[1].0, "position {i}");
            let step: u32 = (0..3).map(|k| pair[0].1[k].abs_diff(pair[1].1[k])).sum();
            assert_eq!(step, 1, "position {i}");
        }
    }
}
