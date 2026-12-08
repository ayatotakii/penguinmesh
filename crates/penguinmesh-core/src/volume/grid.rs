//! A core of cubes of several sizes inside a region, joined to the surface
//! by pyramids and tetrahedra (theory guide "階層直交格子による体積メッシュ
//! 生成", chapter 5; below "the guide").
//!
//! The cubes are the leaves of an octree. Their corners lie on a lattice
//! and are told by whole numbers, in units of half the side of the
//! smallest leaf: the middles of the cells, of their faces and of their
//! edges are lattice points too, and points at the same place are the same
//! point however they are reached (guide 5.3).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::fill::{
    CoreCells, Joining, OuterBox, VolumeMesh, VolumeOptions, VolumeProgress, check_options,
    target_sizes,
};
use super::layers::{HEXAHEDRON_FACES, PRISM_FACES, PYRAMID_FACES, TET_FACES};
use super::patterns;
use super::predicates::orient;
use super::pyramids::fill_with_quads_watched;
use super::work::{QuickMap, QuickSet};
use crate::math::Vec3;
use crate::surface::size_field::SizeField;
use crate::surface::{Quads, triangles_cut};
use crate::{Error, TriMesh};

/// `c_δ` (guide 5.4): a leaf is left out when the cube about it that is
/// larger on every side by this many times its own side, or the longest
/// edge of a face of the boundary if that is longer, meets that face. At
/// least one half, so that the pyramids on the kept leaves stay clear of
/// the boundary (guide 5.2 step 5).
const GAP: f64 = 1.0;

/// The most levels of the octree: the side of a leaf is the side of the
/// first cube divided by two this many times at most.
const MOST_LEVELS: u8 = 20;

/// A cell of the octree: its level, and its place among the cells of that
/// level along x, y and z.
type Key = (u8, u32, u32, u32);

/// A lattice point (see the module).
type Place = [i64; 3];

/// The cells of the core, and the triangles that close it towards the
/// rest of the region.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GridCore {
    pub points: Vec<Vec3>,
    /// The leaves that stay cubes, as hexahedra are written (lower face
    /// going around, upper face above it).
    pub cubes: Vec<[u32; 8]>,
    /// The pyramids: those of the leaves that join two sizes, then those on
    /// the outer squares of the core.
    pub pyramids: Vec<[u32; 5]>,
    /// How many of the pyramids stand on the outer squares.
    pub outer_pyramids: usize,
    /// The tetrahedra of the leaves that join two sizes.
    pub tets: Vec<[u32; 4]>,
    /// The prisms of the leaves that join two sizes, and their hexahedra
    /// that are not cubes: with [`Joining::TransitionPatterns`] alone.
    pub prisms: Vec<[u32; 6]>,
    pub hexahedra: Vec<[u32; 8]>,
    /// How the leaves that join two sizes are divided.
    pub joining: Joining,
    /// With an outer box, the faces of the cells that lie on its faces:
    /// the outer boundary of the mesh there (guide 5.2 step 5). Each by
    /// its corners, going around so that it faces out.
    pub outer_faces: Vec<Vec<u32>>,
    /// The faces that only one cell has, all triangles: the sides of the
    /// outer pyramids and the outer triangles of the joining leaves, each
    /// going around so that it faces out of its cell.
    pub surface: Vec<[u32; 3]>,
    /// The lattice the points are on: at `origin + unit * (i, j, k)` for
    /// whole numbers.
    pub origin: Vec3,
    pub unit: f64,
    /// With an outer box, its far corner: the points on its far faces
    /// have its coordinates (see [`CoreCells::far`]).
    pub far: Option<Vec3>,
    /// Where the surface reaches an outer box: the corners, on the faces
    /// of the box it reaches, of the leaves there that are not kept, each
    /// with the side of the smallest such leaf at it. The gap comes out on
    /// the box there, and is divided with those of them that lie in it
    /// (guide 5.2 step 6).
    pub gap_points: Vec<(Vec3, f64)>,
}

/// The octree: which cells there are, and which of them are leaves.
struct Tree {
    origin: Vec3,
    /// The side of a cell of level 0.
    side: f64,
    /// How many cells of level 0 there are along x, y and z.
    roots: [u32; 3],
    /// Whether the cells of level 0 are an outer box: its faces are then
    /// the outer boundary of the mesh (guide 3.3).
    bounded: bool,
    /// The far corner of an outer box (see [`OuterBox::far`]).
    far: Option<Vec3>,
    /// Every cell: `true` for a leaf, `false` for one that is divided.
    nodes: QuickMap<Key, bool>,
}

impl Tree {
    fn size(&self, level: u8) -> f64 {
        self.side / f64::from(1u32 << level)
    }

    fn low(&self, (level, i, j, k): Key) -> Vec3 {
        let a = self.size(level);
        [
            self.origin[0] + f64::from(i) * a,
            self.origin[1] + f64::from(j) * a,
            self.origin[2] + f64::from(k) * a,
        ]
    }

    /// The far corner of a cell: where the cells beside it begin, so that
    /// a cell and those beside it have the same numbers for a shared face.
    fn high(&self, (level, i, j, k): Key) -> Vec3 {
        let next = self.low((level, i + 1, j + 1, k + 1));
        [0, 1, 2].map(|axis| match self.far {
            Some(far) if [i, j, k][axis] + 1 == self.roots[axis] << level => far[axis],
            _ => next[axis],
        })
    }

    fn children((level, i, j, k): Key) -> [Key; 8] {
        let mut children = [(0, 0, 0, 0); 8];
        for (n, child) in children.iter_mut().enumerate() {
            let n = n as u32;
            *child = (
                level + 1,
                2 * i + (n & 1),
                2 * j + (n >> 1 & 1),
                2 * k + (n >> 2),
            );
        }
        children
    }

    fn divide(&mut self, key: Key) {
        self.nodes.insert(key, false);
        for child in Tree::children(key) {
            self.nodes.insert(child, true);
        }
    }

    /// The cells of level 0, in their order.
    fn first(&self) -> Vec<Key> {
        let [nx, ny, nz] = self.roots;
        let mut keys = Vec::new();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    keys.push((0, i, j, k));
                }
            }
        }
        keys
    }

    /// The cell beside `key` in a direction, if it lies in the cells of
    /// level 0.
    fn beside(&self, (level, i, j, k): Key, step: [i32; 3]) -> Option<Key> {
        let moved = [i, j, k]
            .iter()
            .zip(step)
            .map(|(&at, by)| i64::from(at) + i64::from(by))
            .collect::<Vec<i64>>();
        (0..3)
            .all(|axis| (0..i64::from(self.roots[axis]) << level).contains(&moved[axis]))
            .then(|| (level, moved[0] as u32, moved[1] as u32, moved[2] as u32))
    }

    /// The cell that there is at the place of `key`: `key` itself if it is
    /// one, or the leaf that holds it.
    fn over(&self, mut key: Key) -> Option<(Key, bool)> {
        loop {
            if let Some(&leaf) = self.nodes.get(&key) {
                return Some((key, leaf));
            }
            if key.0 == 0 {
                return None;
            }
            key = (key.0 - 1, key.1 / 2, key.2 / 2, key.3 / 2);
        }
    }

    /// The leaves of `key`, in the order of the tree, with `wanted` telling
    /// which cells are gone into.
    fn leaves_of(&self, key: Key, wanted: &dyn Fn(Key) -> bool, out: &mut Vec<Key>) {
        match self.nodes.get(&key) {
            Some(true) => out.push(key),
            Some(false) => {
                for child in Tree::children(key) {
                    if wanted(child) {
                        self.leaves_of(child, wanted, out);
                    }
                }
            }
            None => {}
        }
    }

    fn leaves(&self) -> Vec<Key> {
        let mut leaves: Vec<Key> = (self.nodes.iter())
            .filter(|&(_, &leaf)| leaf)
            .map(|(&key, _)| key)
            .collect();
        leaves.sort_unstable();
        leaves
    }

    /// The leaves across a face of a leaf: the side `up` of the axis `axis`.
    fn across(&self, key: Key, axis: usize, up: bool) -> Vec<Key> {
        let mut step = [0; 3];
        step[axis] = if up { 1 } else { -1 };
        let Some(beside) = self.beside(key, step) else {
            return Vec::new();
        };
        match self.over(beside) {
            None => Vec::new(),
            Some((leaf, true)) => vec![leaf],
            Some((cell, false)) => {
                // The leaves of the cell that lie on its side towards `key`.
                let touching = |child: Key| {
                    let depth = child.0 - cell.0;
                    let along = [child.1, child.2, child.3][axis];
                    let first = [cell.1, cell.2, cell.3][axis] << depth;
                    let last = first + (1 << depth) - 1;
                    along == if up { first } else { last }
                };
                let mut found = Vec::new();
                self.leaves_of(cell, &touching, &mut found);
                found
            }
        }
    }
}

/// Guide 5.2 step 1: the side of a leaf may be this many times the target
/// size. The sides there are differ by factors of two, so with the square
/// root of two a side is as far above the target size at most as below it.
const SIDE_OVER_TARGET: f64 = std::f64::consts::SQRT_2;

/// The longest a side may be in a cell (guide 5.2 step 1): the least the
/// target size can be anywhere in the cell, which lies within half its
/// diagonal of its middle, times [`SIDE_OVER_TARGET`].
fn longest_side(tree: &Tree, key: Key, field: &SizeField) -> f64 {
    let a = tree.size(key.0);
    let middle = tree.low(key).map(|x| x + 0.5 * a);
    SIDE_OVER_TARGET * field.least_within(middle, 0.5 * 3f64.sqrt() * a)
}

/// Guide 5.2 steps 1 and 2: the octree whose leaves are nowhere larger
/// than the target size allows, balanced as the way the leaves are joined
/// needs. With an outer box, its cells of level 0 fill the box; without,
/// there is one, a cube about the surface.
///
/// A leaf outside the region (one that has no point in common with the
/// surface and whose middle is not in the region) is not divided for the
/// target size, only for the balance. `rays` are those of the surface as
/// it bounds the region (see [`kept_leaves`]).
fn octree(
    surface: &TriMesh,
    rays: &Rays,
    field: &SizeField,
    joining: Joining,
    outer: Option<&OuterBox>,
) -> Result<Tree, Error> {
    let mut tree = match outer {
        Some(outer) => {
            outer.check()?;
            Tree {
                origin: outer.min,
                side: outer.size,
                roots: outer.cells(),
                bounded: true,
                far: Some(outer.far()),
                nodes: QuickMap::default(),
            }
        }
        None => {
            let mut low = [f64::INFINITY; 3];
            let mut high = [f64::NEG_INFINITY; 3];
            for p in &surface.points {
                for k in 0..3 {
                    low[k] = low[k].min(p[k]);
                    high[k] = high[k].max(p[k]);
                }
            }
            // The first cube: about the box of the surface, with the same
            // middle.
            let side = (0..3).map(|k| high[k] - low[k]).fold(0.0, f64::max);
            if !(side > 0.0 && side.is_finite()) {
                return Err(Error::InvalidInput("the surface has no extent".into()));
            }
            Tree {
                origin: [0, 1, 2].map(|k| 0.5 * (low[k] + high[k]) - 0.5 * side),
                side,
                roots: [1; 3],
                bounded: false,
                far: None,
                nodes: QuickMap::default(),
            }
        }
    };
    let first = tree.first();
    tree.nodes.extend(first.iter().map(|&key| (key, true)));
    // Step 1. A cell that is open is yet to be looked at: it comes with
    // the triangles of the surface it has a point in common with and, if
    // the cell it is part of had none, with whether that one is in the
    // region, which holds for all of it.
    let mut open: Vec<(Key, Vec<u32>, Option<bool>)> = (first_meeting(&tree, surface).into_iter())
        .map(|(key, meeting)| (key, meeting, None))
        .collect();
    while let Some((key, meeting, within)) = open.pop() {
        if tree.size(key.0) <= longest_side(&tree, key, field) {
            continue;
        }
        let within = match within {
            _ if !meeting.is_empty() => None,
            Some(within) => Some(within),
            None => Some(in_region(&tree, key, rays)),
        };
        if within == Some(false) {
            continue;
        }
        if key.0 == MOST_LEVELS {
            return Err(Error::Failed(format!(
                "the cubes would be smaller than the first one divided {MOST_LEVELS} times: \
                 the target size is too small for the size of the shape"
            )));
        }
        tree.divide(key);
        for child in Tree::children(key) {
            let (low, high) = (tree.low(child), tree.high(child));
            let meeting: Vec<u32> = (meeting.iter().copied())
                .filter(|&t| box_meets_triangle(low, high, &corners_of(surface, t)))
                .collect();
            open.push((child, meeting, within));
        }
    }
    balance(&mut tree, joining);
    Ok(tree)
}

fn corners_of(surface: &TriMesh, triangle: u32) -> [Vec3; 3] {
    surface.triangles[triangle as usize].map(|v| surface.points[v as usize])
}

/// Whether the middle of a cell is in the region to fill (guide 5.2 step
/// 3, 2): inside an odd number of surfaces or, in an outer box, which
/// counts as the outermost surface, an even number.
fn in_region(tree: &Tree, key: Key, rays: &Rays) -> bool {
    let middle = tree.low(key).map(|x| x + 0.5 * tree.size(key.0));
    rays.crossings(middle) % 2 == usize::from(!tree.bounded)
}

/// The cells of level 0, each with the triangles of the surface that it
/// has a point in common with.
fn first_meeting(tree: &Tree, surface: &TriMesh) -> Vec<(Key, Vec<u32>)> {
    let [nx, ny, nz] = tree.roots;
    let number = |i: u32, j: u32, k: u32| ((i * ny + j) * nz + k) as usize;
    let mut meeting = vec![Vec::new(); (nx * ny * nz) as usize];
    for t in 0..surface.triangles.len() as u32 {
        let corners = corners_of(surface, t);
        // The cells it can meet: those from the one that holds its least
        // coordinates to the one that holds its greatest, and one more on
        // either side, since these are reckoned with rounding.
        let range = |axis: usize| {
            let along = |x: f64| ((x - tree.origin[axis]) / tree.side).floor();
            let least = corners
                .iter()
                .map(|p| along(p[axis]))
                .fold(f64::INFINITY, f64::min);
            let most = (corners.iter().map(|p| along(p[axis]))).fold(f64::NEG_INFINITY, f64::max);
            let last = f64::from(tree.roots[axis] - 1);
            ((least - 1.0).clamp(0.0, last) as u32)..=((most + 1.0).clamp(0.0, last) as u32)
        };
        for i in range(0) {
            for j in range(1) {
                for k in range(2) {
                    let key = (0, i, j, k);
                    if box_meets_triangle(tree.low(key), tree.high(key), &corners) {
                        meeting[number(i, j, k)].push(t);
                    }
                }
            }
        }
    }
    (tree.first().into_iter())
        .map(|key| {
            (
                key,
                std::mem::take(&mut meeting[number(key.1, key.2, key.3)]),
            )
        })
        .collect()
}

/// Guide 5.2 step 2: divide leaves until no two that have a point in
/// common are more than one level apart; with [`Joining::TransitionPatterns`], no
/// two that have an edge in common. The coarsest such tree does not depend
/// on the order (guide 1.3).
fn balance(tree: &mut Tree, joining: Joining) {
    // After the first round, a leaf can only be too coarse beside a leaf
    // that is new, or beside one that found a leaf too coarse the round
    // before: the leaves that leaf was divided into may still be.
    let mut finer = tree.leaves();
    loop {
        let (coarse, found) = too_coarse_beside(tree, joining, &finer);
        if coarse.is_empty() {
            return;
        }
        finer = found;
        for key in coarse {
            tree.divide(key);
            finer.extend(Tree::children(key));
        }
    }
}

/// G7: the leaves that have a point in common with a leaf two or more
/// levels finer; with [`Joining::TransitionPatterns`], an edge.
fn too_coarse(tree: &Tree, joining: Joining) -> BTreeSet<Key> {
    too_coarse_beside(tree, joining, &tree.leaves()).0
}

/// The leaves that are too coarse (see [`too_coarse`]) beside one of the
/// leaves of `finer`, and the leaves of `finer` that have one beside them.
/// The finer leaf finds the coarser one in the cell of its own size beside
/// it, in one of the 26 directions, or of the 18 that are not towards a
/// corner. What is in `finer` and is no leaf any more is passed over.
fn too_coarse_beside(tree: &Tree, joining: Joining, finer: &[Key]) -> (BTreeSet<Key>, Vec<Key>) {
    let mut coarse = BTreeSet::new();
    let mut found = Vec::new();
    for &leaf in finer {
        if tree.nodes.get(&leaf) != Some(&true) {
            continue;
        }
        let mut any = false;
        for n in 0..27 {
            let step = [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1];
            if joining == Joining::TransitionPatterns && step.iter().all(|&by| by != 0) {
                continue;
            }
            let Some(beside) = tree.beside(leaf, step) else {
                continue;
            };
            if let Some((other, true)) = tree.over(beside)
                && other.0 + 1 < leaf.0
            {
                coarse.insert(other);
                any = true;
            }
        }
        if any {
            found.push(leaf);
        }
    }
    (coarse, found)
}

/// G8: the leaves of the core that are larger than the target size allows
/// somewhere in them.
fn too_large(tree: &Tree, kept: &BTreeSet<Key>, field: &SizeField) -> Option<Key> {
    (kept.iter().copied()).find(|&key| tree.size(key.0) > longest_side(tree, key, field))
}

/// The lattice of a tree: its points are the corners, the middles of the
/// edges and of the faces, and the middles of the cells of the finest
/// level.
fn lattice_of(tree: &Tree) -> Lattice {
    let finest = tree.leaves().iter().map(|leaf| leaf.0).max().unwrap_or(0);
    Lattice {
        origin: tree.origin,
        unit: tree.size(finest) / 2.0,
        finest,
        roots: tree.roots,
        far: tree.far,
    }
}

/// Whether a box and a triangle have a point in common, decided exactly
/// for the numbers given.
fn box_meets_triangle(low: Vec3, high: Vec3, triangle: &[Vec3; 3]) -> bool {
    let apart = (0..3)
        .any(|k| triangle.iter().all(|p| p[k] < low[k]) || triangle.iter().all(|p| p[k] > high[k]));
    if apart {
        return false;
    }
    let inside = |p: &Vec3| (0..3).all(|k| low[k] <= p[k] && p[k] <= high[k]);
    if triangle.iter().any(inside) {
        return true;
    }
    // No corner of the triangle is in the box: they meet if an edge of one
    // passes through a face of the other.
    let corner = |n: usize| [0, 1, 2].map(|k| if n >> k & 1 == 1 { high[k] } else { low[k] });
    const FACES: [[usize; 4]; 6] = [
        [0, 2, 6, 4],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 1, 3, 2],
        [4, 5, 7, 6],
    ];
    FACES.iter().any(|face| {
        let [a, b, c, d] = face.map(corner);
        triangles_cut(&[a, b, c], triangle) || triangles_cut(&[a, c, d], triangle)
    })
}

/// How many times the ray from `p` along x passes through the surface,
/// decided exactly. `p` must not lie on it. An edge or a point of the
/// surface that the ray passes through is counted for the triangles on
/// one side of it only: seen along the ray, a triangle holds the points
/// that a line from them crosses its outline an odd number of times.
pub(super) fn crossings(p: Vec3, surface: &TriMesh) -> usize {
    (surface.triangles.iter())
        .filter(|triangle| ray_meets(p, triangle.map(|v| surface.points[v as usize])))
        .count()
}

/// Whether the ray from `p` along x passes through a triangle, as
/// [`crossings`] counts.
fn ray_meets(p: Vec3, [a, b, c]: [Vec3; 3]) -> bool {
    use robust::{Coord, orient2d};
    let flat = |q: Vec3| Coord { x: q[1], y: q[2] };
    let mut odd = false;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        if (u[2] > p[2]) != (v[2] > p[2]) {
            let side = orient2d(flat(u), flat(v), flat(p));
            if (v[2] > u[2] && side > 0.0) || (v[2] < u[2] && side < 0.0) {
                odd = !odd;
            }
        }
    }
    if !odd {
        return false;
    }
    // Ahead of `p`, not behind it.
    let facing = orient2d(flat(a), flat(b), flat(c));
    match orient(a, b, c, p) {
        Ordering::Greater => facing > 0.0,
        Ordering::Less => facing < 0.0,
        Ordering::Equal => false,
    }
}

/// The triangles of a surface, sorted by where a ray along x can pass
/// through them: [`crossings`] for many points. Seen along x, the box of
/// the surface is divided into bins, about as many as there are
/// triangles, and each bin has the triangles whose own boxes reach into
/// it. A ray passes through none but those of the bin it is seen in, so
/// the count is the same as over all the triangles.
struct Rays<'a> {
    surface: &'a TriMesh,
    low: [f64; 2],
    high: [f64; 2],
    /// The size of a bin along y and z, and how many there are.
    step: [f64; 2],
    count: [usize; 2],
    bins: Vec<Vec<u32>>,
}

impl<'a> Rays<'a> {
    fn new(surface: &'a TriMesh) -> Self {
        let seen = |t: &[u32; 3]| t.map(|v| [1, 2].map(|k| surface.points[v as usize][k]));
        let bounds = |corners: &[[f64; 2]]| {
            let least = |k: usize| corners.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
            let most = |k: usize| (corners.iter().map(|p| p[k])).fold(f64::NEG_INFINITY, f64::max);
            ([least(0), least(1)], [most(0), most(1)])
        };
        let boxes: Vec<_> = (surface.triangles.iter())
            .map(|t| bounds(&seen(t)))
            .collect();
        let lows: Vec<[f64; 2]> = boxes.iter().map(|b| b.0).collect();
        let highs: Vec<[f64; 2]> = boxes.iter().map(|b| b.1).collect();
        let (low, high) = (bounds(&lows).0, bounds(&highs).1);
        // Bins about as large as the triangles, and no more of them than
        // triangles.
        let n = boxes.len().max(1) as f64;
        let extent = [0, 1].map(|k| (high[k] - low[k]).max(0.0));
        let mean = (boxes.iter())
            .map(|(low, high)| (high[0] - low[0]).max(high[1] - low[1]))
            .sum::<f64>()
            / n;
        let size = (extent[0] * extent[1] / n).sqrt().max(mean);
        let count = extent.map(|e| {
            if size > 0.0 && (e / size).is_finite() {
                ((e / size).ceil() as usize).clamp(1, 4096)
            } else {
                1
            }
        });
        let mut rays = Rays {
            surface,
            low,
            high,
            step: [0, 1].map(|k| extent[k] / count[k] as f64),
            count,
            bins: vec![Vec::new(); count[0] * count[1]],
        };
        for (t, (low, high)) in boxes.iter().enumerate() {
            let (Some(from), Some(to)) = (rays.bin(*low), rays.bin(*high)) else {
                continue;
            };
            for i in from[0]..=to[0] {
                for j in from[1]..=to[1] {
                    rays.bins[i * count[1] + j].push(t as u32);
                }
            }
        }
        rays
    }

    /// The bin a point is seen in, if it is within the box of the surface.
    /// A greater coordinate never gives a lesser bin.
    fn bin(&self, seen: [f64; 2]) -> Option<[usize; 2]> {
        let mut bin = [0; 2];
        for k in 0..2 {
            if !(self.low[k] <= seen[k] && seen[k] <= self.high[k]) {
                return None;
            }
            if self.count[k] > 1 {
                let along = ((seen[k] - self.low[k]) / self.step[k]).floor() as usize;
                bin[k] = along.min(self.count[k] - 1);
            }
        }
        Some(bin)
    }

    /// [`crossings`] of the surface.
    fn crossings(&self, p: Vec3) -> usize {
        let Some([i, j]) = self.bin([p[1], p[2]]) else {
            return 0;
        };
        (self.bins[i * self.count[1] + j].iter())
            .filter(|&&t| ray_meets(p, corners_of(self.surface, t)))
            .count()
    }
}

/// The lattice of a tree whose finest leaves are of the level `finest`.
struct Lattice {
    origin: Vec3,
    unit: f64,
    finest: u8,
    /// How many cells of level 0 there are along x, y and z.
    roots: [u32; 3],
    /// The far corner of an outer box: where its far faces are.
    far: Option<Vec3>,
}

impl Lattice {
    /// The side of a cell of a level, in units.
    fn side(&self, level: u8) -> i64 {
        2 << (self.finest - level)
    }

    fn low(&self, (level, i, j, k): Key) -> Place {
        let s = self.side(level);
        [i64::from(i) * s, i64::from(j) * s, i64::from(k) * s]
    }

    fn at(&self, place: Place) -> Vec3 {
        [0, 1, 2].map(|k| match self.far {
            Some(far) if place[k] == self.side(0) * i64::from(self.roots[k]) => far[k],
            _ => self.origin[k] + place[k] as f64 * self.unit,
        })
    }

    /// Whether points all lie on one face of the box of the cells of
    /// level 0.
    fn on_box(&self, places: impl Iterator<Item = Place> + Clone) -> bool {
        (0..3).any(|k| {
            let far = self.side(0) * i64::from(self.roots[k]);
            places.clone().all(|p| p[k] == 0) || places.clone().all(|p| p[k] == far)
        })
    }

    /// The cell with this lowest corner and side, if it is one of the tree.
    fn cell(&self, low: Place, side: i64) -> Option<Key> {
        let level = (0..=self.finest).find(|&level| self.side(level) == side)?;
        let at = low.map(|x| x.div_euclid(side));
        let within = (0..3).all(|k| (0..i64::from(self.roots[k]) << level).contains(&at[k]));
        (low.iter().all(|x| x.rem_euclid(side) == 0) && within)
            .then(|| (level, at[0] as u32, at[1] as u32, at[2] as u32))
    }
}

/// A cell that is made, with the leaf it is of, or, for a pyramid on an
/// outer square, the leaf the square is of.
struct Cell {
    corners: Vec<u32>,
    leaf: Key,
    /// Whether it is a leaf that stays a cube.
    cube: bool,
}

/// The cells of the kept leaves (guide 5.2 step 4), with the points they
/// use.
struct Cells<'a> {
    lattice: &'a Lattice,
    places: Vec<Place>,
    number: QuickMap<Place, u32>,
    cells: Vec<Cell>,
}

impl Cells<'_> {
    fn point(&mut self, place: Place) -> u32 {
        *self.number.entry(place).or_insert_with(|| {
            self.places.push(place);
            (self.places.len() - 1) as u32
        })
    }

    fn position(&self, v: u32) -> Vec3 {
        self.lattice.at(self.places[v as usize])
    }

    /// A pyramid or a tetrahedron on a face piece, with its tip at `tip`,
    /// turned so that it is positive.
    fn cone(&mut self, mut base: Vec<u32>, tip: u32, leaf: Key) {
        let [a, b, c] = [0, 1, 2].map(|k| self.position(base[k]));
        if orient(a, b, c, self.position(tip)) != Ordering::Greater {
            base.reverse();
        }
        base.push(tip);
        self.cells.push(Cell {
            corners: base,
            leaf,
            cube: false,
        });
    }

    /// Whether four points are the corners of a square across an axis.
    fn square(&self, corners: &[u32]) -> bool {
        let places: Vec<Place> = corners.iter().map(|&v| self.places[v as usize]).collect();
        let span = |k: usize| {
            let along = places.iter().map(|p| p[k]);
            (along.clone().min().unwrap_or(0), along.max().unwrap_or(0))
        };
        (0..3).any(|axis| {
            let (u, v) = (span((axis + 1) % 3), span((axis + 2) % 3));
            span(axis).0 == span(axis).1
                && u.1 - u.0 == v.1 - v.0
                && places.iter().all(|p| {
                    let (i, j) = (p[(axis + 1) % 3], p[(axis + 2) % 3]);
                    (i == u.0 || i == u.1) && (j == v.0 || j == v.1)
                })
        })
    }

    /// The faces of the cells that one cell alone has, each with its cell
    /// and going around so that it faces out of it; and whether some face
    /// has more than two cells.
    fn outer(&self) -> (Vec<(usize, Vec<u32>)>, bool) {
        let mut faces: BTreeMap<[u32; 4], Vec<(usize, Vec<u32>)>> = BTreeMap::new();
        for (n, cell) in self.cells.iter().enumerate() {
            let slots: &[&[usize]] = match cell.corners.len() {
                8 => &HEXAHEDRON_FACES,
                6 => &PRISM_FACES,
                5 => &PYRAMID_FACES,
                _ => &TET_FACES,
            };
            for slot in slots {
                let corners: Vec<u32> = slot.iter().map(|&k| cell.corners[k]).collect();
                let mut key = [u32::MAX; 4];
                key[..corners.len()].copy_from_slice(&corners);
                key.sort_unstable();
                faces.entry(key).or_default().push((n, corners));
            }
        }
        let crowded = faces.values().any(|cells| cells.len() > 2);
        let outer = (faces.into_values())
            .filter(|cells| cells.len() == 1)
            .flatten()
            .collect();
        (outer, crowded)
    }
}

/// The ways a face of a joining leaf is divided (guide 2.5), on the nine
/// points of the face, `[i, j]` with `i` and `j` from 0 to 2: for one
/// mark at `[2, 2]`, and for two at `[2, 0]` and `[2, 2]`.
const ONE_MARK: [&[[i64; 2]]; 5] = [
    &[[1, 1], [2, 1], [2, 2], [1, 2]],
    &[[0, 0], [1, 1], [0, 2]],
    &[[0, 0], [2, 0], [1, 1]],
    &[[1, 1], [1, 2], [0, 2]],
    &[[2, 0], [2, 1], [1, 1]],
];
const TWO_MARKS: [&[[i64; 2]]; 5] = [
    &[[1, 0], [2, 0], [2, 1], [1, 1]],
    &[[1, 1], [2, 1], [2, 2], [1, 2]],
    &[[0, 0], [1, 0], [1, 1]],
    &[[0, 0], [1, 1], [0, 2]],
    &[[0, 2], [1, 1], [1, 2]],
];
const QUARTERS: [&[[i64; 2]]; 4] = [
    &[[0, 0], [1, 0], [1, 1], [0, 1]],
    &[[1, 0], [2, 0], [2, 1], [1, 1]],
    &[[1, 1], [2, 1], [2, 2], [1, 2]],
    &[[0, 1], [1, 1], [1, 2], [0, 2]],
];
const WHOLE: [&[[i64; 2]]; 1] = [&[[0, 0], [2, 0], [2, 2], [0, 2]]];

/// The pieces of a face whose corners `[0, 0]`, `[2, 0]`, `[2, 2]`, `[0,
/// 2]` are marked as `marks` tells.
fn face_pieces(marks: [bool; 4]) -> Vec<Vec<[i64; 2]>> {
    // A quarter turn takes `[2, 2]` to `[0, 2]`, to `[0, 0]`, to `[2, 0]`.
    let turned = |piece: &[[i64; 2]], turns: usize| -> Vec<[i64; 2]> {
        let turn = |[i, j]: [i64; 2]| [2 - j, i];
        (piece.iter())
            .map(|&p| (0..turns).fold(p, |p, _| turn(p)))
            .collect()
    };
    let count = marks.iter().filter(|&&m| m).count();
    let (pieces, turns): (&[&[[i64; 2]]], usize) = match count {
        0 => (&WHOLE, 0),
        1 => {
            // The mark is at the corner 2 after no turn, 3 after one, ...
            let at = marks.iter().position(|&m| m).unwrap_or(2);
            (&ONE_MARK, (at + 2) % 4)
        }
        2 if marks[0] != marks[2] => {
            // The marks are at the corners 1 and 2 after no turn.
            let first = (0..4)
                .find(|&k| marks[k] && marks[(k + 1) % 4])
                .unwrap_or(1);
            (&TWO_MARKS, (first + 3) % 4)
        }
        _ => (&QUARTERS, 0),
    };
    pieces.iter().map(|piece| turned(piece, turns)).collect()
}

/// The pieces of the six faces of a leaf whose corners are marked as
/// `marks` tells, on the points 0, 1 and 2 along every axis; the corner
/// `n` is at 2 along x if `n` is odd, along y if `n / 2` is, along z if
/// `n / 4` is.
fn joining_pieces(marks: [bool; 8]) -> Vec<Vec<Place>> {
    let mut pieces = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for up in [0, 1] {
            let on_face = |[i, j]: [i64; 2]| {
                let mut place = [0; 3];
                place[axis] = 2 * up;
                place[u] = i;
                place[v] = j;
                place
            };
            let marked = |corner: [i64; 2]| {
                let at = on_face(corner);
                marks[(at[0] / 2 + at[1] + 2 * at[2]) as usize]
            };
            let of_face = [[0, 0], [2, 0], [2, 2], [0, 2]].map(marked);
            for piece in face_pieces(of_face) {
                pieces.push(piece.iter().map(|&at| on_face(at)).collect());
            }
        }
    }
    pieces
}

/// Guide 5.2 step 4: the cells of the leaves in `kept`.
fn cells_of<'a>(
    lattice: &'a Lattice,
    kept: &BTreeSet<Key>,
    joining: Joining,
) -> Result<Cells<'a>, Error> {
    let mut made = Cells {
        lattice,
        places: Vec::new(),
        number: QuickMap::default(),
        cells: Vec::new(),
    };
    // The corners of the leaves, by the level of the leaf: a point is
    // marked for a leaf, or a hanging node of it, when a leaf one level
    // finer has it as a corner.
    let mut corners_of: QuickSet<(u8, Place)> = QuickSet::default();
    for &leaf in kept {
        let (low, s) = (lattice.low(leaf), lattice.side(leaf.0));
        for n in 0..8 {
            let corner = [0, 1, 2].map(|k| low[k] + s * (n >> k & 1));
            corners_of.insert((leaf.0, corner));
        }
    }
    // A point of a leaf, on 0, 1 and 2 along every axis.
    let at = |leaf: Key, spot: patterns::Spot| {
        let (low, s) = (lattice.low(leaf), lattice.side(leaf.0));
        [0, 1, 2].map(|k| low[k] + spot[k] * s / 2)
    };
    // Step 4, 2, for the patterns: where the middle of a face hangs, the
    // middles of its four edges hang too, for every leaf of that level.
    let mut added: QuickSet<(u8, Place)> = QuickSet::default();
    if joining == Joining::TransitionPatterns {
        for &leaf in kept {
            for axis in 0..3 {
                for side in [0, 2] {
                    let mut middle = [1; 3];
                    middle[axis] = side;
                    if !corners_of.contains(&(leaf.0 + 1, at(leaf, middle))) {
                        continue;
                    }
                    for k in (0..3).filter(|&k| k != axis) {
                        for end in [0, 2] {
                            let mut edge = middle;
                            edge[k] = end;
                            added.insert((leaf.0, at(leaf, edge)));
                        }
                    }
                }
            }
        }
    }
    for &leaf in kept {
        let (low, s) = (lattice.low(leaf), lattice.side(leaf.0));
        let marked = |place: Place| corners_of.contains(&(leaf.0 + 1, place));
        let corner = |n: i64| [0, 1, 2].map(|k| low[k] + s * (n >> k & 1));
        let cube = |made: &mut Cells| {
            // The lower face going around so that it faces down, then the
            // upper face above it.
            let order = [0, 2, 3, 1, 4, 6, 7, 5];
            let corners = order.iter().map(|&n| made.point(corner(n))).collect();
            made.cells.push(Cell {
                corners,
                leaf,
                cube: true,
            });
        };
        match joining {
            Joining::FacePoints => {
                if !(0..8).any(|n| marked(corner(n))) {
                    cube(&mut made);
                    continue;
                }
                let tip = made.point(low.map(|x| x + s / 2));
                let marks = [0, 1, 2, 3, 4, 5, 6, 7].map(|n| marked(corner(n)));
                for piece in joining_pieces(marks) {
                    let base = (piece.iter())
                        .map(|at| made.point([0, 1, 2].map(|k| low[k] + at[k] * s / 2)))
                        .collect();
                    made.cone(base, tip, leaf);
                }
            }
            Joining::TransitionPatterns => {
                // Step 4, 1 and 2: the hanging nodes of the leaf.
                let spots = (0..27).map(|n| [n % 3, n / 3 % 3, n / 9]);
                let hanging = patterns::hanging_of(spots.filter(|&spot| {
                    let place = at(leaf, spot);
                    marked(place) || added.contains(&(leaf.0, place))
                }));
                if hanging == 0 {
                    cube(&mut made);
                    continue;
                }
                // Step 4, 4.
                let cells = patterns::cells_for(hanging).ok_or_else(|| {
                    Error::Failed(format!(
                        "a cube has hanging nodes that no pattern is for, at {:?}",
                        lattice.at(low.map(|x| x + s / 2))
                    ))
                })?;
                for cell in cells {
                    let corners = (cell.iter())
                        .map(|&spot| made.point(at(leaf, spot)))
                        .collect();
                    made.cells.push(Cell {
                        corners,
                        leaf,
                        cube: false,
                    });
                }
            }
        }
    }
    Ok(made)
}

/// The square of an outer face of four corners: the axis it is across,
/// its lowest corner, its side, and the lowest corner of the cell in
/// front of it (guide 3.2).
fn front_cell(cells: &Cells, owner: usize, corners: &[u32]) -> (usize, Place, i64) {
    let places: Vec<Place> = corners.iter().map(|&v| cells.places[v as usize]).collect();
    let axis = (0..3)
        .find(|&k| places.iter().all(|p| p[k] == places[0][k]))
        .unwrap_or(0);
    let low = [0, 1, 2].map(|k| places.iter().map(|p| p[k]).min().unwrap_or(0));
    let other = (axis + 1) % 3;
    let side = places.iter().map(|p| p[other]).max().unwrap_or(0) - low[other];
    // The cell lies where the points of its owner do not.
    let of_owner = &cells.cells[owner].corners;
    let below = (of_owner.iter()).any(|&v| cells.places[v as usize][axis] < low[axis]);
    let mut front = low;
    if !below {
        front[axis] -= side;
    }
    (axis, front, side)
}

/// The core of cubes in the region that `surface` encloses (guide 5.2
/// steps 1 to 5). The surface is given as its triangles; a quadrilateral
/// counts as the two it is divided into. Nothing of the surface is
/// changed. Without a leaf that can be kept, the core is empty.
pub fn grid_core(surface: &TriMesh, options: &VolumeOptions) -> Result<GridCore, Error> {
    check_options(options)?;
    // With an outer box, the cubes grow to those of its level 0 away from
    // the surface, unless a largest edge length is set: the target size
    // reaches above their side.
    let grown;
    let options = match (&options.outer_box, options.max_size) {
        (Some(outer), None) => {
            let reach = 1.0 + options.gradation * 3f64.sqrt();
            grown = VolumeOptions {
                max_size: Some(outer.size * reach),
                ..options.clone()
            };
            &grown
        }
        _ => options,
    };
    let (field, _) = target_sizes(surface, options);
    let closed = closed_by_box(surface, options.outer_box.as_ref())?;
    let rays = Rays::new(closed.as_ref().map_or(surface, |closed| &closed.mesh));
    let tree = octree(
        surface,
        &rays,
        &field,
        options.joining,
        options.outer_box.as_ref(),
    )?;
    let lattice = lattice_of(&tree);
    let kept = kept_leaves(&tree, surface, &rays);
    // Step 7, for the tree: G7 and G8.
    let middle = |key: Key| tree.low(key).map(|x| x + 0.5 * tree.size(key.0));
    if let Some(&leaf) = too_coarse(&tree, options.joining).first() {
        return Err(Error::Failed(format!(
            "a cube is beside one less than half its size, at {:?} (G7)",
            middle(leaf)
        )));
    }
    if let Some(leaf) = too_large(&tree, &kept, &field) {
        return Err(Error::Failed(format!(
            "a cube is larger than the target size allows, at {:?} (G8)",
            middle(leaf)
        )));
    }
    let reached = closed.map(|closed| closed.faces).unwrap_or_default();
    core_with_kept(&tree, &lattice, kept, options.joining, &reached).map(|(core, _)| core)
}

/// A surface that is open in planes across an axis, closed there.
pub(super) struct ClosedInPlanes {
    /// The surface, and after its triangles those that close it, between
    /// its own points.
    pub mesh: TriMesh,
    /// The planes it is open in: the axis across each, and its coordinate.
    pub planes: Vec<(usize, f64)>,
}

/// Close a surface whose borders each lie in a plane across an axis, as a
/// cut leaves them (see [`crate::knife`]), with triangles between the
/// points of the borders: what lies inside an odd number of the borders
/// in a plane. `None` for a surface without borders.
pub(super) fn closed_in_planes(surface: &TriMesh) -> Result<Option<ClosedInPlanes>, Error> {
    let borders = crate::cap::borders(surface);
    if borders.is_empty() {
        return Ok(None);
    }
    let mut planes: BTreeMap<(usize, u64), Vec<(u32, u32)>> = BTreeMap::new();
    for border in borders {
        let Some((axis, at)) = border.plane else {
            let (low, high) = border.bounds(surface);
            return Err(Error::InvalidInput(format!(
                "the surface is not closed: it has a border between {low:?} and {high:?}, \
                 which does not lie in one plane across an axis (a surface that is cut at \
                 two planes that meet is not filled yet)"
            )));
        };
        (planes.entry((axis, at.to_bits())).or_default()).extend(border.edges);
    }
    let mut mesh = surface.clone();
    for ((axis, _), edges) in &planes {
        let (triangles, _) = crate::cap::fill_plane(surface, *axis, edges, &[])?;
        mesh.triangles.extend(triangles);
    }
    let planes = (planes.into_keys())
        .map(|(axis, at)| (axis, f64::from_bits(at)))
        .collect();
    Ok(Some(ClosedInPlanes { mesh, planes }))
}

/// A surface that is open on faces of an outer box, closed there.
pub(super) struct ClosedByBox {
    /// The surface, and after its triangles those that close it, between
    /// its own points.
    pub mesh: TriMesh,
    /// The faces of the box that the surface reaches: the axis across
    /// each, and whether it is the far one.
    pub faces: Vec<(usize, bool)>,
}

/// Guide 4.1: a surface may reach the faces of an outer box and be open
/// there, as a body is that was cut at a plane of symmetry: the box closes
/// it. Its borders must each lie in a face of the box. `None` for a
/// surface without borders.
pub(super) fn closed_by_box(
    surface: &TriMesh,
    outer: Option<&OuterBox>,
) -> Result<Option<ClosedByBox>, Error> {
    let Some(closed) = closed_in_planes(surface)? else {
        return Ok(None);
    };
    let mut faces = Vec::new();
    for &(axis, at) in &closed.planes {
        let face = outer.and_then(|outer| {
            if at == outer.min[axis] {
                Some((axis, false))
            } else if at == outer.far()[axis] {
                Some((axis, true))
            } else {
                None
            }
        });
        let Some(face) = face else {
            let name = ["x", "y", "z"][axis];
            let faces = match outer {
                Some(outer) => format!(
                    "the faces of the outer box are at {name} = {} and {}",
                    outer.min[axis],
                    outer.far()[axis]
                ),
                None => "there is no outer box, which would close it at a face".into(),
            };
            return Err(Error::InvalidInput(format!(
                "the surface is not closed: it is open at {name} = {at}, and {faces}"
            )));
        };
        faces.push(face);
    }
    Ok(Some(ClosedByBox {
        mesh: closed.mesh,
        faces,
    }))
}

/// Guide 5.2 step 3: the leaves to keep, those that are not near the
/// boundary and lie in the region it encloses.
/// `rays` are those of the surface as it bounds the region: with the
/// faces that close it where it is open on an outer box.
fn kept_leaves(tree: &Tree, surface: &TriMesh, rays: &Rays) -> BTreeSet<Key> {
    let leaves = tree.leaves();
    // Step 3, 1: the leaves near the boundary.
    let mut near: QuickSet<Key> = QuickSet::default();
    for triangle in &surface.triangles {
        let corners = triangle.map(|v| surface.points[v as usize]);
        let longest = (0..3)
            .map(|k| {
                let (p, q) = (corners[k], corners[(k + 1) % 3]);
                (0..3).map(|c| (p[c] - q[c]).powi(2)).sum::<f64>().sqrt()
            })
            .fold(0.0, f64::max);
        let mut open = tree.first();
        while let Some(key) = open.pop() {
            let a = tree.size(key.0);
            let grown = GAP * a.max(longest);
            let low = tree.low(key).map(|x| x - grown);
            let high = tree.low(key).map(|x| x + a + grown);
            // What is not near a cell is not near the cells in it: they
            // are grown by no more.
            let apart = (0..3).any(|k| {
                corners.iter().all(|p| p[k] < low[k]) || corners.iter().all(|p| p[k] > high[k])
            });
            if apart {
                continue;
            }
            match tree.nodes.get(&key) {
                Some(true) => {
                    if !near.contains(&key) && box_meets_triangle(low, high, &corners) {
                        near.insert(key);
                    }
                }
                Some(false) => open.extend(Tree::children(key)),
                None => {}
            }
        }
    }
    // Step 3, 2: of the others, those in the region. Leaves that share a
    // face are on the same side of the boundary, which neither meets.
    let mut kept: BTreeSet<Key> = BTreeSet::new();
    let mut seen: QuickSet<Key> = QuickSet::default();
    for &first in &leaves {
        if near.contains(&first) || !seen.insert(first) {
            continue;
        }
        let mut group = vec![first];
        let mut next = 0;
        while next < group.len() {
            let leaf = group[next];
            next += 1;
            for axis in 0..3 {
                for up in [false, true] {
                    for other in tree.across(leaf, axis, up) {
                        if !near.contains(&other) && seen.insert(other) {
                            group.push(other);
                        }
                    }
                }
            }
        }
        // `first` is the least of its group: the leaves are gone through
        // in their order.
        if in_region(tree, first, rays) {
            kept.extend(group);
        }
    }
    kept
}

/// Guide 5.2 steps 4 and 5: the cells of the leaves in `kept`, less those
/// that are taken out so that the pyramids on the outer squares fit and
/// the outer faces are a closed manifold, with those pyramids.
#[cfg(test)]
fn core_of(
    tree: &Tree,
    lattice: &Lattice,
    kept: BTreeSet<Key>,
    joining: Joining,
) -> Result<GridCore, Error> {
    core_with_kept(tree, lattice, kept, joining, &[]).map(|(core, _)| core)
}

/// As [`core_of`], with the leaves that are kept in the end. `reached`
/// are the faces of an outer box that the surface reaches (see
/// [`closed_by_box`]): the cubes need not cover them.
fn core_with_kept(
    tree: &Tree,
    lattice: &Lattice,
    mut kept: BTreeSet<Key>,
    joining: Joining,
    reached: &[(usize, bool)],
) -> Result<(GridCore, BTreeSet<Key>), Error> {
    let (cells, outer, on_box) = loop {
        let cells = cells_of(lattice, &kept, joining)?;
        let (outer, crowded) = cells.outer();
        if crowded {
            return Err(Error::Failed(
                "the cells of the cubes do not fit together: a face has more than two cells".into(),
            ));
        }
        let mut out: BTreeSet<Key> = BTreeSet::new();
        let owner = |n: usize| cells.cells[n].leaf;
        // The faces on an outer box are the boundary there: they get no
        // pyramids and may have any shape (step 5, on S_D).
        let on_box: Vec<bool> = (outer.iter())
            .map(|(_, corners)| {
                tree.bounded && lattice.on_box(corners.iter().map(|&v| cells.places[v as usize]))
            })
            .collect();
        // The outer faces towards the gap.
        let gap = || {
            (outer.iter().zip(&on_box))
                .filter(|(_, on)| !**on)
                .map(|(face, _)| face)
        };
        // 5: an outer face of four corners that is no square has no cell
        // in front of it for the tip of a pyramid. Only leaves divided by
        // a pattern have such faces.
        let odd: BTreeSet<Key> = gap()
            .filter(|(_, corners)| corners.len() == 4 && !cells.square(corners))
            .map(|(cell, _)| owner(*cell))
            .collect();
        if !odd.is_empty() {
            for leaf in odd {
                kept.remove(&leaf);
            }
            continue;
        }
        // 2: the cell in front of an outer square holds no kept leaf.
        let mut fronts: BTreeMap<(Place, i64), Vec<(usize, usize)>> = BTreeMap::new();
        for (cell, corners) in gap().filter(|(_, corners)| corners.len() == 4) {
            let (axis, front, side) = front_cell(&cells, *cell, corners);
            fronts.entry((front, side)).or_default().push((axis, *cell));
            if let Some(key) = lattice.cell(front, side) {
                match tree.over(key) {
                    Some((leaf, true)) if kept.contains(&leaf) => {
                        out.insert(leaf);
                    }
                    Some((cell, false)) => {
                        let mut inside = Vec::new();
                        tree.leaves_of(cell, &|_| true, &mut inside);
                        out.extend(inside.into_iter().filter(|leaf| kept.contains(leaf)));
                    }
                    _ => {}
                }
            }
        }
        // A cell with two squares only, across from each other: their
        // pyramids would touch at their tips alone.
        for squares in fronts.values() {
            if let [(axis, a), (other, b)] = squares[..]
                && axis == other
            {
                out.extend([owner(a), owner(b)]);
            }
        }
        // 3: every edge of the outer faces has two of them, and the faces
        // at a point hang together.
        let mut edges: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut at_point: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (f, (_, corners)) in outer.iter().enumerate() {
            for k in 0..corners.len() {
                let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
                edges.entry((a.min(b), a.max(b))).or_default().push(f);
                at_point.entry(a).or_default().push(f);
            }
        }
        for faces in edges.values().filter(|faces| faces.len() != 2) {
            out.extend(faces.iter().map(|&f| owner(outer[f].0)));
        }
        for (&point, faces) in &at_point {
            // The faces at the point, joined across the edges at it.
            let mut group: Vec<usize> = (0..faces.len()).collect();
            fn root(group: &mut [usize], mut k: usize) -> usize {
                while group[k] != k {
                    group[k] = group[group[k]];
                    k = group[k];
                }
                k
            }
            for (i, &f) in faces.iter().enumerate() {
                for (j, &g) in faces.iter().enumerate().skip(i + 1) {
                    let shares = |x: &[u32], y: &[u32]| {
                        x.iter().any(|&v| {
                            v != point && y.contains(&v) && {
                                // `v` is next to the point in both faces.
                                let next = |face: &[u32]| {
                                    let at = face.iter().position(|&w| w == point).unwrap_or(0);
                                    let n = face.len();
                                    face[(at + 1) % n] == v || face[(at + n - 1) % n] == v
                                };
                                next(x) && next(y)
                            }
                        })
                    };
                    if shares(&outer[f].1, &outer[g].1) {
                        let (a, b) = (root(&mut group, i), root(&mut group, j));
                        group[a] = b;
                    }
                }
            }
            let first = root(&mut group, 0);
            if (1..faces.len()).any(|k| root(&mut group, k) != first) {
                out.extend(faces.iter().map(|&f| owner(outer[f].0)));
            }
        }
        if out.is_empty() {
            break (cells, outer, on_box);
        }
        for leaf in out {
            kept.remove(&leaf);
        }
    };
    let mut cells = cells;
    let inside = cells.cells.len();
    // Step 5, 6: a pyramid on every outer square, its tip in the middle of
    // the cell in front.
    for ((cell, corners), _) in
        (outer.iter().zip(&on_box)).filter(|((_, corners), on)| corners.len() == 4 && !**on)
    {
        let (_, front, side) = front_cell(&cells, *cell, corners);
        let tip = cells.point(front.map(|x| x + side / 2));
        let leaf = cells.cells[*cell].leaf;
        cells.cone(corners.clone(), tip, leaf);
    }
    // Step 5, on S_D: the faces on an outer box cover all of it, which
    // they do when every leaf with a face on the box is kept. The other
    // open faces are then a closed surface apart from the box.
    let mut gap_points: BTreeMap<Place, i64> = BTreeMap::new();
    if tree.bounded {
        for leaf in tree.leaves() {
            let (low, side) = (lattice.low(leaf), lattice.side(leaf.0));
            if !kept.contains(&leaf) {
                for &(k, far) in reached {
                    let at = if far { low[k] + side } else { low[k] };
                    let end = if far {
                        lattice.side(0) * i64::from(tree.roots[k])
                    } else {
                        0
                    };
                    if at != end {
                        continue;
                    }
                    let (u, v) = ((k + 1) % 3, (k + 2) % 3);
                    for (du, dv) in [(0, 0), (side, 0), (0, side), (side, side)] {
                        let mut place = low;
                        place[k] = at;
                        place[u] += du;
                        place[v] += dv;
                        let least = gap_points.entry(place).or_insert(side);
                        *least = (*least).min(side);
                    }
                }
            }
            // The faces of the box it has a face on.
            let mut on = (0..3).flat_map(|k| {
                let far = low[k] + side == lattice.side(0) * i64::from(tree.roots[k]);
                [
                    (low[k] == 0).then_some((k, false)),
                    far.then_some((k, true)),
                ]
            });
            let mut on = on.by_ref().flatten().peekable();
            let on_box = on.peek().is_some();
            // Where the surface reaches the box, the gap comes out on it
            // (step 6).
            let open = on.any(|face| reached.contains(&face));
            if on_box && !open && !kept.contains(&leaf) {
                return Err(Error::Failed(format!(
                    "the cubes do not reach the outer box at {:?}: a surface is too close to \
                     the box there, or outside it",
                    lattice.at(low.map(|x| x + side / 2))
                )));
            }
        }
    }
    let (open, crowded) = cells.outer();
    let (boundary, open): (Vec<_>, Vec<_>) = open.into_iter().partition(|(_, corners)| {
        tree.bounded && lattice.on_box(corners.iter().map(|&v| cells.places[v as usize]))
    });
    if crowded || open.iter().any(|(_, corners)| corners.len() != 3) {
        return Err(Error::Failed(
            "the pyramids on the outer squares of the cubes do not fit together".into(),
        ));
    }
    let mut core = GridCore {
        points: cells
            .places
            .iter()
            .map(|&place| lattice.at(place))
            .collect(),
        outer_pyramids: cells.cells.len() - inside,
        surface: (open.iter())
            .map(|(_, corners)| [corners[0], corners[1], corners[2]])
            .collect(),
        origin: lattice.origin,
        unit: lattice.unit,
        far: lattice.far,
        joining,
        outer_faces: boundary.into_iter().map(|(_, corners)| corners).collect(),
        gap_points: (gap_points.into_iter())
            .map(|(place, side)| (lattice.at(place), side as f64 * lattice.unit))
            .collect(),
        ..GridCore::default()
    };
    for cell in &cells.cells {
        match cell.corners[..] {
            [a, b, c, d, e, f, g, h] if cell.cube => core.cubes.push([a, b, c, d, e, f, g, h]),
            [a, b, c, d, e, f, g, h] => core.hexahedra.push([a, b, c, d, e, f, g, h]),
            [a, b, c, d, e, f] => core.prisms.push([a, b, c, d, e, f]),
            [a, b, c, d, e] => core.pyramids.push([a, b, c, d, e]),
            [a, b, c, d] => core.tets.push([a, b, c, d]),
            _ => {}
        }
    }
    Ok((core, kept))
}

/// As [`fill_with_quads_watched`], with a core of cubes inside (the guide,
/// chapter 5): the cubes are made first, and the rest of the region,
/// between the surface and the core, is filled with tetrahedra, with a
/// pyramid on every quadrilateral of the surface.
///
/// The points of the result are those of the surface, then those of the
/// core, then the points added between. The cubes are its `hexahedra`,
/// after the hexahedra of the leaves that join two sizes; the pyramids,
/// tetrahedra and prisms of the core are its `layer_pyramids`,
/// `layer_tets` and `prisms`. A region with no room for a cube is filled
/// as without.
pub fn fill_with_grid_watched(
    surface: &TriMesh,
    quads: &Quads,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    let core = grid_core(surface, options)?;
    if core.surface.is_empty() && core.outer_faces.is_empty() {
        return fill_with_quads_watched(surface, quads, options, watch);
    }
    let mesh = fill_around(surface, quads, &core, options, watch)?;
    // Step 7, for the cells of the core: G2 and G9. The rest is measured
    // as any volume mesh is.
    if let Some(measured) = measure_core(&mesh) {
        if let Some(at) = measured.not_on_lattice.first() {
            return Err(Error::Failed(format!(
                "a cube is not a cell of the lattice of the octree, at {at:?} (G2)"
            )));
        }
        if let Some(at) = measured.angles_outside.first() {
            let (least, most) = angle_bounds(options.joining).2;
            return Err(Error::Failed(format!(
                "a cell between cubes has an angle between its faces below {least} or above \
                 {most} degrees, at {at:?} (G9)"
            )));
        }
    }
    Ok(mesh)
}

/// What is measured on the cells of a core in a volume mesh (the guide,
/// 4.2): the cubes and their volume, and where G2 and G9 do not hold, by
/// the middles of the cells.
pub(super) struct CoreMeasures {
    pub joining: Joining,
    pub cubes: usize,
    pub cube_volume: f64,
    pub not_on_lattice: Vec<Vec3>,
    pub angles_outside: Vec<Vec3>,
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
}

/// Measure the cells of the core of a volume mesh, if it has one.
pub(super) fn measure_core(mesh: &VolumeMesh) -> Option<CoreMeasures> {
    use super::quality::{pyramid_angles_deg, tet_dihedral_angles_deg};
    let core = mesh.core?;
    let at = |v: u32| mesh.points[v as usize];
    // The point of the lattice at a position, if it is one: reckoned as
    // the lattice reckons its points, it must give the same numbers.
    let place = |v: u32| -> Option<Place> {
        let p = at(v);
        let of = |x: f64, k: usize| ((x - core.origin[k]) / core.unit).round() as i64;
        let place = [0, 1, 2].map(|k| of(p[k], k));
        (0..3)
            .all(|k| {
                core.origin[k] + place[k] as f64 * core.unit == p[k]
                    || (core.far).is_some_and(|far| p[k] == far[k] && place[k] == of(far[k], k))
            })
            .then_some(place)
    };
    let middle = |corners: &[u32]| {
        let n = corners.len() as f64;
        [0, 1, 2].map(|k| corners.iter().map(|&v| at(v)[k]).sum::<f64>() / n)
    };
    let mut measured = CoreMeasures {
        joining: core.joining,
        cubes: core.cubes,
        cube_volume: 0.0,
        not_on_lattice: Vec::new(),
        angles_outside: Vec::new(),
        min_angle_deg: f64::INFINITY,
        max_angle_deg: 0.0,
    };
    for cube in &mesh.hexahedra[mesh.hexahedra.len() - core.cubes..] {
        let places: Option<Vec<Place>> = cube.iter().map(|&v| place(v)).collect();
        if !places.is_some_and(|places| lattice_cube(&places)) {
            measured.not_on_lattice.push(middle(cube));
        }
        let extent = |k: usize| {
            let along = cube.iter().map(|&v| at(v)[k]);
            along.clone().fold(f64::NEG_INFINITY, f64::max) - along.fold(f64::INFINITY, f64::min)
        };
        measured.cube_volume += extent(0) * extent(1) * extent(2);
    }
    let tets = &mesh.layer_tets[mesh.layer_tets.len() - core.tets..];
    let pyramids = &mesh.layer_pyramids[mesh.layer_pyramids.len() - core.pyramids..];
    let prisms = &mesh.prisms[mesh.prisms.len() - core.prisms..];
    let before_cubes = mesh.hexahedra.len() - core.cubes;
    let hexahedra = &mesh.hexahedra[before_cubes - core.hexahedra..before_cubes];
    let cells = (tets.iter().map(|t| (&t[..], &TET_FACES[..])))
        .chain(pyramids.iter().map(|p| (&p[..], &PYRAMID_FACES[..])))
        .chain(prisms.iter().map(|p| (&p[..], &PRISM_FACES[..])))
        .chain(hexahedra.iter().map(|h| (&h[..], &HEXAHEDRON_FACES[..])));
    let (least, most, _) = angle_bounds(core.joining);
    for (corners, faces) in cells {
        let places: Option<Vec<Place>> = corners.iter().map(|&v| place(v)).collect();
        if !places.is_some_and(|places| angles_within(&places, faces, least, most)) {
            measured.angles_outside.push(middle(corners));
        }
        let angles = match *corners {
            [a, b, c, d] => tet_dihedral_angles_deg(&[a, b, c, d].map(at)).to_vec(),
            [a, b, c, d, e] => pyramid_angles_deg(&[a, b, c, d, e].map(at)).to_vec(),
            // A prism or a hexahedron of a pattern: its faces are flat.
            _ => {
                let corners: Vec<Vec3> = corners.iter().map(|&v| at(v)).collect();
                flat_face_angles_deg(&corners, faces)
            }
        };
        for angle in angles {
            measured.min_angle_deg = measured.min_angle_deg.min(angle);
            measured.max_angle_deg = measured.max_angle_deg.max(angle);
        }
    }
    Some(measured)
}

/// G2: whether eight points of the lattice are the corners of a cell of
/// the octree: a cube along the axes whose side is a power of two units,
/// two at least, and whose lowest corner is a whole number of sides from
/// the origin.
fn lattice_cube(places: &[Place]) -> bool {
    let low = [0, 1, 2].map(|k| places.iter().map(|p| p[k]).min().unwrap_or(0));
    let high = [0, 1, 2].map(|k| places.iter().map(|p| p[k]).max().unwrap_or(0));
    let side = high[0] - low[0];
    side >= 2
        && side & (side - 1) == 0
        && (0..3).all(|k| high[k] - low[k] == side && low[k].rem_euclid(side) == 0)
        && (0..8).all(|n| places.contains(&[0, 1, 2].map(|k| low[k] + side * (n >> k & 1))))
}

/// The bounds of G9 for the cells of a way to join: the squares of the
/// cosines of the least and of the greatest angle between two faces, each
/// as a fraction, and the two angles in degrees as a message tells them.
/// With points on the faces 45 and 120 degrees; with the patterns the
/// angles whose cosines are the roots of 20/21 and, below zero, of 6/7
/// (guide 4.2).
type CosineSquared = (i128, i128);
fn angle_bounds(joining: Joining) -> (CosineSquared, CosineSquared, (&'static str, &'static str)) {
    match joining {
        Joining::FacePoints => ((1, 2), (1, 4), ("45", "120")),
        Joining::TransitionPatterns => ((20, 21), (6, 7), ("12.6", "157.8")),
    }
}

/// The angles between the faces of a cell that share an edge, in degrees,
/// for a cell whose faces are flat.
fn flat_face_angles_deg(corners: &[Vec3], faces: &[&[usize]]) -> Vec<f64> {
    let normal = |face: &[usize]| {
        let [a, b, c] = [0, 1, 2].map(|k| corners[face[k]]);
        let (u, v) = (
            [0, 1, 2].map(|k| b[k] - a[k]),
            [0, 1, 2].map(|k| c[k] - a[k]),
        );
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut angles = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        for g in &faces[i + 1..] {
            if f.iter().filter(|k| g.contains(k)).count() == 2 {
                let (m, n) = (normal(f), normal(g));
                let cosine = -dot(m, n) / (dot(m, m) * dot(n, n)).sqrt();
                angles.push(cosine.clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
    }
    angles
}

/// The angles between the faces of a prism or a hexahedron of a core that
/// share an edge, in degrees: the faces of these cells are flat.
pub fn core_cell_angles_deg(points: &[Vec3], cell: &[u32]) -> Vec<f64> {
    let corners: Vec<Vec3> = cell.iter().map(|&v| points[v as usize]).collect();
    let faces: &[&[usize]] = if cell.len() == 6 {
        &PRISM_FACES
    } else {
        &HEXAHEDRON_FACES
    };
    flat_face_angles_deg(&corners, faces)
}

/// G9, decided exactly: whether every angle between two faces of a cell
/// that share an edge is within the bounds, given as [`angle_bounds`]
/// gives them. The cell is given by
/// points of the lattice and its faces as they go around. The points are
/// first moved to the first and divided by what their coordinates have in
/// common, so that the numbers stay small; a cell whose numbers would
/// overflow is not one of the core, and fails.
fn angles_within(
    places: &[Place],
    faces: &[&[usize]],
    least: CosineSquared,
    most: CosineSquared,
) -> bool {
    let first = places[0];
    let mut moved: Vec<[i128; 3]> = (places.iter())
        .map(|p| [0, 1, 2].map(|k| i128::from(p[k] - first[k])))
        .collect();
    let common = (moved.iter().flatten()).fold(0, |g, &x| gcd(g, x.abs()));
    if common > 1 {
        for p in &mut moved {
            for x in p.iter_mut() {
                *x /= common;
            }
        }
    }
    let normal = |face: &[usize]| -> Option<[i128; 3]> {
        let [a, b, c] = [0, 1, 2].map(|k| moved[face[k]]);
        let (u, v) = (
            [0, 1, 2].map(|k| b[k] - a[k]),
            [0, 1, 2].map(|k| c[k] - a[k]),
        );
        Some([
            u[1].checked_mul(v[2])?
                .checked_sub(u[2].checked_mul(v[1])?)?,
            u[2].checked_mul(v[0])?
                .checked_sub(u[0].checked_mul(v[2])?)?,
            u[0].checked_mul(v[1])?
                .checked_sub(u[1].checked_mul(v[0])?)?,
        ])
    };
    let dot = |a: [i128; 3], b: [i128; 3]| -> Option<i128> {
        a[0].checked_mul(b[0])?
            .checked_add(a[1].checked_mul(b[1])?)?
            .checked_add(a[2].checked_mul(b[2])?)
    };
    // The faces go around the same way seen from inside, so the angle θ
    // between two of them has cos θ = -d / (|m| |n|), with d the product
    // of their normals m and n. θ is at least the least angle, whose
    // cosine squared is p / q, when d ≥ 0 or q d² ≤ p |m|² |n|²; it is at
    // most the greatest, with p / q, when d ≤ 0 or q d² ≤ p |m|² |n|².
    let within = |f: &[usize], g: &[usize]| -> Option<bool> {
        let (m, n) = (normal(f)?, normal(g)?);
        let d = dot(m, n)?;
        let both = dot(m, m)?.checked_mul(dot(n, n)?)?;
        let square = d.checked_mul(d)?;
        let (p, q) = if d < 0 { least } else { most };
        Some(d == 0 || square.checked_mul(q)? <= both.checked_mul(p)?)
    };
    faces.iter().enumerate().all(|(i, f)| {
        faces[i + 1..].iter().all(|g| {
            // Faces that share an edge share two corners.
            let shared = f.iter().filter(|k| g.contains(k)).count();
            shared != 2 || within(f, g) == Some(true)
        })
    })
}

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The edges of the borders of `mesh`, by the face of the outer box they
/// lie in: the axis across it, and the edges, each the other way around
/// than its triangle goes. Fails for a border that lies in no face of the
/// box.
#[allow(clippy::type_complexity)]
fn borders_on_box(
    mesh: &TriMesh,
    outer: Option<&OuterBox>,
) -> Result<Vec<(usize, Vec<(u32, u32)>)>, Error> {
    let mut faces: BTreeMap<(usize, bool), Vec<(u32, u32)>> = BTreeMap::new();
    for border in crate::cap::borders(mesh) {
        let face = (border.plane).zip(outer).and_then(|((axis, at), outer)| {
            if at == outer.min[axis] {
                Some((axis, false))
            } else if at == outer.far()[axis] {
                Some((axis, true))
            } else {
                None
            }
        });
        let Some(face) = face else {
            let (low, high) = border.bounds(mesh);
            return Err(Error::Failed(format!(
                "the gap between the surface and the cubes comes out on more than one face \
                 of the outer box, between {low:?} and {high:?}: a surface that reaches two \
                 faces of the box at their edge is not filled yet"
            )));
        };
        faces.entry(face).or_default().extend(border.edges);
    }
    Ok((faces.into_iter())
        .map(|((axis, _), edges)| (axis, edges))
        .collect())
}

/// `c_b` (guide 5.4): how far a point that is added where the gap comes
/// out on an outer box stays from the border of the surface there, in
/// sides of the leaf it is a corner of.
const GAP_POINT_CLEAR: f64 = 0.6;

/// Guide 5.2 step 6, where the gap comes out on a face of an outer box
/// across `axis`: of `candidates` (see [`GridCore::gap_points`]), those in
/// the plane of `edges`, the borders there, that lie in `triangles`, which
/// fill what is between the borders, and away from the borders: from
/// those of the surface, whose points come before `first`, by
/// [`GAP_POINT_CLEAR`] sides, and off those of the core.
fn gap_points_in(
    mesh: &TriMesh,
    first: u32,
    axis: usize,
    edges: &[(u32, u32)],
    triangles: &[[u32; 3]],
    candidates: &[(Vec3, f64)],
) -> Vec<Vec3> {
    use robust::{Coord, orient2d};
    let Some(&(start, _)) = edges.first() else {
        return Vec::new();
    };
    let at = mesh.points[start as usize][axis];
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let flat = |p: Vec3| Coord { x: p[u], y: p[v] };
    let of = |n: u32| flat(mesh.points[n as usize]);
    // The squared distance from a point to a segment.
    let apart = |p: Coord<f64>, a: Coord<f64>, b: Coord<f64>| {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let length = dx * dx + dy * dy;
        let t = if length > 0.0 {
            (((p.x - a.x) * dx + (p.y - a.y) * dy) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p.x - a.x - t * dx).powi(2) + (p.y - a.y - t * dy).powi(2)
    };
    (candidates.iter())
        .filter(|(p, _)| p[axis] == at)
        .filter(|&&(p, side)| {
            let p = flat(p);
            let clear = edges.iter().all(|&(a, b)| {
                // Off a border of the core, a candidate is half a side
                // from it at least (step 6): a quarter tells those on it
                // from the others.
                let least = if a < first {
                    GAP_POINT_CLEAR * side
                } else {
                    0.25 * side
                };
                apart(p, of(a), of(b)) >= least * least
            });
            clear
                && triangles.iter().any(|t| {
                    let [a, b, c] = t.map(of);
                    let turn = orient2d(a, b, c);
                    [(a, b), (b, c), (c, a)]
                        .iter()
                        .all(|&(x, y)| orient2d(x, y, p) * turn >= 0.0)
                })
        })
        .map(|&(p, _)| p)
        .collect()
}

/// Guide 5.2 step 6: fill the rest of the region, between `surface` and
/// the outer faces of `core`. The result is as that of
/// [`fill_with_grid_watched`].
fn fill_around(
    surface: &TriMesh,
    quads: &Quads,
    core: &GridCore,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    // Step 6: the surface and the outer faces of the core together bound
    // the rest. Of the points of the core, the fill is given those on its
    // outer faces.
    let first = surface.points.len() as u32;
    let mut local = vec![u32::MAX; core.points.len()];
    let mut global: Vec<u32> = Vec::new();
    let mut both = surface.clone();
    for triangle in &core.surface {
        let corners = triangle.map(|v| {
            if local[v as usize] == u32::MAX {
                local[v as usize] = first + global.len() as u32;
                global.push(v);
                both.points.push(core.points[v as usize]);
            }
            local[v as usize]
        });
        both.triangles.push(corners);
    }
    // Where the surface reaches an outer box, the gap comes out on the
    // faces of the box: between the border of the surface and that of the
    // faces of the core there, triangles close what bounds the rest.
    // The points of the core among those of `both` end here: what follows
    // are points of the rest.
    let known = both.points.len() as u32;
    for (axis, edges) in borders_on_box(&both, options.outer_box.as_ref())? {
        // Between the points of the borders alone first: this tells what
        // is filled. Then with the corners of the leaves left out there
        // that lie in it, away from the borders, so that the triangles
        // are of the size of the cubes beside them.
        let (triangles, _) = crate::cap::fill_plane(&both, axis, &edges, &[])?;
        let more = gap_points_in(&both, first, axis, &edges, &triangles, &core.gap_points);
        if more.is_empty() {
            both.triangles.extend(triangles);
            continue;
        }
        let start = both.points.len() as u32;
        both.points.extend_from_slice(&more);
        let more: Vec<u32> = (start..both.points.len() as u32).collect();
        let (triangles, _) = crate::cap::fill_plane(&both, axis, &edges, &more)?;
        both.triangles.extend(triangles);
    }
    // An outer box without a surface in it is all cubes: nothing is left
    // to fill.
    let inner = if both.triangles.is_empty() {
        VolumeMesh {
            points: Vec::new(),
            tets: Vec::new(),
            depth: Vec::new(),
            pyramids: Vec::new(),
            prisms: Vec::new(),
            hexahedra: Vec::new(),
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        }
    } else {
        fill_with_quads_watched(&both, quads, options, watch)?
    };
    let core_points = core.points.len() as u32;
    let place = |v: u32| {
        if v < first {
            v
        } else if v < known {
            first + global[(v - first) as usize]
        } else {
            first + core_points + (v - known)
        }
    };
    let of_core = |v: u32| first + v;
    let mut points = surface.points.clone();
    points.extend_from_slice(&core.points);
    points.extend_from_slice(&inner.points[known as usize..]);
    Ok(VolumeMesh {
        points,
        tets: inner.tets.iter().map(|t| t.map(place)).collect(),
        depth: inner.depth,
        pyramids: inner.pyramids.iter().map(|p| p.map(place)).collect(),
        prisms: core.prisms.iter().map(|p| p.map(of_core)).collect(),
        hexahedra: (core.hexahedra.iter().chain(&core.cubes))
            .map(|c| c.map(of_core))
            .collect(),
        layer_tets: core.tets.iter().map(|t| t.map(of_core)).collect(),
        layer_pyramids: core.pyramids.iter().map(|p| p.map(of_core)).collect(),
        core: Some(CoreCells {
            cubes: core.cubes.len(),
            hexahedra: core.hexahedra.len(),
            prisms: core.prisms.len(),
            tets: core.tets.len(),
            pyramids: core.pyramids.len(),
            joining: core.joining,
            origin: core.origin,
            unit: core.unit,
            far: core.far,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::sphere_surface;
    use crate::volume::quality::tet_volume;

    fn together(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let shift = a.points.len() as u32;
        let mut points = a.points.clone();
        points.extend(&b.points);
        let mut triangles = a.triangles.clone();
        triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + shift)));
        TriMesh { points, triangles }
    }

    /// Every cell of the mesh by its corners, with the places of the
    /// corners of its faces.
    fn cells(mesh: &VolumeMesh) -> Vec<(Vec<u32>, &'static [&'static [usize]])> {
        let tets = (mesh.tets.iter().chain(&mesh.layer_tets)).map(|c| (c.to_vec(), &TET_FACES[..]));
        let pyramids = (mesh.pyramids.iter().chain(&mesh.layer_pyramids))
            .map(|c| (c.to_vec(), &PYRAMID_FACES[..]));
        let prisms = mesh.prisms.iter().map(|c| (c.to_vec(), &PRISM_FACES[..]));
        let cubes = mesh
            .hexahedra
            .iter()
            .map(|c| (c.to_vec(), &HEXAHEDRON_FACES[..]));
        tets.chain(pyramids).chain(prisms).chain(cubes).collect()
    }

    /// G1, G3, G4 and G5 of the guide: the faces of the cells are shared by
    /// two cells as the same polygon, or are faces of the surface, every
    /// one of which is there; no cell is turned inside out; and the cells
    /// fill what the surface encloses. Returns the volume.
    fn assert_sound(mesh: &VolumeMesh, surface: &TriMesh, enclosed: f64) {
        let at = |v: u32| mesh.points[v as usize];
        let mut faces: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        let mut volume = 0.0;
        for (corners, slots) in cells(mesh) {
            for slot in slots {
                let mut key: Vec<u32> = slot.iter().map(|&k| corners[k]).collect();
                key.sort_unstable();
                *faces.entry(key).or_default() += 1;
            }
            // Positive: every face, seen from a point inside, goes around
            // the other way; and the volume, from the faces as triangles.
            let n = corners.len() as f64;
            let middle = [0, 1, 2].map(|k| corners.iter().map(|&v| at(v)[k]).sum::<f64>() / n);
            for slot in slots {
                let [a, b, c] = [0, 1, 2].map(|k| at(corners[slot[k]]));
                assert_eq!(orient(a, b, c, middle), Ordering::Greater, "{corners:?}");
                for k in 1..slot.len() - 1 {
                    let [b, c] = [k, k + 1].map(|k| at(corners[slot[k]]));
                    volume += tet_volume(&[a, b, c, middle]);
                }
            }
        }
        let mut of_surface = 0;
        for triangle in &surface.triangles {
            let mut key = triangle.to_vec();
            key.sort_unstable();
            assert_eq!(
                faces.get(&key),
                Some(&1),
                "a triangle of the surface is no face"
            );
            of_surface += 1;
        }
        let once = faces.values().filter(|&&n| n == 1).count();
        assert_eq!(
            once, of_surface,
            "faces with one cell that are not of the surface"
        );
        assert!(faces.values().all(|&n| n <= 2));
        assert!(
            (volume - enclosed).abs() < 1e-9 * enclosed,
            "{volume} {enclosed}"
        );
        // G1: the points of the surface are the first points, unchanged.
        assert_eq!(&mesh.points[..surface.points.len()], &surface.points[..]);
    }

    /// The volume a closed surface encloses, counted with the sign of its
    /// triangles.
    fn enclosed(surface: &TriMesh) -> f64 {
        (surface.triangles.iter())
            .map(|t| {
                let [a, b, c] = t.map(|v| surface.points[v as usize]);
                tet_volume(&[a, b, c, [0.0; 3]])
            })
            .sum::<f64>()
            .abs()
    }

    /// A box from `low` to `high` whose faces are divided into squares of
    /// side `step`, each into two triangles going around outwards.
    fn tiled_box(low: Vec3, high: Vec3, step: f64) -> TriMesh {
        let n = [0, 1, 2].map(|k| ((high[k] - low[k]) / step).round() as i64);
        let mut number: BTreeMap<[i64; 3], u32> = BTreeMap::new();
        let mut surface = TriMesh {
            points: Vec::new(),
            triangles: Vec::new(),
        };
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for up in [false, true] {
                for a in 0..n[u] {
                    for b in 0..n[v] {
                        let corners = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(da, db)| {
                            let mut at = [0; 3];
                            at[axis] = if up { n[axis] } else { 0 };
                            at[u] = a + da;
                            at[v] = b + db;
                            *number.entry(at).or_insert_with(|| {
                                let p = [0, 1, 2].map(|k| low[k] + at[k] as f64 * step);
                                surface.points.push(p);
                                (surface.points.len() - 1) as u32
                            })
                        });
                        let [p, q, r, s] = corners;
                        // Seen from outside, u then v go around the upper
                        // face counterclockwise, and the lower one the
                        // other way.
                        if up {
                            surface.triangles.extend([[p, q, r], [p, r, s]]);
                        } else {
                            surface.triangles.extend([[p, r, q], [p, s, r]]);
                        }
                    }
                }
            }
        }
        surface
    }

    /// Whether two leaves have a point in common.
    fn touching(lattice: &Lattice, a: Key, b: Key) -> bool {
        let (low_a, side_a) = (lattice.low(a), lattice.side(a.0));
        let (low_b, side_b) = (lattice.low(b), lattice.side(b.0));
        (0..3).all(|k| low_a[k] <= low_b[k] + side_b && low_b[k] <= low_a[k] + side_a)
    }

    /// Whether two leaves count as beside each other for a way to join:
    /// with a point in common, or, for the patterns, an edge.
    fn beside(lattice: &Lattice, a: Key, b: Key, joining: Joining) -> bool {
        let (low_a, side_a) = (lattice.low(a), lattice.side(a.0));
        let (low_b, side_b) = (lattice.low(b), lattice.side(b.0));
        let along = (0..3)
            .filter(|&k| low_a[k] < low_b[k] + side_b && low_b[k] < low_a[k] + side_a)
            .count();
        touching(lattice, a, b) && (joining == Joining::FacePoints || along >= 1)
    }

    /// How many of the leaves of `kept` stay cubes when all the leaves of
    /// a tree are kept: those that have no point in common with a leaf one
    /// level finer (guide 2.5), or no edge (guide 2.2).
    fn staying_cubes(lattice: &Lattice, kept: &BTreeSet<Key>, joining: Joining) -> usize {
        let finer_beside = |leaf: Key| {
            (kept.iter())
                .any(|&other| other.0 == leaf.0 + 1 && beside(lattice, leaf, other, joining))
        };
        kept.iter().filter(|&&leaf| !finer_beside(leaf)).count()
    }

    /// G7, leaf by leaf: no two leaves beside each other are more than one
    /// level apart.
    fn balanced(tree: &Tree, lattice: &Lattice, joining: Joining) -> bool {
        let leaves = tree.leaves();
        (leaves.iter()).all(|&a| {
            (leaves.iter()).all(|&b| a.0.abs_diff(b.0) <= 1 || !beside(lattice, a, b, joining))
        })
    }

    /// The cells of a core as a volume mesh of their own.
    fn mesh_of(core: &GridCore) -> VolumeMesh {
        VolumeMesh {
            points: core.points.clone(),
            tets: Vec::new(),
            depth: Vec::new(),
            pyramids: Vec::new(),
            prisms: core.prisms.clone(),
            hexahedra: (core.hexahedra.iter().chain(&core.cubes))
                .copied()
                .collect(),
            layer_tets: core.tets.clone(),
            layer_pyramids: core.pyramids.clone(),
            core: Some(CoreCells {
                cubes: core.cubes.len(),
                hexahedra: core.hexahedra.len(),
                prisms: core.prisms.len(),
                joining: core.joining,
                tets: core.tets.len(),
                pyramids: core.pyramids.len(),
                origin: core.origin,
                unit: core.unit,
                far: core.far,
            }),
        }
    }

    /// G3, G4, G5 and G9 within a core: its cells fit together, are
    /// positive and fill what its outer surface encloses; that surface is
    /// closed and does not cut itself; the cubes are cells of the lattice,
    /// and the other cells have their angles within the bounds of the way
    /// the leaves are joined.
    fn assert_core_sound(core: &GridCore) {
        let mesh = mesh_of(core);
        let outer = TriMesh {
            points: core.points.clone(),
            triangles: core.surface.clone(),
        };
        assert_sound(&mesh, &outer, enclosed(&outer));
        let mut edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for t in &core.surface {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        assert!(edges.values().all(|&n| n == 2), "the outer surface is open");
        assert_eq!(crate::surface::self_intersections(&outer), 0);
        let measured = measure_core(&mesh).unwrap();
        assert!(measured.not_on_lattice.is_empty());
        assert!(measured.angles_outside.is_empty());
        let (least, most) = match core.joining {
            Joining::FacePoints => (45.0, 120.0),
            Joining::TransitionPatterns => (12.6, 157.8),
        };
        assert!(measured.min_angle_deg > least - 1e-9 && measured.max_angle_deg < most + 1e-9);
        if core.joining == Joining::FacePoints {
            assert!(core.prisms.is_empty() && core.hexahedra.is_empty());
        }
    }

    // Guide 5.5: a box with cubes of one level. No leaf joins two levels,
    // the kept leaves are all cubes (G2), and the rest fits them and the
    // surface (G1, G3 to G6).
    #[test]
    fn a_box_gets_cubes_of_one_level() {
        for joining in Joining::ALL {
            let surface = tiled_box([0.0; 3], [8.0; 3], 1.0);
            let options = VolumeOptions {
                max_size: Some(1.0),
                joining,
                ..VolumeOptions::default()
            };
            let mesh = fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                .unwrap();
            let core = mesh.core.unwrap();
            // Leaves of side 1 from 2 to 6 along each axis: those nearer the
            // faces are within the longest edge of a triangle of them.
            assert_eq!(core.cubes, 64);
            assert_eq!(core.tets, 0);
            assert_eq!(core.pyramids, 6 * 4 * 4);
            let sides: BTreeSet<u64> = (mesh.hexahedra.iter())
                .map(|c| (mesh.points[c[4] as usize][2] - mesh.points[c[0] as usize][2]).to_bits())
                .collect();
            assert_eq!(sides.len(), 1);
            assert_sound(&mesh, &surface, 512.0);
            let measured = measure_core(&mesh).unwrap();
            assert!(measured.not_on_lattice.is_empty() && measured.angles_outside.is_empty());
            assert_eq!(measured.cube_volume, 64.0);
        }
    }

    // Guide 5.5: the side of a leaf is the longest there is that is at most
    // the square root of two times the target size (step 1). Of the sides
    // a cube of side 5 can be divided into, 0.625 is 1.25 times a target
    // size of 0.5 and is kept; of those of a cube of side 6, 0.75 is 1.5
    // times it and is halved.
    #[test]
    fn a_side_is_at_most_the_square_root_of_two_times_the_target_size() {
        for joining in Joining::ALL {
            for (width, side) in [(5.0, 0.625), (6.0, 0.375)] {
                let surface = tiled_box([0.0; 3], [width; 3], 0.5);
                let options = VolumeOptions {
                    max_size: Some(0.5),
                    joining,
                    ..VolumeOptions::default()
                };
                let mesh =
                    fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                        .unwrap();
                let core = mesh.core.unwrap();
                assert!(core.cubes >= 64, "{}", core.cubes);
                for cube in &mesh.hexahedra[mesh.hexahedra.len() - core.cubes..] {
                    let p = cube.map(|v| mesh.points[v as usize]);
                    assert_eq!(p[4][2] - p[0][2], side);
                }
                assert_sound(&mesh, &surface, width * width * width);
            }
        }
    }

    // Guide 5.5: cubes in a ball. The kept leaves that join no two levels
    // are cubes (G2), and the rest fits them and the surface.
    #[test]
    fn a_ball_gets_a_core_of_cubes() {
        for joining in Joining::ALL {
            let surface = sphere_surface([0.3, -0.2, 0.1], 1.0, 3).unwrap();
            let options = VolumeOptions {
                joining,
                ..VolumeOptions::default()
            };
            let mesh = fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                .unwrap();
            let cubes = &mesh.hexahedra[mesh.hexahedra.len() - mesh.core.unwrap().cubes..];
            assert!(cubes.len() > 100, "{}", cubes.len());
            assert_sound(&mesh, &surface, enclosed(&surface));
            // Cubes: twelve edges of one length, along the axes.
            for cube in cubes {
                let p = cube.map(|v| mesh.points[v as usize]);
                let side = p[4][2] - p[0][2];
                assert!(side > 0.0);
                for (a, b) in [
                    (0, 1),
                    (1, 2),
                    (2, 3),
                    (3, 0),
                    (4, 5),
                    (5, 6),
                    (6, 7),
                    (7, 4),
                ] {
                    let d = [0, 1, 2].map(|k| (p[a][k] - p[b][k]).abs());
                    assert!(d[2] == 0.0 && (d[0] + d[1] - side).abs() < 1e-12 * side);
                    assert!(d[0] == 0.0 || d[1] == 0.0);
                }
            }
            // The same again (G12).
            let again =
                fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                    .unwrap();
            assert_eq!(mesh, again);
        }
    }

    // Guide 5.5: cubes of several sizes between a small ball and a large
    // one, with the leaves between two sizes divided.
    #[test]
    fn cubes_of_several_sizes_are_joined() {
        for joining in Joining::ALL {
            let outer = sphere_surface([0.0; 3], 2.0, 3).unwrap();
            let inner = sphere_surface([0.1, 0.0, -0.1], 0.35, 2).unwrap();
            let surface = together(&outer, &inner);
            let options = VolumeOptions {
                joining,
                ..VolumeOptions::default()
            };
            let core = grid_core(&surface, &options).unwrap();
            let sides: BTreeSet<u64> = (core.cubes.iter())
                .map(|c| (core.points[c[4] as usize][2] - core.points[c[0] as usize][2]).to_bits())
                .collect();
            assert!(sides.len() >= 2, "{} sizes of cubes", sides.len());
            assert!(core.pyramids.len() > core.outer_pyramids && !core.tets.is_empty());
            let mesh = fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                .unwrap();
            assert_sound(&mesh, &surface, enclosed(&outer) - enclosed(&inner));
        }
    }

    // Guide 5.5: a slender box with one target size. Outside the region
    // the leaves are divided for the balance alone (step 1): those of the
    // finest level all come from a cell that meets the surface. The mesh
    // is sound, and its cubes are no larger than the target size allows.
    #[test]
    fn leaves_outside_a_slender_box_are_not_divided_for_the_size() {
        let surface = tiled_box([0.0; 3], [8.0, 1.0, 1.0], 0.125);
        for joining in Joining::ALL {
            let options = VolumeOptions {
                max_size: Some(0.125),
                joining,
                ..VolumeOptions::default()
            };
            let (field, _) = target_sizes(&surface, &options);
            let rays = Rays::new(&surface);
            let tree = octree(&surface, &rays, &field, joining, None).unwrap();
            let meets = |key: Key| {
                (0..surface.triangles.len() as u32).any(|t| {
                    box_meets_triangle(tree.low(key), tree.high(key), &corners_of(&surface, t))
                })
            };
            let leaves = tree.leaves();
            let finest = leaves.iter().map(|leaf| leaf.0).max().unwrap();
            let mut outside = 0;
            for &leaf in leaves.iter().filter(|leaf| leaf.0 == finest) {
                if !in_region(&tree, leaf, &rays) && !meets(leaf) {
                    outside += 1;
                    assert!(meets((leaf.0 - 1, leaf.1 / 2, leaf.2 / 2, leaf.3 / 2)));
                }
            }
            assert!(outside > 0);
            // Far fewer leaves than the cube about the box has of that size.
            assert!(leaves.len() < (1 << (3 * finest)) / 20, "{}", leaves.len());
            assert!(too_coarse(&tree, joining).is_empty());

            let mesh = fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                .unwrap();
            assert!(mesh.core.unwrap().cubes > 100);
            assert_sound(&mesh, &surface, 8.0);
            for cube in &mesh.hexahedra[mesh.hexahedra.len() - mesh.core.unwrap().cubes..] {
                let p = cube.map(|v| mesh.points[v as usize]);
                assert!(p[4][2] - p[0][2] <= SIDE_OVER_TARGET * 0.125);
            }
        }
    }

    // Counting the rays through the triangles of a bin gives what counting
    // them through all the triangles does.
    #[test]
    fn rays_by_bins_count_as_rays_over_all_triangles() {
        let ball = sphere_surface([0.3, -0.2, 0.1], 1.0, 3).unwrap();
        let surface = together(&ball, &tiled_box([-0.4; 3], [0.5, 0.2, 0.3], 0.1));
        let rays = Rays::new(&surface);
        assert!(rays.bins.len() > 100);
        let mut random = Random(7);
        for _ in 0..2000 {
            let p = [0, 1, 2].map(|_| 3.0 * random.fraction() - 1.5);
            assert_eq!(rays.crossings(p), crossings(p, &surface), "{p:?}");
        }
        // Points level with points of the surface, and on the box of it.
        for &q in surface.points.iter().step_by(7) {
            for p in [[-2.0, q[1], q[2]], [q[0] + 1e-3, q[1], q[2] + 1e-3]] {
                assert_eq!(rays.crossings(p), crossings(p, &surface), "{p:?}");
            }
        }
    }

    // Guide 5.5: without room for a cube, the result is that of the fill
    // alone.
    #[test]
    fn without_room_for_cubes_the_fill_is_as_before() {
        let surface = sphere_surface([0.0; 3], 1.0, 1).unwrap();
        let options = VolumeOptions::default();
        assert!(grid_core(&surface, &options).unwrap().surface.is_empty());
        let with =
            fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true).unwrap();
        let plain =
            fill_with_quads_watched(&surface, &Quads::default(), &options, &mut |_| true).unwrap();
        assert_eq!(with, plain);
    }

    // Guide 5.5: every way the corners of a leaf can be marked gives cells
    // that are positive and fill the leaf, with dihedral angles from 45 to
    // 120 degrees (G9).
    #[test]
    fn every_way_the_corners_are_marked_gives_a_sound_leaf() {
        use crate::volume::quality::{pyramid_angles_deg, tet_dihedral_angles_deg};
        let at = |place: Place| place.map(|x| x as f64);
        let tip = [1.0; 3];
        let mut counts = BTreeSet::new();
        for n in 1..256u32 {
            let marks = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| n >> k & 1 == 1);
            let pieces = joining_pieces(marks);
            counts.insert(pieces.len());
            let (mut volume, mut least, mut most) = (0.0, f64::INFINITY, 0.0f64);
            for piece in &pieces {
                let mut base: Vec<Vec3> = piece.iter().map(|&place| at(place)).collect();
                if orient(base[0], base[1], base[2], tip) != Ordering::Greater {
                    base.reverse();
                }
                let angles: Vec<f64> = match base[..] {
                    [a, b, c] => {
                        volume += tet_volume(&[a, b, c, tip]);
                        tet_dihedral_angles_deg(&[a, b, c, tip]).to_vec()
                    }
                    [a, b, c, d] => {
                        assert_eq!(orient(a, c, d, tip), Ordering::Greater);
                        volume += tet_volume(&[a, b, c, tip]) + tet_volume(&[a, c, d, tip]);
                        pyramid_angles_deg(&[a, b, c, d, tip]).to_vec()
                    }
                    _ => panic!("a piece of {} corners", base.len()),
                };
                for angle in angles {
                    least = least.min(angle);
                    most = most.max(angle);
                }
            }
            assert!((volume - 8.0).abs() < 1e-12, "{marks:?}: {volume}");
            assert!(
                least > 45.0 - 1e-9 && most < 120.0 + 1e-9,
                "{marks:?}: {least} {most}"
            );
        }
        assert_eq!((counts.first(), counts.last()), (Some(&18), Some(&30)));
        // One corner: three faces with one mark. A face: one face with
        // four marks, four with two (guide 2.5, the table).
        let kinds = |marks: [bool; 8]| {
            let pieces = joining_pieces(marks);
            let pyramids = pieces.iter().filter(|p| p.len() == 4).count();
            (pyramids, pieces.len() - pyramids)
        };
        let corner = [true, false, false, false, false, false, false, false];
        assert_eq!(kinds(corner), (6, 12));
        let edge = [true, true, false, false, false, false, false, false];
        assert_eq!(kinds(edge), (8, 14));
        let face = [true, true, true, true, false, false, false, false];
        assert_eq!(kinds(face), (13, 12));
    }

    /// A tree of 4 by 4 by 4 leaves on the cube from 0 to 4, with its
    /// lattice.
    fn four_cubed() -> (Tree, Lattice) {
        let mut tree = Tree {
            origin: [0.0; 3],
            side: 4.0,
            roots: [1; 3],
            bounded: false,
            far: None,
            nodes: QuickMap::from_iter([((0, 0, 0, 0), true)]),
        };
        tree.divide((0, 0, 0, 0));
        for child in Tree::children((0, 0, 0, 0)) {
            tree.divide(child);
        }
        let lattice = Lattice {
            origin: [0.0; 3],
            unit: 0.5,
            far: None,
            finest: 2,
            roots: [1; 3],
        };
        (tree, lattice)
    }

    fn leaves(of: impl Fn(u32, u32, u32) -> bool) -> BTreeSet<Key> {
        let mut kept = BTreeSet::new();
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    if of(i, j, k) {
                        kept.insert((2, i, j, k));
                    }
                }
            }
        }
        kept
    }

    // Guide 3.2 and 5.5: the pyramids on the outer squares have their tips
    // in the middles of the cells in front, and share them: a hole of one
    // leaf is filled by six pyramids alone.
    #[test]
    fn pyramids_share_their_tips_in_the_cell_in_front() {
        for joining in Joining::ALL {
            let (tree, lattice) = four_cubed();
            let hole = |i, j, k| i < 3 && j < 3 && k < 3 && (i, j, k) != (1, 1, 1);
            let core = core_of(&tree, &lattice, leaves(hole), joining).unwrap();
            assert_eq!(core.cubes.len(), 26);
            assert!(core.tets.is_empty());
            assert_eq!(core.outer_pyramids, core.pyramids.len());
            let middle = [1.5; 3];
            let in_hole = (core.pyramids.iter())
                .filter(|p| core.points[p[4] as usize] == middle)
                .count();
            assert_eq!(in_hole, 6);
            // What is left open is the outside of the block: six faces of nine
            // squares, four triangles each, less the sides that pyramids
            // share along the edges where the faces of the block meet... none:
            // the block is convex.
            assert_eq!(core.surface.len(), 6 * 9 * 4);
            // A block with a corner cut out: the three squares in the corner
            // have one cell in front, and their pyramids one tip.
            let notch = |i, j, k| i < 2 && j < 2 && k < 2 && (i, j, k) != (1, 1, 1);
            let core = core_of(&tree, &lattice, leaves(notch), joining).unwrap();
            assert_eq!(core.cubes.len(), 7);
            let in_notch = (core.pyramids.iter())
                .filter(|p| core.points[p[4] as usize] == middle)
                .count();
            assert_eq!(in_notch, 3);
        }
    }

    // Guide 5.2 step 5, 4: leaves that would leave the outer faces no
    // closed manifold, or pyramids that touch at their tips alone, are
    // taken out.
    #[test]
    fn leaves_that_do_not_fit_are_taken_out() {
        for joining in Joining::ALL {
            let (tree, lattice) = four_cubed();
            let cubes = |kept: BTreeSet<Key>| {
                let core = core_of(&tree, &lattice, kept, joining).unwrap();
                core.cubes.len()
            };
            // Two slabs a leaf apart: every cell between them has two squares
            // only, across from each other.
            assert_eq!(cubes(leaves(|i, _, _| i == 0 || i == 2)), 0);
            // Two leaves apart, they stay.
            assert_eq!(cubes(leaves(|i, _, _| i == 0 || i == 3)), 32);
            // Leaves that touch along an edge only, or at a corner only.
            assert_eq!(
                cubes(leaves(
                    |i, j, k| k == 0 && [(0, 0), (1, 1)].contains(&(i, j))
                )),
                0
            );
            assert_eq!(
                cubes(leaves(|i, j, k| [(0, 0, 0), (1, 1, 1)].contains(&(i, j, k)))),
                0
            );
            // With a third that joins them across faces, they stay.
            let joined = |i, j, k| k == 0 && [(0, 0), (1, 1), (1, 0)].contains(&(i, j));
            assert_eq!(cubes(leaves(joined)), 3);
        }
    }

    // Guide 5.2 step 5, 2: a coarse leaf with a fine leaf's room free in
    // front of it and fine leaves behind that: the fine leaves in the cell
    // in front are taken out.
    #[test]
    fn the_cell_in_front_of_a_square_holds_no_leaf() {
        for joining in Joining::ALL {
            let mut tree = Tree {
                origin: [0.0; 3],
                side: 4.0,
                roots: [1; 3],
                bounded: false,
                far: None,
                nodes: QuickMap::from_iter([((0, 0, 0, 0), true)]),
            };
            tree.divide((0, 0, 0, 0));
            tree.divide((1, 1, 0, 0));
            let lattice = Lattice {
                origin: [0.0; 3],
                unit: 0.5,
                far: None,
                finest: 2,
                roots: [1; 3],
            };
            let coarse = (1, 0, 0, 0);
            let mut kept = BTreeSet::from([coarse]);
            for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                kept.insert((2, 3, j, k));
            }
            let core = core_of(&tree, &lattice, kept, joining).unwrap();
            assert_eq!(core.cubes.len(), 1);
            let side = core.points[core.cubes[0][4] as usize][2]
                - core.points[core.cubes[0][0] as usize][2];
            assert_eq!(side, 2.0);
            // With the fine leaves next to it kept as well, the coarse leaf
            // joins them: it is divided, and the fine ones stay.
            let mut kept = BTreeSet::from([coarse]);
            kept.extend(Tree::children((1, 1, 0, 0)));
            let core = core_of(&tree, &lattice, kept, joining).unwrap();
            assert_eq!(core.cubes.len(), 8);
            let (pyramids, tets) = match joining {
                Joining::FacePoints => (13, 12),
                Joining::TransitionPatterns => (5, 4),
            };
            assert_eq!(core.tets.len(), tets);
            assert_eq!(core.pyramids.len() - core.outer_pyramids, pyramids);
        }
    }

    // Guide 2.5: the pieces of a face follow the marks of its corners, and
    // are the same seen from the other side.
    #[test]
    fn a_face_is_divided_by_the_marks_of_its_corners() {
        let count = |marks: [bool; 4]| {
            let pieces = face_pieces(marks);
            let quads = pieces.iter().filter(|p| p.len() == 4).count();
            (quads, pieces.len() - quads)
        };
        assert_eq!(count([false; 4]), (1, 0));
        assert_eq!(count([true; 4]), (4, 0));
        assert_eq!(count([true, false, true, false]), (4, 0));
        assert_eq!(count([true, true, true, false]), (4, 0));
        let sorted = |mut pieces: Vec<Vec<[i64; 2]>>| {
            for piece in &mut pieces {
                piece.sort_unstable();
            }
            pieces.sort_unstable();
            pieces
        };
        for at in 0..4 {
            let mut one = [false; 4];
            one[at] = true;
            assert_eq!(count(one), (1, 4));
            let mut two = one;
            two[(at + 1) % 4] = true;
            assert_eq!(count(two), (2, 3));
            for marks in [one, two] {
                // The quarter squares are at the marked corners.
                let corners = [[0, 0], [2, 0], [2, 2], [0, 2]];
                for piece in face_pieces(marks).iter().filter(|p| p.len() == 4) {
                    assert!((0..4).any(|k| marks[k] && piece.contains(&corners[k])));
                }
                // Mirrored (i and j exchanged), with the marks mirrored.
                let mirrored = [marks[0], marks[3], marks[2], marks[1]];
                let swap = |p: Vec<[i64; 2]>| p.into_iter().map(|[i, j]| [j, i]).collect();
                let other: Vec<Vec<[i64; 2]>> =
                    face_pieces(mirrored).into_iter().map(swap).collect();
                assert_eq!(sorted(face_pieces(marks)), sorted(other));
            }
        }
    }

    /// The cells of all the leaves of a tree, which must all be kept, and
    /// the checks that hold for any core: nothing is taken out, the core
    /// is sound, and the leaves that touch a finer one are the ones that
    /// are divided.
    fn core_of_all(tree: &Tree, joining: Joining) -> (GridCore, Lattice) {
        let lattice = lattice_of(tree);
        assert!(balanced(tree, &lattice, joining));
        let all: BTreeSet<Key> = tree.leaves().into_iter().collect();
        let (core, kept) = core_with_kept(tree, &lattice, all.clone(), joining, &[]).unwrap();
        assert_eq!(kept, all, "leaves were taken out");
        assert_core_sound(&core);
        assert_eq!(core.cubes.len(), staying_cubes(&lattice, &all, joining));
        (core, lattice)
    }

    /// Whether a cube of the core has its lowest corner at a position.
    fn cube_at(core: &GridCore, low: Vec3) -> bool {
        (core.cubes.iter()).any(|c| core.points[c[0] as usize] == low)
    }

    // Guide 5.5: a flat change of level. The leaves on the coarse side
    // each become 13 pyramids and 12 tetrahedra, or 5 and 4 by their
    // pattern (G3).
    #[test]
    fn a_flat_change_of_level_is_joined() {
        for joining in Joining::ALL {
            let (mut tree, _) = four_cubed();
            for leaf in tree.leaves() {
                if leaf.1 < 2 {
                    tree.divide(leaf);
                }
            }
            let (core, _) = core_of_all(&tree, joining);
            assert_eq!(core.cubes.len(), 2 * 4 * 4 * 8 + 4 * 4);
            let (pyramids, tets) = match joining {
                Joining::FacePoints => (13, 12),
                Joining::TransitionPatterns => (5, 4),
            };
            assert_eq!(core.pyramids.len() - core.outer_pyramids, 16 * pyramids);
            assert_eq!(core.tets.len(), 16 * tets);
        }
    }

    // Guide 5.5: a fine part with edges and corners that stand out and
    // that go in: two by two by two leaves, less one in a corner. The
    // coarse leaves that have only an edge or only a corner in common with
    // it are divided too; with the patterns, those with a corner alone
    // stay cubes (G3).
    #[test]
    fn a_fine_part_with_edges_and_corners_is_joined() {
        for joining in Joining::ALL {
            let (mut tree, _) = four_cubed();
            for i in 1..3 {
                for j in 1..3 {
                    for k in 1..3 {
                        if (i, j, k) != (2, 2, 2) {
                            tree.divide((2, i, j, k));
                        }
                    }
                }
            }
            let (core, _) = core_of_all(&tree, joining);
            // A corner only, an edge only, and the leaf in the corner that
            // the fine part goes around.
            assert_eq!(
                cube_at(&core, [0.0; 3]),
                joining == Joining::TransitionPatterns
            );
            for low in [[0.0, 0.0, 1.0], [2.0, 2.0, 2.0]] {
                assert!(!cube_at(&core, low), "{low:?}");
            }
            assert!(cube_at(&core, [3.0, 3.0, 3.0]));
        }
    }

    // Guide 5.5: two fine parts of the same level with one coarse leaf
    // between them. A face of a coarse leaf has corners marked by both, or
    // the middles of two of its edges hanging, across from each other
    // (G3).
    #[test]
    fn fine_parts_a_leaf_apart_are_joined() {
        for joining in Joining::ALL {
            let (mut tree, _) = four_cubed();
            for k in 1..3 {
                tree.divide((2, 0, 1, k));
                tree.divide((2, 2, 1, k));
            }
            let (core, _) = core_of_all(&tree, joining);
            // Between them, and beside the one between, with one face
            // marked at x = 1 and at x = 2.
            assert!(!cube_at(&core, [1.0, 1.0, 1.0]));
            assert!(!cube_at(&core, [1.0, 0.0, 1.0]));
            assert!(cube_at(&core, [1.0, 3.0, 1.0]));
        }
        // The fine parts on the outer faces of the core, all the height.
        let (mut tree, _) = four_cubed();
        for k in 0..4 {
            tree.divide((2, 0, 0, k));
            tree.divide((2, 2, 0, k));
        }
        let (core, _) = core_of_all(&tree, Joining::FacePoints);
        assert!(!cube_at(&core, [1.0, 0.0, 0.0]));
        assert!(!cube_at(&core, [1.0, 1.0, 0.0]));
        assert!(cube_at(&core, [1.0, 2.0, 0.0]));
        // By the patterns, the leaves between them have rectangles on the
        // outer faces and are taken out, and then those behind them, whose
        // faces towards them are rectangles too (guide 5.2 step 5, 5). The
        // fine leaves all stay cubes.
        let lattice = lattice_of(&tree);
        let all: BTreeSet<Key> = tree.leaves().into_iter().collect();
        let (core, left) = core_with_kept(
            &tree,
            &lattice,
            all.clone(),
            Joining::TransitionPatterns,
            &[],
        )
        .unwrap();
        let out: BTreeSet<Key> = all.difference(&left).copied().collect();
        let between: BTreeSet<Key> = (0..4).flat_map(|k| [(2, 1, 0, k), (2, 1, 1, k)]).collect();
        assert_eq!(out, between);
        assert_core_sound(&core);
        let fine = left.iter().filter(|leaf| leaf.0 == 3).count();
        assert_eq!(fine, 64);
        assert!(core.cubes.len() >= fine);
    }

    // Guide 5.5: three levels and more, nested, balanced as the way to
    // join needs (G7): somewhere a leaf has a finer leaf on one
    // side and a coarser one on the other, so that a single leaf stands
    // between two changes of level (G3).
    #[test]
    fn levels_nest() {
        for joining in Joining::ALL {
            let mut tree = Tree {
                origin: [0.0; 3],
                side: 8.0,
                roots: [1; 3],
                bounded: false,
                far: None,
                nodes: QuickMap::from_iter([((0, 0, 0, 0), true)]),
            };
            for level in 0..4 {
                tree.divide((level, 0, 0, 0));
            }
            balance(&mut tree, joining);
            assert!(too_coarse(&tree, joining).is_empty());
            let (core, lattice) = core_of_all(&tree, joining);
            let leaves = tree.leaves();
            let between = leaves.iter().any(|&leaf| {
                let beside = |level: u8| {
                    (leaves.iter())
                        .any(|&other| other.0 == level && touching(&lattice, leaf, other))
                };
                leaf.0 > 0 && beside(leaf.0 + 1) && beside(leaf.0 - 1)
            });
            assert!(between);
            let levels: BTreeSet<u8> = leaves.iter().map(|leaf| leaf.0).collect();
            assert!(levels.len() >= 4, "{levels:?}");
            assert!(!core.cubes.is_empty());
        }
    }

    // Guide 5.5: a change of level that comes out on the outer faces of
    // the core, also along an edge where they make 90 degrees on the side
    // of the gap. The squares on both sides of the edge are of one size
    // and share the tips of their pyramids, and the rest between the core
    // and a box about it fits (G1, G3 to G5).
    #[test]
    fn a_change_of_level_on_the_outer_faces_fits() {
        for joining in Joining::ALL {
            let (mut tree, _) = four_cubed();
            for leaf in tree.leaves() {
                if leaf.3 < 2 {
                    tree.divide(leaf);
                }
            }
            let lattice = lattice_of(&tree);
            // An L across x and y, all the height: its edge at x = y = 2 has
            // 90 degrees on the side of the gap.
            let two = 2 * lattice.side(2);
            let kept: BTreeSet<Key> = (tree.leaves().into_iter())
                .filter(|&leaf| {
                    let low = lattice.low(leaf);
                    !(low[0] >= two && low[1] >= two)
                })
                .collect();
            let (core, left) = core_with_kept(&tree, &lattice, kept.clone(), joining, &[]).unwrap();
            assert_eq!(left, kept);
            assert_core_sound(&core);
            // Triangles of leaves between two levels are outer faces.
            let outer_pyramids = &core.pyramids[core.pyramids.len() - core.outer_pyramids..];
            let tips: BTreeSet<u32> = outer_pyramids.iter().map(|p| p[4]).collect();
            assert!((core.surface.iter()).any(|t| t.iter().all(|v| !tips.contains(v))));
            // Along the edge, the tips are in the cells at the edge, one for
            // two squares, at both sizes.
            let mut at_edge: BTreeMap<u32, usize> = BTreeMap::new();
            for pyramid in outer_pyramids {
                let tip = core.points[pyramid[4] as usize];
                if tip[0] > 2.0 && tip[0] - 2.0 == tip[1] - 2.0 {
                    *at_edge.entry(pyramid[4]).or_default() += 1;
                }
            }
            assert!(at_edge.values().all(|&n| n == 2), "{at_edge:?}");
            let sizes: BTreeSet<u64> = (at_edge.keys())
                .map(|&v| (core.points[v as usize][0] - 2.0).to_bits())
                .collect();
            assert_eq!(sizes.len(), 2);
            let surface = tiled_box([-3.0; 3], [7.0; 3], 1.0);
            let options = VolumeOptions {
                joining,
                ..VolumeOptions::default()
            };
            let mesh =
                fill_around(&surface, &Quads::default(), &core, &options, &mut |_| true).unwrap();
            assert_sound(&mesh, &surface, 1000.0);
        }
    }

    // Guide 5.5: a groove one leaf wide with three faces about it. The
    // three squares about each cell of the groove share the tip of their
    // pyramids, and their sides.
    #[test]
    fn a_groove_is_filled_by_pyramids() {
        for joining in Joining::ALL {
            let (tree, lattice) = four_cubed();
            let groove = |i, j, k| i < 3 && j < 3 && k < 3 && (i, j) != (1, 2);
            let kept = leaves(groove);
            let (core, left) = core_with_kept(&tree, &lattice, kept.clone(), joining, &[]).unwrap();
            assert_eq!(left, kept);
            assert_core_sound(&core);
            for k in 0..3 {
                let middle = [1.5, 2.5, k as f64 + 0.5];
                let tips = (core.pyramids.iter())
                    .filter(|p| core.points[p[4] as usize] == middle)
                    .count();
                assert_eq!(tips, 3);
            }
        }
    }

    // Guide 5.5, for the patterns: of the four fine leaves across a face
    // of a coarse leaf, some are kept. The middles of all four edges of
    // the face hang then (step 4, 2): the face is four quarter squares,
    // which the fine leaves that are kept fit (G3), and the coarse leaf is
    // divided as one with the whole face fine.
    #[test]
    fn a_face_with_some_of_its_fine_leaves_is_divided_in_quarters() {
        let mut tree = Tree {
            origin: [0.0; 3],
            side: 4.0,
            roots: [1; 3],
            bounded: false,
            far: None,
            nodes: QuickMap::from_iter([((0, 0, 0, 0), true)]),
        };
        tree.divide((0, 0, 0, 0));
        tree.divide((1, 1, 0, 0));
        let lattice = lattice_of(&tree);
        let coarse = (1, 0, 0, 0);
        let across = [(2, 2, 0, 0), (2, 2, 1, 0), (2, 2, 1, 1), (2, 2, 0, 1)];
        for fine in 1..=4 {
            let mut kept = BTreeSet::from([coarse]);
            kept.extend(&across[..fine]);
            let (core, left) = core_with_kept(
                &tree,
                &lattice,
                kept.clone(),
                Joining::TransitionPatterns,
                &[],
            )
            .unwrap();
            assert_eq!(left, kept, "{fine} fine leaves");
            assert_core_sound(&core);
            assert_eq!(core.cubes.len(), fine);
            assert_eq!(core.tets.len(), 4);
            assert_eq!(core.pyramids.len() - core.outer_pyramids, 5);
            // The quarters without a fine leaf have a pyramid each.
            let on_face = (core.pyramids[core.pyramids.len() - core.outer_pyramids..].iter())
                .filter(|p| p[..4].iter().all(|&v| core.points[v as usize][0] == 2.0))
                .count();
            assert_eq!(on_face, 4 - fine);
        }
    }

    // Guide 5.5, for the patterns: an outer face with the middles of two
    // edges across from each other hanging is two rectangles, which have
    // no cell in front of them. The leaf is taken out (step 5, 5), and no
    // cube is lost by it.
    #[test]
    fn a_leaf_with_an_outer_face_that_is_no_square_is_taken_out() {
        let (mut tree, _) = four_cubed();
        tree.divide((2, 0, 1, 0));
        tree.divide((2, 2, 1, 0));
        let lattice = lattice_of(&tree);
        // A leaf with fine leaves along two edges of its face towards y,
        // across from each other, and no leaf across that face. The
        // leaves beside it join it to the fine ones across faces.
        let between = (2, 1, 0, 0);
        let mut kept = BTreeSet::from([between, (2, 0, 0, 0), (2, 2, 0, 0)]);
        kept.extend(Tree::children((2, 0, 1, 0)));
        kept.extend(Tree::children((2, 2, 1, 0)));
        let (core, left) = core_with_kept(
            &tree,
            &lattice,
            kept.clone(),
            Joining::TransitionPatterns,
            &[],
        )
        .unwrap();
        let mut without = kept.clone();
        without.remove(&between);
        assert_eq!(left, without);
        assert_core_sound(&core);
        assert_eq!(core.cubes.len(), 16);
        // With points on the faces, the face is quarter squares and
        // triangles, and the leaf stays.
        let (core, left) =
            core_with_kept(&tree, &lattice, kept.clone(), Joining::FacePoints, &[]).unwrap();
        assert_eq!(left, kept);
        assert_core_sound(&core);
    }

    /// G1, G3 to G5 and G13 in an outer box: the faces of the cells are
    /// shared by two cells, or are faces of the surface, or lie on the box
    /// and cover it; no cell is turned inside out; and the cells fill the
    /// box less what the surface encloses.
    fn assert_fills_box(mesh: &VolumeMesh, surface: &TriMesh, outer: &OuterBox) {
        assert_reaches_box(mesh, surface, surface, outer);
    }

    /// As [`assert_fills_box`], for a surface that reaches the box and is
    /// open there: `closed` is the surface with the faces that close it.
    fn assert_reaches_box(
        mesh: &VolumeMesh,
        surface: &TriMesh,
        closed: &TriMesh,
        outer: &OuterBox,
    ) {
        let at = |v: u32| mesh.points[v as usize];
        let far = outer.far();
        let mut faces: BTreeMap<Vec<u32>, Vec<Vec<u32>>> = BTreeMap::new();
        let mut volume = 0.0;
        for (corners, slots) in cells(mesh) {
            let n = corners.len() as f64;
            let middle = [0, 1, 2].map(|k| corners.iter().map(|&v| at(v)[k]).sum::<f64>() / n);
            for slot in slots {
                let face: Vec<u32> = slot.iter().map(|&k| corners[k]).collect();
                let mut key = face.clone();
                key.sort_unstable();
                faces.entry(key).or_default().push(face);
                let [a, b, c] = [0, 1, 2].map(|k| at(corners[slot[k]]));
                assert_eq!(orient(a, b, c, middle), Ordering::Greater, "{corners:?}");
                for k in 1..slot.len() - 1 {
                    let [b, c] = [k, k + 1].map(|k| at(corners[slot[k]]));
                    volume += tet_volume(&[a, b, c, middle]);
                }
            }
        }
        let of_surface: BTreeSet<Vec<u32>> = (surface.triangles.iter())
            .map(|t| {
                let mut key = t.to_vec();
                key.sort_unstable();
                key
            })
            .collect();
        let mut covered = 0.0;
        let mut met = 0;
        for (key, of) in &faces {
            assert!(of.len() <= 2, "a face has {} cells", of.len());
            if of.len() == 2 {
                continue;
            }
            if of_surface.contains(key) {
                met += 1;
                continue;
            }
            let on_box = (0..3).any(|k| {
                key.iter().all(|&v| at(v)[k] == outer.min[k])
                    || key.iter().all(|&v| at(v)[k] == far[k])
            });
            assert!(
                on_box,
                "a face with one cell is neither of the surface nor on the box"
            );
            let face = &of[0];
            for k in 1..face.len() - 1 {
                let [a, b, c] = [0, k, k + 1].map(|k| at(face[k]));
                let (u, v) = (
                    [0, 1, 2].map(|k| b[k] - a[k]),
                    [0, 1, 2].map(|k| c[k] - a[k]),
                );
                let cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                covered += 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
            }
        }
        assert_eq!(
            met,
            surface.triangles.len(),
            "triangles of the surface that are no face"
        );
        let side = [0, 1, 2].map(|k| far[k] - outer.min[k]);
        // The faces that close the surface lie on the box and are no part
        // of the boundary.
        let closing: f64 = closed.triangles[surface.triangles.len()..]
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| closed.points[v as usize]);
                let (u, v) = (
                    [0, 1, 2].map(|k| b[k] - a[k]),
                    [0, 1, 2].map(|k| c[k] - a[k]),
                );
                let cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt()
            })
            .sum();
        let whole = 2.0 * (side[0] * side[1] + side[1] * side[2] + side[2] * side[0]) - closing;
        assert!(
            (covered - whole).abs() < 1e-9 * whole,
            "{covered} of {whole}"
        );
        let filled = side[0] * side[1] * side[2] - enclosed(closed);
        assert!((volume - filled).abs() < 1e-9 * filled, "{volume} {filled}");
    }

    // Guide 5.5: an outer box with no surface in it is filled by its
    // largest cubes alone, with nothing between them and the box (G2,
    // G13). Its far corner is where a whole number of them ends.
    #[test]
    fn an_outer_box_without_a_surface_is_all_cubes() {
        let outer = OuterBox {
            min: [1.0, -2.0, 0.5],
            max: [5.1, 0.0, 2.4],
            size: 1.0,
        };
        assert_eq!(outer.cells(), [4, 2, 2]);
        assert_eq!(outer.far(), [5.0, 0.0, 2.5]);
        let empty = TriMesh {
            points: Vec::new(),
            triangles: Vec::new(),
        };
        for joining in Joining::ALL {
            let options = VolumeOptions {
                cubes: true,
                joining,
                outer_box: Some(outer),
                ..VolumeOptions::default()
            };
            let mesh =
                fill_with_grid_watched(&empty, &Quads::default(), &options, &mut |_| true).unwrap();
            let core = mesh.core.unwrap();
            assert_eq!((core.cubes, mesh.hexahedra.len()), (16, 16));
            assert!(mesh.tets.is_empty() && mesh.layer_tets.is_empty());
            assert!(mesh.pyramids.is_empty() && mesh.layer_pyramids.is_empty());
            assert_eq!(mesh.points.len(), 5 * 3 * 3);
            assert_fills_box(&mesh, &empty, &outer);
            let measured = measure_core(&mesh).unwrap();
            assert!(measured.not_on_lattice.is_empty());
        }
    }

    // Guide 5.5: an outer box about a ball. Every leaf with a face on the
    // box is kept, the box has no pyramids on it, and the gap about the
    // ball alone is filled with tetrahedra (G1, G3 to G6, G13).
    #[test]
    fn cubes_reach_an_outer_box_about_a_ball() {
        let surface = sphere_surface([0.1, 0.0, -0.1], 0.5, 3).unwrap();
        let outer = OuterBox {
            min: [-2.0; 3],
            max: [2.0; 3],
            size: 0.5,
        };
        for joining in Joining::ALL {
            let options = VolumeOptions {
                cubes: true,
                joining,
                outer_box: Some(outer),
                ..VolumeOptions::default()
            };
            let core = grid_core(&surface, &options).unwrap();
            // Faces on the box, and the wall of the hollow about the ball.
            assert!(core.outer_faces.len() >= 6 * 8 * 8);
            assert!(!core.surface.is_empty());
            let mesh = fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                .unwrap();
            assert!(!mesh.tets.is_empty());
            assert_fills_box(&mesh, &surface, &outer);
            // The same again (G12).
            let again =
                fill_with_grid_watched(&surface, &Quads::default(), &options, &mut |_| true)
                    .unwrap();
            assert_eq!(mesh, again);
        }
    }

    // Guide 5.5: a change of level that comes out on the outer box. The
    // faces of the leaves that join the two sizes are part of the
    // boundary as they are, triangles among them, and no leaf is taken
    // out for a face on the box that is no square (G3, G13).
    #[test]
    fn a_change_of_level_on_an_outer_box_is_part_of_the_boundary() {
        let outer = OuterBox {
            min: [0.0; 3],
            max: [4.0; 3],
            size: 1.0,
        };
        let empty = TriMesh {
            points: Vec::new(),
            triangles: Vec::new(),
        };
        // Finer in a corner of the box and along an edge of it.
        let finer = |min: Vec3, max: Vec3| crate::region::SizeRegion {
            shape: crate::region::RegionShape::Box { min, max },
            size: 0.5,
        };
        for joining in Joining::ALL {
            let options = VolumeOptions {
                cubes: true,
                joining,
                outer_box: Some(outer),
                regions: vec![
                    finer([0.0; 3], [1.0; 3]),
                    finer([3.0, 0.0, 2.0], [4.0, 4.0, 3.0]),
                ],
                ..VolumeOptions::default()
            };
            let core = grid_core(&empty, &options).unwrap();
            assert!(core.surface.is_empty());
            assert!(core.outer_faces.iter().any(|face| face.len() == 3));
            assert!(core.cubes.len() > 8 && !core.tets.is_empty());
            let mesh =
                fill_with_grid_watched(&empty, &Quads::default(), &options, &mut |_| true).unwrap();
            assert_fills_box(&mesh, &empty, &outer);
        }
    }

    // Guide 5.5: a surface too close to the outer box. The cubes cannot
    // reach the box there, and it is told where.
    #[test]
    fn a_surface_too_close_to_the_outer_box_is_refused() {
        let surface = sphere_surface([0.0; 3], 0.5, 3).unwrap();
        let options = VolumeOptions {
            cubes: true,
            outer_box: Some(OuterBox {
                min: [-0.6; 3],
                max: [0.6; 3],
                size: 0.15,
            }),
            ..VolumeOptions::default()
        };
        let refused = grid_core(&surface, &options).unwrap_err().to_string();
        assert!(refused.contains("do not reach the outer box"), "{refused}");
    }

    /// Numbers that repeat for a seed.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = (self.0)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// From 0 to 1.
        fn fraction(&mut self) -> f64 {
            self.next() as f64 / (1u64 << 31) as f64
        }
    }

    /// A tree on the unit cube: the cells of the level `first`, some
    /// divided at random down to level 5, then balanced.
    fn random_tree(random: &mut Random, first: u8, joining: Joining) -> Tree {
        let mut tree = Tree {
            origin: [0.0; 3],
            side: 1.0,
            roots: [1; 3],
            bounded: false,
            far: None,
            nodes: QuickMap::from_iter([((0, 0, 0, 0), true)]),
        };
        for _ in 0..first {
            for leaf in tree.leaves() {
                tree.divide(leaf);
            }
        }
        for _ in 0..30 {
            let open: Vec<Key> = (tree.leaves().into_iter())
                .filter(|leaf| leaf.0 < 5)
                .collect();
            tree.divide(open[random.below(open.len())]);
        }
        balance(&mut tree, joining);
        tree
    }

    // Guide 5.5: random trees and random boundaries, the leaves taken out
    // by step 3. No outer square has a kept leaf in the cell in front of
    // it, and no cell in front has two squares alone, across from each
    // other: step 5 has nothing of these to take out.
    #[test]
    fn leaves_kept_by_the_boundary_leave_room_for_pyramids() {
        for joining in Joining::ALL {
            let mut random = Random(7);
            let mut mixed = 0;
            for seed in 0..12 {
                let tree = random_tree(&mut random, 3, joining);
                let center = [0, 1, 2].map(|_| 0.45 + 0.1 * random.fraction());
                let radius = 0.3 + 0.12 * random.fraction();
                let surface = sphere_surface(center, radius, 3).unwrap();
                let lattice = lattice_of(&tree);
                let kept = kept_leaves(&tree, &surface, &Rays::new(&surface));
                let levels: BTreeSet<u8> = kept.iter().map(|leaf| leaf.0).collect();
                if levels.len() > 1 {
                    mixed += 1;
                }
                let cells = cells_of(&lattice, &kept, joining).unwrap();
                let (outer, _) = cells.outer();
                let mut fronts: BTreeMap<(Place, i64), Vec<usize>> = BTreeMap::new();
                for (cell, corners) in outer.iter().filter(|(_, corners)| cells.square(corners)) {
                    let (axis, front, side) = front_cell(&cells, *cell, corners);
                    fronts.entry((front, side)).or_default().push(axis);
                    for &leaf in &kept {
                        let (low, s) = (lattice.low(leaf), lattice.side(leaf.0));
                        let inside =
                            (0..3).all(|k| low[k] < front[k] + side && front[k] < low[k] + s);
                        assert!(!inside, "seed {seed}: a kept leaf in front of a square");
                    }
                }
                for axes in fronts.values() {
                    assert!(
                        !(axes.len() == 2 && axes[0] == axes[1]),
                        "seed {seed}: a cell between two squares alone"
                    );
                }
            }
            // Most of the trees keep leaves of more than one level.
            assert!(mixed > 6, "{mixed}");
        }
    }

    // Guide 5.5: random trees, their leaves kept at random. The pyramids
    // on the outer squares do not overlap and touch the kept leaves at
    // their bases alone: each lies in the cell in front of its square,
    // which holds no kept leaf.
    #[test]
    fn pyramids_on_leaves_kept_at_random_fit() {
        for joining in Joining::ALL {
            let mut random = Random(11);
            let mut checked = 0;
            for _ in 0..12 {
                let tree = random_tree(&mut random, 2, joining);
                let lattice = lattice_of(&tree);
                let kept: BTreeSet<Key> = (tree.leaves().into_iter())
                    .filter(|_| random.below(10) < 7)
                    .collect();
                let (core, left) = core_with_kept(&tree, &lattice, kept, joining, &[]).unwrap();
                if core.surface.is_empty() {
                    continue;
                }
                checked += 1;
                assert_core_sound(&core);
                let place = |v: u32| {
                    let p = core.points[v as usize];
                    [0, 1, 2].map(|k| ((p[k] - core.origin[k]) / core.unit).round() as i64)
                };
                for pyramid in &core.pyramids[core.pyramids.len() - core.outer_pyramids..] {
                    let tip = place(pyramid[4]);
                    let base: Vec<Place> = pyramid[..4].iter().map(|&v| place(v)).collect();
                    let side = (0..3)
                        .map(|k| {
                            let along = base.iter().map(|p| p[k]);
                            along.clone().max().unwrap() - along.min().unwrap()
                        })
                        .max()
                        .unwrap();
                    let front = tip.map(|x| x - side / 2);
                    for &leaf in &left {
                        let (low, s) = (lattice.low(leaf), lattice.side(leaf.0));
                        let inside =
                            (0..3).all(|k| low[k] < front[k] + side && front[k] < low[k] + s);
                        assert!(!inside, "a kept leaf in front of a square");
                    }
                }
            }
            assert!(checked > 6, "{checked}");
        }
    }
    // Guide 5.5 (required): a ball cut at a face of the outer box, open
    // there. The box closes it, the cubes lie on that face away from the
    // ball, and the gap comes out on it as triangles (G1, G3, G13).
    #[test]
    fn a_surface_cut_at_a_face_of_the_outer_box_is_filled() {
        use crate::knife::{Cut, cut};
        let ball = sphere_surface([0.1, 0.0, -0.1], 0.5, 3).unwrap();
        for (axis, keep_above) in [(1, true), (0, false), (2, true)] {
            let at = 0.0;
            let half = cut(
                &ball,
                &Cut {
                    axis,
                    at,
                    keep_above,
                    within: 0.0,
                },
            )
            .mesh;
            assert!(!crate::cap::borders(&half).is_empty());
            let mut outer = OuterBox {
                min: [-2.0; 3],
                max: [2.0; 3],
                size: 0.5,
            };
            if keep_above {
                outer.min[axis] = at;
            } else {
                outer.max[axis] = at;
            }
            for joining in Joining::ALL {
                let options = VolumeOptions {
                    cubes: true,
                    joining,
                    outer_box: Some(outer),
                    ..VolumeOptions::default()
                };
                let mesh =
                    fill_with_grid_watched(&half, &Quads::default(), &options, &mut |_| true)
                        .unwrap();
                assert!(mesh.core.unwrap().cubes > 0 && !mesh.tets.is_empty());
                let closed = closed_by_box(&half, Some(&outer)).unwrap().unwrap();
                assert_eq!(closed.faces, vec![(axis, !keep_above)]);
                assert_reaches_box(&mesh, &half, &closed.mesh, &outer);
            }
        }
        // A far face whose coordinate the sum of the cubes gives only
        // with rounding is where the box is given to end.
        let outer = OuterBox {
            min: [-2.0, -2.3, -2.0],
            max: [2.0, 0.1, 2.0],
            size: 0.3,
        };
        assert_ne!(-2.3 + 8.0 * 0.3, 0.1);
        assert_eq!(outer.far()[1], 0.1);
        let half = cut(
            &ball,
            &Cut {
                axis: 1,
                at: 0.1,
                keep_above: false,
                within: 0.0,
            },
        )
        .mesh;
        let options = VolumeOptions {
            cubes: true,
            outer_box: Some(outer),
            ..VolumeOptions::default()
        };
        let mesh =
            fill_with_grid_watched(&half, &Quads::default(), &options, &mut |_| true).unwrap();
        let closed = closed_by_box(&half, Some(&outer)).unwrap().unwrap();
        assert_reaches_box(&mesh, &half, &closed.mesh, &outer);
        assert!(measure_core(&mesh).unwrap().not_on_lattice.is_empty());
        // Without a box, and with a box whose face is elsewhere, the
        // surface is open.
        let half = cut(
            &ball,
            &Cut {
                axis: 1,
                at: 0.0,
                keep_above: true,
                within: 0.0,
            },
        )
        .mesh;
        let outer = OuterBox {
            min: [-2.0; 3],
            max: [2.0; 3],
            size: 0.5,
        };
        assert!(closed_by_box(&half, None).is_err());
        assert!(closed_by_box(&half, Some(&outer)).is_err());
    }
}
