//! Ridge graph: the feature lines of a surface and the patches they enclose.
//!
//! Feature edges are edges where the surface folds sharply, plus holes'
//! borders and non-manifold edges. Chained together they form ridges, which
//! end at corners and divide the surface into smooth patches.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};

use serde::{Deserialize, Serialize};

use crate::math::{Vec3, cross, dot, norm, sub};
use crate::topology::{Side, is_sharp, same_edge, sorted_sides, unit_normals};
use crate::{BoundingBox, TriMesh};

/// Thresholds for ridge extraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RidgeOptions {
    /// An edge is a feature edge when the normals of its two triangles differ
    /// by more than this angle.
    pub feature_angle_deg: f64,
    /// A ridge is split where its direction turns by more than this angle.
    pub corner_angle_deg: f64,
}

impl Default for RidgeOptions {
    fn default() -> Self {
        RidgeOptions {
            feature_angle_deg: 30.0,
            corner_angle_deg: 45.0,
        }
    }
}

/// A point where ridges end: a junction, a dead end, or a sharp turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Corner {
    /// Index into the mesh points.
    pub point: u32,
    /// Ridges that start or end here.
    pub ridges: Vec<u32>,
}

/// A chain of feature edges.
#[derive(Debug, Clone, PartialEq)]
pub struct Ridge {
    /// Mesh points along the ridge. Consecutive points are joined by a feature
    /// edge. A closed ridge repeats its first point at the end.
    pub points: Vec<u32>,
    /// Corners at the start and the end, or `None` for a closed loop without corners.
    pub corners: Option<[u32; 2]>,
    /// Patches that touch this ridge: one at a border, two at a fold.
    pub patches: Vec<u32>,
}

/// A region of the surface bounded by ridges.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Patch {
    pub triangles: Vec<u32>,
    /// Ridges on the border of this patch.
    pub ridges: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RidgeGraph {
    pub corners: Vec<Corner>,
    pub ridges: Vec<Ridge>,
    pub patches: Vec<Patch>,
    /// Patch of every triangle.
    pub triangle_patch: Vec<u32>,
}

impl Ridge {
    pub fn is_closed(&self) -> bool {
        self.corners.is_none()
    }

    pub fn length(&self, mesh: &TriMesh) -> f64 {
        self.points
            .windows(2)
            .map(|w| norm(sub(mesh.points[w[1] as usize], mesh.points[w[0] as usize])))
            .sum()
    }
}

impl Patch {
    pub fn area(&self, mesh: &TriMesh) -> f64 {
        self.triangles
            .iter()
            .map(|&t| {
                let [a, b, c] = mesh.corners(t as usize);
                0.5 * norm(cross(sub(b, a), sub(c, a)))
            })
            .sum()
    }
}

/// An edge of the mesh, as its two point indices with the smaller first.
pub type Edge = (u32, u32);

fn edge(a: u32, b: u32) -> Edge {
    (a.min(b), a.max(b))
}

/// Edges found automatically: folds sharper than the feature angle, borders
/// of holes and non-manifold edges. Sorted.
pub fn detect_feature_edges(mesh: &TriMesh, feature_angle_deg: f64) -> Vec<Edge> {
    let normals = unit_normals(mesh);
    let cos_feature = feature_angle_deg.to_radians().cos();
    sorted_sides(mesh)
        .chunk_by(same_edge)
        .filter(|sides| match sides {
            [s, t] => is_sharp(s, t, &normals, cos_feature),
            _ => true,
        })
        .map(|sides| (sides[0].0, sides[0].1))
        .collect()
}

/// The ridge edges of a surface: which mesh edges are ridges.
///
/// This is the state a user works on. It does not record how an edge got
/// here; detection and drawing by hand both simply add edges.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RidgeEdges(BTreeSet<Edge>);

impl RidgeEdges {
    /// The edges found by automatic detection.
    pub fn detect(mesh: &TriMesh, feature_angle_deg: f64) -> Self {
        RidgeEdges(
            detect_feature_edges(mesh, feature_angle_deg)
                .into_iter()
                .collect(),
        )
    }

    /// Make the edges between consecutive points ridge edges.
    pub fn add_path(&mut self, points: &[u32]) {
        self.0.extend(points.windows(2).map(|w| edge(w[0], w[1])));
    }

    /// Stop the edges between consecutive points from being ridge edges.
    pub fn remove_path(&mut self, points: &[u32]) {
        for w in points.windows(2) {
            self.0.remove(&edge(w[0], w[1]));
        }
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, a: u32, b: u32) -> bool {
        self.0.contains(&edge(a, b))
    }

    /// The ridge graph these edges form on `mesh`.
    pub fn graph(&self, mesh: &TriMesh, corner_angle_deg: f64) -> RidgeGraph {
        let sorted: Vec<Edge> = self.0.iter().copied().collect();
        build_ridge_graph(mesh, &sorted, corner_angle_deg)
    }
}

/// Extract the ridge graph of a surface by automatic detection.
pub fn extract_ridges(mesh: &TriMesh, options: &RidgeOptions) -> RidgeGraph {
    RidgeEdges::detect(mesh, options.feature_angle_deg).graph(mesh, options.corner_angle_deg)
}

/// Chain ridge edges into ridges and split the surface into patches.
///
/// `ridge_edges` must be sorted. Entries that are not edges of the mesh are
/// ignored. Borders of holes and non-manifold edges are always ridge edges,
/// because a patch cannot continue across them.
///
/// The numbering of corners, ridges and patches depends only on the inputs,
/// so the same input always gives the same graph.
pub fn build_ridge_graph(
    mesh: &TriMesh,
    ridge_edges: &[Edge],
    corner_angle_deg: f64,
) -> RidgeGraph {
    let sides = sorted_sides(mesh);

    // Triangles joined by an edge that is not a ridge edge share a patch.
    let mut feature = Vec::new();
    let mut sets = DisjointSets::new(mesh.triangles.len());
    for group in sides.chunk_by(same_edge) {
        let key = (group[0].0, group[0].1);
        match group {
            [s, t] if ridge_edges.binary_search(&key).is_err() => sets.union(s.2, t.2),
            _ => feature.push(key),
        }
    }

    // Patches, numbered by their first triangle.
    let mut patches: Vec<Patch> = Vec::new();
    let mut patch_of_root = vec![u32::MAX; mesh.triangles.len()];
    let mut triangle_patch = Vec::with_capacity(mesh.triangles.len());
    for t in 0..mesh.triangles.len() {
        let root = sets.find(t);
        if patch_of_root[root] == u32::MAX {
            patch_of_root[root] = patches.len() as u32;
            patches.push(Patch::default());
        }
        let patch = patch_of_root[root];
        triangle_patch.push(patch);
        patches[patch as usize].triangles.push(t as u32);
    }

    // Ridges: first the chains that start at corners, then loops without corners.
    let mut tracer = Tracer::new(mesh, &feature, corner_angle_deg);
    let mut corners: Vec<Corner> = tracer
        .feature_points()
        .filter(|&v| tracer.is_corner(v))
        .map(|point| Corner {
            point,
            ridges: Vec::new(),
        })
        .collect();
    let mut chains = Vec::new();
    for corner in &corners {
        for next in tracer.neighbors(corner.point) {
            if !tracer.is_used(corner.point, next) {
                chains.push((tracer.trace(corner.point, next), false));
            }
        }
    }
    for &(a, b) in &feature {
        if !tracer.is_used(a, b) {
            chains.push((tracer.trace(a, b), true));
        }
    }

    let corner_index = |point: u32| {
        corners
            .binary_search_by_key(&point, |c| c.point)
            .expect("open ridges end at corners") as u32
    };
    let mut ridges = Vec::with_capacity(chains.len());
    for (points, closed) in chains {
        let ends = (!closed).then(|| {
            [
                corner_index(points[0]),
                corner_index(*points.last().unwrap()),
            ]
        });
        let mut touching: Vec<u32> = points
            .windows(2)
            .flat_map(|w| edge_triangles(&sides, w[0], w[1]))
            .map(|t| triangle_patch[t])
            .collect();
        touching.sort_unstable();
        touching.dedup();
        ridges.push(Ridge {
            points,
            corners: ends,
            patches: touching,
        });
    }

    for (i, ridge) in ridges.iter().enumerate() {
        for &patch in &ridge.patches {
            patches[patch as usize].ridges.push(i as u32);
        }
        if let Some([start, end]) = ridge.corners {
            corners[start as usize].ridges.push(i as u32);
            if end != start {
                corners[end as usize].ridges.push(i as u32);
            }
        }
    }

    RidgeGraph {
        corners,
        ridges,
        patches,
        triangle_patch,
    }
}

/// Triangles that use the edge between two points.
fn edge_triangles(sides: &[Side], a: u32, b: u32) -> impl Iterator<Item = usize> + '_ {
    let key = (a.min(b), a.max(b));
    let start = sides.partition_point(|s| (s.0, s.1) < key);
    sides[start..]
        .iter()
        .take_while(move |s| (s.0, s.1) == key)
        .map(|s| s.2)
}

/// Walks along feature edges to chain them into ridges.
struct Tracer<'a> {
    mesh: &'a TriMesh,
    /// Feature edges `(a, b)` with `a < b`, sorted.
    feature: &'a [(u32, u32)],
    /// Both directions of every feature edge, sorted: the neighbours of a
    /// point are a contiguous run.
    links: Vec<(u32, u32)>,
    used: Vec<bool>,
    corner_angle: f64,
}

impl<'a> Tracer<'a> {
    fn new(mesh: &'a TriMesh, feature: &'a [(u32, u32)], corner_angle_deg: f64) -> Self {
        let mut links: Vec<_> = feature
            .iter()
            .flat_map(|&(a, b)| [(a, b), (b, a)])
            .collect();
        links.sort_unstable();
        Tracer {
            mesh,
            feature,
            links,
            used: vec![false; feature.len()],
            corner_angle: corner_angle_deg.to_radians(),
        }
    }

    /// Points that lie on at least one feature edge, in ascending order.
    fn feature_points(&self) -> impl Iterator<Item = u32> + '_ {
        self.links.chunk_by(|x, y| x.0 == y.0).map(|run| run[0].0)
    }

    /// Points joined to `v` by a feature edge, in ascending order.
    fn neighbors(&self, v: u32) -> Vec<u32> {
        let start = self.links.partition_point(|l| l.0 < v);
        self.links[start..]
            .iter()
            .take_while(|l| l.0 == v)
            .map(|l| l.1)
            .collect()
    }

    /// A point ends ridges unless exactly two feature edges meet there and
    /// continue in nearly the same direction.
    fn is_corner(&self, v: u32) -> bool {
        let &[before, after] = self.neighbors(v).as_slice() else {
            return true;
        };
        let p = |i: u32| self.mesh.points[i as usize];
        let incoming = sub(p(v), p(before));
        let outgoing = sub(p(after), p(v));
        let turn = norm(cross(incoming, outgoing)).atan2(dot(incoming, outgoing));
        turn > self.corner_angle
    }

    fn edge_index(&self, a: u32, b: u32) -> usize {
        self.feature
            .binary_search(&(a.min(b), a.max(b)))
            .expect("traced edges are feature edges")
    }

    fn is_used(&self, a: u32, b: u32) -> bool {
        self.used[self.edge_index(a, b)]
    }

    /// Follow feature edges from `start` through `next` until reaching a
    /// corner or returning to `start`.
    fn trace(&mut self, start: u32, next: u32) -> Vec<u32> {
        let mut points = vec![start, next];
        let index = self.edge_index(start, next);
        self.used[index] = true;
        let (mut previous, mut current) = (start, next);
        while current != start && !self.is_corner(current) {
            let neighbors = self.neighbors(current);
            let onward = if neighbors[0] == previous {
                neighbors[1]
            } else {
                neighbors[0]
            };
            let index = self.edge_index(current, onward);
            self.used[index] = true;
            points.push(onward);
            (previous, current) = (current, onward);
        }
        points
    }
}

/// The edges of a mesh as a graph, for finding paths between points.
pub struct EdgeNet {
    /// Both directions of every edge, sorted: the neighbours of a point are
    /// a contiguous run.
    links: Vec<(u32, u32)>,
}

impl EdgeNet {
    pub fn new(mesh: &TriMesh) -> Self {
        let mut links: Vec<_> = sorted_sides(mesh)
            .chunk_by(same_edge)
            .flat_map(|sides| {
                let (a, b) = (sides[0].0, sides[0].1);
                [(a, b), (b, a)]
            })
            .collect();
        links.sort_unstable();
        EdgeNet { links }
    }

    fn neighbors(&self, v: u32) -> impl Iterator<Item = u32> + '_ {
        let start = self.links.partition_point(|l| l.0 < v);
        self.links[start..]
            .iter()
            .take_while(move |l| l.0 == v)
            .map(|l| l.1)
    }

    /// Shortest path from one point to another along mesh edges, including
    /// both ends. `None` when the points are not connected.
    pub fn shortest_path(&self, mesh: &TriMesh, from: u32, to: u32) -> Option<Vec<u32>> {
        PathSearch::new(mesh, from).path_to(self, mesh, to)
    }
}

/// Shortest paths along mesh edges from one point to any other (Dijkstra).
///
/// The search only goes as far as the targets asked for and continues from
/// where it stopped, so asking for many targets from the same start, as
/// when a path follows the pointer, costs one search in total. The paths
/// are the same whatever the order of the questions.
pub struct PathSearch {
    from: u32,
    distance: Vec<f64>,
    previous: Vec<u32>,
    /// Points whose shortest path is final.
    settled: Vec<bool>,
    queue: BinaryHeap<Reached>,
}

impl PathSearch {
    pub fn new(mesh: &TriMesh, from: u32) -> Self {
        let mut search = PathSearch {
            from,
            distance: vec![f64::INFINITY; mesh.points.len()],
            previous: vec![u32::MAX; mesh.points.len()],
            settled: vec![false; mesh.points.len()],
            queue: BinaryHeap::new(),
        };
        search.distance[from as usize] = 0.0;
        search.queue.push(Reached {
            distance: 0.0,
            point: from,
        });
        search
    }

    /// The point all paths start from.
    pub fn from(&self) -> u32 {
        self.from
    }

    /// Shortest path to `to`, including both ends. `None` when `to` cannot
    /// be reached. `net` and `mesh` must be those the search was made for.
    pub fn path_to(&mut self, net: &EdgeNet, mesh: &TriMesh, to: u32) -> Option<Vec<u32>> {
        while !self.settled[to as usize] {
            let Reached { distance: d, point } = self.queue.pop()?;
            if self.settled[point as usize] {
                continue; // an outdated queue entry
            }
            self.settled[point as usize] = true;
            for next in net.neighbors(point) {
                let step = norm(sub(mesh.points[next as usize], mesh.points[point as usize]));
                if d + step < self.distance[next as usize] {
                    self.distance[next as usize] = d + step;
                    self.previous[next as usize] = point;
                    self.queue.push(Reached {
                        distance: d + step,
                        point: next,
                    });
                }
            }
        }
        let mut path = vec![to];
        while *path.last().unwrap() != self.from {
            path.push(self.previous[*path.last().unwrap() as usize]);
        }
        path.reverse();
        Some(path)
    }
}

/// Queue entry of the shortest-path search; the nearest point pops first,
/// and equal distances pop in order of point index so results are reproducible.
#[derive(PartialEq)]
struct Reached {
    distance: f64,
    point: u32,
}

impl Eq for Reached {}

impl Ord for Reached {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then(other.point.cmp(&self.point))
    }
}

impl PartialOrd for Reached {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Union-find over triangle indices.
struct DisjointSets {
    parent: Vec<usize>,
}

impl DisjointSets {
    fn new(n: usize) -> Self {
        DisjointSets {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    /// The smaller root wins, so the result does not depend on call order.
    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.parent[a.max(b)] = a.min(b);
    }
}

/// Description of a ridge graph for people and programs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RidgeReport {
    pub corners: Vec<CornerInfo>,
    pub ridges: Vec<RidgeInfo>,
    pub patches: Vec<PatchInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CornerInfo {
    pub id: usize,
    pub position: Vec3,
    pub ridges: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RidgeInfo {
    pub id: usize,
    pub closed: bool,
    /// Number of feature edges in the ridge.
    pub segments: usize,
    pub length: f64,
    /// Start and end corner, absent for a closed ridge.
    pub corners: Option<[u32; 2]>,
    pub patches: Vec<u32>,
    /// Where the ridge is, to tell ridges apart without a picture.
    pub bounds: BoundingBox,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PatchInfo {
    pub id: usize,
    pub triangles: usize,
    pub area: f64,
    pub ridges: Vec<u32>,
}

/// Describe a ridge graph of `mesh`.
pub fn describe_ridges(mesh: &TriMesh, graph: &RidgeGraph) -> RidgeReport {
    let corners = graph.corners.iter().enumerate().map(|(id, c)| CornerInfo {
        id,
        position: mesh.points[c.point as usize],
        ridges: c.ridges.clone(),
    });
    let ridges = graph.ridges.iter().enumerate().map(|(id, r)| {
        let first = mesh.points[r.points[0] as usize];
        let mut bounds = BoundingBox {
            min: first,
            max: first,
        };
        for &i in &r.points {
            bounds.include(mesh.points[i as usize]);
        }
        RidgeInfo {
            id,
            closed: r.is_closed(),
            segments: r.points.len() - 1,
            length: r.length(mesh),
            corners: r.corners,
            patches: r.patches.clone(),
            bounds,
        }
    });
    let patches = graph.patches.iter().enumerate().map(|(id, p)| PatchInfo {
        id,
        triangles: p.triangles.len(),
        area: p.area(mesh),
        ridges: p.ridges.clone(),
    });
    RidgeReport {
        corners: corners.collect(),
        ridges: ridges.collect(),
        patches: patches.collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    /// Flat unit square made of two triangles.
    fn sheet() -> TriMesh {
        TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    #[test]
    fn cube_has_eight_corners_twelve_ridges_six_patches() {
        let mesh = cube();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        assert_eq!(graph.corners.len(), 8);
        assert_eq!(graph.ridges.len(), 12);
        assert_eq!(graph.patches.len(), 6);
        for corner in &graph.corners {
            assert_eq!(corner.ridges.len(), 3);
        }
        for ridge in &graph.ridges {
            assert_eq!(ridge.points.len(), 2);
            assert!(!ridge.is_closed());
            assert_eq!(ridge.patches.len(), 2);
            assert_eq!(ridge.length(&mesh), 1.0);
        }
        for patch in &graph.patches {
            assert_eq!(patch.triangles.len(), 2);
            assert_eq!(patch.ridges.len(), 4);
            assert_eq!(patch.area(&mesh), 1.0);
        }
        assert_eq!(graph.triangle_patch, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
    }

    #[test]
    fn nothing_is_sharp_above_ninety_degrees_on_a_cube() {
        let options = RidgeOptions {
            feature_angle_deg: 100.0,
            ..RidgeOptions::default()
        };
        let graph = extract_ridges(&cube(), &options);
        assert!(graph.corners.is_empty());
        assert!(graph.ridges.is_empty());
        assert_eq!(graph.patches.len(), 1);
    }

    #[test]
    fn border_of_a_sheet_splits_at_its_right_angles() {
        let graph = extract_ridges(&sheet(), &RidgeOptions::default());
        assert_eq!(graph.corners.len(), 4);
        assert_eq!(graph.ridges.len(), 4);
        assert_eq!(graph.patches.len(), 1);
        assert!(graph.ridges.iter().all(|r| r.patches == [0]));
        assert_eq!(graph.patches[0].ridges, [0, 1, 2, 3]);
    }

    #[test]
    fn border_without_corners_is_one_closed_ridge() {
        let options = RidgeOptions {
            corner_angle_deg: 100.0,
            ..RidgeOptions::default()
        };
        let mesh = sheet();
        let graph = extract_ridges(&mesh, &options);
        assert!(graph.corners.is_empty());
        assert_eq!(graph.ridges.len(), 1);
        let ridge = &graph.ridges[0];
        assert!(ridge.is_closed());
        assert_eq!(ridge.points, [0, 1, 2, 3, 0]);
        assert_eq!(ridge.length(&mesh), 4.0);
    }

    #[test]
    fn every_feature_edge_belongs_to_exactly_one_ridge() {
        let mesh = cube();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        let mut edges: Vec<_> = graph
            .ridges
            .iter()
            .flat_map(|r| r.points.windows(2))
            .map(|w| (w[0].min(w[1]), w[0].max(w[1])))
            .collect();
        edges.sort_unstable();
        let total = edges.len();
        edges.dedup();
        assert_eq!(edges.len(), total);
        assert_eq!(total, 12);
    }

    #[test]
    fn report_describes_the_cube() {
        let mesh = cube();
        let options = RidgeOptions::default();
        let report = describe_ridges(&mesh, &extract_ridges(&mesh, &options));
        assert_eq!(report.ridges.len(), 12);
        let first = &report.ridges[0];
        assert_eq!(
            (first.segments, first.length, first.closed),
            (1, 1.0, false)
        );
        assert_eq!(first.corners, Some([0, 1]));
        assert_eq!(first.bounds.min, [0.0, 0.0, 0.0]);
        assert_eq!(first.bounds.max, [1.0, 0.0, 0.0]);
        assert_eq!(report.corners[7].position, [1.0, 1.0, 1.0]);
    }

    /// 3 x 3 grid of points in the plane, 8 triangles. Point index is `x + 3y`.
    fn grid() -> TriMesh {
        let points = (0..9)
            .map(|i| [(i % 3) as f64, (i / 3) as f64, 0.0])
            .collect();
        let mut triangles = Vec::new();
        for y in 0..2 {
            for x in 0..2 {
                let i = x + 3 * y;
                triangles.push([i, i + 1, i + 4]);
                triangles.push([i, i + 4, i + 3]);
            }
        }
        TriMesh { points, triangles }
    }

    #[test]
    fn removing_a_cube_edge_merges_two_faces() {
        let mesh = cube();
        let detected = RidgeEdges::detect(&mesh, 30.0);
        assert_eq!(detected.len(), 12);
        let mut edges = detected.clone();
        edges.remove_path(&[0, 1]);
        assert!(!edges.contains(1, 0));
        let graph = edges.graph(&mesh, 45.0);
        assert_eq!(graph.patches.len(), 5);
        let total: usize = graph.ridges.iter().map(|r| r.points.len() - 1).sum();
        assert_eq!(total, 11);

        // Drawing the edge again gives back exactly the detected state.
        edges.add_path(&[1, 0]);
        assert_eq!(edges, detected);
    }

    #[test]
    fn added_path_splits_a_flat_patch() {
        let mesh = grid();
        let mut edges = RidgeEdges::detect(&mesh, 30.0);
        assert_eq!(edges.graph(&mesh, 45.0).patches.len(), 1);

        edges.add_path(&[1, 4, 7]);
        let graph = edges.graph(&mesh, 45.0);
        assert_eq!(graph.patches.len(), 2);
        let middle = graph
            .ridges
            .iter()
            .find(|r| r.points == [1, 4, 7])
            .expect("the added path is one ridge");
        assert_eq!(middle.patches, [0, 1]);
    }

    #[test]
    fn ridges_drawn_by_hand_need_no_detection() {
        let mesh = cube();
        let mut edges = RidgeEdges::default();
        edges.add_path(&[0, 1, 3, 2, 0]); // around the bottom face
        let graph = edges.graph(&mesh, 45.0);
        assert_eq!(graph.patches.len(), 2);
        assert_eq!(graph.ridges.len(), 4);
    }

    #[test]
    fn borders_stay_ridges_and_unknown_edges_are_ignored() {
        let mesh = grid();
        let mut edges = RidgeEdges::detect(&mesh, 30.0);
        edges.remove_path(&[0, 1, 2]); // part of the border
        edges.add_path(&[0, 8]); // not an edge of the mesh
        assert_eq!(
            edges.graph(&mesh, 45.0),
            extract_ridges(&mesh, &RidgeOptions::default())
        );
    }

    #[test]
    fn shortest_path_follows_mesh_edges() {
        let mesh = grid();
        let net = EdgeNet::new(&mesh);
        assert_eq!(net.shortest_path(&mesh, 0, 8), Some(vec![0, 4, 8])); // along diagonals
        assert_eq!(net.shortest_path(&mesh, 5, 5), Some(vec![5]));
        let path = net.shortest_path(&mesh, 2, 6).unwrap();
        assert_eq!((path[0], *path.last().unwrap()), (2, 6));
        // No diagonal joins 2 and 6, so the path has four unit steps.
        assert_eq!(path.len(), 5);
    }

    #[test]
    fn path_search_answers_many_targets_like_separate_searches() {
        let mesh = grid();
        let net = EdgeNet::new(&mesh);
        let mut search = PathSearch::new(&mesh, 0);
        // Far target first, then nearer ones that are already settled.
        for to in [8, 4, 0, 6, 2, 8] {
            assert_eq!(
                search.path_to(&net, &mesh, to),
                net.shortest_path(&mesh, 0, to)
            );
        }
    }

    #[test]
    fn shortest_path_reports_disconnected_points() {
        let mut mesh = grid();
        mesh.points.push([9.0, 9.0, 9.0]);
        let net = EdgeNet::new(&mesh);
        assert_eq!(net.shortest_path(&mesh, 0, 9), None);
    }
}
