//! Measuring a generated surface mesh against the properties it must have
//! (guide 5.2).

use serde::Serialize;

use super::size_field::{MAX_GRID_CELLS, boundary_edges, size_fields};
use super::working_mesh::{EdgeKey, add, distance, key, midpoint, scale};
use super::{SurfaceMesh, SurfaceOptions};
use crate::TriMesh;
use crate::bvh::Bvh;
use crate::math::{Vec3, cross, dot, sub};
use crate::quality::{triangle_min_angle_deg, triangle_shape};
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;

/// Measurements of a generated surface mesh against the properties it must
/// have (guide 5.2).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SurfaceCheck {
    pub points: usize,
    pub triangles: usize,
    /// R1: every grid point of every ridge is a mesh point at the same
    /// position, and consecutive grid points are joined by an edge.
    pub ridge_points_kept: bool,
    /// R2: largest distance to the original surface found among the
    /// points, edge middles and triangle centres of the mesh. This samples
    /// the mesh, so the true largest distance can be somewhat larger.
    pub deviation: f64,
    /// R3: smallest of the smallest angles of the triangles, in degrees.
    pub min_angle_deg: f64,
    pub mean_min_angle_deg: f64,
    /// R3: smallest shape measure of the triangles.
    pub min_shape: f64,
    /// R3: share of the points off the boundaries that have six edges.
    pub regular_points: f64,
    /// R4: smallest and largest edge length divided by the size field.
    pub min_size_ratio: f64,
    pub max_size_ratio: f64,
    /// R5: no edge has more than two triangles.
    pub manifold: bool,
    /// R5: neighbouring triangles agree in orientation.
    pub oriented: bool,
    /// R5: pairs of triangles without a common point that cut each other.
    pub self_intersections: usize,
    /// R5: edges inside a patch at which the mesh is folded back, in
    /// patches where the input surface is not.
    pub folds: usize,
}
impl SurfaceCheck {
    /// Whether the properties that are required hold (guide 5.2).
    pub fn required_hold(&self) -> bool {
        self.ridge_points_kept
            && self.manifold
            && self.oriented
            && self.self_intersections == 0
            && self.folds == 0
    }
}
/// Measure a mesh made by [`generate_surface`] from the same inputs.
pub fn check_surface(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
    result: &SurfaceMesh,
) -> SurfaceCheck {
    let out = &result.mesh;
    let triangles: Vec<([u32; 3], u32)> = out
        .triangles
        .iter()
        .copied()
        .zip(result.triangle_patch.iter().copied())
        .collect();

    // Edges with the triangles that use them, in the direction they do.
    let mut directed: Vec<(EdgeKey, bool)> = out
        .triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(a, b)| (key(a, b), a < b))
        .collect();
    directed.sort_unstable();
    let groups: Vec<&[(EdgeKey, bool)]> = directed.chunk_by(|x, y| x.0 == y.0).collect();
    let manifold = groups.iter().all(|g| g.len() <= 2);
    let oriented = groups.iter().all(|g| g.len() != 2 || g[0].1 != g[1].1);
    let has_edge = |a: u32, b: u32| directed.binary_search_by(|e| e.0.cmp(&key(a, b))).is_ok();

    let ridge_points_kept = result.ridge_points.len() == grid.len()
        && result.ridge_points.iter().zip(grid).all(|(points, grid)| {
            points.len() == grid.points.len()
                && points
                    .iter()
                    .zip(&grid.points)
                    .all(|(&v, p)| out.points.get(v as usize) == Some(p))
                && points
                    .windows(2)
                    .all(|w| w[0] == w[1] || has_edge(w[0], w[1]))
        });

    let boundary = boundary_edges(triangles.iter().copied(), &result.ridge_points);
    let sizes = size_fields(
        &out.points,
        &triangles,
        &boundary,
        graph.patches.len(),
        options,
    );
    let mut on_boundary = vec![false; out.points.len()];
    for &(a, b) in &boundary {
        on_boundary[a as usize] = true;
        on_boundary[b as usize] = true;
    }

    let whole = Bvh::new((0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect());
    let away = |p: Vec3| whole.nearest(p).map_or(0.0, |(_, d)| d);
    let mut deviation: f64 = out.points.iter().map(|&p| away(p)).fold(0.0, f64::max);
    let (mut min_ratio, mut max_ratio) = (f64::INFINITY, 0.0f64);
    let mut edges_at = vec![0usize; out.points.len()];
    let mut patch_of_edge: Vec<(EdgeKey, u32)> = triangles
        .iter()
        .flat_map(|&([a, b, c], patch)| {
            [(key(a, b), patch), (key(b, c), patch), (key(c, a), patch)]
        })
        .collect();
    patch_of_edge.sort_unstable();
    patch_of_edge.dedup_by_key(|e| e.0);
    for &((a, b), patch) in &patch_of_edge {
        edges_at[a as usize] += 1;
        edges_at[b as usize] += 1;
        let (pa, pb) = (out.points[a as usize], out.points[b as usize]);
        let middle = midpoint(pa, pb);
        deviation = deviation.max(away(middle));
        if !boundary.contains(&(a, b)) {
            let ratio = distance(pa, pb) / sizes[patch as usize].at(middle);
            min_ratio = min_ratio.min(ratio);
            max_ratio = max_ratio.max(ratio);
        }
    }
    let (mut min_angle, mut angle_sum, mut min_shape) = (f64::INFINITY, 0.0, f64::INFINITY);
    for t in 0..out.triangles.len() {
        let corners = out.corners(t);
        let angle = triangle_min_angle_deg(&corners);
        min_angle = min_angle.min(angle);
        angle_sum += angle;
        min_shape = min_shape.min(triangle_shape(&corners));
        let centre = scale(add(add(corners[0], corners[1]), corners[2]), 1.0 / 3.0);
        deviation = deviation.max(away(centre));
    }
    let inner: Vec<usize> = (0..out.points.len()).filter(|&v| !on_boundary[v]).collect();
    let regular = inner.iter().filter(|&&v| edges_at[v] == 6).count();

    SurfaceCheck {
        points: out.points.len(),
        triangles: out.triangles.len(),
        ridge_points_kept,
        deviation,
        min_angle_deg: min_angle,
        mean_min_angle_deg: angle_sum / out.triangles.len().max(1) as f64,
        min_shape,
        regular_points: if inner.is_empty() {
            1.0
        } else {
            regular as f64 / inner.len() as f64
        },
        min_size_ratio: if max_ratio == 0.0 { 1.0 } else { min_ratio },
        max_size_ratio: if max_ratio == 0.0 { 1.0 } else { max_ratio },
        manifold,
        oriented,
        self_intersections: self_intersections(out),
        folds: {
            // A patch that is folded in the input may be folded in the
            // mesh: only the others are looked at (guide 5.2, R5).
            let input = folds_by_patch(mesh, &graph.triangle_patch, graph.patches.len());
            folds_by_patch(out, &result.triangle_patch, graph.patches.len())
                .iter()
                .zip(&input)
                .filter(|&(_, &of_input)| of_input == 0)
                .map(|(&of_mesh, _)| of_mesh)
                .sum()
        },
    }
}

/// For every patch, the number of edges inside it at which the surface is
/// folded back: the two triangles at the edge, taken in the same sense,
/// have normals more than a right angle apart (guide 5.2, R5). An edge
/// between two patches, on a border, or with more than two triangles is
/// not counted.
pub fn folds_by_patch(mesh: &TriMesh, triangle_patch: &[u32], patches: usize) -> Vec<usize> {
    // The sides of the triangles, sorted so that the two sides at an edge
    // come together; each with its triangle and its direction.
    let mut sides: Vec<(EdgeKey, bool, u32)> = Vec::with_capacity(3 * mesh.triangles.len());
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            sides.push((key(a, b), a < b, t as u32));
        }
    }
    sides.sort_unstable();
    let normal = |t: u32| {
        let [a, b, c] = mesh.corners(t as usize);
        cross(sub(b, a), sub(c, a))
    };
    let mut folds = vec![0; patches];
    for pair in sides.chunk_by(|x, y| x.0 == y.0) {
        let [(_, forward, t), (_, other_forward, u)] = *pair else {
            continue;
        };
        let patch = triangle_patch[t as usize];
        if patch != triangle_patch[u as usize] {
            continue;
        }
        // Triangles that go round the same way pass their edge in
        // opposite directions; if these do not, one is taken reversed.
        let same_sense = forward != other_forward;
        let along = dot(normal(t), normal(u));
        if (same_sense && along < 0.0) || (!same_sense && along > 0.0) {
            folds[patch as usize] += 1;
        }
    }
    folds
}
/// Number of pairs of triangles that have no point in common and cut each
/// other. Triangles are sorted into the cells of a grid by their boxes, and
/// only triangles that share a cell are compared.
pub fn self_intersections(mesh: &TriMesh) -> usize {
    let boxes: Vec<(Vec3, Vec3)> = (0..mesh.triangles.len())
        .map(|t| {
            let c = mesh.corners(t);
            (
                [0, 1, 2].map(|k| c[0][k].min(c[1][k]).min(c[2][k])),
                [0, 1, 2].map(|k| c[0][k].max(c[1][k]).max(c[2][k])),
            )
        })
        .collect();
    if boxes.is_empty() {
        return 0;
    }
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut widest = 0.0;
    for (low, high) in &boxes {
        for k in 0..3 {
            min[k] = min[k].min(low[k]);
            max[k] = max[k].max(high[k]);
            widest += (high[k] - low[k]) / (3 * boxes.len()) as f64;
        }
    }
    // Cells about twice as wide as a triangle, but not too many of them.
    let extent = (0..3).map(|k| max[k] - min[k]).fold(0.0, f64::max);
    let mut cell = (2.0 * widest).max(extent * 1e-6).max(f64::MIN_POSITIVE);
    let count = |cell: f64| [0, 1, 2].map(|k| ((max[k] - min[k]) / cell).floor() as usize + 1);
    while count(cell).iter().map(|&n| n as f64).product::<f64>() > MAX_GRID_CELLS as f64 {
        cell *= 2.0;
    }
    let cells = count(cell);
    let coordinate =
        |p: Vec3| [0, 1, 2].map(|k| (((p[k] - min[k]) / cell).floor() as usize).min(cells[k] - 1));
    let index = |c: [usize; 3]| (c[0] * cells[1] + c[1]) * cells[2] + c[2];

    // Every triangle is entered in each cell its box reaches.
    let mut entries: Vec<(usize, u32)> = Vec::new();
    let corners: Vec<([usize; 3], [usize; 3])> = boxes
        .iter()
        .map(|&(low, high)| (coordinate(low), coordinate(high)))
        .collect();
    for (t, (low, high)) in corners.iter().enumerate() {
        for x in low[0]..=high[0] {
            for y in low[1]..=high[1] {
                for z in low[2]..=high[2] {
                    entries.push((index([x, y, z]), t as u32));
                }
            }
        }
    }
    entries.sort_unstable();
    let mut found = 0;
    for group in entries.chunk_by(|a, b| a.0 == b.0) {
        for (i, &(here, s)) in group.iter().enumerate() {
            for &(_, t) in &group[i + 1..] {
                let (s, t) = (s as usize, t as usize);
                // Two triangles may share several cells; count the pair in
                // the first cell that both reach.
                let first = [0, 1, 2].map(|k| corners[s].0[k].max(corners[t].0[k]));
                if index(first) != here {
                    continue;
                }
                let apart =
                    (0..3).any(|k| boxes[t].0[k] > boxes[s].1[k] || boxes[s].0[k] > boxes[t].1[k]);
                let touching = mesh.triangles[s]
                    .iter()
                    .any(|v| mesh.triangles[t].contains(v));
                if !apart && !touching && triangles_cut(&mesh.corners(s), &mesh.corners(t)) {
                    found += 1;
                }
            }
        }
    }
    found
}
/// Whether an edge of one triangle passes through the other.
pub(super) fn triangles_cut(x: &[Vec3; 3], y: &[Vec3; 3]) -> bool {
    let through = |tri: &[Vec3; 3], other: &[Vec3; 3]| {
        (0..3).any(|i| segment_cuts(tri[i], tri[(i + 1) % 3], other))
    };
    through(x, y) || through(y, x)
}
/// Whether the segment from `p` to `q` meets the triangle
/// (Möller–Trumbore). A segment in the plane of the triangle does not count.
pub(super) fn segment_cuts(p: Vec3, q: Vec3, [a, b, c]: &[Vec3; 3]) -> bool {
    let direction = sub(q, p);
    let (edge1, edge2) = (sub(*b, *a), sub(*c, *a));
    let h = cross(direction, edge2);
    let determinant = dot(edge1, h);
    if determinant == 0.0 {
        return false;
    }
    let s = sub(p, *a);
    let u = dot(s, h) / determinant;
    let r = cross(s, edge1);
    let v = dot(direction, r) / determinant;
    let t = dot(edge2, r) / determinant;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    #[test]
    fn grid_search_finds_the_same_crossings_as_comparing_all_pairs() {
        // Triangles scattered through a cube, many of them crossing.
        let mut mesh = TriMesh::default();
        for i in 0..150u32 {
            let f = |k: u32, m: f64| (f64::from(i * 3 + k) * m).sin();
            for k in 0..3 {
                let centre = [f(0, 0.37) * 2.0, f(0, 0.91) * 2.0, f(0, 1.73) * 2.0];
                mesh.points.push([
                    centre[0] + f(k, 2.1) * 0.6,
                    centre[1] + f(k, 3.3) * 0.6,
                    centre[2] + f(k, 4.7) * 0.6,
                ]);
            }
            mesh.triangles.push([i * 3, i * 3 + 1, i * 3 + 2]);
        }
        let mut every = 0;
        for s in 0..mesh.triangles.len() {
            for t in s + 1..mesh.triangles.len() {
                if triangles_cut(&mesh.corners(s), &mesh.corners(t)) {
                    every += 1;
                }
            }
        }
        assert!(every > 10);
        assert_eq!(self_intersections(&mesh), every);
    }

    #[test]
    fn folds_inside_a_patch_are_counted() {
        // Two triangles at the edge 0-1, going round the same way; the
        // far corner of the second is moved to fold it over.
        let pair = |far: Vec3| TriMesh {
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], far],
            triangles: vec![[0, 1, 2], [1, 0, 3]],
        };
        let flat = pair([0.5, -1.0, 0.0]);
        let bent = pair([0.5, -0.1, -1.0]);
        let folded = pair([0.5, 0.9, -0.1]);
        assert_eq!(folds_by_patch(&flat, &[0, 0], 1), [0]);
        // A bend of less than a right angle is no fold.
        assert_eq!(folds_by_patch(&bent, &[0, 0], 1), [0]);
        assert_eq!(folds_by_patch(&folded, &[0, 0], 1), [1]);
        // Not across the border of two patches.
        assert_eq!(folds_by_patch(&folded, &[0, 1], 2), [0, 0]);
        // Triangles that go round opposite ways are compared as if one
        // were turned.
        let mut turned = folded.clone();
        turned.triangles[1] = [0, 1, 3];
        assert_eq!(folds_by_patch(&turned, &[0, 0], 1), [1]);
        assert_eq!(folds_by_patch(&cube(), &[0; 12], 1), [0]);
    }

    #[test]
    fn crossing_triangles_are_counted() {
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.5, 0.5, -1.0],
                [0.5, 0.5, 1.0],
                [3.0, 3.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
        };
        assert_eq!(self_intersections(&mesh), 1);
        assert_eq!(self_intersections(&cube()), 0);
    }
}
