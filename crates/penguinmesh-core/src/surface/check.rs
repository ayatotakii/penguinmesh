//! Measuring a generated surface mesh against the properties it must have
//! (guide 5.2).

use serde::{Deserialize, Serialize};

use super::size_field::{MAX_GRID_CELLS, boundary_edges, size_fields};
use super::working_mesh::{EdgeKey, add, distance, key, midpoint, scale};
use super::{Face, PatchMethod, SideLayers, SurfaceMesh, SurfaceOptions};
use crate::TriMesh;
use crate::bvh::Bvh;
use crate::math::{Vec3, cross, norm, sub};
use crate::quality::{
    normals_sign, quad_corners_positive, quad_quality, triangle_min_angle_deg, triangle_shape,
};
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;
use crate::volume::predicates::orient;
use std::cmp::Ordering;

/// Measurements of a generated surface mesh against the properties it must
/// have (guide 5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceCheck {
    pub points: usize,
    /// Triangles, without those that are halves of quadrilaterals and
    /// those of the layers. The measures of triangles below are of these.
    pub triangles: usize,
    /// R1: every grid point of every ridge is a mesh point at the same
    /// position, and consecutive grid points are joined by an edge.
    pub ridge_points_kept: bool,
    /// R2: largest distance to the original surface found among the
    /// points, edge middles and triangle centers of the mesh. This samples
    /// the mesh, so the true largest distance can be somewhat larger.
    pub deviation: f64,
    /// R3: smallest of the smallest angles of the triangles, in degrees.
    pub min_angle_deg: f64,
    pub mean_min_angle_deg: f64,
    /// Triangles that are almost flat: with an angle below
    /// [`FLAT_ANGLE_DEG`]. None of the required properties is against them,
    /// but few computations stand them, so that users are warned.
    pub flat_triangles: usize,
    /// R3: smallest shape measure of the triangles.
    pub min_shape: f64,
    /// R3: share of the points off the boundaries that have six edges.
    pub regular_points: f64,
    /// R4: smallest and largest edge length divided by the size field.
    pub min_size_ratio: f64,
    pub max_size_ratio: f64,
    /// R5: no edge has more than two triangles.
    pub manifold: bool,
    /// R5: neighboring triangles agree in orientation.
    pub oriented: bool,
    /// R5: pairs of triangles without a common point that cut each other.
    /// Quadrilaterals are counted as their two triangles.
    pub self_intersections: usize,
    /// R5: edges inside a patch at which the mesh is folded back, in
    /// patches where the input surface is not.
    pub folds: usize,
    /// The measures of the quadrilaterals, if there are any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quads: Option<QuadCheck>,
    /// The measures of the layers, if there are any (theory: layers 5.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<LayerCheck>,
    /// Where to look for what is counted above.
    pub places: SurfacePlaces,
}

/// A triangle with an angle below this many degrees is counted as almost
/// flat: its height is less than about a sixtieth of its longest side.
pub const FLAT_ANGLE_DEG: f64 = 1.0;

/// The most places that a check tells of one kind of thing: the first so
/// many in the order of the mesh. The counts tell how many there are.
pub const MOST_PLACES: usize = 10;

/// Where on a surface mesh to look for what its check counts: positions
/// for turning a view to, at most [`MOST_PLACES`] of a kind.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfacePlaces {
    /// The middle of the triangle with the smallest angle, if triangles
    /// were measured.
    pub min_angle: Option<Vec3>,
    /// The middles of the triangles that are almost flat, the flattest
    /// first.
    pub flat_triangles: Vec<Vec3>,
    /// The middles of the edges at which the mesh is folded back (R5).
    pub folds: Vec<Vec3>,
    /// The middles of triangles that cut another (R5), one of each pair.
    pub self_intersections: Vec<Vec3>,
    /// The middles of the quadrilaterals, of patches and of layers, with a
    /// corner whose Jacobian is not positive.
    pub not_convex: Vec<Vec3>,
}

/// Measurements of the layers along ridges (theory: layers 5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCheck {
    pub quads: usize,
    pub triangles: usize,
    /// L2 (required): quadrilaterals of the layers with a corner whose
    /// Jacobian is not positive, decided exactly.
    pub not_convex: usize,
    /// L3 (required): the most layers by which neighboring growth curves
    /// differ.
    pub max_step: u32,
    /// L5: what was made on every side of a ridge with layers, with the
    /// places where growth curves have fewer layers than their ends allow.
    pub sides: Vec<SideLayers>,
    /// L6: the smallest and the mean `q_J` of the quadrilaterals of the
    /// layers.
    pub min_scaled_jacobian: f64,
    pub mean_scaled_jacobian: f64,
    /// L6: the height of the last layer divided by the length of the edges
    /// of the outer edge, smallest and largest.
    pub min_height_ratio: f64,
    pub max_height_ratio: f64,
    /// The smallest angle of the triangles of the layers, in degrees.
    pub min_triangle_angle_deg: f64,
}
impl SurfaceCheck {
    /// Whether the properties that are required hold (guide 5.2;
    /// quad-surface-meshing 5.2, P1, P3 and P5).
    pub fn required_hold(&self) -> bool {
        self.ridge_points_kept
            && self.manifold
            && self.oriented
            && self.self_intersections == 0
            && self.folds == 0
            && self.quads.as_ref().is_none_or(|q| q.not_convex == 0)
            && self
                .layers
                .as_ref()
                .is_none_or(|l| l.not_convex == 0 && l.max_step <= 1)
    }

    /// Every face of the mesh, by kind: the triangles, those of the layers
    /// and of kept patches among them, and the quadrilaterals.
    pub fn faces(&self) -> FaceKinds {
        FaceKinds {
            triangles: self.triangles + self.layers.as_ref().map_or(0, |l| l.triangles),
            quads: self.quads.as_ref().map_or(0, |q| q.quads),
        }
    }
}

/// How many faces of each kind a surface mesh has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceKinds {
    pub triangles: usize,
    pub quads: usize,
}

impl FaceKinds {
    /// All of them.
    pub fn total(&self) -> usize {
        self.triangles + self.quads
    }
}

/// Measurements of the quadrilaterals of a surface mesh (quad-surface-meshing 5.2
/// and 6.7). The measures are those of quad-surface-meshing 1.3, against each
/// quadrilateral's own normal; that the quadrilaterals face as the
/// surface does is told by `oriented` and `folds`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuadCheck {
    pub quads: usize,
    /// P3 (required): quadrilaterals with a corner whose Jacobian is not
    /// positive, decided exactly.
    pub not_convex: usize,
    /// P8: `q_J`, `q_C` and `η`, smallest and mean.
    pub min_scaled_jacobian: f64,
    pub mean_scaled_jacobian: f64,
    pub min_condition: f64,
    pub mean_condition: f64,
    pub min_angle_quality: f64,
    pub mean_angle_quality: f64,
    /// P8: largest interior angle, in degrees.
    pub max_angle_deg: f64,
    /// P8: largest warp angle `θ_w`, in degrees.
    pub max_warp_deg: f64,
    /// P8: largest ratio of the longest to the shortest edge.
    pub max_edge_ratio: f64,
    /// P9: share of the points off the ridges with quadrilaterals only
    /// around them that have four, and the fewest and most there are at
    /// such a point (quad-surface-meshing 5.2).
    pub regular_points: f64,
    pub min_degree: usize,
    pub max_degree: usize,
    /// P9: points off the ridges with both triangles and quadrilaterals
    /// around them, whose degree is not counted.
    pub mixed_points: usize,
    /// P10, measured only: smallest and largest edge length off the
    /// ridges divided by the size field.
    pub min_size_ratio: f64,
    pub max_size_ratio: f64,
    /// The quad-dominant patches, if there are any (quad-surface-meshing 7).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominant: Option<DominantCheck>,
}

/// Measurements of the quad-dominant patches of a surface mesh
/// (quad-surface-meshing 5.2, P8 and P11).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DominantCheck {
    pub quads: usize,
    pub triangles: usize,
    /// P11: the share of the faces of these patches that are
    /// quadrilaterals.
    pub quad_share: f64,
    /// P8: the smallest angle of the triangles left in them, in degrees.
    pub min_triangle_angle_deg: f64,
}
/// Measure a mesh made by [`generate_surface`] from the same inputs.
pub fn check_surface(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
    result: &SurfaceMesh,
) -> SurfaceCheck {
    // Layers 5.2, L1: the grid points include the heights of the layers.
    let layered = super::layers::layer_grid(mesh, graph, grid, options);
    let grid = layered.as_deref().unwrap_or(grid);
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

    // Guide 5.2, R1: the grid points are where they were put, those of
    // curved ridges on their curves (6.4).
    let ridge_curved = options.curved_ridges(graph);
    let curves = super::ridge_curve::RidgeCurves::new(mesh, graph, |r| ridge_curved[r]);
    let places = curves.grid_points(mesh, graph, grid);
    let ridge_points_kept = result.ridge_points.len() == grid.len()
        && result
            .ridge_points
            .iter()
            .zip(&places)
            .all(|(points, places)| {
                points.len() == places.len()
                    && points
                        .iter()
                        .zip(places)
                        .all(|(&v, p)| out.points.get(v as usize) == Some(p))
                    && points
                        .windows(2)
                        .all(|w| w[0] == w[1] || has_edge(w[0], w[1]))
            });

    let boundary = boundary_edges(triangles.iter().copied(), &result.ridge_points);
    // The size field, as the triangles off the layers were made with: the
    // outer edges of the layers are borders (layers 6.6).
    let off_layers: Vec<([u32; 3], u32)> = {
        let mut of_layers = vec![false; out.triangles.len()];
        for &q in &result.layers.quads {
            for t in result.quads.triangles[q as usize] {
                of_layers[t as usize] = true;
            }
        }
        for &t in &result.layers.triangles {
            of_layers[t as usize] = true;
        }
        triangles
            .iter()
            .zip(&of_layers)
            .filter(|&(_, &layer)| !layer)
            .map(|(&t, _)| t)
            .collect()
    };
    let sizes = if result.layers.quads.is_empty() && result.layers.triangles.is_empty() {
        size_fields(
            &out.points,
            &triangles,
            &boundary,
            graph.patches.len(),
            options,
        )
    } else {
        let borders = boundary_edges(off_layers.iter().copied(), &result.ridge_points);
        size_fields(
            &out.points,
            &off_layers,
            &borders,
            graph.patches.len(),
            options,
        )
    };
    let mut on_boundary = vec![false; out.points.len()];
    for &(a, b) in &boundary {
        on_boundary[a as usize] = true;
        on_boundary[b as usize] = true;
    }
    let faces = result.faces();
    let face_patch = result.face_patches(&faces);

    // Guide 5.2, R2: the distance to the curved surface made from the
    // input, measured at the point of it over the nearest point of the
    // input; to the input itself where it is not curved.
    let whole = Bvh::new((0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect());
    let curved =
        super::curved::CurvedSurface::new(mesh, graph, &curves, |patch| options.is_curved(patch));
    let away = |p: Vec3| {
        whole
            .nearest_triangle(p)
            .map_or(0.0, |(q, d, t)| match curved.lift(mesh, t as usize, q) {
                Some(on) => norm(sub(p, on)),
                None => d,
            })
    };
    let mut deviation: f64 = out.points.iter().map(|&p| away(p)).fold(0.0, f64::max);
    // Every edge of the triangles samples the surface at its middle; the
    // diagonals of quadrilaterals too.
    let mut all_edges: Vec<EdgeKey> = triangles
        .iter()
        .flat_map(|&([a, b, c], _)| [key(a, b), key(b, c), key(c, a)])
        .collect();
    all_edges.sort_unstable();
    all_edges.dedup();
    for &(a, b) in &all_edges {
        let middle = midpoint(out.points[a as usize], out.points[b as usize]);
        deviation = deviation.max(away(middle));
    }
    for t in 0..out.triangles.len() {
        let corners = out.corners(t);
        let center = scale(add(add(corners[0], corners[1]), corners[2]), 1.0 / 3.0);
        deviation = deviation.max(away(center));
    }
    // The triangles of the layers where the number of layers changes: they
    // belong to the layers, whose measures are their own (layers 5.2, L6),
    // and are left out of those of the triangles.
    let mut of_layers = vec![false; out.triangles.len()];
    for &t in &result.layers.triangles {
        of_layers[t as usize] = true;
    }
    // The edges of the faces, without the diagonals of quadrilaterals,
    // with their patch and whether they are an edge of a quadrilateral
    // (or of a triangle of the layers).
    let mut face_edges: Vec<(EdgeKey, u32, bool)> = Vec::new();
    for (face, &patch) in faces.iter().zip(&face_patch) {
        match *face {
            Face::Triangle(t) => {
                let [a, b, c] = out.triangles[t as usize];
                let layer = of_layers[t as usize];
                face_edges.extend([(a, b), (b, c), (c, a)].map(|(u, v)| (key(u, v), patch, layer)));
            }
            Face::Quad(q) => {
                let c = result.quads.corners[q as usize];
                face_edges.extend((0..4).map(|k| (key(c[k], c[(k + 1) % 4]), patch, true)));
            }
        }
    }
    face_edges.sort_unstable();
    face_edges.dedup_by_key(|e| e.0);
    let (mut min_ratio, mut max_ratio) = (f64::INFINITY, 0.0f64);
    let (mut quad_min_ratio, mut quad_max_ratio) = (f64::INFINITY, 0.0f64);
    let mut edges_at = vec![0usize; out.points.len()];
    // The faces of patches kept as they are have the size and shape they
    // came with, and are left out of the measures.
    let kept = |patch: u32| options.is_kept(patch as usize);
    for &((a, b), patch, of_quad) in &face_edges {
        edges_at[a as usize] += 1;
        edges_at[b as usize] += 1;
        if !boundary.contains(&(a, b)) && !kept(patch) {
            let (pa, pb) = (out.points[a as usize], out.points[b as usize]);
            let ratio = distance(pa, pb) / sizes[patch as usize].at(midpoint(pa, pb));
            let (low, high) = if of_quad {
                (&mut quad_min_ratio, &mut quad_max_ratio)
            } else {
                (&mut min_ratio, &mut max_ratio)
            };
            *low = low.min(ratio);
            *high = high.max(ratio);
        }
    }
    let (mut min_angle, mut angle_sum, mut min_shape) = (f64::INFINITY, 0.0, f64::INFINITY);
    let mut worst_triangle = None;
    let mut flat: Vec<(f64, u32)> = Vec::new();
    let mut in_quad = vec![0usize; out.points.len()];
    let mut in_triangle = vec![false; out.points.len()];
    let (mut triangle_faces, mut measured) = (0, 0);
    // The faces of the quad-dominant patches (quad-surface-meshing 5.2).
    let dominant_patch =
        |patch: u32| options.method_of(patch as usize) == PatchMethod::QuadDominant;
    let (mut dominant_quads, mut dominant_triangles) = (0, 0);
    let mut dominant_angle = f64::INFINITY;
    for (face, &patch) in faces.iter().zip(&face_patch) {
        match *face {
            Face::Triangle(t) if of_layers[t as usize] || kept(patch) => {
                for v in out.triangles[t as usize] {
                    in_triangle[v as usize] = true;
                }
                // Triangles kept as they are count, but are not measured.
                if kept(patch) {
                    triangle_faces += 1;
                }
            }
            Face::Triangle(t) => {
                let corners = out.corners(t as usize);
                let angle = triangle_min_angle_deg(&corners);
                if angle < min_angle {
                    worst_triangle = Some(center(&corners));
                }
                if angle < FLAT_ANGLE_DEG {
                    flat.push((angle, t));
                }
                min_angle = min_angle.min(angle);
                angle_sum += angle;
                min_shape = min_shape.min(triangle_shape(&corners));
                triangle_faces += 1;
                measured += 1;
                for v in out.triangles[t as usize] {
                    in_triangle[v as usize] = true;
                }
                if dominant_patch(patch) {
                    dominant_triangles += 1;
                    dominant_angle = dominant_angle.min(angle);
                }
            }
            Face::Quad(q) => {
                for &v in &result.quads.corners[q as usize] {
                    in_quad[v as usize] += 1;
                }
                if dominant_patch(patch) {
                    dominant_quads += 1;
                }
            }
        }
    }
    let inner: Vec<usize> = (0..out.points.len())
        .filter(|&v| !on_boundary[v] && in_quad[v] == 0)
        .collect();
    let regular = inner.iter().filter(|&&v| edges_at[v] == 6).count();
    let quads = (!result.quads.corners.is_empty()).then(|| {
        // P9 counts the points with quadrilaterals only around them.
        let inner: Vec<usize> = (0..out.points.len())
            .filter(|&v| !on_boundary[v] && in_quad[v] > 0 && !in_triangle[v])
            .collect();
        let mut check = check_quads(result, &inner, &in_quad, quad_min_ratio, quad_max_ratio);
        check.mixed_points = (0..out.points.len())
            .filter(|&v| !on_boundary[v] && in_quad[v] > 0 && in_triangle[v])
            .count();
        let faces = dominant_quads + dominant_triangles;
        check.dominant = (faces > 0).then_some(DominantCheck {
            quads: dominant_quads,
            triangles: dominant_triangles,
            quad_share: dominant_quads as f64 / faces as f64,
            min_triangle_angle_deg: dominant_angle,
        });
        check
    });

    // A patch that is folded in the input may be folded in the mesh: only
    // the others are looked at (guide 5.2, R5).
    let input_folds = folds_by_patch(mesh, &graph.triangle_patch, graph.patches.len());
    let folds: Vec<EdgeKey> = fold_edges(out, &result.triangle_patch)
        .into_iter()
        .filter(|&(patch, _)| input_folds[patch as usize] == 0)
        .map(|(_, edge)| edge)
        .collect();
    let cutting = cutting_pairs(out);
    let point = |v: u32| out.points[v as usize];
    flat.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let places = SurfacePlaces {
        min_angle: worst_triangle,
        flat_triangles: (flat.iter().take(MOST_PLACES))
            .map(|&(_, t)| center(&out.corners(t as usize)))
            .collect(),
        folds: (folds.iter().take(MOST_PLACES))
            .map(|&(a, b)| midpoint(point(a), point(b)))
            .collect(),
        self_intersections: (cutting.iter().take(MOST_PLACES))
            .map(|pair| center(&out.corners(pair[0] as usize)))
            .collect(),
        not_convex: (result.quads.corners.iter())
            .map(|quad| quad.map(point))
            .filter(|corners| !quad_corners_positive(corners))
            .take(MOST_PLACES)
            .map(|corners| center(&corners))
            .collect(),
    };

    SurfaceCheck {
        points: out.points.len(),
        triangles: triangle_faces,
        ridge_points_kept,
        deviation,
        min_angle_deg: min_angle,
        mean_min_angle_deg: angle_sum / f64::from(measured.max(1)),
        flat_triangles: flat.len(),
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
        self_intersections: cutting.len(),
        folds: folds.len(),
        quads,
        layers: check_layers(result),
        places,
    }
}

/// Layers 5.2, L2, L3, L5 and L6.
fn check_layers(result: &SurfaceMesh) -> Option<LayerCheck> {
    let layers = &result.layers;
    if layers.sides.is_empty() {
        return None;
    }
    let mut not_convex = 0;
    let (mut least, mut sum) = (f64::INFINITY, 0.0);
    for &q in &layers.quads {
        let p = result.quads.corners[q as usize].map(|v| result.mesh.points[v as usize]);
        if !quad_corners_positive(&p) {
            not_convex += 1;
        }
        let jacobian = quad_quality(&p).scaled_jacobian;
        least = least.min(jacobian);
        sum += jacobian;
    }
    let ratios = layers.tops.iter().map(|&(height, along)| height / along);
    let min_triangle_angle_deg = layers
        .triangles
        .iter()
        .map(|&t| triangle_min_angle_deg(&result.mesh.corners(t as usize)))
        .fold(f64::INFINITY, f64::min);
    Some(LayerCheck {
        quads: layers.quads.len(),
        triangles: layers.triangles.len(),
        not_convex,
        max_step: layers.max_step,
        sides: layers.sides.clone(),
        min_scaled_jacobian: if layers.quads.is_empty() { 1.0 } else { least },
        mean_scaled_jacobian: if layers.quads.is_empty() {
            1.0
        } else {
            sum / layers.quads.len() as f64
        },
        min_height_ratio: ratios.clone().fold(f64::INFINITY, f64::min),
        max_height_ratio: ratios.fold(0.0, f64::max),
        min_triangle_angle_deg,
    })
}

/// quad-surface-meshing 5.2, P3, P8 to P10, over the quadrilaterals of a mesh.
/// `inner` are the points off the ridges that are corners of
/// quadrilaterals, `in_quad` the number of quadrilaterals at every point.
fn check_quads(
    result: &SurfaceMesh,
    inner: &[usize],
    in_quad: &[usize],
    min_size_ratio: f64,
    max_size_ratio: f64,
) -> QuadCheck {
    let quads = &result.quads;
    let count = quads.corners.len();
    let mut check = QuadCheck {
        quads: count,
        not_convex: 0,
        min_scaled_jacobian: f64::INFINITY,
        mean_scaled_jacobian: 0.0,
        min_condition: f64::INFINITY,
        mean_condition: 0.0,
        min_angle_quality: f64::INFINITY,
        mean_angle_quality: 0.0,
        max_angle_deg: 0.0,
        max_warp_deg: 0.0,
        max_edge_ratio: 0.0,
        regular_points: 1.0,
        min_degree: 4,
        max_degree: 4,
        mixed_points: 0,
        min_size_ratio: if max_size_ratio == 0.0 {
            1.0
        } else {
            min_size_ratio
        },
        max_size_ratio: if max_size_ratio == 0.0 {
            1.0
        } else {
            max_size_ratio
        },
        dominant: None,
    };
    for corners in &quads.corners {
        let p = corners.map(|v| result.mesh.points[v as usize]);
        if !quad_corners_positive(&p) {
            check.not_convex += 1;
        }
        let q = quad_quality(&p);
        check.min_scaled_jacobian = check.min_scaled_jacobian.min(q.scaled_jacobian);
        check.mean_scaled_jacobian += q.scaled_jacobian / count as f64;
        check.min_condition = check.min_condition.min(q.condition);
        check.mean_condition += q.condition / count as f64;
        check.min_angle_quality = check.min_angle_quality.min(q.angle_quality);
        check.mean_angle_quality += q.angle_quality / count as f64;
        check.max_angle_deg = check.max_angle_deg.max(q.max_angle_deg);
        check.max_warp_deg = check.max_warp_deg.max(q.warp_deg);
        check.max_edge_ratio = check.max_edge_ratio.max(q.edge_ratio);
    }
    if !inner.is_empty() {
        let degrees: Vec<usize> = inner.iter().map(|&v| in_quad[v]).collect();
        check.regular_points =
            degrees.iter().filter(|&&d| d == 4).count() as f64 / degrees.len() as f64;
        check.min_degree = degrees.iter().copied().min().unwrap_or(4);
        check.max_degree = degrees.iter().copied().max().unwrap_or(4);
    }
    check
}

/// For every patch, the number of edges inside it at which the surface is
/// folded back: the two triangles at the edge, taken in the same sense,
/// have normals more than a right angle apart (guide 5.2, R5). An edge
/// between two patches, on a border, or with more than two triangles is
/// not counted.
pub fn folds_by_patch(mesh: &TriMesh, triangle_patch: &[u32], patches: usize) -> Vec<usize> {
    let mut folds = vec![0; patches];
    for (patch, _) in fold_edges(mesh, triangle_patch) {
        folds[patch as usize] += 1;
    }
    folds
}

/// The edges at which the surface is folded back, each with its patch, in
/// the order of their ends (see [`folds_by_patch`]).
fn fold_edges(mesh: &TriMesh, triangle_patch: &[u32]) -> Vec<(u32, EdgeKey)> {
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
    let mut folds = Vec::new();
    for pair in sides.chunk_by(|x, y| x.0 == y.0) {
        let [(edge, forward, t), (_, other_forward, u)] = *pair else {
            continue;
        };
        let patch = triangle_patch[t as usize];
        if patch != triangle_patch[u as usize] {
            continue;
        }
        // Triangles that go around the same way pass their edge in
        // opposite directions; if these do not, one is taken reversed.
        let same_sense = forward != other_forward;
        // The sign is decided exactly (guide 6.2, "geometric decisions").
        let along = normals_sign(mesh.corners(t as usize), mesh.corners(u as usize));
        if (same_sense && along == Ordering::Less) || (!same_sense && along == Ordering::Greater) {
            folds.push((patch, edge));
        }
    }
    folds
}
/// Number of pairs of triangles that have no point in common and cut each
/// other.
pub fn self_intersections(mesh: &TriMesh) -> usize {
    cutting_pairs(mesh).len()
}

/// Those pairs, in a fixed order.
fn cutting_pairs(mesh: &TriMesh) -> Vec<[u32; 2]> {
    near_pairs(mesh, |s, t| {
        let touching = mesh.triangles[s]
            .iter()
            .any(|v| mesh.triangles[t].contains(v));
        !touching && triangles_cut(&mesh.corners(s), &mesh.corners(t))
    })
}

/// The mean of the corners of a face.
fn center<const N: usize>(corners: &[Vec3; N]) -> Vec3 {
    let sum = corners.iter().fold([0.0; 3], |sum, &p| add(sum, p));
    scale(sum, 1.0 / N as f64)
}

/// The pairs of triangles that meet anywhere but in the corners and edges
/// they share, decided exactly: also triangles with a common corner whose
/// other edges pass through each other, and triangles with a common edge
/// that lie on each other. (Triangles in one plane that share a corner
/// only are not found.)
pub fn intersecting_triangles(mesh: &TriMesh) -> Vec<[u32; 2]> {
    near_pairs(mesh, |s, t| {
        let (x, y) = (mesh.triangles[s], mesh.triangles[t]);
        let shared: Vec<u32> = x.iter().copied().filter(|v| y.contains(v)).collect();
        let point = |v: u32| mesh.points[v as usize];
        // The corners of a triangle that are not shared, as points.
        let rest = |tri: [u32; 3]| -> Vec<Vec3> {
            tri.iter()
                .filter(|v| !shared.contains(v))
                .map(|&v| point(v))
                .collect()
        };
        match shared.len() {
            0 => triangles_cut(&mesh.corners(s), &mesh.corners(t)),
            1 => {
                let (a, c) = (rest(x), rest(y));
                segment_cuts(a[0], a[1], &mesh.corners(t))
                    || segment_cuts(c[0], c[1], &mesh.corners(s))
            }
            2 => {
                let (u, v) = (point(shared[0]), point(shared[1]));
                let (a, b) = (rest(x)[0], rest(y)[0]);
                if orient(u, v, a, b) != std::cmp::Ordering::Equal {
                    return false;
                }
                // In one plane: they lie on each other when both are on
                // the same side of the common edge, which a point off the
                // plane tells.
                let normal = cross(sub(v, u), sub(a, u));
                let off = add(u, normal);
                let side = orient(u, v, off, a);
                side != std::cmp::Ordering::Equal && side == orient(u, v, off, b)
            }
            _ => true,
        }
    })
}

/// The pairs of triangles whose boxes meet and for which `cut` holds, in
/// a fixed order. Triangles are sorted into the cells of a grid by their
/// boxes, and only triangles that share a cell are compared.
fn near_pairs(mesh: &TriMesh, cut: impl Fn(usize, usize) -> bool) -> Vec<[u32; 2]> {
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
        return Vec::new();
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
    let mut found = Vec::new();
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
                if !apart && cut(s, t) {
                    found.push([s.min(t) as u32, s.max(t) as u32]);
                }
            }
        }
    }
    found.sort_unstable();
    found
}
/// Whether an edge of one triangle passes through the other.
pub(crate) fn triangles_cut(x: &[Vec3; 3], y: &[Vec3; 3]) -> bool {
    let through = |tri: &[Vec3; 3], other: &[Vec3; 3]| {
        (0..3).any(|i| segment_cuts(tri[i], tri[(i + 1) % 3], other))
    };
    through(x, y) || through(y, x)
}
/// Whether the segment from `p` to `q` meets the triangle, touching
/// included, decided exactly. A segment in the plane of the triangle does
/// not count.
///
/// The ends of the segment must not lie on the same side of the plane of
/// the triangle, and the line through the segment must pass each edge of
/// the triangle on the same side: the orientations of `p`, `q` and every
/// edge do not have opposite signs. A test in floating point numbers
/// (Möller–Trumbore) took a segment for crossing when it lay on a line
/// through a corner of the triangle and nearly in its plane, as the edges
/// of a structured grid often do.
pub(super) fn segment_cuts(p: Vec3, q: Vec3, [a, b, c]: &[Vec3; 3]) -> bool {
    use std::cmp::Ordering::{Greater, Less};
    // Both ends on one side, or both in the plane.
    if orient(*a, *b, *c, p) == orient(*a, *b, *c, q) {
        return false;
    }
    let sides = [
        orient(p, q, *a, *b),
        orient(p, q, *b, *c),
        orient(p, q, *c, *a),
    ];
    !(sides.contains(&Greater) && sides.contains(&Less))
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
                let center = [f(0, 0.37) * 2.0, f(0, 0.91) * 2.0, f(0, 1.73) * 2.0];
                mesh.points.push([
                    center[0] + f(k, 2.1) * 0.6,
                    center[1] + f(k, 3.3) * 0.6,
                    center[2] + f(k, 4.7) * 0.6,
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
        // Two triangles at the edge 0-1, going around the same way; the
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
        // Triangles that go around opposite ways are compared as if one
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

    #[test]
    fn triangles_that_share_points_and_cut_each_other_are_found() {
        let points = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.5, -1.0],
            [1.0, 0.5, 1.0],
            [0.5, 0.5, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 2.0],
        ];
        let pairs = |triangles: &[[u32; 3]]| {
            intersecting_triangles(&TriMesh {
                points: points.clone(),
                triangles: triangles.to_vec(),
            })
        };
        // A common corner, and an edge of one through the other.
        assert_eq!(pairs(&[[0, 1, 2], [0, 3, 4]]), [[0, 1]]);
        // A common corner only: nothing of one passes through the other.
        assert!(pairs(&[[0, 1, 2], [0, 7, 8]]).is_empty());
        // A common edge, in one plane: on each other, or side by side.
        assert_eq!(pairs(&[[0, 1, 2], [0, 1, 5]]), [[0, 1]]);
        assert!(pairs(&[[0, 1, 2], [1, 0, 7]]).is_empty());
        // A common edge, not in one plane.
        assert!(pairs(&[[0, 1, 2], [0, 1, 8]]).is_empty());
        // No common point.
        assert_eq!(pairs(&[[0, 1, 2], [3, 4, 6]]), [[0, 1]]);
        // The surfaces the meshes are made from do not cut themselves.
        assert!(intersecting_triangles(&cube()).is_empty());
    }

    #[test]
    fn a_segment_in_line_with_a_corner_and_nearly_in_the_plane_does_not_cut() {
        // Two triangles of a structured grid, one on a flat face and one on
        // a curved face next to it, apart from each other. The edge of the
        // first on the ridge lies on the line through a corner of the
        // second, almost in its plane; a test in floating point numbers
        // found a crossing there.
        let flat = [
            [0.9000000000000001, 0.0, 0.7],
            [1.0, 0.0, 0.7],
            [1.0, 0.0, 0.8],
        ];
        let curved = [
            [1.0, 0.0, 0.6],
            [0.9946518919810922, 0.09796466069197445, 0.5999999999999999],
            [0.9946518919810922, 0.09796466069197446, 0.7],
        ];
        assert!(!triangles_cut(&flat, &curved));
        // A segment through a triangle, and one that touches it.
        let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(segment_cuts([0.2, 0.2, -1.0], [0.2, 0.2, 1.0], &tri));
        assert!(segment_cuts([0.5, 0.5, 0.0], [0.5, 0.5, 1.0], &tri));
        assert!(!segment_cuts([0.6, 0.6, -1.0], [0.6, 0.6, 1.0], &tri));
        // In the plane: not counted.
        assert!(!segment_cuts([0.1, 0.1, 0.0], [0.2, 0.1, 0.0], &tri));
    }
}
