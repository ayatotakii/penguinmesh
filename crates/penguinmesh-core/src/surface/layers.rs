//! Layers on the surface: rows of quadrilaterals along ridges, made in a
//! patch before the rest of it is meshed. This implements the theory
//! manual `docs/theory/layers.md`, chapters 5 and 6, cited below as
//! "layers" with the section.
//!
//! The work goes in two parts. [`plan_ends`] puts the heights of the
//! layers on the ridges where layers end at corners (layers 6.2); it
//! changes the grid points, so it is done for all ridges before anything
//! else. [`build_patch`] then makes the layers of one patch (layers 6.3 to
//! 6.6): growth curves, the number of layers on each, and the outer edge
//! cut into the triangles of the patch, which leaves the rest of the
//! patch to be meshed as any other.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::curved::CurvedSurface;
use super::layer_setting::{LayerSetting, RidgeSide};
use super::ridge_curve::RidgeCurves;
use super::working_mesh::{EdgeKey, Work, area_normal, key, midpoint};
use super::{PatchMethod, SurfaceOptions};
use crate::bvh::{Bvh, Region, nearest_with_region};
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::{normals_sign, quad_corner_signs, quad_faces};
use crate::ridge::RidgeGraph;
use crate::spacing::{RidgePoints, divide_between_ends};
use crate::volume::predicates::orient;
use crate::{Error, TriMesh};

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a` with the length 1, or `None` when it has none.
fn unit(a: Vec3) -> Option<Vec3> {
    let length = norm(a);
    (length > 0.0 && length.is_finite()).then(|| scale(a, 1.0 / length))
}

/// The angle between two vectors, in radians.
fn angle_between(a: Vec3, b: Vec3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

/// Directed edges of the triangles, `((a, b), t)` for the edge from `a` to
/// `b` of triangle `t`, sorted.
fn directed_edges(triangles: impl Iterator<Item = (u32, [u32; 3])>) -> Vec<((u32, u32), u32)> {
    let mut edges: Vec<((u32, u32), u32)> = triangles
        .flat_map(|(t, [a, b, c])| [((a, b), t), ((b, c), t), ((c, a), t)])
        .collect();
    edges.sort_unstable();
    edges
}

/// The triangles with the edge from `a` to `b`.
fn with_edge(edges: &[((u32, u32), u32)], a: u32, b: u32) -> impl Iterator<Item = u32> + '_ {
    let start = edges.partition_point(|e| e.0 < (a, b));
    edges[start..]
        .iter()
        .take_while(move |e| e.0 == (a, b))
        .map(|e| e.1)
}

/// For every ridge of `graph`, the patch on its left and on its right
/// (see [`RidgeSide`]), or `None` where that side is not one patch: where
/// the surface ends at the ridge, or where more than two faces meet.
pub fn ridge_sides(mesh: &TriMesh, graph: &RidgeGraph) -> Vec<[Option<u32>; 2]> {
    let edges = directed_edges(
        mesh.triangles
            .iter()
            .enumerate()
            .map(|(t, &tri)| (t as u32, tri)),
    );
    graph
        .ridges
        .iter()
        .map(|ridge| {
            let side = |forward: bool| {
                let mut patch = None;
                for w in ridge.points.windows(2) {
                    let (a, b) = if forward { (w[0], w[1]) } else { (w[1], w[0]) };
                    let mut found = with_edge(&edges, a, b);
                    let (Some(t), None) = (found.next(), found.next()) else {
                        return None;
                    };
                    let p = graph.triangle_patch[t as usize];
                    if patch.is_some_and(|q| q != p) {
                        return None;
                    }
                    patch = Some(p);
                }
                patch
            };
            [side(true), side(false)]
        })
        .collect()
}

/// The setting of the layers on a side of a ridge, if it has any.
fn setting_of(options: &SurfaceOptions, ridge: usize, side: RidgeSide) -> Option<LayerSetting> {
    options
        .layers
        .get(ridge)
        .and_then(|layers| layers.side(side))
}

/// The patches that get layers, each with the sides of ridges that have
/// layers in it, after checking that they can (layers 5.1, 6.6).
fn layered_patches(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    options: &SurfaceOptions,
) -> Result<BTreeMap<u32, Vec<(usize, RidgeSide)>>, Error> {
    let mut patches: BTreeMap<u32, Vec<(usize, RidgeSide)>> = BTreeMap::new();
    if options.layers.iter().all(|layers| layers.is_empty()) {
        return Ok(patches);
    }
    if options.layers.len() != graph.ridges.len() {
        return Err(Error::InvalidInput(
            "the layers are not set for the ridges of this surface".into(),
        ));
    }
    let sides = ridge_sides(mesh, graph);
    for (r, ridge) in graph.ridges.iter().enumerate() {
        for side in RidgeSide::BOTH {
            let Some(setting) = setting_of(options, r, side) else {
                continue;
            };
            let refuse = |why: String| {
                Error::InvalidInput(format!(
                    "ridge {}: no layers can be made on its {side} side: {why}",
                    ridge.id
                ))
            };
            setting.check().map_err(|e| refuse(e.to_string()))?;
            let Some(patch) = sides[r][side.index()] else {
                return Err(refuse(
                    "that side is not one patch (the surface ends there, or more than two faces meet)"
                        .into(),
                ));
            };
            if options.is_kept(patch as usize) {
                return Err(refuse(format!(
                    "patch {patch} keeps its triangles as they are"
                )));
            }
            patches.entry(patch).or_default().push((r, side));
        }
    }
    Ok(patches)
}

/// The original triangles of a patch, and what the layers need of them.
struct Shape<'a> {
    mesh: &'a TriMesh,
    /// The patch's triangles, in the order of `graph.patches[patch]`,
    /// which is also the order of the search tree of the patch.
    triangles: &'a [u32],
    /// Directed edges of the triangles, with their places in `triangles`.
    edges: Vec<((u32, u32), u32)>,
    /// Edges on the border of the patch.
    border: BTreeSet<EdgeKey>,
    border_points: BTreeSet<u32>,
    /// The triangles at every point of the patch (places in `triangles`).
    around: BTreeMap<u32, Vec<u32>>,
    /// Every ridge edge of the surface, with its ridge and its place on it.
    ridge_edges: BTreeMap<EdgeKey, (usize, usize)>,
}

/// A point put on the patch (layers 6.3: "projected onto the triangles").
#[derive(Debug, Clone, Copy)]
struct Projected {
    at: Vec3,
    /// The triangle it lies on, as a place in `Shape::triangles`.
    triangle: u32,
    /// Whether it lies on the border of the patch (layers 6.4, condition 1).
    on_border: bool,
}

impl<'a> Shape<'a> {
    fn new(mesh: &'a TriMesh, graph: &'a RidgeGraph, patch: u32) -> Self {
        let triangles = &graph.patches[patch as usize].triangles[..];
        let edges = directed_edges(
            triangles
                .iter()
                .enumerate()
                .map(|(k, &t)| (k as u32, mesh.triangles[t as usize])),
        );
        let mut ridge_edges = BTreeMap::new();
        for (r, ridge) in graph.ridges.iter().enumerate() {
            for (i, w) in ridge.points.windows(2).enumerate() {
                ridge_edges.insert(key(w[0], w[1]), (r, i));
            }
        }
        let mut border = BTreeSet::new();
        let mut around: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (k, &t) in triangles.iter().enumerate() {
            let [a, b, c] = mesh.triangles[t as usize];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let across = with_edge(&edges, v, u).next().is_some();
                if !across || ridge_edges.contains_key(&key(u, v)) {
                    border.insert(key(u, v));
                }
            }
            for v in [a, b, c] {
                around.entry(v).or_default().push(k as u32);
            }
        }
        let border_points = border.iter().flat_map(|&(a, b)| [a, b]).collect();
        Shape {
            mesh,
            triangles,
            edges,
            border,
            border_points,
            around,
            ridge_edges,
        }
    }

    fn corner_ids(&self, k: u32) -> [u32; 3] {
        self.mesh.triangles[self.triangles[k as usize] as usize]
    }

    fn corners(&self, k: u32) -> [Vec3; 3] {
        self.corner_ids(k).map(|v| self.mesh.points[v as usize])
    }

    /// The triangle with the edge from `a` to `b`.
    fn half_edge(&self, a: u32, b: u32) -> Option<u32> {
        with_edge(&self.edges, a, b).next()
    }

    fn is_border(&self, a: u32, b: u32) -> bool {
        self.border.contains(&key(a, b))
    }

    /// The angle of the patch at the point `v` of its border, in radians:
    /// from the edge of the border that arrives from `from` with the
    /// patch on its left, through the triangles of the patch, to the next
    /// edge of the border, and the point that edge goes to (`None` if
    /// there is none).
    fn angle_round(&self, mut from: u32, v: u32) -> Result<(f64, Option<u32>), String> {
        let disagree = || "its triangles do not agree in orientation".to_string();
        let mut t = self.half_edge(from, v).ok_or_else(disagree)?;
        let mut angle = 0.0;
        for _ in 0..=self.around.get(&v).map_or(0, Vec::len) {
            let ids = self.corner_ids(t);
            let at = (0..3)
                .find(|&k| ids[k] == from && ids[(k + 1) % 3] == v)
                .ok_or_else(disagree)?;
            let to = ids[(at + 2) % 3];
            let pv = self.mesh.points[v as usize];
            angle += angle_between(
                sub(self.mesh.points[from as usize], pv),
                sub(self.mesh.points[to as usize], pv),
            );
            if self.is_border(v, to) {
                return Ok((angle, Some(to)));
            }
            (t, from) = (self.half_edge(to, v).ok_or_else(disagree)?, to);
        }
        Ok((angle, None))
    }

    /// Put a point on the patch (layers 6.3): the nearest point of the
    /// triangles reached from triangle `start` across edges that are not
    /// on the border of the patch, nearest first, as long as they come no
    /// further than the nearest found; and whether that point lies on the
    /// border of the patch.
    fn project_from(&self, p: Vec3, start: u32) -> Option<Projected> {
        let distance = |k: u32| {
            let (q, region) = nearest_with_region(p, &self.corners(k));
            (norm(sub(p, q)), q, region)
        };
        let mut waiting: Vec<(f64, u32)> = vec![(distance(start).0, start)];
        let mut seen = BTreeSet::from([start]);
        let mut best: Option<(f64, u32)> = None;
        while !waiting.is_empty() {
            // The nearest waiting triangle; of equally near, the first.
            let at = (0..waiting.len())
                .min_by(|&i, &j| {
                    waiting[i]
                        .0
                        .total_cmp(&waiting[j].0)
                        .then(waiting[i].1.cmp(&waiting[j].1))
                })
                .expect("one is waiting");
            let (d, k) = waiting.swap_remove(at);
            if best.is_some_and(|(least, _)| d > least) {
                break;
            }
            if best.is_none_or(|(least, _)| d < least) {
                best = Some((d, k));
            }
            let [a, b, c] = self.corner_ids(k);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if self.is_border(u, v) {
                    continue;
                }
                if let Some(next) = self.half_edge(v, u)
                    && seen.insert(next)
                {
                    waiting.push((distance(next).0, next));
                }
            }
        }
        let (_, k) = best?;
        let (at, region) = nearest_with_region(p, &self.corners(k));
        let ids = self.corner_ids(k);
        let on_border = match region {
            Region::Corner(i) => self.border_points.contains(&ids[i]),
            Region::Edge(i) => self.is_border(ids[i], ids[(i + 1) % 3]),
            Region::Face => false,
        };
        at.iter().all(|x| x.is_finite()).then_some(Projected {
            at,
            triangle: k,
            on_border,
        })
    }

    /// The normal of the patch at one of its points on a side of a ridge
    /// (layers 6.3, `n_P`): the sum of the normals of its triangles there
    /// on that side, each as long as twice its area, with the first of
    /// them. The side is walked from `u` through `v` to `w`, with the
    /// patch on its left: the triangles are those from the one on the edge
    /// from `u` to `v` around to the one on the edge from `v` to `w`. Where
    /// the patch lies on both sides of a ridge, the other side's triangles
    /// are not counted.
    fn normal_between(&self, u: u32, v: u32, w: u32) -> (Vec3, u32) {
        let mut normal = [0.0; 3];
        let Some(first) = self.half_edge(u, v) else {
            return (normal, 0);
        };
        let (mut t, mut from) = (first, u);
        for _ in 0..=self.around.get(&v).map_or(0, Vec::len) {
            normal = add(normal, area_normal(self.corners(t)));
            let ids = self.corner_ids(t);
            let Some(at) = (0..3).find(|&k| ids[k] == from && ids[(k + 1) % 3] == v) else {
                break;
            };
            let to = ids[(at + 2) % 3];
            if to == w {
                break;
            }
            let Some(across) = self.half_edge(to, v) else {
                break;
            };
            (t, from) = (across, to);
        }
        (normal, first)
    }
}

/// A side of a ridge, walked with the patch on its left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Walk {
    ridge: usize,
    forward: bool,
}

impl Walk {
    fn side(self) -> RidgeSide {
        if self.forward {
            RidgeSide::Left
        } else {
            RidgeSide::Right
        }
    }

    /// The end of its ridge it starts at: 0 for the ridge's start, 1 for
    /// its end.
    fn start_end(self) -> usize {
        if self.forward { 0 } else { 1 }
    }

    fn finish_end(self) -> usize {
        1 - self.start_end()
    }

    /// The point of the mesh it starts at: a corner of the patch.
    fn start_point(self, graph: &RidgeGraph) -> u32 {
        let points = &graph.ridges[self.ridge].points;
        points[self.start_end() * (points.len() - 1)]
    }
}

/// One loop of the border of a patch: sides of ridges one after another,
/// with the patch on their left.
struct BorderLoop {
    walks: Vec<Walk>,
    /// The angle of the patch at the corner where each side starts, in
    /// degrees (layers 6.2, `θ`); `None` for a ridge that is a loop by
    /// itself, without a corner.
    angles: Vec<Option<f64>>,
}

/// The loops of the border of a patch. Every edge of the border must be an
/// edge of a ridge, and every ridge on the border must have the patch alone
/// on that side (layers 5.1).
fn border_loops(
    shape: &Shape,
    graph: &RidgeGraph,
    sides: &[[Option<u32>; 2]],
    patch: u32,
) -> Result<Vec<BorderLoop>, String> {
    // The sides of ridges with the patch on their left.
    let mut walks = Vec::new();
    for (r, ridge_sides) in sides.iter().enumerate() {
        for (forward, side) in [(true, 0), (false, 1)] {
            if ridge_sides[side] == Some(patch) {
                walks.push(Walk { ridge: r, forward });
            }
        }
    }
    let points = |w: Walk| -> Vec<u32> {
        let mut points = graph.ridges[w.ridge].points.clone();
        if !w.forward {
            points.reverse();
        }
        points
    };
    // Every edge of the border, walked with the patch on the left, must be
    // on one of these sides.
    let mut on_walks = BTreeSet::new();
    for &w in &walks {
        for pair in points(w).windows(2) {
            on_walks.insert((pair[0], pair[1]));
        }
    }
    for (&(a, b), _) in shape.edges.iter().map(|(e, k)| (e, k)) {
        if shape.is_border(a, b) && !on_walks.contains(&(a, b)) {
            return Err(match shape.ridge_edges.get(&key(a, b)) {
                Some(&(r, _)) => format!(
                    "ridge {} does not have the patch alone on its side",
                    graph.ridges[r].id
                ),
                None => "its border is not all ridges".into(),
            });
        }
    }
    let first: BTreeMap<(u32, u32), usize> = walks
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let p = points(w);
            ((p[0], p[1]), i)
        })
        .collect();
    // Around the end of every side, through the triangles of the patch,
    // to the side that starts there (layers 6.2: the angle `θ`).
    let mut next = vec![(usize::MAX, 0.0); walks.len()];
    for (i, &w) in walks.iter().enumerate() {
        let p = points(w);
        let v = p[p.len() - 1];
        let (angle, to): (f64, Option<u32>) = shape.angle_round(p[p.len() - 2], v)?;
        let found = to.map(|to| (v, to));
        let start = found.and_then(|edge| first.get(&edge).copied());
        let Some(start) = start else {
            return Err(format!(
                "its border cannot be followed around point {v} of the surface"
            ));
        };
        next[i] = (start, angle.to_degrees());
    }
    let mut used = vec![false; walks.len()];
    let mut loops = Vec::new();
    for begin in 0..walks.len() {
        if used[begin] {
            continue;
        }
        let mut members = Vec::new();
        let mut i = begin;
        while !used[i] {
            used[i] = true;
            members.push(i);
            i = next[i].0;
        }
        if i != begin {
            return Err("its border does not close into loops".into());
        }
        // The angle at the start of a side is found from the side before it.
        let angles = (0..members.len())
            .map(|m| {
                let before = members[(m + members.len() - 1) % members.len()];
                let w = walks[members[m]];
                let lone = members.len() == 1 && graph.ridges[w.ridge].corners.is_none();
                (!lone).then_some(next[before].1)
            })
            .collect();
        loops.push(BorderLoop {
            walks: members.iter().map(|&m| walks[m]).collect(),
            angles,
        });
    }
    Ok(loops)
}

/// How the layers end at a corner of the border of a patch (layers 6.2,
/// 6.3), between the side that arrives at it and the side that leaves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    /// Neither side has layers.
    Nothing,
    /// One side has layers, which go down to none at the corner.
    Taper { arriving: bool },
    /// Both sides have layers, and one growth curve leaves the corner
    /// between them.
    Bisector,
    /// One side has layers, which end against the other: the grid points
    /// of the other next to the corner are at the heights of the layers.
    Against { owner_arriving: bool },
    /// Both sides have layers, which meet in a block of quadrilaterals,
    /// computed from the owner's side.
    Block { owner_arriving: bool },
}

impl Ending {
    /// Layers 6.2 and 6.3: how the layers end at a corner of angle
    /// `angle`, with the settings and the numbers of the arriving and the
    /// leaving side. They end along the other side as `set` says (layers
    /// 5.1, input 7), else from `180 - end_angle` up to `end_angle` (`θ_c`). In a structured grid
    /// (`grid`) they end along it at every corner, whatever its angle
    /// (layers 6.6). Tells why where it is set so that it cannot be.
    fn at(
        angle: f64,
        end_angle: f64,
        grid: bool,
        set: Option<bool>,
        arriving: (Option<LayerSetting>, u32),
        leaving: (Option<LayerSetting>, u32),
    ) -> Result<Ending, String> {
        let layered = arriving.0.is_some() || leaving.0.is_some();
        let (a, b) = (arriving.1, leaving.1);
        match set {
            Some(true) if layered && angle >= 180.0 => {
                return Err(format!(
                    "cannot have the layers end along the ridge beside them at the corner of \
                     ridges {a} and {b}, as it is set: the patch has an angle of {angle:.1} \
                     degrees there, and at 180 or more it does not turn towards the layers"
                ));
            }
            Some(false) if layered && grid => {
                return Err(format!(
                    "cannot have the layers not end along the ridge beside them at the corner \
                     of ridges {a} and {b}, as it is set: a structured grid cannot have fewer \
                     layers there"
                ));
            }
            _ => {}
        }
        let inward = ends_along(angle, end_angle, grid, set);
        Ok(match (arriving.0.is_some(), leaving.0.is_some(), inward) {
            (false, false, _) => Ending::Nothing,
            (true, false, false) => Ending::Taper { arriving: true },
            (false, true, false) => Ending::Taper { arriving: false },
            (true, true, false) => Ending::Bisector,
            (true, false, true) => Ending::Against {
                owner_arriving: true,
            },
            (false, true, true) => Ending::Against {
                owner_arriving: false,
            },
            // Layers 6.3: the block is computed from the ridge of the
            // smaller number.
            (true, true, true) => Ending::Block {
                owner_arriving: arriving.1 <= leaving.1,
            },
        })
    }
}

/// Layers 6.2: whether the layers end along the ridge beside them at a
/// corner of angle `angle` (degrees): as `set` says, else in a structured
/// grid (`grid`) always, else from `180 - end_angle` up to `end_angle`
/// (`θ_c`): where the slope of the end, `cot θ`, is no steeper than at
/// `θ_c`.
fn ends_along(angle: f64, end_angle: f64, grid: bool, set: Option<bool>) -> bool {
    set.unwrap_or(grid || (180.0 - end_angle <= angle && angle <= end_angle))
}

/// A corner of a patch where layers along ridges end (layers 6.2), as
/// the window and `pmesh ridges` tell of it.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchCorner {
    /// The corner, a point of the mesh.
    pub point: u32,
    pub patch: u32,
    /// The angle of the patch at the corner, `θ`, in degrees.
    pub angle: f64,
    /// The ridges that meet there along the border of the patch, by their
    /// place in the graph: the one that arrives and the one that leaves.
    pub ridges: [usize; 2],
    /// Whether each of them has layers on the side of the patch.
    pub layered: [bool; 2],
    /// How the layers end there as it is set (layers 5.1, input 7):
    /// along the ridge beside them, or not; `None` where the angle decides.
    pub set: Option<bool>,
    /// Whether the layers end along the ridge beside them.
    pub along: bool,
}

/// The corners of patches where layers along ridges end, in the order of
/// the patches and of their borders. A patch that cannot have its layers
/// is left out: making the layers tells why.
pub fn patch_corners(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    options: &SurfaceOptions,
) -> Vec<PatchCorner> {
    let Ok(layered) = layered_patches(mesh, graph, options) else {
        return Vec::new();
    };
    let sides = ridge_sides(mesh, graph);
    let mut found = Vec::new();
    for &patch in layered.keys() {
        let shape = Shape::new(mesh, graph, patch);
        let Ok(loops) = border_loops(&shape, graph, &sides, patch) else {
            continue;
        };
        let grid = options.method_of(patch as usize) == PatchMethod::StructuredQuads;
        for border in &loops {
            let n = border.walks.len();
            for (s, angle) in border.angles.iter().enumerate() {
                let Some(angle) = *angle else { continue };
                let (a, b) = (border.walks[(s + n - 1) % n], border.walks[s]);
                let layered = [
                    setting_of(options, a.ridge, a.side()).is_some(),
                    setting_of(options, b.ridge, b.side()).is_some(),
                ];
                if layered == [false, false] {
                    continue;
                }
                let point = b.start_point(graph);
                let set = options.corner_ends.get(&(point, patch)).copied();
                found.push(PatchCorner {
                    point,
                    patch,
                    angle,
                    ridges: [a.ridge, b.ridge],
                    layered,
                    set,
                    along: ends_along(angle, options.layer_end_angle_deg, grid, set),
                });
            }
        }
    }
    found
}

/// Layers 6.3: the tilt of every layer of the layers on a side of a ridge
/// (0 for its left) at an end of the ridge (0 for its start) where they
/// end against the ridge beside.
pub(super) type Tilts = BTreeMap<(usize, usize, usize), Vec<f64>>;

/// The grid points of the ridges with the heights of the layers put in
/// where layers end at corners (layers 6.2), and how many heights each
/// ridge got at its start and at its end.
pub(super) struct LayerGrid {
    pub grid: Vec<RidgePoints>,
    pub placed: Vec<[usize; 2]>,
    /// The tilts of the layers where they end against a ridge (layers
    /// 6.3).
    pub tilts: Tilts,
    /// The patches with layers.
    pub patches: Vec<u32>,
}

/// Layers 6.2: the heights of the layers put on the ridges at the corners
/// where layers end against them.
pub(super) fn plan_ends(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> Result<LayerGrid, Error> {
    let layered = layered_patches(mesh, graph, options)?;
    let mut out = LayerGrid {
        grid: grid.to_vec(),
        placed: vec![[0, 0]; graph.ridges.len()],
        tilts: Tilts::new(),
        patches: Vec::new(),
    };
    if layered.is_empty() {
        return Ok(out);
    }
    // (ridge, end) -> (the setting whose heights go on it, the ridge it is
    // of, how the ridge climbs above that one)
    let mut ends: BTreeMap<(usize, usize), (LayerSetting, u32, Climb)> = BTreeMap::new();
    // The ends whose heights are the layers of a structured grid, with the
    // patch: all of them must fit (layers 6.6).
    let mut of_grids: BTreeMap<(usize, usize), (u32, u32)> = BTreeMap::new();
    for meeting in layer_ends(mesh, graph, Some(grid), options, layered.keys().copied())? {
        out.tilts.insert(
            (meeting.ridge, meeting.side.index(), meeting.own_end),
            meeting.climb.tilts(&meeting.setting),
        );
        if let Some(patch) = meeting.grid {
            // Layers 6.6: at 180 degrees or more there is no place at the
            // heights of the layers on the ridge beside.
            if meeting.sine.partial_cmp(&0.0) != Some(Ordering::Greater) {
                return Err(Error::Patches(vec![(
                    patch,
                    format!(
                        "cannot have its layers as a structured grid: ridges {} and {} meet \
                         at 180 degrees or more, where the layers of one cannot end on the \
                         other",
                        graph.ridges[meeting.ridge].id, graph.ridges[meeting.on].id
                    ),
                )]));
            }
            let most = of_grids
                .entry((meeting.on, meeting.end))
                .or_insert((patch, 0));
            most.1 = most.1.max(meeting.setting.layers);
        }
        let id = graph.ridges[meeting.ridge].id;
        let setting = meeting.setting;
        match ends.get_mut(&(meeting.on, meeting.end)) {
            // Layers 6.2: layers from both sides of a ridge that differ in
            // their number only share the places of the one with more, or
            // of the patch that comes first.
            Some((old, old_id, old_climb))
                if old.first_height == setting.first_height && old.growth == setting.growth =>
            {
                if setting.layers > old.layers {
                    (*old, *old_id, *old_climb) = (setting, id, meeting.climb);
                }
            }
            Some((_, old_id, _)) => {
                return Err(Error::InvalidInput(format!(
                    "the layers of ridges {old_id} and {id} end on the same end of ridge {} \
                     with different first heights or growths; give them the same",
                    graph.ridges[meeting.on].id
                )));
            }
            None => {
                ends.insert((meeting.on, meeting.end), (setting, id, meeting.climb));
            }
        }
    }
    out.patches = layered.keys().copied().collect();
    // Layers 6.2: the heights from the two ends must leave the ridge
    // between them; the higher end gives way, one height at a time.
    for r in 0..graph.ridges.len() {
        // Layers 6.2: the points go where the ridge is s_k high above the
        // ridge with the layers.
        let heights = |end: usize| {
            ends.get(&(r, end)).map(|(setting, _, climb)| {
                climb
                    .places(&setting.distances()[1..])
                    .into_iter()
                    .map(|(distance, _)| distance)
                    .collect::<Vec<f64>>()
            })
        };
        let (start, end) = (heights(0), heights(1));
        if start.is_none() && end.is_none() {
            continue;
        }
        let (mut start, mut end) = (start.unwrap_or_default(), end.unwrap_or_default());
        let length = graph.ridges[r].length(mesh);
        loop {
            let (a, b) = (
                start.last().copied().unwrap_or(0.0),
                end.last().copied().unwrap_or(0.0),
            );
            if a + b < length {
                break;
            }
            match a.partial_cmp(&b) {
                Some(Ordering::Greater) => {
                    start.pop();
                }
                Some(Ordering::Less) => {
                    end.pop();
                }
                _ => {
                    start.pop();
                    end.pop();
                }
            }
        }
        out.placed[r] = [start.len(), end.len()];
        // Layers 6.6: a grid cannot have fewer layers in places.
        for (e, kept) in [(0, start.len()), (1, end.len())] {
            if let Some(&(patch, layers)) = of_grids.get(&(r, e))
                && kept < layers as usize
            {
                return Err(Error::Patches(vec![(
                    patch,
                    format!(
                        "cannot have its layers as a structured grid: ridge {} is too short \
                         for the {} on it, with what ends on its other end; a grid cannot \
                         have fewer layers in places",
                        graph.ridges[r].id,
                        match layers {
                            1 => "1 layer that ends".to_string(),
                            n => format!("{n} layers that end"),
                        }
                    ),
                )]));
            }
        }
        if start.is_empty() && end.is_empty() {
            continue;
        }
        let Some(division) = grid[r].division else {
            return Err(Error::InvalidInput(format!(
                "ridge {} keeps its own points, so layers cannot end on it",
                graph.ridges[r].id
            )));
        };
        let line: Vec<Vec3> = graph.ridges[r]
            .points
            .iter()
            .map(|&v| mesh.points[v as usize])
            .collect();
        out.grid[r] = divide_between_ends(&line, &division, &start, &end);
    }
    Ok(out)
}

/// Layers 6.2: how the ridge beside a ridge with layers leaves their
/// corner, measured along it: at the corner and after each of its edges,
/// the distance along it, the height `H` above the base of the ridge with
/// the layers, the shift `A` along that base, and where it is in the
/// plane the patch is unfolded into, along the base and square to it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Climb {
    marks: Vec<[f64; 5]>,
    /// The curvature of the base, 0 for a line.
    kappa: f64,
    /// Whether the shift is counted along the base as it is, or the other
    /// way.
    forward: bool,
}

impl Climb {
    /// Layers 6.2: the climb of the ridge through the points `beside`
    /// above the ridge with the layers through the points `own`, both from
    /// their corner on, where the patch has the angle `theta` (degrees).
    /// `own_left` tells whether the patch is on the left of `own` as it is
    /// given (the side with the layers then leaves the corner); it is on
    /// the other hand of `beside`. `first` is the first grid point of the
    /// ridge with the layers after the corner: the edge of `own` it lies
    /// on, and where. For a ridge that is a curve, `bend` is the angle of
    /// its curve at the corner to its first edge, towards the patch, and
    /// the curvature of the curve there across it in the patch, positive
    /// away from the patch. The climb is followed until it is `reach`
    /// high.
    fn of(
        shape: &Shape,
        theta: f64,
        (own, own_left): (&[u32], bool),
        first: (usize, Vec3),
        bend: Option<(f64, f64)>,
        beside: &[u32],
        reach: f64,
    ) -> Climb {
        // Layers 6.2, the base: along the curve of a ridge that is a
        // curve; else towards the first grid point, the direction its
        // growth curves are measured from (layers 6.3).
        let to_first = unfold(shape, own, own_left, first.0 + 1);
        let kappa = bend.map_or(0.0, |(_, kappa)| kappa);
        let turned = match (bend, to_first.get(first.0)) {
            (Some((turned, _)), _) => turned,
            (None, Some(&(_, [x, y], direction))) => {
                let rest = norm(sub(first.1, shape.mesh.points[own[first.0] as usize]));
                (y + rest * direction.sin()).atan2(x + rest * direction.cos())
            }
            (None, None) => 0.0,
        };
        // The angle of the first edge of the ridge beside to that
        // direction, with the patch unfolded into a plane.
        let psi = theta.to_radians() - turned;
        let (sin, cos) = psi.sin_cos();
        let mut climb = Climb {
            marks: Vec::new(),
            kappa,
            forward: own_left,
        };
        for (distance, [x, y], _) in unfold(shape, beside, !own_left, usize::MAX) {
            let (bx, by) = (x * cos + y * sin, x * sin - y * cos);
            let (height, along) = from_base(bx, by, kappa);
            // Past the center of the circle of the base, the layers do
            // not come to the ridge beside.
            if !height.is_finite() {
                break;
            }
            let shift = if own_left { along } else { -along };
            climb.marks.push([distance, height, shift, bx, by]);
            if height >= reach {
                break;
            }
        }
        climb
    }

    /// Where the ridge first comes to each of the `heights`, which
    /// increase: the distance along it and the shift there. The heights
    /// from the first that it does not come to are left out.
    fn places(&self, heights: &[f64]) -> Vec<(f64, f64)> {
        let mut places = Vec::with_capacity(heights.len());
        let mut i = 0;
        for &height in heights {
            while i + 1 < self.marks.len() && self.marks[i + 1][1] < height {
                i += 1;
            }
            let (Some(low), Some(high)) = (self.marks.get(i), self.marks.get(i + 1)) else {
                break;
            };
            let part = (height - low[1]) / (high[1] - low[1]);
            if self.kappa == 0.0 {
                places.push((
                    low[0] + (high[0] - low[0]) * part,
                    low[2] + (high[2] - low[2]) * part,
                ));
                continue;
            }
            // Over a circle the height does not grow evenly along an
            // edge: the edge reaches it where it meets the circle of that
            // height about the center of the base.
            let part = self.meeting(low, high, height).unwrap_or(part);
            let (x, y) = (
                low[3] + (high[3] - low[3]) * part,
                low[4] + (high[4] - low[4]) * part,
            );
            let along = from_base(x, y, self.kappa).1;
            places.push((
                low[0] + (high[0] - low[0]) * part,
                if self.forward { along } else { -along },
            ));
        }
        places
    }

    /// Where between the marks `low` and `high`, as a share of the way,
    /// the height over the circle of the base is first `height`: where the
    /// edge meets the circle of radius `(1 + kappa height) / kappa` about
    /// its center, `(0, -1 / kappa)`.
    fn meeting(&self, low: &[f64; 5], high: &[f64; 5], height: f64) -> Option<f64> {
        let k = self.kappa;
        let (px, py) = (low[3], low[4] + 1.0 / k);
        let (dx, dy) = (high[3] - low[3], high[4] - low[4]);
        let radius = (1.0 + k * height) / k;
        let a = dx * dx + dy * dy;
        let b = 2.0 * (dx * px + dy * py);
        let c = px * px + py * py - radius * radius;
        let room = b * b - 4.0 * a * c;
        if a == 0.0 || room < 0.0 {
            return None;
        }
        let root = room.sqrt();
        [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
            .into_iter()
            .filter(|t| (0.0..=1.0).contains(t))
            .reduce(f64::min)
    }

    /// Layers 6.3: the tilt of each layer at this end of the ridge with
    /// the layers of `setting`: the shift of the ridge beside over that
    /// layer for every unit of its height. A layer that the ridge beside
    /// does not come to has the tilt of the last that it does.
    fn tilts(&self, setting: &LayerSetting) -> Vec<f64> {
        let heights = setting.distances();
        let places = self.places(&heights[1..]);
        let mut tilts = Vec::with_capacity(setting.layers as usize);
        let mut before = 0.0;
        for k in 1..=setting.layers as usize {
            let tilt = match places.get(k - 1) {
                Some(&(_, shift)) => {
                    let tilt = (shift - before) / (heights[k] - heights[k - 1]);
                    before = shift;
                    tilt
                }
                None => tilts.last().copied().unwrap_or(0.0),
            };
            tilts.push(if tilt.is_finite() { tilt } else { 0.0 });
        }
        tilts
    }
}

/// A place where the layers on a side of a ridge end against another
/// ridge at an inward corner, and put their heights on it (layers 6.2).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerEnd {
    /// The ridge with the layers, the side they are on, and the end of
    /// the ridge they end at: 0 for its start.
    pub ridge: usize,
    pub side: RidgeSide,
    pub own_end: usize,
    pub setting: LayerSetting,
    /// The ridge the heights go on, and which end of it: 0 for its start.
    pub on: usize,
    pub end: usize,
    /// The sine of the angle of the corner, `sin θ`.
    pub sine: f64,
    /// How the ridge the heights go on climbs above the ridge with the
    /// layers: the points go where it is `s_k` high (layers 6.2).
    pub climb: Climb,
    /// The patch of the layers if it is a structured grid, which cannot
    /// have fewer layers in places (layers 6.6).
    pub grid: Option<u32>,
}

/// The points of the ridge of a side, as the side walks it.
fn walked(graph: &RidgeGraph, walk: Walk) -> Vec<u32> {
    let mut points = graph.ridges[walk.ridge].points.clone();
    if !walk.forward {
        points.reverse();
    }
    points
}

/// Layers 6.2: a line along the border of a patch, unfolded into a plane
/// with the triangles of the patch beside it. For each of its `points`
/// (at most the first `most + 1`): the distance along the line, the place
/// in the plane, and the direction of the edge that leaves the point. The
/// first point is at the origin and the first edge goes along x; y is
/// towards the patch, which is on the left of the line if `left`. The
/// line turns at a point by how much the angle of the patch there is
/// short of 180 degrees.
fn unfold(shape: &Shape, points: &[u32], left: bool, most: usize) -> Vec<(f64, [f64; 2], f64)> {
    let at = |v: u32| shape.mesh.points[v as usize];
    let mut marks = Vec::new();
    let (mut distance, mut place, mut direction) = (0.0, [0.0, 0.0], 0.0);
    for i in 0..points.len().min(most.saturating_add(1)) {
        if i > 0 {
            let length = norm(sub(at(points[i]), at(points[i - 1])));
            distance += length;
            place = [
                place[0] + length * f64::cos(direction),
                place[1] + length * f64::sin(direction),
            ];
            if i + 1 < points.len() {
                let round = if left {
                    shape.angle_round(points[i - 1], points[i])
                } else {
                    shape.angle_round(points[i + 1], points[i])
                };
                let Ok((angle, _)) = round else {
                    marks.push((distance, place, direction));
                    break;
                };
                direction += std::f64::consts::PI - angle;
            }
        }
        marks.push((distance, place, direction));
    }
    marks
}

/// Layers 6.2: the climb of the side `beside` above the side `layered`
/// with the layers of `setting`, at the corner of the angle `theta` where
/// `layered` arrives if `arriving`, and leaves otherwise. `grid` has the
/// grid points of the ridges as they are divided, without the heights of
/// layers, and `curves` the curves of the curved ridges (guide 6.4).
fn climb_of(
    shape: &Shape,
    graph: &RidgeGraph,
    (grid, curves): (&[RidgePoints], &RidgeCurves),
    theta: f64,
    (layered, arriving): (Walk, bool),
    setting: &LayerSetting,
    beside: Walk,
) -> Climb {
    let (mut own, mut other) = (walked(graph, layered), walked(graph, beside));
    if arriving {
        own.reverse();
    } else {
        other.reverse();
    }
    // The first grid point of the ridge after the corner, and the edge of
    // `own` it lies on.
    let points = &grid[layered.ridge];
    let end = if arriving {
        layered.finish_end()
    } else {
        layered.start_end()
    };
    let edges = own.len() - 1;
    let first = match (points.points.len(), end) {
        (0 | 1, _) => (0, shape.mesh.points[own[0] as usize]),
        (_, 0) => (points.segments[1].min(edges - 1), points.points[1]),
        (n, _) => (
            (edges - 1).saturating_sub(points.segments[n - 2]),
            points.points[n - 2],
        ),
    };
    Climb::of(
        shape,
        theta,
        (&own, !arriving),
        first,
        bend_at(shape, curves, &own, !arriving),
        &other,
        setting.total(),
    )
}

/// Layers 6.2: for a ridge that is a curve (guide 6.4), walked as `own`
/// from a corner, with the patch on its left if `left`: the angle of its
/// curve at the corner to its first edge, towards the patch, and the
/// curvature of the curve there across it in the plane of the patch,
/// positive away from the patch. `None` for a ridge that stays straight.
fn bend_at(shape: &Shape, curves: &RidgeCurves, own: &[u32], left: bool) -> Option<(f64, f64)> {
    let (&v, &w) = (own.first()?, own.get(1)?);
    let [c1, c2] = curves.edge(v, w)?;
    let at = |p: u32| shape.mesh.points[p as usize];
    let (pv, pw) = (at(v), at(w));
    // The triangle of the patch on the first edge, and its normal.
    let k = if left {
        shape.half_edge(v, w)
    } else {
        shape.half_edge(w, v)
    }?;
    let n = unit(area_normal(shape.corners(k)))?;
    // In the plane of the patch, square to a direction, towards the patch.
    let towards = |d: Vec3| unit(if left { cross(n, d) } else { cross(d, n) });
    let edge = unit(sub(pw, pv))?;
    // The curve over the edge, B(t), at t = 0: B' = 3 (c1 - v) and
    // B'' = 6 (v - 2 c1 + c2).
    let first = scale(sub(c1, pv), 3.0);
    let second = scale(add(sub(pv, scale(c1, 2.0)), c2), 6.0);
    let tangent = unit(first)?;
    let turned = dot(tangent, towards(edge)?).atan2(dot(tangent, edge));
    let bent = sub(second, scale(tangent, dot(second, tangent)));
    let kappa = -dot(bent, towards(tangent)?) / dot(first, first);
    Some((turned, kappa))
}

/// Layers 6.2: the height `H` over the base, a line or a circle of the
/// curvature `kappa` through the corner, of the point at `x` along its
/// direction and `y` square to it towards the patch, and its shift `A`
/// along the base. Without curvature, `y` and `x` themselves. Past the
/// center of the circle the height is not finite.
fn from_base(x: f64, y: f64, kappa: f64) -> (f64, f64) {
    if kappa == 0.0 {
        return (y, x);
    }
    let across = 1.0 + kappa * y;
    if across <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    // (sqrt((kx)^2 + (1 + ky)^2) - 1) / k, written so that it stays
    // exact as k goes to 0.
    let grows = 2.0 * y + kappa * (x * x + y * y);
    let height = grows / ((1.0 + kappa * grows).sqrt() + 1.0);
    (height, (kappa * x).atan2(across) / kappa)
}

/// Layers 6.2: every place where the layers of the `patches` end against a
/// ridge at an inward corner, in the order of the patches and of their
/// borders.
fn layer_ends(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    divided: Option<&[RidgePoints]>,
    options: &SurfaceOptions,
    patches: impl Iterator<Item = u32>,
) -> Result<Vec<LayerEnd>, Error> {
    let sides = ridge_sides(mesh, graph);
    // Layers 6.2: the base of a ridge that is a curve is a circle.
    let curved_ridges = options.curved_ridges(graph);
    let curves = RidgeCurves::new(mesh, graph, |r| curved_ridges[r]);
    let mut found = Vec::new();
    for patch in patches {
        let shape = Shape::new(mesh, graph, patch);
        let loops = border_loops(&shape, graph, &sides, patch)
            .map_err(|why| Error::Patches(vec![(patch, format!("cannot have layers: {why}"))]))?;
        let grid =
            (options.method_of(patch as usize) == PatchMethod::StructuredQuads).then_some(patch);
        for border in &loops {
            let n = border.walks.len();
            for (s, angle) in border.angles.iter().enumerate() {
                let Some(angle) = *angle else { continue };
                let (a, b) = (border.walks[(s + n - 1) % n], border.walks[s]);
                let (la, lb) = (
                    setting_of(options, a.ridge, a.side()),
                    setting_of(options, b.ridge, b.side()),
                );
                let set = options.corner_ends.get(&(b.start_point(graph), patch));
                let ending = Ending::at(
                    angle,
                    options.layer_end_angle_deg,
                    grid.is_some(),
                    set.copied(),
                    (la, graph.ridges[a.ridge].id),
                    (lb, graph.ridges[b.ridge].id),
                )
                .map_err(|why| Error::Patches(vec![(patch, why)]))?;
                let sine = angle.to_radians().sin();
                if let Ending::Against { owner_arriving } | Ending::Block { owner_arriving } =
                    ending
                {
                    let block = matches!(ending, Ending::Block { .. });
                    let climb = |layered: (Walk, bool), setting: &LayerSetting, beside: Walk| {
                        divided.map_or_else(Climb::default, |divided| {
                            climb_of(
                                &shape,
                                graph,
                                (divided, &curves),
                                angle,
                                layered,
                                setting,
                                beside,
                            )
                        })
                    };
                    if owner_arriving || block {
                        let setting = la.expect("layered");
                        found.push(LayerEnd {
                            ridge: a.ridge,
                            side: a.side(),
                            own_end: a.finish_end(),
                            setting,
                            on: b.ridge,
                            end: b.start_end(),
                            sine,
                            climb: climb((a, true), &setting, b),
                            grid,
                        });
                    }
                    if !owner_arriving || block {
                        let setting = lb.expect("layered");
                        found.push(LayerEnd {
                            ridge: b.ridge,
                            side: b.side(),
                            own_end: b.start_end(),
                            setting,
                            on: a.ridge,
                            end: a.finish_end(),
                            sine,
                            climb: climb((b, false), &setting, a),
                            grid,
                        });
                    }
                }
            }
        }
    }
    Ok(found)
}

/// The sides of ridges whose layers end on the same end of a ridge as the
/// layers of `side` do, from either side of it (layers 6.2): their first
/// heights and growths must be the same.
pub fn meeting_layers(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    options: &SurfaceOptions,
    side: (usize, RidgeSide),
) -> Result<Vec<(usize, RidgeSide)>, Error> {
    meeting_layers_of(mesh, graph, options, &[side])
}

/// As [`meeting_layers`], for the layers of several sides: the sides
/// that are not among `sides` whose layers end on the same end of a ridge
/// as the layers of one of `sides` do. Those that meet the first of
/// `sides` come first, each lot by ridge and side.
pub fn meeting_layers_of(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    options: &SurfaceOptions,
    sides: &[(usize, RidgeSide)],
) -> Result<Vec<(usize, RidgeSide)>, Error> {
    let layered = layered_patches(mesh, graph, options)?;
    let ends = layer_ends(mesh, graph, None, options, layered.keys().copied())?;
    let mut found: Vec<(usize, RidgeSide)> = Vec::new();
    for &side in sides {
        let places: Vec<(usize, usize)> = ends
            .iter()
            .filter(|e| (e.ridge, e.side) == side)
            .map(|e| (e.on, e.end))
            .collect();
        let mut met: Vec<(usize, RidgeSide)> = ends
            .iter()
            .filter(|e| places.contains(&(e.on, e.end)))
            .map(|e| (e.ridge, e.side))
            .filter(|other| !sides.contains(other) && !found.contains(other))
            .collect();
        met.sort_by_key(|&(ridge, side)| (ridge, side.index()));
        met.dedup();
        found.extend(met);
    }
    Ok(found)
}

/// The grid points of the ridges of `graph` with the heights of the
/// layers of `options` put in where layers end against ridges at corners
/// (theory: layers 6.2). Without layers, they are `grid` as it is.
pub fn layer_grid(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> Result<Vec<RidgePoints>, Error> {
    Ok(plan_ends(mesh, graph, grid, options)?.grid)
}

/// A grid point on the border of a patch, as a side walks along it.
#[derive(Debug, Clone, Copy)]
struct GridPoint {
    /// Where its growth curve starts (layers 6.3).
    at: Vec3,
    /// Where it is on the curve of a curved ridge (guide 6.4), else where
    /// it is: the growth curves beside it take their directions from it
    /// (layers 6.3).
    toward: Vec3,
    /// On the curve of a curved ridge, its curvature vector there; `None`
    /// on an edge that stays straight (guide 6.4). A growth curve that
    /// leans turns with it (layers 6.3).
    bend: Option<Vec3>,
    /// The point of the mesh being made.
    global: u32,
    /// The normal of the patch there (`n_P`, layers 6.3), of any length.
    normal: Vec3,
    /// A triangle of the patch at the point.
    triangle: u32,
}

/// A growth curve, by where it starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CurveKey {
    /// From grid point `i` inside side `s` of loop `l`.
    Normal { l: usize, s: usize, i: usize },
    /// From the corner where side `s` of loop `l` starts.
    Corner { l: usize, s: usize },
    /// In the block at that corner, from the owner's grid point `j ≥ 1`.
    Owner { l: usize, s: usize, j: usize },
    /// In the block at that corner, from the other side's grid point `k`.
    Other { l: usize, s: usize, k: usize },
}

/// A point of the layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PointKey {
    /// A grid point, as a point of the mesh being made.
    Grid(u32),
    /// Layer `k` of a growth curve.
    Curve(CurveKey, usize),
    /// `b_jk` of the block at the corner where side `s` of loop `l` starts.
    Block {
        l: usize,
        s: usize,
        j: usize,
        k: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct CurvePoint {
    /// Where it is on the triangles of the patch, until the surface mesh
    /// goes onto the curved surface (guide 6.4, step 4).
    at: Vec3,
    /// Where it is on the curved surface: where `at` goes then (layers
    /// 6.3).
    lifted: Vec3,
    key: PointKey,
    /// The triangle of the patch it lies on.
    triangle: u32,
}

/// A growth curve: its points from the border outwards, and the most
/// layers it can have by layers 6.4, condition 1.
#[derive(Debug, Clone)]
struct Curve {
    points: Vec<CurvePoint>,
    max: usize,
}

/// The block at a corner (layers 6.3): `b[j][k]`, `j` along the owner's
/// side and `k` along the other's.
#[derive(Debug, Clone)]
struct BlockGrid {
    b: Vec<Vec<CurvePoint>>,
    /// The most layers of the owner's curve from `r_j` and of the other's
    /// curve from `q_k`.
    owner_max: Vec<usize>,
    other_max: Vec<usize>,
}

/// What the number of layers of a curve is tied to (layers 6.4, the block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tie {
    Own,
    /// The rows `α` of the block at a corner `(l, s)`.
    Alpha(usize, usize),
    /// The columns `β`.
    Beta(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Item {
    key: CurveKey,
    tie: Tie,
    run: usize,
}

/// The growth curves of a loop in order, and whether the last is joined
/// to the first.
struct Sequence {
    items: Vec<Item>,
    closed: bool,
}

impl Sequence {
    /// The pairs of neighboring curves that make layers together.
    fn pairs(&self) -> Vec<(Item, Item)> {
        let mut pairs: Vec<(Item, Item)> = self
            .items
            .windows(2)
            .filter(|w| w[0].run == w[1].run)
            .map(|w| (w[0], w[1]))
            .collect();
        if self.closed && self.items.len() > 1 {
            pairs.push((self.items[self.items.len() - 1], self.items[0]));
        }
        pairs
    }
}

/// The numbers of layers: of every curve by itself, and of the blocks.
#[derive(Debug, Clone, Default)]
struct State {
    counts: BTreeMap<CurveKey, usize>,
    blocks: BTreeMap<(usize, usize), (usize, usize)>,
}

/// A face of the layers: a quadrilateral or a triangle, going around as the
/// surface does, with the curves of every edge (for the blame of layers
/// 6.5).
#[derive(Debug, Clone)]
struct Element {
    corners: Vec<CurvePoint>,
    /// For every edge, from corner `e` to corner `e + 1`, the curves it is on.
    edges: Vec<Vec<Item>>,
}

/// One side of a loop with its settings and grid points.
struct LoopData {
    walks: Vec<Walk>,
    points: Vec<Vec<GridPoint>>,
    settings: Vec<Option<LayerSetting>>,
    angles: Vec<Option<f64>>,
    /// How the layers end at the corner where each side starts.
    endings: Vec<Option<Ending>>,
    /// At that corner, the heights the other side got (`α_max`) and the
    /// owner got (`β_max`).
    reach: Vec<(usize, usize)>,
    /// The tilts `c_k` of the growth curves of each side at its start and
    /// at its finish, for every layer (layers 6.3).
    tilts: Vec<(Vec<f64>, Vec<f64>)>,
    /// For each side, how far along it every grid point is, from 0 at its
    /// start to 1 at its finish, measured along the grid points.
    along: Vec<Vec<f64>>,
}

/// The layers of a patch, as [`build_patch`] makes them.
pub(super) struct PatchLayers {
    pub patch: u32,
    /// The faces of the layers, by their corners.
    pub faces: Vec<Vec<LayerCorner>>,
    /// Points of the layers that are not points of the mesh.
    pub points: Vec<Vec3>,
    pub sides: Vec<SideLayers>,
    pub max_step: u32,
    pub tops: Vec<(f64, f64)>,
    /// The edges of the border under the layers, as edges of the mesh.
    pub covered: Vec<EdgeKey>,
    /// For a structured grid, the edges of the outer edge as edges of the
    /// mesh, with the number of the ridge whose layers they bound: the
    /// sides of the rest of the patch (layers 6.6). Sorted.
    pub outer: Vec<(EdgeKey, u32)>,
}

/// A corner of a face of the layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LayerCorner {
    /// A point of the mesh being made.
    Mesh(u32),
    /// A point of [`PatchLayers::points`].
    Own(u32),
}

/// The layers made on one side of a ridge (theory: layers 5.2, L5).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct SideLayers {
    /// The number of the ridge.
    pub ridge: u32,
    /// The place of the ridge among the ridges of the surface, as in the
    /// grid points of the ridges of a surface mesh. Text for people to
    /// read, such as a report in JSON, leaves it out.
    #[serde(default)]
    pub place: usize,
    pub side: RidgeSide,
    pub patch: u32,
    /// The height of the first layer and the growth that were set, `h_1`
    /// and `r`.
    pub first_height: f64,
    pub growth: f64,
    /// The most layers set, `n`.
    pub wanted: u32,
    /// The fewest and the most layers on a growth curve inside the side.
    pub least: u32,
    pub most: u32,
    /// Where growth curves have fewer layers than the ends of the layers
    /// allow (layers 6.4): the grid points they start from.
    pub fewer: Vec<Vec3>,
}

impl serde::Serialize for SideLayers {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        // A report names the ridge by its number alone; data that is read
        // back to go on computing keeps the place.
        let whole = !serializer.is_human_readable();
        let mut fields = serializer.serialize_struct("SideLayers", 9 + usize::from(whole))?;
        fields.serialize_field("ridge", &self.ridge)?;
        if whole {
            fields.serialize_field("place", &self.place)?;
        }
        fields.serialize_field("side", &self.side)?;
        fields.serialize_field("patch", &self.patch)?;
        fields.serialize_field("first_height", &self.first_height)?;
        fields.serialize_field("growth", &self.growth)?;
        fields.serialize_field("wanted", &self.wanted)?;
        fields.serialize_field("least", &self.least)?;
        fields.serialize_field("most", &self.most)?;
        fields.serialize_field("fewer", &self.fewer)?;
        fields.end()
    }
}

struct Builder<'a> {
    shape: Shape<'a>,
    /// The curved surface the surface mesh goes onto (guide 6.4), on
    /// which the layers are grown (layers 6.3).
    curved: &'a CurvedSurface,
    loops: Vec<LoopData>,
    curves: BTreeMap<CurveKey, Curve>,
    blocks: BTreeMap<(usize, usize), BlockGrid>,
    /// Whether the quadrilateral or triangle with these corners is valid
    /// (layers 6.4, condition 2).
    valid: BTreeMap<Vec<PointKey>, bool>,
    /// Pairs of neighboring grid points: the edges of the border.
    segments: BTreeSet<EdgeKey>,
}

/// The faces of a layer between two curves (layers 6.6).
fn faces_between(a: &Curve, b: &Curve, ma: usize, mb: usize, ia: Item, ib: Item) -> Vec<Element> {
    let mut faces = Vec::new();
    for k in 1..=ma.min(mb) {
        faces.push(Element {
            corners: vec![a.points[k - 1], b.points[k - 1], b.points[k], a.points[k]],
            edges: vec![vec![ia, ib], vec![ib], vec![ia, ib], vec![ia]],
        });
    }
    if ma + 1 == mb {
        faces.push(Element {
            corners: vec![a.points[ma], b.points[ma], b.points[ma + 1]],
            edges: vec![vec![ia, ib], vec![ib], vec![ia, ib]],
        });
    } else if mb + 1 == ma {
        faces.push(Element {
            corners: vec![a.points[mb], b.points[mb], a.points[mb + 1]],
            edges: vec![vec![ia, ib], vec![ia, ib], vec![ia]],
        });
    }
    faces
}

impl State {
    fn count(&self, item: Item) -> usize {
        match item.tie {
            Tie::Own => self.counts[&item.key],
            Tie::Alpha(l, s) => self.blocks[&(l, s)].0,
            Tie::Beta(l, s) => self.blocks[&(l, s)].1,
        }
    }

    /// Lower the number of layers of a curve to at most `to`. Returns
    /// whether it changed.
    fn lower(&mut self, item: Item, to: usize) -> bool {
        let slot = match item.tie {
            Tie::Own => self.counts.get_mut(&item.key).expect("a counted curve"),
            Tie::Alpha(l, s) => &mut self.blocks.get_mut(&(l, s)).expect("a block").0,
            Tie::Beta(l, s) => &mut self.blocks.get_mut(&(l, s)).expect("a block").1,
        };
        if *slot > to {
            *slot = to;
            true
        } else {
            false
        }
    }
}

impl<'a> Builder<'a> {
    fn block(&self, l: usize, s: usize, state: &State) -> (usize, usize) {
        state.blocks[&(l, s)]
    }

    /// The role of grid point `i` inside side `s` of loop `l`: the curve
    /// it starts, if any (layers 6.3).
    fn role(&self, l: usize, s: usize, i: usize, state: &State) -> Option<(CurveKey, Tie)> {
        let lp = &self.loops[l];
        let n = lp.walks.len();
        let len = lp.points[s].len();
        if let Some(ending) = lp.endings[s] {
            let (alpha_max, beta_max) = lp.reach[s];
            match ending {
                Ending::Against {
                    owner_arriving: true,
                } if i <= alpha_max => return None,
                Ending::Block {
                    owner_arriving: true,
                } if i <= alpha_max => {
                    let (alpha, _) = self.block(l, s, state);
                    return match i.cmp(&alpha) {
                        Ordering::Less => None,
                        Ordering::Equal => Some((CurveKey::Other { l, s, k: i }, Tie::Beta(l, s))),
                        Ordering::Greater => Some((CurveKey::Other { l, s, k: i }, Tie::Own)),
                    };
                }
                Ending::Block {
                    owner_arriving: false,
                } if i <= beta_max => {
                    let (_, beta) = self.block(l, s, state);
                    let tie = if i <= beta {
                        Tie::Alpha(l, s)
                    } else {
                        Tie::Own
                    };
                    return Some((CurveKey::Owner { l, s, j: i }, tie));
                }
                _ => {}
            }
        }
        let c = (s + 1) % n;
        let back = len - 1 - i;
        if let Some(ending) = lp.endings[c] {
            let (alpha_max, beta_max) = lp.reach[c];
            match ending {
                Ending::Against {
                    owner_arriving: false,
                } if back <= alpha_max => return None,
                Ending::Block {
                    owner_arriving: true,
                } if back <= beta_max => {
                    let (_, beta) = self.block(l, c, state);
                    let tie = if back <= beta {
                        Tie::Alpha(l, c)
                    } else {
                        Tie::Own
                    };
                    return Some((CurveKey::Owner { l, s: c, j: back }, tie));
                }
                Ending::Block {
                    owner_arriving: false,
                } if back <= alpha_max => {
                    let (alpha, _) = self.block(l, c, state);
                    return match back.cmp(&alpha) {
                        Ordering::Less => None,
                        Ordering::Equal => {
                            Some((CurveKey::Other { l, s: c, k: back }, Tie::Beta(l, c)))
                        }
                        Ordering::Greater => Some((CurveKey::Other { l, s: c, k: back }, Tie::Own)),
                    };
                }
                _ => {}
            }
        }
        lp.settings[s].map(|_| (CurveKey::Normal { l, s, i }, Tie::Own))
    }

    /// The growth curves of every loop, in order (layers 6.3 and 6.4).
    fn sequences(&self, state: &State) -> Vec<Sequence> {
        let mut run = 0;
        let mut out = Vec::new();
        for (l, lp) in self.loops.iter().enumerate() {
            let mut items = Vec::new();
            let mut broke = false;
            let initial = run;
            let push = |items: &mut Vec<Item>, key, tie, run| items.push(Item { key, tie, run });
            if lp.angles.iter().all(Option::is_none) {
                // A ridge that is a loop by itself.
                let len = lp.points[0].len() - 1;
                if lp.settings[0].is_some() {
                    for i in 0..len {
                        push(&mut items, CurveKey::Normal { l, s: 0, i }, Tie::Own, run);
                    }
                }
                run += 1;
                let closed = !items.is_empty();
                out.push(Sequence { items, closed });
                continue;
            }
            for s in 0..lp.walks.len() {
                let corner = CurveKey::Corner { l, s };
                match lp.endings[s].expect("every side starts at a corner") {
                    Ending::Nothing => {
                        run += 1;
                        broke = true;
                    }
                    Ending::Taper { arriving: true }
                    | Ending::Against {
                        owner_arriving: true,
                    } => {
                        push(&mut items, corner, Tie::Own, run);
                        run += 1;
                        broke = true;
                    }
                    Ending::Taper { arriving: false }
                    | Ending::Against {
                        owner_arriving: false,
                    } => {
                        run += 1;
                        broke = true;
                        push(&mut items, corner, Tie::Own, run);
                    }
                    Ending::Bisector => push(&mut items, corner, Tie::Own, run),
                    Ending::Block {
                        owner_arriving: true,
                    } => {
                        let (alpha, _) = self.block(l, s, state);
                        push(&mut items, corner, Tie::Alpha(l, s), run);
                        run += 1;
                        broke = true;
                        if alpha == 0 {
                            push(
                                &mut items,
                                CurveKey::Other { l, s, k: 0 },
                                Tie::Beta(l, s),
                                run,
                            );
                        }
                    }
                    Ending::Block {
                        owner_arriving: false,
                    } => {
                        let (alpha, _) = self.block(l, s, state);
                        if alpha == 0 {
                            push(
                                &mut items,
                                CurveKey::Other { l, s, k: 0 },
                                Tie::Beta(l, s),
                                run,
                            );
                        }
                        run += 1;
                        broke = true;
                        push(&mut items, corner, Tie::Alpha(l, s), run);
                    }
                }
                for i in 1..lp.points[s].len() - 1 {
                    if let Some((key, tie)) = self.role(l, s, i, state) {
                        push(&mut items, key, tie, run);
                    }
                }
            }
            // The loop goes around: the curves before its first break belong
            // to the run that reaches its end, and go after it.
            if broke {
                let first = items.iter().take_while(|item| item.run == initial).count();
                for item in &mut items[..first] {
                    item.run = run;
                }
                items.rotate_left(first);
            }
            run += 1;
            out.push(Sequence {
                items,
                closed: !broke && !lp.walks.is_empty(),
            });
        }
        out
    }
}

impl<'a> Builder<'a> {
    /// Layers 6.3: the point of the patch on the curved surface (guide
    /// 6.4) nearest to `target`, by its place on the triangles of the
    /// patch, searched from the triangle `start`, and the point of the
    /// curved surface it goes to. From the point of the triangles nearest
    /// to `target`, it is moved by how far its point on the curved surface
    /// is from `target`, `LIFT_ROUNDS` times. Where the patch is not
    /// curved, it is the point of the triangles itself.
    fn project(&self, target: Vec3, start: u32) -> Option<(Projected, Vec3)> {
        let lift = |p: &Projected| {
            let t = self.shape.triangles[p.triangle as usize] as usize;
            self.curved.lift(self.shape.mesh, t, p.at).unwrap_or(p.at)
        };
        let mut p = self.shape.project_from(target, start)?;
        let mut lifted = lift(&p);
        for _ in 0..LIFT_ROUNDS {
            if lifted == target || lifted == p.at {
                break;
            }
            p = self
                .shape
                .project_from(add(p.at, sub(target, lifted)), p.triangle)?;
            lifted = lift(&p);
        }
        Some((p, lifted))
    }

    /// Layers 6.3: where a growth curve goes from its point `from`. It
    /// goes by `first` and is projected. Then, `RETAKE_ROUNDS` times, its
    /// direction is taken again from the vector from `from` to where it
    /// came, of which `again` gives the step to go by instead, and it
    /// goes and is projected anew. Where `again` gives no step, the point
    /// stays as it is.
    fn land(
        &self,
        from: CurvePoint,
        first: Vec3,
        mut again: impl FnMut(Vec3) -> Option<Vec3>,
    ) -> Option<(Projected, Vec3)> {
        let mut step = first;
        let mut landed = self.project(add(from.lifted, step), from.triangle)?;
        for _ in 0..RETAKE_ROUNDS {
            let Some(renewed) = again(sub(landed.1, from.lifted)) else {
                break;
            };
            if renewed == step {
                break;
            }
            step = renewed;
            landed = self.project(add(from.lifted, step), from.triangle)?;
        }
        Some(landed)
    }

    fn point_of(g: GridPoint) -> CurvePoint {
        CurvePoint {
            at: g.at,
            lifted: g.toward,
            key: PointKey::Grid(g.global),
            triangle: g.triangle,
        }
    }

    /// The setting of the side that owns a block or an ending, and of the
    /// other side, at the corner where side `s` starts.
    fn owner_and_other(&self, l: usize, s: usize) -> (Option<LayerSetting>, Option<LayerSetting>) {
        let lp = &self.loops[l];
        let n = lp.walks.len();
        let (a, b) = (lp.settings[(s + n - 1) % n], lp.settings[s]);
        match lp.endings[s] {
            Some(Ending::Against { owner_arriving } | Ending::Block { owner_arriving }) => {
                if owner_arriving {
                    (a, b)
                } else {
                    (b, a)
                }
            }
            _ => (a, b),
        }
    }

    /// The grid points `r_j` of the owner and `q_k` of the other side at
    /// the corner where side `s` starts, from the corner outwards.
    fn corner_points(&self, l: usize, s: usize) -> (Vec<GridPoint>, Vec<GridPoint>) {
        let lp = &self.loops[l];
        let n = lp.walks.len();
        let (a, b) = (&lp.points[(s + n - 1) % n], &lp.points[s]);
        let backward: Vec<GridPoint> = a.iter().rev().copied().collect();
        let owner_arriving = matches!(
            lp.endings[s],
            Some(
                Ending::Against {
                    owner_arriving: true
                } | Ending::Block {
                    owner_arriving: true
                }
            )
        );
        if owner_arriving {
            (backward, b.clone())
        } else {
            (b.clone(), backward)
        }
    }

    /// Layers 6.3: a growth curve from a grid point inside a side.
    fn normal_curve(&self, l: usize, s: usize, i: usize) -> Curve {
        let lp = &self.loops[l];
        let points = &lp.points[s];
        let setting = lp.settings[s].expect("a side with layers");
        let lone = lp.angles.iter().all(Option::is_none);
        let (before, after) = if lone {
            let m = points.len() - 1;
            (points[(i + m - 1) % m], points[(i + 1) % m])
        } else {
            (points[i - 1], points[i + 1])
        };
        let g = points[i];
        let key = CurveKey::Normal { l, s, i };
        let mut curve = Curve {
            points: vec![Self::point_of(g)],
            max: 0,
        };
        // Layers 6.3: the tilt of every layer, between those of the two
        // ends of the side by how far along it the point is; none on a
        // ridge without ends.
        let layers = setting.layers as usize;
        let tilts: Vec<f64> = if lone {
            vec![0.0; layers]
        } else {
            let (at_start, at_finish) = &lp.tilts[s];
            let part = lp.along[s][i];
            (0..layers)
                .map(|k| at_start[k] + (at_finish[k] - at_start[k]) * part)
                .collect()
        };
        let frame = unit(sub(after.toward, before.toward))
            .zip(unit(g.normal))
            .and_then(|(t, n)| Some((unit(cross(n, t))?, t)));
        let Some((m, t)) = frame else {
            return curve;
        };
        let heights: Vec<f64> = (1..=layers).map(|k| setting.height(k)).collect();
        // Layers 6.3: on the curve of a ridge, a growth curve that leans
        // turns about the center of its curvature at the grid point,
        // positive where the curve bends away from the patch.
        let kappa = match g.bend {
            Some(bend) if tilts.iter().any(|&c| c != 0.0) => -dot(bend, m),
            _ => 0.0,
        };
        if kappa == 0.0 {
            self.grow_tilted(&mut curve, key, (m, t), &tilts, &heights);
        } else {
            self.grow_turning(&mut curve, key, (m, t), kappa, (&tilts, &heights));
        }
        curve
    }

    /// Layers 6.3: add points to `curve` (its grid point, so far) as
    /// [`Builder::grow_tilted`] does, along a ridge that is a curve of the
    /// curvature `kappa` at the grid point, positive where it bends away
    /// from the patch. The layers lie on the circles about the center of
    /// that curvature, and in layer `k` the curve goes `h_k` further from
    /// the ridge and turns about the center by `kappa c_k h_k`: it goes
    /// `c_k h_k` along the ridge. `m` (away from the ridge) and `t` (along
    /// it) turn with it, and are projected on the triangle of the point
    /// before. `m` is taken again from where the step came
    /// ([`Builder::land`]).
    fn grow_turning(
        &self,
        curve: &mut Curve,
        key: CurveKey,
        (mut m, mut t): (Vec3, Vec3),
        kappa: f64,
        (tilts, heights): (&[f64], &[f64]),
    ) {
        let mut below = 0.0;
        for (k, (&c, &height)) in (1..).zip(tilts.iter().zip(heights)) {
            let from = curve.points[k - 1];
            if k > 1 {
                let Some(n) = unit(area_normal(self.shape.corners(from.triangle))) else {
                    break;
                };
                let onto = |v: Vec3| unit(sub(v, scale(n, dot(v, n))));
                let (Some(away), Some(along)) = (onto(m), onto(t)) else {
                    break;
                };
                (m, t) = (away, along);
            }
            let above = below + height;
            // From the radius 1/kappa + s_{k-1} to 1/kappa + s_k, turning
            // by `turn`: the chord, in m and t.
            let turn = kappa * c * height;
            let radius = 1.0 / kappa + above;
            let half = (turn / 2.0).sin();
            let chord = |m: Vec3| {
                add(
                    scale(m, height - 2.0 * radius * half * half),
                    scale(t, radius * turn.sin()),
                )
            };
            // The direction away from the ridge, taken again from where
            // the step came.
            let landed = self.land(from, chord(m), |reached| {
                m = unit(sub(reached, scale(t, dot(reached, t))))?;
                Some(chord(m))
            });
            let Some((p, lifted)) = landed else {
                break;
            };
            if p.on_border {
                break;
            }
            curve.points.push(CurvePoint {
                at: p.at,
                lifted,
                key: PointKey::Curve(key, k),
                triangle: p.triangle,
            });
            curve.max = k;
            let (sin, cos) = turn.sin_cos();
            (m, t) = (
                add(scale(m, cos), scale(t, sin)),
                sub(scale(t, cos), scale(m, sin)),
            );
            below = above;
        }
    }

    /// Layers 6.3: add points to `curve` (its grid point, so far) with the
    /// tilt `tilts[k - 1]` in layer `k`, each `heights[k - 1]` further from
    /// the ridge: first towards `m + c_1 t`, then towards the direction of
    /// the layer before, projected on the triangle of the point before and
    /// turned by the change of the tilt. The direction of each layer is
    /// taken again from where its step came ([`Builder::land`]). It ends
    /// as [`Builder::grow`] does.
    fn grow_tilted(
        &self,
        curve: &mut Curve,
        key: CurveKey,
        (m, mut t): (Vec3, Vec3),
        tilts: &[f64],
        heights: &[f64],
    ) {
        let Some(mut d) = tilts.first().and_then(|&c| unit(add(m, scale(t, c)))) else {
            return;
        };
        for (k, (&c, &height)) in (1..).zip(tilts.iter().zip(heights)) {
            let from = curve.points[k - 1];
            if k > 1 {
                let Some(n) = unit(area_normal(self.shape.corners(from.triangle))) else {
                    break;
                };
                let onto = |v: Vec3| unit(sub(v, scale(n, dot(v, n))));
                let Some(renewed) = onto(d) else {
                    break;
                };
                d = renewed;
                let before = tilts[k - 2];
                match onto(t) {
                    Some(along) => t = along,
                    None if c != before => break,
                    None => {}
                }
                if c != before {
                    let turned = add(
                        scale(d, (1.0 + before * before).sqrt()),
                        scale(t, c - before),
                    );
                    let Some(turned) = unit(turned) else {
                        break;
                    };
                    d = turned;
                }
            }
            // Each step goes h_k away from the ridge, whatever the tilt.
            let step = height * (1.0 + c * c).sqrt();
            // The direction, taken again from where the step came: away
            // from the ridge as the step went, with the tilt of the layer.
            let landed = self.land(from, scale(d, step), |reached| {
                let away = unit(sub(reached, scale(t, dot(reached, t))))?;
                d = unit(add(away, scale(t, c)))?;
                Some(scale(d, step))
            });
            let Some((p, lifted)) = landed else {
                break;
            };
            if p.on_border {
                break;
            }
            curve.points.push(CurvePoint {
                at: p.at,
                lifted,
                key: PointKey::Curve(key, k),
                triangle: p.triangle,
            });
            curve.max = k;
        }
    }

    /// Layers 6.3: add points to `curve` (its grid point, so far), first
    /// towards `d` and then towards `d` projected on the triangle of the
    /// point before, the given lengths apart. The direction of each step
    /// is taken again as that to where it came ([`Builder::land`]). It
    /// ends where a point falls
    /// on the border of the patch or the direction is lost (layers 6.4,
    /// condition 1).
    fn grow(&self, curve: &mut Curve, key: CurveKey, mut d: Vec3, steps: &[f64]) {
        for (k, &step) in (1..).zip(steps) {
            let from = curve.points[k - 1];
            if k > 1 {
                let Some(n) = unit(area_normal(self.shape.corners(from.triangle))) else {
                    break;
                };
                let Some(renewed) = unit(sub(d, scale(n, dot(d, n)))) else {
                    break;
                };
                d = renewed;
            }
            // The direction, taken again as that to where the step came.
            let landed = self.land(from, scale(d, step), |reached| {
                d = unit(reached)?;
                Some(scale(d, step))
            });
            let Some((p, lifted)) = landed else {
                break;
            };
            if p.on_border {
                break;
            }
            curve.points.push(CurvePoint {
                at: p.at,
                lifted,
                key: PointKey::Curve(key, k),
                triangle: p.triangle,
            });
            curve.max = k;
        }
    }

    /// Layers 6.3: the growth curve from a corner where layers go on past
    /// it, along the line that halves the angle of the patch there.
    fn bisector_curve(&self, l: usize, s: usize) -> Curve {
        let lp = &self.loops[l];
        let n = lp.walks.len();
        let (a, b) = (&lp.points[(s + n - 1) % n], &lp.points[s]);
        let (la, lb) = (
            lp.settings[(s + n - 1) % n].expect("layers"),
            lp.settings[s].expect("layers"),
        );
        let v = b[0];
        let key = CurveKey::Corner { l, s };
        let mut curve = Curve {
            points: vec![Self::point_of(v)],
            max: 0,
        };
        let angle = lp.angles[s].expect("a corner");
        let half = (angle.to_radians() / 2.0).sin().abs();
        let direction = unit(v.normal).and_then(|n| {
            let ta = unit(sub(v.toward, a[a.len() - 2].toward))?;
            let tb = unit(sub(b[1].toward, v.toward))?;
            unit(add(cross(n, ta), cross(n, tb)))
        });
        let Some(d) = direction else {
            return curve;
        };
        // The distance of layer k from the two sides is the smaller s_k.
        let (sa, sb) = (la.distances(), lb.distances());
        let steps: Vec<f64> = (1..=la.layers.min(lb.layers) as usize)
            .map(|k| (sa[k].min(sb[k]) - sa[k - 1].min(sb[k - 1])) / half)
            .take_while(|step| step.is_finite())
            .collect();
        self.grow(&mut curve, key, d, &steps);
        curve
    }

    /// Layers 6.3: the block of quadrilaterals where two sides with layers
    /// meet at an inward corner, computed from the owner's side.
    fn block_grid(&self, l: usize, s: usize) -> BlockGrid {
        let (alpha_max, beta_max) = self.loops[l].reach[s];
        let (r, q) = self.corner_points(l, s);
        let mut b = vec![vec![Self::point_of(r[0]); alpha_max + 1]; beta_max + 1];
        let mut bad = vec![vec![false; alpha_max + 1]; beta_max + 1];
        for k in 0..=alpha_max {
            b[0][k] = Self::point_of(q[k]);
        }
        for j in 1..=beta_max {
            b[j][0] = Self::point_of(r[j]);
            for k in 1..=alpha_max {
                let target = add(b[j][k - 1].lifted, sub(q[k].toward, q[k - 1].toward));
                match self.project(target, b[j][k - 1].triangle) {
                    Some((p, lifted)) => {
                        b[j][k] = CurvePoint {
                            at: p.at,
                            lifted,
                            key: PointKey::Block { l, s, j, k },
                            triangle: p.triangle,
                        };
                        bad[j][k] = p.on_border;
                    }
                    None => {
                        b[j][k] = CurvePoint {
                            at: target,
                            lifted: target,
                            key: PointKey::Block { l, s, j, k },
                            triangle: b[j][k - 1].triangle,
                        };
                        bad[j][k] = true;
                    }
                }
            }
        }
        // Layers 6.4, condition 1, for the curves of both sides.
        let mut owner_max = vec![alpha_max; beta_max + 1];
        for (j, most) in owner_max.iter_mut().enumerate().skip(1) {
            *most = (1..=alpha_max)
                .find(|&k| bad[j][k])
                .map_or(alpha_max, |k| k - 1);
        }
        let mut other_max = vec![beta_max; alpha_max + 1];
        for (k, most) in other_max.iter_mut().enumerate().skip(1) {
            *most = (1..=beta_max)
                .find(|&j| bad[j][k])
                .map_or(beta_max, |j| j - 1);
        }
        BlockGrid {
            b,
            owner_max,
            other_max,
        }
    }

    /// Compute a curve if it is not known yet.
    fn ensure(&mut self, key: CurveKey) {
        if self.curves.contains_key(&key) {
            return;
        }
        let block = |builder: &mut Self, l: usize, s: usize| {
            if !builder.blocks.contains_key(&(l, s)) {
                let grid = builder.block_grid(l, s);
                builder.blocks.insert((l, s), grid);
            }
        };
        let curve = match key {
            CurveKey::Normal { l, s, i } => self.normal_curve(l, s, i),
            CurveKey::Corner { l, s } => {
                let ending = self.loops[l].endings[s].expect("a corner");
                match ending {
                    Ending::Bisector => self.bisector_curve(l, s),
                    Ending::Against { .. } | Ending::Block { .. } => {
                        // The grid points of the other side, which are at
                        // the heights of the owner's layers (layers 6.2).
                        let alpha_max = self.loops[l].reach[s].0;
                        let (r, q) = self.corner_points(l, s);
                        let mut points = vec![Self::point_of(r[0])];
                        points.extend(q[1..=alpha_max].iter().map(|&g| Self::point_of(g)));
                        Curve {
                            points,
                            max: alpha_max,
                        }
                    }
                    Ending::Taper { .. } | Ending::Nothing => {
                        let (r, _) = self.corner_points(l, s);
                        Curve {
                            points: vec![Self::point_of(r[0])],
                            max: 0,
                        }
                    }
                }
            }
            CurveKey::Owner { l, s, j } => {
                block(self, l, s);
                let grid = &self.blocks[&(l, s)];
                Curve {
                    points: grid.b[j].clone(),
                    max: grid.owner_max[j],
                }
            }
            CurveKey::Other { l, s, k } => {
                block(self, l, s);
                let grid = &self.blocks[&(l, s)];
                Curve {
                    points: grid.b.iter().map(|row| row[k]).collect(),
                    max: grid.other_max[k],
                }
            }
        };
        self.curves.insert(key, curve);
    }

    /// The number of layers a curve would have from the ends of the layers
    /// alone (layers 6.2 and 6.3), before conditions 1, 2 and 4 of 6.4.
    fn wanted(&self, key: CurveKey) -> usize {
        match key {
            CurveKey::Normal { l, s, .. } => {
                self.loops[l].settings[s].map_or(0, |x| x.layers as usize)
            }
            CurveKey::Corner { l, s } => {
                let lp = &self.loops[l];
                let n = lp.walks.len();
                match lp.endings[s] {
                    Some(Ending::Bisector) => {
                        let a = lp.settings[(s + n - 1) % n].map_or(0, |x| x.layers);
                        let b = lp.settings[s].map_or(0, |x| x.layers);
                        a.min(b) as usize
                    }
                    Some(Ending::Against { .. } | Ending::Block { .. }) => lp.reach[s].0,
                    _ => 0,
                }
            }
            CurveKey::Owner { l, s, .. } => {
                let owner = self
                    .owner_and_other(l, s)
                    .0
                    .map_or(0, |x| x.layers as usize);
                owner.min(self.loops[l].reach[s].0)
            }
            CurveKey::Other { l, s, .. } => {
                let other = self
                    .owner_and_other(l, s)
                    .1
                    .map_or(0, |x| x.layers as usize);
                other.min(self.loops[l].reach[s].1)
            }
        }
    }

    /// Whether a face of the layers is valid (layers 6.4, condition 2):
    /// a quadrilateral with every corner Jacobian positive, facing as the
    /// triangle of the patch under `facing` does; a triangle facing so.
    fn face_valid(&mut self, corners: &[CurvePoint], facing: CurvePoint) -> bool {
        let keys: Vec<PointKey> = corners.iter().map(|p| p.key).collect();
        if let Some(&valid) = self.valid.get(&keys) {
            return valid;
        }
        let under = self.shape.corners(facing.triangle);
        let valid = match corners {
            [a, b, c, d] => {
                let quad = [a.at, b.at, c.at, d.at];
                quad_corner_signs(&quad)
                    .iter()
                    .all(|&sign| sign == Ordering::Greater)
                    && quad_faces(&quad, under) == Ordering::Greater
            }
            [a, b, c] => normals_sign([a.at, b.at, c.at], under) == Ordering::Greater,
            _ => false,
        };
        self.valid.insert(keys, valid);
        valid
    }

    /// One round of layers 6.4: the most layers of every curve
    /// (condition 1), then condition 2, then condition 3. Returns
    /// whether a number of layers was lowered; the caller goes on until it
    /// is not. With `plan`, only condition 3 is used, from the numbers the
    /// ends allow.
    fn round(&mut self, state: &mut State, plan: bool) -> bool {
        let sequences = self.sequences(state);
        for item in sequences.iter().flat_map(|seq| &seq.items) {
            self.ensure(item.key);
            if item.tie == Tie::Own && !state.counts.contains_key(&item.key) {
                let start = if plan {
                    self.wanted(item.key)
                } else {
                    self.curves[&item.key].max
                };
                state.counts.insert(item.key, start);
            }
        }
        let mut changed = false;
        if !plan {
            for item in sequences.iter().flat_map(|seq| &seq.items) {
                let lowered = state.lower(*item, self.curves[&item.key].max);
                changed |= lowered;
            }
            if changed {
                return true;
            }
            for seq in &sequences {
                for (a, b) in seq.pairs() {
                    let (ma, mb) = (state.count(a), state.count(b));
                    let (ca, cb) = (self.curves[&a.key].clone(), self.curves[&b.key].clone());
                    let mut lowered = false;
                    for k in 1..=ma.min(mb) {
                        let quad = [
                            ca.points[k - 1],
                            cb.points[k - 1],
                            cb.points[k],
                            ca.points[k],
                        ];
                        if !self.face_valid(&quad, ca.points[k]) {
                            match ma.cmp(&mb) {
                                Ordering::Greater => state.lower(a, k - 1),
                                Ordering::Less => state.lower(b, k - 1),
                                Ordering::Equal => state.lower(a, k - 1) | state.lower(b, k - 1),
                            };
                            lowered = true;
                            break;
                        }
                    }
                    if !lowered && ma.abs_diff(mb) == 1 {
                        let (triangle, high, low) = if ma < mb {
                            ([ca.points[ma], cb.points[ma], cb.points[ma + 1]], b, ma)
                        } else {
                            ([ca.points[mb], cb.points[mb], ca.points[mb + 1]], a, mb)
                        };
                        if !self.face_valid(&triangle, triangle[2]) {
                            lowered = state.lower(high, low);
                        }
                    }
                    changed |= lowered;
                }
            }
            if changed {
                return true;
            }
        }
        // Condition 3: neighboring curves differ by one layer at most.
        for seq in &sequences {
            for (a, b) in seq.pairs() {
                let (ma, mb) = (state.count(a), state.count(b));
                if ma > mb + 1 {
                    changed |= state.lower(a, mb + 1);
                } else if mb > ma + 1 {
                    changed |= state.lower(b, ma + 1);
                }
            }
        }
        changed
    }

    /// The faces of the layers as the numbers of layers are now (layers 6.6).
    fn elements(&self, state: &State) -> Vec<Element> {
        let mut faces = Vec::new();
        for seq in self.sequences(state) {
            for (a, b) in seq.pairs() {
                faces.extend(faces_between(
                    &self.curves[&a.key],
                    &self.curves[&b.key],
                    state.count(a),
                    state.count(b),
                    a,
                    b,
                ));
            }
        }
        faces
    }
}

/// The triangles of one patch of the mesh being made, cut out to have the
/// outer edges of its layers cut into them (layers 6.5).
struct Local {
    work: Work,
    /// The point of the whole mesh every point started as; points made
    /// here come after these.
    global: Vec<u32>,
    of_global: BTreeMap<u32, u32>,
    /// For every triangle, the triangle it was cut from at the start.
    origin: Vec<u32>,
    by_origin: Vec<Vec<u32>>,
    /// The triangles at the start, for finding where points go.
    tree: Bvh,
    /// The edges of the border of the patch.
    border: BTreeSet<EdgeKey>,
    /// The edges that may not be crossed: the border and what is cut.
    barrier: BTreeSet<EdgeKey>,
    /// Points that cutting may not pass through or move: on the border,
    /// or put in by cutting.
    protected: Vec<bool>,
    /// The edge of the outer edge every cut edge belongs to, and the
    /// edges of the outer edge at every point put in for them.
    cut_by: BTreeMap<EdgeKey, u32>,
    point_of: BTreeMap<u32, Vec<u32>>,
}

/// Where a cut is while it goes from one point to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Point(u32),
    /// Across the edge between two points, coming from a triangle.
    Cross(u32, u32, u32),
}

impl Local {
    fn cut(work: &Work, patch: u32, segments: &BTreeSet<EdgeKey>) -> Local {
        let triangles: Vec<[u32; 3]> = (0..work.triangles.len())
            .filter(|&t| work.alive[t] && work.patch[t] == patch)
            .map(|t| work.triangles[t])
            .collect();
        let mut global: Vec<u32> = triangles.iter().flatten().copied().collect();
        global.sort_unstable();
        global.dedup();
        let of_global: BTreeMap<u32, u32> = global
            .iter()
            .enumerate()
            .map(|(i, &g)| (g, i as u32))
            .collect();
        let mut local = Work {
            points: global.iter().map(|&g| work.points[g as usize]).collect(),
            triangles: Vec::new(),
            alive: Vec::new(),
            patch: Vec::new(),
            around: vec![Vec::new(); global.len()],
            fixed: vec![false; global.len()],
            open: vec![false; global.len()],
            constrained: BTreeSet::new(),
        };
        for triangle in &triangles {
            local.add_triangle(triangle.map(|g| of_global[&g]), patch);
        }
        let mut border = BTreeSet::new();
        for t in 0..local.triangles.len() as u32 {
            let [a, b, c] = local.triangles[t as usize];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let single = local.edge_triangles(u, v).len() == 1;
                let ridge = segments.contains(&key(global[u as usize], global[v as usize]));
                if single || ridge {
                    border.insert(key(u, v));
                }
            }
        }
        let mut protected = vec![false; global.len()];
        for &(a, b) in &border {
            protected[a as usize] = true;
            protected[b as usize] = true;
        }
        let count = local.triangles.len();
        let tree = Bvh::new((0..count as u32).map(|t| local.corners(t)).collect());
        Local {
            work: local,
            global,
            of_global,
            origin: (0..count as u32).collect(),
            by_origin: (0..count as u32).map(|t| vec![t]).collect(),
            tree,
            barrier: border.clone(),
            border,
            protected,
            cut_by: BTreeMap::new(),
            point_of: BTreeMap::new(),
        }
    }

    fn at(&self, v: u32) -> Vec3 {
        self.work.points[v as usize]
    }

    /// Note that the triangles from `first` on were cut from `from`.
    fn cut_from(&mut self, first: usize, from: &[u32]) {
        for (t, &parent) in (first..self.work.triangles.len()).zip(from) {
            let origin = self.origin[parent as usize];
            self.origin.push(origin);
            self.by_origin[origin as usize].push(t as u32);
        }
    }

    /// Split the edge from `a` to `b` at `position`, keeping track of the
    /// triangles. Returns the new point.
    fn split(&mut self, a: u32, b: u32, position: Vec3) -> u32 {
        let parents = self.work.edge_triangles(a, b);
        let first = self.work.triangles.len();
        let m = self.work.split(a, b, position);
        self.cut_from(first, &parents);
        self.protected.push(true);
        m
    }

    /// Put a point into the triangles (layers 6.5: the last points of the
    /// growth curves): into the triangle it lies over, onto the edge, or by
    /// moving the point it lies over, if that keeps every triangle facing
    /// as it did. Returns the point, or `None` if it cannot be put in.
    fn insert(&mut self, p: Vec3) -> Option<u32> {
        let (_, _, start) = self.tree.nearest_triangle(p)?;
        let candidates: Vec<u32> = self.by_origin[start as usize]
            .iter()
            .copied()
            .filter(|&t| self.work.alive[t as usize])
            .collect();
        // Where the point lies over a triangle, decided exactly: by whether
        // the triangle from each edge to the point faces as the triangle
        // does (inside), has no area (on the line of the edge), or not.
        let mut chosen = None;
        for &t in &candidates {
            let corners = self.work.corners(t);
            let signs =
                [0, 1, 2].map(|k| normals_sign([corners[k], corners[(k + 1) % 3], p], corners));
            if signs.contains(&Ordering::Less) {
                continue;
            }
            let on: Vec<usize> = (0..3).filter(|&k| signs[k] == Ordering::Equal).collect();
            chosen = Some(match on.as_slice() {
                [] => (t, Region::Face),
                [k] => (t, Region::Edge(*k)),
                [k, _] => (t, Region::Corner((*k + 1) % 3)),
                _ => continue,
            });
            break;
        }
        // Over no triangle (where the surface folds): the nearest point.
        let (t, region) = match chosen {
            Some(found) => found,
            None => {
                let mut best: Option<(f64, u32, Region)> = None;
                for &t in &candidates {
                    let (q, region) = nearest_with_region(p, &self.work.corners(t));
                    let d = norm(sub(p, q));
                    if best.is_none_or(|(least, _, _)| d < least) {
                        best = Some((d, t, region));
                    }
                }
                let (_, t, region) = best?;
                (t, region)
            }
        };
        let ids = self.work.triangles[t as usize];
        match region {
            Region::Face => {
                let before = self.work.corners(t);
                let [a, b, c] = ids;
                let corners = |u: u32, v: u32| [self.at(u), self.at(v), p];
                let faces = [corners(a, b), corners(b, c), corners(c, a)];
                if faces
                    .iter()
                    .any(|&face| normals_sign(face, before) != Ordering::Greater)
                {
                    return None;
                }
                let m = self.work.add_point(p);
                self.protected.push(true);
                self.work.remove_triangle(t);
                let first = self.work.triangles.len();
                let patch = self.work.patch[t as usize];
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    self.work.add_triangle([u, v, m], patch);
                }
                self.cut_from(first, &[t, t, t]);
                Some(m)
            }
            Region::Edge(i) => {
                let (a, b) = (ids[i], ids[(i + 1) % 3]);
                if self.barrier.contains(&key(a, b)) {
                    return None;
                }
                for s in self.work.edge_triangles(a, b) {
                    let before = self.work.corners(s);
                    for gone in [a, b] {
                        let after = self.work.with_point(s, gone, p);
                        if normals_sign(after, before) != Ordering::Greater {
                            return None;
                        }
                    }
                }
                Some(self.split(a, b, p))
            }
            Region::Corner(i) => {
                let w = ids[i];
                if self.protected[w as usize] {
                    return None;
                }
                for &s in &self.work.around[w as usize] {
                    let before = self.work.corners(s);
                    let after = self.work.with_point(s, w, p);
                    if normals_sign(after, before) != Ordering::Greater {
                        return None;
                    }
                }
                self.work.points[w as usize] = p;
                self.protected[w as usize] = true;
                Some(w)
            }
        }
    }

    /// Layers 6.5: cut edge `f` of the outer edge, from `p` to `q`, into
    /// the triangles, along the plane through `p`, `q` and `p + n̄`.
    /// Returns the points along the cut, from `p` to `q`. If the cut meets
    /// the border, another edge of the outer edge, or does not reach `q`,
    /// returns the other edges of the outer edge it met.
    fn carve(&mut self, f: u32, p: u32, q: u32, np: Vec3, nq: Vec3) -> Result<Vec<u32>, Vec<u32>> {
        let none = Vec::new;
        let (pp, pq) = (self.at(p), self.at(q));
        let normal = add(unit(np).ok_or_else(none)?, unit(nq).ok_or_else(none)?);
        let m = cross(sub(pq, pp), normal);
        if norm(m) == 0.0 {
            return Err(none());
        }
        let third = add(pp, normal);
        let side = |x: Vec3| orient(pp, pq, third, x);
        let crossing = |a: Vec3, b: Vec3| {
            let (fa, fb) = (dot(sub(a, pp), m), dot(sub(b, pp), m));
            let t = fa / (fa - fb);
            let x = add(a, scale(sub(b, a), t));
            if t > 0.0 && t < 1.0 && x != a && x != b {
                x
            } else {
                midpoint(a, b)
            }
        };
        let mut steps = vec![At::Point(p)];
        let mut visited: BTreeSet<u32> = BTreeSet::from([p]);
        let mut crossed: BTreeSet<EdgeKey> = BTreeSet::new();
        let mut at = At::Point(p);
        let limit = 4 * self.work.triangles.len() + 16;
        let mut arrived = false;
        for _ in 0..limit {
            match at {
                At::Point(c) => {
                    if c != p {
                        steps.push(at);
                    }
                    if c == q {
                        arrived = true;
                        break;
                    }
                    if c != p && self.protected[c as usize] {
                        let met = self.point_of.get(&c).cloned().unwrap_or_default();
                        return Err(met.into_iter().filter(|&g| g != f).collect());
                    }
                    let pc = self.at(c);
                    let toward = sub(pq, pc);
                    let mut best: Option<(f64, At)> = None;
                    let mut consider = |position: Vec3, next: At| {
                        let d = sub(position, pc);
                        let length = norm(d);
                        if length == 0.0 {
                            return;
                        }
                        let score = dot(d, toward) / length;
                        if best.is_none_or(|(most, _)| score > most) {
                            best = Some((score, next));
                        }
                    };
                    for &t in &self.work.around[c as usize] {
                        let tri = self.work.triangles[t as usize];
                        let i = tri.iter().position(|&v| v == c).expect("a corner");
                        let (x, y) = (tri[(i + 1) % 3], tri[(i + 2) % 3]);
                        if x == q || y == q {
                            if !self.barrier.contains(&key(c, q)) {
                                best = Some((f64::INFINITY, At::Point(q)));
                                break;
                            }
                            continue;
                        }
                        // The cut goes on where the side across from the
                        // point runs from the right of the plane to its
                        // left; where it runs from the left to the right,
                        // the plane leaves backwards. The points may be a
                        // little off the triangles of a curved surface, so
                        // that lengths do not tell.
                        let (sx, sy) = (side(self.at(x)), side(self.at(y)));
                        let (right, left) = (Ordering::Less, Ordering::Greater);
                        if sx == Ordering::Equal && sy == left && !visited.contains(&x) {
                            consider(self.at(x), At::Point(x));
                        }
                        if sy == Ordering::Equal && sx == right && !visited.contains(&y) {
                            consider(self.at(y), At::Point(y));
                        }
                        if sx == right && sy == left && !crossed.contains(&key(x, y)) {
                            consider(crossing(self.at(x), self.at(y)), At::Cross(x, y, t));
                        }
                    }
                    let Some((_, next)) = best else {
                        return Err(none());
                    };
                    if let At::Point(v) = next {
                        visited.insert(v);
                    }
                    at = next;
                }
                At::Cross(a, b, from) => {
                    if self.barrier.contains(&key(a, b)) {
                        return Err(self.cut_by.get(&key(a, b)).copied().into_iter().collect());
                    }
                    if !crossed.insert(key(a, b)) {
                        return Err(none());
                    }
                    steps.push(at);
                    let others: Vec<u32> = self
                        .work
                        .edge_triangles(a, b)
                        .into_iter()
                        .filter(|&t| t != from)
                        .collect();
                    let &[t] = others.as_slice() else {
                        return Err(none());
                    };
                    let z = self.work.third(t, a, b);
                    let sz = side(self.at(z));
                    at = if sz == Ordering::Equal {
                        if !visited.insert(z) {
                            return Err(none());
                        }
                        At::Point(z)
                    } else if sz == side(self.at(a)) {
                        At::Cross(z, b, t)
                    } else {
                        At::Cross(a, z, t)
                    };
                }
            }
        }
        if !arrived {
            return Err(none());
        }
        let mut path = vec![p];
        for step in &steps[1..] {
            match *step {
                At::Point(v) => {
                    if path.last() != Some(&v) {
                        path.push(v);
                    }
                }
                At::Cross(a, b, _) => {
                    if self.work.edge_triangles(a, b).is_empty() {
                        return Err(none());
                    }
                    let x = crossing(self.at(a), self.at(b));
                    path.push(self.split(a, b, x));
                }
            }
        }
        for w in path.windows(2) {
            if self.work.edge_triangles(w[0], w[1]).is_empty() {
                return Err(none());
            }
        }
        for w in path.windows(2) {
            self.barrier.insert(key(w[0], w[1]));
            self.cut_by.insert(key(w[0], w[1]), f);
        }
        for &v in &path {
            self.protected[v as usize] = true;
            let edges = self.point_of.entry(v).or_default();
            if !edges.contains(&f) {
                edges.push(f);
            }
        }
        Ok(path)
    }

    /// The triangle with the edge from `a` to `b`, if there is one.
    fn left_of(&self, a: u32, b: u32) -> Option<u32> {
        self.work.around[a as usize].iter().copied().find(|&t| {
            let tri = self.work.triangles[t as usize];
            (0..3).any(|i| tri[i] == a && tri[(i + 1) % 3] == b)
        })
    }

    /// The parts the cut triangles fall into, across edges that are not
    /// barriers: a part for every live triangle.
    fn parts(&self) -> Vec<usize> {
        let mut part = vec![usize::MAX; self.work.triangles.len()];
        let mut count = 0;
        for start in 0..self.work.triangles.len() {
            if !self.work.alive[start] || part[start] != usize::MAX {
                continue;
            }
            part[start] = count;
            let mut stack = vec![start as u32];
            while let Some(t) = stack.pop() {
                let [a, b, c] = self.work.triangles[t as usize];
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    if self.barrier.contains(&key(u, v)) {
                        continue;
                    }
                    for s in self.work.edge_triangles(u, v) {
                        if part[s as usize] == usize::MAX {
                            part[s as usize] = count;
                            stack.push(s);
                        }
                    }
                }
            }
            count += 1;
        }
        part
    }

    /// Put the triangles back into the whole mesh, in place of those of the
    /// patch. Returns the point of the whole mesh of every point.
    fn write_back(&self, work: &mut Work, patch: u32) -> Vec<u32> {
        for t in 0..work.triangles.len() {
            if work.alive[t] && work.patch[t] == patch {
                work.remove_triangle(t as u32);
            }
        }
        let mut map = Vec::with_capacity(self.work.points.len());
        for (v, &position) in self.work.points.iter().enumerate() {
            match self.global.get(v) {
                Some(&g) => {
                    work.points[g as usize] = position;
                    map.push(g);
                }
                None => map.push(work.add_point(position)),
            }
        }
        for t in 0..self.work.triangles.len() {
            if self.work.alive[t] {
                let triangle = self.work.triangles[t].map(|v| map[v as usize]);
                work.add_triangle(triangle, patch);
            }
        }
        map
    }
}

/// Most attempts at clearing the way for taking a cut point away, as for
/// the points on ridges (guide 6.2, step 1).
const REMOVE_ATTEMPTS: usize = 16;

/// Layers 6.5: take away the points of a cut that are not its ends, by
/// collapsing each along the cut (guide 6.2, step 1), so that the cut
/// becomes one edge. A collapse is done if it keeps the connectivity and
/// every triangle it changes faces as `facing`, a triangle of the patch,
/// does. Returns false if a point cannot be taken away.
fn remove_cut_points(work: &mut Work, path: &[u32], facing: [Vec3; 3]) -> bool {
    let can = |work: &Work, gone: u32, kept: u32| {
        let shared = work.edge_triangles(gone, kept);
        if shared.is_empty() {
            return false;
        }
        let mut opposite: Vec<u32> = shared.iter().map(|&t| work.third(t, gone, kept)).collect();
        opposite.sort_unstable();
        let near_kept = work.neighbors(kept);
        let common: Vec<u32> = work
            .neighbors(gone)
            .into_iter()
            .filter(|v| near_kept.binary_search(v).is_ok())
            .collect();
        if common != opposite {
            return false;
        }
        let target = work.points[kept as usize];
        work.around[gone as usize]
            .iter()
            .filter(|t| !shared.contains(t))
            .all(|&t| normals_sign(work.with_point(t, gone, target), facing) == Ordering::Greater)
    };
    let blocking = |work: &Work, v: u32, w: u32| {
        let opposite: Vec<u32> = work
            .edge_triangles(v, w)
            .iter()
            .map(|&t| work.third(t, v, w))
            .collect();
        let near_w = work.neighbors(w);
        work.neighbors(v)
            .into_iter()
            .find(|x| near_w.binary_search(x).is_ok() && !opposite.contains(x))
    };
    let previous = path[0];
    for i in 1..path.len() - 1 {
        let v = path[i];
        let next = path[i + 1];
        let mut done = false;
        for _ in 0..REMOVE_ATTEMPTS {
            if let Some(target) = [previous, next].into_iter().find(|&w| can(work, v, w)) {
                work.collapse(v, target);
                done = true;
                break;
            }
            // Layers 6.5: flip the edges at the point until one triangle is
            // left, and take that away. Flips that leave more than one
            // may let a collapse through.
            let before = work.around[v as usize].len();
            if remove_by_flips(work, v, facing) {
                done = true;
                break;
            }
            if work.around[v as usize].len() < before {
                continue;
            }
            let Some(blocking) = blocking(work, v, previous).or_else(|| blocking(work, v, next))
            else {
                break;
            };
            let middle = midpoint(work.points[v as usize], work.points[blocking as usize]);
            work.split(v, blocking, middle);
        }
        if !done {
            return false;
        }
    }
    true
}

/// Layers 6.5: take a point of a cut away by flipping the edges at it,
/// on the side of the cut that is kept, until one triangle is left, and
/// taking that triangle away. A flip is done if both new triangles face as
/// `facing` does. Returns false, with some edges flipped, if it cannot.
fn remove_by_flips(work: &mut Work, v: u32, facing: [Vec3; 3]) -> bool {
    let limit = 4 * work.around[v as usize].len() + 8;
    for _ in 0..limit {
        let around = work.around[v as usize].clone();
        if let [last] = around[..] {
            work.remove_triangle(last);
            return true;
        }
        let mut flipped = false;
        for w in work.neighbors(v) {
            let Some((t0, t1, c, d)) = work.wings(v, w) else {
                continue;
            };
            if c == d || !work.edge_triangles(c, d).is_empty() {
                continue;
            }
            let p = |u: u32| work.points[u as usize];
            // (v, w, c) and (w, v, d) become (v, d, c) and (d, w, c).
            let faces = [[p(v), p(d), p(c)], [p(d), p(w), p(c)]];
            if faces
                .iter()
                .all(|&face| normals_sign(face, facing) == Ordering::Greater)
            {
                work.replace_point(t0, w, d);
                work.replace_point(t1, v, c);
                flipped = true;
                break;
            }
        }
        if !flipped {
            return false;
        }
    }
    false
}

/// The outer edge cut into a patch (layers 6.5).
struct Carved {
    local: Local,
    elements: Vec<Element>,
    /// The point of `local` of every point of the layers put in by cutting.
    inserted: BTreeMap<PointKey, u32>,
    /// The edges of the outer edge, with their length.
    frontier: Vec<(PointKey, PointKey, f64)>,
    /// The edges of the border under the layers.
    covered: BTreeSet<(u32, u32)>,
}

impl<'a> Builder<'a> {
    /// Layers 6.5: cut the outer edge of the layers into the triangles of
    /// the patch, find where layers meet or overlap, and take the
    /// triangles under the layers away. On failure, the curves to lower.
    fn attempt(&mut self, work: &Work, patch: u32, state: &State) -> Result<Carved, Vec<Item>> {
        let elements = self.elements(state);
        let mut uses: BTreeMap<(PointKey, PointKey), Vec<(usize, usize)>> = BTreeMap::new();
        for (e, element) in elements.iter().enumerate() {
            let n = element.corners.len();
            for i in 0..n {
                let (a, b) = (element.corners[i].key, element.corners[(i + 1) % n].key);
                uses.entry((a.min(b), a.max(b))).or_default().push((e, i));
            }
        }
        let ends = |(e, i): (usize, usize)| {
            let corners = &elements[e].corners;
            (corners[i], corners[(i + 1) % corners.len()])
        };
        let mut blame: Vec<Item> = Vec::new();
        let mut covered: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut frontier: Vec<(usize, usize)> = Vec::new();
        for (&(a, b), list) in &uses {
            let on_border = match (a, b) {
                (PointKey::Grid(x), PointKey::Grid(y)) => self.segments.contains(&key(x, y)),
                _ => false,
            };
            let opposite = list.len() == 2 && {
                let (first, second) = (ends(list[0]), ends(list[1]));
                first.0.key == second.1.key
            };
            // An edge of the border has faces of the layers on one side,
            // or on both where the patch lies on both sides of its ridge.
            if on_border && (list.len() == 1 || opposite) {
                for &use_ in list {
                    let (from, to) = ends(use_);
                    if let (PointKey::Grid(x), PointKey::Grid(y)) = (from.key, to.key) {
                        covered.insert((x, y));
                    }
                }
            } else if !on_border && list.len() == 1 {
                frontier.push(list[0]);
            } else if on_border || !opposite {
                // Faces of the layers lie on each other.
                for &(e, i) in list {
                    blame.extend(&elements[e].edges[i]);
                }
            }
        }
        if !blame.is_empty() {
            return Err(blame);
        }
        frontier.sort_unstable();
        let owners = |f: usize| elements[frontier[f].0].edges[frontier[f].1].clone();
        let mut local = Local::cut(work, patch, &self.segments);
        let mut inserted: BTreeMap<PointKey, u32> = BTreeMap::new();
        // The edges of the outer edge at every point of it.
        let mut at_point: BTreeMap<PointKey, Vec<usize>> = BTreeMap::new();
        for (f, &edge) in frontier.iter().enumerate() {
            let (from, to) = ends(edge);
            for p in [from, to] {
                at_point.entry(p.key).or_default().push(f);
            }
        }
        // Edge by edge: put in its two ends, if they are not in yet, and
        // cut it. Points further along are not in yet, so that a cut does
        // not meet them where the outer edge goes straight on.
        let mut paths = Vec::with_capacity(frontier.len());
        for (f, &edge) in frontier.iter().enumerate() {
            let (from, to) = ends(edge);
            for p in [from, to] {
                if inserted.contains_key(&p.key) {
                    continue;
                }
                let local_point = match p.key {
                    PointKey::Grid(g) => local.of_global.get(&g).copied(),
                    _ => local.insert(p.at),
                };
                let edges = &at_point[&p.key];
                match local_point {
                    Some(v) => {
                        inserted.insert(p.key, v);
                        local
                            .point_of
                            .insert(v, edges.iter().map(|&g| g as u32).collect());
                    }
                    None => {
                        return Err(edges.iter().flat_map(|&g| owners(g)).collect());
                    }
                }
            }
            let normal = |p: CurvePoint| area_normal(self.shape.corners(p.triangle));
            match local.carve(
                f as u32,
                inserted[&from.key],
                inserted[&to.key],
                normal(from),
                normal(to),
            ) {
                Ok(path) => paths.push(path),
                Err(met) => {
                    // Layers 6.5: both edges that met lose a layer at their ends.
                    let mut blame = owners(f);
                    blame.extend(met.iter().flat_map(|&g| owners(g as usize)));
                    return Err(blame);
                }
            }
        }
        // Mark the parts: the side of the layers from the edges of the
        // border under the layers and from the inner side of the outer
        // edge; the other side from the rest (layers 6.5, overlaps).
        let part = local.parts();
        let count = part
            .iter()
            .filter(|&&p| p != usize::MAX)
            .max()
            .map_or(0, |&p| p + 1);
        let (mut layer, mut rest) = (vec![false; count], vec![false; count]);
        let (mut layer_side, mut rest_side) = (vec![Vec::new(); count], vec![Vec::new(); count]);
        for (f, path) in paths.iter().enumerate() {
            for w in path.windows(2) {
                if let Some(t) = local.left_of(w[0], w[1]) {
                    layer[part[t as usize]] = true;
                    layer_side[part[t as usize]].push(f);
                }
                if let Some(t) = local.left_of(w[1], w[0]) {
                    rest[part[t as usize]] = true;
                    rest_side[part[t as usize]].push(f);
                }
            }
        }
        for t in 0..local.work.triangles.len() {
            if !local.work.alive[t] {
                continue;
            }
            let [a, b, c] = local.work.triangles[t];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if !local.border.contains(&key(u, v)) {
                    continue;
                }
                let global = (local.global.get(u as usize), local.global.get(v as usize));
                let under = matches!(global, (Some(&x), Some(&y)) if covered.contains(&(x, y)));
                if under {
                    layer[part[t]] = true;
                } else {
                    rest[part[t]] = true;
                }
            }
        }
        for p in 0..count {
            if layer[p] && rest[p] {
                let side = if rest_side[p].is_empty() {
                    &layer_side[p]
                } else {
                    &rest_side[p]
                };
                blame.extend(side.iter().flat_map(|&f| owners(f)));
            }
        }
        if !blame.is_empty() {
            return Err(blame);
        }
        for t in 0..local.work.triangles.len() {
            if local.work.alive[t] && layer[part[t]] {
                local.work.remove_triangle(t as u32);
            }
        }
        // Layers 6.5: the points cut in that are not grid points of the
        // outer edge are taken away, as on ridges (guide 6.2, step 1).
        for (f, path) in paths.iter().enumerate() {
            let (p, q) = (path[0], path[path.len() - 1]);
            if path.len() > 2 {
                let facing = self.shape.corners(ends(frontier[f]).0.triangle);
                if !remove_cut_points(&mut local.work, path, facing) {
                    return Err(owners(f));
                }
            }
            if local.work.edge_triangles(p, q).is_empty() {
                return Err(owners(f));
            }
        }
        let frontier = frontier
            .iter()
            .map(|&edge| {
                let (from, to) = ends(edge);
                (from.key, to.key, norm(sub(to.at, from.at)))
            })
            .collect();
        Ok(Carved {
            local,
            elements,
            inserted,
            frontier,
            covered,
        })
    }

    /// The sides of the loops a curve belongs to, for the report.
    fn walks_of(&self, key: CurveKey) -> Vec<(usize, usize)> {
        let before =
            |l: usize, s: usize| (s + self.loops[l].walks.len() - 1) % self.loops[l].walks.len();
        let owner_arriving = |l: usize, s: usize| {
            matches!(
                self.loops[l].endings[s],
                Some(
                    Ending::Against {
                        owner_arriving: true
                    } | Ending::Block {
                        owner_arriving: true
                    } | Ending::Taper { arriving: true }
                )
            )
        };
        match key {
            CurveKey::Normal { l, s, .. } => vec![(l, s)],
            CurveKey::Owner { l, s, .. } => {
                vec![(
                    l,
                    if owner_arriving(l, s) {
                        before(l, s)
                    } else {
                        s
                    },
                )]
            }
            CurveKey::Other { l, s, .. } => {
                vec![(
                    l,
                    if owner_arriving(l, s) {
                        s
                    } else {
                        before(l, s)
                    },
                )]
            }
            CurveKey::Corner { l, s } => match self.loops[l].endings[s] {
                Some(Ending::Bisector) => vec![(l, before(l, s)), (l, s)],
                Some(Ending::Nothing) | None => Vec::new(),
                _ => vec![(
                    l,
                    if owner_arriving(l, s) {
                        before(l, s)
                    } else {
                        s
                    },
                )],
            },
        }
    }
}

/// The grid points of a side of a ridge, in the order it is walked, with
/// the normal of the patch at each (layers 6.3). `placed` puts them on
/// the curve of a curved ridge (guide 6.4): the growth curves take their
/// directions from there, but start on its edges, as the triangles
/// beside the curve go onto the curved surface afterwards, which moves
/// the points on them with the edges onto the curve.
fn walk_points(
    shape: &Shape,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    (placed, bends): (&[Vec<Vec3>], &[Vec<Option<Vec3>>]),
    ridge_points: &[Vec<u32>],
    walk: Walk,
) -> Vec<GridPoint> {
    let chain = &graph.ridges[walk.ridge].points;
    let last = chain.len() - 1;
    let closed = chain[0] == chain[last];
    // The points before and after point `c` of the ridge, as it is walked;
    // at an end of an open ridge, the end itself (the caller puts in the
    // normal at corners).
    let around = |c: usize| {
        let before = if c > 0 {
            chain[c - 1]
        } else if closed {
            chain[last - 1]
        } else {
            chain[c]
        };
        let after = if c < last {
            chain[c + 1]
        } else if closed {
            chain[1]
        } else {
            chain[c]
        };
        if walk.forward {
            (before, after)
        } else {
            (after, before)
        }
    };
    let points = &grid[walk.ridge];
    let mut out: Vec<GridPoint> = points
        .points
        .iter()
        .zip(&points.segments)
        .zip(&ridge_points[walk.ridge])
        .zip(&placed[walk.ridge])
        .zip(&bends[walk.ridge])
        .map(|((((&at, &segment), &global), &place), &bend)| {
            let (a, b) = (chain[segment], chain[segment + 1]);
            let at_point = |c: usize| {
                let (u, w) = around(c);
                shape.normal_between(u, chain[c], w)
            };
            let (normal, triangle) = if at == shape.mesh.points[a as usize] {
                at_point(segment)
            } else if at == shape.mesh.points[b as usize] {
                at_point(segment + 1)
            } else {
                let (u, v) = if walk.forward { (a, b) } else { (b, a) };
                let k = shape.half_edge(u, v).expect("the patch is on this side");
                (area_normal(shape.corners(k)), k)
            };
            GridPoint {
                at,
                toward: place,
                bend,
                global,
                normal,
                triangle,
            }
        })
        .collect();
    if !walk.forward {
        out.reverse();
    }
    out
}

/// Layers 6.8, `N_l`: how many times a point of the layers is moved
/// towards its place on the curved surface (layers 6.3).
const LIFT_ROUNDS: usize = 8;

/// Layers 6.8, `N_r`: how many times the direction of a growth curve is
/// taken again from where its step came, and the step made anew (layers
/// 6.3).
const RETAKE_ROUNDS: usize = 3;

/// Most attempts at cutting the outer edge of a patch. Every failed one
/// lowers the number of layers somewhere, so this is reached only when
/// something is wrong.
const MAX_ATTEMPTS: usize = 1 << 16;

/// Layers 6.3 to 6.6: make the layers of a patch. `work` is the mesh being
/// made after its ridges got their grid points (guide 6.2, step 1); the
/// triangles of the patch are replaced by those of the rest of it, outside
/// the outer edge of the layers. `grid` and `ridge_points` are the grid
/// points with the heights of the layers in them (layers 6.2), `placed`
/// how many heights every ridge got at its ends.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_patch(
    work: &mut Work,
    mesh: &TriMesh,
    graph: &RidgeGraph,
    curved: &CurvedSurface,
    grid: &[RidgePoints],
    ridge_points: &[Vec<u32>],
    (placed, tilts): (&[[usize; 2]], &Tilts),
    patch: u32,
    options: &SurfaceOptions,
) -> Result<PatchLayers, Error> {
    let ends = (placed, tilts);
    let (mut builder, start) = prepare(
        mesh,
        graph,
        curved,
        grid,
        ridge_points,
        ends,
        patch,
        options,
    )?;
    let mut state = start.clone();
    let mut carved = None;
    for _ in 0..MAX_ATTEMPTS {
        while builder.round(&mut state, false) {}
        match builder.attempt(work, patch, &state) {
            Ok(done) => {
                carved = Some(done);
                break;
            }
            Err(blame) => {
                // Layers 6.4, condition 4: one layer less where they met.
                let mut lowered = false;
                for item in blame {
                    let count = state.count(item);
                    if count > 0 {
                        lowered |= state.lower(item, count - 1);
                    }
                }
                if !lowered {
                    return Err(Error::Patches(vec![(
                        patch,
                        "cannot have the outer edge of its layers cut into it".into(),
                    )]));
                }
            }
        }
    }
    let Some(carved) = carved else {
        return Err(Error::Patches(vec![(
            patch,
            "has layers that did not settle".into(),
        )]));
    };
    let map = carved.local.write_back(work, patch);
    // The faces, by points of the mesh or points of their own.
    let mut own: BTreeMap<PointKey, u32> = BTreeMap::new();
    let mut points = Vec::new();
    let mut faces = Vec::with_capacity(carved.elements.len());
    for element in &carved.elements {
        let corners = element
            .corners
            .iter()
            .map(|p| match p.key {
                PointKey::Grid(g) => LayerCorner::Mesh(g),
                key => match carved.inserted.get(&key) {
                    Some(&v) => LayerCorner::Mesh(map[v as usize]),
                    None => LayerCorner::Own(*own.entry(key).or_insert_with(|| {
                        points.push(p.at);
                        points.len() as u32 - 1
                    })),
                },
            })
            .collect();
        faces.push(corners);
    }
    // The heights of the last layers next to the edges of the outer edge
    // (layers 5.2, L6).
    let mut lengths: BTreeMap<PointKey, Vec<f64>> = BTreeMap::new();
    for &(a, b, length) in &carved.frontier {
        lengths.entry(a).or_default().push(length);
        lengths.entry(b).or_default().push(length);
    }
    let mut tops = Vec::new();
    for item in builder.sequences(&state).iter().flat_map(|seq| &seq.items) {
        let curve = &builder.curves[&item.key];
        let m = state.count(*item);
        if m > 0
            && let Some(at) = lengths.get(&curve.points[m].key)
        {
            let height = norm(sub(curve.points[m].at, curve.points[m - 1].at));
            tops.push((height, at.iter().sum::<f64>() / at.len() as f64));
        }
    }
    let (sides, max_step) = builder.report(start, &state, graph, patch);
    // Layers 6.6: the rest of a structured grid is a grid too. That needs
    // all the layers everywhere, and the outer edge divided into the sides
    // of the rest, by the ridges whose layers it bounds.
    let mut outer = Vec::new();
    if options.method_of(patch as usize) == PatchMethod::StructuredQuads {
        if let Some(side) = sides.iter().find(|side| side.least < side.wanted) {
            return Err(Error::Patches(vec![(
                patch,
                format!(
                    "cannot have its layers with the rest of it as a structured grid: the \
                     layers on the {} side of ridge {} come down to {} of the {} set in \
                     places; a structured grid needs all of them everywhere",
                    side.side, side.ridge, side.least, side.wanted
                ),
            )]));
        }
        let point = |k: PointKey| match k {
            PointKey::Grid(g) => Some(g),
            key => carved.inserted.get(&key).map(|&v| map[v as usize]),
        };
        for &(a, b, _) in &carved.frontier {
            // The curve of one end, at least, starts inside a side.
            let ridge = [a, b].into_iter().find_map(|k| match k {
                PointKey::Curve(CurveKey::Normal { l, s, .. }, _) => {
                    Some(builder.loops[l].walks[s].ridge)
                }
                _ => None,
            });
            match (point(a), point(b), ridge) {
                (Some(p), Some(q), Some(r)) => outer.push((key(p, q), graph.ridges[r].id)),
                _ => {
                    return Err(Error::Patches(vec![(
                        patch,
                        "cannot have the rest of it as a structured grid: a ridge with \
                         layers has no grid point outside the corners of its layers"
                            .into(),
                    )]));
                }
            }
        }
        outer.sort_unstable();
    }
    Ok(PatchLayers {
        patch,
        faces,
        points,
        sides,
        max_step,
        tops,
        covered: carved.covered.iter().map(|&(a, b)| key(a, b)).collect(),
        outer,
    })
}

/// Layers 6.3: the sides of the patch, their grid points and settings, and
/// how the layers end at every corner; with the numbers of layers to start
/// from, those of the blocks.
#[allow(clippy::too_many_arguments)]
fn prepare<'a>(
    mesh: &'a TriMesh,
    graph: &'a RidgeGraph,
    curved: &'a CurvedSurface,
    grid: &[RidgePoints],
    ridge_points: &[Vec<u32>],
    (placed, tilts): (&[[usize; 2]], &Tilts),
    patch: u32,
    options: &SurfaceOptions,
) -> Result<(Builder<'a>, State), Error> {
    // Layers 6.6: every corner of a structured grid is an inward one.
    let grid_patch = options.method_of(patch as usize) == PatchMethod::StructuredQuads;
    let shape = Shape::new(mesh, graph, patch);
    let sides = ridge_sides(mesh, graph);
    let loops = border_loops(&shape, graph, &sides, patch)
        .map_err(|why| Error::Patches(vec![(patch, format!("cannot have layers: {why}"))]))?;
    // Layers 6.3: the growth curves of a curved ridge take their
    // directions from its grid points on its curve (guide 6.4).
    let curved_ridges = options.curved_ridges(graph);
    let curves = RidgeCurves::new(mesh, graph, |r| curved_ridges[r]);
    let on_curves = curves.grid_points(mesh, graph, grid);
    let bends = curves.grid_bends(mesh, graph, grid);
    let mut segments = BTreeSet::new();
    let mut data = Vec::with_capacity(loops.len());
    for border in loops {
        let n = border.walks.len();
        let mut points: Vec<Vec<GridPoint>> = border
            .walks
            .iter()
            .map(|&w| walk_points(&shape, graph, grid, (&on_curves, &bends), ridge_points, w))
            .collect();
        // At a corner, the normal of the patch from the triangles between
        // the side that arrives and the side that leaves.
        let chain = |w: Walk| {
            let mut chain = graph.ridges[w.ridge].points.clone();
            if !w.forward {
                chain.reverse();
            }
            chain
        };
        for s in 0..n {
            if border.angles[s].is_none() {
                continue;
            }
            let before = chain(border.walks[(s + n - 1) % n]);
            let after = chain(border.walks[s]);
            let (normal, triangle) =
                shape.normal_between(before[before.len() - 2], after[0], after[1]);
            points[s][0].normal = normal;
            points[s][0].triangle = triangle;
            let previous = &mut points[(s + n - 1) % n];
            let end = previous.len() - 1;
            previous[end].normal = normal;
            previous[end].triangle = triangle;
        }
        for side in &points {
            for w in side.windows(2) {
                segments.insert(key(w[0].global, w[1].global));
            }
        }
        let settings: Vec<Option<LayerSetting>> = border
            .walks
            .iter()
            .map(|w| setting_of(options, w.ridge, w.side()))
            .collect();
        let mut endings = Vec::with_capacity(n);
        let mut reach = Vec::with_capacity(n);
        for s in 0..n {
            let (a, b) = (border.walks[(s + n - 1) % n], border.walks[s]);
            let set = options.corner_ends.get(&(b.start_point(graph), patch));
            let ending = border.angles[s]
                .map(|angle| {
                    Ending::at(
                        angle,
                        options.layer_end_angle_deg,
                        grid_patch,
                        set.copied(),
                        (settings[(s + n - 1) % n], graph.ridges[a.ridge].id),
                        (settings[s], graph.ridges[b.ridge].id),
                    )
                })
                .transpose()
                .map_err(|why| Error::Patches(vec![(patch, why)]))?;
            // The heights the arriving side got at its end, and the
            // leaving side at its start.
            let on_a = placed[a.ridge][a.finish_end()];
            let on_b = placed[b.ridge][b.start_end()];
            reach.push(match ending {
                Some(Ending::Against {
                    owner_arriving: true,
                }) => (on_b, 0),
                Some(Ending::Against {
                    owner_arriving: false,
                }) => (on_a, 0),
                Some(Ending::Block {
                    owner_arriving: true,
                }) => (on_b, on_a),
                Some(Ending::Block {
                    owner_arriving: false,
                }) => (on_a, on_b),
                _ => (0, 0),
            });
            endings.push(ending);
        }
        // Layers 6.3: where the layers of a side end on the side beside it,
        // their growth curves go along that side, layer by layer.
        let tilts = (0..n)
            .map(|s| {
                let Some(setting) = settings[s] else {
                    return (Vec::new(), Vec::new());
                };
                let own = border.walks[s];
                let at = |end: usize| {
                    tilts
                        .get(&(own.ridge, own.side().index(), end))
                        .filter(|tilts| tilts.len() == setting.layers as usize)
                        .cloned()
                        .unwrap_or_else(|| vec![0.0; setting.layers as usize])
                };
                (at(own.start_end()), at(own.finish_end()))
            })
            .collect();
        let along = points
            .iter()
            .map(|side| {
                let mut lengths = vec![0.0];
                for w in side.windows(2) {
                    lengths.push(lengths[lengths.len() - 1] + norm(sub(w[1].at, w[0].at)));
                }
                let total = lengths[lengths.len() - 1];
                lengths
                    .iter()
                    .map(|l| if total > 0.0 { l / total } else { 0.0 })
                    .collect()
            })
            .collect();
        data.push(LoopData {
            walks: border.walks,
            points,
            settings,
            angles: border.angles,
            endings,
            reach,
            tilts,
            along,
        });
    }
    let builder = Builder {
        shape,
        curved,
        loops: data,
        curves: BTreeMap::new(),
        blocks: BTreeMap::new(),
        valid: BTreeMap::new(),
        segments,
    };
    let mut start = State::default();
    for (l, lp) in builder.loops.iter().enumerate() {
        for (s, ending) in lp.endings.iter().enumerate() {
            if matches!(ending, Some(Ending::Block { .. })) {
                start.blocks.insert((l, s), lp.reach[s]);
            }
        }
    }
    Ok((builder, start))
}

impl<'a> Builder<'a> {
    /// What was made on every side with layers (layers 5.2, L5), and the
    /// most layers by which neighboring curves differ (L3). `start` is
    /// the state the numbers were lowered from, `state` where they ended.
    fn report(
        &mut self,
        start: State,
        state: &State,
        graph: &RidgeGraph,
        patch: u32,
    ) -> (Vec<SideLayers>, u32) {
        let mut plan = start;
        while self.round(&mut plan, true) {}
        let sequences = self.sequences(state);
        let mut max_step = 0;
        for seq in &sequences {
            for (a, b) in seq.pairs() {
                max_step = max_step.max(state.count(a).abs_diff(state.count(b)) as u32);
            }
        }
        let mut report: BTreeMap<(usize, usize), (u32, u32, Vec<Vec3>)> = BTreeMap::new();
        for item in sequences.iter().flat_map(|seq| &seq.items) {
            let curve = &self.curves[&item.key];
            let m = state.count(*item);
            let fewer = plan.counts.get(&item.key).is_some_and(|&want| m < want)
                || match item.tie {
                    Tie::Own => false,
                    Tie::Alpha(l, s) | Tie::Beta(l, s) => {
                        state.blocks[&(l, s)] != plan.blocks[&(l, s)]
                    }
                };
            for walk in self.walks_of(item.key) {
                let entry = report.entry(walk).or_insert((u32::MAX, 0, Vec::new()));
                if !matches!(item.key, CurveKey::Corner { .. }) {
                    entry.0 = entry.0.min(m as u32);
                    entry.1 = entry.1.max(m as u32);
                }
                if fewer {
                    entry.2.push(curve.points[0].at);
                }
            }
        }
        let mut sides = Vec::new();
        for (l, lp) in self.loops.iter().enumerate() {
            for (s, walk) in lp.walks.iter().enumerate() {
                let Some(setting) = lp.settings[s] else {
                    continue;
                };
                let (least, most, fewer) = report.remove(&(l, s)).unwrap_or((0, 0, Vec::new()));
                sides.push(SideLayers {
                    ridge: graph.ridges[walk.ridge].id,
                    place: walk.ridge,
                    side: walk.side(),
                    patch,
                    first_height: setting.first_height,
                    growth: setting.growth,
                    wanted: setting.layers,
                    least: if least == u32::MAX { 0 } else { least },
                    most,
                    fewer,
                });
            }
        }
        (sides, max_step)
    }
}

/// The layers as they will be made, drawn before the surface mesh is:
/// their faces, and what was made on every side with layers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerPreview {
    /// The grid points of the ridges, as [`layer_grid`] gives them.
    pub grid: Vec<RidgePoints>,
    /// The faces of the layers: the patch each lies on, and its corners
    /// (four, or three where the number of layers changes).
    pub faces: Vec<(u32, Vec<Vec3>)>,
    pub sides: Vec<SideLayers>,
}

/// The layers of `options`, found as the surface mesh finds them (theory:
/// layers 6.2 to 6.4) but without cutting their outer edge into the
/// patches (6.5): where layers meet other layers (6.4, condition 4), the
/// surface mesh makes fewer than these.
pub fn layer_preview(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> Result<LayerPreview, Error> {
    let plan = plan_ends(mesh, graph, grid, options)?;
    let mut out = LayerPreview::default();
    if plan.patches.is_empty() {
        out.grid = plan.grid;
        return Ok(out);
    }
    // The grid points stand for points of the mesh being made: those at
    // the ends of a ridge are points of the surface, shared with the
    // ridges that meet there; the others are numbered after them.
    let mut next = mesh.points.len() as u32;
    let ridge_points: Vec<Vec<u32>> = graph
        .ridges
        .iter()
        .zip(&plan.grid)
        .map(|(ridge, points)| {
            let last = points.points.len() - 1;
            (0..=last)
                .map(|i| {
                    if i == 0 {
                        ridge.points[0]
                    } else if i == last {
                        ridge.points[ridge.points.len() - 1]
                    } else {
                        next += 1;
                        next - 1
                    }
                })
                .collect()
        })
        .collect();
    // Layers 6.3: the layers are grown on the curved surface (guide 6.4).
    let ridge_curved = options.curved_ridges(graph);
    let curves = RidgeCurves::new(mesh, graph, |r| ridge_curved[r]);
    let curved = CurvedSurface::new(mesh, graph, &curves, |patch| options.is_curved(patch));
    for &patch in &plan.patches {
        let (mut builder, start) = prepare(
            mesh,
            graph,
            &curved,
            &plan.grid,
            &ridge_points,
            (&plan.placed, &plan.tilts),
            patch,
            options,
        )?;
        let mut state = start.clone();
        while builder.round(&mut state, false) {}
        for element in builder.elements(&state) {
            out.faces.push((
                patch,
                element.corners.iter().map(|corner| corner.lifted).collect(),
            ));
        }
        out.sides
            .extend(builder.report(start, &state, graph, patch).0);
    }
    out.grid = plan.grid;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::{RidgeOptions, RidgeSet};
    use crate::spacing::distribute_points;
    use crate::surface::{SurfaceCheck, SurfaceMesh, check_surface, generate_surface};

    /// A flat square of side 1 in the xy plane, facing +z, in `n` by `n`
    /// squares of two triangles each.
    pub(crate) fn square(n: usize) -> TriMesh {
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

    pub(crate) struct Case {
        pub mesh: TriMesh,
        pub ridges: RidgeSet,
        pub size: f64,
        /// Whether the points go onto the curved surface (guide 6.4).
        pub curved: bool,
        /// The patches made as structured grids (quad-surface-meshing 6).
        pub grids: Vec<usize>,
        /// How the layers end at corners of patches, where it is set
        /// (layers 5.1, input 7).
        pub corners: BTreeMap<(u32, u32), bool>,
    }

    impl Case {
        pub fn new(mesh: TriMesh, size: f64) -> Self {
            let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
            Case {
                mesh,
                ridges,
                size,
                curved: true,
                grids: Vec::new(),
                corners: BTreeMap::new(),
            }
        }

        /// The point of the mesh at `p`.
        pub fn point(&self, p: Vec3) -> u32 {
            self.mesh
                .points
                .iter()
                .position(|q| norm(sub(*q, p)) < 1e-12)
                .expect("a point there") as u32
        }

        /// The ridge whose points all satisfy `on`, and the side of it with
        /// a patch.
        pub fn ridge(&self, on: impl Fn(Vec3) -> bool) -> usize {
            self.ridges
                .lines()
                .iter()
                .position(|line| {
                    line.points
                        .iter()
                        .all(|&v| on(self.mesh.points[v as usize]))
                })
                .expect("a ridge there")
        }

        /// Set layers on the side of ridge `r` that faces `patch_point`'s
        /// patch... here simply: on every side of the ridge with a patch.
        pub fn layer(&mut self, r: usize, setting: LayerSetting) {
            let graph = self.ridges.graph(&self.mesh);
            let sides = ridge_sides(&self.mesh, &graph);
            let mut layers = self.ridges.lines()[r].layers;
            for side in RidgeSide::BOTH {
                if sides[r][side.index()].is_some() {
                    layers.set(side, Some(setting));
                }
            }
            self.ridges.set_layers(r, layers);
        }

        pub fn options(&self) -> SurfaceOptions {
            let mut options = SurfaceOptions::new(self.size);
            options.layers = self.ridges.lines().iter().map(|l| l.layers).collect();
            options.corner_ends = self.corners.clone();
            let patches = self.ridges.graph(&self.mesh).patches.len();
            if !self.curved {
                options.patch_curved = vec![false; patches];
                options.ridge_curved = vec![false; self.ridges.len()];
            }
            if !self.grids.is_empty() {
                options.patch_method = vec![PatchMethod::Triangles; patches];
                for &patch in &self.grids {
                    options.patch_method[patch] = PatchMethod::StructuredQuads;
                }
            }
            options
        }

        pub fn run(&self) -> (SurfaceMesh, SurfaceCheck, Vec<RidgePoints>) {
            let graph = self.ridges.graph(&self.mesh);
            let grid = distribute_points(&self.mesh, &self.ridges, self.size).unwrap();
            let options = self.options();
            let result = generate_surface(&self.mesh, &graph, &grid, &options).unwrap();
            let check = check_surface(&self.mesh, &graph, &grid, &options, &result);
            let layered = layer_grid(&self.mesh, &graph, &grid, &options).unwrap();
            (result, check, layered)
        }

        pub fn preview(&self) -> LayerPreview {
            let graph = self.ridges.graph(&self.mesh);
            let grid = distribute_points(&self.mesh, &self.ridges, self.size).unwrap();
            layer_preview(&self.mesh, &graph, &grid, &self.options()).unwrap()
        }
    }

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    /// Write a mesh for looking at, when `PMESH_DUMP` names a folder.
    pub(crate) fn dump(name: &str, result: &SurfaceMesh) {
        if let Ok(folder) = std::env::var("PMESH_DUMP") {
            let path = std::path::Path::new(&folder).join(format!("{name}.obj"));
            crate::io::write_surface_mesh(&path, result, crate::io::vtk::VtkEncoding::Ascii)
                .unwrap();
        }
    }

    fn has_point(mesh: &TriMesh, p: Vec3) -> bool {
        mesh.points.iter().any(|q| norm(sub(*q, p)) < 1e-12)
    }

    // Layers 6.9 (required): layers on one side of a flat square.
    #[test]
    fn layers_on_one_side_of_a_square() {
        let mut case = Case::new(square(4), 0.1);
        let bottom = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.01, 1.2, 5);
        case.layer(bottom, layers);
        let (result, check, grid) = case.run();
        dump("one_side", &result);
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        // The points of the layers are at the heights over the grid points
        // of the ridge, away from its ends.
        for x in [0.3, 0.5, 0.7] {
            for &h in &s[1..] {
                assert!(
                    has_point(&result.mesh, [x, h, 0.0]),
                    "no point at ({x}, {h})"
                );
            }
        }
        // The sides next to it got grid points at the heights (6.2).
        for x in [0.0, 1.0] {
            let side = case.ridge(|p| p[0] == x);
            for &h in &s[1..] {
                assert!(
                    grid[side].points.iter().any(|p| (p[1] - h).abs() < 1e-12),
                    "ridge at x = {x} has no grid point at {h}"
                );
            }
        }
        let layers_check = check.layers.expect("layers");
        assert_eq!(layers_check.not_convex, 0);
        assert!(layers_check.max_step <= 1);
        assert_eq!(layers_check.quads, 10 * 5, "{layers_check:#?}");
    }

    // The layers drawn before the surface mesh is made are those it makes,
    // where no layers meet: here two sides that meet in a block.
    #[test]
    fn the_preview_has_the_layers_that_are_made() {
        let mut case = Case::new(square(4), 0.1);
        let bottom = case.ridge(|p| p[1] == 0.0);
        let left = case.ridge(|p| p[0] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 5));
        case.layer(left, setting(0.01, 1.25, 4));
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let preview = case.preview();
        assert_eq!(preview.grid, grid);
        assert_eq!(preview.sides, result.layers.sides);
        let quads = preview.faces.iter().filter(|f| f.1.len() == 4).count();
        assert_eq!(quads, result.layers.quads.len());
        assert_eq!(preview.faces.len() - quads, result.layers.triangles.len());
        assert!(quads > 0);
    }
}

#[cfg(test)]
mod more_tests {
    use super::tests::{Case, dump, square};
    use super::*;
    use crate::ridge::RidgeSet;
    use crate::surface::RidgeLayers;

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    pub(crate) fn near(mesh: &TriMesh, p: Vec3) -> bool {
        mesh.points.iter().any(|q| norm(sub(*q, p)) < 1e-9)
    }

    /// A flat mesh of unit squares (two triangles each) at the cells
    /// `(i, j)` that `keep` takes, scaled by `cell`.
    pub(crate) fn cells(
        nx: usize,
        ny: usize,
        cell: f64,
        keep: impl Fn(usize, usize) -> bool,
    ) -> TriMesh {
        let mut mesh = TriMesh::default();
        let mut index = BTreeMap::new();
        let mut at = |mesh: &mut TriMesh, i: usize, j: usize| {
            *index.entry((i, j)).or_insert_with(|| {
                mesh.points.push([i as f64 * cell, j as f64 * cell, 0.0]);
                mesh.points.len() as u32 - 1
            })
        };
        for j in 0..ny {
            for i in 0..nx {
                if keep(i, j) {
                    let (a, b, c, d) = (
                        at(&mut mesh, i, j),
                        at(&mut mesh, i + 1, j),
                        at(&mut mesh, i + 1, j + 1),
                        at(&mut mesh, i, j + 1),
                    );
                    mesh.triangles.push([a, b, c]);
                    mesh.triangles.push([a, c, d]);
                }
            }
        }
        mesh
    }

    // Layers 6.9 (required): two sides at a right angle with different
    // layers meet in a block.
    #[test]
    fn layers_at_a_right_angle_make_a_block() {
        let mut case = Case::new(square(4), 0.1);
        let (bottom, left) = (case.ridge(|p| p[1] == 0.0), case.ridge(|p| p[0] == 0.0));
        let (a, b) = (setting(0.01, 1.2, 4), setting(0.02, 1.1, 3));
        case.layer(bottom, a);
        case.layer(left, b);
        let (result, check, grid) = case.run();
        dump("block", &result);
        assert!(check.required_hold(), "{check:#?}");
        let (sa, sb) = (a.distances(), b.distances());
        for &h in &sa[1..] {
            assert!(grid[left].points.iter().any(|p| (p[1] - h).abs() < 1e-12));
        }
        for &h in &sb[1..] {
            assert!(grid[bottom].points.iter().any(|p| (p[0] - h).abs() < 1e-12));
        }
        // The block: a point at the height of each layer from both sides.
        for &x in &sb[1..] {
            for &y in &sa[1..] {
                assert!(
                    near(&result.mesh, [x, y, 0.0]),
                    "no block point at ({x}, {y})"
                );
            }
        }
    }

    // Layers 6.9 (required): two sides with layers around an outward
    // corner of 270 degrees.
    #[test]
    fn layers_around_an_outward_corner() {
        // An L: the cell (1, 1) of a 2 by 2 block is missing.
        let mut case = Case::new(cells(2, 2, 1.0, |i, j| (i, j) != (1, 1)), 0.1);
        let one = |x: f64| x == 1.0;
        let a = case.ridge(|p| one(p[1]) && p[0] >= 1.0);
        let b = case.ridge(|p| one(p[0]) && p[1] >= 1.0);
        let layers = setting(0.01, 1.2, 4);
        case.layer(a, layers);
        case.layer(b, layers);
        let (result, check, _) = case.run();
        dump("outward", &result);
        assert!(check.required_hold(), "{check:#?}");
        // The curve from the corner halves the angle: its points are as far
        // from both sides as the layers.
        for &h in &layers.distances()[1..] {
            assert!(
                near(&result.mesh, [1.0 - h, 1.0 - h, 0.0]),
                "no point at {h}"
            );
        }
    }

    // Layers 6.9 (required): layers end where their ridge goes on flat
    // into one without layers.
    #[test]
    fn layers_end_on_a_flat_corner() {
        let mesh = cells(4, 2, 0.5, |_, _| true);
        let mut case = Case::new(mesh, 0.1);
        // Cut the bottom at (1, 0) by a ridge across the rectangle.
        case.ridges = RidgeSet::default();
        let point = |x: f64, y: f64| {
            case.mesh
                .points
                .iter()
                .position(|p| p[0] == x && p[1] == y)
                .unwrap() as u32
        };
        let paths = [
            vec![point(0.0, 0.0), point(0.5, 0.0), point(1.0, 0.0)],
            vec![point(1.0, 0.0), point(1.5, 0.0), point(2.0, 0.0)],
            vec![point(2.0, 0.0), point(2.0, 0.5), point(2.0, 1.0)],
            vec![
                point(2.0, 1.0),
                point(1.5, 1.0),
                point(1.0, 1.0),
                point(0.5, 1.0),
                point(0.0, 1.0),
            ],
            vec![point(0.0, 1.0), point(0.0, 0.5), point(0.0, 0.0)],
        ];
        for path in &paths {
            case.ridges.add(&case.mesh, path);
        }
        let left = case.ridge(|p| p[1] == 0.0 && p[0] <= 1.0);
        let layers = setting(0.01, 1.2, 4);
        case.layer(left, layers);
        let (result, check, _) = case.run();
        dump("flat_end", &result);
        assert!(check.required_hold(), "{check:#?}");
        let found = check.layers.unwrap();
        assert!(found.max_step <= 1);
        let s = layers.distances();
        // No layer at the end; one at the grid point before it.
        assert!(!near(&result.mesh, [1.0, s[1], 0.0]));
        assert!(near(&result.mesh, [0.9, s[1], 0.0]));
        assert!(!near(&result.mesh, [0.9, s[2], 0.0]));
        assert!(near(&result.mesh, [0.5, s[4], 0.0]));
    }

    // Layers 6.9 (required): layers from two sides that face each other
    // across a narrow gap are made fewer, without meeting, and the places
    // are told of.
    #[test]
    fn layers_across_a_narrow_gap_are_fewer() {
        let mesh = cells(10, 1, 0.1, |_, _| true);
        let mut case = Case::new(mesh, 0.05);
        let (bottom, top) = (case.ridge(|p| p[1] == 0.0), case.ridge(|p| p[1] == 0.1));
        let layers = setting(0.01, 1.3, 6);
        case.layer(bottom, layers);
        case.layer(top, layers);
        let (result, check, _) = case.run();
        dump("narrow", &result);
        assert!(check.required_hold(), "{check:#?}");
        assert_eq!(check.self_intersections, 0);
        let found = check.layers.unwrap();
        for side in &found.sides {
            assert!(side.most < 6, "{side:?}");
            assert!(!side.fewer.is_empty(), "{side:?}");
        }
        // The same every time (layers 6.9, L4).
        let again = case.run().0;
        assert_eq!(again, result);
    }

    // Layers 6.9 (required): different layers on the two sides of a ridge.
    #[test]
    fn layers_on_both_sides_of_a_ridge() {
        let mut case = Case::new(square(4), 0.1);
        let middle: Vec<u32> = (0..=4)
            .map(|j| {
                case.mesh
                    .points
                    .iter()
                    .position(|p| p[0] == 0.5 && p[1] == j as f64 / 4.0)
                    .unwrap() as u32
            })
            .collect();
        case.ridges.add(&case.mesh, &middle);
        let r = case.ridge(|p| p[0] == 0.5);
        let graph = case.ridges.graph(&case.mesh);
        let sides = ridge_sides(&case.mesh, &graph);
        assert!(sides[r][0].is_some() && sides[r][1].is_some() && sides[r][0] != sides[r][1]);
        let (a, b) = (setting(0.01, 1.2, 4), setting(0.02, 1.1, 3));
        let mut both = RidgeLayers::default();
        both.set(RidgeSide::Left, Some(a));
        both.set(RidgeSide::Right, Some(b));
        case.ridges.set_layers(r, both);
        let (result, check, _) = case.run();
        dump("both_sides", &result);
        assert!(check.required_hold(), "{check:#?}");
        // The ridge goes up (or down); its left is where `a` is.
        let line = &case.ridges.lines()[r];
        let up = case.mesh.points[line.points[1] as usize][1]
            > case.mesh.points[line.points[0] as usize][1];
        let (west, east) = if up { (a, b) } else { (b, a) };
        for &h in &west.distances()[1..] {
            assert!(
                near(&result.mesh, [0.5 - h, 0.5, 0.0]),
                "no point west at {h}"
            );
        }
        for &h in &east.distances()[1..] {
            assert!(
                near(&result.mesh, [0.5 + h, 0.5, 0.0]),
                "no point east at {h}"
            );
        }
    }

    /// A quarter of a cylinder of radius 1 around the z axis, between
    /// heights 0 and 1, facing out.
    pub(super) fn quarter_cylinder(n: usize) -> TriMesh {
        let mut mesh = TriMesh::default();
        for j in 0..=n {
            for i in 0..=n {
                let a = std::f64::consts::FRAC_PI_2 * i as f64 / n as f64;
                mesh.points.push([a.cos(), a.sin(), j as f64 / n as f64]);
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

    // Layers 6.9 (required): layers on a curved patch lie on it.
    #[test]
    fn layers_on_a_curved_patch() {
        let mut case = Case::new(quarter_cylinder(12), 0.08);
        // On the input surface, which the checks below compare with, not on
        // the curved surface made from it (guide 6.4).
        case.curved = false;
        let bottom = case.ridge(|p| p[2] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 5));
        let (result, check, _) = case.run();
        dump("cylinder", &result);
        assert!(check.required_hold(), "{check:#?}");
        let surface = Bvh::new(
            (0..case.mesh.triangles.len())
                .map(|t| case.mesh.corners(t))
                .collect(),
        );
        for &q in &result.layers.quads {
            for v in result.quads.corners[q as usize] {
                let p = result.mesh.points[v as usize];
                let (_, d) = surface.nearest(p).unwrap();
                assert!(d < 1e-12, "a point of the layers is {d} off the surface");
            }
        }
        assert!(check.layers.unwrap().not_convex == 0);
    }

    // Layers 6.9 (required): layers as thick as a curved patch is round
    // follow it. They grow from a straight edge of a quarter of a cylinder of
    // radius 1 around it, to 0.83; their ends lie on the arcs at the bottom
    // and the top.
    #[test]
    fn thick_layers_follow_a_curved_patch() {
        let mut case = Case::new(quarter_cylinder(12), 0.1);
        let edge = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.05, 1.2, 8);
        case.layer(edge, layers);
        let (result, check, _) = case.run();
        dump("thick_cylinder", &result);
        assert!(check.required_hold(), "{check:#?}");
        let side = &check.layers.unwrap().sides[0];
        assert_eq!((side.least, side.most), (8, 8), "{side:?}");
        // Every point of the layers is about s_k around the cylinder from the
        // edge. A step h in the plane of a triangle comes to about h - h^3/3
        // around it (h < 0.18 here), so 0.02 is ample for the eight; going
        // straight on from the edge would fall 0.13 short at the last.
        let s = layers.distances();
        for &q in &result.layers.quads {
            for v in result.quads.corners[q as usize] {
                let p = result.mesh.points[v as usize];
                let round = p[1].atan2(p[0]);
                let off = s
                    .iter()
                    .map(|&d| (round - d).abs())
                    .fold(f64::INFINITY, f64::min);
                assert!(off < 0.02, "a point at {round} round, {off} from a height");
            }
        }
    }
}

#[cfg(test)]
mod loop_tests {
    use super::tests::{Case, dump};
    use super::*;

    /// A tube of radius 1 around the z axis, between heights 0 and 1, open
    /// at both ends and facing out: its ridges are two loops without
    /// corners.
    fn tube(n: usize, m: usize) -> TriMesh {
        let mut mesh = TriMesh::default();
        for j in 0..=m {
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                mesh.points.push([a.cos(), a.sin(), j as f64 / m as f64]);
            }
        }
        let at = |i: usize, j: usize| (j * n + i % n) as u32;
        for j in 0..m {
            for i in 0..n {
                mesh.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                mesh.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        mesh
    }

    #[test]
    fn layers_along_a_loop_without_corners() {
        let mut case = Case::new(tube(24, 6), 0.1);
        let bottom = case.ridge(|p| p[2] == 0.0);
        assert!(case.ridges.lines()[bottom].is_closed());
        let layers = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 5,
        };
        case.layer(bottom, layers);
        let (result, check, _) = case.run();
        dump("tube", &result);
        assert!(check.required_hold(), "{check:#?}");
        let found = check.layers.unwrap();
        assert_eq!(
            (found.sides[0].least, found.sides[0].most),
            (5, 5),
            "{found:#?}"
        );
        assert_eq!(found.triangles, 0);
    }
}

#[cfg(test)]
mod meeting_tests {
    use super::tests::Case;
    use super::*;
    use crate::spacing::distribute_points;
    use crate::surface::generate_surface;

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    // Layers 6.2: layers that end on the same end of a ridge, from its two
    // sides, may differ in their number of layers; the ridge gets the
    // heights of the one with more. Their first heights and growths must
    // be the same.
    #[test]
    fn layers_meeting_on_a_ridge_may_differ_in_number_only() {
        // Fine enough for the spacing along the upright edge to grow from
        // the heights of the layers on (ROADMAP: fine grid points next to
        // a long segment of a ridge).
        let mut case = Case::new(crate::testutil::cube(), 0.05);
        // Two edges of the bottom, and the upright edge between their
        // other faces: the layers of both end on its bottom end.
        let along_x = case.ridge(|p| p[1] == 0.0 && p[2] == 0.0);
        let along_y = case.ridge(|p| p[0] == 0.0 && p[2] == 0.0);
        let upright = case.ridge(|p| p[0] == 0.0 && p[1] == 0.0);
        let five = setting(0.01, 1.2, 5);
        case.layer(along_x, five);
        case.layer(along_y, setting(0.01, 1.2, 3));
        let (_, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        // The grid points of the upright edge from its bottom: the heights
        // of the five layers come first.
        let mut heights: Vec<f64> = grid[upright].points.iter().map(|p| p[2]).collect();
        heights.sort_by(f64::total_cmp);
        let wanted = &five.distances()[1..];
        for (z, s) in heights[1..].iter().zip(wanted) {
            assert!((z - s).abs() < 1e-12, "{heights:?}");
        }
        // The layers of either edge meet those of the other there.
        let graph = case.ridges.graph(&case.mesh);
        let mut options = SurfaceOptions::new(case.size);
        options.layers = case.ridges.lines().iter().map(|l| l.layers).collect();
        let meeting: Vec<(usize, RidgeSide)> = RidgeSide::BOTH
            .into_iter()
            .flat_map(|side| meeting_layers(&case.mesh, &graph, &options, (along_x, side)).unwrap())
            .collect();
        assert!(
            meeting.iter().any(|&(ridge, _)| ridge == along_y),
            "{meeting:?}"
        );

        // Another first height is refused.
        case.layer(along_y, setting(0.02, 1.2, 3));
        let graph = case.ridges.graph(&case.mesh);
        let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
        options.layers = case.ridges.lines().iter().map(|l| l.layers).collect();
        let error = generate_surface(&case.mesh, &graph, &grid, &options).unwrap_err();
        assert!(
            error.to_string().contains("different first heights"),
            "{error}"
        );
    }
}

#[cfg(test)]
mod grid_tests {
    use super::tests::{Case, square};
    use super::*;
    use crate::spacing::distribute_points;
    use crate::surface::generate_surface;

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    // Layers 6.6 (required): on a side of a structured grid, the layers are
    // made as on any patch, and the rest of the patch is a structured grid:
    // the patch is quadrilaterals only.
    #[test]
    fn layers_on_a_structured_grid_are_made_and_the_rest_is_a_grid() {
        let mut case = Case::new(square(4), 0.1);
        case.curved = false;
        case.grids = vec![0];
        let bottom = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.01, 1.2, 5);
        case.layer(bottom, layers);
        let (result, check, layered) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let quads = check.quads.as_ref().unwrap();
        assert_eq!(quads.not_convex, 0);
        assert!(quads.min_scaled_jacobian > 0.999, "{quads:?}");
        // Five layers over the ten segments of the bottom, and nothing but
        // quadrilaterals: the rest is a grid of whole ten-wide rows.
        assert_eq!(result.layers.quads.len(), 5 * 10);
        assert!(result.layers.triangles.is_empty());
        assert_eq!(result.mesh.triangles.len(), 2 * result.quads.corners.len());
        let rest = result.quads.corners.len() - result.layers.quads.len();
        assert!(
            rest > 0 && rest % 10 == 0,
            "{rest} quadrilaterals in the rest"
        );
        let side = &check.layers.as_ref().unwrap().sides[0];
        assert_eq!((side.least, side.most), (5, 5), "{side:?}");
        // The sides got the heights at their bottom ends.
        let heights = layers.distances();
        for r in [case.ridge(|p| p[0] == 0.0), case.ridge(|p| p[0] == 1.0)] {
            for &s in &heights {
                assert!(
                    layered[r].points.iter().any(|p| (p[1] - s).abs() < 1e-12),
                    "ridge {r} has no grid point at {s}"
                );
            }
        }
        // At every height of the layers, as many points as at the bottom.
        let at = |s: f64| {
            result
                .mesh
                .points
                .iter()
                .filter(|p| (p[1] - s).abs() < 1e-12)
                .count()
        };
        for &s in &heights {
            assert_eq!(at(s), 11, "the points at {s}");
        }
        // The preview has the same layers, all of them.
        let preview = case.preview();
        assert_eq!(preview.faces.len(), 5 * 10);
        assert_eq!(preview.sides.len(), 1);
        assert_eq!((preview.sides[0].least, preview.sides[0].most), (5, 5));
        for (patch, corners) in &preview.faces {
            assert_eq!(*patch, 0);
            assert!(
                corners
                    .iter()
                    .all(|p| heights.iter().any(|s| (p[1] - s).abs() < 1e-12)),
                "{corners:?}"
            );
        }
    }

    // Layers 6.6 (required): on a curved structured grid, every point of
    // the layers is s_k from the ridge measured on the surface, all along
    // the ridge, not only on the ridges beside.
    #[test]
    fn layers_of_a_curved_structured_grid_keep_their_heights() {
        let mut case = Case::new(super::more_tests::quarter_cylinder(12), 0.1);
        case.grids = vec![0];
        let edge = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.05, 1.2, 8);
        case.layer(edge, layers);
        let (result, check, _) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        assert_eq!(result.mesh.triangles.len(), 2 * result.quads.corners.len());
        let quads = check.quads.as_ref().unwrap();
        assert!(quads.min_scaled_jacobian > 0.95, "{quads:?}");
        // As in thick_layers_follow_a_curved_patch: about s_k around the
        // cylinder from the edge.
        let s = layers.distances();
        assert!(!result.layers.quads.is_empty());
        for &q in &result.layers.quads {
            for v in result.quads.corners[q as usize] {
                let p = result.mesh.points[v as usize];
                let round = p[1].atan2(p[0]);
                let off = s
                    .iter()
                    .map(|&d| (round - d).abs())
                    .fold(f64::INFINITY, f64::min);
                assert!(off < 0.02, "a point at {round} round, {off} from a height");
            }
        }
    }

    // Layers 6.6 (required): a grid cannot have fewer layers in places, so
    // layers that do not fit on a ridge beside are refused with the reason.
    #[test]
    fn layers_too_high_for_a_structured_grid_are_refused() {
        let mut case = Case::new(square(4), 0.1);
        case.curved = false;
        case.grids = vec![0];
        let (bottom, top) = (case.ridge(|p| p[1] == 0.0), case.ridge(|p| p[1] == 1.0));
        // 0.2 (1 + 1.5 + ... + 1.5^4) = 2.6, higher than the square.
        case.layer(bottom, setting(0.2, 1.5, 5));
        case.layer(top, setting(0.2, 1.5, 5));
        let graph = case.ridges.graph(&case.mesh);
        let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
        let error = generate_surface(&case.mesh, &graph, &grid, &case.options())
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("patch 0 cannot have its layers as a structured grid"),
            "{error}"
        );
        assert!(error.contains("fewer layers in places"), "{error}");
    }
}

#[cfg(test)]
mod tilt_tests {
    use super::more_tests::{cells, near};
    use super::tests::{Case, square};
    use super::*;
    use crate::ridge::RidgeSet;
    use crate::spacing::distribute_points;
    use crate::surface::{check_surface, generate_surface};

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    /// A flat quadrilateral of height 1 over the segment from (0, 0) to
    /// (1, 0), facing +z: its left side leans `left` along x for every unit
    /// of y and its right side `right`, in `n` by `n` cells of two
    /// triangles each.
    fn leaning(n: usize, left: f64, right: f64) -> TriMesh {
        let mut mesh = TriMesh::default();
        for j in 0..=n {
            let y = j as f64 / n as f64;
            let (from, to) = (left * y, 1.0 + right * y);
            for i in 0..=n {
                mesh.points
                    .push([from + (to - from) * i as f64 / n as f64, y, 0.0]);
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

    fn has_point(mesh: &TriMesh, p: Vec3) -> bool {
        mesh.points.iter().any(|q| norm(sub(*q, p)) < 1e-9)
    }

    // Layers 6.9 (required): the ridge beside the layers leaves their
    // corner at a right angle and bends by 30 degrees within their
    // thickness. Its grid points are s_k high all the same, and the points
    // of the growth curves are away from them along the ridge with the
    // layers, by a distance that goes to nothing towards its other end:
    // in every layer the curves at the end go as the ridge beside does.
    #[test]
    fn layers_follow_a_ridge_beside_that_bends() {
        let (bend, lean) = (0.03, 30f64.to_radians().tan());
        let left = |y: f64| lean * (y - bend).max(0.0);
        let mut mesh = TriMesh::default();
        let rows = [0.0, bend, 0.25, 0.5, 0.75, 1.0];
        let n = 4;
        for y in rows {
            for i in 0..=n {
                let x = left(y) + (1.0 - left(y)) * i as f64 / n as f64;
                mesh.points.push([x, y, 0.0]);
            }
        }
        let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..rows.len() - 1 {
            for i in 0..n {
                mesh.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                mesh.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let mut case = Case::new(mesh, 0.1);
        case.curved = false;
        let bottom = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.01, 1.2, 5);
        case.layer(bottom, layers);
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        // Some of the heights are before the bend and some after it.
        assert!(s[2] < bend && bend < s[3]);
        let beside = case.ridge(|p| (p[0] - left(p[1])).abs() < 1e-12);
        for &h in &s[1..] {
            let want = [left(h), h, 0.0];
            assert!(
                grid[beside]
                    .points
                    .iter()
                    .any(|p| norm(sub(*p, want)) < 1e-9),
                "the ridge beside has no grid point {h} high"
            );
        }
        for x in [0.1, 0.3, 0.5, 0.7, 0.9] {
            for &h in &s[1..] {
                assert!(
                    has_point(&result.mesh, [x + (1.0 - x) * left(h), h, 0.0]),
                    "no point {h} high on the curve from ({x}, 0)"
                );
            }
        }
        let layers_check = check.layers.expect("layers");
        assert_eq!(layers_check.not_convex, 0);
        assert_eq!(layers_check.quads, 10 * 5, "{layers_check:#?}");
    }

    // Layers 6.9 (required): layers on a side of a flat parallelogram,
    // whose ends are at 60 and 120 degrees. The ridges beside have grid
    // points s_k high (s_k / sin θ along them), every point of the layers
    // is s_k high, and the growth curves go along the ridges beside.
    #[test]
    fn layers_lean_as_the_ridges_beside_them() {
        let lean = 60f64.to_radians().cos() / 60f64.to_radians().sin();
        let mut case = Case::new(leaning(4, lean, lean), 0.1);
        case.curved = false;
        let bottom = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.01, 1.2, 5);
        case.layer(bottom, layers);
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        for (x, ridge) in [
            (0.0, case.ridge(|p| (p[0] - lean * p[1]).abs() < 1e-12)),
            (
                1.0,
                case.ridge(|p| (p[0] - 1.0 - lean * p[1]).abs() < 1e-12),
            ),
        ] {
            for &h in &s[1..] {
                let want = [x + lean * h, h, 0.0];
                assert!(
                    grid[ridge]
                        .points
                        .iter()
                        .any(|p| norm(sub(*p, want)) < 1e-9),
                    "the ridge from ({x}, 0) has no grid point {h} high"
                );
            }
        }
        for x in [0.1, 0.3, 0.5, 0.7, 0.9] {
            for &h in &s[1..] {
                assert!(
                    has_point(&result.mesh, [x + lean * h, h, 0.0]),
                    "no point {h} high on the curve from ({x}, 0)"
                );
            }
        }
        let layers_check = check.layers.expect("layers");
        assert_eq!(layers_check.not_convex, 0);
        assert_eq!(layers_check.quads, 10 * 5, "{layers_check:#?}");
        // Parallelograms of 60 degrees all along.
        let sine = 60f64.to_radians().sin();
        assert!(
            (layers_check.min_scaled_jacobian - sine).abs() < 1e-9,
            "{layers_check:#?}"
        );
    }

    /// A plate over the segment from (0, 0) to (1, 0), facing +z, that is
    /// 1 wide from that segment as measured along it: flat in z = 0 up to
    /// `strip` from the segment, and folded up by `fold` (radians) from
    /// there on. Its left and right sides lean `lean` along x for every
    /// unit of the width. The first row of triangles is `strip` wide.
    fn folded(n: usize, strip: f64, fold: f64, lean: f64) -> TriMesh {
        let mut mesh = TriMesh::default();
        let rows = [0.0, strip, 0.25, 0.5, 0.75, 1.0];
        for u in rows {
            let beyond = (u - strip).max(0.0);
            let (y, z) = (u.min(strip) + beyond * fold.cos(), beyond * fold.sin());
            for i in 0..=n {
                mesh.points.push([lean * u + i as f64 / n as f64, y, z]);
            }
        }
        let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..rows.len() - 1 {
            for i in 0..n {
                mesh.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                mesh.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        mesh
    }

    // Layers 6.9 (required): along the ridge with the layers lie triangles
    // narrower than the first layer is high, and the patch folds by 25
    // degrees past them. The direction of a growth curve at its grid point
    // is in the plane of those triangles, and a step that way, projected,
    // would come 9 % short of the height. With the direction taken again
    // from where the step came, the points of the layers are s_k from the
    // ridge as measured along the patch, with growth curves that lean as
    // well as with ones that do not. The first step is as long as the
    // height in a straight line, which is 0.4 % of it more along the patch.
    #[test]
    fn layers_keep_their_heights_past_narrow_triangles_and_a_fold() {
        let (strip, fold) = (0.0004, 25f64.to_radians());
        let layers = setting(0.01, 1.2, 5);
        let s = layers.distances();
        for lean in [0.0, 60f64.to_radians().cos() / 60f64.to_radians().sin()] {
            let mut case = Case::new(folded(4, strip, fold, lean), 0.1);
            case.curved = false;
            let bottom = case.ridge(|p| p[1] == 0.0);
            case.layer(bottom, layers);
            let (result, check, _) = case.run();
            assert!(check.required_hold(), "{check:#?}");
            let layers_check = check.layers.expect("layers");
            assert_eq!(layers_check.quads, 10 * 5, "{layers_check:#?}");
            for &q in &result.layers.quads {
                for v in result.quads.corners[q as usize] {
                    let p = result.mesh.points[v as usize];
                    let along = if p[2] == 0.0 {
                        p[1]
                    } else {
                        strip + (p[1] - strip).hypot(p[2])
                    };
                    let off = s
                        .iter()
                        .map(|&d| (along - d).abs())
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        off < 1e-4,
                        "lean {lean}: a point {along} from the ridge, {off} from a height"
                    );
                }
            }
        }
    }

    // Layers 6.9 (required): on a flat trapezium, whose ends are at 60 and
    // 90 degrees, the tilt of the growth curves goes from one end's to the
    // other's in proportion to the length along the ridge, and every point
    // of the layers is s_k high.
    #[test]
    fn the_lean_of_layers_goes_from_one_end_to_the_other() {
        let lean = 60f64.to_radians().cos() / 60f64.to_radians().sin();
        let mut case = Case::new(leaning(4, lean, 0.0), 0.1);
        case.curved = false;
        let bottom = case.ridge(|p| p[1] == 0.0);
        let layers = setting(0.01, 1.2, 5);
        case.layer(bottom, layers);
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        let right = case.ridge(|p| p[0] == 1.0);
        for &h in &s[1..] {
            assert!(
                grid[right]
                    .points
                    .iter()
                    .any(|p| norm(sub(*p, [1.0, h, 0.0])) < 1e-9),
                "the upright ridge has no grid point {h} high"
            );
        }
        for x in [0.1, 0.3, 0.5, 0.7, 0.9] {
            for &h in &s[1..] {
                assert!(
                    has_point(&result.mesh, [x + lean * (1.0 - x) * h, h, 0.0]),
                    "no point {h} high on the curve from ({x}, 0)"
                );
            }
        }
        assert_eq!(check.layers.expect("layers").quads, 10 * 5);
    }

    // Layers 6.9 (required): on a parallelogram made as a structured grid,
    // the lines of the grid do not turn at the outer edge of the layers:
    // every edge is along the bottom or along the leaning sides.
    #[test]
    fn the_lines_of_a_leaning_grid_do_not_turn_at_the_layers() {
        let angle = 60f64.to_radians();
        let lean = angle.cos() / angle.sin();
        let mut case = Case::new(leaning(4, lean, lean), 0.1);
        case.curved = false;
        case.grids = vec![0];
        let bottom = case.ridge(|p| p[1] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 5));
        let (result, check, _) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        assert_eq!(result.mesh.triangles.len(), 2 * result.quads.corners.len());
        assert_eq!(result.layers.quads.len(), 5 * 10);
        let mut worst = 0f64;
        for corners in &result.quads.corners {
            for e in 0..4 {
                let (a, b) = (corners[e] as usize, corners[(e + 1) % 4] as usize);
                let d = sub(result.mesh.points[b], result.mesh.points[a]);
                let length = norm(d);
                let off_bottom = (d[1] / length).abs();
                let off_side = ((d[0] * angle.sin() - d[1] * angle.cos()) / length).abs();
                worst = worst.max(off_bottom.min(off_side));
            }
        }
        assert!(worst < 1e-6, "an edge {worst} (sine) off both directions");
    }

    // Layers 6.6: in a structured grid, layers cannot end at a corner of
    // 180 degrees or more.
    #[test]
    fn layers_of_a_grid_cannot_end_at_a_corner_turned_outwards() {
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.8, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 3], [3, 1, 2]],
        };
        let mut case = Case::new(mesh, 0.1);
        case.curved = false;
        case.grids = vec![0];
        let side = case.ridge(|p| p[1] <= 1.0 && p[0] <= 0.8);
        case.layer(side, setting(0.01, 1.2, 3));
        let graph = case.ridges.graph(&case.mesh);
        let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
        let error = generate_surface(&case.mesh, &graph, &grid, &case.options())
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("patch 0 cannot have its layers as a structured grid"),
            "{error}"
        );
        assert!(error.contains("180 degrees or more"), "{error}");
    }

    /// A flat patch with a corner of 150 degrees at (1, 0): the bottom
    /// side from (0, 0) and, from the corner, a side that turns towards
    /// the patch by 30 degrees. Every side is a ridge of its own.
    fn wide_corner() -> Case {
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0 + 0.6 * c, 0.6 * s, 0.0],
            [1.0 + 0.6 * c, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut mesh = TriMesh {
            points: corners.to_vec(),
            triangles: Vec::new(),
        };
        mesh.points.push([0.7, 0.6, 0.0]);
        for k in 0..5u32 {
            mesh.triangles.push([k, (k + 1) % 5, 5]);
        }
        let mut case = Case::new(mesh, 0.1);
        case.ridges = RidgeSet::default();
        for k in 0..5u32 {
            case.ridges.add(&case.mesh, &[k, (k + 1) % 5]);
        }
        case
    }

    /// Whether ridge `r` has a grid point at `p`.
    fn grid_point_at(grid: &[RidgePoints], r: usize, p: Vec3) -> bool {
        grid[r].points.iter().any(|q| norm(sub(*q, p)) < 1e-9)
    }

    // Layers 6.9 (required): at a corner of 150 degrees, between θ_c and
    // 180 degrees, the layers go down to none, and the ridge beside keeps
    // its grid points; set to end along it there, they end along it.
    #[test]
    fn layers_at_a_wide_corner_end_as_set() {
        let mut case = wide_corner();
        let bottom = case.ridge(|p| p[1] == 0.0);
        let beside = case.ridge(|p| p[1] <= 0.3 && p[0] >= 1.0);
        let layers = setting(0.01, 1.2, 4);
        case.layer(bottom, layers);
        let s = layers.distances();
        // Along the side beside, the height over the bottom grows by
        // sin 30 = 1/2 of the distance from the corner.
        let (c, sn) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let on_beside = |h: f64| [1.0 + 2.0 * h * c, 2.0 * h * sn, 0.0];
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let found = check.layers.unwrap();
        assert!(found.max_step <= 1);
        for &h in &s[1..] {
            assert!(!grid_point_at(&grid, beside, on_beside(h)), "{h}");
        }
        assert!(!near(&result.mesh, [1.0, s[1], 0.0]));
        let corner = case.point([1.0, 0.0, 0.0]);
        case.corners.insert((corner, 0), true);
        let (_, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        for &h in &s[1..] {
            assert!(grid_point_at(&grid, beside, on_beside(h)), "{h}");
        }
        let side = check.layers.unwrap().sides;
        let made = side.iter().find(|side| side.place == bottom).unwrap();
        assert_eq!(made.least, layers.layers, "{made:#?}");
    }

    /// A flat triangle with a corner of 30 degrees at (0, 0), a right
    /// angle at (1, 0) and 60 degrees at the top. Every side is a ridge of
    /// its own.
    fn sharp_corner() -> Case {
        let top = 30f64.to_radians().tan();
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, top, 0.0],
                [0.7, 0.2, 0.0],
            ],
            triangles: vec![[0, 1, 3], [1, 2, 3], [2, 0, 3]],
        };
        let mut case = Case::new(mesh, 0.1);
        case.ridges = RidgeSet::default();
        for k in 0..3u32 {
            case.ridges.add(&case.mesh, &[k, (k + 1) % 3]);
        }
        case
    }

    // Layers 6.9 (required): at a corner of 30 degrees, sharper than
    // 180° - θ_c, the layers go down to none, the ridge beside keeps its
    // grid points, and with a right angle at the other end the layers
    // stand upright on the ridge; set to end along the ridge beside, they
    // end along it.
    #[test]
    fn layers_at_a_sharp_corner_end_as_set() {
        let mut case = sharp_corner();
        let bottom = case.ridge(|p| p[1] == 0.0);
        let beside = case.ridge(|p| p[0] < 1.0 || p[1] > 0.0);
        let layers = setting(0.01, 1.2, 4);
        case.layer(bottom, layers);
        let s = layers.distances();
        // Along the side beside, the height over the bottom is
        // sin 30 = 1/2 of the distance from the corner.
        let (c, sn) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let on_beside = |h: f64| [2.0 * h * c, 2.0 * h * sn, 0.0];
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        assert!(check.layers.unwrap().max_step <= 1);
        for &h in &s[1..] {
            assert!(!grid_point_at(&grid, beside, on_beside(h)), "{h}");
        }
        let mut upright = 0;
        for p in &grid[bottom].points {
            if p[0] > 0.55 && p[0] < 0.95 {
                assert!(near(&result.mesh, [p[0], s[1], 0.0]), "{p:?}");
                upright += 1;
            }
        }
        assert!(upright >= 3, "{upright}");
        let corner = case.point([0.0, 0.0, 0.0]);
        case.corners.insert((corner, 0), true);
        let (_, _, grid) = case.run();
        for &h in &s[1..] {
            assert!(grid_point_at(&grid, beside, on_beside(h)), "{h}");
        }
    }

    // Layers 6.9 (required): at a right angle set not to end along the
    // ridge beside, the layers go down to none there, and the ridge beside
    // keeps its grid points; the other end, not set, is as before.
    #[test]
    fn layers_at_a_right_angle_set_not_along_go_down_to_none() {
        let mut case = Case::new(square(4), 0.1);
        let bottom = case.ridge(|p| p[1] == 0.0);
        let (left, right) = (case.ridge(|p| p[0] == 0.0), case.ridge(|p| p[0] == 1.0));
        let layers = setting(0.01, 1.2, 4);
        case.layer(bottom, layers);
        case.corners.insert((case.point([0.0, 0.0, 0.0]), 0), false);
        let (result, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        assert!(check.layers.unwrap().max_step <= 1);
        let s = layers.distances();
        for &h in &s[1..] {
            assert!(!grid_point_at(&grid, left, [0.0, h, 0.0]), "{h}");
            assert!(grid_point_at(&grid, right, [1.0, h, 0.0]), "{h}");
        }
        assert!(!near(&result.mesh, [0.0, s[1], 0.0]));
    }

    // The faces of a surface mesh, counted by kind, are all of its faces:
    // the triangles, those of the layers among them, and the
    // quadrilaterals.
    #[test]
    fn the_faces_of_each_kind_are_all_the_faces() {
        let mut case = Case::new(square(4), 0.1);
        let bottom = case.ridge(|p| p[1] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 4));
        case.corners.insert((case.point([0.0, 0.0, 0.0]), 0), false);
        let (result, check, _) = case.run();
        let faces = check.faces();
        let quads = result.quads.corners.len();
        assert_eq!(faces.quads, quads);
        assert_eq!(faces.total(), result.mesh.triangles.len() - quads);
        let layers = check.layers.expect("layers");
        assert!(layers.triangles > 0, "{layers:#?}");
        assert!(check.triangles > 0 && quads > 0);
    }

    // Layers 6.9 (required): two sides with layers at a right angle, set
    // not to end along each other, go around the corner along the line
    // that halves it, without a block.
    #[test]
    fn layers_at_a_right_angle_set_not_along_go_round_it() {
        let mut case = Case::new(square(4), 0.1);
        let (bottom, left) = (case.ridge(|p| p[1] == 0.0), case.ridge(|p| p[0] == 0.0));
        let layers = setting(0.01, 1.2, 4);
        case.layer(bottom, layers);
        case.layer(left, layers);
        case.corners.insert((case.point([0.0, 0.0, 0.0]), 0), false);
        let (result, check, _) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        for &h in &s[1..] {
            assert!(near(&result.mesh, [h, h, 0.0]), "no point at {h}");
        }
        // No block: no point at two different heights from the two sides.
        assert!(!near(&result.mesh, [s[1], s[3], 0.0]));
    }

    // Layers 6.9 (required): ending the layers along the ridge beside at
    // a corner of 180 degrees or more, and not along it in a structured
    // grid, are refused.
    #[test]
    fn layer_ends_that_cannot_be_are_refused() {
        let refused = |case: &Case| {
            let graph = case.ridges.graph(&case.mesh);
            let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
            generate_surface(&case.mesh, &graph, &grid, &case.options())
                .unwrap_err()
                .to_string()
        };
        let mut case = Case::new(cells(2, 2, 1.0, |i, j| (i, j) != (1, 1)), 0.1);
        let a = case.ridge(|p| p[1] == 1.0 && p[0] >= 1.0);
        case.layer(a, setting(0.01, 1.2, 4));
        case.corners.insert((case.point([1.0, 1.0, 0.0]), 0), true);
        let error = refused(&case);
        assert!(error.contains("at 180 or more"), "{error}");
        let mut case = Case::new(square(4), 0.1);
        case.curved = false;
        case.grids = vec![0];
        let bottom = case.ridge(|p| p[1] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 3));
        case.corners.insert((case.point([0.0, 0.0, 0.0]), 0), false);
        let error = refused(&case);
        assert!(
            error.contains("a structured grid cannot have fewer layers"),
            "{error}"
        );
    }

    // The corners where layers end are listed with their angles, how they
    // are set and how they end.
    #[test]
    fn the_corners_where_layers_end_are_listed() {
        let mut case = wide_corner();
        let bottom = case.ridge(|p| p[1] == 0.0);
        case.layer(bottom, setting(0.01, 1.2, 4));
        let corner = case.point([1.0, 0.0, 0.0]);
        let graph = case.ridges.graph(&case.mesh);
        let listed = patch_corners(&case.mesh, &graph, &case.options());
        assert_eq!(listed.len(), 2, "{listed:#?}");
        let at = listed.iter().find(|c| c.point == corner).unwrap();
        assert!((at.angle - 150.0).abs() < 1e-9, "{at:#?}");
        assert_eq!((at.set, at.along), (None, false));
        case.corners.insert((corner, 0), true);
        let listed = patch_corners(&case.mesh, &graph, &case.options());
        let at = listed.iter().find(|c| c.point == corner).unwrap();
        assert_eq!((at.set, at.along), (Some(true), true));
    }

    /// A flat ring between two regular polygons of `n` sides about the
    /// origin, of radii `inner` and `outer`, facing +z. Its borders are
    /// two ridges, loops without corners.
    fn ring(n: usize, inner: f64, outer: f64) -> Case {
        let mut mesh = TriMesh::default();
        for radius in [inner, outer] {
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                mesh.points.push([radius * a.cos(), radius * a.sin(), 0.0]);
            }
        }
        let n32 = n as u32;
        for i in 0..n32 {
            let (p, q) = (i, (i + 1) % n32);
            mesh.triangles.push([p, q + n32, q]);
            mesh.triangles.push([p, p + n32, q + n32]);
        }
        // Turned to face +z.
        for t in &mut mesh.triangles {
            t.swap(1, 2);
        }
        Case::new(mesh, 0.05)
    }

    // Layers 6.9 (required): the layers along a ridge that is a curve
    // (guide 6.4) are grown on the curved surface, from its grid points on
    // the curve: along a circle drawn as a polygon, every point of them
    // is as far from the center as the curve plus the height of its
    // layer, also where the polygon has a corner, whether the patch is
    // set to go onto its curved surface or not.
    #[test]
    fn layers_along_a_curved_ridge_follow_the_curve() {
        let (n, r) = (16, 0.5);
        let mut case = ring(n, r, 0.9);
        let inner = case.ridge(|p| (p[0].hypot(p[1]) - r).abs() < 1e-9);
        let layers = setting(0.01, 1.2, 5);
        case.layer(inner, layers);
        let s = layers.distances();
        // How far the polygon is inside the circle in the middle of a
        // side: the layers on the polygon were that much off.
        let sagitta = r * (1.0 - (std::f64::consts::PI / n as f64).cos());
        let worst = |lifted: bool| {
            let graph = case.ridges.graph(&case.mesh);
            let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
            let mut options = case.options();
            options.patch_curved = vec![lifted; graph.patches.len()];
            let result = generate_surface(&case.mesh, &graph, &grid, &options).unwrap();
            let check = check_surface(&case.mesh, &graph, &grid, &options, &result);
            assert!(check.required_hold(), "{check:#?}");
            let mut worst: f64 = 0.0;
            for p in &result.mesh.points {
                let radius = p[0].hypot(p[1]);
                if radius < r - sagitta || radius > r + s[5] + 0.01 {
                    continue;
                }
                let off = s
                    .iter()
                    .map(|&h| (radius - r - h).abs())
                    .fold(f64::INFINITY, f64::min);
                worst = worst.max(off);
            }
            worst
        };
        let (flat, lifted) = (worst(false), worst(true));
        // The curve through the corners of the polygon is close to the
        // circle: far closer than the polygon is.
        for off in [flat, lifted] {
            assert!(off < sagitta / 100.0, "{off} against {sagitta}");
        }
    }

    /// A flat ring between two polygons about the origin, facing +z: the
    /// inner one through `inner(a)` and the outer one through `outer(a)`
    /// at the angles `a` of `n` equal steps. Two ridges cut it into two
    /// patches, each along an edge from inner point `i` to outer point
    /// `i + 1`, for `i` 0 and `n / 2`; the polygons are ridges between
    /// them. Returns the case, with the ridges `[cut at 0, cut at n / 2,
    /// inner from 0, inner from n / 2]`.
    fn cut_ring(
        n: usize,
        inner: impl Fn(f64) -> [f64; 2],
        outer: impl Fn(f64) -> [f64; 2],
    ) -> (Case, [usize; 4]) {
        let mut mesh = TriMesh::default();
        for place in [&inner as &dyn Fn(f64) -> [f64; 2], &outer] {
            for i in 0..n {
                let [x, y] = place(std::f64::consts::TAU * i as f64 / n as f64);
                mesh.points.push([x, y, 0.0]);
            }
        }
        let m = n as u32;
        for i in 0..m {
            let (p, q) = (i, (i + 1) % m);
            mesh.triangles.push([p, q, q + m]);
            mesh.triangles.push([p, q + m, p + m]);
        }
        let mut case = Case::new(mesh, 0.02);
        case.ridges = RidgeSet::default();
        let half = m / 2;
        let chain = |from: u32, to: u32, offset: u32| -> Vec<u32> {
            let mut path = vec![];
            let mut k = from;
            loop {
                path.push(k + offset);
                if k == to {
                    break;
                }
                k = (k + 1) % m;
            }
            path
        };
        case.ridges.add(&case.mesh, &[0, 1 + m]);
        case.ridges.add(&case.mesh, &[half, half + 1 + m]);
        case.ridges.add(&case.mesh, &chain(0, half, 0));
        case.ridges.add(&case.mesh, &chain(half, 0, 0));
        case.ridges.add(&case.mesh, &chain(1, half + 1, m));
        case.ridges.add(&case.mesh, &chain(half + 1, 1, m));
        let find = |case: &Case, ends: [u32; 2]| {
            case.ridges
                .lines()
                .iter()
                .position(|line| {
                    let (a, b) = (line.points[0], line.points[line.points.len() - 1]);
                    (a, b) == (ends[0], ends[1]) || (b, a) == (ends[0], ends[1])
                })
                .expect("a ridge")
        };
        let cut = find(&case, [0, 1 + m]);
        let other = find(&case, [half, half + 1 + m]);
        let low = case
            .ridges
            .lines()
            .iter()
            .position(|line| line.points.len() > 2 && line.points.contains(&1))
            .expect("the inner ridge from 0");
        let high = case
            .ridges
            .lines()
            .iter()
            .position(|line| line.points.len() > 2 && line.points.contains(&(half + 1)))
            .expect("the inner ridge from n / 2");
        (case, [cut, other, low, high])
    }

    /// The grid points of ridge `r` as the layers placed them, from its
    /// end at `start` on.
    fn from_end(grid: &[RidgePoints], r: usize, start: Vec3) -> Vec<Vec3> {
        let mut points = grid[r].points.clone();
        if norm(sub(points[0], start)) > 1e-12 {
            points.reverse();
        }
        points
    }

    // Layers 6.9 (required): a circle is split into two ridges that are
    // curves, and a ridge leaves the place where they meet slantwise, with
    // the layers of the patches on both of its sides ending along it. Its
    // grid points are as far from the circle as the layers are high, so
    // that the same points fit the layers on both sides.
    #[test]
    fn layers_on_both_sides_of_a_ridge_off_a_circle_meet_it_alike() {
        let (n, r) = (16, 0.5);
        let circle = |radius: f64| move |a: f64| [radius * a.cos(), radius * a.sin()];
        let (mut case, [cut, _, low, high]) = cut_ring(n, circle(r), circle(0.9));
        let layers = setting(0.005, 1.2, 5);
        case.layer(low, layers);
        case.layer(high, layers);
        let corner = case.point([r, 0.0, 0.0]);
        for patch in 0..2 {
            case.corners.insert((corner, patch), true);
        }
        let (_, check, grid) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        let points = from_end(&grid, cut, [r, 0.0, 0.0]);
        let sagitta = r * (1.0 - (std::f64::consts::PI / n as f64).cos());
        for k in 1..s.len() {
            let height = points[k][0].hypot(points[k][1]) - r;
            assert!(
                (height - s[k]).abs() < sagitta / 50.0,
                "point {k} is {height} from the circle, not {}",
                s[k]
            );
        }
    }

    // Layers 6.9 (required): where the layers along a circle end along a
    // ridge that leaves it slantwise, on both sides of that ridge, every
    // point of the layers is as high over the circle as a layer, and the
    // cells beside the ridge widen along the layers as the next ones do.
    #[test]
    fn leaning_layers_along_a_circle_keep_to_their_heights() {
        let (n, r) = (24, 0.5);
        let circle = |radius: f64| move |a: f64| [radius * a.cos(), radius * a.sin()];
        let (mut case, [cut, _, low, high]) = cut_ring(n, circle(r), circle(0.9));
        let layers = setting(0.005, 1.2, 6);
        case.layer(low, layers);
        case.layer(high, layers);
        let corner = case.point([r, 0.0, 0.0]);
        for patch in 0..2 {
            case.corners.insert((corner, patch), true);
        }
        let (result, check, _) = case.run();
        assert!(check.required_hold(), "{check:#?}");
        let s = layers.distances();
        let at = |p: u32| result.mesh.points[p as usize];
        let height = |p: u32| at(p)[0].hypot(at(p)[1]) - r;
        let quads: Vec<[u32; 4]> = result
            .layers
            .quads
            .iter()
            .map(|&q| result.quads.corners[q as usize])
            .collect();
        let sagitta = r * (1.0 - (std::f64::consts::PI / n as f64).cos());
        for quad in &quads {
            for &p in quad {
                let off = s
                    .iter()
                    .map(|&s_k| (height(p) - s_k).abs())
                    .fold(f64::INFINITY, f64::min);
                assert!(off < sagitta / 1000.0, "{:?} is {off} off a layer", at(p));
            }
        }
        // The row edges of the first two columns beside the ridge, on each
        // side, at the bottom and at the top of the layers.
        let on_cut: Vec<u32> = {
            let mut points = result.ridge_points[cut].clone();
            if at(points[0])[0].hypot(at(points[0])[1]) > r + 1e-9 {
                points.reverse();
            }
            points[..s.len()].to_vec()
        };
        // Which side of the ridge a point is on.
        let (from, to) = (at(on_cut[0]), at(on_cut[s.len() - 1]));
        let across = |p: u32| {
            let (d, e) = (sub(to, from), sub(at(p), from));
            d[0] * e[1] - d[1] * e[0]
        };
        let quad_with = |a: u32, b: u32, not: Option<usize>, side: f64| {
            quads
                .iter()
                .enumerate()
                .find(|&(i, q)| {
                    Some(i) != not
                        && q.contains(&a)
                        && q.contains(&b)
                        && q.iter()
                            .all(|&p| p == a || p == b || side * across(p) > 0.0)
                })
                .map(|(i, &q)| (i, q))
        };
        // The corner of `quad` next to `b` that is not `a`.
        let next_to = |quad: [u32; 4], a: u32, b: u32| {
            let i = quad.iter().position(|&p| p == b).unwrap();
            let (u, w) = (quad[(i + 1) % 4], quad[(i + 3) % 4]);
            if u == a { w } else { u }
        };
        let top = s.len() - 1;
        for side in [1.0, -1.0] {
            let (mut first, mut second) = (Vec::new(), Vec::new());
            for k in [1, top] {
                let (a, b) = (on_cut[k - 1], on_cut[k]);
                let (i, quad) = quad_with(a, b, None, side).expect("a cell beside the ridge");
                let (pa, pb) = (next_to(quad, b, a), next_to(quad, a, b));
                let (_, beyond) = quad_with(pa, pb, Some(i), side).expect("the next cell");
                let (qa, qb) = (next_to(beyond, pb, pa), next_to(beyond, pa, pb));
                first.extend([norm(sub(at(pa), at(a))), norm(sub(at(pb), at(b)))]);
                second.extend([norm(sub(at(qa), at(pa))), norm(sub(at(qb), at(pb)))]);
            }
            // Rows 0, 1, top - 1 and top.
            let widen = |w: &[f64]| w[3] / w[0];
            assert!(
                (widen(&first) / widen(&second) - 1.0).abs() < 1e-3,
                "beside the ridge the cells widen {} times, the next {} times",
                widen(&first),
                widen(&second)
            );
        }
    }

    /// The distance of `p` from the ellipse of half axes `a` and `b`,
    /// found on a fine walk around it.
    fn from_ellipse(p: Vec3, a: f64, b: f64) -> f64 {
        (0..20_000)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / 20_000.0;
                (p[0] - a * t.cos()).hypot(p[1] - b * t.sin())
            })
            .fold(f64::INFINITY, f64::min)
    }

    // Layers 6.9 (required): where the layers along an ellipse that is a
    // curve end along a ridge that leaves it slantwise, the grid points of
    // that ridge are nearer the heights of the layers over the ellipse
    // than with a straight base.
    #[test]
    fn layers_along_an_ellipse_end_nearer_their_heights() {
        let (n, a, b) = (24, 0.6, 0.35);
        let ellipse = |a: f64, b: f64| move |t: f64| [a * t.cos(), b * t.sin()];
        let (mut case, [cut, _, low, high]) = cut_ring(n, ellipse(a, b), ellipse(0.95, 0.8));
        let layers = setting(0.006, 1.25, 6);
        case.layer(low, layers);
        case.layer(high, layers);
        let corner = case.point([a, 0.0, 0.0]);
        for patch in 0..2 {
            case.corners.insert((corner, patch), true);
        }
        let s = layers.distances();
        let worst = |case: &Case, straight: bool| {
            let graph = case.ridges.graph(&case.mesh);
            let grid = distribute_points(&case.mesh, &case.ridges, case.size).unwrap();
            let mut options = case.options();
            if straight {
                options.ridge_curved = vec![false; graph.ridges.len()];
            }
            let layered = layer_grid(&case.mesh, &graph, &grid, &options).unwrap();
            let points = from_end(&layered, cut, [a, 0.0, 0.0]);
            (1..s.len())
                .map(|k| (from_ellipse(points[k], a, b) - s[k]).abs())
                .fold(0.0, f64::max)
        };
        let (curved, straight) = (worst(&case, false), worst(&case, true));
        assert!(curved < straight / 4.0, "{curved} against {straight}");
        let (_, check, _) = case.run();
        assert!(check.required_hold(), "{check:#?}");
    }
}
