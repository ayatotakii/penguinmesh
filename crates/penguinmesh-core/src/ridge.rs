//! Ridge graph: the feature lines of a surface and the patches they enclose.
//!
//! Feature edges are edges where the surface folds sharply, plus holes'
//! borders and non-manifold edges. Chained together they form ridges, which
//! end at corners and divide the surface into smooth patches.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use serde::{Deserialize, Serialize};

use crate::link::RidgeLink;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::spacing::RidgeRule;
use crate::surface::{LayerSetting, PatchMethod, RidgeLayers};
use crate::topology::{Side, fold_angle, is_sharp, same_edge, sorted_sides, unit_normals};
use crate::{BoundingBox, Error, TriMesh};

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
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Corner {
    /// Index into the mesh points.
    pub point: u32,
    /// Ridges that start or end here.
    pub ridges: Vec<u32>,
}

/// A chain of feature edges.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Ridge {
    /// Number of the ridge, which it keeps while other ridges come and go.
    pub id: u32,
    /// Name given by the user, if any.
    pub name: Option<String>,
    /// Mesh points along the ridge. Consecutive points are joined by a feature
    /// edge. A closed ridge repeats its first point at the end.
    pub points: Vec<u32>,
    /// Corners at the start and the end, or `None` for a loop that no
    /// other ridge touches.
    pub corners: Option<[u32; 2]>,
    /// Patches that touch this ridge: one at a border, two at a fold.
    pub patches: Vec<u32>,
}

/// A region of the surface bounded by ridges.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Patch {
    pub triangles: Vec<u32>,
    /// Ridges on the border of this patch.
    pub ridges: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RidgeGraph {
    pub corners: Vec<Corner>,
    pub ridges: Vec<Ridge>,
    pub patches: Vec<Patch>,
    /// Patch of every triangle.
    pub triangle_patch: Vec<u32>,
}

impl Ridge {
    /// Whether the ridge is a loop: it ends where it starts.
    pub fn is_closed(&self) -> bool {
        self.points.first() == self.points.last()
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

/// The edges of `mesh` that bound patches whatever the ridges are: the
/// border of the surface (edges with one triangle) and edges with more than
/// two triangles. Sorted. A ridge always runs along them (ADR 0019).
pub fn bounding_edges(mesh: &TriMesh) -> Vec<Edge> {
    sorted_sides(mesh)
        .chunk_by(same_edge)
        .filter(|sides| sides.len() != 2)
        .map(|sides| (sides[0].0, sides[0].1))
        .collect()
}

/// The stretches of a line along the edges that `keep` tells, one flag for
/// every edge. A loop that is cut elsewhere passes its start in one
/// stretch.
fn stretches(points: &[u32], keep: &[bool]) -> Vec<Vec<u32>> {
    let mut runs: Vec<Vec<u32>> = Vec::new();
    let mut run: Vec<u32> = Vec::new();
    for (w, &keep) in points.windows(2).zip(keep) {
        if keep {
            if run.is_empty() {
                run.push(w[0]);
            }
            run.push(w[1]);
        } else if !run.is_empty() {
            runs.push(std::mem::take(&mut run));
        }
    }
    if !run.is_empty() {
        runs.push(run);
    }
    let closed = points.len() > 2 && points.first() == points.last();
    if closed && runs.len() >= 2 && keep[0] && keep[keep.len() - 1] {
        let mut joined = runs.pop().unwrap();
        joined.extend_from_slice(&runs[0][1..]);
        runs[0] = joined;
    }
    runs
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

/// A ridge as the user keeps it: a line through mesh points, with how it
/// is divided into grid segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeLine {
    /// Number of the ridge. It is given when the ridge is made and stays
    /// the same when other ridges are added or removed.
    #[serde(default)]
    pub id: u32,
    /// Name given by the user, as another way to refer to the ridge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Mesh points along the ridge; consecutive points are joined by a mesh
    /// edge. A closed ridge repeats its first point at the end.
    pub points: Vec<u32>,
    #[serde(flatten)]
    pub rule: RidgeRule,
    /// The layers on its two sides (theory: layers 5.1, input 5).
    #[serde(default, skip_serializing_if = "RidgeLayers::is_empty")]
    pub layers: RidgeLayers,
    /// Whether the ridge becomes a curve through its points, on which its
    /// grid points are put (guide 6.4). A ridge with turns that are meant
    /// to stay sharp is better left as it is.
    #[serde(default = "curved", skip_serializing_if = "is_curved")]
    pub curved: bool,
    /// The parts of the fan along the ridge, if it has one (theory:
    /// layers 5.1, input 6): the layers of the volume mesh on the patches
    /// on its two sides go straight out of them, and a fan of this many
    /// parts fills the space between them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fan: Option<u32>,
    /// The link the ridge is in, if any: the ridges of a link are divided
    /// alike ([`crate::link`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<RidgeLink>,
}

fn curved() -> bool {
    true
}

fn is_curved(curved: &bool) -> bool {
    *curved
}

impl RidgeLine {
    fn new(id: u32, points: Vec<u32>) -> Self {
        RidgeLine {
            id,
            name: None,
            points,
            rule: RidgeRule::default(),
            layers: RidgeLayers::default(),
            curved: true,
            fan: None,
            link: None,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.points.first() == self.points.last()
    }

    fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.points.windows(2).map(|w| edge(w[0], w[1]))
    }

    /// What is left of this ridge on a surface of which a part was cut
    /// off: `left` gives for an edge, as its two points in the direction
    /// of the ridge, the edge that is left of it on the new surface, if
    /// any. Returns the stretches that are left, as points of the new
    /// surface; a loop that is cut elsewhere passes its start in one.
    pub(crate) fn stretches_left(
        &self,
        left: impl Fn(u32, u32) -> Option<(u32, u32)>,
    ) -> Vec<Vec<u32>> {
        let edges: Vec<Option<(u32, u32)>> =
            self.points.windows(2).map(|w| left(w[0], w[1])).collect();
        let mut runs: Vec<Vec<u32>> = Vec::new();
        for (a, b) in edges.iter().flatten().copied() {
            match runs.last_mut() {
                Some(run) if run.last() == Some(&a) => run.push(b),
                _ => runs.push(vec![a, b]),
            }
        }
        let whole = edges.iter().all(Option::is_some);
        if self.is_closed()
            && !whole
            && runs.len() >= 2
            && runs[runs.len() - 1].last() == runs[0].first()
        {
            let mut joined = runs.pop().unwrap();
            joined.extend_from_slice(&runs[0][1..]);
            runs[0] = joined;
        }
        runs
    }

    /// A piece of this ridge, which is cut. The first piece keeps the
    /// number and the name of the ridge, the others take `next_id` and
    /// count it on. Every piece is curved or not as the ridge was, and has
    /// its fan and the layers on its sides: it runs the way the ridge
    /// does. No piece is in the link of the ridge: it is shorter than the
    /// ridge was. It is divided as that stretch of the ridge was (see
    /// [`RidgeRule::of_piece`]), which `span` tells: the length of the
    /// ridge, and from where to where along it the piece runs. Without `span`,
    /// a segment length set for the ridge stays, and a division that
    /// depends on where the piece lies (a number of segments, segments
    /// that grow) goes back to the default.
    pub(crate) fn piece(
        &self,
        first: bool,
        points: &[u32],
        next_id: &mut u32,
        span: Option<(f64, f64, f64)>,
    ) -> RidgeLine {
        let (id, name) = if first {
            (self.id, self.name.clone())
        } else {
            *next_id += 1;
            (*next_id - 1, None)
        };
        let rule = match span {
            Some((whole, from, to)) => self.rule.of_piece(whole, from, to),
            None if self.rule.segments.is_none() && self.rule.ratio == 1.0 => self.rule,
            None => RidgeRule::default(),
        };
        RidgeLine {
            name,
            rule,
            layers: self.layers,
            curved: self.curved,
            fan: self.fan,
            ..RidgeLine::new(id, points.to_vec())
        }
    }
}

/// The ridges of a surface. This is the state a user works on.
///
/// A ridge is kept as a whole line, however it was made: detection and
/// drawing by hand both add lines. A line bends freely; it ends only where
/// it was started and finished, or where another ridge meets it.
///
/// Two rules always hold, and every operation keeps them:
/// - no mesh edge belongs to two ridges;
/// - ridges meet only at their end points. Where a new ridge touches the
///   middle of an old one, the old one is split there.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RidgeSet(Vec<RidgeLine>);

impl RidgeSet {
    /// The ridges found by automatic detection: chains of feature edges,
    /// split where three or more meet and where a chain turns by more than
    /// the corner angle.
    pub fn detect(mesh: &TriMesh, options: &RidgeOptions) -> Self {
        let feature = detect_feature_edges(mesh, options.feature_angle_deg);
        RidgeSet::from_chains(mesh, &feature, options.corner_angle_deg)
    }

    /// Ridges from a set of ridge edges, as recipes of version 1 stored
    /// them. Edges that are not mesh edges are ignored; borders of holes
    /// and non-manifold edges are always included.
    pub fn from_edges(mesh: &TriMesh, ridge_edges: &[Edge], corner_angle_deg: f64) -> Self {
        let mut wanted = ridge_edges.to_vec();
        wanted.sort_unstable();
        let feature: Vec<Edge> = sorted_sides(mesh)
            .chunk_by(same_edge)
            .filter(|sides| {
                sides.len() != 2 || wanted.binary_search(&(sides[0].0, sides[0].1)).is_ok()
            })
            .map(|sides| (sides[0].0, sides[0].1))
            .collect();
        RidgeSet::from_chains(mesh, &feature, corner_angle_deg)
    }

    /// Chain sorted edges of the mesh into ridges: first the chains that
    /// start at corners, then loops without corners.
    fn from_chains(mesh: &TriMesh, feature: &[Edge], corner_angle_deg: f64) -> Self {
        let mut tracer = Tracer::new(mesh, feature, corner_angle_deg);
        let corners: Vec<u32> = tracer
            .feature_points()
            .filter(|&v| tracer.is_corner(v))
            .collect();
        let mut lines = Vec::new();
        for &corner in &corners {
            for next in tracer.neighbors(corner) {
                if !tracer.is_used(corner, next) {
                    lines.push(RidgeLine::new(
                        lines.len() as u32,
                        tracer.trace(corner, next),
                    ));
                }
            }
        }
        for &(a, b) in feature {
            if !tracer.is_used(a, b) {
                lines.push(RidgeLine::new(lines.len() as u32, tracer.trace(a, b)));
            }
        }
        RidgeSet(lines)
    }

    pub fn lines(&self) -> &[RidgeLine] {
        &self.0
    }

    /// Ridges as given, kept in this order.
    pub fn from_lines(lines: Vec<RidgeLine>) -> Self {
        RidgeSet(lines)
    }

    pub fn into_lines(self) -> Vec<RidgeLine> {
        self.0
    }

    /// The ridges of parts whose borders were joined (ADR 0018), as one
    /// set in which the two rules hold. Along the joined edges the parts
    /// on both sides may have a ridge: the ridge given first stays, and a
    /// later ridge loses the edges that an earlier one has. A ridge is
    /// split where another one touches its middle. A ridge that is not cut
    /// stays as it is; the pieces of one that is cut are as
    /// [`RidgeLine::piece`] makes them. `mesh` is the surface the ridges
    /// lie on.
    pub(crate) fn settled(lines: Vec<RidgeLine>, mesh: &TriMesh) -> Self {
        let mut next_id = lines.iter().map(|line| line.id + 1).max().unwrap_or(0);
        let mut used: BTreeSet<Edge> = BTreeSet::new();
        let mut kept: Vec<RidgeLine> = Vec::with_capacity(lines.len());
        for line in lines {
            let fresh: Vec<bool> = line
                .points
                .windows(2)
                .map(|w| w[0] != w[1] && used.insert(edge(w[0], w[1])))
                .collect();
            if fresh.iter().all(|&fresh| fresh) {
                kept.push(line);
                continue;
            }
            for (i, run) in stretches(&line.points, &fresh).iter().enumerate() {
                kept.push(line.piece(i == 0, run, &mut next_id, None));
            }
        }
        // The points that more than one ridge passes: every ridge ends
        // there.
        let mut passes: BTreeMap<u32, u32> = BTreeMap::new();
        for line in &kept {
            let points = &line.points[usize::from(line.is_closed())..];
            for &p in points {
                *passes.entry(p).or_default() += 1;
            }
        }
        let shared: BTreeSet<u32> = passes
            .into_iter()
            .filter_map(|(p, n)| (n > 1).then_some(p))
            .collect();
        let mut set = RidgeSet(kept);
        set.split_at(&shared, mesh);
        set
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Add ridges along the edges of `must` that no ridge runs along. `must`
    /// are the sorted edges of `mesh` that always have a ridge (ADR 0019):
    /// those of [`bounding_edges`], and those along which parts are
    /// joined. The edges without a ridge are chained and split as detection
    /// does it, and the ridges they touch are split there, as when a line
    /// is drawn. Returns how many edges got a ridge.
    pub fn cover(&mut self, mesh: &TriMesh, must: &[Edge], corner_angle_deg: f64) -> usize {
        if must.is_empty() {
            return 0;
        }
        let mut on_ridge: Vec<Edge> = self.0.iter().flat_map(RidgeLine::edges).collect();
        on_ridge.sort_unstable();
        let bare: Vec<Edge> = must
            .iter()
            .copied()
            .filter(|edge| on_ridge.binary_search(edge).is_err())
            .collect();
        if bare.is_empty() {
            return 0;
        }
        let first = self.next_id();
        let mut lines = std::mem::take(&mut self.0);
        let chains = RidgeSet::from_chains(mesh, &bare, corner_angle_deg).0;
        lines.extend(chains.into_iter().map(|line| RidgeLine {
            id: first + line.id,
            ..line
        }));
        *self = RidgeSet::settled(lines, mesh);
        bare.len()
    }

    /// A number no ridge has: one more than the largest in use.
    fn next_id(&self) -> u32 {
        self.0.iter().map(|line| line.id + 1).max().unwrap_or(0)
    }

    /// The position in `lines` of the ridge that `key` refers to: its
    /// number, or its name.
    pub fn find(&self, key: &str) -> Option<usize> {
        match key.parse::<u32>() {
            Ok(id) => self.0.iter().position(|line| line.id == id),
            Err(_) => self
                .0
                .iter()
                .position(|line| line.name.as_deref() == Some(key)),
        }
    }

    /// Name a ridge, or take its name away. A name must not be empty, not
    /// a number (numbers refer to ridges already) and not in use.
    pub fn set_name(&mut self, ridge: usize, name: Option<&str>) -> Result<(), Error> {
        if let Some(name) = name {
            check_name(name)?;
            if self.find(name).is_some_and(|other| other != ridge) {
                return Err(Error::InvalidInput(format!(
                    "another ridge is already named '{name}'"
                )));
            }
        }
        self.0[ridge].name = name.map(str::to_string);
        Ok(())
    }

    /// Give ridges numbers if a file did not have any.
    pub(crate) fn number_if_unnumbered(&mut self) {
        if self.0.len() > 1 && self.0.iter().all(|line| line.id == 0) {
            for (i, line) in self.0.iter_mut().enumerate() {
                line.id = i as u32;
            }
        }
    }

    /// Let the number of segments of every ridge follow the target size
    /// again, forgetting counts and sizes set by hand. Locked ridges keep
    /// theirs.
    pub fn follow_size(&mut self) {
        for line in &mut self.0 {
            if !line.rule.locked {
                line.rule.segments = None;
                line.rule.size = None;
            }
        }
    }

    /// Set how a ridge is divided into grid segments, and so the ridges
    /// linked to it, each growing the way it runs ([`crate::link`]).
    pub fn set_rule(&mut self, ridge: usize, rule: RidgeRule) {
        self.0[ridge].rule = rule;
        self.share_rule(ridge);
    }

    pub(crate) fn lines_mut(&mut self) -> &mut [RidgeLine] {
        &mut self.0
    }

    /// Set whether a ridge becomes a curve through its points.
    pub fn set_curved(&mut self, ridge: usize, curved: bool) {
        self.0[ridge].curved = curved;
    }

    /// Set the layers on the sides of a ridge.
    pub fn set_layers(&mut self, ridge: usize, layers: RidgeLayers) {
        self.0[ridge].layers = layers;
    }

    /// Set the parts of the fan along a ridge, or take the fan away.
    pub fn set_fan(&mut self, ridge: usize, fan: Option<u32>) {
        self.0[ridge].fan = fan;
    }

    /// Points where ridges end, in ascending order. A closed ridge that
    /// nothing else touches has no end.
    pub fn corner_points(&self) -> Vec<u32> {
        let mut points: Vec<u32> = self
            .0
            .iter()
            .filter(|line| !line.is_closed())
            .flat_map(|line| [line.points[0], *line.points.last().unwrap()])
            .collect();
        points.sort_unstable();
        points.dedup();
        points
    }

    /// Add a line through `path`, whose consecutive points must be joined
    /// by mesh edges. The line becomes one ridge, whatever its bends.
    ///
    /// Only where it must is the line cut: where it touches an existing
    /// ridge or itself, and where it runs along an edge that already is a
    /// ridge (that part is left out). Existing ridges are split where the
    /// new line touches them, and where another ridge ends in their middle
    /// (as a fault left them in saved projects); their pieces are divided
    /// as those stretches of them were (see [`RidgeRule::of_piece`]). A
    /// new ridge that meets ridges at its ends which set their division
    /// themselves has segments as long as theirs there, the shortest where
    /// several meet (see [`RidgeRule::between`]). `mesh` is the surface
    /// the ridges lie on.
    /// Returns whether anything was added.
    pub fn add(&mut self, mesh: &TriMesh, path: &[u32]) -> bool {
        let mut used: BTreeSet<Edge> = self.0.iter().flat_map(RidgeLine::edges).collect();
        let on_ridge: BTreeSet<u32> = self
            .0
            .iter()
            .flat_map(|l| l.points.iter().copied())
            .collect();
        let mut visits: BTreeMap<u32, usize> = BTreeMap::new();
        for &p in path {
            *visits.entry(p).or_default() += 1;
        }
        let closes = path.len() > 2 && path.first() == path.last();
        if closes {
            *visits.get_mut(&path[0]).unwrap() -= 1;
        }
        let breaks = |p: u32| on_ridge.contains(&p) || visits[&p] > 1;

        let mut pieces: Vec<Vec<u32>> = Vec::new();
        let mut piece: Vec<u32> = Vec::new();
        let mut flush = |piece: &mut Vec<u32>| {
            if piece.len() >= 2 {
                pieces.push(std::mem::take(piece));
            }
            piece.clear();
        };
        for w in path.windows(2) {
            if w[0] == w[1] || !used.insert(edge(w[0], w[1])) {
                flush(&mut piece);
                continue;
            }
            if piece.is_empty() {
                piece.push(w[0]);
            }
            piece.push(w[1]);
            if breaks(w[1]) {
                flush(&mut piece);
            }
        }
        flush(&mut piece);
        // A loop that was cut elsewhere still passes its start in one piece.
        if closes
            && !breaks(path[0])
            && pieces.len() >= 2
            && pieces[0][0] == path[0]
            && pieces.last().unwrap().last() == Some(&path[0])
        {
            let mut joined = pieces.pop().unwrap();
            joined.extend_from_slice(&pieces[0][1..]);
            pieces[0] = joined;
        }
        if pieces.is_empty() {
            return false;
        }

        let touched: BTreeSet<u32> = pieces.iter().flatten().copied().collect();
        self.split_at(&touched, mesh);
        // How long the segments are at the ends of the ridges that set
        // their division themselves: the shortest at every point.
        let mut sizes: BTreeMap<u32, f64> = BTreeMap::new();
        for line in &self.0 {
            let length = crate::spacing::length(mesh, line);
            if let Some((first, last)) = line.rule.end_sizes(length, line.is_closed()) {
                let ends = [
                    (line.points[0], first),
                    (line.points[line.points.len() - 1], last),
                ];
                for (point, size) in ends {
                    let least = sizes.entry(point).or_insert(size);
                    *least = least.min(size);
                }
            }
        }
        let first = self.next_id();
        self.0
            .extend(pieces.into_iter().zip(first..).map(|(piece, id)| {
                let ends = (piece[0], piece[piece.len() - 1]);
                let rule = match ends.0 == ends.1 {
                    true => RidgeRule::default(),
                    false => {
                        RidgeRule::between(sizes.get(&ends.0).copied(), sizes.get(&ends.1).copied())
                    }
                };
                RidgeLine {
                    rule,
                    ..RidgeLine::new(id, piece)
                }
            }));
        true
    }

    /// The line a ridge through the mesh edge `a`-`b` takes when it is run
    /// on from both ends of the edge: at every point, along the edge that
    /// turns least from the way it came, until it reaches a ridge, itself
    /// (it closes into a loop through the edge), or a point where every
    /// edge on turns by more than `options.corner_angle_deg` (a corner, or
    /// the end of a border). With `crease`, a feature angle, the edges
    /// folded by at least it (and the border) are taken first, so that the
    /// line keeps to a crease it meets; without, the line goes as straight
    /// as the edges allow. Empty if the edge is part of a ridge already.
    pub fn line_through_edge(
        &self,
        net: &EdgeNet,
        mesh: &TriMesh,
        (a, b): Edge,
        corner_angle_deg: f64,
        crease: Option<f64>,
    ) -> Vec<u32> {
        if self
            .0
            .iter()
            .any(|line| line.edges().any(|e| e == edge(a, b)))
        {
            return Vec::new();
        }
        let on_ridge: BTreeSet<u32> = self
            .0
            .iter()
            .flat_map(|line| line.points.iter().copied())
            .collect();
        let most = corner_angle_deg.to_radians();
        let creased = crease.map(|angle| magnet_factor(Some(angle.to_radians())));
        let mut visited: BTreeSet<u32> = [a, b].into();
        // Run a line on from its last point until it stops.
        let run = |line: &mut Vec<u32>, visited: &mut BTreeSet<u32>| loop {
            let (u, v) = (line[line.len() - 2], line[line.len() - 1]);
            if on_ridge.contains(&v) {
                return;
            }
            let p = |i: u32| mesh.points[i as usize];
            let came = sub(p(v), p(u));
            let onward = net
                .links_from(v)
                .filter(|link| link.to != u)
                .filter_map(|link| {
                    let on = sub(p(link.to), p(v));
                    let turn = norm(cross(came, on)).atan2(dot(came, on));
                    let crease = creased.is_some_and(|limit| link.magnet <= limit);
                    (turn <= most).then_some((!crease, turn, link.to))
                })
                .min_by(|x, y| {
                    (x.0, x.1)
                        .partial_cmp(&(y.0, y.1))
                        .expect("angles are numbers")
                });
            let Some((_, _, w)) = onward else {
                return;
            };
            line.push(w);
            if !visited.insert(w) {
                return; // it touches itself
            }
        };
        let mut forward = vec![a, b];
        run(&mut forward, &mut visited);
        if forward.last() == Some(&a) {
            return forward; // a loop
        }
        let mut backward = vec![b, a];
        run(&mut backward, &mut visited);
        let mut line: Vec<u32> = backward.into_iter().rev().collect();
        line.extend_from_slice(&forward[2..]);
        line
    }

    /// Split ridges where one of the given points, or the end of another
    /// ridge, lies in their middle. The pieces are divided as those
    /// stretches of the ridge were, by their lengths on `mesh`.
    fn split_at(&mut self, points: &BTreeSet<u32>, mesh: &TriMesh) {
        // How many ridges end at every point; a loop ends at its start once.
        let mut ends: BTreeMap<u32, usize> = BTreeMap::new();
        for line in &self.0 {
            *ends.entry(line.points[0]).or_default() += 1;
            if !line.is_closed() {
                *ends.entry(line.points[line.points.len() - 1]).or_default() += 1;
            }
        }
        // Whether a ridge is cut at point `p`, which is its start (and so
        // one of its ends) if `start`.
        let cut = |p: u32, start: bool| {
            points.contains(&p) || ends.get(&p).is_some_and(|&n| n > usize::from(start))
        };
        let mut next_id = self.next_id();
        // The way along a line to each of its points.
        let ways = |points: &[u32]| -> Vec<f64> {
            let mut along = vec![0.0];
            for w in points.windows(2) {
                let step = norm(sub(mesh.points[w[1] as usize], mesh.points[w[0] as usize]));
                along.push(along[along.len() - 1] + step);
            }
            along
        };
        // The piece of `line` between two of `points`, which are its
        // points from its start on.
        let mut piece = |line: &RidgeLine, points: &[u32], ways: &[f64], from: usize, to: usize| {
            let span = Some((ways[ways.len() - 1], ways[from], ways[to]));
            line.piece(from == 0, &points[from..=to], &mut next_id, span)
        };
        let mut lines = Vec::with_capacity(self.0.len());
        for line in std::mem::take(&mut self.0) {
            let last = line.points.len() - 1;
            if line.is_closed() {
                // Every point of a loop is in its middle; the start only
                // by convention. Make the first cut the start.
                let cuts: Vec<usize> = (0..last).filter(|&i| cut(line.points[i], i == 0)).collect();
                let Some(&first) = cuts.first() else {
                    lines.push(line);
                    continue;
                };
                let mut turned = line.points[first..last].to_vec();
                turned.extend_from_slice(&line.points[..=first]);
                if cuts.len() == 1 {
                    lines.push(RidgeLine {
                        points: turned,
                        ..line
                    });
                    continue;
                }
                let along = ways(&turned);
                let mut start = 0;
                for cut in cuts[1..].iter().map(|c| c - first).chain([last]) {
                    lines.push(piece(&line, &turned, &along, start, cut));
                    start = cut;
                }
            } else {
                let cuts: Vec<usize> = (1..last).filter(|&i| cut(line.points[i], false)).collect();
                if cuts.is_empty() {
                    lines.push(line);
                    continue;
                }
                let along = ways(&line.points);
                let mut start = 0;
                for cut in cuts.into_iter().chain([last]) {
                    lines.push(piece(&line, &line.points, &along, start, cut));
                    start = cut;
                }
            }
        }
        self.0 = lines;
        self.tidy_links();
    }

    /// Remove ridges by index.
    ///
    /// Where a removed ridge ended, two other ridges may be left meeting
    /// end to end. They are joined into one if the line through the point
    /// turns by no more than `join_angle_deg`: this undoes the split a
    /// ridge got when the removed one was drawn across it, and keeps real
    /// corners.
    ///
    /// The edges `must`, sorted, always have a ridge (ADR 0019; see
    /// [`RidgeSet::cover`]): a ridge that runs along them only stays as it
    /// is, and of another its stretches along them stay, as
    /// [`RidgeLine::piece`] makes them. Returns how many of the ridges to
    /// remove stay so, wholly or in part.
    pub fn remove(
        &mut self,
        mesh: &TriMesh,
        ridges: &[usize],
        join_angle_deg: f64,
        must: &[Edge],
    ) -> usize {
        let stays = |w: &[u32]| must.binary_search(&edge(w[0], w[1])).is_ok();
        let mut next_id = self.next_id();
        let mut ends = Vec::new();
        let mut stay = 0;
        let mut left = Vec::with_capacity(self.0.len());
        for (index, line) in std::mem::take(&mut self.0).into_iter().enumerate() {
            if !ridges.contains(&index) {
                left.push(line);
                continue;
            }
            let keep: Vec<bool> = line.points.windows(2).map(stays).collect();
            if keep.iter().all(|&keep| keep) {
                stay += 1;
                left.push(line);
                continue;
            }
            ends.extend([line.points[0], *line.points.last().unwrap()]);
            let runs = stretches(&line.points, &keep);
            stay += usize::from(!runs.is_empty());
            for (i, run) in runs.iter().enumerate() {
                ends.extend([run[0], *run.last().unwrap()]);
                left.push(line.piece(i == 0, run, &mut next_id, None));
            }
        }
        self.0 = left;
        ends.sort_unstable();
        ends.dedup();
        for point in ends {
            self.join_at(mesh, point, join_angle_deg);
        }
        self.tidy_links();
        stay
    }

    /// Join the two ridges that end at `point`, if there are exactly two
    /// and the line through the point is straight enough.
    fn join_at(&mut self, mesh: &TriMesh, point: u32, join_angle_deg: f64) {
        // (ridge, whether it starts here)
        let mut ends = Vec::new();
        for (i, line) in self.0.iter().enumerate() {
            if line.points[0] == point {
                ends.push((i, true));
            }
            if *line.points.last().unwrap() == point {
                ends.push((i, false));
            }
        }
        let &[(first, first_starts), (second, second_starts)] = ends.as_slice() else {
            return;
        };
        if first == second {
            return; // one ridge whose two ends meet: already a loop
        }
        // Walk the first ridge towards the point and the second away from it.
        let mut incoming = self.0[first].clone();
        if first_starts {
            incoming.points.reverse();
            incoming.rule.ratio = 1.0 / incoming.rule.ratio;
            incoming.layers = incoming.layers.swapped();
            if let Some(link) = &mut incoming.link {
                link.reversed = !link.reversed;
            }
        }
        let mut outgoing = self.0[second].points.clone();
        if !second_starts {
            outgoing.reverse();
        }
        let p = |i: u32| mesh.points[i as usize];
        let before = incoming.points[incoming.points.len() - 2];
        let (a, b) = (sub(p(point), p(before)), sub(p(outgoing[1]), p(point)));
        let turn = norm(cross(a, b)).atan2(dot(a, b));
        if turn > join_angle_deg.to_radians() {
            return;
        }
        incoming.points.extend_from_slice(&outgoing[1..]);
        if incoming.name.is_none() {
            incoming.name = self.0[second].name.clone();
        }
        self.0[first] = incoming;
        self.0.remove(second);
    }

    /// Fail unless these ridges are valid for `mesh`: they follow mesh
    /// edges and keep the two rules of a ridge set.
    pub fn check(&self, mesh: &TriMesh) -> Result<(), Error> {
        let invalid =
            |ridge: u32, what: String| Err(Error::InvalidInput(format!("ridge {ridge}: {what}")));
        let sides = sorted_sides(mesh);
        let mut ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        for line in &self.0 {
            if !ids.insert(line.id) {
                return invalid(
                    line.id,
                    format!("the number {} is used by two ridges", line.id),
                );
            }
            if let Some(name) = &line.name {
                check_name(name)?;
                if !names.insert(name) {
                    return invalid(line.id, format!("the name '{name}' is used by two ridges"));
                }
            }
        }
        let mut used = BTreeSet::new();
        // Per point: how many ridges pass it, and whether any passes it in
        // its middle.
        let mut passes: BTreeMap<u32, (usize, bool)> = BTreeMap::new();
        for line in &self.0 {
            if line.points.len() < 2 {
                return invalid(line.id, "a ridge needs at least two points".into());
            }
            if let Some(&p) = line
                .points
                .iter()
                .find(|&&p| p as usize >= mesh.points.len())
            {
                return invalid(line.id, format!("there is no point {p}"));
            }
            if !(line.rule.ratio.is_finite() && line.rule.ratio > 0.0) {
                return invalid(
                    line.id,
                    format!("the growth must be positive, not {}", line.rule.ratio),
                );
            }
            if line
                .rule
                .size
                .is_some_and(|size| !(size.is_finite() && size > 0.0))
            {
                return invalid(line.id, "the segment size must be positive".into());
            }
            if line.rule.segments == Some(0) {
                return invalid(line.id, "a ridge needs at least one segment".into());
            }
            for setting in [line.layers.left, line.layers.right].into_iter().flatten() {
                if let Err(e) = setting.check() {
                    return invalid(line.id, e.to_string());
                }
            }
            for w in line.points.windows(2) {
                if edge_triangles(&sides, w[0], w[1]).next().is_none() {
                    return invalid(
                        line.id,
                        format!("points {} and {} are not joined by a mesh edge", w[0], w[1]),
                    );
                }
                if !used.insert(edge(w[0], w[1])) {
                    return invalid(
                        line.id,
                        format!("the edge {}-{} is already part of a ridge", w[0], w[1]),
                    );
                }
            }
            let last = line.points.len() - 1;
            let visited = if line.is_closed() { last } else { last + 1 };
            for (k, &p) in line.points[..visited].iter().enumerate() {
                let entry = passes.entry(p).or_default();
                entry.0 += 1;
                entry.1 |= k != 0 && k != last;
            }
        }
        for line in &self.0 {
            if let Some(p) = line
                .points
                .iter()
                .find(|p| matches!(passes[p], (2.., true)))
            {
                return invalid(
                    line.id,
                    format!(
                        "ridges may only meet at their ends, but point {p} is in the middle of one"
                    ),
                );
            }
        }
        Ok(())
    }

    /// The ridge graph of these ridges on `mesh`: their corners and the
    /// patches they enclose. Ridges keep their numbers.
    ///
    /// Borders of holes and non-manifold edges bound patches whether or not
    /// a ridge runs along them, because a patch cannot continue across them.
    pub fn graph(&self, mesh: &TriMesh) -> RidgeGraph {
        self.graph_bounded(mesh, &[])
    }

    /// The ridge graph of these ridges on `mesh`, whose patches do not
    /// continue across the edges `bounds` either, ridge or not: the edges
    /// along which parts were joined (ADR 0018).
    pub fn graph_bounded(&self, mesh: &TriMesh, bounds: &[Edge]) -> RidgeGraph {
        let sides = sorted_sides(mesh);
        let mut ridge_edges: Vec<Edge> = self
            .0
            .iter()
            .flat_map(RidgeLine::edges)
            .chain(bounds.iter().copied())
            .collect();
        ridge_edges.sort_unstable();

        // Triangles joined by an edge that is not a ridge edge share a patch.
        let mut sets = DisjointSets::new(mesh.triangles.len());
        for group in sides.chunk_by(same_edge) {
            if let [s, t] = group
                && ridge_edges.binary_search(&(s.0, s.1)).is_err()
            {
                sets.union(s.2, t.2);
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

        let mut corners: Vec<Corner> = self
            .corner_points()
            .into_iter()
            .map(|point| Corner {
                point,
                ridges: Vec::new(),
            })
            .collect();
        let corner_index = |point: u32| {
            corners
                .binary_search_by_key(&point, |c| c.point)
                .ok()
                .map(|i| i as u32)
        };
        let mut ridges = Vec::with_capacity(self.0.len());
        for line in &self.0 {
            // A loop has a corner only if another ridge ends on its start.
            let ends = corner_index(line.points[0])
                .zip(corner_index(*line.points.last().unwrap()))
                .map(|(start, end)| [start, end]);
            let mut touching: Vec<u32> = line
                .points
                .windows(2)
                .flat_map(|w| edge_triangles(&sides, w[0], w[1]))
                .map(|t| triangle_patch[t])
                .collect();
            touching.sort_unstable();
            touching.dedup();
            ridges.push(Ridge {
                id: line.id,
                name: line.name.clone(),
                points: line.points.clone(),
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
}

fn check_name(name: &str) -> Result<(), Error> {
    if name.is_empty() || name.parse::<u32>().is_ok() || name.contains([',', '"']) {
        return Err(Error::InvalidInput(format!(
            "'{name}' cannot be a ridge name: a name is not empty, not a number, \
             and has no comma or quote"
        )));
    }
    if name.trim() != name {
        return Err(Error::InvalidInput(format!(
            "the ridge name '{name}' starts or ends with a space"
        )));
    }
    Ok(())
}

/// Extract the ridge graph of a surface by automatic detection.
pub fn extract_ridges(mesh: &TriMesh, options: &RidgeOptions) -> RidgeGraph {
    RidgeSet::detect(mesh, options).graph(mesh)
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
    /// Both directions of every feature edge, sorted: the neighbors of a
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

/// What a path along mesh edges makes as short as possible.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PathCost {
    /// The length, with edges where the surface folds counted shorter, so
    /// that a path between two points on a crease follows the crease, like
    /// a magnetic lasso follows an outline in a picture. See
    /// [`magnet_factor`].
    #[default]
    Magnet,
    /// The length alone.
    Shortest,
}

/// How much of its length an edge counts for in [`PathCost::Magnet`]:
/// `1 - min(fold, 90°) / 180°`, where the fold is the angle between the
/// normals of the edge's two triangles.
///
/// A flat edge counts for its whole length, an edge folded by a right angle
/// or more, such as the edge of a box, for half of it, and the share falls
/// linearly with the angle in between. Edges on the border of the surface
/// and edges of three or more triangles bound the surface as sharply as a
/// fold can, and count for half too; an edge next to a degenerate triangle
/// has no fold and counts in full.
///
/// Because no edge counts for less than half its length, a magnet path is
/// never more than twice as long as the shortest path: the pull of a
/// crease can make a path go around, but not wander off. The right angle
/// is the one constant: folds beyond it are as clear a crease as can be,
/// so they need not pull harder.
pub fn magnet_factor(fold: Option<f64>) -> f64 {
    use std::f64::consts::{FRAC_PI_2, PI};
    fold.map_or(1.0, |angle| 1.0 - angle.clamp(0.0, FRAC_PI_2) / PI)
}

/// The edges of a mesh as a graph, for finding paths between points.
pub struct EdgeNet {
    /// Both directions of every edge, sorted: the neighbors of a point are
    /// a contiguous run.
    links: Vec<Link>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Link {
    from: u32,
    to: u32,
    /// Share of the length the edge counts for in [`PathCost::Magnet`].
    magnet: f64,
}

impl EdgeNet {
    pub fn new(mesh: &TriMesh) -> Self {
        let normals = unit_normals(mesh);
        let mut links: Vec<_> = sorted_sides(mesh)
            .chunk_by(same_edge)
            .flat_map(|sides| {
                let (a, b) = (sides[0].0, sides[0].1);
                let magnet = match sides {
                    [s, t] => magnet_factor(fold_angle(s, t, &normals)),
                    // A border or a non-manifold edge: as sharp as a fold counts.
                    _ => magnet_factor(Some(std::f64::consts::FRAC_PI_2)),
                };
                [
                    Link {
                        from: a,
                        to: b,
                        magnet,
                    },
                    Link {
                        from: b,
                        to: a,
                        magnet,
                    },
                ]
            })
            .collect();
        links.sort_unstable_by_key(|l| (l.from, l.to));
        EdgeNet { links }
    }

    /// The links from a point to its neighbors.
    fn links_from(&self, v: u32) -> impl Iterator<Item = &Link> + '_ {
        let start = self.links.partition_point(|l| l.from < v);
        self.links[start..].iter().take_while(move |l| l.from == v)
    }

    /// Every edge once, as its two points with the smaller first, sorted.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.links
            .iter()
            .filter(|l| l.from < l.to)
            .map(|l| (l.from, l.to))
    }

    /// Shortest path from one point to another along mesh edges, including
    /// both ends. `None` when the points are not connected.
    pub fn shortest_path(&self, mesh: &TriMesh, from: u32, to: u32) -> Option<Vec<u32>> {
        self.path(mesh, from, to, PathCost::Shortest)
    }

    /// The path from one point to another along mesh edges that costs
    /// least, including both ends. `None` when the points are not connected.
    pub fn path(&self, mesh: &TriMesh, from: u32, to: u32, cost: PathCost) -> Option<Vec<u32>> {
        PathSearch::new(mesh, from, cost).path_to(self, mesh, to)
    }
}

/// Paths along mesh edges that cost least from one point to any other
/// (Dijkstra).
///
/// The search only goes as far as the targets asked for and continues from
/// where it stopped, so asking for many targets from the same start, as
/// when a path follows the pointer, costs one search in total. The paths
/// are the same whatever the order of the questions.
pub struct PathSearch {
    from: u32,
    cost: PathCost,
    distance: Vec<f64>,
    previous: Vec<u32>,
    /// Points whose path is final.
    settled: Vec<bool>,
    queue: BinaryHeap<Reached>,
}

impl PathSearch {
    pub fn new(mesh: &TriMesh, from: u32, cost: PathCost) -> Self {
        let mut search = PathSearch {
            from,
            cost,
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

    /// What the paths make as short as possible.
    pub fn cost(&self) -> PathCost {
        self.cost
    }

    /// Path to `to` that costs least, including both ends. `None` when `to`
    /// cannot be reached. `net` and `mesh` must be those the search was
    /// made for.
    pub fn path_to(&mut self, net: &EdgeNet, mesh: &TriMesh, to: u32) -> Option<Vec<u32>> {
        self.settle(net, mesh, to)?;
        let mut path = vec![to];
        while *path.last().unwrap() != self.from {
            path.push(self.previous[*path.last().unwrap() as usize]);
        }
        path.reverse();
        Some(path)
    }

    /// What the path to `to` costs: its length in [`PathCost::Shortest`].
    /// `None` when `to` cannot be reached.
    pub fn cost_to(&mut self, net: &EdgeNet, mesh: &TriMesh, to: u32) -> Option<f64> {
        self.settle(net, mesh, to)?;
        Some(self.distance[to as usize])
    }

    /// Run the search until the path to `to` is final.
    fn settle(&mut self, net: &EdgeNet, mesh: &TriMesh, to: u32) -> Option<()> {
        while !self.settled[to as usize] {
            let Reached { distance: d, point } = self.queue.pop()?;
            if self.settled[point as usize] {
                continue; // an outdated queue entry
            }
            self.settled[point as usize] = true;
            for link in net.links_from(point) {
                let next = link.to;
                let length = norm(sub(mesh.points[next as usize], mesh.points[point as usize]));
                let step = match self.cost {
                    PathCost::Magnet => length * link.magnet,
                    PathCost::Shortest => length,
                };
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
        Some(())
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
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RidgeReport {
    pub corners: Vec<CornerInfo>,
    pub ridges: Vec<RidgeInfo>,
    pub patches: Vec<PatchInfo>,
    /// The corners of patches where layers along ridges end, where it is
    /// known (theory: layers 6.2).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layer_ends: Vec<LayerEndInfo>,
}

/// How the layers along ridges end at a corner of a patch (theory: layers
/// 6.2; 5.1, input 7).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerEndInfo {
    /// The corner, by its number among the corners.
    pub corner: usize,
    pub patch: u32,
    /// The angle of the patch at the corner, in degrees.
    pub angle: f64,
    /// The numbers of the ridges that meet there along the border of the
    /// patch, the one that arrives first.
    pub ridges: [u32; 2],
    /// Whether the layers end along the ridge beside them as it is set,
    /// or `None` where the angle decides.
    pub set: Option<bool>,
    /// Whether they end along the ridge beside them.
    pub along: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CornerInfo {
    pub id: usize,
    pub position: Vec3,
    pub ridges: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RidgeInfo {
    /// Number of the ridge, which it keeps while other ridges come and go.
    pub id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub closed: bool,
    /// Number of feature edges in the ridge.
    pub segments: usize,
    pub length: f64,
    /// Start and end corner, absent for a closed ridge.
    pub corners: Option<[u32; 2]>,
    pub patches: Vec<u32>,
    /// The patch on its left and on its right, walking from its start on
    /// the outside of the surface, where that side is one patch.
    pub left: Option<u32>,
    pub right: Option<u32>,
    /// The layers on its sides, where they are known.
    #[serde(skip_serializing_if = "RidgeLayers::is_empty")]
    pub layers: RidgeLayers,
    /// Whether the ridge becomes a curve, where it is known.
    #[serde(skip_serializing_if = "is_curved")]
    pub curved: bool,
    /// The parts of its fan, where it is known and it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fan: Option<u32>,
    /// The link it is in, where it is known and it is in one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link: Option<RidgeLink>,
    /// Where the ridge is, to tell ridges apart without a picture.
    pub bounds: BoundingBox,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PatchInfo {
    pub id: usize,
    pub triangles: usize,
    pub area: f64,
    pub ridges: Vec<u32>,
    /// The first triangle of the patch, in the surface described.
    pub first_triangle: u32,
    /// How the faces of the patch are made.
    pub method: PatchMethod,
    /// The layers of the volume mesh on the patch (theory: layers 7.1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<LayerSetting>,
    /// For the surface of a project: whether the points of the surface
    /// mesh go onto the curved surface on the patch (guide 6.4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curved: Option<bool>,
    /// Whether the patch can be a structured grid of quadrilaterals with
    /// the ridges and their division as they are (quad-surface-meshing
    /// 6.1), where the division is known, and why not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub can_be_grid: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_obstacle: Option<String>,
    /// For the surface of a project: the part of the patch, and its first
    /// triangle as a triangle of the part's own surface, which is what a
    /// setting of the patch is kept by (ADR 0011).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part_triangle: Option<u32>,
    /// For the surface of a project: the name of the boundary on the
    /// patch, where one is set; without one it is named by its part.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary: Option<String>,
}

impl RidgeReport {
    /// Add the layers on the sides of every ridge, from the ridges the
    /// graph was made of.
    pub fn set_layers(&mut self, ridges: &RidgeSet) {
        for (info, line) in self.ridges.iter_mut().zip(ridges.lines()) {
            info.layers = line.layers;
            info.curved = line.curved;
            info.fan = line.fan;
            info.link = line.link;
        }
    }

    /// Add whether each patch can be a structured grid, from
    /// [`crate::surface::structured_grid_obstacles`].
    pub fn set_grid_obstacles(&mut self, obstacles: &[Option<String>]) {
        for (info, obstacle) in self.patches.iter_mut().zip(obstacles) {
            info.can_be_grid = Some(obstacle.is_none());
            info.grid_obstacle = obstacle.clone();
        }
    }
}

/// Describe a ridge graph of `mesh`.
pub fn describe_ridges(mesh: &TriMesh, graph: &RidgeGraph) -> RidgeReport {
    // The graph refers to ridges by position; the report by their numbers.
    let ids = |ridges: &[u32]| -> Vec<u32> {
        ridges
            .iter()
            .map(|&i| graph.ridges[i as usize].id)
            .collect()
    };
    let corners = graph.corners.iter().enumerate().map(|(id, c)| CornerInfo {
        id,
        position: mesh.points[c.point as usize],
        ridges: ids(&c.ridges),
    });
    let sides = crate::surface::ridge_sides(mesh, graph);
    let ridges = graph.ridges.iter().zip(&sides).map(|(r, &[left, right])| {
        let first = mesh.points[r.points[0] as usize];
        let mut bounds = BoundingBox {
            min: first,
            max: first,
        };
        for &i in &r.points {
            bounds.include(mesh.points[i as usize]);
        }
        RidgeInfo {
            id: r.id,
            name: r.name.clone(),
            closed: r.is_closed(),
            segments: r.points.len() - 1,
            length: r.length(mesh),
            corners: r.corners,
            patches: r.patches.clone(),
            left,
            right,
            layers: RidgeLayers::default(),
            curved: true,
            fan: None,
            link: None,
            bounds,
        }
    });
    let patches = graph.patches.iter().enumerate().map(|(id, p)| PatchInfo {
        id,
        triangles: p.triangles.len(),
        area: p.area(mesh),
        ridges: ids(&p.ridges),
        first_triangle: p.triangles.first().copied().unwrap_or(0),
        method: PatchMethod::default(),
        layers: None,
        curved: None,
        can_be_grid: None,
        grid_obstacle: None,
        part: None,
        part_triangle: None,
        boundary: None,
    });
    RidgeReport {
        corners: corners.collect(),
        ridges: ridges.collect(),
        patches: patches.collect(),
        layer_ends: Vec::new(),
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

    fn ridge_with(set: &RidgeSet, points: &[u32]) -> usize {
        let reversed: Vec<u32> = points.iter().rev().copied().collect();
        set.lines()
            .iter()
            .position(|l| l.points == points || l.points == reversed)
            .expect("the ridge exists")
    }

    #[test]
    fn removing_a_cube_edge_merges_two_faces() {
        let mesh = cube();
        let mut set = RidgeSet::detect(&mesh, &RidgeOptions::default());
        assert_eq!(set.len(), 12);
        set.remove(
            &mesh,
            &[ridge_with(&set, &[0, 1])],
            45.0,
            &bounding_edges(&mesh),
        );
        // The ridges left at both ends meet at right angles: they stay apart.
        assert_eq!(set.len(), 11);
        assert_eq!(set.graph(&mesh).patches.len(), 5);
        set.check(&mesh).unwrap();

        assert!(set.add(&mesh, &[1, 0]));
        assert_eq!(set.len(), 12);
        assert_eq!(set.graph(&mesh).patches.len(), 6);
        // Drawing along existing ridges adds nothing.
        assert!(!set.add(&mesh, &[0, 1, 3]));
    }

    #[test]
    fn added_line_splits_a_flat_patch_and_the_ridges_it_touches() {
        let mesh = grid();
        let mut set = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let detected = set.clone();
        assert_eq!(set.len(), 4); // the four sides of the border
        assert_eq!(set.graph(&mesh).patches.len(), 1);

        assert!(set.add(&mesh, &[1, 4, 7]));
        set.check(&mesh).unwrap();
        // The two sides it ends on are split in two.
        assert_eq!(set.len(), 7);
        let graph = set.graph(&mesh);
        assert_eq!(graph.patches.len(), 2);
        assert_eq!(graph.corners.len(), 6);
        assert_eq!(graph.ridges[ridge_with(&set, &[1, 4, 7])].patches, [0, 1]);

        // Removing it joins the split sides again, as they are straight.
        set.remove(
            &mesh,
            &[ridge_with(&set, &[1, 4, 7])],
            45.0,
            &bounding_edges(&mesh),
        );
        assert_eq!(set.len(), 4);
        assert_eq!(set.graph(&mesh).corners.len(), 4);
        for line in detected.lines() {
            ridge_with(&set, &line.points);
        }
    }

    // A joined ridge may run the other way than one of its pieces did; its
    // layers stay on the side of their patch.
    #[test]
    fn joined_ridges_keep_their_layers_on_their_side() {
        use crate::surface::{LayerSetting, RidgeSide, ridge_sides};
        let mesh = grid();
        let mut set = RidgeSet::detect(&mesh, &RidgeOptions::default());
        assert!(set.add(&mesh, &[1, 4, 7]));
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        // Layers on the side with the patch, of every piece of the border.
        let graph = set.graph(&mesh);
        let sides = ridge_sides(&mesh, &graph);
        let middle = ridge_with(&set, &[1, 4, 7]);
        for (r, patches) in sides.iter().enumerate() {
            if r == middle {
                continue;
            }
            let mut layers = RidgeLayers::default();
            for side in RidgeSide::BOTH {
                if patches[side.index()].is_some() {
                    layers.set(side, Some(setting));
                }
            }
            set.set_layers(r, layers);
        }
        set.remove(&mesh, &[middle], 45.0, &bounding_edges(&mesh));
        assert_eq!(set.len(), 4);
        let graph = set.graph(&mesh);
        let sides = ridge_sides(&mesh, &graph);
        for (r, line) in set.lines().iter().enumerate() {
            for side in RidgeSide::BOTH {
                assert_eq!(
                    line.layers.side(side).is_some(),
                    sides[r][side.index()].is_some(),
                    "ridge {r} has layers on its {side} side"
                );
            }
        }
    }

    #[test]
    fn a_drawn_line_is_one_ridge_whatever_its_bends() {
        let mesh = grid();
        let mut set = RidgeSet::default();
        assert!(set.add(&mesh, &[3, 4, 1])); // a right angle at point 4
        assert_eq!(set.len(), 1);
        let graph = set.graph(&mesh);
        assert_eq!(graph.corners.len(), 2);
        // It runs from point 3 to point 1; corners are numbered by point.
        assert_eq!(graph.ridges[0].corners, Some([1, 0]));
        set.check(&mesh).unwrap();
    }

    #[test]
    fn a_drawn_loop_is_one_closed_ridge() {
        let mesh = cube();
        let mut set = RidgeSet::default();
        assert!(set.add(&mesh, &[0, 1, 3, 2, 0])); // around the bottom face
        assert_eq!(set.len(), 1);
        let graph = set.graph(&mesh);
        assert_eq!(graph.patches.len(), 2);
        assert!(graph.corners.is_empty());
        assert!(graph.ridges[0].is_closed());
        assert_eq!(graph.ridges[0].corners, None);

        // A ridge that ends on the loop gives the loop a corner there.
        assert!(set.add(&mesh, &[3, 7]));
        set.check(&mesh).unwrap();
        assert_eq!(set.len(), 2);
        assert_eq!(set.lines()[0].points, [3, 2, 0, 1, 3]);
        let graph = set.graph(&mesh);
        assert_eq!(graph.corners.len(), 2);
        assert_eq!(graph.ridges[0].corners, Some([0, 0]));
        assert!(graph.ridges[0].is_closed());
    }

    // A loop that another ridge ends on is split where a new ridge touches
    // it, not turned to start there: drawing a ridge along the leading edge
    // of the wing of the test shapes left its trailing edge in the middle
    // of the loop around its end face.
    #[test]
    fn a_loop_another_ridge_ends_on_is_split_where_a_new_one_touches_it() {
        let mesh = cube();
        let mut set = RidgeSet::default();
        assert!(set.add(&mesh, &[0, 1, 3, 2, 0])); // around the bottom face
        assert!(set.add(&mesh, &[3, 7]));
        assert!(set.add(&mesh, &[1, 5]));
        set.check(&mesh).unwrap();
        assert_eq!(set.len(), 4);
        ridge_with(&set, &[3, 2, 0, 1]);
        ridge_with(&set, &[1, 3]);
        assert_eq!(set.graph(&mesh).corners.len(), 4);

        // Ridges left so, ending in the middle of the loop, are split when
        // a ridge is drawn anywhere.
        let mut left = RidgeSet(vec![
            RidgeLine::new(0, vec![1, 3, 2, 0, 1]),
            RidgeLine::new(1, vec![3, 7]),
            RidgeLine::new(2, vec![1, 5]),
        ]);
        assert!(left.check(&mesh).is_err());
        assert!(left.add(&mesh, &[4, 6]));
        left.check(&mesh).unwrap();
        ridge_with(&left, &[3, 2, 0, 1]);
        ridge_with(&left, &[1, 3]);
    }

    // A line run on from an edge goes as straight as it can, and stops at
    // ridges, at corners and where it closes into a loop.
    #[test]
    fn a_line_runs_on_from_an_edge_until_it_stops() {
        // Across the middle of a flat grid, from border ridge to border
        // ridge.
        let mesh = grid();
        let set = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let net = EdgeNet::new(&mesh);
        assert_eq!(
            set.line_through_edge(&net, &mesh, (3, 4), 45.0, Some(30.0)),
            [3, 4, 5]
        );
        assert_eq!(
            set.line_through_edge(&net, &mesh, (4, 5), 45.0, None),
            [3, 4, 5]
        );
        // An edge of a ridge gives nothing.
        assert!(
            set.line_through_edge(&net, &mesh, (0, 1), 45.0, None)
                .is_empty()
        );
        // An edge of a cube without ridges: both ends are corners.
        let mesh = cube();
        let net = EdgeNet::new(&mesh);
        let none = RidgeSet::default();
        assert_eq!(
            none.line_through_edge(&net, &mesh, (0, 1), 45.0, Some(30.0)),
            [0, 1]
        );
        // Around a tube of 16 sides it closes into a loop.
        let (n, rings) = (16u32, 3u32);
        let mut tube = TriMesh::default();
        for j in 0..rings {
            for i in 0..n {
                let angle = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                tube.points.push([angle.cos(), angle.sin(), f64::from(j)]);
            }
        }
        let at = |i: u32, j: u32| j * n + i % n;
        for j in 0..rings - 1 {
            for i in 0..n {
                tube.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                tube.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let set = RidgeSet::detect(&tube, &RidgeOptions::default());
        let net = EdgeNet::new(&tube);
        let line = set.line_through_edge(&net, &tube, (at(0, 1), at(1, 1)), 45.0, Some(30.0));
        assert_eq!(line.len() as u32, n + 1);
        assert_eq!(line.first(), line.last());
        assert!(line.iter().all(|&v| v / n == 1), "{line:?}");
        // Turning by more than the corner angle at every step, it stops.
        assert_eq!(
            set.line_through_edge(&net, &tube, (at(0, 1), at(1, 1)), 10.0, None),
            [at(0, 1), at(1, 1)]
        );
    }

    #[test]
    fn a_line_crossing_a_ridge_is_cut_there() {
        let mesh = grid();
        let mut set = RidgeSet::default();
        set.add(&mesh, &[3, 4, 5]);
        assert!(set.add(&mesh, &[1, 4, 7]));
        set.check(&mesh).unwrap();
        assert_eq!(set.len(), 4);
        assert_eq!(set.graph(&mesh).corners.len(), 5);
    }

    // ADR 0018, 3: the ridges of joined parts as one set. A later ridge
    // loses the edges an earlier one has, and ridges are split where
    // another one touches their middle.
    #[test]
    fn ridges_of_joined_parts_are_settled_into_one_set() {
        // Points in a row: none of these ridges sets its division, so
        // that where they lie does not matter.
        let mesh = TriMesh {
            points: (0..8).map(|i| [f64::from(i), 0.0, 0.0]).collect(),
            triangles: Vec::new(),
        };
        let line = |id: u32, points: &[u32]| RidgeLine {
            fan: Some(3),
            ..RidgeLine::new(id, points.to_vec())
        };
        let lines = vec![
            line(0, &[0, 1, 2, 3]),
            line(1, &[5, 1, 6]),
            line(2, &[2, 3, 4]),
            line(7, &[3, 2]),
        ];
        let set = RidgeSet::settled(lines, &mesh);
        let got: Vec<(u32, &[u32])> = set
            .lines()
            .iter()
            .map(|line| (line.id, &line.points[..]))
            .collect();
        let expected: [(u32, &[u32]); 5] = [
            (0, &[0, 1]),
            (3, &[1, 2, 3]),
            (1, &[5, 1]),
            (4, &[1, 6]),
            (2, &[3, 4]),
        ];
        assert_eq!(got, expected);
        assert!(set.lines().iter().all(|line| line.fan == Some(3)));
        // Settled again, the set stays as it is; so does a set that needs
        // nothing.
        assert_eq!(RidgeSet::settled(set.clone().into_lines(), &mesh), set);
        let apart = vec![
            line(0, &[0, 1, 2]),
            line(1, &[2, 3]),
            line(2, &[4, 5, 6, 4]),
        ];
        assert_eq!(RidgeSet::settled(apart.clone(), &mesh).into_lines(), apart);
    }

    // ADR 0019: the border of the surface always has a ridge. Removing
    // leaves the ridges along it, and of a ridge that runs on from it the
    // stretch along it; bare border edges get a ridge again.
    #[test]
    fn the_border_of_a_surface_keeps_its_ridges() {
        let mesh = grid();
        let must = bounding_edges(&mesh);
        let detected = RidgeSet::detect(&mesh, &RidgeOptions::default());
        assert_eq!(detected.len(), 4);
        let mut set = detected.clone();
        assert_eq!(set.remove(&mesh, &[0, 1, 2, 3], 45.0, &must), 4);
        assert_eq!(set, detected);
        // Without the rule they go, and the border still bounds the patch.
        assert_eq!(set.remove(&mesh, &[0, 1, 2, 3], 45.0, &[]), 0);
        assert!(set.is_empty());
        assert_eq!(set.graph(&mesh).patches.len(), 1);
        // Covered again, the border has the ridges that detection finds,
        // and nothing is added a second time.
        assert_eq!(set.cover(&mesh, &must, 45.0), must.len());
        let points = |set: &RidgeSet| -> Vec<Vec<u32>> {
            let lines = set.lines().iter();
            lines.map(|line| line.points.clone()).collect()
        };
        assert_eq!(points(&set), points(&detected));
        assert_eq!(set.cover(&mesh, &must, 45.0), 0);
        set.check(&mesh).unwrap();

        // A ridge along one side of the border that runs on into the
        // surface: its stretch along the border stays, with its number.
        let net = EdgeNet::new(&mesh);
        let inward = |from: u32| {
            net.edges().find_map(|(a, b)| {
                let to = [(a, b), (b, a)].into_iter().find(|&(a, _)| a == from)?.1;
                must.binary_search(&edge(from, to)).is_err().then_some(to)
            })
        };
        let (at, side, to) = (0..set.len())
            .find_map(|at| {
                let side = set.lines()[at].clone();
                let to = inward(*side.points.last().unwrap())?;
                Some((at, side, to))
            })
            .unwrap();
        let mut longer = side.clone();
        longer.points.push(to);
        let mut lines = set.clone().into_lines();
        lines[at] = longer;
        let mut set = RidgeSet::from_lines(lines);
        assert_eq!(set.remove(&mesh, &[at], 0.0, &must), 1);
        assert_eq!(set.lines()[at], side);
        assert_eq!(set.len(), 4);
    }

    #[test]
    fn ridges_from_edges_match_detection() {
        let mesh = cube();
        let edges = detect_feature_edges(&mesh, 30.0);
        assert_eq!(
            RidgeSet::from_edges(&mesh, &edges, 45.0),
            RidgeSet::detect(&mesh, &RidgeOptions::default())
        );
        // Unknown edges are ignored and borders are always included.
        let sheet = sheet();
        assert_eq!(RidgeSet::from_edges(&sheet, &[(0, 9)], 45.0).len(), 4);
    }

    #[test]
    fn ridges_keep_their_numbers_and_names() {
        let mesh = grid();
        let mut set = RidgeSet::default();
        set.add(&mesh, &[3, 4, 5]);
        set.add(&mesh, &[0, 1]);
        set.set_name(0, Some("middle")).unwrap();
        assert_eq!(set.find("middle"), Some(0));
        assert_eq!(set.find("1"), Some(1));
        assert!(set.set_name(1, Some("middle")).is_err());
        assert!(set.set_name(1, Some("12")).is_err());
        assert!(set.set_name(1, Some("")).is_err());

        // A crossing line splits ridge 0: its first piece keeps number and name.
        set.add(&mesh, &[1, 4, 7]);
        set.check(&mesh).unwrap();
        let ids: Vec<u32> = set.lines().iter().map(|l| l.id).collect();
        assert_eq!(ids, [0, 2, 1, 3, 4]);
        assert_eq!(set.lines()[0].points, [3, 4]);
        assert_eq!(set.find("middle"), Some(0));

        // Removing a ridge does not renumber the others.
        set.remove(&mesh, &[set.find("1").unwrap()], 45.0, &[]);
        assert_eq!(set.find("1"), None);
        assert_eq!(set.lines()[set.find("3").unwrap()].points, [1, 4]);
        let graph = set.graph(&mesh);
        assert_eq!(graph.ridges[0].name.as_deref(), Some("middle"));
        set.set_name(0, None).unwrap();
        assert_eq!(set.find("middle"), None);
    }

    /// Points for ridges that are told apart by their lengths: 0, 1 and 2
    /// in a row, 1 and 3 apart, and 3 and 4 on either side of point 1.
    fn row() -> TriMesh {
        TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [1.0, -2.0, 0.0],
            ],
            triangles: Vec::new(),
        }
    }

    /// The lengths of the grid segments of every ridge.
    fn segment_lengths(mesh: &TriMesh, set: &RidgeSet) -> Vec<Vec<f64>> {
        crate::spacing::distribute_points(mesh, set, 1.0)
            .unwrap()
            .iter()
            .map(|grid| {
                let steps = grid.points.windows(2);
                steps.map(|w| norm(sub(w[1], w[0]))).collect()
            })
            .collect()
    }

    // A ridge that another one splits keeps its segments: the pieces are
    // divided as those stretches of it were, whether it had a segment
    // length, a number of segments, or segments that grow.
    #[test]
    fn a_ridge_that_is_split_keeps_its_division() {
        let mesh = row();
        let split = |rule: RidgeRule| {
            let mut set = RidgeSet::default();
            set.add(&mesh, &[0, 1, 2]);
            set.set_rule(0, rule);
            let before = segment_lengths(&mesh, &set);
            assert!(set.add(&mesh, &[3, 1]));
            assert_eq!(set.lines()[0].points, [0, 1]);
            assert_eq!(set.lines()[1].points, [1, 2]);
            (before, set)
        };
        let close = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
        };
        // A segment length stays.
        let sized = RidgeRule {
            size: Some(0.5),
            locked: true,
            ..RidgeRule::default()
        };
        let (before, set) = split(sized);
        assert_eq!(set.lines()[0].rule, sized);
        assert_eq!(set.lines()[1].rule, sized);
        let after = segment_lengths(&mesh, &set);
        assert!(close(&[&after[0][..], &after[1][..]].concat(), &before[0]));
        // A number of segments is shared out by length.
        let counted = RidgeRule {
            segments: Some(8),
            ..RidgeRule::default()
        };
        let (before, set) = split(counted);
        assert_eq!(set.lines()[0].rule.segments, Some(2));
        assert_eq!(set.lines()[1].rule.segments, Some(6));
        let after = segment_lengths(&mesh, &set);
        assert!(close(&[&after[0][..], &after[1][..]].concat(), &before[0]));
        // Segments that grow keep growing over both pieces: as many
        // segments, each piece from shorter to longer, and the second
        // piece going on about where the first ends.
        let graded = RidgeRule {
            segments: Some(8),
            ratio: 4.0,
            ..RidgeRule::default()
        };
        let (before, set) = split(graded);
        let pieces = [set.lines()[0].rule, set.lines()[1].rule];
        assert_eq!(pieces.map(|rule| rule.segments), [Some(3), Some(5)]);
        // Every segment is longer than the one before by the same factor
        // as on the whole ridge: twice on the first piece, four times on
        // the second.
        let factor = 4f64.powf(1.0 / 7.0);
        assert!((pieces[0].ratio - factor.powi(2)).abs() < 1e-12);
        assert!((pieces[1].ratio - factor.powi(4)).abs() < 1e-12);
        let after = segment_lengths(&mesh, &set);
        let joined = [&after[0][..], &after[1][..]].concat();
        assert_eq!(joined.len(), before[0].len());
        for (was, is) in before[0].iter().zip(&joined) {
            assert!((is / was - 1.0).abs() < 0.2, "{before:?} {joined:?}");
        }
        // A ridge that follows the size of the model goes on following it.
        let (_, set) = split(RidgeRule::default());
        assert!(
            set.lines()
                .iter()
                .all(|line| line.rule == RidgeRule::default())
        );
    }

    // The pieces of a ridge that another one splits have its layers, on
    // the side they were on.
    #[test]
    fn a_ridge_that_is_split_keeps_its_layers() {
        use crate::surface::{LayerSetting, RidgeSide, ridge_sides};
        let mesh = grid();
        let mut set = RidgeSet::detect(&mesh, &RidgeOptions::default());
        assert_eq!(set.len(), 4);
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        // Layers on the side with the patch, of every ridge of the border.
        let sides = ridge_sides(&mesh, &set.graph(&mesh));
        for (r, patches) in sides.iter().enumerate() {
            let mut layers = RidgeLayers::default();
            for side in RidgeSide::BOTH {
                if patches[side.index()].is_some() {
                    layers.set(side, Some(setting));
                }
            }
            assert!(!layers.is_empty());
            set.set_layers(r, layers);
        }
        // The new ridge splits two of them.
        assert!(set.add(&mesh, &[1, 4, 7]));
        assert_eq!(set.len(), 7);
        let middle = ridge_with(&set, &[1, 4, 7]);
        let sides = ridge_sides(&mesh, &set.graph(&mesh));
        for (r, line) in set.lines().iter().enumerate() {
            for side in RidgeSide::BOTH {
                let layers = line.layers.side(side);
                if r == middle {
                    assert_eq!(layers, None);
                } else {
                    let expected = sides[r][side.index()].map(|_| setting);
                    assert_eq!(layers, expected, "ridge {r}, its {side} side");
                }
            }
        }
    }

    // A new ridge has segments as long as those of the ridges it meets at
    // its ends, where these set their division themselves: as long as
    // theirs at one end, or growing from the one to the other.
    #[test]
    fn a_new_ridge_takes_the_segment_length_of_the_ridges_it_meets() {
        let mesh = row();
        let sized = |size: f64| RidgeRule {
            size: Some(size),
            ..RidgeRule::default()
        };
        let mut set = RidgeSet::default();
        set.add(&mesh, &[0, 1, 2]);
        // Nothing to take from a ridge that follows the size of the model.
        set.add(&mesh, &[3, 1]);
        assert_eq!(set.lines()[2].rule, RidgeRule::default());
        // The two pieces: fine from 0 to 1, coarser from 1 to 2. A ridge
        // to point 1 takes the finer of the two.
        set.set_rule(0, sized(0.125));
        set.set_rule(1, sized(0.5));
        set.add(&mesh, &[1, 4]);
        assert_eq!(set.lines()[3].points, [1, 4]);
        assert_eq!(set.lines()[3].rule, sized(0.125));
        // From the end of the coarser piece to the end of a finer ridge:
        // the segments grow from the one length to the other.
        let mut set = RidgeSet::default();
        set.add(&mesh, &[0, 1]);
        set.add(&mesh, &[2, 4]);
        set.set_rule(0, sized(0.125));
        set.set_rule(1, sized(0.5));
        set.add(&mesh, &[1, 2]);
        let rule = set.lines()[2].rule;
        // The lengths are taken as they are set: 0.5 does not go into the
        // length of its ridge, whose segments are a little longer.
        assert_eq!((rule.segments, rule.ratio), (None, 4.0));
        let all = segment_lengths(&mesh, &set);
        assert!(all[1][0] > 0.5, "{all:?}");
        let lengths = &all[2];
        let (first, last) = (lengths[0], lengths[lengths.len() - 1]);
        assert!((first / 0.125 - 1.0).abs() < 0.1, "{lengths:?}");
        assert!((last / 0.5 - 1.0).abs() < 0.1, "{lengths:?}");
        // Between two ridges with the same length set, it has that length
        // too, though their segments come out a little different.
        set.set_rule(0, sized(0.3));
        set.set_rule(1, sized(0.3));
        set.remove(&mesh, &[2], 45.0, &[]);
        set.add(&mesh, &[1, 2]);
        let all = segment_lengths(&mesh, &set);
        assert!(all[0][0] != all[1][0], "{all:?}");
        assert_eq!(set.lines()[2].rule, sized(0.3));
        // From a ridge with a number of segments, the length of its
        // segment there.
        let mut set = RidgeSet::default();
        set.add(&mesh, &[0, 1]);
        set.set_rule(
            0,
            RidgeRule {
                segments: Some(4),
                ..RidgeRule::default()
            },
        );
        set.add(&mesh, &[1, 2]);
        assert_eq!(set.lines()[1].rule, sized(0.25));
        // A ridge that is split and one that is new, in one go: the new
        // one takes the length of the pieces.
        let mut set = RidgeSet::default();
        set.add(&mesh, &[0, 1, 2]);
        set.set_rule(0, sized(0.25));
        set.add(&mesh, &[3, 1, 4]);
        assert_eq!(set.len(), 4);
        assert!(set.lines().iter().all(|line| line.rule == sized(0.25)));
    }

    #[test]
    fn following_the_size_spares_locked_ridges() {
        let mesh = grid();
        let mut set = RidgeSet::default();
        set.add(&mesh, &[0, 1]);
        set.add(&mesh, &[3, 4]);
        let by_hand = |locked| RidgeRule {
            segments: Some(9),
            size: None,
            ratio: 2.0,
            locked,
        };
        set.set_rule(0, by_hand(false));
        set.set_rule(1, by_hand(true));
        set.follow_size();
        assert_eq!(set.lines()[0].rule.segments, None);
        assert_eq!(set.lines()[0].rule.ratio, 2.0);
        assert_eq!(set.lines()[1].rule, by_hand(true));
    }

    #[test]
    fn invalid_ridge_sets_are_rejected() {
        let mesh = grid();
        let set = |lines: &[&[u32]]| {
            RidgeSet(
                lines
                    .iter()
                    .zip(0..)
                    .map(|(p, id)| RidgeLine::new(id, p.to_vec()))
                    .collect(),
            )
        };
        assert!(set(&[&[3, 4, 5], &[1, 4]]).check(&mesh).is_err()); // meets a middle
        assert!(set(&[&[0, 8]]).check(&mesh).is_err()); // not a mesh edge
        assert!(set(&[&[0, 1], &[1, 0]]).check(&mesh).is_err()); // edge used twice
        assert!(set(&[&[0, 99]]).check(&mesh).is_err());
        assert!(set(&[&[0]]).check(&mesh).is_err());
        set(&[&[3, 4], &[4, 5], &[1, 4]]).check(&mesh).unwrap();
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
        let mut search = PathSearch::new(&mesh, 0, PathCost::Shortest);
        // Far target first, then nearer ones that are already settled.
        for to in [8, 4, 0, 6, 2, 8] {
            assert_eq!(
                search.path_to(&net, &mesh, to),
                net.shortest_path(&mesh, 0, to)
            );
        }
    }

    /// Dijkstra by length as it was before paths could follow creases,
    /// to check that the shortest path has stayed the same.
    fn reference_shortest_path(mesh: &TriMesh, from: u32, to: u32) -> Option<Vec<u32>> {
        let mut neighbors = BTreeMap::<u32, BTreeSet<u32>>::new();
        for t in &mesh.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                neighbors.entry(a).or_default().insert(b);
                neighbors.entry(b).or_default().insert(a);
            }
        }
        let n = mesh.points.len();
        let (mut distance, mut previous) = (vec![f64::INFINITY; n], vec![u32::MAX; n]);
        let mut settled = vec![false; n];
        let mut queue = BinaryHeap::new();
        distance[from as usize] = 0.0;
        queue.push(Reached {
            distance: 0.0,
            point: from,
        });
        while !settled[to as usize] {
            let Reached { distance: d, point } = queue.pop()?;
            if std::mem::replace(&mut settled[point as usize], true) {
                continue;
            }
            for &next in neighbors.get(&point).into_iter().flatten() {
                let step = norm(sub(mesh.points[next as usize], mesh.points[point as usize]));
                if d + step < distance[next as usize] {
                    distance[next as usize] = d + step;
                    previous[next as usize] = point;
                    queue.push(Reached {
                        distance: d + step,
                        point: next,
                    });
                }
            }
        }
        let mut path = vec![to];
        while *path.last().unwrap() != from {
            path.push(previous[*path.last().unwrap() as usize]);
        }
        path.reverse();
        Some(path)
    }

    #[test]
    fn shortest_paths_are_what_they_were() {
        for mesh in [grid(), cube()] {
            let net = EdgeNet::new(&mesh);
            let n = mesh.points.len() as u32;
            for from in 0..n {
                for to in 0..n {
                    assert_eq!(
                        net.path(&mesh, from, to, PathCost::Shortest),
                        reference_shortest_path(&mesh, from, to),
                        "{from} to {to}"
                    );
                }
            }
        }
    }

    fn length(mesh: &TriMesh, path: &[u32]) -> f64 {
        path.windows(2)
            .map(|w| norm(sub(mesh.points[w[1] as usize], mesh.points[w[0] as usize])))
            .sum()
    }

    #[test]
    fn magnet_path_follows_the_edges_of_a_box() {
        // Points 0 = (0, 0, 0) and 3 = (1, 1, 0) are joined by the diagonal
        // of the bottom face, and by two edges of the box around it.
        let mesh = cube();
        let net = EdgeNet::new(&mesh);
        assert_eq!(net.path(&mesh, 0, 3, PathCost::Shortest), Some(vec![0, 3]));
        let magnet = net.path(&mesh, 0, 3, PathCost::Magnet).unwrap();
        // Of the two ways around, equally good, the one through the lower
        // point number is taken.
        assert_eq!(magnet, [0, 1, 3]);
        // Along an edge of the box, both are the same.
        assert_eq!(net.path(&mesh, 0, 1, PathCost::Magnet), Some(vec![0, 1]));
    }

    #[test]
    fn magnet_path_follows_the_creases_of_the_sample() {
        let mesh = crate::io::read_surface(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        ))
        .unwrap();
        let net = EdgeNet::new(&mesh);
        let at = |p: Vec3| {
            let found = mesh.points.iter().position(|&q| norm(sub(p, q)) < 1e-6);
            found.expect("a point of the sample") as u32
        };
        let height = |path: &[u32]| -> Vec<f64> {
            path.iter().map(|&i| mesh.points[i as usize][2]).collect()
        };
        // Opposite corners of the bottom of the box, joined by the diagonal
        // of its two triangles: the magnet path goes along two edges of
        // the box instead.
        let (from, to) = (at([0.0, 0.0, 0.0]), at([2.0, 1.0, 0.0]));
        assert_eq!(
            net.path(&mesh, from, to, PathCost::Shortest),
            Some(vec![from, to])
        );
        let magnet = net.path(&mesh, from, to, PathCost::Magnet).unwrap();
        assert_eq!(magnet.len(), 3);
        assert_eq!(height(&magnet), [0.0; 3]);
        assert!(
            [at([2.0, 0.0, 0.0]), at([0.0, 1.0, 0.0])].contains(&magnet[1]),
            "{magnet:?}"
        );

        // Two points a half turn apart on the rim of the top of the
        // cylinder: the shortest path cuts across the top through the
        // point its triangles fan from; the magnet path follows the rim.
        let rim = |angle: f64| {
            let (sin, cos) = angle.to_radians().sin_cos();
            at([1.0 + 0.3 * cos, 0.5 + 0.3 * sin, 1.7].map(|x| (x * 1e9).round() / 1e9))
        };
        let (from, to) = (rim(90.0), rim(270.0));
        let shortest = net.path(&mesh, from, to, PathCost::Shortest).unwrap();
        assert_eq!(shortest, [from, rim(0.0), to]);
        let magnet = net.path(&mesh, from, to, PathCost::Magnet).unwrap();
        // Half of the 32 sides of the rim.
        assert_eq!(magnet.len(), 17);
        assert_eq!(height(&magnet), [1.7; 17]);
        let radius = |&i: &u32| {
            let p = mesh.points[i as usize];
            ((p[0] - 1.0).powi(2) + (p[1] - 0.5).powi(2)).sqrt()
        };
        assert!(magnet.iter().all(|i| (radius(i) - 0.3).abs() < 1e-6));
    }

    #[test]
    fn magnet_path_follows_the_border_of_a_sheet() {
        // Corner to corner of a flat grid: across by the diagonals, or
        // around along the border, which bounds the surface like a crease.
        let mesh = grid();
        let net = EdgeNet::new(&mesh);
        assert_eq!(
            net.path(&mesh, 0, 8, PathCost::Shortest),
            Some(vec![0, 4, 8])
        );
        assert_eq!(
            net.path(&mesh, 0, 8, PathCost::Magnet),
            Some(vec![0, 1, 2, 5, 8])
        );
    }

    #[test]
    fn magnet_paths_are_at_most_twice_as_long_as_shortest_paths() {
        for mesh in [grid(), cube()] {
            let net = EdgeNet::new(&mesh);
            let n = mesh.points.len() as u32;
            for from in 0..n {
                for to in 0..n {
                    let shortest = net.path(&mesh, from, to, PathCost::Shortest).unwrap();
                    let magnet = net.path(&mesh, from, to, PathCost::Magnet).unwrap();
                    assert!(length(&mesh, &magnet) <= 2.0 * length(&mesh, &shortest) + 1e-12);
                }
            }
        }
    }

    #[test]
    fn magnet_factor_falls_with_the_fold() {
        use std::f64::consts::PI;
        assert_eq!(magnet_factor(Some(0.0)), 1.0);
        assert_eq!(magnet_factor(Some(PI / 4.0)), 0.75);
        assert_eq!(magnet_factor(Some(PI / 2.0)), 0.5);
        assert_eq!(magnet_factor(Some(PI)), 0.5);
        assert_eq!(magnet_factor(None), 1.0);
    }

    #[test]
    fn resumed_searches_answer_like_fresh_ones_in_both_costs() {
        for mesh in [grid(), cube()] {
            let net = EdgeNet::new(&mesh);
            let n = mesh.points.len() as u32;
            for cost in [PathCost::Magnet, PathCost::Shortest] {
                for from in 0..n {
                    let mut search = PathSearch::new(&mesh, from, cost);
                    assert_eq!(search.cost(), cost);
                    // Far targets first, then nearer ones already settled.
                    for to in (0..n).rev().chain(0..n) {
                        assert_eq!(
                            search.path_to(&net, &mesh, to),
                            net.path(&mesh, from, to, cost)
                        );
                        let path = search.path_to(&net, &mesh, to).unwrap();
                        let cost_to = search.cost_to(&net, &mesh, to).unwrap();
                        if cost == PathCost::Shortest {
                            assert!((cost_to - length(&mesh, &path)).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn edges_are_listed_once() {
        let net = EdgeNet::new(&cube());
        let edges: Vec<Edge> = net.edges().collect();
        assert_eq!(edges.len(), 18);
        assert!(edges.windows(2).all(|w| w[0] < w[1]));
        assert!(edges.iter().all(|e| e.0 < e.1));
    }

    #[test]
    fn shortest_path_reports_disconnected_points() {
        let mut mesh = grid();
        mesh.points.push([9.0, 9.0, 9.0]);
        let net = EdgeNet::new(&mesh);
        assert_eq!(net.shortest_path(&mesh, 0, 9), None);
    }
}
