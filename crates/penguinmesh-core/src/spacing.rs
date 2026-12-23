//! Grid points on ridges: where the points of the future mesh lie along
//! each feature line.
//!
//! Every ridge is divided into segments. The number of segments follows
//! from one target size for the whole model unless it is set for the ridge,
//! and the segments can grow from one end to the other.
//!
//! The grid points lie on the ridge's line through the mesh points for now.

use serde::{Deserialize, Serialize};

use crate::math::{Vec3, dot, norm, sub};
use crate::ridge::{RidgeLine, RidgeSet};
use crate::{Error, TriMesh};

/// How one ridge is divided, in the direction of its points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RidgeRule {
    /// Number of segments, if it is set for this ridge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<u32>,
    /// Target length of a segment of this ridge, if it is set; the number
    /// of segments is the ridge's length divided by it, rounded. Used when
    /// `segments` is not set. With neither, the ridge follows the target
    /// size of the whole model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    /// Length of the last segment divided by the length of the first.
    /// 1 gives equal segments; otherwise each segment is longer than the
    /// one before by a constant factor.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub ratio: f64,
    /// A locked ridge keeps its division: changing the target size or the
    /// settings of several ridges at once leaves it alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
}

fn one() -> f64 {
    1.0
}

fn is_one(x: &f64) -> bool {
    *x == 1.0
}

impl Default for RidgeRule {
    fn default() -> Self {
        RidgeRule {
            segments: None,
            size: None,
            ratio: 1.0,
            locked: false,
        }
    }
}

impl RidgeRule {
    /// The rule of a piece of a ridge with this rule, a ridge of the length
    /// `whole`, of which the piece is the stretch from `from` to `to`
    /// along it: the piece is divided as that stretch of the ridge was. A
    /// number of segments is shared out by length, and a segment length
    /// stays. Where the segments grow along the ridge, each by the same
    /// factor on the one before, their length is taken to grow evenly with
    /// the way along the ridge: the piece gets the segments that fall on
    /// it, which grow by that factor.
    pub fn of_piece(&self, whole: f64, from: f64, to: f64) -> RidgeRule {
        let share = |way: f64| {
            if whole > 0.0 {
                (way / whole).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let (from, to) = (share(from), share(to));
        let graded = self.ratio.is_finite() && self.ratio > 0.0 && self.ratio != 1.0;
        // The share of the ridge's segments on the piece, and how much
        // longer they are at its end than at its start.
        let (weight, over) = if graded {
            let at = |s: f64| 1.0 + (self.ratio - 1.0) * s;
            let over = at(to) / at(from);
            (over.ln() / self.ratio.ln(), over)
        } else {
            (to - from, 1.0)
        };
        // The segments of the ridge, where its rule tells them, and those
        // of the piece.
        let all = match (self.segments, self.size) {
            (Some(segments), _) => Some(f64::from(segments)),
            (None, Some(size)) => Some((whole / size).round().max(1.0)),
            (None, None) => None,
        };
        let segments = self
            .segments
            .map(|n| (f64::from(n) * weight).round().clamp(1.0, 1e9));
        let ratio = match (graded, all) {
            (false, _) => self.ratio,
            // By the factor from one segment to the next.
            (true, Some(all)) if all > 1.0 => {
                let on_piece = segments.unwrap_or(all * weight);
                self.ratio.powf((on_piece - 1.0).max(0.0) / (all - 1.0))
            }
            (true, _) => over,
        };
        RidgeRule {
            segments: segments.map(|n| n as u32),
            size: self.size.map(|size| match graded && weight > 0.0 {
                true => size * (to - from) / weight,
                false => size,
            }),
            ratio,
            locked: self.locked,
        }
    }

    /// The lengths of the first and the last segment of a ridge of the
    /// given length with this rule, if the rule sets a number of segments
    /// or a segment length; `None` for a ridge that follows the size of
    /// the model or of its part. A segment length that is set for the whole
    /// ridge is given as it is set, not as it comes out when the ridge is
    /// divided into a whole number of segments.
    pub fn end_sizes(&self, length: f64, closed: bool) -> Option<(f64, f64)> {
        if let (None, Some(size), true) = (self.segments, self.size, self.ratio == 1.0) {
            return Some((size, size));
        }
        let segments = match (self.segments, self.size) {
            (Some(segments), _) => segments,
            (None, Some(size)) => (length / size).round().clamp(1.0, 1e9) as u32,
            (None, None) => return None,
        };
        let least = if closed { MIN_CLOSED_SEGMENTS } else { 1 };
        let ends = fractions(segments.max(least), self.ratio);
        let last = ends.len() - 1;
        Some((
            length * (ends[1] - ends[0]),
            length * (ends[last] - ends[last - 1]),
        ))
    }

    /// The rule of a new ridge that meets ridges with segments of the
    /// lengths `start` and `end` at its two ends, where it meets any that
    /// set their division themselves: its segments are as long there. With
    /// one length, all its segments are that long; with two, they grow
    /// from the one to the other; with none, it follows the size of the
    /// model.
    pub fn between(start: Option<f64>, end: Option<f64>) -> RidgeRule {
        let sized = |size: f64, ratio: f64| RidgeRule {
            size: Some(size),
            ratio,
            ..RidgeRule::default()
        };
        match (start, end) {
            (None, None) => RidgeRule::default(),
            (Some(size), None) | (None, Some(size)) => sized(size, 1.0),
            (Some(start), Some(end)) if start == end => sized(start, 1.0),
            // Lengths that grow evenly from `start` to `end` have the mean
            // (end - start) / ln(end / start): the ridge then has as many
            // segments as fit. Written so that lengths that are nearly
            // the same lose no digits. The mean lies between the two
            // lengths; the logarithm of a system may be off in the last
            // digit and put it just outside, so it is kept between them.
            (Some(start), Some(end)) => {
                let more = (end - start) / start;
                let mean = start * more / more.ln_1p();
                sized(mean.clamp(start.min(end), start.max(end)), end / start)
            }
        }
    }
}

/// The grid points of one ridge.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RidgePoints {
    /// From the start of the ridge to its end, both included. A closed
    /// ridge repeats its first point at the end.
    pub points: Vec<Vec3>,
    /// For every grid point, the segment of the ridge it lies on: the
    /// index `k` of the segment from ridge point `k` to ridge point `k + 1`.
    /// A grid point on a ridge point is exactly at that point's position.
    pub segments: Vec<usize>,
    /// How the ridge was divided, so that a part of it can be divided again
    /// in the same way; `None` for a ridge whose grid points are its own
    /// points.
    pub division: Option<Division>,
}

/// How a ridge is divided into segments, after its rule and target size.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Division {
    /// The number of segments, if the rule sets one.
    pub segments: Option<u32>,
    /// The target length of a segment otherwise.
    pub size: f64,
    /// Length of the last segment divided by the length of the first.
    pub ratio: f64,
}

impl Division {
    /// The number of segments for a piece of the given length.
    fn count(&self, length: f64) -> u32 {
        self.segments
            .unwrap_or_else(|| (length / self.size).round().clamp(1.0, 1e9) as u32)
            .max(1)
    }
}

/// Fewest segments that keep a closed ridge from collapsing to a line.
pub(crate) const MIN_CLOSED_SEGMENTS: u32 = 3;

pub(crate) fn length(mesh: &TriMesh, line: &RidgeLine) -> f64 {
    line.points
        .windows(2)
        .map(|w| norm(sub(mesh.points[w[1] as usize], mesh.points[w[0] as usize])))
        .sum()
}

/// Place grid points on every ridge. Ridges without a segment count of
/// their own get segments of about `size`. The result has one entry per
/// ridge. The ridges must be valid for the mesh (`RidgeSet::check`).
pub fn distribute_points(
    mesh: &TriMesh,
    ridges: &RidgeSet,
    size: f64,
) -> Result<Vec<RidgePoints>, Error> {
    distribute_points_by(mesh, ridges, &vec![size; ridges.len()])
}

/// Like [`distribute_points_by`], for ridges some of which belong to a
/// surface that is kept as it is (`kept`, in the order of the ridges; empty
/// for none): the grid points of such a ridge are the points it has, so
/// that nothing on it changes.
pub fn distribute_points_keeping(
    mesh: &TriMesh,
    ridges: &RidgeSet,
    sizes: &[f64],
    kept: &[bool],
) -> Result<Vec<RidgePoints>, Error> {
    let mut all = distribute_points_by(mesh, ridges, sizes)?;
    for ((points, line), _) in all
        .iter_mut()
        .zip(ridges.lines())
        .zip(kept)
        .filter(|&(_, &kept)| kept)
    {
        let last = line.points.len().saturating_sub(2);
        *points = RidgePoints {
            points: line
                .points
                .iter()
                .map(|&i| mesh.points[i as usize])
                .collect(),
            segments: (0..line.points.len()).map(|k| k.min(last)).collect(),
            division: None,
        };
    }
    Ok(all)
}

/// Like [`distribute_points`], with a target segment length of its own for
/// every ridge, in the order of the ridges: for ridges of different parts.
pub fn distribute_points_by(
    mesh: &TriMesh,
    ridges: &RidgeSet,
    sizes: &[f64],
) -> Result<Vec<RidgePoints>, Error> {
    if sizes.len() != ridges.len() {
        return Err(Error::InvalidInput(format!(
            "{} for {}",
            crate::words::count(sizes.len(), "segment size"),
            crate::words::count(ridges.len(), "ridge")
        )));
    }
    if let Some(size) = sizes
        .iter()
        .find(|size| !(size.is_finite() && **size > 0.0))
    {
        return Err(Error::InvalidInput(format!(
            "the segment size must be positive, not {size}"
        )));
    }
    // Linked ridges are divided alike (crate::link).
    let rules = ridges.linked_rules(mesh, sizes);
    Ok((ridges.lines().iter().zip(&rules).zip(sizes))
        .map(|((line, rule), &size)| {
            let points: Vec<Vec3> = line
                .points
                .iter()
                .map(|&i| mesh.points[i as usize])
                .collect();
            let segments = rule.segments.unwrap_or_else(|| {
                let size = rule.size.unwrap_or(size);
                (length(mesh, line) / size).round().clamp(1.0, 1e9) as u32
            });
            let segments = if line.is_closed() {
                segments.max(MIN_CLOSED_SEGMENTS)
            } else {
                segments.max(1)
            };
            let placed = place(&points, &fractions(segments, rule.ratio));
            RidgePoints {
                points: placed.iter().map(|p| p.0).collect(),
                segments: placed.iter().map(|p| p.1).collect(),
                division: Some(Division {
                    segments: rule.segments,
                    size: rule.size.unwrap_or(size),
                    ratio: rule.ratio,
                }),
            }
        })
        .collect())
}

/// Positions of the grid points along a line, as fractions of its length
/// from 0 to 1, for `segments` segments whose lengths grow by a constant
/// factor so that the last is `ratio` times the first.
fn fractions(segments: u32, ratio: f64) -> Vec<f64> {
    let n = segments as usize;
    let growth = if n > 1 {
        ratio.powf(1.0 / (n - 1) as f64)
    } else {
        1.0
    };
    let mut ends = Vec::with_capacity(n + 1);
    let (mut end, mut step) = (0.0, 1.0);
    ends.push(0.0);
    for _ in 0..n {
        end += step;
        step *= growth;
        ends.push(end);
    }
    ends.iter().map(|e| e / end).collect()
}

/// A grid point this close to a ridge point, as a fraction of the ridge
/// segment it lies on, is put on the ridge point itself. Without this,
/// rounding would leave grid points a hair away from ridge points.
const SNAP: f64 = 1e-9;

/// Points on a polyline at the given fractions of its length, which must
/// increase from 0 to 1, each with the index of the segment it lies on.
fn place(line: &[Vec3], fractions: &[f64]) -> Vec<(Vec3, usize)> {
    let lengths: Vec<f64> = line.windows(2).map(|w| norm(sub(w[1], w[0]))).collect();
    let total: f64 = lengths.iter().sum();
    let last = fractions.len() - 1;
    let (mut piece, mut before) = (0, 0.0);
    fractions
        .iter()
        .enumerate()
        .map(|(i, fraction)| {
            // The ends are the ridge's own end points, free of rounding.
            if i == 0 {
                return (line[0], 0);
            }
            if i == last {
                return (line[line.len() - 1], lengths.len() - 1);
            }
            let target = fraction * total;
            while piece + 1 < lengths.len() && before + lengths[piece] < target {
                before += lengths[piece];
                piece += 1;
            }
            let t = if lengths[piece] > 0.0 {
                ((target - before) / lengths[piece]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (a, b) = (line[piece], line[piece + 1]);
            let point = if t <= SNAP {
                a
            } else if t >= 1.0 - SNAP {
                b
            } else {
                [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k]))
            };
            (point, piece)
        })
        .collect()
}

/// Grid points of a ridge through `line` (the positions of its points)
/// that start with points at the distances `start` from its start and
/// end with points at the distances `end` from its end, both measured
/// along the line and increasing. The part between is divided by
/// `division` as if it were a ridge of its own (theory: layers 6.2). The
/// distances must leave a part of positive length between them.
pub(crate) fn divide_between_ends(
    line: &[Vec3],
    division: &Division,
    start: &[f64],
    end: &[f64],
) -> RidgePoints {
    let total: f64 = line.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
    let from = start.last().copied().unwrap_or(0.0);
    let to = total - end.last().copied().unwrap_or(0.0);
    let middle = fractions(division.count(to - from), division.ratio);
    let mut targets = vec![0.0];
    targets.extend_from_slice(start);
    targets.extend(
        middle[1..middle.len() - 1]
            .iter()
            .map(|f| from + f * (to - from)),
    );
    // The point where the middle ends, unless it is the end of the ridge.
    if !end.is_empty() {
        targets.push(to);
    }
    targets.extend(end.iter().rev().skip(1).map(|d| total - d));
    targets.push(total);
    // The middle starts at the last of the points from the start, which
    // is in `targets` already, or at the start of the ridge.
    let placed = place_at(line, &targets);
    RidgePoints {
        points: placed.iter().map(|p| p.0).collect(),
        segments: placed.iter().map(|p| p.1).collect(),
        division: Some(*division),
    }
}

/// Points on a polyline at the given distances along it, which must
/// increase from 0 to its length, each with the index of the segment it
/// lies on. The first and the last are the ends of the line.
fn place_at(line: &[Vec3], targets: &[f64]) -> Vec<(Vec3, usize)> {
    let total: f64 = line.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
    let fractions: Vec<f64> = targets
        .iter()
        .map(|t| if total > 0.0 { t / total } else { 0.0 })
        .collect();
    place(line, &fractions)
}

/// Distance from a point to a segment.
fn distance_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = sub(b, a);
    let length2 = dot(ab, ab);
    let t = if length2 > 0.0 {
        (dot(sub(p, a), ab) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    norm(sub(p, [0, 1, 2].map(|k| a[k] + t * ab[k])))
}

/// Measurements of the grid points on the ridges.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PointsReport {
    /// Target segment size the points were made with.
    pub size: f64,
    /// Number of distinct grid points: ridges share the points at corners.
    pub points: usize,
    pub segments: usize,
    /// Largest distance of any ridge from its grid segments.
    pub max_deviation: f64,
    pub ridges: Vec<RidgePointsInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RidgePointsInfo {
    /// Number of the ridge.
    pub id: u32,
    pub segments: usize,
    /// Whether the ridge has a rule of its own.
    pub own_rule: bool,
    /// Shortest and longest distance between neighboring grid points.
    pub min_spacing: f64,
    pub max_spacing: f64,
    /// Largest distance of the ridge from the straight segments between its
    /// grid points: how much of the shape the points miss.
    pub deviation: f64,
}

/// Measure the grid points made by [`distribute_points`] for the same
/// mesh, ridges and size.
pub fn describe_points(
    mesh: &TriMesh,
    ridges: &RidgeSet,
    size: f64,
    points: &[RidgePoints],
) -> PointsReport {
    let infos: Vec<RidgePointsInfo> = ridges
        .lines()
        .iter()
        .zip(points)
        .map(|(line, grid)| {
            let spacings = grid.points.windows(2).map(|w| norm(sub(w[1], w[0])));
            RidgePointsInfo {
                id: line.id,
                segments: grid.points.len() - 1,
                own_rule: line.rule != RidgeRule::default(),
                min_spacing: spacings.clone().fold(f64::INFINITY, f64::min),
                max_spacing: spacings.fold(0.0, f64::max),
                deviation: deviation(mesh, line, &grid.points),
            }
        })
        .collect();
    let segments: usize = infos.iter().map(|r| r.segments).sum();
    // A ridge has one point more than segments unless it is a loop, and
    // ridges that meet share the point where they meet.
    let mut ends: Vec<u32> = Vec::new();
    let mut inner = segments;
    for line in ridges.lines() {
        ends.push(line.points[0]);
        if !line.is_closed() {
            ends.push(*line.points.last().unwrap());
            inner += 1;
        }
    }
    let shared = ends.len();
    ends.sort_unstable();
    ends.dedup();
    PointsReport {
        size,
        points: inner - shared + ends.len(),
        segments,
        max_deviation: infos.iter().map(|r| r.deviation).fold(0.0, f64::max),
        ridges: infos,
    }
}

/// Largest distance of a ridge from the segments between its grid points.
/// The distance is largest at a point of the ridge, so only those are
/// measured, each against its nearest grid segment.
fn deviation(mesh: &TriMesh, line: &RidgeLine, grid: &[Vec3]) -> f64 {
    let mut worst: f64 = 0.0;
    for &i in &line.points {
        let p = mesh.points[i as usize];
        let nearest = grid
            .windows(2)
            .map(|w| distance_to_segment(p, w[0], w[1]))
            .fold(f64::INFINITY, f64::min);
        worst = worst.max(nearest);
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::RidgeOptions;
    use crate::testutil::cube;

    #[test]
    fn equal_segments() {
        assert_eq!(fractions(4, 1.0), [0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(fractions(1, 3.0), [0.0, 1.0]);
    }

    #[test]
    fn growing_segments_reach_the_ratio() {
        let f = fractions(5, 4.0);
        let sizes: Vec<f64> = f.windows(2).map(|w| w[1] - w[0]).collect();
        assert!((sizes[4] / sizes[0] - 4.0).abs() < 1e-12);
        for pair in sizes.windows(2) {
            assert!((pair[1] / pair[0] - 4f64.powf(0.25)).abs() < 1e-12);
        }
        assert_eq!((f[0], f[5]), (0.0, 1.0));
    }

    #[test]
    fn points_follow_the_line_around_a_bend() {
        let line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 3.0, 0.0]];
        let placed = place(&line, &fractions(4, 1.0));
        assert_eq!(
            placed.iter().map(|p| p.1).collect::<Vec<_>>(),
            [0, 0, 1, 1, 1]
        );
        let points: Vec<Vec3> = placed.iter().map(|p| p.0).collect();
        assert_eq!(
            points,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 2.0, 0.0],
                [1.0, 3.0, 0.0]
            ]
        );
    }

    #[test]
    fn cube_edges_are_divided_by_the_target_size() {
        let mesh = cube();
        let mut ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let points = distribute_points(&mesh, &ridges, 0.25).unwrap();
        assert_eq!(points.len(), 12);
        for (line, grid) in ridges.lines().iter().zip(&points) {
            assert_eq!(grid.points.len(), 5);
            assert_eq!(grid.points[0], mesh.points[line.points[0] as usize]);
            assert_eq!(grid.points[4], mesh.points[line.points[1] as usize]);
        }
        let report = describe_points(&mesh, &ridges, 0.25, &points);
        assert_eq!(report.segments, 48);
        assert_eq!(report.points, 8 + 12 * 3);
        assert_eq!(report.max_deviation, 0.0);
        assert_eq!(report.ridges[0].min_spacing, 0.25);
        assert_eq!(report.ridges[0].max_spacing, 0.25);

        // A ridge's own rule replaces the target size.
        ridges.set_rule(
            2,
            RidgeRule {
                segments: Some(7),
                size: None,
                ratio: 2.0,
                locked: false,
            },
        );
        let points = distribute_points(&mesh, &ridges, 0.25).unwrap();
        let report = describe_points(&mesh, &ridges, 0.25, &points);
        assert_eq!(report.segments, 44 + 7);
        let own = &report.ridges[2];
        assert!(own.own_rule && !report.ridges[1].own_rule);
        assert!((own.max_spacing / own.min_spacing - 2.0).abs() < 1e-9);
    }

    // The rule of a new ridge between two segment lengths: their mean,
    // also where they differ in the last digit only.
    #[test]
    fn a_rule_between_two_lengths_has_their_mean() {
        let rule = RidgeRule::between(Some(0.125), Some(0.5));
        assert!((rule.size.unwrap() - 0.375 / 4f64.ln()).abs() < 1e-15);
        assert_eq!(rule.ratio, 4.0);
        let (a, b) = (0.00125, 0.0012499999999999998);
        let rule = RidgeRule::between(Some(a), Some(b));
        let size = rule.size.unwrap();
        assert!(b <= size && size <= a, "{size}");
    }

    #[test]
    fn a_ridge_can_have_a_size_of_its_own() {
        let mesh = cube();
        let mut ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let sized = |size, segments| RidgeRule {
            segments,
            size: Some(size),
            ..RidgeRule::default()
        };
        ridges.set_rule(0, sized(0.3, None));
        ridges.set_rule(1, sized(0.3, Some(9))); // a count wins over a size
        let points = distribute_points(&mesh, &ridges, 0.5).unwrap();
        // Length 1 at size 0.3 gives 3 segments of 0.333: the nearest fit.
        assert_eq!(points[0].points.len() - 1, 3);
        assert_eq!(points[1].points.len() - 1, 9);
        assert_eq!(points[2].points.len() - 1, 2);
    }

    #[test]
    fn a_loop_counts_each_point_once() {
        let mesh = cube();
        let mut ridges = RidgeSet::default();
        ridges.add(&mesh, &[0, 1, 3, 2, 0]);
        let points = distribute_points(&mesh, &ridges, 0.5).unwrap();
        let report = describe_points(&mesh, &ridges, 0.5, &points);
        assert_eq!((report.segments, report.points), (8, 8));
        // A loop keeps at least three segments however large the size.
        let points = distribute_points(&mesh, &ridges, 100.0).unwrap();
        assert_eq!(points[0].points.len(), 4);
    }

    #[test]
    fn rules_are_stored_only_when_set() {
        let rule = RidgeRule {
            segments: Some(3),
            size: None,
            ratio: 1.0,
            locked: false,
        };
        assert_eq!(serde_json::to_string(&rule).unwrap(), r#"{"segments":3}"#);
        assert_eq!(
            serde_json::from_str::<RidgeRule>("{}").unwrap(),
            RidgeRule::default()
        );
    }

    #[test]
    fn bad_sizes_are_rejected() {
        let mesh = cube();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        for size in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(distribute_points(&mesh, &ridges, size).is_err());
        }
    }

    #[test]
    fn coarse_points_on_a_bend_report_their_deviation() {
        // A right-angled ridge of two unit edges, cut by one segment.
        let mesh = TriMesh {
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        let mut ridges = RidgeSet::default();
        ridges.add(&mesh, &[0, 1, 2]);
        let grid = [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        assert!((deviation(&mesh, &ridges.lines()[0], &grid) - 0.5f64.sqrt()).abs() < 1e-12);
    }
}
