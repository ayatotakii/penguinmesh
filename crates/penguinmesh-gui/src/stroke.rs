//! The line being drawn with the draw tool, before it becomes a ridge.

/// A path of mesh points built click by click.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Stroke {
    points: Vec<u32>,
    /// Length of `points` after each click, so the last click can be taken back.
    clicks: Vec<usize>,
}

impl Stroke {
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// All points of the path so far, in order.
    pub fn points(&self) -> &[u32] {
        &self.points
    }

    /// The point the next section starts from.
    pub fn last(&self) -> Option<u32> {
        self.points.last().copied()
    }

    /// The clicked points: the start and the end of every section.
    pub fn clicked(&self) -> impl Iterator<Item = u32> + '_ {
        // A line started with an edge ends its first click at its second point.
        let first = self.clicks.first().filter(|&&end| end > 1);
        self.points
            .first()
            .copied()
            .into_iter()
            .chain(first.map(|&end| self.points[end - 1]))
            .chain(self.clicks.iter().skip(1).map(|&end| self.points[end - 1]))
    }

    /// Start the line with a path, as one click: a point or an edge.
    pub fn start_path(&mut self, path: &[u32]) {
        self.points = path.to_vec();
        self.clicks = if path.is_empty() {
            Vec::new()
        } else {
            vec![path.len()]
        };
    }

    /// Add what a click adds: start the line, or add a section to it.
    pub fn add(&mut self, path: &[u32]) {
        if self.is_empty() {
            self.start_path(path);
        } else {
            self.extend(path);
        }
    }

    /// Add a section: a path that starts at the current last point.
    pub fn extend(&mut self, path: &[u32]) {
        debug_assert_eq!(path.first().copied(), self.last());
        if path.len() > 1 {
            self.points.extend_from_slice(&path[1..]);
            self.clicks.push(self.points.len());
        }
    }

    /// Take back the last click. Taking back the first one empties the line.
    pub fn step_back(&mut self) {
        self.clicks.pop();
        self.points
            .truncate(self.clicks.last().copied().unwrap_or(0));
    }

    pub fn clear(&mut self) {
        *self = Stroke::default();
    }
}

/// What the draw tool points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointOrEdge {
    /// A mesh point.
    Point(u32),
    /// A mesh edge, with the end nearer to the pointer first.
    Edge { near: u32, far: u32 },
}

impl PointOrEdge {
    /// The mesh points to mark: the point, or both ends of the edge.
    pub fn points(self) -> impl Iterator<Item = u32> {
        let (a, b) = match self {
            PointOrEdge::Point(p) => (p, None),
            PointOrEdge::Edge { near, far } => (near, Some(far)),
        };
        std::iter::once(a).chain(b)
    }
}

/// What a click on `target` adds to the line `line`, as a path that starts
/// at the end of the line, or that starts the line when it is empty.
/// `route(to)` gives the path from the end of the line to `to` with what it
/// costs, or `None` when `to` cannot be reached. `None` when the target
/// cannot be reached.
///
/// - A point adds the path from the end of the line to it; it starts an
///   empty line.
/// - An edge adds the path from the end of the line to the end of the edge
///   that costs less to reach, then the edge itself, so that the line goes
///   through the edge. On a tie the end nearer to the pointer is taken.
///   When the line already ends at one end of the edge, that is just the
///   edge; when its last section is this very edge, nothing (the second
///   click of a double click must not take the line back along it).
///   An edge starts an empty line from its end nearer to the pointer.
pub fn addition(
    line: &[u32],
    target: PointOrEdge,
    mut route: impl FnMut(u32) -> Option<(Vec<u32>, f64)>,
) -> Option<Vec<u32>> {
    let Some(&end) = line.last() else {
        return Some(match target {
            PointOrEdge::Point(point) => vec![point],
            PointOrEdge::Edge { near, far } => vec![near, far],
        });
    };
    match target {
        PointOrEdge::Point(point) if point == end => Some(vec![end]),
        PointOrEdge::Point(point) => route(point).map(|(path, _)| path),
        PointOrEdge::Edge { near, far } => {
            let same_edge = |a: u32, b: u32| (a.min(b), a.max(b)) == (near.min(far), near.max(far));
            if let [.., before, last] = *line
                && same_edge(before, last)
            {
                return Some(vec![end]);
            }
            let (Some((to_near, near_cost)), Some((to_far, far_cost))) = (route(near), route(far))
            else {
                return None; // the ends of an edge are reached both or neither
            };
            let (mut path, other) = if near_cost <= far_cost {
                (to_near, far)
            } else {
                (to_far, near)
            };
            // Only on a degenerate mesh, where the edge has no length, can
            // the path to one end pass the other: then cut it there.
            if let Some(i) = path.iter().position(|&p| p == other) {
                let reached = *path.last().unwrap();
                path.truncate(i + 1);
                path.push(reached);
            } else {
                path.push(other);
            }
            Some(path)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_are_added_and_taken_back() {
        let mut stroke = Stroke::default();
        stroke.add(&[3]);
        stroke.extend(&[3, 4, 5]);
        stroke.extend(&[5]); // clicking the last point again adds nothing
        stroke.extend(&[5, 9]);
        assert_eq!(stroke.points(), [3, 4, 5, 9]);
        assert_eq!(stroke.clicked().collect::<Vec<_>>(), [3, 5, 9]);

        stroke.step_back();
        assert_eq!(stroke.points(), [3, 4, 5]);
        stroke.step_back();
        assert_eq!(stroke.points(), [3]);
        assert_eq!(stroke.last(), Some(3));
        stroke.step_back();
        assert!(stroke.is_empty());
        stroke.step_back();
        assert!(stroke.is_empty());
    }

    use penguinmesh_core::TriMesh;
    use penguinmesh_core::ridge::{EdgeNet, PathCost, PathSearch};

    /// 3 x 3 grid of points in the plane, 8 triangles. Point index is `x + 3y`;
    /// the diagonals run from `i` to `i + 4`.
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

    /// What a click on `target` adds to `line` on the grid, by shortest paths.
    fn click(line: &[u32], target: PointOrEdge) -> Option<Vec<u32>> {
        let mesh = grid();
        let net = EdgeNet::new(&mesh);
        let mut search = line
            .last()
            .map(|&end| PathSearch::new(&mesh, end, PathCost::Shortest));
        addition(line, target, |to| {
            let search = search.as_mut().unwrap();
            let path = search.path_to(&net, &mesh, to)?;
            Some((path, search.cost_to(&net, &mesh, to)?))
        })
    }

    #[test]
    fn a_click_on_a_point_adds_the_path_to_it() {
        assert_eq!(click(&[], PointOrEdge::Point(4)), Some(vec![4]));
        assert_eq!(click(&[0], PointOrEdge::Point(8)), Some(vec![0, 4, 8]));
        assert_eq!(click(&[0, 4], PointOrEdge::Point(4)), Some(vec![4]));
    }

    #[test]
    fn a_click_on_an_edge_adds_the_way_to_it_and_the_edge() {
        let edge = |near, far| PointOrEdge::Edge { near, far };
        // An empty line starts with the edge, from the end nearer the pointer.
        assert_eq!(click(&[], edge(5, 4)), Some(vec![5, 4]));
        // From 0, point 4 is reached first (one diagonal), then the edge
        // to 5: whichever end of the edge the pointer is nearer to.
        assert_eq!(click(&[0], edge(4, 5)), Some(vec![0, 4, 5]));
        assert_eq!(click(&[0], edge(5, 4)), Some(vec![0, 4, 5]));
        // From an end of the edge, the click adds the edge alone.
        assert_eq!(click(&[3, 4], edge(5, 4)), Some(vec![4, 5]));
        assert_eq!(click(&[3, 4], edge(4, 5)), Some(vec![4, 5]));
        // Clicking the edge the line has just gone along adds nothing, as
        // the second click of a double click does.
        assert_eq!(click(&[3, 4, 5], edge(5, 4)), Some(vec![5]));
        assert_eq!(click(&[3, 4, 5], edge(4, 5)), Some(vec![5]));
    }

    #[test]
    fn an_edge_reached_at_equal_cost_from_both_ends_is_entered_near_the_pointer() {
        let route = |to: u32| Some((vec![9, to], 1.0));
        let edge = |near, far| PointOrEdge::Edge { near, far };
        assert_eq!(addition(&[9], edge(2, 3), route), Some(vec![9, 2, 3]));
        assert_eq!(addition(&[9], edge(3, 2), route), Some(vec![9, 3, 2]));
    }

    #[test]
    fn nothing_is_added_when_the_target_cannot_be_reached() {
        let route = |_: u32| None;
        assert_eq!(addition(&[0], PointOrEdge::Point(5), route), None);
        let edge = PointOrEdge::Edge { near: 4, far: 5 };
        assert_eq!(addition(&[0], edge, route), None);
    }

    #[test]
    fn a_line_started_with_an_edge_is_taken_back_in_one_step() {
        let mut stroke = Stroke::default();
        stroke.add(&[5, 4]);
        assert_eq!(stroke.points(), [5, 4]);
        assert_eq!(stroke.clicked().collect::<Vec<_>>(), [5, 4]);
        stroke.add(&[4, 3]);
        assert_eq!(stroke.clicked().collect::<Vec<_>>(), [5, 4, 3]);
        stroke.step_back();
        assert_eq!(stroke.points(), [5, 4]);
        stroke.step_back();
        assert!(stroke.is_empty());
        assert_eq!(stroke.clicked().count(), 0);
    }
}
