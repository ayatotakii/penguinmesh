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
        self.clicks.iter().map(|&end| self.points[end - 1])
    }

    /// Start the line at a point.
    pub fn start(&mut self, point: u32) {
        self.points = vec![point];
        self.clicks = vec![1];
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_are_added_and_taken_back() {
        let mut stroke = Stroke::default();
        stroke.start(3);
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
}
