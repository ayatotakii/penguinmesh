//! Links between ridges: ridges that are divided into grid segments alike.
//!
//! The ridges of a link have one rule ([`RidgeRule`]): what is set for one
//! of them is set for all. A link keeps either their number of segments
//! the same, or the length of their segments, so that ridges of
//! different lengths have different numbers. Where the segments grow
//! along the ridges, they grow the same way along all of them: a ridge
//! that runs the other way grows by the inverse ratio.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::exact::Expansion;
use crate::ridge::{RidgeLine, RidgeSet};
use crate::spacing::{MIN_CLOSED_SEGMENTS, RidgeRule, length};
use crate::{Error, TriMesh};

/// What the ridges of a link have the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LinkSame {
    /// The number of segments.
    Segments,
    /// The length of a segment: each ridge has the number of segments that
    /// comes closest to it.
    Size,
}

impl LinkSame {
    pub const ALL: [LinkSame; 2] = [LinkSame::Segments, LinkSame::Size];

    /// The word for it on the command line and in logs.
    pub fn word(self) -> &'static str {
        match self {
            LinkSame::Segments => "segments",
            LinkSame::Size => "size",
        }
    }
}

impl std::fmt::Display for LinkSame {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.pad(self.word())
    }
}

impl std::str::FromStr for LinkSame {
    type Err = Error;

    fn from_str(word: &str) -> Result<Self, Error> {
        LinkSame::ALL
            .into_iter()
            .find(|same| same.word() == word)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "'{word}' is not what linked ridges have the same (segments or size)"
                ))
            })
    }
}

/// The link a ridge is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RidgeLink {
    /// Number of the link: the ridges with the same number are linked.
    pub id: u32,
    /// What they have the same.
    pub same: LinkSame,
    /// Whether the ridge runs the other way from the ridges of the link
    /// that do not: its segments grow by the inverse ratio of theirs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reversed: bool,
}

impl RidgeSet {
    /// The ridges (by place) in the link of `ridge`, itself among them, in
    /// their order; only itself if it is in no link.
    pub fn linked(&self, ridge: usize) -> Vec<usize> {
        let Some(link) = self.lines()[ridge].link else {
            return vec![ridge];
        };
        (self.lines().iter().enumerate())
            .filter(|(_, line)| line.link.is_some_and(|other| other.id == link.id))
            .map(|(at, _)| at)
            .collect()
    }

    /// The ridges (by place) of every link, in their order, by the number
    /// of the link.
    pub fn links(&self) -> BTreeMap<u32, Vec<usize>> {
        let mut links: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (at, line) in self.lines().iter().enumerate() {
            if let Some(link) = line.link {
                links.entry(link.id).or_default().push(at);
            }
        }
        links
    }

    /// Link ridges (by place): from now on they are divided alike. The
    /// links they are in become one with the link of the first of them, or
    /// with a new one if it is in none: ridges that were linked stay
    /// linked, and only unlinking takes a ridge out. The whole link then
    /// has `same` the same, and the rule of the first ridge.
    ///
    /// A ridge given that joins runs the same way as the first if the
    /// lines from start to end of the two make an acute angle or a right
    /// one, and the other way if they make an obtuse one; a closed ridge,
    /// or a ridge that joins a closed one, runs the same way. The other
    /// ridges of its link keep the way they run with respect to it, and a
    /// ridge of the link of the first keeps the way it runs. A locked ridge
    /// whose rule would change is refused: only the first and the ridges
    /// of its link keep theirs. Returns the number of the link.
    pub fn link(&mut self, mesh: &TriMesh, ridges: &[usize], same: LinkSame) -> Result<u32, Error> {
        let mut given: Vec<usize> = Vec::with_capacity(ridges.len());
        for &ridge in ridges {
            if !given.contains(&ridge) {
                given.push(ridge);
            }
        }
        let Some((&first, others)) = given.split_first() else {
            return Err(Error::InvalidInput(
                "a link needs two ridges or more".into(),
            ));
        };
        if others.is_empty() {
            return Err(Error::InvalidInput(
                "a link needs two ridges or more".into(),
            ));
        }
        let lines = self.lines();
        let lead = &lines[first];
        let lead_reversed = lead.link.is_some_and(|link| link.reversed);
        let id = match lead.link {
            Some(link) => link.id,
            None => self.next_link_id(),
        };
        // The ridges that join, and whether each runs the other way. A link
        // that joins is turned as a whole, by the first of its ridges given:
        // whether its ridges run the other way from now on.
        let mut joining: Vec<(usize, bool)> = Vec::new();
        let mut turned: Vec<(u32, bool)> = Vec::new();
        for &r in others {
            let line = &lines[r];
            let reversed = lead_reversed != runs_against(mesh, lead, line);
            match line.link {
                Some(link) if link.id == id => {}
                Some(link) => {
                    if !turned.iter().any(|&(other, _)| other == link.id) {
                        turned.push((link.id, reversed != link.reversed));
                    }
                }
                None => joining.push((r, reversed)),
            }
        }
        for (r, line) in lines.iter().enumerate() {
            if let Some(link) = line.link
                && let Some(&(_, turn)) = turned.iter().find(|&&(other, _)| other == link.id)
            {
                joining.push((r, link.reversed != turn));
            }
        }
        if let Some(&(locked, _)) = joining.iter().find(|&&(r, _)| lines[r].rule.locked) {
            return Err(Error::InvalidInput(format!(
                "ridge {} is locked; unlock it to link it",
                lines[locked].id
            )));
        }
        let lines = self.lines_mut();
        lines[first].link = Some(RidgeLink {
            id,
            same,
            reversed: lead_reversed,
        });
        for (r, reversed) in joining {
            lines[r].link = Some(RidgeLink { id, same, reversed });
        }
        for line in lines.iter_mut() {
            if let Some(link) = &mut line.link
                && link.id == id
            {
                link.same = same;
            }
        }
        self.share_rule(first);
        Ok(id)
    }

    /// Take ridges (by place) out of their links. A link left with one
    /// ridge is no link any more. The rules of the ridges stay as they are.
    pub fn unlink(&mut self, ridges: &[usize]) {
        let lines = self.lines_mut();
        for &ridge in ridges {
            lines[ridge].link = None;
        }
        self.tidy_links();
    }

    /// Let ridges (by place) grow the other way: the length of the last
    /// segment divided by the first becomes its inverse. A linked ridge
    /// runs the other way in its link from now on, so that the ridges
    /// linked to it stay as they are. Locked ridges stay as they are.
    pub fn reverse_growth(&mut self, ridges: &[usize]) {
        let lines = self.lines_mut();
        for &ridge in ridges {
            let line = &mut lines[ridge];
            if line.rule.locked {
                continue;
            }
            line.rule.ratio = 1.0 / line.rule.ratio;
            if let Some(link) = &mut line.link {
                link.reversed = !link.reversed;
            }
        }
    }

    /// Change the rules of ridges (by place), and with them those of the
    /// ridges linked to them. Locked ridges stay as they are. Of the ridges
    /// of one link, the first given is changed and the others follow it.
    /// In a link of the same size, a number of segments set for a ridge
    /// sets the size of the link: the length of the ridge divided by it.
    pub fn change_rules(
        &mut self,
        mesh: &TriMesh,
        ridges: &[usize],
        change: impl Fn(&mut RidgeRule),
    ) {
        let mut done: Vec<u32> = Vec::new();
        for &ridge in ridges {
            let line = &self.lines()[ridge];
            if line.rule.locked {
                continue;
            }
            if let Some(link) = line.link {
                if done.contains(&link.id) {
                    continue;
                }
                done.push(link.id);
            }
            let mut rule = line.rule;
            change(&mut rule);
            if let (Some(segments), Some(LinkSame::Size)) =
                (rule.segments, line.link.map(|link| link.same))
            {
                rule.segments = None;
                rule.size = Some(length(mesh, line) / f64::from(segments.max(1)));
            }
            self.set_rule(ridge, rule);
        }
    }

    /// Give the ridges linked to `ridge` its rule, each growing the way it
    /// runs.
    pub(crate) fn share_rule(&mut self, ridge: usize) {
        let Some(link) = self.lines()[ridge].link else {
            return;
        };
        let rule = self.lines()[ridge].rule;
        for line in self.lines_mut() {
            if let Some(other) = line.link
                && other.id == link.id
            {
                line.rule = RidgeRule {
                    ratio: match other.reversed == link.reversed {
                        true => rule.ratio,
                        false => 1.0 / rule.ratio,
                    },
                    ..rule
                };
            }
        }
    }

    /// Take the ridges out of links of only one ridge.
    pub(crate) fn tidy_links(&mut self) {
        let alone: Vec<u32> = (self.links().into_iter())
            .filter(|(_, ridges)| ridges.len() < 2)
            .map(|(id, _)| id)
            .collect();
        if alone.is_empty() {
            return;
        }
        for line in self.lines_mut() {
            if line.link.is_some_and(|link| alone.contains(&link.id)) {
                line.link = None;
            }
        }
    }

    /// A number no link has: one more than the largest in use.
    fn next_link_id(&self) -> u32 {
        (self.lines().iter())
            .filter_map(|line| line.link.map(|link| link.id + 1))
            .max()
            .unwrap_or(0)
    }

    /// How each ridge is divided, after the link it is in. `sizes` is the
    /// target segment length of each ridge without one of its own, in the
    /// order of the ridges.
    ///
    /// A ridge in no link is divided as its rule tells. The ridges of a
    /// link have the rule of the first of them, each with its own growth.
    /// - Of the same number of segments: the number the rule sets, or
    ///   else the mean of the numbers the ridges would have each, its
    ///   length divided by its segment length, rounded. A closed ridge
    ///   among them has at least three segments, and so all.
    /// - Of the same size: the segment length the rule sets, or else the
    ///   least of their target lengths, so that none is divided more
    ///   coarsely than its own. A number of segments that the rule sets
    ///   is given to all.
    pub fn linked_rules(&self, mesh: &TriMesh, sizes: &[f64]) -> Vec<RidgeRule> {
        let lines = self.lines();
        let mut rules: Vec<RidgeRule> = lines.iter().map(|line| line.rule).collect();
        for ridges in self.links().into_values() {
            let lead = &lines[ridges[0]];
            let (Some(link), rule) = (lead.link, lead.rule) else {
                continue;
            };
            let (segments, size) = match (link.same, rule.segments, rule.size) {
                (_, Some(segments), _) => (Some(segments), None),
                (LinkSame::Segments, None, size) => {
                    let each = ridges
                        .iter()
                        .map(|&r| length(mesh, &lines[r]) / size.unwrap_or(sizes[r]));
                    let mean = each.sum::<f64>() / ridges.len() as f64;
                    let least = match ridges.iter().any(|&r| lines[r].is_closed()) {
                        true => MIN_CLOSED_SEGMENTS,
                        false => 1,
                    };
                    let segments = (mean.round().clamp(1.0, 1e9) as u32).max(least);
                    (Some(segments), None)
                }
                (LinkSame::Size, None, Some(size)) => (None, Some(size)),
                (LinkSame::Size, None, None) => {
                    let least = ridges
                        .iter()
                        .map(|&r| sizes[r])
                        .fold(f64::INFINITY, f64::min);
                    (None, Some(least))
                }
            };
            for &r in &ridges {
                rules[r] = RidgeRule {
                    segments,
                    size,
                    ratio: lines[r].rule.ratio,
                    locked: lines[r].rule.locked,
                };
            }
        }
        rules
    }
}

/// Whether ridge `b` runs the other way from ridge `a`: the lines from
/// start to end of the two make an obtuse angle, as an exact sign. Never
/// for a closed ridge, which has no such line.
fn runs_against(mesh: &TriMesh, a: &RidgeLine, b: &RidgeLine) -> bool {
    if a.is_closed() || b.is_closed() {
        return false;
    }
    let ends = |line: &RidgeLine| {
        let p = |v: u32| mesh.points[v as usize];
        (p(line.points[0]), p(line.points[line.points.len() - 1]))
    };
    let ((a0, a1), (b0, b1)) = (ends(a), ends(b));
    let dot = (0..3).fold(Expansion::default(), |sum, k| {
        sum.add(&Expansion::difference(a1[k], a0[k]).multiply(&Expansion::difference(b1[k], b0[k])))
    });
    dot.sign() == Ordering::Less
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::box_surface;
    use crate::ridge::RidgeOptions;
    use crate::spacing::distribute_points_by;

    /// A box 1 long in x, 2 in y and 4 in z, with a ridge along each edge.
    /// Point index is x + 2y + 4z.
    fn long_box() -> (TriMesh, RidgeSet) {
        let mesh = box_surface([0.0; 3], [1.0, 2.0, 4.0]).unwrap();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        (mesh, ridges)
    }

    /// The place of the ridge from point `a` to point `b`, either way.
    fn between(ridges: &RidgeSet, a: u32, b: u32) -> usize {
        (ridges.lines().iter())
            .position(|line| {
                let ends = (line.points[0], line.points[line.points.len() - 1]);
                ends == (a, b) || ends == (b, a)
            })
            .expect("a ridge there")
    }

    /// The ridge from `a` to `b` made to run that way.
    fn running(ridges: RidgeSet, a: u32, b: u32) -> RidgeSet {
        let at = between(&ridges, a, b);
        let mut lines = ridges.into_lines();
        if lines[at].points[0] != a {
            lines[at].points.reverse();
        }
        RidgeSet::from_lines(lines)
    }

    fn counts(mesh: &TriMesh, ridges: &RidgeSet, sizes: &[f64]) -> Vec<usize> {
        let grid = distribute_points_by(mesh, ridges, sizes).unwrap();
        grid.iter().map(|ridge| ridge.points.len() - 1).collect()
    }

    #[test]
    fn linked_ridges_have_as_many_segments_as_they_would_have_on_average() {
        let (mesh, mut ridges) = long_box();
        let (x, y, z) = (
            between(&ridges, 0, 1),
            between(&ridges, 0, 2),
            between(&ridges, 0, 4),
        );
        let sizes = vec![0.5; ridges.len()];
        let before = counts(&mesh, &ridges, &sizes);
        assert_eq!([before[x], before[y], before[z]], [2, 4, 8]);
        let id = ridges.link(&mesh, &[x, y, z], LinkSame::Segments).unwrap();
        let mut all = vec![x, y, z];
        all.sort_unstable();
        assert_eq!(ridges.linked(y), all);
        // (2 + 4 + 8) / 3 = 4.67.
        let now = counts(&mesh, &ridges, &sizes);
        assert_eq!([now[x], now[y], now[z]], [5, 5, 5]);
        // The others keep theirs.
        let other = between(&ridges, 1, 3);
        assert_eq!(now[other], before[other]);
        // A number set for one is set for all.
        ridges.change_rules(&mesh, &[y], |rule| rule.segments = Some(7));
        let now = counts(&mesh, &ridges, &sizes);
        assert_eq!([now[x], now[y], now[z]], [7, 7, 7]);
        // A ridge taken out keeps its rule; the two left stay linked.
        ridges.unlink(&[z]);
        assert_eq!(ridges.lines()[z].link, None);
        assert_eq!(ridges.lines()[z].rule.segments, Some(7));
        assert_eq!(ridges.lines()[x].link.map(|link| link.id), Some(id));
        // A link of one ridge is none.
        ridges.unlink(&[x]);
        assert!(ridges.links().is_empty());
    }

    #[test]
    fn ridges_linked_by_size_have_the_same_segment_length() {
        let (mesh, mut ridges) = long_box();
        let (x, z) = (between(&ridges, 0, 1), between(&ridges, 0, 4));
        let mut sizes = vec![0.5; ridges.len()];
        sizes[z] = 0.25;
        ridges.link(&mesh, &[x, z], LinkSame::Size).unwrap();
        // The least of their target lengths.
        let now = counts(&mesh, &ridges, &sizes);
        assert_eq!([now[x], now[z]], [4, 16]);
        // A number of segments set for one gives the size of the link.
        ridges.change_rules(&mesh, &[x], |rule| rule.segments = Some(2));
        assert_eq!(ridges.lines()[z].rule.size, Some(0.5));
        let now = counts(&mesh, &ridges, &sizes);
        assert_eq!([now[x], now[z]], [2, 8]);
    }

    #[test]
    fn linked_ridges_that_run_the_other_way_grow_the_other_way() {
        let (mesh, ridges) = long_box();
        // Two edges along x, one from x = 0 to 1 and one from 1 to 0.
        let mut ridges = running(running(ridges, 0, 1), 3, 2);
        let (a, b) = (between(&ridges, 0, 1), between(&ridges, 2, 3));
        ridges.link(&mesh, &[a, b], LinkSame::Segments).unwrap();
        assert!(!ridges.lines()[a].link.unwrap().reversed);
        assert!(ridges.lines()[b].link.unwrap().reversed);
        ridges.change_rules(&mesh, &[a], |rule| {
            rule.segments = Some(4);
            rule.ratio = 2.0;
        });
        assert_eq!(ridges.lines()[b].rule.ratio, 0.5);
        // The segments are short at x = 0 on both.
        let grid = distribute_points_by(&mesh, &ridges, &vec![0.5; ridges.len()]).unwrap();
        for ridge in [a, b] {
            let mut xs: Vec<f64> = grid[ridge].points.iter().map(|p| p[0]).collect();
            xs.sort_by(f64::total_cmp);
            assert!(xs[1] - xs[0] < xs[4] - xs[3], "{xs:?}");
        }
        // Reversed alone, b runs the same way as a.
        ridges.reverse_growth(&[b]);
        assert_eq!(ridges.lines()[b].rule.ratio, 2.0);
        assert_eq!(ridges.lines()[a].rule.ratio, 2.0);
        assert!(!ridges.lines()[b].link.unwrap().reversed);
        ridges.change_rules(&mesh, &[a], |rule| rule.ratio = 3.0);
        assert_eq!(ridges.lines()[b].rule.ratio, 3.0);
        // Growing the other way, the whole link does.
        ridges.change_rules(&mesh, &[b], |rule| rule.ratio = 1.0 / rule.ratio);
        assert_eq!(ridges.lines()[a].rule.ratio, 1.0 / 3.0);
        // Both reversed, the whole link grows the other way.
        ridges.reverse_growth(&[a, b]);
        assert_eq!(ridges.lines()[a].rule.ratio, 3.0);
        assert_eq!(ridges.lines()[b].rule.ratio, 3.0);
        // A ridge in no link grows the other way alone.
        let other = between(&ridges, 0, 2);
        ridges.change_rules(&mesh, &[other], |rule| rule.ratio = 2.0);
        ridges.reverse_growth(&[other]);
        assert_eq!(ridges.lines()[other].rule.ratio, 0.5);
        assert_eq!(ridges.lines()[a].rule.ratio, 3.0);
    }

    #[test]
    fn a_locked_ridge_is_linked_only_as_the_first() {
        let (mesh, mut ridges) = long_box();
        let (x, y) = (between(&ridges, 0, 1), between(&ridges, 0, 2));
        let locked = RidgeRule {
            segments: Some(6),
            locked: true,
            ..RidgeRule::default()
        };
        ridges.set_rule(y, locked);
        assert!(ridges.link(&mesh, &[x, y], LinkSame::Segments).is_err());
        assert!(ridges.links().is_empty());
        ridges.link(&mesh, &[y, x], LinkSame::Segments).unwrap();
        assert_eq!(ridges.lines()[x].rule, locked);
        assert!(ridges.link(&mesh, &[x], LinkSame::Segments).is_err());
    }

    #[test]
    fn linking_ridges_of_two_links_makes_one_link_of_all_their_ridges() {
        let (mesh, ridges) = long_box();
        // Four edges along x: a and c from x = 0 to 1, b and d from 1 to 0.
        let ridges = running(running(ridges, 0, 1), 3, 2);
        let mut ridges = running(running(ridges, 4, 5), 7, 6);
        let (a, b) = (between(&ridges, 0, 1), between(&ridges, 2, 3));
        let (c, d) = (between(&ridges, 4, 5), between(&ridges, 6, 7));
        ridges.link(&mesh, &[a, b], LinkSame::Segments).unwrap();
        ridges.link(&mesh, &[c, d], LinkSame::Size).unwrap();
        // d is made to run the same way as c, against the guess.
        ridges.reverse_growth(&[d]);
        ridges.link(&mesh, &[a, c], LinkSame::Segments).unwrap();
        assert_eq!(
            ridges.links().into_values().collect::<Vec<_>>(),
            [vec![a, b, c, d]]
        );
        let link = |r: usize| ridges.lines()[r].link.unwrap();
        assert!(
            ridges
                .lines()
                .iter()
                .filter_map(|l| l.link)
                .all(|l| l.same == LinkSame::Segments)
        );
        // b runs the other way, as guessed; c the same way as a, and d as c.
        assert_eq!(
            [a, b, c, d].map(|r| link(r).reversed),
            [false, true, false, false]
        );
        ridges.change_rules(&mesh, &[a], |rule| rule.ratio = 2.0);
        assert_eq!(
            [a, b, c, d].map(|r| ridges.lines()[r].rule.ratio),
            [2.0, 0.5, 2.0, 2.0]
        );
        // A locked ridge of a link that would join is refused.
        let (e, f) = (between(&ridges, 0, 2), between(&ridges, 1, 3));
        ridges.link(&mesh, &[e, f], LinkSame::Segments).unwrap();
        ridges.change_rules(&mesh, &[e], |rule| rule.locked = true);
        assert!(ridges.lines()[f].rule.locked);
        assert!(ridges.link(&mesh, &[a, e], LinkSame::Segments).is_err());
        // As the first, its link takes in the other.
        ridges.link(&mesh, &[e, a], LinkSame::Segments).unwrap();
        assert_eq!(ridges.links().len(), 1);
        assert!(ridges.lines()[d].rule.locked);
    }

    #[test]
    fn a_ridge_left_alone_in_its_link_is_in_none() {
        let (mesh, mut ridges) = long_box();
        let (x, y) = (between(&ridges, 0, 1), between(&ridges, 0, 2));
        ridges.link(&mesh, &[x, y], LinkSame::Segments).unwrap();
        ridges.remove(&mesh, &[y], 0.0, &[]);
        assert!(ridges.lines().iter().all(|line| line.link.is_none()));
    }

    #[test]
    fn a_link_is_kept_with_the_ridge() {
        let link = RidgeLink {
            id: 3,
            same: LinkSame::Segments,
            reversed: true,
        };
        let text = serde_json::to_string(&link).unwrap();
        assert_eq!(text, r#"{"id":3,"same":"segments","reversed":true}"#);
        assert_eq!(serde_json::from_str::<RidgeLink>(&text).unwrap(), link);
        let text = r#"{"id":3,"same":"size"}"#;
        assert!(!serde_json::from_str::<RidgeLink>(text).unwrap().reversed);
        assert_eq!("size".parse::<LinkSame>().unwrap(), LinkSame::Size);
        assert!("length".parse::<LinkSame>().is_err());
    }
}
