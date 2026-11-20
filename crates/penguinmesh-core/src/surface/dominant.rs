//! Quad-dominant patches (quad-surface-meshing 7): the triangles of a
//! patch, made as for any patch (guide 6.2), are merged two by two into
//! quadrilaterals, as many as can be among the pairs that make good enough
//! ones; the triangles without a partner stay.

use std::cmp::Ordering;

use super::working_mesh::{Work, add, area_normal, key, scale};
use crate::bvh::Bvh;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::{normals_sign, quad_corner_signs, quad_quality, triangle_shape};

/// No vertex: an unmatched triangle, or an unset parent.
const NONE: usize = usize::MAX;

/// Two triangles of a patch that can be merged into a quadrilateral
/// (quad-surface-meshing 7.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Candidate {
    /// The two triangles, as their places in the list of triangles of the
    /// patch, the smaller first.
    pub(super) pair: [usize; 2],
    /// The corners of the quadrilateral, going round as the triangles do.
    pub(super) corners: [u32; 4],
    /// The angle quality `η` of the quadrilateral (quad-surface-meshing 1.3).
    pub(super) eta: f64,
}

/// What became of a patch.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Merged {
    /// The quadrilaterals, by their corners as points of the patch, and
    /// the two triangles of the patch each is made of.
    pub(super) quads: Vec<([u32; 4], [u32; 2])>,
}

/// quad-surface-meshing 7, steps 2 to 5, on the triangles of a patch that
/// are made already (step 1). `threshold` is `η_d`, `rounds` is `N_s`.
/// The points of `work` that are not fixed may move (step 5); the
/// triangles stay as they are, and those of the quadrilaterals are told
/// in the result.
pub(super) fn quad_dominant(work: &mut Work, surface: &Bvh, threshold: f64, rounds: u32) -> Merged {
    let triangles: Vec<u32> = (0..work.triangles.len() as u32)
        .filter(|&t| work.alive[t as usize])
        .collect();
    let candidates = candidates(work, &triangles, threshold);
    if candidates.is_empty() {
        return Merged::default();
    }
    let (matched, _) = best_matching(triangles.len(), &candidates);
    let quads: Vec<([u32; 4], [u32; 2])> = matched
        .iter()
        .map(|&c| {
            let candidate = &candidates[c];
            (
                candidate.corners,
                candidate.pair.map(|place| triangles[place]),
            )
        })
        .collect();
    smooth(work, surface, &triangles, &quads, rounds);
    Merged { quads }
}

/// quad-surface-meshing 7.3, step 2: the pairs of triangles across the
/// edges that are not fixed, whose quadrilateral has positive Jacobians at
/// all four corners (decided exactly) and an `η` of at least `threshold`,
/// in the order of their pairs of triangles.
pub(super) fn candidates(work: &Work, triangles: &[u32], threshold: f64) -> Vec<Candidate> {
    let place = |t: u32| {
        triangles
            .binary_search(&t)
            .expect("a triangle of the patch")
    };
    let mut found = Vec::new();
    for (i, &t) in triangles.iter().enumerate() {
        let [a, b, c] = work.triangles[t as usize];
        for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
            if work.constrained.contains(&key(p, q)) {
                continue;
            }
            let across = work.edge_triangles(p, q);
            // An edge with two triangles of the patch, the other one later
            // in the list, so that every pair is taken once.
            let [x, y] = across[..] else {
                continue;
            };
            let other = if x == t { y } else { x };
            let j = place(other);
            if j <= i {
                continue;
            }
            // (p, q, r) and (q, p, s) make (p, s, q, r).
            let s = work.third(other, p, q);
            let corners = [p, s, q, r];
            let points = corners.map(|v| work.points[v as usize]);
            if quad_corner_signs(&points) != [Ordering::Greater; 4] {
                continue;
            }
            let eta = quad_quality(&points).angle_quality;
            if eta >= threshold {
                found.push(Candidate {
                    pair: [i, j],
                    corners,
                    eta,
                });
            }
        }
    }
    found.sort_by_key(|c| c.pair);
    found
}

/// quad-surface-meshing 7.4 and 7.5: a maximum matching of `vertices`
/// triangles by the candidates whose worst pair is as good as it can be
/// without fewer pairs. Returns the candidates that are merged, ascending,
/// and `θ*` with the worst `η` of the maximum matching it started from.
pub(super) fn best_matching(vertices: usize, candidates: &[Candidate]) -> (Vec<usize>, (f64, f64)) {
    let all = maximum_matching(vertices, candidates, f64::NEG_INFINITY);
    let wanted = all.len();
    let worst = |matched: &[usize]| {
        matched
            .iter()
            .map(|&c| candidates[c].eta)
            .fold(f64::INFINITY, f64::min)
    };
    let before = worst(&all);
    // The values `θ*` can have, smallest first; the first keeps every pair.
    let mut levels: Vec<f64> = candidates.iter().map(|c| c.eta).collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let (mut low, mut high) = (0, levels.len() - 1);
    let mut best = all;
    while low < high {
        let middle = (low + high).div_ceil(2);
        let matched = maximum_matching(vertices, candidates, levels[middle]);
        if matched.len() == wanted {
            low = middle;
            best = matched;
        } else {
            high = middle - 1;
        }
    }
    // The matching at `θ*` has no pair worse than `θ*`, and no maximum
    // matching has a better worst pair, so its worst pair is `θ*`.
    (best, (levels[low], before))
}

/// quad-surface-meshing 7.4 and 7.5 for the candidates with `η` of at
/// least `floor`: the greedy matching by `η`, then augmenting paths until
/// none is left. Returns the candidates that are merged, ascending.
pub(super) fn maximum_matching(
    vertices: usize,
    candidates: &[Candidate],
    floor: f64,
) -> Vec<usize> {
    let usable: Vec<usize> = (0..candidates.len())
        .filter(|&c| candidates[c].eta >= floor)
        .collect();
    // Step 3: the best first; equal ones by their number.
    let mut order = usable.clone();
    order.sort_by(|&a, &b| {
        candidates[b]
            .eta
            .total_cmp(&candidates[a].eta)
            .then(a.cmp(&b))
    });
    let mut mate = vec![NONE; vertices];
    for &c in &order {
        let [a, b] = candidates[c].pair;
        if mate[a] == NONE && mate[b] == NONE {
            mate[a] = b;
            mate[b] = a;
        }
    }
    // Step 4: the graph, neighbours by their number.
    let mut adjacent: Vec<Vec<usize>> = vec![Vec::new(); vertices];
    for &c in &usable {
        let [a, b] = candidates[c].pair;
        adjacent[a].push(b);
        adjacent[b].push(a);
    }
    for list in &mut adjacent {
        list.sort_unstable();
        list.dedup();
    }
    let mut search = Search::new(vertices);
    for root in 0..vertices {
        if mate[root] == NONE && !adjacent[root].is_empty() {
            search.augment_from(root, &adjacent, &mut mate);
        }
    }
    // Back to candidates: the one of each matched pair.
    let mut matched: Vec<usize> = usable
        .into_iter()
        .filter(|&c| {
            let [a, b] = candidates[c].pair;
            mate[a] == b
        })
        .collect();
    // Two triangles share one edge only, but should a pair have two
    // candidates, the first is taken.
    matched.dedup_by_key(|c| candidates[*c].pair);
    matched
}

/// The search for an augmenting path by Edmonds' method, which shrinks
/// odd cycles (blossoms) to their base as it goes [Edmonds 1965]. The
/// arrays are reset only where a search has been.
struct Search {
    parent: Vec<usize>,
    base: Vec<usize>,
    used: Vec<bool>,
    in_blossom: Vec<bool>,
    on_path: Vec<bool>,
    touched: Vec<usize>,
    queue: Vec<usize>,
}

impl Search {
    fn new(vertices: usize) -> Self {
        Search {
            parent: vec![NONE; vertices],
            base: (0..vertices).collect(),
            used: vec![false; vertices],
            in_blossom: vec![false; vertices],
            on_path: vec![false; vertices],
            touched: Vec::new(),
            queue: Vec::new(),
        }
    }

    fn touch(&mut self, v: usize) {
        if self.parent[v] == NONE && !self.used[v] && self.base[v] == v {
            self.touched.push(v);
        }
    }

    fn reset(&mut self) {
        for &v in &self.touched {
            self.parent[v] = NONE;
            self.base[v] = v;
            self.used[v] = false;
            self.in_blossom[v] = false;
        }
        self.touched.clear();
        self.queue.clear();
    }

    /// Look for an augmenting path from the unmatched `root`, breadth
    /// first, neighbours by their number, and take the first one found
    /// (quad-surface-meshing 7.5).
    fn augment_from(&mut self, root: usize, adjacent: &[Vec<usize>], mate: &mut [usize]) {
        self.reset();
        self.touched.push(root);
        self.used[root] = true;
        self.queue.push(root);
        let mut head = 0;
        while head < self.queue.len() {
            let v = self.queue[head];
            head += 1;
            for &to in &adjacent[v] {
                if self.base[v] == self.base[to] || mate[v] == to {
                    continue;
                }
                if to == root || (mate[to] != NONE && self.parent[mate[to]] != NONE) {
                    // An odd cycle: shrink it to its base.
                    let base = self.common_base(v, to, mate);
                    for &w in &self.touched {
                        self.in_blossom[w] = false;
                    }
                    self.mark_path(v, base, to, mate);
                    self.mark_path(to, base, v, mate);
                    for i in 0..self.touched.len() {
                        let w = self.touched[i];
                        if self.in_blossom[self.base[w]] {
                            self.base[w] = base;
                            if !self.used[w] {
                                self.used[w] = true;
                                self.queue.push(w);
                            }
                        }
                    }
                } else if self.parent[to] == NONE {
                    self.touch(to);
                    self.parent[to] = v;
                    if mate[to] == NONE {
                        // Augment along the path to the root.
                        let mut end = to;
                        while end != NONE {
                            let before = self.parent[end];
                            let next = mate[before];
                            mate[end] = before;
                            mate[before] = end;
                            end = next;
                        }
                        return;
                    }
                    let m = mate[to];
                    self.touch(m);
                    self.used[m] = true;
                    self.queue.push(m);
                }
            }
        }
    }

    /// The base of the smallest blossom with `a` and `b`: where their
    /// paths to the root meet.
    fn common_base(&mut self, a: usize, b: usize, mate: &[usize]) -> usize {
        let mut seen = Vec::new();
        let mut a = a;
        loop {
            a = self.base[a];
            self.on_path[a] = true;
            seen.push(a);
            if mate[a] == NONE {
                break;
            }
            a = self.parent[mate[a]];
        }
        let mut b = b;
        let found = loop {
            b = self.base[b];
            if self.on_path[b] {
                break b;
            }
            b = self.parent[mate[b]];
        };
        for v in seen {
            self.on_path[v] = false;
        }
        found
    }

    fn mark_path(&mut self, mut v: usize, base: usize, mut child: usize, mate: &[usize]) {
        while self.base[v] != base {
            self.in_blossom[self.base[v]] = true;
            self.in_blossom[self.base[mate[v]]] = true;
            self.parent[v] = child;
            child = mate[v];
            v = self.parent[mate[v]];
        }
    }
}

/// quad-surface-meshing 7.6, step 5: move every point inside the patch at
/// a quadrilateral towards the middle of its neighbours, in the tangent
/// plane, onto the surface, and keep the move only if no corner of a
/// quadrilateral turns concave, no triangle turns over, and the worst
/// `q_C` of the quadrilaterals and the worst shape `q` of the triangles
/// around it do not get worse. `rounds` times, the points in order.
fn smooth(
    work: &mut Work,
    surface: &Bvh,
    triangles: &[u32],
    quads: &[([u32; 4], [u32; 2])],
    rounds: u32,
) {
    // The faces at every point: quadrilaterals, and triangles that are not
    // halves of one.
    let mut in_quad = vec![false; work.triangles.len()];
    for (_, halves) in quads {
        for &t in halves {
            in_quad[t as usize] = true;
        }
    }
    let lone: Vec<u32> = triangles
        .iter()
        .copied()
        .filter(|&t| !in_quad[t as usize])
        .collect();
    let mut quads_at: Vec<Vec<usize>> = vec![Vec::new(); work.points.len()];
    for (q, (corners, _)) in quads.iter().enumerate() {
        for &v in corners {
            quads_at[v as usize].push(q);
        }
    }
    let mut triangles_at: Vec<Vec<u32>> = vec![Vec::new(); work.points.len()];
    for &t in &lone {
        for v in work.triangles[t as usize] {
            triangles_at[v as usize].push(t);
        }
    }
    // The neighbours along the edges of the faces, not the diagonals.
    let mut neighbours: Vec<Vec<u32>> = vec![Vec::new(); work.points.len()];
    for (corners, _) in quads {
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            neighbours[a as usize].push(b);
            neighbours[b as usize].push(a);
        }
    }
    for &t in &lone {
        let [a, b, c] = work.triangles[t as usize];
        for (u, v) in [(a, b), (b, c), (c, a)] {
            neighbours[u as usize].push(v);
            neighbours[v as usize].push(u);
        }
    }
    for list in &mut neighbours {
        list.sort_unstable();
        list.dedup();
    }
    let movable: Vec<u32> = (0..work.points.len() as u32)
        .filter(|&v| !work.fixed[v as usize] && !quads_at[v as usize].is_empty())
        .collect();
    let quad_points = |work: &Work, q: usize, v: u32, at: Vec3| {
        quads[q]
            .0
            .map(|w| if w == v { at } else { work.points[w as usize] })
    };
    for _ in 0..rounds {
        for &v in &movable {
            let here = work.points[v as usize];
            let around = &neighbours[v as usize];
            let middle = scale(
                around
                    .iter()
                    .fold([0.0; 3], |sum, &w| add(sum, work.points[w as usize])),
                1.0 / around.len() as f64,
            );
            // The tangent plane: the normals of the faces at the point,
            // summed with their areas (quad-surface-meshing 7.6).
            let mut normal = [0.0; 3];
            for &q in &quads_at[v as usize] {
                let p = quad_points(work, q, v, here);
                normal = add(normal, cross(sub(p[2], p[0]), sub(p[3], p[1])));
            }
            for &t in &triangles_at[v as usize] {
                normal = add(normal, area_normal(work.corners(t)));
            }
            let length = norm(normal);
            if length == 0.0 {
                continue;
            }
            let normal = scale(normal, 1.0 / length);
            let step = sub(middle, here);
            let tangent = sub(step, scale(normal, dot(step, normal)));
            let target = add(here, tangent);
            let there = surface.nearest(target).map_or(target, |(p, _)| p);
            if there == here {
                continue;
            }
            // The conditions of quad-surface-meshing 7.6.
            let mut fine = true;
            let (mut worst_before, mut worst_after) = (f64::INFINITY, f64::INFINITY);
            for &q in &quads_at[v as usize] {
                let before = quad_points(work, q, v, here);
                let after = quad_points(work, q, v, there);
                let (signs_before, signs_after) =
                    (quad_corner_signs(&before), quad_corner_signs(&after));
                if (0..4).any(|k| {
                    signs_before[k] == Ordering::Greater && signs_after[k] != Ordering::Greater
                }) {
                    fine = false;
                    break;
                }
                worst_before = worst_before.min(quad_quality(&before).condition);
                worst_after = worst_after.min(quad_quality(&after).condition);
            }
            if !fine || worst_after < worst_before {
                continue;
            }
            let (mut shape_before, mut shape_after) = (f64::INFINITY, f64::INFINITY);
            for &t in &triangles_at[v as usize] {
                let (before, after) = (work.corners(t), work.with_point(t, v, there));
                if normals_sign(before, after) != Ordering::Greater {
                    fine = false;
                    break;
                }
                shape_before = shape_before.min(triangle_shape(&before));
                shape_after = shape_after.min(triangle_shape(&after));
            }
            if fine && shape_after >= shape_before {
                work.points[v as usize] = there;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Candidates for a graph given by its edges and their `η`.
    fn graph(edges: &[(usize, usize, f64)]) -> Vec<Candidate> {
        let mut found: Vec<Candidate> = edges
            .iter()
            .map(|&(a, b, eta)| Candidate {
                pair: [a.min(b), a.max(b)],
                corners: [0; 4],
                eta,
            })
            .collect();
        found.sort_by_key(|c| c.pair);
        found
    }

    /// The size of a maximum matching, and the best worst `η` among the
    /// maximum matchings, by trying every subset of the edges.
    fn by_brute_force(vertices: usize, candidates: &[Candidate]) -> (usize, f64) {
        let mut best = (0, f64::NEG_INFINITY);
        for subset in 0u32..1 << candidates.len() {
            let mut used = vec![false; vertices];
            let mut fine = true;
            let (mut size, mut worst) = (0, f64::INFINITY);
            for (c, candidate) in candidates.iter().enumerate() {
                if subset & (1 << c) == 0 {
                    continue;
                }
                let [a, b] = candidate.pair;
                if used[a] || used[b] {
                    fine = false;
                    break;
                }
                used[a] = true;
                used[b] = true;
                size += 1;
                worst = worst.min(candidate.eta);
            }
            if fine && (size > best.0 || (size == best.0 && worst > best.1)) {
                best = (size, worst);
            }
        }
        best
    }

    /// Small graphs that repeat for a seed, with odd cycles among them.
    fn random_graph(seed: u64, vertices: usize, edges: usize) -> Vec<Candidate> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut list = Vec::new();
        while list.len() < edges {
            let (a, b) = (next() % vertices, next() % vertices);
            if a == b || list.iter().any(|&(x, y, _)| (x, y) == (a.min(b), a.max(b))) {
                continue;
            }
            list.push((a.min(b), a.max(b), (next() % 7) as f64 / 7.0));
        }
        graph(&list)
    }

    #[test]
    fn the_matching_is_maximum_as_trying_every_one_tells() {
        for seed in 0..300 {
            let vertices = 4 + (seed as usize % 7);
            let edges = (vertices + seed as usize % 9)
                .min(vertices * (vertices - 1) / 2)
                .min(14);
            let candidates = random_graph(seed, vertices, edges);
            let (size, _) = by_brute_force(vertices, &candidates);
            let matched = maximum_matching(vertices, &candidates, f64::NEG_INFINITY);
            assert_eq!(matched.len(), size, "seed {seed}: {candidates:?}");
            // A matching: no triangle twice.
            let mut used = vec![false; vertices];
            for &c in &matched {
                for v in candidates[c].pair {
                    assert!(!used[v]);
                    used[v] = true;
                }
            }
        }
    }

    #[test]
    fn odd_cycles_do_not_stop_the_search() {
        // A triangle of vertices 0, 1, 2 with a stem 2-3 and 0-4: greedy
        // takes 0-1 (the best) and leaves 2, 3 and 4; the maximum has two
        // pairs, through the odd cycle.
        let candidates = graph(&[
            (0, 1, 0.9),
            (1, 2, 0.5),
            (0, 2, 0.5),
            (2, 3, 0.1),
            (0, 4, 0.1),
        ]);
        assert_eq!(maximum_matching(5, &candidates, f64::NEG_INFINITY).len(), 2);
        // Two triangles joined by an edge, the greedy pairs inside them.
        let candidates = graph(&[
            (0, 1, 0.9),
            (1, 2, 0.2),
            (0, 2, 0.2),
            (2, 3, 0.1),
            (3, 4, 0.2),
            (4, 5, 0.9),
            (3, 5, 0.2),
        ]);
        assert_eq!(maximum_matching(6, &candidates, f64::NEG_INFINITY).len(), 3);
    }

    #[test]
    fn the_worst_pair_is_as_good_as_trying_every_matching_tells() {
        for seed in 0..300 {
            let vertices = 4 + (seed as usize % 7);
            let edges = (vertices + seed as usize % 9)
                .min(vertices * (vertices - 1) / 2)
                .min(14);
            let candidates = random_graph(seed + 1000, vertices, edges);
            let (size, worst) = by_brute_force(vertices, &candidates);
            let (matched, (theta, _)) = best_matching(vertices, &candidates);
            assert_eq!(matched.len(), size, "seed {seed}");
            let got = matched
                .iter()
                .map(|&c| candidates[c].eta)
                .fold(f64::INFINITY, f64::min);
            assert_eq!(got, worst, "seed {seed}: {candidates:?}");
            assert_eq!(theta, worst, "seed {seed}");
        }
    }

    #[test]
    fn fixed_edges_are_never_merged_across() {
        use crate::TriMesh;
        use std::collections::BTreeSet;
        // A square of two triangles and a third triangle on its side.
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.5, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
        };
        let mut work = Work::new(&mesh, &[0, 0, 0]);
        let triangles = [0, 1, 2];
        let free = candidates(&work, &triangles, 0.0);
        assert_eq!(free.len(), 2);
        // The square is the better pair; its corners go round as the
        // triangles do.
        let square = free.iter().find(|c| c.pair == [0, 1]).unwrap();
        assert_eq!(square.eta, 1.0);
        assert_eq!(square.corners, [2, 3, 0, 1]);
        // The diagonal of the square as a fixed edge: it cannot be merged
        // across (quad-surface-meshing 7.3).
        work.constrained = BTreeSet::from([key(0, 2)]);
        let fixed = candidates(&work, &triangles, 0.0);
        assert!(fixed.iter().all(|c| c.pair != [0, 1]), "{fixed:?}");
        assert_eq!(fixed.len(), 1);
        // A threshold above what a pair makes leaves it out.
        assert!(candidates(&work, &triangles, 0.99).is_empty());
    }

    #[test]
    fn the_same_graph_gives_the_same_matching() {
        let candidates = random_graph(7, 10, 14);
        let first = best_matching(10, &candidates);
        for _ in 0..3 {
            assert_eq!(best_matching(10, &candidates), first);
        }
    }
}
