//! The size field of a patch (guide 6.3) and the borders it follows from.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use super::SurfaceOptions;
use super::working_mesh::{EdgeKey, add, distance, key, midpoint, scale};
use crate::math::{Vec3, dot, sub};
use crate::region::SizeRegion;

/// The size field of a patch (guide 6.3): the target edge length at a
/// point follows from the spacing of the fixed points on the border of the
/// patch. Away from them it changes at the rate `gradation` towards
/// `max_size`: it grows from a border that is finer, and it falls from a
/// border that is coarser. Next to the edges of the border themselves, which
/// cannot be split, it is not below what follows from their length.
pub(crate) struct SizeField {
    /// Position and spacing of the points on the border.
    pub(super) border: Vec<(Vec3, f64)>,
    pub(super) gradation: f64,
    pub(crate) max_size: f64,
    /// The size where no border point reaches.
    pub(super) far: f64,
    /// How the border points that matter at a place are found.
    lookup: Lookup,
    /// Size regions, which bound the size from above (see
    /// [`crate::region`]). None for the size field of a patch.
    regions: Vec<SizeRegion>,
    /// All border points sorted into boxes, made when
    /// [`SizeField::least_within`] first needs them and `lookup` is a grid.
    sorted: OnceLock<Option<Tree>>,
    /// The edges of the border that raise the size somewhere.
    edges: Option<BorderEdges>,
}

/// The edges of the border of a patch, which raise the size next to them
/// (guide 6.3, item 3).
struct BorderEdges {
    ends: Vec<(Vec3, Vec3)>,
    /// Made of the middles, with twice the lengths: the size that an edge
    /// gives at `x` is at most twice its length less twice the distance of
    /// `x` from its middle, so that the tree finds the edges that matter.
    tree: Tree,
}

impl BorderEdges {
    fn new(ends: Vec<(Vec3, Vec3)>) -> Option<Self> {
        let bounds: Vec<(Vec3, f64)> = (ends.iter())
            .map(|&(a, b)| (midpoint(a, b), 2.0 * distance(a, b)))
            .collect();
        let tree = Tree::new(&bounds)?;
        Some(BorderEdges { ends, tree })
    }

    /// The largest size that an edge gives at `x`, or `bound` if none gives
    /// a larger one.
    fn most(&self, x: Vec3, bound: f64) -> f64 {
        let value = |i: u32| {
            let (a, b) = self.ends[i as usize];
            size_by_edge(x, a, b)
        };
        self.tree.most(2.0, x, bound, value)
    }
}

/// The size that the edge from `a` to `b` of the border gives at `x`
/// (guide 6.3, item 3): on the edge, twice the distance from its nearer
/// end, which is its length at the middle; it falls away from the edge.
fn size_by_edge(x: Vec3, a: Vec3, b: Vec3) -> f64 {
    let along = sub(b, a);
    let square = dot(along, along);
    let to_end = distance(x, a).min(distance(x, b));
    let to_edge = if square > 0.0 {
        let t = (dot(sub(x, a), along) / square).clamp(0.0, 1.0);
        distance(x, add(a, scale(along, t)))
    } else {
        to_end
    };
    square.sqrt().min(2.0 * to_end) - 2.0 * to_edge
}

/// Two ways of finding the border points that matter, which give the same
/// values. Which is faster depends on how far the points reach: the grid
/// is used when few points share the cells around a place.
enum Lookup {
    /// No border points.
    None,
    /// Border points finer than the size can get anywhere, sorted into
    /// the cells of a grid: they lower the size around them. A point with
    /// spacing `h` matters only within the distance `(top - h) /
    /// gradation`, `top` being the largest size there is; the cells are at
    /// least as wide as the largest such distance, so only the cell of `x`
    /// and its neighbors need to be looked at. Border points coarser than
    /// `max_size` raise the size around them, within the distance `(h -
    /// max_size) / gradation`, and are in a grid of their own.
    Grid {
        fine: Option<Grid>,
        coarse: Option<Grid>,
    },
    /// The border points sorted into boxes inside boxes: boxes that cannot
    /// change the value are passed over.
    Tree(Tree),
}

/// The grid is used while a place has at most this many border points
/// around it, on the average.
const GRID_NEIGHBORS: f64 = 1000.0;

/// Most cells of a grid of points (used by the check of the surface mesh);
/// wider cells are used rather than more.
pub(super) const MAX_GRID_CELLS: usize = 1 << 21;

/// Points in leaves of at most this many.
const LEAF: usize = 8;

/// A box of border points and what bounds the values they give.
#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// The smallest and the largest spacing of the points in the box.
    finest: f64,
    coarsest: f64,
    /// The points are `order[start..end]`.
    start: u32,
    end: u32,
    /// The two halves; `0` for a leaf (the root is never a half).
    left: u32,
    right: u32,
}

/// A k-d tree of the border points: each box is halved across its longest
/// side, at the middle point along it.
struct Tree {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

/// The distance from `x` to the nearest point of the box `lo`..`hi`, a
/// little less than computed. Every point in the box is at least as far
/// from `x` as this, even with the rounding of computing either distance:
/// that rounding is below a few units of the last place, far below the
/// part taken off.
fn box_distance(x: Vec3, lo: Vec3, hi: Vec3) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        let d = (lo[k] - x[k]).max(x[k] - hi[k]).max(0.0);
        sum += d * d;
    }
    sum.sqrt() * (1.0 - 16.0 * f64::EPSILON)
}

/// The boxes still to be looked at. A tree of halves is at most about 64
/// deep, and a search keeps at most one box per level waiting, so a fixed
/// array is enough and nothing is allocated.
struct Stack {
    items: [u32; 128],
    len: usize,
}

impl Stack {
    fn new() -> Self {
        Stack {
            items: [0; 128],
            len: 1,
        }
    }

    fn push(&mut self, item: u32) {
        self.items[self.len] = item;
        self.len += 1;
    }

    fn pop(&mut self) -> Option<u32> {
        self.len = self.len.checked_sub(1)?;
        Some(self.items[self.len])
    }
}

impl Tree {
    fn new(border: &[(Vec3, f64)]) -> Option<Self> {
        if border.is_empty() {
            return None;
        }
        let mut tree = Tree {
            nodes: Vec::new(),
            order: (0..border.len() as u32).collect(),
        };
        tree.build(border, 0, border.len());
        Some(tree)
    }

    fn build(&mut self, border: &[(Vec3, f64)], start: usize, end: usize) -> u32 {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let (mut finest, mut coarsest) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in &self.order[start..end] {
            let (p, h) = border[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            finest = finest.min(h);
            coarsest = coarsest.max(h);
        }
        let at = self.nodes.len() as u32;
        self.nodes.push(Node {
            lo,
            hi,
            finest,
            coarsest,
            start: start as u32,
            end: end as u32,
            left: 0,
            right: 0,
        });
        if end - start > LEAF {
            let axis = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])).then(b.cmp(&a)))
                .expect("three axes");
            let middle = (start + end) / 2;
            // Ties are broken by the number of the point, so the tree does
            // not depend on how the sort goes.
            self.order[start..end].select_nth_unstable_by(middle - start, |&i, &j| {
                border[i as usize].0[axis]
                    .total_cmp(&border[j as usize].0[axis])
                    .then(i.cmp(&j))
            });
            let left = self.build(border, start, middle);
            let right = self.build(border, middle, end);
            self.nodes[at as usize].left = left;
            self.nodes[at as usize].right = right;
        }
        at
    }

    /// The smallest of `h + g d` over the border points, or `bound` if
    /// none is smaller (`d` the distance of the point from `x`). Boxes
    /// that cannot hold a smaller value are passed over; the value is the
    /// same as if every point were looked at, as the smallest of a set of
    /// numbers does not depend on the order they are taken in.
    fn least(&self, border: &[(Vec3, f64)], g: f64, x: Vec3, bound: f64) -> f64 {
        let mut best = bound;
        let mut stack = Stack::new();
        while let Some(at) = stack.pop() {
            let node = self.nodes[at as usize];
            if node.finest + g * box_distance(x, node.lo, node.hi) >= best {
                continue;
            }
            if node.left == 0 {
                for &i in &self.order[node.start as usize..node.end as usize] {
                    let (p, h) = border[i as usize];
                    best = best.min(h + g * distance(x, p));
                }
            } else {
                // The nearer half first: it makes the bound tighter.
                let (a, b) = (
                    self.nodes[node.left as usize],
                    self.nodes[node.right as usize],
                );
                let (near, far) = if box_distance(x, a.lo, a.hi) <= box_distance(x, b.lo, b.hi) {
                    (node.left, node.right)
                } else {
                    (node.right, node.left)
                };
                stack.push(far);
                stack.push(near);
            }
        }
        best
    }

    /// The largest `value` of the points the tree is made of, or `bound` if
    /// none is larger. The value of a point must be at most `h - g d` (`h`
    /// its spacing, `d` its distance from `x`).
    fn most(&self, g: f64, x: Vec3, bound: f64, value: impl Fn(u32) -> f64) -> f64 {
        let mut best = bound;
        let mut stack = Stack::new();
        while let Some(at) = stack.pop() {
            let node = self.nodes[at as usize];
            if node.coarsest - g * box_distance(x, node.lo, node.hi) <= best {
                continue;
            }
            if node.left == 0 {
                for &i in &self.order[node.start as usize..node.end as usize] {
                    best = best.max(value(i));
                }
            } else {
                let (a, b) = (
                    self.nodes[node.left as usize],
                    self.nodes[node.right as usize],
                );
                let (near, far) = if box_distance(x, a.lo, a.hi) <= box_distance(x, b.lo, b.hi) {
                    (node.left, node.right)
                } else {
                    (node.right, node.left)
                };
                stack.push(far);
                stack.push(near);
            }
        }
        best
    }
}

/// Points sorted into the cells of a box-shaped grid.
pub(super) struct Grid {
    pub(super) origin: Vec3,
    pub(super) cell: f64,
    pub(super) cells: [usize; 3],
    /// Cell `c` holds `points[first[c]..first[c + 1]]`.
    pub(super) first: Vec<u32>,
    pub(super) points: Vec<u32>,
}
impl Grid {
    pub(super) fn new(positions: &[(u32, Vec3)], reach: f64) -> Self {
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (_, p) in positions {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let mut cell = reach;
        // The numbers of cells are counted as f64 until they are known to
        // be few: a small `reach` gives more than a usize of 32 bits holds.
        let count =
            |cell: f64| [0, 1, 2].map(|k| ((max[k] - min[k]) / cell).floor().max(0.0) + 1.0);
        while count(cell).iter().product::<f64>() > MAX_GRID_CELLS as f64 {
            cell *= 2.0;
        }
        let cells = count(cell).map(|n| n as usize);
        let mut grid = Grid {
            origin: min,
            cell,
            cells,
            first: vec![0; cells[0] * cells[1] * cells[2] + 1],
            points: vec![0; positions.len()],
        };
        // Count the points of every cell, then put them in place.
        let at: Vec<usize> = positions
            .iter()
            .map(|(_, p)| grid.index(grid.coordinates(*p)))
            .collect();
        for &c in &at {
            grid.first[c + 1] += 1;
        }
        for c in 0..grid.first.len() - 1 {
            grid.first[c + 1] += grid.first[c];
        }
        let mut next = grid.first.clone();
        for (&c, (i, _)) in at.iter().zip(positions) {
            grid.points[next[c] as usize] = *i;
            next[c] += 1;
        }
        grid
    }

    /// Cell coordinates of a point; outside the grid they are out of range.
    pub(super) fn coordinates(&self, p: Vec3) -> [i64; 3] {
        [0, 1, 2].map(|k| ((p[k] - self.origin[k]) / self.cell).floor() as i64)
    }

    pub(super) fn index(&self, c: [i64; 3]) -> usize {
        (c[0] as usize * self.cells[1] + c[1] as usize) * self.cells[2] + c[2] as usize
    }

    /// Call `visit` with every point in the cell of `p` and the cells
    /// around it.
    pub(super) fn near(&self, p: Vec3, mut visit: impl FnMut(u32)) {
        let center = self.coordinates(p);
        let range =
            |k: usize| (center[k] - 1).max(0)..=(center[k] + 1).min(self.cells[k] as i64 - 1);
        for x in range(0) {
            for y in range(1) {
                for z in range(2) {
                    let c = self.index([x, y, z]);
                    for &i in &self.points[self.first[c] as usize..self.first[c + 1] as usize] {
                        visit(i);
                    }
                }
            }
        }
    }
}

impl Grid {
    /// About how many points a place among the points has in its cell
    /// and the cells around it: the cells hold the points unevenly, so the
    /// mean is taken over the points.
    fn neighbors(&self) -> f64 {
        let n = self.points.len() as f64;
        let mut own = 0.0;
        for c in 0..self.first.len() - 1 {
            let count = f64::from(self.first[c + 1] - self.first[c]);
            own += count * count;
        }
        27.0 * own / n
    }
}

impl SizeField {
    pub(crate) fn new(border: Vec<(Vec3, f64)>, gradation: f64, max_size: f64) -> Self {
        let smallest = border.iter().map(|b| b.1).fold(f64::INFINITY, f64::min);
        let largest = border.iter().map(|b| b.1).fold(0.0, f64::max);
        SizeField {
            // Without growth the size is the same everywhere: that of the
            // finest border point, or the limit if that is smaller. If
            // every border point is coarser than the limit, the limit
            // cannot be met next to them, and their size is kept.
            far: if gradation != 0.0 {
                max_size
            } else if smallest <= max_size {
                smallest
            } else {
                largest
            },
            lookup: Self::lookup(&border, gradation, max_size),
            border,
            gradation,
            max_size,
            regions: Vec::new(),
            sorted: OnceLock::new(),
            edges: None,
        }
    }

    /// The field with the edges of the border, given by their ends: not
    /// below what follows from their length next to them. An edge of length
    /// `l` gives at most `l` less √2 times the distance from its middle, so
    /// that up to a gradation of √2 it changes nothing anywhere if the size
    /// at its middle is no less than `l` already (guide 6.3); such edges are
    /// left out.
    fn with_edges(mut self, mut edges: Vec<(Vec3, Vec3)>) -> Self {
        if self.gradation <= std::f64::consts::SQRT_2 {
            edges.retain(|&(a, b)| self.by_border(midpoint(a, b)) < distance(a, b));
        }
        self.edges = BorderEdges::new(edges);
        self
    }

    /// The field with size regions: nowhere above what they allow.
    pub(crate) fn with_regions(mut self, regions: &[SizeRegion]) -> Self {
        self.regions = regions.to_vec();
        self
    }

    pub(crate) fn at(&self, x: Vec3) -> f64 {
        let by_points = self.by_border(x);
        let by_border = (self.edges.as_ref()).map_or(by_points, |edges| edges.most(x, by_points));
        (self.regions.iter()).fold(by_border, |size, region| {
            size.min(region.size_at(x, self.gradation))
        })
    }

    /// A value that the size is nowhere below within the distance `radius`
    /// of `x` (hierarchical grid guide 5.2 step 1). The size is the smaller
    /// of two values, neither of which changes by more than the gradation
    /// times the distance: the level `H`, which is nowhere below
    /// `max_size`, and what grows from the border points and the size
    /// regions. So where nothing but the level bounds the size that near,
    /// the value is that of the level, not less. The edges of the border only
    /// raise the size, and are left out.
    pub(crate) fn least_within(&self, x: Vec3, radius: f64) -> f64 {
        let fall = self.gradation * radius;
        let by_regions = (self.regions.iter())
            .map(|region| {
                let beyond = (region.shape.distance(x) - radius).max(0.0);
                if beyond == 0.0 {
                    region.size
                } else if self.gradation > 0.0 {
                    region.size + self.gradation * beyond
                } else {
                    f64::INFINITY
                }
            })
            .fold(f64::INFINITY, f64::min);
        if self.gradation == 0.0 {
            return self.far.min(by_regions);
        }
        let tree = match &self.lookup {
            Lookup::None => None,
            Lookup::Tree(tree) => Some(tree),
            Lookup::Grid { .. } => self.sorted.get_or_init(|| Tree::new(&self.border)).as_ref(),
        };
        let Some(tree) = tree else {
            return self.max_size.min(by_regions);
        };
        let level = if tree.nodes[0].coarsest > self.max_size {
            self.level(tree, x)
        } else {
            self.max_size
        };
        let floor = self.max_size.max(level - fall);
        let grown = tree.least(&self.border, self.gradation, x, floor + fall);
        floor.min(grown - fall).min(by_regions)
    }

    fn lookup(border: &[(Vec3, f64)], gradation: f64, max_size: f64) -> Lookup {
        if border.is_empty() || gradation == 0.0 {
            return Lookup::None;
        }
        let smallest = border.iter().map(|b| b.1).fold(f64::INFINITY, f64::min);
        let largest = border.iter().map(|b| b.1).fold(0.0, f64::max);
        // The largest size there is anywhere.
        let top = max_size.max(largest);
        let numbered = |keep: &dyn Fn(f64) -> bool| -> Vec<(u32, Vec3)> {
            border
                .iter()
                .enumerate()
                .filter(|(_, b)| keep(b.1))
                .map(|(i, b)| (i as u32, b.0))
                .collect()
        };
        let grid_of = |points: Vec<(u32, Vec3)>, reach: f64| {
            (reach.is_finite() && reach > 0.0 && !points.is_empty())
                .then(|| Grid::new(&points, reach))
        };
        let fine = grid_of(numbered(&|h| h < top), (top - smallest) / gradation);
        let coarse = grid_of(
            numbered(&|h| h > max_size),
            (largest - max_size) / gradation,
        );
        let crowded = [&fine, &coarse]
            .into_iter()
            .flatten()
            .any(|grid| grid.neighbors() > GRID_NEIGHBORS);
        if crowded {
            Tree::new(border).map_or(Lookup::None, Lookup::Tree)
        } else {
            Lookup::Grid { fine, coarse }
        }
    }

    /// The size next to border points coarser than the limit: it falls from
    /// their spacing to the limit.
    fn level(&self, tree: &Tree, x: Vec3) -> f64 {
        let g = self.gradation;
        tree.most(g, x, self.max_size, |i| {
            let (p, h) = self.border[i as usize];
            h - g * distance(x, p)
        })
    }

    /// The size that the border points give.
    fn by_border(&self, x: Vec3) -> f64 {
        if self.gradation == 0.0 {
            return self.far;
        }
        let tree = match &self.lookup {
            Lookup::None => return self.max_size,
            Lookup::Grid { fine, coarse } => {
                let mut level = self.max_size;
                if let Some(coarse) = coarse {
                    coarse.near(x, |i| {
                        let (p, h) = self.border[i as usize];
                        level = level.max(h - self.gradation * distance(x, p));
                    });
                }
                let mut size = level;
                if let Some(fine) = fine {
                    fine.near(x, |i| {
                        let (p, h) = self.border[i as usize];
                        size = size.min(h + self.gradation * distance(x, p));
                    });
                }
                return size;
            }
            Lookup::Tree(tree) => tree,
        };
        // Next to a border coarser than the limit, the size falls from the
        // spacing of the border to the limit; finer border points lower it
        // around them.
        let root = tree.nodes[0];
        let level = if root.coarsest > self.max_size {
            self.level(tree, x)
        } else {
            self.max_size
        };
        tree.least(&self.border, self.gradation, x, level)
    }
}
/// Edges that bound patches: edges of ridges, borders of the surface and
/// edges where the surface is not a manifold or changes patch.
pub(super) fn boundary_edges(
    triangles: impl Iterator<Item = ([u32; 3], u32)>,
    ridge_points: &[Vec<u32>],
) -> BTreeSet<EdgeKey> {
    let mut sides: Vec<(EdgeKey, u32)> = triangles
        .flat_map(|([a, b, c], patch)| [(key(a, b), patch), (key(b, c), patch), (key(c, a), patch)])
        .collect();
    sides.sort_unstable();
    let mut edges: BTreeSet<EdgeKey> = sides
        .chunk_by(|x, y| x.0 == y.0)
        .filter(|group| group.len() != 2 || group[0].1 != group[1].1)
        .map(|group| group[0].0)
        .collect();
    for ridge in ridge_points {
        edges.extend(
            ridge
                .windows(2)
                .filter(|w| w[0] != w[1])
                .map(|w| key(w[0], w[1])),
        );
    }
    edges
}
/// The size fields of all patches (guide 6.3): every point on a boundary
/// edge gets the mean length of the boundary edges at it, and counts for the
/// patches it touches; a boundary edge counts for the patches it is an edge
/// of.
pub(super) fn size_fields(
    points: &[Vec3],
    triangles: &[([u32; 3], u32)],
    boundary: &BTreeSet<EdgeKey>,
    patches: usize,
    options: &SurfaceOptions,
) -> Vec<SizeField> {
    let mut total = vec![0.0; points.len()];
    let mut count = vec![0u32; points.len()];
    for &(a, b) in boundary {
        let length = distance(points[a as usize], points[b as usize]);
        for v in [a, b] {
            total[v as usize] += length;
            count[v as usize] += 1;
        }
    }
    let mut touching: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut sides: BTreeSet<(u32, EdgeKey)> = BTreeSet::new();
    for &(triangle, patch) in triangles {
        let on_boundary = triangle.map(|v| count[v as usize] > 0);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if on_boundary[i] {
                touching.insert((patch, triangle[i]));
            }
            if on_boundary[i] && on_boundary[j] {
                let edge = key(triangle[i], triangle[j]);
                if boundary.contains(&edge) {
                    sides.insert((patch, edge));
                }
            }
        }
    }
    let mut border: Vec<Vec<(Vec3, f64)>> = vec![Vec::new(); patches];
    for (patch, v) in touching {
        let spacing = total[v as usize] / f64::from(count[v as usize]);
        border[patch as usize].push((points[v as usize], spacing));
    }
    let mut edges: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); patches];
    for (patch, (a, b)) in sides {
        edges[patch as usize].push((points[a as usize], points[b as usize]));
    }
    (border.into_iter().zip(edges))
        .enumerate()
        .map(|(patch, (border, edges))| {
            SizeField::new(border, options.gradation, options.max_size_of(patch)).with_edges(edges)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_field_grid_gives_the_same_values_as_checking_every_point() {
        let border: Vec<(Vec3, f64)> = (0..60)
            .map(|i| {
                let t = f64::from(i);
                (
                    [
                        (t * 0.7).sin() * 3.0,
                        (t * 1.3).cos() * 3.0,
                        (t * 0.4).sin(),
                    ],
                    0.05 + 0.01 * (t % 7.0),
                )
            })
            .collect();
        // The last two limits are below the spacing of some, and of all,
        // border points.
        for (gradation, max_size) in [
            (0.25, 0.3),
            (0.25, 5.0),
            (0.0, 0.3),
            (0.5, 0.08),
            (0.25, 0.01),
        ] {
            let field = SizeField::new(border.clone(), gradation, max_size);
            for i in 0..300 {
                let t = f64::from(i);
                let x = [
                    (t * 0.31).sin() * 4.0,
                    (t * 0.17).cos() * 4.0,
                    (t * 0.05).sin() * 2.0,
                ];
                let level = border
                    .iter()
                    .map(|&(p, h)| h - gradation * distance(x, p))
                    .fold(max_size, f64::max);
                let every = if gradation == 0.0 {
                    0.05f64.min(max_size)
                } else {
                    border
                        .iter()
                        .map(|&(p, h)| h + gradation * distance(x, p))
                        .fold(level, f64::min)
                };
                assert_eq!(field.at(x), every);
            }
        }
    }

    /// With many border points that reach far, the tree is used; it gives
    /// the same values as computing the formula for every point.
    #[test]
    fn size_field_tree_gives_the_same_values_as_checking_every_point() {
        let border: Vec<(Vec3, f64)> = (0..5000)
            .map(|i| {
                let t = f64::from(i);
                (
                    [(t * 0.37).sin(), (t * 0.73).cos(), (t * 0.11).sin() * 0.3],
                    0.01 + 0.002 * (t % 11.0) + if i % 97 == 0 { 0.4 } else { 0.0 },
                )
            })
            .collect();
        for (gradation, max_size) in [(0.25, 0.3), (0.25, 5.0), (0.5, 0.08), (0.1, 0.01)] {
            let field = SizeField::new(border.clone(), gradation, max_size);
            assert!(matches!(field.lookup, Lookup::Tree(_)));
            for i in 0..2000 {
                let t = f64::from(i);
                let x = [
                    (t * 0.31).sin() * 3.0,
                    (t * 0.17).cos() * 3.0,
                    (t * 0.05).sin(),
                ];
                let level = border
                    .iter()
                    .map(|&(p, h)| h - gradation * distance(x, p))
                    .fold(max_size, f64::max);
                let every = border
                    .iter()
                    .map(|&(p, h)| h + gradation * distance(x, p))
                    .fold(level, f64::min);
                assert_eq!(field.at(x), every);
            }
        }
    }

    #[test]
    fn the_least_size_within_a_distance_is_below_the_sizes_there() {
        // Border points on a square, some finer and some coarser than the
        // limit, and a size region.
        let border: Vec<(Vec3, f64)> = (0..40)
            .map(|i| {
                let t = i as f64 / 40.0 * std::f64::consts::TAU;
                ([t.cos(), t.sin(), 0.0], 0.05 + 0.02 * (i % 7) as f64)
            })
            .collect();
        let region = SizeRegion {
            shape: crate::region::RegionShape::Sphere {
                center: [0.3, 0.2, 0.4],
                radius: 0.2,
            },
            size: 0.04,
        };
        for (gradation, max_size) in [(0.25, 0.3), (0.25, 0.08), (0.5, 5.0), (0.0, 0.1)] {
            for regions in [vec![], vec![region]] {
                let field =
                    SizeField::new(border.clone(), gradation, max_size).with_regions(&regions);
                for n in 0..60 {
                    let s = n as f64;
                    let x = [
                        (s * 0.37).sin() * 1.5,
                        (s * 0.61).cos() * 1.5,
                        (s * 0.23).sin(),
                    ];
                    let radius = 0.02 + 0.03 * (n % 9) as f64;
                    let least = field.least_within(x, radius);
                    assert!(least <= field.at(x) + 1e-12);
                    for m in 0..40 {
                        let t = m as f64;
                        let d = [(t * 1.1).sin(), (t * 0.7).cos(), (t * 0.3).sin()];
                        let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
                        let reach = radius * (m % 5) as f64 / 4.0;
                        let y = [0, 1, 2].map(|k| x[k] + d[k] / length * reach);
                        assert!(
                            least <= field.at(y) + 1e-12,
                            "{gradation} {max_size} {x:?} {y:?}"
                        );
                    }
                }
                // Far from the border and the region, the limit itself.
                if gradation > 0.0 && max_size < 1.0 {
                    assert_eq!(field.least_within([0.0, 0.0, 30.0], 5.0), max_size);
                }
            }
        }
    }

    /// Guide 6.3, item 3: the sizes that the edges give, found with the tree,
    /// are those of the formula for every edge.
    #[test]
    fn border_edges_give_the_same_sizes_as_checking_every_edge() {
        let at = |i: u32| {
            let t = f64::from(i) * 0.05;
            let radius = 1.0 + 0.2 * (3.0 * t).sin();
            [radius * t.cos(), radius * t.sin(), 0.1 * (2.0 * t).cos()]
        };
        // Points on a closed line: many close together, then few.
        let numbers: Vec<u32> = (0..60).chain((60..125).step_by(9)).chain([0]).collect();
        let edges: Vec<(Vec3, Vec3)> = numbers.windows(2).map(|w| (at(w[0]), at(w[1]))).collect();
        let border: Vec<(Vec3, f64)> = (0..edges.len())
            .map(|i| {
                let before = edges[(i + edges.len() - 1) % edges.len()];
                let length = |(a, b): (Vec3, Vec3)| distance(a, b);
                (edges[i].0, 0.5 * (length(before) + length(edges[i])))
            })
            .collect();
        for (gradation, max_size) in [(0.25, 0.3), (0.0, 0.3), (0.5, 0.01), (1.4, 0.3), (2.0, 0.3)]
        {
            let points_only = SizeField::new(border.clone(), gradation, max_size);
            let field =
                SizeField::new(border.clone(), gradation, max_size).with_edges(edges.clone());
            let mut raised = 0;
            for i in 0..2000 {
                let t = f64::from(i);
                let r = 1.3 * (t * 0.17).cos();
                let x = [r * (t * 0.31).cos(), r * (t * 0.31).sin(), 0.0];
                let every = (edges.iter())
                    .map(|&(a, b)| size_by_edge(x, a, b))
                    .fold(points_only.at(x), f64::max);
                assert!((field.at(x) - every).abs() < 1e-12);
                raised += u32::from(every > points_only.at(x));
            }
            assert!(raised > 0);
        }
    }

    /// Guide 6.3, item 3: on a long edge that meets fine points at its end,
    /// the size grows to the length of the edge at the middle.
    #[test]
    fn the_size_on_a_long_border_edge_follows_from_its_length() {
        let (a, b) = ([0.0; 3], [1.0, 0.0, 0.0]);
        let fine = vec![(a, 0.001), (b, 1.0)];
        let field = SizeField::new(fine, 0.25, 1.0).with_edges(vec![(a, b)]);
        assert_eq!(field.at([0.5, 0.0, 0.0]), 1.0);
        assert_eq!(field.at([0.25, 0.0, 0.0]), 0.5);
        assert_eq!(field.at(a), 0.001);
        // It falls away from the edge, and past its ends it gives nothing.
        assert!((field.at([0.5, 0.25, 0.0]) - 0.5).abs() < 1e-12);
        assert!((field.at([-0.1, 0.0, 0.0]) - 0.026).abs() < 1e-12);
    }

    #[test]
    fn a_limit_below_the_spacing_of_the_border_is_met_away_from_it_only() {
        // A border point of spacing 0.1, and a limit of 0.02.
        let field = SizeField::new(vec![([0.0; 3], 0.1)], 0.25, 0.02);
        assert_eq!(field.at([0.0; 3]), 0.1);
        assert!((field.at([0.2, 0.0, 0.0]) - 0.05).abs() < 1e-12);
        assert_eq!(field.at([1.0, 0.0, 0.0]), 0.02);
        // A finer border point nearby still lowers the size around it.
        let both = SizeField::new(vec![([0.0; 3], 0.1), ([0.1, 0.0, 0.0], 0.01)], 0.25, 0.02);
        assert_eq!(both.at([0.1, 0.0, 0.0]), 0.01);
        assert!(both.at([0.0; 3]) < 0.1);
    }
}
