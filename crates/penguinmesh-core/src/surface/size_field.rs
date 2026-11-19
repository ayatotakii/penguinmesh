//! The size field of a patch (guide 6.3) and the borders it follows from.

use std::collections::BTreeSet;

use super::SurfaceOptions;
use super::working_mesh::{EdgeKey, distance, key};
use crate::math::Vec3;

/// The size field of a patch (guide 6.3): the target edge length at a
/// point follows from the spacing of the fixed points on the border of the
/// patch. Away from them it changes at the rate `gradation` towards
/// `max_size`: it grows from a border that is finer, and it falls from a
/// border that is coarser.
pub(crate) struct SizeField {
    /// Position and spacing of the points on the border.
    pub(super) border: Vec<(Vec3, f64)>,
    pub(super) gradation: f64,
    pub(crate) max_size: f64,
    /// The size where no border point reaches.
    pub(super) far: f64,
    /// Border points finer than the size can get anywhere, sorted into the
    /// cells of a grid: they lower the size around them. A point with
    /// spacing `h` matters only within the distance `(top - h) /
    /// gradation`, `top` being the largest size there is; the cells are at
    /// least as wide as the largest such distance, so only the cell of `x`
    /// and its neighbours need to be looked at. `None` when no point can
    /// matter.
    pub(super) grid: Option<Grid>,
    /// Border points coarser than `max_size`: they raise the size around
    /// them, within the distance `(h - max_size) / gradation`.
    pub(super) coarse: Option<Grid>,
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
/// Most cells of the grid of a size field; wider cells are used rather
/// than more.
pub(super) const MAX_GRID_CELLS: usize = 1 << 21;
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
        let count = |cell: f64| [0, 1, 2].map(|k| ((max[k] - min[k]) / cell).floor() as usize + 1);
        while count(cell).iter().map(|&n| n as f64).product::<f64>() > MAX_GRID_CELLS as f64 {
            cell *= 2.0;
        }
        let cells = count(cell);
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
        let centre = self.coordinates(p);
        let range =
            |k: usize| (centre[k] - 1).max(0)..=(centre[k] + 1).min(self.cells[k] as i64 - 1);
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
impl SizeField {
    pub(crate) fn new(border: Vec<(Vec3, f64)>, gradation: f64, max_size: f64) -> Self {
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
        let grid = grid_of(numbered(&|h| h < top), (top - smallest) / gradation);
        let coarse = grid_of(
            numbered(&|h| h > max_size),
            (largest - max_size) / gradation,
        );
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
            border,
            gradation,
            max_size,
            grid,
            coarse,
        }
    }

    pub(crate) fn at(&self, x: Vec3) -> f64 {
        if self.gradation == 0.0 {
            return self.far;
        }
        // Next to a border coarser than the limit, the size falls from the
        // spacing of the border to the limit.
        let mut level = self.max_size;
        if let Some(coarse) = &self.coarse {
            coarse.near(x, |i| {
                let (p, h) = self.border[i as usize];
                level = level.max(h - self.gradation * distance(x, p));
            });
        }
        // Finer border points lower it around them.
        let mut size = level;
        if let Some(grid) = &self.grid {
            grid.near(x, |i| {
                let (p, h) = self.border[i as usize];
                size = size.min(h + self.gradation * distance(x, p));
            });
        }
        size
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
/// The size fields of all patches (guide 6.3, items 1 and 2): every point
/// on a boundary edge gets the mean length of the boundary edges at it,
/// and counts for the patches it touches.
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
    for &(triangle, patch) in triangles {
        for v in triangle {
            if count[v as usize] > 0 {
                touching.insert((patch, v));
            }
        }
    }
    let mut border: Vec<Vec<(Vec3, f64)>> = vec![Vec::new(); patches];
    for (patch, v) in touching {
        let spacing = total[v as usize] / f64::from(count[v as usize]);
        border[patch as usize].push((points[v as usize], spacing));
    }
    border
        .into_iter()
        .enumerate()
        .map(|(patch, border)| {
            SizeField::new(border, options.gradation, options.max_size_of(patch))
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
