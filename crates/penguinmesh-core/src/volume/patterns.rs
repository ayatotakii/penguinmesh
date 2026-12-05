//! The table of ways to divide a leaf with hanging nodes into tetrahedra,
//! pyramids, prisms and hexahedra, one for each arrangement of the hanging
//! nodes [González & Lobos 2014] (theory guide "階層直交格子による体積メッシュ
//! 生成", 2.4 and 5.2 step 4; below "the guide").
//!
//! A leaf is told on the points 0, 1 and 2 along every axis: 0 and 2 are
//! its faces, 1 is halfway. The point `[x, y, z]` has the number
//! `x + 3 y + 9 z`. The middle of an edge has one 1, the middle of a face
//! two, and the middle of the leaf three.

use std::sync::OnceLock;

use super::work::QuickMap;

/// A point of a leaf (see the module).
pub(super) type Spot = [i64; 3];

/// The patterns as the report lists them (see the file).
const TABLE: &str = include_str!("patterns.txt");

/// The 24 rotations of a cube, each as where the axes go and whether they
/// are turned over: the point `p` goes to `q` with `q[to[k]] = p[k]`, or
/// `2 - p[k]` where `over[k]`. Their order is that of [`rotations`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rotation {
    to: [usize; 3],
    over: [bool; 3],
}

impl Rotation {
    fn of(&self, p: Spot) -> Spot {
        let mut q = [0; 3];
        for k in 0..3 {
            q[self.to[k]] = if self.over[k] { 2 - p[k] } else { p[k] };
        }
        q
    }
}

/// The rotations, in a set order (guide 5.2 step 4): by where x, y and z
/// go, then by which of them are turned over. Half of the 48 ways to send
/// the axes to each other are rotations; the others are mirror images.
fn rotations() -> Vec<Rotation> {
    let mut all = Vec::new();
    for to in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        // An even permutation is a rotation when an even number of axes
        // are turned over, an odd one when an odd number are.
        let odd = to == [0, 2, 1] || to == [1, 0, 2] || to == [2, 1, 0];
        for n in 0..8 {
            let over = [n & 1 == 1, n >> 1 & 1 == 1, n >> 2 == 1];
            if (over.iter().filter(|&&o| o).count() % 2 == 1) == odd {
                all.push(Rotation { to, over });
            }
        }
    }
    all
}

fn number(p: Spot) -> usize {
    (p[0] + 3 * p[1] + 9 * p[2]) as usize
}

fn spot(n: usize) -> Spot {
    [(n % 3) as i64, (n / 3 % 3) as i64, (n / 9) as i64]
}

/// Whether a point is the middle of an edge or of a face: where a hanging
/// node can be.
fn can_hang(p: Spot) -> bool {
    matches!(p.iter().filter(|&&x| x == 1).count(), 1 | 2)
}

/// The patterns, and for every arrangement of hanging nodes the pattern
/// and the rotation that takes the pattern onto it.
struct Patterns {
    cells: Vec<Vec<Vec<Spot>>>,
    rotations: Vec<Rotation>,
    /// By the hanging nodes, a bit for each by its number.
    found: QuickMap<u32, (u16, u8)>,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        let cells: Vec<Vec<Vec<Spot>>> = TABLE
            .lines()
            .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
            .map(|line| {
                line.split(';')
                    .map(|cell| {
                        cell.split_whitespace()
                            .filter_map(|n| n.parse().ok())
                            .map(spot)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let rotations = rotations();
        let mut found = QuickMap::default();
        // The first pattern, and its first rotation, that an arrangement
        // is found by (guide 5.2 step 4).
        for (p, pattern) in cells.iter().enumerate() {
            for (r, rotation) in rotations.iter().enumerate() {
                let hanging =
                    hanging_of(pattern.iter().flatten().map(|&corner| rotation.of(corner)));
                found.entry(hanging).or_insert((p as u16, r as u8));
            }
        }
        Patterns {
            cells,
            rotations,
            found,
        }
    })
}

/// The hanging nodes among points, a bit for each by its number.
pub(super) fn hanging_of(points: impl Iterator<Item = Spot>) -> u32 {
    points
        .filter(|&p| can_hang(p))
        .fold(0, |bits, p| bits | 1 << number(p))
}

/// The cells of a leaf whose hanging nodes are `hanging` (a bit for each
/// by its number): each by its corners, as a volume mesh has the corners
/// of a tetrahedron, a pyramid, a prism and a hexahedron. `None` for an
/// arrangement that is not in the table: one with the middle of a face
/// hanging and the middle of one of its edges not.
pub(super) fn cells_for(hanging: u32) -> Option<Vec<Vec<Spot>>> {
    let table = patterns();
    let &(pattern, rotation) = table.found.get(&hanging)?;
    let rotation = table.rotations[usize::from(rotation)];
    Some(
        table.cells[usize::from(pattern)]
            .iter()
            .map(|cell| cell.iter().map(|&corner| rotation.of(corner)).collect())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::super::layers::{HEXAHEDRON_FACES, PRISM_FACES, PYRAMID_FACES, TET_FACES};
    use super::*;
    use std::collections::BTreeMap;

    fn det(a: Spot, b: Spot, c: Spot, d: Spot) -> i64 {
        let [u, v, w] = [b, c, d].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
        u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])
    }

    fn faces(cell: &[Spot]) -> &'static [&'static [usize]] {
        match cell.len() {
            4 => &TET_FACES,
            5 => &PYRAMID_FACES,
            6 => &PRISM_FACES,
            _ => &HEXAHEDRON_FACES,
        }
    }

    /// Every arrangement of hanging nodes: any of the twelve edges, and of
    /// the faces those with all four of their edges.
    fn arrangements() -> Vec<u32> {
        let edges: Vec<Spot> = (0..27)
            .map(spot)
            .filter(|p| p.iter().filter(|&&x| x == 1).count() == 1)
            .collect();
        let middles: Vec<Spot> = (0..27)
            .map(spot)
            .filter(|p| p.iter().filter(|&&x| x == 1).count() == 2)
            .collect();
        let mut all = Vec::new();
        for chosen in 1u32..1 << 12 {
            let hanging = hanging_of((0..12).filter(|k| chosen >> k & 1 == 1).map(|k| edges[k]));
            // The faces whose four edges all have their middles hanging.
            let full: Vec<Spot> = (middles.iter().copied())
                .filter(|m| {
                    (0..3).filter(|&k| m[k] == 1).all(|k| {
                        [0, 2].iter().all(|&end| {
                            let mut edge = *m;
                            edge[k] = end;
                            hanging >> number(edge) & 1 == 1
                        })
                    })
                })
                .collect();
            for with in 0u32..1 << full.len() {
                let more = hanging_of(
                    (0..full.len())
                        .filter(|k| with >> k & 1 == 1)
                        .map(|k| full[k]),
                );
                all.push(hanging | more);
            }
        }
        all
    }

    // The guide, 5.5: each of the 6209 arrangements of hanging nodes is a
    // pattern of the table, rotated; its cells are positive, fill the leaf
    // without gaps or overlaps, and divide its faces as the guide (2.4)
    // tells, which is by the hanging nodes of the face alone.
    #[test]
    fn every_arrangement_of_hanging_nodes_has_cells_that_fill_the_leaf() {
        assert_eq!(patterns().cells.len(), 325);
        assert_eq!(rotations().len(), 24);
        let all = arrangements();
        assert_eq!(all.len(), 6209);
        // How a face is divided, by the axis it is across and its hanging
        // nodes: the pieces on it, each by its corners in the plane of the
        // face.
        type Flat = Vec<[i64; 2]>;
        let mut divided: BTreeMap<(usize, Flat), Vec<Flat>> = BTreeMap::new();
        for &hanging in &all {
            let cells = cells_for(hanging).expect("in the table");
            assert_eq!(hanging_of(cells.iter().flatten().copied()), hanging);
            let mut volume = 0;
            // The faces, by their corners: one cell alone has a face on a
            // face of the leaf, two have one inside.
            let mut shared: BTreeMap<Vec<Spot>, Vec<Vec<Spot>>> = BTreeMap::new();
            for cell in &cells {
                for face in faces(cell) {
                    // Each face is flat and faces out: the cell is positive
                    // at every corner.
                    let [a, b, c] = [0, 1, 2].map(|k| cell[face[k]]);
                    for (k, &other) in cell.iter().enumerate() {
                        let side = det(a, b, c, other);
                        assert!(if face.contains(&k) {
                            side == 0
                        } else {
                            side < 0
                        });
                    }
                    let corners: Vec<Spot> = face.iter().map(|&k| cell[k]).collect();
                    let mut key = corners.clone();
                    key.sort_unstable();
                    shared.entry(key).or_default().push(corners);
                    // Six times the volume, as tetrahedra from the first
                    // corner to the triangles of the faces away from it.
                    if !face.contains(&0) {
                        for k in 1..face.len() - 1 {
                            volume -= det(cell[face[0]], cell[face[k]], cell[face[k + 1]], cell[0]);
                        }
                    }
                }
            }
            assert_eq!(volume, 6 * 8, "the cells fill the leaf");
            let mut pieces: BTreeMap<(usize, i64), Vec<Flat>> = BTreeMap::new();
            for (key, of) in &shared {
                let across =
                    (0..3).find(|&k| key[0][k] != 1 && key.iter().all(|p| p[k] == key[0][k]));
                match (across, of.len()) {
                    (Some(axis), 1) => {
                        let piece = key.iter().map(|p| [p[(axis + 1) % 3], p[(axis + 2) % 3]]);
                        pieces
                            .entry((axis, key[0][axis]))
                            .or_default()
                            .push(piece.collect());
                    }
                    (None, 2) => {
                        // The same face, going around the other way.
                        let (a, b) = (&of[0], &of[1]);
                        let at = b.iter().position(|p| *p == a[0]).expect("the same corners");
                        let n = a.len();
                        assert!((0..n).all(|k| a[k] == b[(at + n - k) % n]));
                    }
                    _ => panic!("a face has {} cells", of.len()),
                }
            }
            assert_eq!(pieces.len(), 6);
            for ((axis, side), mut pieces) in pieces {
                let mut hang: Flat = (0..27)
                    .map(spot)
                    .filter(|p| p[axis] == side && hanging >> number(*p) & 1 == 1)
                    .map(|p| [p[(axis + 1) % 3], p[(axis + 2) % 3]])
                    .collect();
                hang.sort_unstable();
                pieces.sort_unstable();
                // A face is divided by its hanging nodes alone, whatever
                // the leaf and whichever of its sides the face is: the
                // leaf across it divides it alike.
                let seen = divided
                    .entry((axis, hang))
                    .or_insert_with(|| pieces.clone());
                assert_eq!(*seen, pieces);
            }
        }
        // For each axis: without hanging nodes, with the middle and all
        // four edges, and with any of the edges alone.
        assert_eq!(divided.len(), 3 * (1 + 1 + 15));
        for ((_, hang), pieces) in &divided {
            let quads = pieces.iter().filter(|piece| piece.len() == 4).count();
            let wanted = match hang.len() {
                0 => (1, 1),
                1 => (3, 0),
                // Next to each other, or across from each other.
                2 if hang[0][0] != hang[1][0] && hang[0][1] != hang[1][1] => (4, 0),
                2 => (2, 2),
                3 => (4, 1),
                4 => (5, 1),
                _ => (4, 4),
            };
            assert_eq!((pieces.len(), quads), wanted, "{hang:?}");
        }
    }

    // The angles between the faces of the cells are within the bounds of
    // the guide (4.2, G9), and reach them.
    #[test]
    fn the_angles_of_the_cells_are_within_their_bounds() {
        let (mut least, mut most) = (f64::INFINITY, 0.0f64);
        for pattern in &patterns().cells {
            for cell in pattern {
                let faces = faces(cell);
                for (i, f) in faces.iter().enumerate() {
                    for g in &faces[i + 1..] {
                        if f.iter().filter(|k| g.contains(k)).count() != 2 {
                            continue;
                        }
                        let normal = |face: &[usize]| {
                            let [a, b, c] = [0, 1, 2].map(|k| cell[face[k]]);
                            let (u, v) = (
                                [0, 1, 2].map(|k| (b[k] - a[k]) as f64),
                                [0, 1, 2].map(|k| (c[k] - a[k]) as f64),
                            );
                            [
                                u[1] * v[2] - u[2] * v[1],
                                u[2] * v[0] - u[0] * v[2],
                                u[0] * v[1] - u[1] * v[0],
                            ]
                        };
                        let (m, n) = (normal(f), normal(g));
                        let dot =
                            |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                        let angle = (-dot(m, n) / (dot(m, m) * dot(n, n)).sqrt())
                            .clamp(-1.0, 1.0)
                            .acos()
                            .to_degrees();
                        least = least.min(angle);
                        most = most.max(angle);
                    }
                }
            }
        }
        assert!((least - (20.0f64 / 21.0).sqrt().acos().to_degrees()).abs() < 1e-9);
        assert!((most - (180.0 - (6.0f64 / 7.0).sqrt().acos().to_degrees())).abs() < 1e-9);
    }
}
