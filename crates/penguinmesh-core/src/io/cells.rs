//! The cells a mesh file has, and the surface they make. The reader of a
//! format brings its cells here as [`CellKind`]s with their corners, so
//! that every format gets its surface in the same way.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::TriMesh;
use crate::math::{Vec3, norm, sub};
use crate::surface::Quads;
use crate::volume::predicates::orient;

/// A cell of a mesh file. Its corners are in the order the VTK file format
/// gives them; the reader of another format puts them in that order.
/// Which way a cell goes around does not matter (see [`surface`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    Triangle,
    Quad,
    Tetra,
    Pyramid,
    /// A prism: the triangles 0-1-2 and 3-4-5, with the edges 0-3, 1-4
    /// and 2-5.
    Wedge,
    /// The quadrilaterals 0-1-2-3 and 4-5-6-7, with the edges 0-4, 1-5,
    /// 2-6 and 3-7.
    Hexahedron,
}

impl CellKind {
    /// How many corners the cell has.
    pub fn corners(self) -> usize {
        match self {
            CellKind::Triangle => 3,
            CellKind::Quad | CellKind::Tetra => 4,
            CellKind::Pyramid => 5,
            CellKind::Wedge => 6,
            CellKind::Hexahedron => 8,
        }
    }

    /// The faces of a volume cell, by the places of their corners in the
    /// cell, going around each face; none for a triangle or quadrilateral.
    fn faces(self) -> &'static [&'static [usize]] {
        match self {
            CellKind::Triangle | CellKind::Quad => &[],
            CellKind::Tetra => &[&[0, 1, 2], &[0, 1, 3], &[1, 2, 3], &[0, 2, 3]],
            CellKind::Pyramid => &[
                &[0, 1, 2, 3],
                &[0, 1, 4],
                &[1, 2, 4],
                &[2, 3, 4],
                &[3, 0, 4],
            ],
            CellKind::Wedge => &[
                &[0, 1, 2],
                &[3, 4, 5],
                &[0, 1, 4, 3],
                &[1, 2, 5, 4],
                &[2, 0, 3, 5],
            ],
            CellKind::Hexahedron => &[
                &[0, 1, 2, 3],
                &[4, 5, 6, 7],
                &[0, 1, 5, 4],
                &[1, 2, 6, 5],
                &[2, 3, 7, 6],
                &[3, 0, 4, 7],
            ],
        }
    }

    /// Whether it is a volume cell, not a face.
    pub fn is_volume(self) -> bool {
        !self.faces().is_empty()
    }
}

/// The surface of the cells of a mesh file, with its quadrilaterals, each
/// as two of the triangles, split along its shorter diagonal (ADR 0011).
///
/// With volume cells, the surface is the faces that belong to one cell
/// only, on the points they use, in the order of the cells; the faces
/// between two cells are inside, and triangles and quadrilaterals among
/// the cells are left out. Each face goes around so that it faces out of
/// its cell: a corner of the cell off the face lies behind it, which is
/// decided exactly, whichever way the file goes around the cell.
/// Without volume cells, the triangles and quadrilaterals are the surface
/// as they are, on all the points.
pub fn surface(points: Vec<Vec3>, cells: &[(CellKind, Vec<u32>)]) -> (TriMesh, Quads) {
    let solid = cells.iter().any(|(kind, _)| kind.is_volume());
    let faces = if solid {
        outer_faces(&points, cells)
    } else {
        cells.iter().map(|(_, corners)| corners.clone()).collect()
    };
    let mut mesh = TriMesh::default();
    let mut index: Vec<u32> = (0..points.len() as u32).collect();
    if solid {
        let mut used = vec![false; points.len()];
        for &v in faces.iter().flatten() {
            used[v as usize] = true;
        }
        for (v, &p) in points.iter().enumerate() {
            if used[v] {
                index[v] = mesh.points.len() as u32;
                mesh.points.push(p);
            }
        }
    } else {
        mesh.points = points;
    }
    let mut quads = Quads::default();
    for face in &faces {
        let ids: Vec<u32> = face.iter().map(|&v| index[v as usize]).collect();
        if let [a, b, c] = ids[..] {
            mesh.triangles.push([a, b, c]);
            continue;
        }
        let c = [ids[0], ids[1], ids[2], ids[3]];
        let p = c.map(|v| mesh.points[v as usize]);
        let length = |u: usize, v: usize| norm(sub(p[u], p[v]));
        let first = mesh.triangles.len() as u32;
        if length(0, 2) <= length(1, 3) {
            mesh.triangles
                .extend([[c[0], c[1], c[2]], [c[0], c[2], c[3]]]);
        } else {
            mesh.triangles
                .extend([[c[0], c[1], c[3]], [c[1], c[2], c[3]]]);
        }
        quads.corners.push(c);
        quads.triangles.push([first, first + 1]);
    }
    (mesh, quads)
}

/// The faces of the volume cells that belong to one cell only, facing out
/// of it (see [`surface`]).
fn outer_faces(points: &[Vec3], cells: &[(CellKind, Vec<u32>)]) -> Vec<Vec<u32>> {
    let faces = |kind: CellKind, cell: &[u32]| -> Vec<Vec<u32>> {
        kind.faces()
            .iter()
            .map(|face| face.iter().map(|&k| cell[k]).collect())
            .collect()
    };
    let sorted = |face: &[u32]| {
        let mut key = face.to_vec();
        key.sort_unstable();
        key
    };
    let mut count: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
    for (kind, cell) in cells {
        for face in faces(*kind, cell) {
            *count.entry(sorted(&face)).or_default() += 1;
        }
    }
    let at = |v: u32| points[v as usize];
    let mut outer = Vec::new();
    for (kind, cell) in cells {
        for mut face in faces(*kind, cell) {
            if count[&sorted(&face)] != 1 {
                continue;
            }
            let off = cell
                .iter()
                .find(|v| !face.contains(v))
                .expect("a volume cell has a corner off each face");
            if orient(at(face[0]), at(face[1]), at(face[2]), at(*off)) == Ordering::Less {
                face.reverse();
            }
            outer.push(face);
        }
    }
    outer
}
