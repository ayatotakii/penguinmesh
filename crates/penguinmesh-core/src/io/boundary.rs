//! The boundary of a volume mesh in named groups, and the formats that
//! need it: the native format of SU2, and OBJ with a group for every part
//! of the boundary.

use std::io::Write;

use crate::Error;
use crate::math::Vec3;
use crate::surface::SurfaceMesh;
use crate::volume::{OuterBox, VolumeMesh};

/// The faces of the boundary of a volume mesh that have one name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryGroup {
    /// Letters, digits, `_`, `-` and `.` only (see [`group_name`]).
    pub name: String,
    /// Triangles and quadrilaterals by their points in the volume mesh,
    /// going around counterclockwise as seen from outside the mesh.
    pub faces: Vec<Vec<u32>>,
}

/// The names of the faces of an outer box, by axis, the lower first.
pub const BOX_FACES: [[&str; 2]; 3] = [["xmin", "xmax"], ["ymin", "ymax"], ["zmin", "zmax"]];

/// The name of the faces of the boundary that lie neither on the surface
/// mesh nor on a face of the outer box. A mesh that has the required
/// properties has none.
pub const OTHER_FACES: &str = "other";

/// A name as the formats take it: every character that is not a letter, a
/// digit, `_`, `-` or `.` becomes `_`, since a blank ends a name in both.
/// An empty name becomes `_`.
pub fn group_name(name: &str) -> String {
    let name: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.is_empty() {
        "_".to_string()
    } else {
        name
    }
}

/// The cells of a volume mesh with their points in the order of VTK,
/// which SU2 has too: tetrahedra, pyramids, prisms, hexahedra, as a `.vtk`
/// file has them (see [`super::vtk::write_vtk_cells_with_field`]).
pub(crate) fn cells_in_order(mesh: &VolumeMesh) -> impl Iterator<Item = Vec<u32>> + '_ {
    let tets = (mesh.tets.iter().chain(&mesh.layer_tets)).map(|&[a, b, c, d]| vec![b, a, c, d]);
    let pyramids = (mesh.pyramids.iter().chain(&mesh.layer_pyramids))
        .map(|&[a, b, c, d, apex]| vec![a, d, c, b, apex]);
    let prisms = mesh.prisms.iter().map(|p| p.to_vec());
    let hexahedra =
        (mesh.hexahedra.iter()).map(|&[a, b, c, d, e, f, g, h]| vec![a, d, c, b, e, h, g, f]);
    tets.chain(pyramids).chain(prisms).chain(hexahedra)
}

/// The faces of a cell with its points in the order of VTK, each going
/// around counterclockwise as seen from outside the cell.
pub(crate) fn cell_faces(points: usize) -> &'static [&'static [usize]] {
    match points {
        4 => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[0, 3, 2]],
        5 => &[
            &[0, 3, 2, 1],
            &[0, 1, 4],
            &[1, 2, 4],
            &[2, 3, 4],
            &[3, 0, 4],
        ],
        6 => &[
            &[0, 1, 2],
            &[3, 5, 4],
            &[0, 3, 4, 1],
            &[1, 4, 5, 2],
            &[2, 5, 3, 0],
        ],
        _ => &[
            &[0, 3, 2, 1],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ],
    }
}

/// The points of a face in order, for telling two faces of the same
/// points apart from others: a triangle has `u32::MAX` last.
pub(crate) fn face_key(corners: &[u32]) -> [u32; 4] {
    let mut key = [u32::MAX; 4];
    key[..corners.len()].copy_from_slice(corners);
    key.sort_unstable();
    key
}

/// The boundary of a volume mesh in groups: the faces that belong to one
/// cell only. A face of the surface mesh the volume mesh was made from is
/// of the group `name_of` gives for its patch; a face whose points all lie
/// in a face of the outer box is of that face of the box (see
/// [`BOX_FACES`]); any other is of [`OTHER_FACES`].
///
/// The groups of the surface come first, in the order of the least patch
/// of each, then the faces of the box, then the others; a group without
/// faces is left out. The faces of a group are in the order of the cells
/// they belong to.
pub fn boundary_groups(
    mesh: &VolumeMesh,
    surface: &SurfaceMesh,
    name_of: &dyn Fn(u32) -> String,
    outer_box: Option<&OuterBox>,
) -> Vec<BoundaryGroup> {
    // Every face of every cell, by its points in order; those there once
    // are the boundary.
    let mut all: Vec<([u32; 4], [u32; 4])> = Vec::new();
    for cell in cells_in_order(mesh) {
        for face in cell_faces(cell.len()) {
            let mut corners = [u32::MAX; 4];
            for (slot, &k) in corners.iter_mut().zip(face.iter()) {
                *slot = cell[k];
            }
            let n = face.len();
            all.push((face_key(&corners[..n]), corners));
        }
    }
    // The order of the cells is kept among the faces that are left.
    let mut order: Vec<u32> = (0..all.len() as u32).collect();
    order.sort_unstable_by_key(|&i| (all[i as usize].0, i));
    let mut once: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let key = all[order[i] as usize].0;
        let mut j = i + 1;
        while j < order.len() && all[order[j] as usize].0 == key {
            j += 1;
        }
        if j == i + 1 {
            once.push(order[i]);
        }
        i = j;
    }
    once.sort_unstable();

    // The faces of the surface mesh, with their patches.
    let faces = surface.faces();
    let patches = surface.face_patches(&faces);
    let mut on_surface: Vec<([u32; 4], u32)> = faces
        .iter()
        .zip(&patches)
        .map(|(face, &patch)| {
            let key = match *face {
                crate::surface::Face::Triangle(t) => face_key(&surface.mesh.triangles[t as usize]),
                crate::surface::Face::Quad(q) => face_key(&surface.quads.corners[q as usize]),
            };
            (key, patch)
        })
        .collect();
    on_surface.sort_unstable();
    // The names of the patches, each asked for once, and the least patch
    // of every name.
    let mut names: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
    for &patch in &patches {
        names
            .entry(patch)
            .or_insert_with(|| group_name(&name_of(patch)));
    }
    let mut groups: Vec<BoundaryGroup> = Vec::new();
    let mut place: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for name in names.values() {
        if !place.contains_key(name) {
            place.insert(name.clone(), groups.len());
            groups.push(BoundaryGroup {
                name: name.clone(),
                faces: Vec::new(),
            });
        }
    }
    let first_of_box = groups.len();
    let sides = outer_box.map(|outer| [outer.min, outer.far()]);
    for names in BOX_FACES {
        for name in names {
            groups.push(BoundaryGroup {
                name: name.to_string(),
                faces: Vec::new(),
            });
        }
    }
    let other = groups.len();
    groups.push(BoundaryGroup {
        name: OTHER_FACES.to_string(),
        faces: Vec::new(),
    });
    for i in once {
        let (key, corners) = all[i as usize];
        let n = if corners[3] == u32::MAX { 3 } else { 4 };
        let corners = &corners[..n];
        let at = on_surface.partition_point(|entry| entry.0 < key);
        let group = match on_surface.get(at).filter(|entry| entry.0 == key) {
            Some(&(_, patch)) => place[&names[&patch]],
            None => sides
                .and_then(|sides| {
                    (0..3).find_map(|axis| {
                        (0..2).find_map(|side| {
                            (corners.iter())
                                .all(|&v| mesh.points[v as usize][axis] == sides[side][axis])
                                .then_some(first_of_box + 2 * axis + side)
                        })
                    })
                })
                .unwrap_or(other),
        };
        groups[group].faces.push(corners.to_vec());
    }
    groups.retain(|group| !group.faces.is_empty());
    groups
}

/// Write a volume mesh in the native format of SU2 (`.su2`): its cells,
/// its points, and a marker for every group of the boundary. SU2 numbers
/// the kinds of elements and orders their points as VTK does.
pub fn write_su2(
    mut w: impl Write,
    mesh: &VolumeMesh,
    groups: &[BoundaryGroup],
) -> Result<(), Error> {
    let count = mesh.tets.len()
        + mesh.layer_tets.len()
        + mesh.pyramids.len()
        + mesh.layer_pyramids.len()
        + mesh.prisms.len()
        + mesh.hexahedra.len();
    writeln!(w, "NDIME= 3")?;
    writeln!(w, "NELEM= {count}")?;
    for cell in cells_in_order(mesh) {
        let kind = match cell.len() {
            4 => 10,
            5 => 14,
            6 => 13,
            _ => 12,
        };
        write!(w, "{kind}")?;
        for v in cell {
            write!(w, " {v}")?;
        }
        writeln!(w)?;
    }
    writeln!(w, "NPOIN= {}", mesh.points.len())?;
    for [x, y, z] in &mesh.points {
        writeln!(w, "{x} {y} {z}")?;
    }
    writeln!(w, "NMARK= {}", groups.len())?;
    for group in groups {
        writeln!(w, "MARKER_TAG= {}", group.name)?;
        writeln!(w, "MARKER_ELEMS= {}", group.faces.len())?;
        for face in &group.faces {
            write!(w, "{}", if face.len() == 3 { 5 } else { 9 })?;
            for v in face {
                write!(w, " {v}")?;
            }
            writeln!(w)?;
        }
    }
    Ok(())
}

/// Write the boundary of a volume mesh as OBJ, with a group (`g`) for
/// every group of the boundary: the points of the boundary alone, numbered
/// anew in the order of the volume mesh, and the faces as triangles and
/// quadrilaterals, going around counterclockwise as seen from outside the
/// mesh.
pub fn write_boundary_obj(
    mut w: impl Write,
    points: &[Vec3],
    groups: &[BoundaryGroup],
) -> Result<(), Error> {
    let mut number = vec![0u32; points.len()];
    for v in groups.iter().flat_map(|group| group.faces.iter().flatten()) {
        number[*v as usize] = 1;
    }
    writeln!(w, "# PenguinMesh boundary of a volume mesh")?;
    let mut next = 0;
    for (v, [x, y, z]) in points.iter().enumerate() {
        if number[v] == 1 {
            next += 1;
            number[v] = next;
            writeln!(w, "v {x} {y} {z}")?;
        }
    }
    for group in groups {
        writeln!(w, "g {}", group.name)?;
        for face in &group.faces {
            write!(w, "f")?;
            for &v in face {
                write!(w, " {}", number[v as usize])?;
            }
            writeln!(w)?;
        }
    }
    Ok(())
}
