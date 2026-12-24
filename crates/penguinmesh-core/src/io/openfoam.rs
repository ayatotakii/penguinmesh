//! A volume mesh as OpenFOAM reads it: the files `points`, `faces`,
//! `owner`, `neighbour` and `boundary` of a `polyMesh` folder.
//!
//! OpenFOAM keeps a mesh by its faces. A face between two cells is kept
//! once, with the cell of the lower number as its owner and the other as
//! its neighbour, and goes around counterclockwise as seen from the
//! neighbour's side, so that its normal points out of the owner. These
//! faces come first, in the order of their owners and, for one owner, of
//! their neighbours. The faces of the boundary follow, those of one patch
//! together, going around counterclockwise as seen from outside the mesh.

use std::io::{BufWriter, Write};
use std::path::Path;

use super::boundary::{BoundaryGroup, cell_faces, cells_in_order, face_key};
use crate::Error;
use crate::math::Vec3;
use crate::volume::VolumeMesh;

/// A patch of the boundary: its name, its first face and how many faces
/// it has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoamPatch {
    pub name: String,
    pub start: usize,
    pub faces: usize,
}

/// A volume mesh by its faces, as OpenFOAM keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct PolyMesh {
    pub points: Vec<Vec3>,
    /// The faces between two cells, then those of the boundary.
    pub faces: Vec<Vec<u32>>,
    /// For every face, its owner.
    pub owner: Vec<u32>,
    /// For every face between two cells, its neighbour.
    pub neighbour: Vec<u32>,
    pub patches: Vec<FoamPatch>,
    pub cells: usize,
}

/// The mesh by its faces. The cells are numbered as the other formats
/// write them: tetrahedra, pyramids, prisms, hexahedra. `groups` is the
/// boundary of the mesh (see [`super::boundary::boundary_groups`]): every
/// group becomes a patch.
pub fn poly_mesh(mesh: &VolumeMesh, groups: &[BoundaryGroup]) -> Result<PolyMesh, Error> {
    // Every face of every cell, by its points; the two cells of a face
    // come next to each other, the lower first.
    let mut sides: Vec<([u32; 4], u32, Vec<u32>)> = Vec::new();
    let mut cells = 0;
    for (cell, points) in cells_in_order(mesh).enumerate() {
        cells += 1;
        for face in cell_faces(points.len()) {
            let corners: Vec<u32> = face.iter().map(|&i| points[i]).collect();
            sides.push((face_key(&corners), cell as u32, corners));
        }
    }
    sides.sort_unstable_by_key(|a| (a.0, a.1));
    let mut inner: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    // The faces of one cell only, by their points, with the cell.
    let mut outer: Vec<([u32; 4], u32)> = Vec::new();
    let mut at = 0;
    while at < sides.len() {
        let same = sides[at..]
            .iter()
            .take_while(|side| side.0 == sides[at].0)
            .count();
        match same {
            1 => outer.push((sides[at].0, sides[at].1)),
            2 => inner.push((sides[at].1, sides[at + 1].1, sides[at].2.clone())),
            _ => {
                return Err(Error::InvalidInput(
                    "a face of the volume mesh belongs to more than two cells".into(),
                ));
            }
        }
        at += same;
    }
    inner.sort_unstable_by_key(|a| (a.0, a.1));
    let mut faces = Vec::with_capacity(inner.len() + outer.len());
    let mut owner = Vec::with_capacity(inner.len() + outer.len());
    let mut neighbour = Vec::with_capacity(inner.len());
    for (own, next, corners) in inner {
        faces.push(corners);
        owner.push(own);
        neighbour.push(next);
    }
    let mut patches = Vec::new();
    for group in groups {
        patches.push(FoamPatch {
            name: group.name.clone(),
            start: faces.len(),
            faces: group.faces.len(),
        });
        for face in &group.faces {
            let key = face_key(face);
            let found = outer
                .binary_search_by(|side| side.0.cmp(&key))
                .map_err(|_| {
                    Error::InvalidInput("a face of the boundary is no face of one cell".into())
                })?;
            faces.push(face.clone());
            owner.push(outer[found].1);
        }
    }
    if faces.len() != neighbour.len() + outer.len() {
        return Err(Error::InvalidInput(
            "the groups of the boundary do not have every face of it once".into(),
        ));
    }
    Ok(PolyMesh {
        points: mesh.points.clone(),
        faces,
        owner,
        neighbour,
        patches,
        cells,
    })
}

/// The head of a file of OpenFOAM.
fn head(w: &mut impl Write, class: &str, object: &str, note: Option<&str>) -> Result<(), Error> {
    writeln!(w, "FoamFile")?;
    writeln!(w, "{{")?;
    writeln!(w, "    version     2.0;")?;
    writeln!(w, "    format      ascii;")?;
    writeln!(w, "    class       {class};")?;
    if let Some(note) = note {
        writeln!(w, "    note        \"{note}\";")?;
    }
    writeln!(w, "    location    \"constant/polyMesh\";")?;
    writeln!(w, "    object      {object};")?;
    writeln!(w, "}}")?;
    writeln!(w)?;
    Ok(())
}

impl PolyMesh {
    fn note(&self) -> String {
        format!(
            "nPoints:{}  nCells:{}  nFaces:{}  nInternalFaces:{}",
            self.points.len(),
            self.cells,
            self.faces.len(),
            self.neighbour.len()
        )
    }

    pub fn write_points(&self, mut w: impl Write) -> Result<(), Error> {
        head(&mut w, "vectorField", "points", None)?;
        writeln!(w, "{}\n(", self.points.len())?;
        for [x, y, z] in &self.points {
            writeln!(w, "({x} {y} {z})")?;
        }
        writeln!(w, ")")?;
        Ok(())
    }

    pub fn write_faces(&self, mut w: impl Write) -> Result<(), Error> {
        head(&mut w, "faceList", "faces", None)?;
        writeln!(w, "{}\n(", self.faces.len())?;
        for face in &self.faces {
            write!(w, "{}(", face.len())?;
            for (i, v) in face.iter().enumerate() {
                write!(w, "{}{v}", if i == 0 { "" } else { " " })?;
            }
            writeln!(w, ")")?;
        }
        writeln!(w, ")")?;
        Ok(())
    }

    pub fn write_owner(&self, mut w: impl Write) -> Result<(), Error> {
        head(&mut w, "labelList", "owner", Some(&self.note()))?;
        writeln!(w, "{}\n(", self.owner.len())?;
        for cell in &self.owner {
            writeln!(w, "{cell}")?;
        }
        writeln!(w, ")")?;
        Ok(())
    }

    pub fn write_neighbour(&self, mut w: impl Write) -> Result<(), Error> {
        head(&mut w, "labelList", "neighbour", Some(&self.note()))?;
        writeln!(w, "{}\n(", self.neighbour.len())?;
        for cell in &self.neighbour {
            writeln!(w, "{cell}")?;
        }
        writeln!(w, ")")?;
        Ok(())
    }

    /// The patches, each of the type `patch`: what a patch is, a wall or
    /// an inlet, is said in the case.
    pub fn write_boundary(&self, mut w: impl Write) -> Result<(), Error> {
        head(&mut w, "polyBoundaryMesh", "boundary", None)?;
        writeln!(w, "{}\n(", self.patches.len())?;
        for patch in &self.patches {
            writeln!(w, "    {}", patch.name)?;
            writeln!(w, "    {{")?;
            writeln!(w, "        type            patch;")?;
            writeln!(w, "        nFaces          {};", patch.faces)?;
            writeln!(w, "        startFace       {};", patch.start)?;
            writeln!(w, "    }}")?;
        }
        writeln!(w, ")")?;
        Ok(())
    }
}

/// Where the mesh of a case of OpenFOAM is, from the folder of the case.
pub const POLY_MESH: &str = "constant/polyMesh";

/// Write a volume mesh into the folder of a case of OpenFOAM: the five
/// files of `constant/polyMesh` in it, which is made if it is not there.
/// Nothing else of the case is written or changed.
pub fn write_openfoam(
    case: impl AsRef<Path>,
    mesh: &VolumeMesh,
    groups: &[BoundaryGroup],
) -> Result<(), Error> {
    let poly = poly_mesh(mesh, groups)?;
    let folder = case.as_ref().join(POLY_MESH);
    #[cfg(not(target_arch = "wasm32"))]
    std::fs::create_dir_all(&folder)?;
    type Part = fn(&PolyMesh, &mut dyn Write) -> Result<(), Error>;
    let parts: [(&str, Part); 5] = [
        ("points", |p, w| p.write_points(w)),
        ("faces", |p, w| p.write_faces(w)),
        ("owner", |p, w| p.write_owner(w)),
        ("neighbour", |p, w| p.write_neighbour(w)),
        ("boundary", |p, w| p.write_boundary(w)),
    ];
    for (name, write) in parts {
        let mut w = BufWriter::new(crate::files::create(folder.join(name))?);
        write(&poly, &mut w)?;
        w.flush()?;
    }
    Ok(())
}
