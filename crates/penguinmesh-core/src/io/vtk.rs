//! Legacy VTK (`.vtk`) files, readable by ParaView: writing surfaces and
//! lines, and reading surfaces, also the surfaces of volume meshes.

use std::io::Write;

use super::cells::{CellKind, surface};
use crate::math::Vec3;
use crate::surface::Quads;
use crate::{Error, TriMesh};

/// One scalar value per cell (triangle or line), written as VTK cell data.
pub struct CellData<'a> {
    /// Array name shown in ParaView. Must not contain whitespace.
    pub name: &'a str,
    pub values: &'a [f64],
}

/// How the numbers of a VTK file are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VtkEncoding {
    /// Text: easy to read and compare, large and slow for big meshes.
    Ascii,
    /// Big-endian binary numbers: small and fast.
    #[default]
    Binary,
}

/// Cell type of a triangle in VTK.
const VTK_TRIANGLE: i32 = 5;
/// Cell type of a quadrilateral in VTK.
const VTK_QUAD: i32 = 9;

/// Write a surface mesh as a legacy VTK unstructured grid.
pub fn write_vtk(
    w: impl Write,
    mesh: &TriMesh,
    cell_data: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let faces: Vec<&[u32]> = mesh.triangles.iter().map(|t| t.as_slice()).collect();
    write_vtk_faces(w, &mesh.points, &faces, cell_data, encoding)
}

/// Write a surface of triangles and quadrilaterals as a legacy VTK
/// unstructured grid: a face of three points is a triangle cell, one of
/// four a quadrilateral cell. The points of a face go around it.
pub fn write_vtk_faces(
    mut w: impl Write,
    points: &[Vec3],
    faces: &[&[u32]],
    cell_data: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    if let Some(face) = faces.iter().find(|f| !matches!(f.len(), 3 | 4)) {
        return Err(Error::InvalidInput(format!(
            "a face of {} is neither a triangle nor a quadrilateral",
            crate::words::count(face.len(), "point")
        )));
    }
    let cells = faces.len();
    check_cell_data(cell_data, cells)?;
    let binary = encoding == VtkEncoding::Binary;
    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "PenguinMesh surface")?;
    writeln!(w, "{}", if binary { "BINARY" } else { "ASCII" })?;
    writeln!(w, "DATASET UNSTRUCTURED_GRID")?;
    writeln!(w, "POINTS {} double", points.len())?;
    if binary {
        let values: Vec<f64> = points.iter().flatten().copied().collect();
        write_f64(&mut w, &values)?;
    } else {
        for [x, y, z] in points {
            writeln!(w, "{x} {y} {z}")?;
        }
    }
    let size: usize = faces.iter().map(|f| f.len() + 1).sum();
    writeln!(w, "CELLS {cells} {size}")?;
    if binary {
        let mut values = Vec::with_capacity(size);
        for face in faces {
            values.push(face.len() as i32);
            values.extend(face.iter().map(|&v| v as i32));
        }
        write_i32(&mut w, &values)?;
    } else {
        for face in faces {
            let ids: Vec<String> = face.iter().map(u32::to_string).collect();
            writeln!(w, "{} {}", face.len(), ids.join(" "))?;
        }
    }
    let kind = |face: &&[u32]| {
        if face.len() == 3 {
            VTK_TRIANGLE
        } else {
            VTK_QUAD
        }
    };
    writeln!(w, "CELL_TYPES {cells}")?;
    if binary {
        write_i32(&mut w, &faces.iter().map(kind).collect::<Vec<i32>>())?;
    } else {
        for face in faces {
            writeln!(w, "{}", kind(face))?;
        }
    }
    if cell_data.is_empty() {
        return Ok(());
    }
    writeln!(w, "CELL_DATA {cells}")?;
    for data in cell_data {
        writeln!(w, "SCALARS {} double 1", data.name)?;
        writeln!(w, "LOOKUP_TABLE default")?;
        if binary {
            write_f64(&mut w, data.values)?;
        } else {
            for v in data.values {
                writeln!(w, "{v}")?;
            }
        }
    }
    Ok(())
}

/// Cell types of a tetrahedron, a pyramid, a prism and a hexahedron in VTK.
const VTK_TETRA: i32 = 10;
const VTK_PYRAMID: i32 = 14;
const VTK_WEDGE: i32 = 13;
const VTK_HEXAHEDRON: i32 = 12;

/// The cells of a volume mesh, each kind positive as the volume mesh has
/// it (see `VolumeMesh`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VolumeCells<'a> {
    pub tets: &'a [[u32; 4]],
    pub pyramids: &'a [[u32; 5]],
    pub prisms: &'a [[u32; 6]],
    pub hexahedra: &'a [[u32; 8]],
}

impl VolumeCells<'_> {
    pub fn len(&self) -> usize {
        self.tets.len() + self.pyramids.len() + self.prisms.len() + self.hexahedra.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Write tetrahedra and, after them, pyramids, prisms and hexahedra as a
/// legacy VTK unstructured grid. The cell data has a value for every cell,
/// in this order of the kinds.
pub fn write_vtk_cells(
    w: impl Write,
    points: &[Vec3],
    cells: VolumeCells,
    cell_data: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    write_vtk_cells_with_field(w, points, cells, cell_data, &[], encoding)
}

/// As [`write_vtk_cells`], with field data: values of the whole mesh, each
/// array by its name, written before the points.
pub fn write_vtk_cells_with_field(
    mut w: impl Write,
    points: &[Vec3],
    cells: VolumeCells,
    cell_data: &[CellData],
    field: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let count = cells.len();
    check_cell_data(cell_data, count)?;
    let binary = encoding == VtkEncoding::Binary;
    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "PenguinMesh volume")?;
    writeln!(w, "{}", if binary { "BINARY" } else { "ASCII" })?;
    writeln!(w, "DATASET UNSTRUCTURED_GRID")?;
    if !field.is_empty() {
        writeln!(w, "FIELD FieldData {}", field.len())?;
        for array in field {
            writeln!(w, "{} {} 1 double", array.name, array.values.len())?;
            if binary {
                write_f64(&mut w, array.values)?;
            } else {
                let words: Vec<String> = array.values.iter().map(f64::to_string).collect();
                writeln!(w, "{}", words.join(" "))?;
            }
        }
    }
    writeln!(w, "POINTS {} double", points.len())?;
    if binary {
        let values: Vec<f64> = points.iter().flatten().copied().collect();
        write_f64(&mut w, &values)?;
    } else {
        for [x, y, z] in points {
            writeln!(w, "{x} {y} {z}")?;
        }
    }
    // VTK counts the corners of a tetrahedron, those of the base of a
    // pyramid, and those of the two faces of a hexahedron the other way
    // around. A prism it counts as the volume mesh does.
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(count);
    rows.extend(cells.tets.iter().map(|&[a, b, c, d]| vec![b, a, c, d]));
    rows.extend(
        cells
            .pyramids
            .iter()
            .map(|&[a, b, c, d, apex]| vec![a, d, c, b, apex]),
    );
    rows.extend(cells.prisms.iter().map(|p| p.to_vec()));
    rows.extend(
        cells
            .hexahedra
            .iter()
            .map(|&[a, b, c, d, e, f, g, h]| vec![a, d, c, b, e, h, g, f]),
    );
    let size: usize = rows.iter().map(|row| row.len() + 1).sum();
    writeln!(w, "CELLS {count} {size}")?;
    if binary {
        let mut values = Vec::with_capacity(size);
        for row in &rows {
            values.push(row.len() as i32);
            values.extend(row.iter().map(|&v| v as i32));
        }
        write_i32(&mut w, &values)?;
    } else {
        for row in &rows {
            let corners: Vec<String> = row.iter().map(u32::to_string).collect();
            writeln!(w, "{} {}", row.len(), corners.join(" "))?;
        }
    }
    writeln!(w, "CELL_TYPES {count}")?;
    let types = [
        (VTK_TETRA, cells.tets.len()),
        (VTK_PYRAMID, cells.pyramids.len()),
        (VTK_WEDGE, cells.prisms.len()),
        (VTK_HEXAHEDRON, cells.hexahedra.len()),
    ]
    .into_iter()
    .flat_map(|(kind, n)| std::iter::repeat_n(kind, n));
    if binary {
        write_i32(&mut w, &types.collect::<Vec<_>>())?;
    } else {
        for kind in types {
            writeln!(w, "{kind}")?;
        }
    }
    if cell_data.is_empty() {
        return Ok(());
    }
    writeln!(w, "CELL_DATA {count}")?;
    for data in cell_data {
        writeln!(w, "SCALARS {} double 1", data.name)?;
        writeln!(w, "LOOKUP_TABLE default")?;
        if binary {
            write_f64(&mut w, data.values)?;
        } else {
            for v in data.values {
                writeln!(w, "{v}")?;
            }
        }
    }
    Ok(())
}

/// Binary numbers followed by a line end, as legacy VTK expects.
fn write_f64(w: &mut impl Write, values: &[f64]) -> Result<(), Error> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
    w.write_all(&bytes)?;
    writeln!(w)?;
    Ok(())
}

fn write_i32(w: &mut impl Write, values: &[i32]) -> Result<(), Error> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
    w.write_all(&bytes)?;
    writeln!(w)?;
    Ok(())
}

/// A surface read from a VTK file, with its cell data by name.
#[derive(Debug, Clone, PartialEq)]
pub struct VtkSurface {
    /// The cells as triangles: a quadrilateral cell is two triangles, split
    /// along its shorter diagonal.
    pub mesh: TriMesh,
    /// The quadrilateral cells, with the two triangles of `mesh` each is.
    pub quads: Quads,
    /// One value for every cell of the file.
    pub cell_data: Vec<(String, Vec<f64>)>,
}

/// Read a legacy VTK unstructured grid, ASCII or binary, as a surface.
///
/// A grid of triangles and quadrilaterals, as [`write_vtk_faces`] writes
/// it, is the surface as it is, with its scalar cell data. A grid with
/// tetrahedra, pyramids, prisms (wedges) or hexahedra is a volume mesh: its
/// surface is the faces that belong to one cell only, facing out of it, on
/// the points they use; the faces between two cells are inside, and the
/// cell data, which belongs to the cells, is left out. Vertices and lines
/// are left out, and so is what follows the cells that is not cell data.
pub fn read_vtk(bytes: &[u8]) -> Result<VtkSurface, Error> {
    let VtkCells {
        points,
        cells: kinds,
        mut cell_data,
        left_out,
        ..
    } = read_vtk_cells(bytes)?;
    // The cell data belongs to the cells: it goes with the surface only
    // where the cells are its faces.
    if left_out || kinds.iter().any(|(kind, _)| kind.is_volume()) {
        cell_data.clear();
    }
    let (mesh, quads) = surface(points, &kinds);
    Ok(VtkSurface {
        mesh,
        quads,
        cell_data,
    })
}

/// The points and the cells of a legacy VTK unstructured grid, with its
/// scalar cell data by name, one value for every cell of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct VtkCells {
    pub points: Vec<Vec3>,
    /// The cells, but for vertices and lines.
    pub cells: Vec<(CellKind, Vec<u32>)>,
    pub cell_data: Vec<(String, Vec<f64>)>,
    /// The values of the whole mesh, each array by its name.
    pub field_data: Vec<(String, Vec<f64>)>,
    /// Whether vertices or lines were left out of `cells`.
    pub left_out: bool,
}

/// Read a legacy VTK unstructured grid, ASCII or binary: its points, its
/// cells (but for vertices and lines) and its scalar cell data. What
/// follows the cells that is not cell data is left out.
pub fn read_vtk_cells(bytes: &[u8]) -> Result<VtkCells, Error> {
    let mut r = VtkReader { bytes, at: 0 };
    let bad = |what: String| Error::Format(format!("VTK: {what}"));
    if !r.line()?.starts_with("# vtk DataFile") {
        return Err(bad("not a legacy VTK file".into()));
    }
    r.line()?; // title
    let binary = match r.line()?.trim() {
        "ASCII" => false,
        "BINARY" => true,
        other => return Err(bad(format!("unknown encoding '{other}'"))),
    };
    if r.line()?.trim() != "DATASET UNSTRUCTURED_GRID" {
        return Err(bad("only unstructured grids are read".into()));
    }
    let mut points: Vec<Vec3> = Vec::new();
    let mut cells: Vec<Vec<u32>> = Vec::new();
    let mut types: Vec<i64> = Vec::new();
    let mut cell_data = Vec::new();
    let mut field_data = Vec::new();
    while let Some(line) = r.next_line()? {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["FIELD", _, n] => {
                for _ in 0..number::<usize>(n)? {
                    let header = r.line()?;
                    let parts: Vec<&str> = header.split_whitespace().collect();
                    let [name, components, tuples, kind] = parts[..] else {
                        return Err(bad(format!("cannot read the field array '{header}'")));
                    };
                    let count = times(number(components)?, number(tuples)?)?;
                    let values = r.reals(count, kind, binary)?;
                    field_data.push((name.to_string(), values));
                }
            }
            [] => {}
            ["POINTS", n, kind] => {
                let n: usize = number(n)?;
                let values = r.reals(times(3, n)?, kind, binary)?;
                points = values.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
            }
            ["CELLS", n, size] => {
                let n: usize = number(n)?;
                let values = r.integers(number(size)?, binary)?;
                let mut at = 0;
                while at < values.len() {
                    let corners = usize::try_from(values[at])
                        .map_err(|_| bad("a cell has no corners".into()))?;
                    let cell = values
                        .get(at + 1..at + 1 + corners)
                        .ok_or_else(|| bad("a cell is cut short".into()))?;
                    let ids = cell
                        .iter()
                        .map(|&i| {
                            u32::try_from(i)
                                .ok()
                                .filter(|&p| (p as usize) < points.len())
                                .ok_or_else(|| bad(format!("there is no point {i}")))
                        })
                        .collect::<Result<Vec<u32>, _>>()?;
                    cells.push(ids);
                    at += corners + 1;
                }
                if cells.len() != n {
                    return Err(bad("the cells are missing".into()));
                }
            }
            ["CELL_TYPES", n] => {
                types = r.integers(number(n)?, binary)?;
                if types.len() != cells.len() {
                    return Err(bad("the cell types are not those of the cells".into()));
                }
            }
            ["CELL_DATA", n] => {
                if number::<usize>(n)? != cells.len() {
                    return Err(bad("cell data for another number of cells".into()));
                }
            }
            ["SCALARS", name, kind, rest @ ..] => {
                if !matches!(rest, [] | ["1"]) {
                    return Err(bad(format!("'{name}' has more than one value per cell")));
                }
                let name = name.to_string();
                if r.line()?.split_whitespace().next() != Some("LOOKUP_TABLE") {
                    return Err(bad(format!("'{name}' has no lookup table")));
                }
                let values = r.reals(cells.len(), kind, binary)?;
                cell_data.push((name, values));
            }
            // What follows the cells and is not read, as point data.
            _ if !types.is_empty() => break,
            other => return Err(bad(format!("cannot read '{}'", other.join(" ")))),
        }
    }
    if types.len() != cells.len() {
        return Err(bad("the cell types are missing".into()));
    }
    // The cells as the surface takes them; vertices and lines are left
    // out.
    let mut kinds = Vec::with_capacity(cells.len());
    for (cell, &code) in cells.into_iter().zip(&types) {
        let kind = match code {
            1..=4 => continue,
            VTK_TRIANGLE_TYPE => CellKind::Triangle,
            VTK_QUAD_TYPE => CellKind::Quad,
            VTK_TETRA_TYPE => CellKind::Tetra,
            VTK_PYRAMID_TYPE => CellKind::Pyramid,
            VTK_WEDGE_TYPE => CellKind::Wedge,
            VTK_HEXAHEDRON_TYPE => CellKind::Hexahedron,
            other => return Err(bad(format!("cells of type {other} are not read"))),
        };
        if cell.len() != kind.corners() {
            return Err(bad(format!(
                "a cell of type {code} has {}, not {}",
                crate::words::count(cell.len(), "corner"),
                kind.corners()
            )));
        }
        kinds.push((kind, cell));
    }
    Ok(VtkCells {
        left_out: kinds.len() != types.len(),
        points,
        cells: kinds,
        cell_data,
        field_data,
    })
}

/// Cell types of VTK that are read.
const VTK_TRIANGLE_TYPE: i64 = VTK_TRIANGLE as i64;
const VTK_QUAD_TYPE: i64 = VTK_QUAD as i64;
const VTK_TETRA_TYPE: i64 = VTK_TETRA as i64;
const VTK_PYRAMID_TYPE: i64 = VTK_PYRAMID as i64;
const VTK_WEDGE_TYPE: i64 = 13;
const VTK_HEXAHEDRON_TYPE: i64 = 12;

fn number<T: std::str::FromStr>(word: &str) -> Result<T, Error> {
    word.parse()
        .map_err(|_| Error::Format(format!("VTK: '{word}' is not a count")))
}

/// Reads a legacy VTK file: lines of text, and blocks of numbers that are
/// either text or big-endian binary.
struct VtkReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

/// `a` times `b`, of numbers that a file gives: more than a number of the
/// computer holds is more than the file has.
fn times(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Format("VTK: the file ends early".into()))
}

impl VtkReader<'_> {
    fn next_line(&mut self) -> Result<Option<String>, Error> {
        if self.at >= self.bytes.len() {
            return Ok(None);
        }
        let rest = &self.bytes[self.at..];
        let end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
        self.at += (end + 1).min(rest.len());
        let line = std::str::from_utf8(&rest[..end])
            .map_err(|_| Error::Format("VTK: a header line is not text".into()))?;
        Ok(Some(line.trim_end_matches('\r').to_string()))
    }

    fn line(&mut self) -> Result<String, Error> {
        self.next_line()?
            .ok_or_else(|| Error::Format("VTK: the file ends early".into()))
    }

    /// The next `n` whitespace-separated words of text.
    fn words(&mut self, n: usize) -> Result<Vec<String>, Error> {
        // Not more room than the file can fill, whatever the number says.
        let mut words = Vec::with_capacity(n.min(self.bytes.len() - self.at));
        while words.len() < n {
            let line = self.line()?;
            words.extend(line.split_whitespace().map(str::to_string));
        }
        Ok(words)
    }

    fn block(&mut self, size: usize) -> Result<&[u8], Error> {
        let end = self
            .at
            .checked_add(size)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| Error::Format("VTK: the file ends early".into()))?;
        let block = &self.bytes[self.at..end];
        self.at = end;
        // The line end after the block.
        if self.bytes.get(self.at) == Some(&b'\n') {
            self.at += 1;
        }
        Ok(block)
    }

    fn reals(&mut self, n: usize, kind: &str, binary: bool) -> Result<Vec<f64>, Error> {
        if !binary {
            return self
                .words(n)?
                .iter()
                .map(|w| {
                    w.parse()
                        .map_err(|_| Error::Format(format!("VTK: '{w}' is not a number")))
                })
                .collect();
        }
        match kind {
            "double" => Ok(self
                .block(times(8, n)?)?
                .chunks(8)
                .map(|b| f64::from_be_bytes(b.try_into().expect("8 bytes")))
                .collect()),
            "float" => Ok(self
                .block(times(4, n)?)?
                .chunks(4)
                .map(|b| f64::from(f32::from_be_bytes(b.try_into().expect("4 bytes"))))
                .collect()),
            other => Err(Error::Format(format!("VTK: unknown number type '{other}'"))),
        }
    }

    fn integers(&mut self, n: usize, binary: bool) -> Result<Vec<i64>, Error> {
        if !binary {
            return self
                .words(n)?
                .iter()
                .map(|w| {
                    w.parse()
                        .map_err(|_| Error::Format(format!("VTK: '{w}' is not a whole number")))
                })
                .collect();
        }
        Ok(self
            .block(times(4, n)?)?
            .chunks(4)
            .map(|b| i64::from(i32::from_be_bytes(b.try_into().expect("4 bytes"))))
            .collect())
    }
}

/// Write polylines as ASCII legacy VTK polydata. Each line is a list of
/// indices into `points`; `cell_data` holds one value per line.
pub fn write_vtk_lines(
    mut w: impl Write,
    points: &[Vec3],
    lines: &[&[u32]],
    cell_data: &[CellData],
) -> Result<(), Error> {
    check_cell_data(cell_data, lines.len())?;
    write_header(&mut w, "PenguinMesh lines", "POLYDATA", points)?;
    let entries: usize = lines.iter().map(|line| line.len() + 1).sum();
    writeln!(w, "LINES {} {}", lines.len(), entries)?;
    for line in lines {
        write!(w, "{}", line.len())?;
        for i in *line {
            write!(w, " {i}")?;
        }
        writeln!(w)?;
    }
    write_cell_data(&mut w, cell_data, lines.len())
}

fn check_cell_data(cell_data: &[CellData], cells: usize) -> Result<(), Error> {
    for data in cell_data {
        if data.values.len() != cells {
            return Err(Error::InvalidInput(format!(
                "cell data '{}' has {} for {}",
                data.name,
                crate::words::count(data.values.len(), "value"),
                crate::words::count(cells, "cell")
            )));
        }
        if data.name.is_empty() || data.name.contains(char::is_whitespace) {
            return Err(Error::InvalidInput(format!(
                "cell data name '{}' must be non-empty and free of whitespace",
                data.name
            )));
        }
    }
    Ok(())
}

fn write_header(
    w: &mut impl Write,
    title: &str,
    dataset: &str,
    points: &[Vec3],
) -> Result<(), Error> {
    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "{title}")?;
    writeln!(w, "ASCII")?;
    writeln!(w, "DATASET {dataset}")?;
    writeln!(w, "POINTS {} double", points.len())?;
    for [x, y, z] in points {
        writeln!(w, "{x} {y} {z}")?;
    }
    Ok(())
}

fn write_cell_data(w: &mut impl Write, cell_data: &[CellData], cells: usize) -> Result<(), Error> {
    if cell_data.is_empty() {
        return Ok(());
    }
    writeln!(w, "CELL_DATA {cells}")?;
    for data in cell_data {
        writeln!(w, "SCALARS {} double 1", data.name)?;
        writeln!(w, "LOOKUP_TABLE default")?;
        for v in data.values {
            writeln!(w, "{v}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::sub;
    use crate::testutil::cube;

    /// An ASCII grid of these points and cells, each cell with its VTK type.
    fn grid(points: &[Vec3], cells: &[(i32, &[u32])], after: &str) -> Vec<u8> {
        let mut text =
            String::from("# vtk DataFile Version 3.0\nt\nASCII\nDATASET UNSTRUCTURED_GRID\n");
        text += &format!("POINTS {} double\n", points.len());
        for [x, y, z] in points {
            text += &format!("{x} {y} {z}\n");
        }
        let size: usize = cells.iter().map(|(_, c)| c.len() + 1).sum();
        text += &format!("CELLS {} {size}\n", cells.len());
        for (_, cell) in cells {
            let ids: Vec<String> = cell.iter().map(u32::to_string).collect();
            text += &format!("{} {}\n", cell.len(), ids.join(" "));
        }
        text += &format!("CELL_TYPES {}\n", cells.len());
        for (kind, _) in cells {
            text += &format!("{kind}\n");
        }
        text += after;
        text.into_bytes()
    }

    /// The volume a closed surface encloses, positive if it faces out.
    fn enclosed(mesh: &TriMesh) -> f64 {
        mesh.triangles
            .iter()
            .map(|&[a, b, c]| {
                let [p, q, r] = [a, b, c].map(|v| mesh.points[v as usize]);
                crate::math::dot(p, crate::math::cross(q, r)) / 6.0
            })
            .sum()
    }

    // The surface of a volume mesh: the faces of one cell only, facing
    // out, on the points they use; quadrilateral faces stay quadrilaterals.
    #[test]
    fn the_surface_of_a_volume_mesh_is_read() {
        // Two tetrahedra on either side of the face 1-2-3, and the point 5
        // that no cell uses.
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [9.0, 9.0, 9.0],
        ];
        let tets: &[(i32, &[u32])] = &[(10, &[0, 1, 2, 3]), (10, &[1, 2, 3, 4]), (1, &[5])];
        let read = read_vtk(&grid(&points, tets, "POINT_DATA 6\nSCALARS a double 1\n")).unwrap();
        assert_eq!(read.mesh.triangles.len(), 6);
        assert_eq!(read.mesh.points.len(), 5);
        assert!(read.quads.corners.is_empty());
        assert!((enclosed(&read.mesh) - (1.0 / 6.0 + 1.0 / 3.0)).abs() < 1e-12);
        // The same with every cell going around the other way.
        let turned: &[(i32, &[u32])] = &[(10, &[1, 0, 2, 3]), (10, &[2, 1, 3, 4])];
        let read = read_vtk(&grid(&points, turned, "")).unwrap();
        assert!((enclosed(&read.mesh) - (1.0 / 6.0 + 1.0 / 3.0)).abs() < 1e-12);

        // A unit cube as a hexahedron, a prism on top of it and a pyramid
        // beside it.
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 0.0, 2.0],
            [0.5, 1.0, 2.0],
            [2.0, 0.5, 0.5],
        ];
        let cells: &[(i32, &[u32])] = &[
            (12, &[0, 1, 2, 3, 4, 5, 6, 7]),
            (13, &[4, 5, 8, 7, 6, 9]),
            (14, &[1, 2, 6, 5, 10]),
        ];
        let read = read_vtk(&grid(&points, cells, "")).unwrap();
        // The cube has 4 faces of its own, the prism 2 triangles and 2
        // quadrilaterals, the pyramid 4 triangles.
        assert_eq!(read.quads.corners.len(), 4 + 2);
        assert_eq!(read.mesh.triangles.len(), 2 * 6 + 2 + 4);
        let volume = 1.0 + 0.5 + 1.0 / 3.0;
        assert!(
            (enclosed(&read.mesh) - volume).abs() < 1e-12,
            "{}",
            enclosed(&read.mesh)
        );
        assert!(read.cell_data.is_empty());

        let error = read_vtk(&grid(&points, &[(42, &[0, 1, 2])], "")).unwrap_err();
        assert!(error.to_string().contains("type 42"), "{error}");
        let error = read_vtk(&grid(&points, &[(10, &[0, 1, 2])], "")).unwrap_err();
        assert!(error.to_string().contains("not 4"), "{error}");
    }

    #[test]
    fn writes_points_cells_and_data() {
        let mesh = cube();
        let values = vec![0.5; 12];
        let mut out = Vec::new();
        write_vtk(
            &mut out,
            &mesh,
            &[CellData {
                name: "shape",
                values: &values,
            }],
            VtkEncoding::Ascii,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("# vtk DataFile Version 3.0\n"));
        assert!(text.contains("POINTS 8 double\n0 0 0\n1 0 0\n"));
        assert!(text.contains("CELLS 12 48\n3 0 2 3\n"));
        assert!(text.contains("CELL_DATA 12\nSCALARS shape double 1\nLOOKUP_TABLE default\n0.5\n"));
        assert_eq!(text.lines().count(), 5 + 8 + 1 + 12 + 1 + 12 + 3 + 12);
    }

    #[test]
    fn tetrahedra_and_pyramids_are_written_the_way_round_vtk_counts_them() {
        // A pyramid on the unit square with its apex below, and a
        // tetrahedron at one of its sides: both positive.
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, -0.5],
            [0.5, -1.0, -0.5],
        ];
        let (tets, pyramids) = ([[0, 1, 4, 5]], [[0, 1, 2, 3, 4]]);
        let values = [1.0, 2.0];
        let data = [CellData {
            name: "kind",
            values: &values,
        }];
        let mut out = Vec::new();
        let cells = VolumeCells {
            tets: &tets,
            pyramids: &pyramids,
            ..Default::default()
        };
        write_vtk_cells(&mut out, &points, cells, &data, VtkEncoding::Ascii).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("CELLS 2 11\n4 1 0 4 5\n5 0 3 2 1 4\n"),
            "{text}"
        );
        assert!(text.contains("CELL_TYPES 2\n10\n14\n"), "{text}");
        assert!(text.contains("CELL_DATA 2\n"), "{text}");
        // In VTK the fourth point of a tetrahedron, and the apex of a
        // pyramid, lie in front of the corners before them, which go around
        // counterclockwise as seen from there.
        let front = |a: usize, b: usize, c: usize, d: usize| {
            let [a, b, c, d] = [a, b, c, d].map(|v| points[v]);
            let n = crate::math::cross(sub(b, a), sub(c, a));
            crate::math::dot(n, sub(d, a)) > 0.0
        };
        assert!(front(1, 0, 4, 5));
        assert!(front(0, 3, 2, 4) && front(3, 2, 1, 4));
        // The cell data must have a value for every cell of both kinds.
        let short = [CellData {
            name: "kind",
            values: &values[..1],
        }];
        assert!(
            write_vtk_cells(&mut Vec::new(), &points, cells, &short, VtkEncoding::Ascii).is_err()
        );
    }

    #[test]
    fn prisms_and_hexahedra_are_written_the_way_round_vtk_counts_them() {
        // A cube whose upper face lies below the lower one, as a positive
        // cell has it, and the prism that is half of it.
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 1.0, -1.0],
            [0.0, 1.0, -1.0],
        ];
        let (prisms, hexahedra) = ([[0, 1, 2, 4, 5, 6]], [[0, 1, 2, 3, 4, 5, 6, 7]]);
        let cells = VolumeCells {
            prisms: &prisms,
            hexahedra: &hexahedra,
            ..Default::default()
        };
        let mut out = Vec::new();
        write_vtk_cells(&mut out, &points, cells, &[], VtkEncoding::Ascii).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("CELLS 2 16\n6 0 1 2 4 5 6\n8 0 3 2 1 4 7 6 5\n"),
            "{text}"
        );
        assert!(text.contains("CELL_TYPES 2\n13\n12\n"), "{text}");
        // In VTK the first face of a prism faces away from its other
        // face, and the first face of a hexahedron towards it.
        let front = |a: usize, b: usize, c: usize, d: usize| {
            let [a, b, c, d] = [a, b, c, d].map(|v| points[v]);
            let n = crate::math::cross(sub(b, a), sub(c, a));
            crate::math::dot(n, sub(d, a)) > 0.0
        };
        assert!(!front(0, 1, 2, 4));
        assert!(front(0, 3, 2, 4));
        // What is written is read back as the same surface.
        let read = read_vtk(text.as_bytes()).unwrap();
        assert_eq!(read.mesh.points.len(), 8);
    }

    #[test]
    fn rejects_mismatched_cell_data() {
        let mesh = cube();
        let result = write_vtk(
            Vec::new(),
            &mesh,
            &[CellData {
                name: "shape",
                values: &[1.0],
            }],
            VtkEncoding::Binary,
        );
        assert!(matches!(result, Err(Error::InvalidInput(_))));
    }

    #[test]
    fn surfaces_read_back_in_both_encodings() {
        let mut mesh = cube();
        mesh.points[3] = [0.1, -2.5e-7, 3.0e12];
        let values: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.5 - 1.0).collect();
        let data = [CellData {
            name: "patch",
            values: &values,
        }];
        for encoding in [VtkEncoding::Ascii, VtkEncoding::Binary] {
            let mut out = Vec::new();
            write_vtk(&mut out, &mesh, &data, encoding).unwrap();
            let read = read_vtk(&out).unwrap();
            assert_eq!(read.mesh, mesh, "{encoding:?}");
            assert_eq!(read.cell_data, [("patch".to_string(), values.clone())]);
        }
        let mut binary = Vec::new();
        write_vtk(&mut binary, &mesh, &data, VtkEncoding::Binary).unwrap();
        let mut ascii = Vec::new();
        write_vtk(&mut ascii, &mesh, &data, VtkEncoding::Ascii).unwrap();
        assert!(binary.starts_with(b"# vtk DataFile Version 3.0\nPenguinMesh surface\nBINARY\n"));
        // Cut short, or of another kind: an error, not a panic.
        assert!(read_vtk(&binary[..binary.len() / 2]).is_err());
        assert!(read_vtk(b"# vtk DataFile Version 3.0\nx\nASCII\nDATASET POLYDATA\n").is_err());
    }

    #[test]
    fn quadrilaterals_are_written_as_quad_cells_and_read_back_as_triangles() {
        let points = [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [0.5, 1.0, 0.0],
            [4.0, 0.5, 0.0],
        ];
        let faces: [&[u32]; 2] = [&[0, 1, 2, 3], &[1, 4, 2]];
        let values = [1.0, 2.0];
        let data = [CellData {
            name: "patch",
            values: &values,
        }];
        for encoding in [VtkEncoding::Ascii, VtkEncoding::Binary] {
            let mut out = Vec::new();
            write_vtk_faces(&mut out, &points, &faces, &data, encoding).unwrap();
            if encoding == VtkEncoding::Ascii {
                let text = String::from_utf8(out.clone()).unwrap();
                assert!(text.contains("CELLS 2 9\n4 0 1 2 3\n3 1 4 2\n"), "{text}");
                assert!(text.contains("CELL_TYPES 2\n9\n5\n"), "{text}");
            }
            let read = read_vtk(&out).unwrap();
            assert_eq!(read.quads.corners, [[0, 1, 2, 3]]);
            assert_eq!(read.quads.triangles, [[0, 1]]);
            // Split along the shorter diagonal, 1-3.
            assert_eq!(read.mesh.triangles, [[0, 1, 3], [1, 2, 3], [1, 4, 2]]);
            assert_eq!(read.cell_data, [("patch".to_string(), values.to_vec())]);
        }
        let five: [&[u32]; 1] = [&[0, 1, 4, 2, 3]];
        assert!(write_vtk_faces(Vec::new(), &points, &five, &[], VtkEncoding::Ascii).is_err());
    }

    #[test]
    fn writes_polylines() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let lines: [&[u32]; 2] = [&[0, 1, 2], &[2, 0]];
        let ids = [0.0, 1.0];
        let mut out = Vec::new();
        write_vtk_lines(
            &mut out,
            &points,
            &lines,
            &[CellData {
                name: "ridge",
                values: &ids,
            }],
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("DATASET POLYDATA\nPOINTS 3 double\n"));
        assert!(text.contains("LINES 2 7\n3 0 1 2\n2 2 0\nCELL_DATA 2\nSCALARS ridge double 1\n"));
    }
}
