//! Legacy VTK (`.vtk`) files, readable by ParaView: writing surfaces and
//! lines, and reading back the surfaces this program writes.

use std::io::Write;

use crate::math::Vec3;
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

/// Write a surface mesh as a legacy VTK unstructured grid.
pub fn write_vtk(
    mut w: impl Write,
    mesh: &TriMesh,
    cell_data: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let cells = mesh.triangles.len();
    check_cell_data(cell_data, cells)?;
    let binary = encoding == VtkEncoding::Binary;
    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "PenguinMesh surface")?;
    writeln!(w, "{}", if binary { "BINARY" } else { "ASCII" })?;
    writeln!(w, "DATASET UNSTRUCTURED_GRID")?;
    writeln!(w, "POINTS {} double", mesh.points.len())?;
    if binary {
        let values: Vec<f64> = mesh.points.iter().flatten().copied().collect();
        write_f64(&mut w, &values)?;
    } else {
        for [x, y, z] in &mesh.points {
            writeln!(w, "{x} {y} {z}")?;
        }
    }
    writeln!(w, "CELLS {} {}", cells, cells * 4)?;
    if binary {
        let mut values = Vec::with_capacity(cells * 4);
        for [a, b, c] in &mesh.triangles {
            values.extend([3, *a as i32, *b as i32, *c as i32]);
        }
        write_i32(&mut w, &values)?;
    } else {
        for [a, b, c] in &mesh.triangles {
            writeln!(w, "3 {a} {b} {c}")?;
        }
    }
    writeln!(w, "CELL_TYPES {cells}")?;
    if binary {
        write_i32(&mut w, &vec![VTK_TRIANGLE; cells])?;
    } else {
        for _ in 0..cells {
            writeln!(w, "{VTK_TRIANGLE}")?;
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

/// Cell type of a tetrahedron in VTK.
const VTK_TETRA: i32 = 10;

/// Write tetrahedra as a legacy VTK unstructured grid.
pub fn write_vtk_tets(
    mut w: impl Write,
    points: &[Vec3],
    tets: &[[u32; 4]],
    cell_data: &[CellData],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let cells = tets.len();
    check_cell_data(cell_data, cells)?;
    let binary = encoding == VtkEncoding::Binary;
    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "PenguinMesh volume")?;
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
    // VTK counts the corners of a tetrahedron the other way round.
    writeln!(w, "CELLS {} {}", cells, cells * 5)?;
    if binary {
        let mut values = Vec::with_capacity(cells * 5);
        for [a, b, c, d] in tets {
            values.extend([4, *b as i32, *a as i32, *c as i32, *d as i32]);
        }
        write_i32(&mut w, &values)?;
    } else {
        for [a, b, c, d] in tets {
            writeln!(w, "4 {b} {a} {c} {d}")?;
        }
    }
    writeln!(w, "CELL_TYPES {cells}")?;
    if binary {
        write_i32(&mut w, &vec![VTK_TETRA; cells])?;
    } else {
        for _ in 0..cells {
            writeln!(w, "{VTK_TETRA}")?;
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
    pub mesh: TriMesh,
    pub cell_data: Vec<(String, Vec<f64>)>,
}

/// Read a legacy VTK unstructured grid of triangles, ASCII or binary, as
/// [`write_vtk`] writes it: points, triangle cells and scalar cell data.
pub fn read_vtk(bytes: &[u8]) -> Result<VtkSurface, Error> {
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
    let mut mesh = TriMesh::default();
    let mut cell_data = Vec::new();
    let mut cells = 0;
    while let Some(line) = r.next_line()? {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            [] => {}
            ["POINTS", n, kind] => {
                let n: usize = number(n)?;
                let values = r.reals(3 * n, kind, binary)?;
                mesh.points = values.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
            }
            ["CELLS", n, size] => {
                cells = number(n)?;
                let values = r.integers(number(size)?, binary)?;
                for cell in values.chunks(4) {
                    if cell.len() != 4 || cell[0] != 3 {
                        return Err(bad("only triangles are read".into()));
                    }
                    let point = |i: i64| {
                        u32::try_from(i)
                            .ok()
                            .filter(|&p| (p as usize) < mesh.points.len())
                            .ok_or_else(|| bad(format!("there is no point {i}")))
                    };
                    mesh.triangles
                        .push([point(cell[1])?, point(cell[2])?, point(cell[3])?]);
                }
            }
            ["CELL_TYPES", n] => {
                let types = r.integers(number(n)?, binary)?;
                if types.iter().any(|&t| t != i64::from(VTK_TRIANGLE)) {
                    return Err(bad("only triangles are read".into()));
                }
            }
            ["CELL_DATA", n] => {
                if number::<usize>(n)? != cells {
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
                let values = r.reals(cells, kind, binary)?;
                cell_data.push((name, values));
            }
            other => return Err(bad(format!("cannot read '{}'", other.join(" ")))),
        }
    }
    if mesh.triangles.len() != cells {
        return Err(bad("the cells are missing".into()));
    }
    Ok(VtkSurface { mesh, cell_data })
}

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
        let mut words = Vec::with_capacity(n);
        while words.len() < n {
            let line = self.line()?;
            words.extend(line.split_whitespace().map(str::to_string));
        }
        Ok(words)
    }

    fn block(&mut self, size: usize) -> Result<&[u8], Error> {
        let end = self.at + size;
        if end > self.bytes.len() {
            return Err(Error::Format("VTK: the file ends early".into()));
        }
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
                .block(8 * n)?
                .chunks(8)
                .map(|b| f64::from_be_bytes(b.try_into().expect("8 bytes")))
                .collect()),
            "float" => Ok(self
                .block(4 * n)?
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
            .block(4 * n)?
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
                "cell data '{}' has {} values for {} cells",
                data.name,
                data.values.len(),
                cells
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
    use crate::testutil::cube;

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
