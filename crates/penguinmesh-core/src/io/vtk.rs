//! Legacy VTK (`.vtk`) writing, readable by ParaView.

use std::io::Write;

use crate::math::Vec3;
use crate::{Error, TriMesh};

/// One scalar value per cell (triangle or line), written as VTK cell data.
pub struct CellData<'a> {
    /// Array name shown in ParaView. Must not contain whitespace.
    pub name: &'a str,
    pub values: &'a [f64],
}

/// Write a surface mesh as an ASCII legacy VTK unstructured grid.
pub fn write_vtk(mut w: impl Write, mesh: &TriMesh, cell_data: &[CellData]) -> Result<(), Error> {
    let cells = mesh.triangles.len();
    check_cell_data(cell_data, cells)?;
    write_header(
        &mut w,
        "PenguinMesh surface",
        "UNSTRUCTURED_GRID",
        &mesh.points,
    )?;
    writeln!(w, "CELLS {} {}", cells, cells * 4)?;
    for [a, b, c] in &mesh.triangles {
        writeln!(w, "3 {a} {b} {c}")?;
    }
    writeln!(w, "CELL_TYPES {cells}")?;
    for _ in 0..cells {
        writeln!(w, "5")?; // VTK_TRIANGLE
    }
    write_cell_data(&mut w, cell_data, cells)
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
        );
        assert!(matches!(result, Err(Error::InvalidInput(_))));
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
