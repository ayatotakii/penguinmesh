//! `pmesh`: command-line entry to the PenguinMesh core.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use penguinmesh_core::TriMesh;
use penguinmesh_core::io::stl::{read_stl, write_stl_binary};
use penguinmesh_core::io::vtk::{CellData, write_vtk, write_vtk_lines};
use penguinmesh_core::quality::{Summary, triangle_quality};
use penguinmesh_core::recipe::Recipe;
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    RidgeGraph, RidgeOptions, RidgeReport, describe_ridges, extract_ridges,
};

#[derive(Parser)]
#[command(name = "pmesh", version, about = "PenguinMesh command-line interface")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a surface: size, connectivity defects and triangle quality.
    Info {
        /// Surface file (.stl).
        file: PathBuf,
        /// Edges whose neighbouring normals differ by more than this many
        /// degrees are counted as feature edges.
        #[arg(long, default_value_t = 30.0, value_name = "DEGREES")]
        feature_angle: f64,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Extract ridges: the feature lines of a surface, the corners where they
    /// end and the patches they enclose.
    Ridges {
        /// Surface file (.stl).
        file: PathBuf,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Take the ridges from this recipe file, as saved by the GUI,
        /// instead of detecting them.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["feature_angle", "corner_angle"])]
        recipe: Option<PathBuf>,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Also write the ridges as lines to this .vtk file, for ParaView.
        #[arg(long, value_name = "FILE")]
        vtk: Option<PathBuf>,
    },
    /// Convert a surface. The output format follows the extension:
    /// .vtk (with triangle quality as cell data) or .stl (binary).
    Convert {
        /// Surface file (.stl).
        input: PathBuf,
        /// Output file (.vtk or .stl).
        output: PathBuf,
    },
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Info {
            file,
            feature_angle,
            json,
        } => {
            let mesh = read_surface(&file)?;
            let report = inspect_surface(&mesh, feature_angle);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_report(&file, &report);
            }
        }
        Command::Ridges {
            file,
            feature_angle,
            corner_angle,
            recipe,
            json,
            vtk,
        } => {
            let mesh = read_surface(&file)?;
            let graph = match &recipe {
                Some(path) => {
                    let context = |e| format!("{}: {e}", path.display());
                    let recipe = Recipe::read(path).map_err(context)?;
                    recipe.ridge_graph(&mesh).map_err(context)?
                }
                None => extract_ridges(
                    &mesh,
                    &RidgeOptions {
                        feature_angle_deg: feature_angle,
                        corner_angle_deg: corner_angle,
                    },
                ),
            };
            if let Some(path) = &vtk {
                write_ridge_lines(path, &mesh, &graph)?;
            }
            let report = describe_ridges(&mesh, &graph);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_ridges(&file, &report);
            }
        }
        Command::Convert { input, output } => {
            let mesh = read_surface(&input)?;
            write_surface(&output, &mesh)?;
            println!(
                "wrote {} ({} points, {} triangles)",
                output.display(),
                mesh.points.len(),
                mesh.triangles.len()
            );
        }
    }
    Ok(())
}

fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

fn read_surface(path: &Path) -> Result<TriMesh> {
    match extension(path).as_str() {
        "stl" => read_stl(path).map_err(|e| format!("{}: {e}", path.display()).into()),
        other => Err(format!(
            "{}: unsupported input format '.{other}' (supported: .stl)",
            path.display()
        )
        .into()),
    }
}

fn write_surface(path: &Path, mesh: &TriMesh) -> Result<()> {
    let format = extension(path);
    if !matches!(format.as_str(), "vtk" | "stl") {
        return Err(format!(
            "{}: unsupported output format '.{format}' (supported: .vtk, .stl)",
            path.display()
        )
        .into());
    }
    let context = |e: &dyn Error| format!("{}: {e}", path.display());
    let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
    if format == "vtk" {
        let quality = triangle_quality(mesh);
        let cell_data = [
            CellData {
                name: "min_angle_deg",
                values: &quality.min_angle_deg,
            },
            CellData {
                name: "shape",
                values: &quality.shape,
            },
        ];
        write_vtk(&mut w, mesh, &cell_data).map_err(|e| context(&e))?;
    } else {
        write_stl_binary(&mut w, mesh).map_err(|e| context(&e))?;
    }
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

fn write_ridge_lines(path: &Path, mesh: &TriMesh, graph: &RidgeGraph) -> Result<()> {
    let context = |e: &dyn Error| format!("{}: {e}", path.display());
    let lines: Vec<&[u32]> = graph.ridges.iter().map(|r| r.points.as_slice()).collect();
    let ids: Vec<f64> = (0..lines.len()).map(|i| i as f64).collect();
    let cell_data = [CellData {
        name: "ridge",
        values: &ids,
    }];
    let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
    write_vtk_lines(&mut w, &mesh.points, &lines, &cell_data).map_err(|e| context(&e))?;
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

fn join(ids: &[u32]) -> String {
    let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
    ids.join(" ")
}

fn print_ridges(file: &Path, r: &RidgeReport) {
    let closed = r.ridges.iter().filter(|ridge| ridge.closed).count();
    println!("file     {}", file.display());
    println!("corners  {}", r.corners.len());
    println!("ridges   {}  ({closed} closed)", r.ridges.len());
    println!("patches  {}", r.patches.len());

    if !r.ridges.is_empty() {
        println!();
        println!("ridge  segments      length  corners    patches");
        for ridge in &r.ridges {
            let corners = match ridge.corners {
                Some([start, end]) => format!("{start} - {end}"),
                None => "closed".to_string(),
            };
            println!(
                "{:>5}  {:>8}  {:>10.4}  {:<9}  {}",
                ridge.id,
                ridge.segments,
                ridge.length,
                corners,
                join(&ridge.patches)
            );
        }
    }

    println!();
    println!("patch  triangles        area  ridges");
    for patch in &r.patches {
        println!(
            "{:>5}  {:>9}  {:>10.4}  {}",
            patch.id,
            patch.triangles,
            patch.area,
            join(&patch.ridges)
        );
    }
}

fn print_report(file: &Path, r: &SurfaceReport) {
    println!("file       {}", file.display());
    println!("points     {}", r.points);
    println!("triangles  {}", r.triangles);
    if let Some(bb) = &r.bounding_box {
        for (axis, k) in ["x", "y", "z"].into_iter().zip(0..) {
            let label = if k == 0 { "bounds   " } else { "         " };
            println!("{label}  {axis} [{}, {}]", bb.min[k], bb.max[k]);
        }
    }

    let t = &r.topology;
    println!();
    println!("topology");
    println!("  edges               {}", t.edges);
    println!("  boundary edges      {}", t.boundary_edges);
    println!("  non-manifold edges  {}", t.nonmanifold_edges);
    println!("  misoriented edges   {}", t.misoriented_edges);
    println!("  degenerate tris     {}", t.degenerate_triangles);
    println!(
        "  watertight          {}",
        if t.watertight { "yes" } else { "no" }
    );
    println!(
        "  feature edges       {}  (normals differ by more than {} deg)",
        t.feature_edges, t.feature_angle_deg
    );

    let Some(q) = &r.quality else { return };
    println!();
    println!("triangle quality        min       mean        max");
    let row = |name: &str, s: &Summary| {
        println!(
            "  {name:<16} {:>9.4}  {:>9.4}  {:>9.4}",
            s.min, s.mean, s.max
        )
    };
    row("min angle [deg]", &q.min_angle_deg);
    row("shape [0-1]", &q.shape);

    println!();
    println!("min angle distribution");
    let h = &q.min_angle_deg.histogram;
    let width = (h.upper - h.lower) / h.counts.len() as f64;
    for (i, &count) in h.counts.iter().enumerate() {
        let lo = h.lower + width * i as f64;
        println!(
            "  {:>2}-{:<2} deg  {:>10}  {:>5.1}%",
            lo,
            lo + width,
            count,
            100.0 * count as f64 / r.triangles as f64
        );
    }
}
