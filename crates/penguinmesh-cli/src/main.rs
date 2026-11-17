//! `pmesh`: command-line entry to the PenguinMesh core.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use penguinmesh_core::TriMesh;
use penguinmesh_core::io::stl::write_stl_binary;
use penguinmesh_core::io::vtk::{CellData, write_vtk, write_vtk_lines};
use penguinmesh_core::quality::{Summary, triangle_quality};
use penguinmesh_core::recipe::Recipe;
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    EdgeNet, RidgeGraph, RidgeOptions, RidgeReport, RidgeSet, describe_ridges,
};
use penguinmesh_core::spacing::{
    PointsReport, RidgePoints, RidgeRule, describe_points, distribute_points,
};
use penguinmesh_core::surface::{SurfaceCheck, SurfaceOptions, check_surface, generate_surface};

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
        /// Surface file (.stl or .obj).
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
        /// Surface file (.stl or .obj).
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
    /// Place grid points on the ridges: divide every ridge into segments of
    /// a target size, or as the recipe says for single ridges.
    Points {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Target length of a segment. Needed unless the recipe has one;
        /// replaces the recipe's if both are given.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Take the ridges and their division from this recipe file, as
        /// saved by the GUI, instead of detecting the ridges.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["feature_angle", "corner_angle"])]
        recipe: Option<PathBuf>,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Also write the grid points, joined by lines, to this .vtk file, for ParaView.
        #[arg(long, value_name = "FILE")]
        vtk: Option<PathBuf>,
    },
    /// Generate a surface mesh: triangles of the target size that keep the
    /// grid points on the ridges, and a report of its quality.
    Surface {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Target length of a grid segment on the ridges. Needed unless
        /// the recipe has one; replaces the recipe's if both are given.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// Largest edge length inside the faces. Default: the segment size.
        #[arg(long, value_name = "LENGTH")]
        max_size: Option<f64>,
        /// How fast the edge length may grow away from the ridges: the
        /// increase in length per unit of distance.
        #[arg(long, default_value_t = SurfaceOptions::DEFAULT_GRADATION, value_name = "RATE")]
        growth: f64,
        /// Rounds of improvement that follow once the edge lengths have
        /// settled.
        #[arg(long, default_value_t = SurfaceOptions::DEFAULT_ITERATIONS, value_name = "COUNT")]
        iterations: u32,
        /// Threads to use; 0 uses every processor. The result is the same
        /// whatever the number.
        #[arg(long, default_value_t = 0, value_name = "COUNT")]
        threads: usize,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Take the ridges and their division from this recipe file
        /// instead of detecting the ridges.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["feature_angle", "corner_angle"])]
        recipe: Option<PathBuf>,
        /// Write the mesh to this file (.vtk with quality and patch as
        /// cell data, or .stl).
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Change a recipe file: the saved ridges of a surface and how they
    /// are divided. The GUI reads and writes the same file.
    Recipe {
        #[command(subcommand)]
        action: RecipeAction,
    },
    /// Convert a surface. The output format follows the extension:
    /// .vtk (with triangle quality as cell data) or .stl (binary).
    Convert {
        /// Surface file (.stl or .obj).
        input: PathBuf,
        /// Output file (.vtk or .stl).
        output: PathBuf,
    },
}

#[derive(Subcommand)]
enum RecipeAction {
    /// Write a recipe with the ridges found by automatic detection,
    /// replacing the file if it exists.
    Detect {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Recipe file to write.
        recipe: PathBuf,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
    },
    /// Add a ridge through mesh points. Points that are not neighbours are
    /// joined by the shortest path along mesh edges.
    Add {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Recipe file to change; it is created if it does not exist.
        recipe: PathBuf,
        /// Indices of the mesh points to pass, in order.
        #[arg(long, value_name = "POINTS", value_delimiter = ',', required = true)]
        through: Vec<u32>,
    },
    /// Remove ridges, given by number or name as listed by `pmesh ridges`.
    Remove {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Recipe file to change.
        recipe: PathBuf,
        /// Numbers or names of the ridges to remove.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',', required = true)]
        ridge: Vec<String>,
        /// Ridges left meeting end to end are joined if the line through
        /// the point turns by no more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        join_angle: f64,
    },
    /// Give a ridge a name to refer to it by, or take the name away.
    /// A ridge keeps its number either way.
    Name {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Recipe file to change.
        recipe: PathBuf,
        /// Number or current name of the ridge.
        #[arg(long, value_name = "RIDGE")]
        ridge: String,
        /// The new name.
        #[arg(long, value_name = "NAME", required_unless_present = "clear")]
        name: Option<String>,
        /// Take the name away.
        #[arg(long, conflicts_with = "name")]
        clear: bool,
    },
    /// Set how ridges are divided into grid segments.
    Set {
        /// Surface file (.stl or .obj).
        file: PathBuf,
        /// Recipe file to change.
        recipe: PathBuf,
        /// Target segment length. Segment counts set for single ridges give
        /// way to it, except on locked ridges.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// Numbers or names of the ridges that --segments, --auto and
        /// --growth apply to.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',')]
        ridge: Vec<String>,
        /// Number of segments of the ridges.
        #[arg(
            long,
            value_name = "COUNT",
            requires = "ridge",
            conflicts_with_all = ["auto", "ridge_size"]
        )]
        segments: Option<u32>,
        /// Segment length for the ridges: each gets the number of segments
        /// that comes closest to it.
        #[arg(
            long,
            value_name = "LENGTH",
            requires = "ridge",
            conflicts_with = "auto"
        )]
        ridge_size: Option<f64>,
        /// Let the number of segments follow the target length of the
        /// whole model again.
        #[arg(long, requires = "ridge")]
        auto: bool,
        /// Length of the last segment divided by the first.
        #[arg(long, value_name = "RATIO", requires = "ridge")]
        growth: Option<f64>,
        /// Lock the ridges: later --size changes leave their segments alone,
        /// and their settings cannot be changed until unlocked.
        #[arg(long, requires = "ridge", conflicts_with = "unlock")]
        lock: bool,
        /// Unlock the ridges.
        #[arg(long, requires = "ridge")]
        unlock: bool,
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
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let (ridges, _) = ridges_of(&mesh, recipe.as_deref(), &options)?;
            let graph = ridges.graph(&mesh);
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
        Command::Points {
            file,
            size,
            feature_angle,
            corner_angle,
            recipe,
            json,
            vtk,
        } => {
            let mesh = read_surface(&file)?;
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let (ridges, saved) = ridges_of(&mesh, recipe.as_deref(), &options)?;
            let size = size
                .or(saved)
                .ok_or("give the target segment length with --size")?;
            let points = distribute_points(&mesh, &ridges, size)?;
            if let Some(path) = &vtk {
                write_point_lines(path, &points)?;
            }
            let report = describe_points(&mesh, &ridges, size, &points);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_points(&file, &report);
            }
        }
        Command::Surface {
            file,
            size,
            max_size,
            growth,
            iterations,
            threads,
            feature_angle,
            corner_angle,
            recipe,
            output,
            json,
        } => {
            let mesh = read_surface(&file)?;
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let (ridges, saved) = ridges_of(&mesh, recipe.as_deref(), &options)?;
            let size = size
                .or(saved)
                .ok_or("give the target segment length with --size")?;
            let grid = distribute_points(&mesh, &ridges, size)?;
            let graph = ridges.graph(&mesh);
            let options = SurfaceOptions {
                max_size: max_size.unwrap_or(size),
                gradation: growth,
                iterations,
                threads,
            };
            let result = generate_surface(&mesh, &graph, &grid, &options)?;
            let check = check_surface(&mesh, &graph, &grid, &options, &result);
            if let Some(path) = &output {
                let patch: Vec<f64> = result
                    .triangle_patch
                    .iter()
                    .map(|&p| f64::from(p))
                    .collect();
                write_surface_with(path, &result.mesh, Some(&patch))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&check)?);
            } else {
                print_surface_check(&file, &check);
            }
            if !check.required_hold() {
                return Err("the generated mesh does not have the required properties".into());
            }
        }
        Command::Recipe { action } => edit_recipe(action)?,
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
    penguinmesh_core::io::read_surface(path).map_err(|e| format!("{}: {e}", path.display()).into())
}

fn write_surface(path: &Path, mesh: &TriMesh) -> Result<()> {
    write_surface_with(path, mesh, None)
}

fn print_surface_check(file: &Path, c: &SurfaceCheck) {
    let yes = |ok: bool| if ok { "yes" } else { "NO" };
    println!("file                {}", file.display());
    println!("points              {}", c.points);
    println!("triangles           {}", c.triangles);
    println!();
    println!("required");
    println!("  ridge points kept   {}", yes(c.ridge_points_kept));
    println!("  manifold            {}", yes(c.manifold));
    println!("  oriented            {}", yes(c.oriented));
    println!("  self-intersections  {}", c.self_intersections);
    println!();
    println!("quality");
    println!(
        "  min angle [deg]     {:.2}  (mean {:.2})",
        c.min_angle_deg, c.mean_min_angle_deg
    );
    println!("  min shape [0-1]     {:.3}", c.min_shape);
    println!("  six-edge points     {:.1}%", 100.0 * c.regular_points);
    println!(
        "  edge / target size  {:.2} to {:.2}",
        c.min_size_ratio, c.max_size_ratio
    );
    println!("  deviation           {:.3e}", c.deviation);
}

/// Write a surface; `patch` adds the patch of every triangle to a .vtk file.
fn write_surface_with(path: &Path, mesh: &TriMesh, patch: Option<&[f64]>) -> Result<()> {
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
        let mut cell_data = vec![
            CellData {
                name: "min_angle_deg",
                values: &quality.min_angle_deg,
            },
            CellData {
                name: "shape",
                values: &quality.shape,
            },
        ];
        if let Some(values) = patch {
            cell_data.push(CellData {
                name: "patch",
                values,
            });
        }
        write_vtk(&mut w, mesh, &cell_data).map_err(|e| context(&e))?;
    } else {
        write_stl_binary(&mut w, mesh).map_err(|e| context(&e))?;
    }
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

/// The ridges of a surface: from a recipe if one is given, detected
/// otherwise. A recipe may also hold the target segment size.
fn ridges_of(
    mesh: &TriMesh,
    recipe: Option<&Path>,
    options: &RidgeOptions,
) -> Result<(RidgeSet, Option<f64>)> {
    match recipe {
        Some(path) => {
            let recipe = read_recipe(path, mesh)?;
            Ok((recipe.ridges, recipe.segment_size))
        }
        None => Ok((RidgeSet::detect(mesh, options), None)),
    }
}

fn read_recipe(path: &Path, mesh: &TriMesh) -> Result<Recipe> {
    let context = |e| format!("{}: {e}", path.display());
    let recipe = Recipe::read(path, mesh).map_err(context)?;
    recipe.check(mesh).map_err(context)?;
    Ok(recipe)
}

fn edit_recipe(action: RecipeAction) -> Result<()> {
    let (path, recipe, done) = match action {
        RecipeAction::Detect {
            file,
            recipe,
            feature_angle,
            corner_angle,
        } => {
            let mesh = read_surface(&file)?;
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let ridges = RidgeSet::detect(&mesh, &options);
            let done = format!("detected {} ridges", ridges.len());
            (recipe, Recipe::new(&mesh, ridges), done)
        }
        RecipeAction::Add {
            file,
            recipe: path,
            through,
        } => {
            let mesh = read_surface(&file)?;
            let mut recipe = if path.exists() {
                read_recipe(&path, &mesh)?
            } else {
                Recipe::new(&mesh, RidgeSet::default())
            };
            if through.len() < 2 {
                return Err("a line needs at least two points".into());
            }
            if let Some(p) = through.iter().find(|&&p| p as usize >= mesh.points.len()) {
                return Err(format!("there is no point {p}").into());
            }
            let net = EdgeNet::new(&mesh);
            let mut line = vec![through[0]];
            for pair in through.windows(2) {
                let part = net.shortest_path(&mesh, pair[0], pair[1]).ok_or_else(|| {
                    format!(
                        "points {} and {} are not connected by mesh edges",
                        pair[0], pair[1]
                    )
                })?;
                line.extend_from_slice(&part[1..]);
            }
            let before = recipe.ridges.len();
            if !recipe.ridges.add(&line) {
                return Err("the line follows existing ridges; nothing to add".into());
            }
            let done = format!(
                "added a line through {} points; {} ridges, was {before}",
                line.len(),
                recipe.ridges.len()
            );
            (path, recipe, done)
        }
        RecipeAction::Remove {
            file,
            recipe: path,
            ridge,
            join_angle,
        } => {
            let mesh = read_surface(&file)?;
            let mut recipe = read_recipe(&path, &mesh)?;
            let ridge = find_ridges(&ridge, &recipe.ridges)?;
            let before = recipe.ridges.len();
            recipe.ridges.remove(&mesh, &ridge, join_angle);
            let done = format!("{} ridges, was {before}", recipe.ridges.len());
            (path, recipe, done)
        }
        RecipeAction::Name {
            file,
            recipe: path,
            ridge,
            name,
            clear: _,
        } => {
            let mesh = read_surface(&file)?;
            let mut recipe = read_recipe(&path, &mesh)?;
            let at = find_ridges(std::slice::from_ref(&ridge), &recipe.ridges)?[0];
            recipe.ridges.set_name(at, name.as_deref())?;
            let id = recipe.ridges.lines()[at].id;
            let done = match &name {
                Some(name) => format!("ridge {id} is now named '{name}'"),
                None => format!("ridge {id} has no name now"),
            };
            (path, recipe, done)
        }
        RecipeAction::Set {
            file,
            recipe: path,
            size,
            ridge,
            segments,
            ridge_size,
            auto,
            growth,
            lock,
            unlock,
        } => {
            let mesh = read_surface(&file)?;
            let mut recipe = read_recipe(&path, &mesh)?;
            let ridge = find_ridges(&ridge, &recipe.ridges)?;
            if size.is_some() {
                recipe.segment_size = size;
                recipe.ridges.follow_size();
            }
            let changes = auto || segments.is_some() || ridge_size.is_some() || growth.is_some();
            for &i in &ridge {
                let line = &recipe.ridges.lines()[i];
                let mut rule: RidgeRule = line.rule;
                if unlock {
                    rule.locked = false;
                }
                if rule.locked && changes {
                    return Err(format!("ridge {} is locked; unlock it first", line.id).into());
                }
                if auto || ridge_size.is_some() {
                    rule.segments = None;
                    rule.size = ridge_size;
                }
                if segments.is_some() {
                    rule.segments = segments;
                    rule.size = None;
                }
                if let Some(growth) = growth {
                    rule.ratio = growth;
                }
                if lock {
                    rule.locked = true;
                }
                recipe.ridges.set_rule(i, rule);
            }
            // Report mistakes such as a negative size before writing.
            recipe.check(&mesh)?;
            if let Some(size) = recipe.segment_size {
                let points = distribute_points(&mesh, &recipe.ridges, size)?;
                // A ridge locked while following the size keeps the count it has.
                for &i in &ridge {
                    let mut rule = recipe.ridges.lines()[i].rule;
                    if rule.locked && rule.segments.is_none() {
                        rule.segments = Some(points[i].points.len() as u32 - 1);
                        rule.size = None;
                        recipe.ridges.set_rule(i, rule);
                    }
                }
            } else if lock {
                return Err("set a segment size with --size before locking ridges".into());
            }
            let done = format!("set the division of {} ridges", ridge.len());
            (path, recipe, done)
        }
    };
    recipe
        .write(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {}: {done}", path.display());
    Ok(())
}

/// Positions in the ridge list of the ridges given by number or name.
fn find_ridges(keys: &[String], ridges: &RidgeSet) -> Result<Vec<usize>> {
    keys.iter()
        .map(|key| {
            ridges.find(key).ok_or_else(|| {
                format!("there is no ridge '{key}'; `pmesh ridges` lists numbers and names").into()
            })
        })
        .collect()
}

fn write_point_lines(path: &Path, ridges: &[RidgePoints]) -> Result<()> {
    let context = |e: &dyn Error| format!("{}: {e}", path.display());
    let mut points = Vec::new();
    let mut lines: Vec<Vec<u32>> = Vec::new();
    for ridge in ridges {
        let start = points.len() as u32;
        points.extend_from_slice(&ridge.points);
        lines.push((start..points.len() as u32).collect());
    }
    let lines: Vec<&[u32]> = lines.iter().map(Vec::as_slice).collect();
    let ids: Vec<f64> = (0..lines.len()).map(|i| i as f64).collect();
    let cell_data = [CellData {
        name: "ridge",
        values: &ids,
    }];
    let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
    write_vtk_lines(&mut w, &points, &lines, &cell_data).map_err(|e| context(&e))?;
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

fn print_points(file: &Path, r: &PointsReport) {
    println!("file           {}", file.display());
    println!("segment size   {}", r.size);
    println!("grid points    {}", r.points);
    println!("segments       {}", r.segments);
    println!("max deviation  {:.4}", r.max_deviation);
    if r.ridges.is_empty() {
        return;
    }
    println!();
    println!("ridge  segments  min spacing  max spacing   deviation  rule");
    for ridge in &r.ridges {
        println!(
            "{:>5}  {:>8}  {:>11.4}  {:>11.4}  {:>10.4}  {}",
            ridge.id,
            ridge.segments,
            ridge.min_spacing,
            ridge.max_spacing,
            ridge.deviation,
            if ridge.own_rule { "own" } else { "" }
        );
    }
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
        println!("ridge  segments      length  corners    patches     name");
        for ridge in &r.ridges {
            let corners = match ridge.corners {
                Some([start, end]) => format!("{start} - {end}"),
                None => "closed".to_string(),
            };
            println!(
                "{:>5}  {:>8}  {:>10.4}  {:<9}  {:<10}  {}",
                ridge.id,
                ridge.segments,
                ridge.length,
                corners,
                join(&ridge.patches),
                ridge.name.as_deref().unwrap_or("")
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
