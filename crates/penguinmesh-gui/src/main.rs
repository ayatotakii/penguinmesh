//! `pmesh-gui`: the PenguinMesh window.

mod app;
mod camera;
mod document;
mod headless;
mod icons;
mod pick;
mod renderer;
mod scene;
mod stroke;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use eframe::egui;

use crate::app::{App, Mode};
use crate::document::Document;
use crate::renderer::ViewStyle;

#[derive(Parser)]
#[command(name = "pmesh-gui", version, about = "PenguinMesh graphical interface")]
struct Args {
    /// Project file to open (.pmesh.json), or a surface file (.stl or
    /// .obj) to open as a new project.
    file: Option<PathBuf>,
    /// Write a picture of the surface and its ridges to this PNG file
    /// instead of opening a window.
    #[arg(long, value_name = "PNG", requires = "file")]
    screenshot: Option<PathBuf>,
    /// Generate the surface mesh right away and show it.
    #[arg(long, requires = "file")]
    surface: bool,
    /// Generate the surface mesh and the volume mesh right away and show
    /// the volume mesh, cut open.
    #[arg(long, requires = "file")]
    volume: bool,
    /// Size of the picture in pixels.
    #[arg(long, value_name = "WIDTHxHEIGHT", default_value = "1280x800", value_parser = parse_size)]
    size: (u32, u32),
    /// Write a picture of the whole window to this PNG file once it is up, then quit.
    #[arg(long, value_name = "PNG", hide = true)]
    capture_window: Option<PathBuf>,
    /// Open the window at this step of the work: geometry, ridges, surface
    /// or volume.
    #[arg(long, value_name = "STEP", value_parser = parse_step)]
    step: Option<Mode>,
}

fn parse_step(text: &str) -> Result<Mode, String> {
    match text.to_ascii_lowercase().as_str() {
        "geometry" => Ok(Mode::Geometry),
        "ridges" => Ok(Mode::Ridges),
        "surface" => Ok(Mode::Surface),
        "volume" => Ok(Mode::Volume),
        _ => Err("expected geometry, ridges, surface or volume".into()),
    }
}

fn parse_size(text: &str) -> Result<(u32, u32), String> {
    let parsed = text
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    match parsed {
        Some((w, h)) if (1..=8192).contains(&w) && (1..=8192).contains(&h) => Ok((w, h)),
        _ => Err("expected WIDTHxHEIGHT with both between 1 and 8192, like 1280x800".into()),
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    if let (Some(picture), Some(file)) = (&args.screenshot, &args.file) {
        let mut document = Document::open(file)?;
        let camera = document.scene.fitted_camera();
        let style = ViewStyle::default();
        if args.surface || args.volume {
            document.start_surface();
            let outcome = loop {
                if let Some(outcome) = document.poll_surface() {
                    break outcome;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            outcome?;
        }
        if args.volume {
            document.start_volume()?;
            let outcome = loop {
                if let Some(outcome) = document.poll_volume() {
                    break outcome;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            outcome?;
        }
        let scene = match (&document.volume, &document.generated) {
            (Some(volume), _) => &volume.scene,
            (None, Some(generated)) => &generated.scene,
            (None, None) => &document.scene,
        };
        return headless::render_png(picture, scene, &camera, &style, args.size);
    }

    // A file given on the command line that cannot be opened is reported
    // here, in the terminal the command was typed in, not in a window.
    let opened = match &args.file {
        Some(file) => Some((file.clone(), Document::open(file)?)),
        None => None,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PenguinMesh")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "PenguinMesh",
        options,
        Box::new(move |_| {
            Ok(Box::new(App::new(
                opened,
                args.surface,
                args.volume,
                args.step,
                args.capture_window,
            )))
        }),
    )?;
    Ok(())
}
