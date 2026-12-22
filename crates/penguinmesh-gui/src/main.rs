//! `pmesh-gui`: the PenguinMesh window.

// On Windows the window opens without a console window behind it. The
// tests of this program stay programs of the console.
#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod act;
mod action;
mod app;
mod camera;
mod clip;
mod document;
mod headless;
mod icons;
mod journal;
mod knife_tool;
mod listen;
mod messages;
mod pick;
mod renderer;
mod replay;
mod scene;
mod settings;
mod stroke;
mod tell;
mod words;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use eframe::egui;

use crate::action::Action;
use crate::app::{App, Mode};
use crate::document::Document;
use crate::journal::Journal;
use crate::renderer::ViewStyle;
use crate::settings::Settings;

#[derive(Parser)]
#[command(name = "pmesh-gui", version, about = "PenguinMesh graphical interface")]
struct Args {
    /// Project file to open (.pmesh.json), or another file to open as a
    /// new project of one part.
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
    /// Do again what the log of an earlier session says, then show what
    /// it leaves. The lines are printed as they are done. Nothing is
    /// saved or exported.
    #[arg(long, value_name = "LOG", conflicts_with = "file")]
    replay: Option<PathBuf>,
    /// Write no log of what is done in the window, for this run.
    #[arg(long)]
    no_log: bool,
    /// Start with the connection for AI clients switched on, as the AI
    /// button of the window does: an AI client can then work on the window through
    /// pmesh-mcp, the MCP server of PenguinMesh.
    #[arg(long)]
    mcp: bool,
    /// Open the window at this step of the work: geometry, ridges, surface
    /// or volume.
    #[arg(long, value_name = "STEP", value_parser = parse_step)]
    step: Option<Mode>,
    /// Select these ridges, by their numbers, once the window is up: for
    /// pictures of the panel of selected ridges.
    #[arg(long, value_name = "RIDGES", value_delimiter = ',', hide = true)]
    select: Vec<u32>,
    /// Before the picture of the window is taken, drag with the left
    /// button from one place of the window to another, in points:
    /// X0,Y0,X1,Y1. With a fifth number that is not 0 the button stays
    /// down.
    #[arg(
        long,
        value_name = "X0,Y0,X1,Y1",
        hide = true,
        requires = "capture_window"
    )]
    drag: Vec<String>,
    /// After the drags, turn the wheel with the pointer at a place of the
    /// window: X,Y,NOTCHES, away from the user positive.
    #[arg(
        long,
        value_name = "X,Y,NOTCHES",
        hide = true,
        requires = "capture_window"
    )]
    wheel: Vec<String>,
    /// Cut the view of the parts at a plane from the start, as Cut in the
    /// Geometry step does: AXIS,AT,SIDE with x, y or z, a coordinate, and
    /// above or below for the side that stays.
    #[arg(long, value_name = "AXIS,AT,SIDE", hide = true, value_parser = parse_cut)]
    view_cut: Vec<penguinmesh_core::knife::Cut>,
    /// Start with the knife of the Geometry step in hand: `free`, or `x`,
    /// `y` or `z` for a line along that axis; with `-through` after it
    /// (`free-through`), for a line cut through the part.
    #[arg(long, value_name = "LINE", hide = true)]
    knife: Option<String>,
}

fn parse_cut(text: &str) -> Result<penguinmesh_core::knife::Cut, String> {
    let fields: Vec<&str> = text.split(',').collect();
    let parsed = match fields[..] {
        [axis, at, side] => ["x", "y", "z"]
            .iter()
            .position(|&name| name == axis)
            .zip(at.parse().ok())
            .zip(match side {
                "above" => Some(true),
                "below" => Some(false),
                _ => None,
            }),
        _ => None,
    };
    parsed
        .map(|((axis, at), keep_above)| penguinmesh_core::knife::Cut {
            axis,
            at,
            keep_above,
            within: 0.0,
        })
        .ok_or("expected AXIS,AT,SIDE, like x,0,above".into())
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
    use_console_of_parent();
    back_to_folder_of_caller();
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// On Windows, a program that opens no console window has nowhere to
/// write: what it prints (the help, an error) goes to the console it was
/// started from, if there is one. Started by a double click, there is
/// none and nothing is printed.
#[cfg(windows)]
fn use_console_of_parent() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process: u32) -> i32;
    }
    // SAFETY: a call of the system with a constant; it fails without any
    // effect where the parent has no console.
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(windows))]
fn use_console_of_parent() {}

/// Started from the AppImage of Linux, the program runs in a folder of the
/// AppImage; the folder it was started from is in `OWD`. A file given by a
/// relative path is found from there.
fn back_to_folder_of_caller() {
    if std::env::var_os("APPIMAGE").is_some()
        && let Some(folder) = std::env::var_os("OWD")
    {
        let _ = std::env::set_current_dir(folder);
    }
}

/// The document to begin with: the file given, or what the log to replay
/// leaves. What is done is written to `journal`.
fn load(args: &Args, journal: &Journal) -> Result<Option<(PathBuf, Document)>, String> {
    if let Some(log) = &args.replay {
        let document = replay::replay(log, journal, |line| eprintln!("{line}"))?;
        Ok(document.map(|document| (document.default_path(), document)))
    } else if let Some(file) = &args.file {
        journal.action(&Action::Open(file.clone()));
        let mut document = Document::open(file).inspect_err(|e| {
            journal.note(&format!("open failed: {e}"));
        })?;
        document.journal = journal.clone();
        // A surface that is opened has no ridges; one that is to be
        // meshed right away gets those that Detect finds.
        if (args.surface || args.volume) && !penguinmesh_core::project::is_project_path(file) {
            document.detect();
        }
        Ok(Some((file.clone(), document)))
    } else {
        Ok(None)
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    if let (Some(picture), true) = (
        &args.screenshot,
        args.file.is_some() || args.replay.is_some(),
    ) {
        let Some((_, mut document)) = load(&args, &Journal::off())? else {
            return Err("the log opens nothing to take a picture of".into());
        };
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

    // A run that only takes a picture of the window is not a session of
    // work.
    let journal = if args.no_log || args.capture_window.is_some() {
        Journal::off()
    } else {
        Journal::start()
    };
    // A file given on the command line that cannot be opened is reported
    // here, in the terminal the command was typed in, not in a window.
    let opened = load(&args, &journal)?;
    let drags = args
        .drag
        .iter()
        .map(|drag| {
            let numbers: Result<Vec<f32>, _> = drag.split(',').map(str::parse).collect();
            numbers
                .ok()
                .filter(|numbers| numbers.len() >= 4)
                .ok_or(format!("--drag {drag}: expected X0,Y0,X1,Y1"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let wheels = args
        .wheel
        .iter()
        .map(|wheel| {
            let numbers: Result<Vec<f32>, _> = wheel.split(',').map(str::parse).collect();
            numbers
                .ok()
                .filter(|numbers| numbers.len() == 3)
                .ok_or(format!("--wheel {wheel}: expected X,Y,NOTCHES"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PenguinMesh")
            // The name of the desktop entry of the Linux packages, by which
            // the desktop finds the icon of the running window.
            .with_app_id("pmesh-gui")
            .with_icon(window_icon())
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    // A picture of the window is the same for everyone.
    let settings = match args.capture_window {
        Some(_) => Settings::default(),
        None => Settings::load(),
    };
    eframe::run_native(
        "PenguinMesh",
        options,
        Box::new(move |_| {
            Ok(Box::new(
                App::new(
                    opened,
                    args.surface,
                    args.volume,
                    args.step,
                    journal,
                    args.capture_window,
                    args.select,
                )
                .with_drags(&drags)
                .with_wheels(&wheels)
                .with_view_cuts(&args.view_cut)
                .with_knife(args.knife.as_deref())
                .with_ai(args.mcp)
                .with_settings(settings),
            ))
        }),
    )?;
    Ok(())
}

/// The icon of the window: the picture in `assets/icon.png`, which is
/// part of the executable.
fn window_icon() -> egui::IconData {
    let mut reader = png::Decoder::new(std::io::Cursor::new(
        &include_bytes!("../assets/icon.png")[..],
    ))
    .read_info()
    .expect("the icon is a PNG file");
    let mut rgba = vec![
        0;
        reader
            .output_buffer_size()
            .expect("the icon fits in memory")
    ];
    let info = reader
        .next_frame(&mut rgba)
        .expect("the icon is a PNG file");
    assert_eq!(
        (info.color_type, info.bit_depth),
        (png::ColorType::Rgba, png::BitDepth::Eight)
    );
    rgba.truncate(info.buffer_size());
    egui::IconData {
        rgba,
        width: info.width,
        height: info.height,
    }
}
