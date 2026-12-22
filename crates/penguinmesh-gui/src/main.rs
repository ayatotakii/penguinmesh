//! `pmesh-gui`: the PenguinMesh window.

// On Windows the window opens without a console window behind it.
#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() -> std::process::ExitCode {
    penguinmesh_gui::desktop::main()
}
