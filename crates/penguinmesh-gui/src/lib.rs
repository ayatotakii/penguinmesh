//! The PenguinMesh window. `pmesh-gui` opens it on a computer
//! ([`desktop`]); a web page opens it in a browser ([`web`]).

// A web page leaves out what only the program on a computer does: the
// options of the command line, the log, the settings file, pictures to
// files.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports))]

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
mod tasks;
mod tell;
mod touch;
mod update;
mod words;

#[cfg(not(target_arch = "wasm32"))]
pub mod desktop;
#[cfg(target_arch = "wasm32")]
pub mod web;

mod background;
