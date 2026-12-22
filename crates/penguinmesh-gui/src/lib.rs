//! The PenguinMesh window. `pmesh-gui` opens it on a computer
//! ([`desktop`]); a web page opens it in a browser ([`web`]).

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

#[cfg(not(target_arch = "wasm32"))]
pub mod desktop;
#[cfg(target_arch = "wasm32")]
pub mod web;

mod background;
