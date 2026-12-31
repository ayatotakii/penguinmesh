//! The window in a web browser.
//!
//! A page has no files and cannot wait for a dialog. What the user picks
//! to open is read into the memory of the page (`penguinmesh_core::files`)
//! and handed to the window at its next frame; what the window writes
//! there to save or export is downloaded at the next frame.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use eframe::egui;
use eframe::wasm_bindgen::{JsCast, JsValue};
use penguinmesh_core::files;
use penguinmesh_core::io::SURFACE_EXTENSIONS;

use crate::app::App;
use crate::document::Document;
use crate::journal::Journal;

/// The sample that the page begins with.
const SAMPLE: (&str, &[u8]) = (
    "box_cylinder.stl",
    include_bytes!("../../../samples/box_cylinder.stl"),
);

/// The files picked and not yet handed to the window; with each, whether
/// it is to be imported (and not opened).
static PICKED: Mutex<Vec<(bool, PathBuf)>> = Mutex::new(Vec::new());
/// The files that are downloaded once they are written.
static WANTED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
static CONTEXT: OnceLock<egui::Context> = OnceLock::new();

/// The path of the file called `name` in the memory of the page. It is
/// absolute, as the window makes the paths of the files it opens.
fn in_page(name: &str) -> PathBuf {
    Path::new("/").join(name)
}

fn name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Tell the page that the window stopped: it calls the function
/// `penguinmeshStopped` of the page with `why`, if the page has one.
fn tell_page_stopped(why: &str) {
    let Some(window) = web_sys::window() else {
        return;
    };
    if let Ok(told) = js_sys::Reflect::get(&window, &"penguinmeshStopped".into())
        && let Some(told) = told.dyn_ref::<js_sys::Function>()
    {
        let _ = told.call1(&window, &why.into());
    }
}

/// Open the window in `canvas`, with the sample. A panic ends the program
/// of a page for good, with the picture of the window left as it was: the
/// page is told ([`tell_page_stopped`]), to say so over the window.
pub async fn start(canvas: web_sys::HtmlCanvasElement) -> Result<(), JsValue> {
    let earlier = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        tell_page_stopped(&panic.to_string());
        earlier(panic);
    }));
    let started = start_window(canvas).await;
    if let Err(e) = &started {
        let why = e.as_string().unwrap_or_else(|| format!("{e:?}"));
        tell_page_stopped(&format!("The window could not be opened: {why}"));
    }
    started
}

async fn start_window(canvas: web_sys::HtmlCanvasElement) -> Result<(), JsValue> {
    eframe::WebRunner::new()
        .start(
            canvas,
            eframe::WebOptions::default(),
            Box::new(|creation| {
                let _ = CONTEXT.set(creation.egui_ctx.clone());
                let path = in_page(SAMPLE.0);
                files::put(&path, SAMPLE.1.to_vec());
                // `?surface` and `?volume` in the address make the meshes
                // of the sample right away, as the options of `pmesh-gui`
                // do.
                let asked = web_sys::window()
                    .and_then(|window| window.location().search().ok())
                    .unwrap_or_default();
                let (surface, volume) = (asked.contains("surface"), asked.contains("volume"));
                let opened = match Document::open(&path) {
                    Ok(mut document) => {
                        if surface || volume {
                            document.detect();
                        }
                        Some((path, document))
                    }
                    Err(e) => {
                        web_sys::console::error_1(&format!("the sample did not open: {e}").into());
                        None
                    }
                };
                let mut app = App::new(
                    opened,
                    surface,
                    volume,
                    None,
                    Journal::off(),
                    None,
                    Vec::new(),
                );
                if has_touch_screen() {
                    app.use_touch_screen(&creation.egui_ctx);
                }
                Ok(Box::new(app))
            }),
        )
        .await
}

/// Whether what points on this device is, first of all, a finger. Anywhere
/// else it is found out when a finger comes.
fn has_touch_screen() -> bool {
    web_sys::window()
        .and_then(|window| window.match_media("(pointer: coarse)").ok().flatten())
        .is_some_and(|query| query.matches())
}

fn on_android() -> bool {
    web_sys::window()
        .and_then(|window| window.navigator().user_agent().ok())
        .is_some_and(|agent| agent.contains("Android"))
}

/// Let the user pick files to open, or `many` to import. A project is
/// two files, which are picked together: the project and its geometry
/// file.
pub fn pick(many: bool) {
    wasm_bindgen_futures::spawn_local(async move {
        let mut dialog = rfd::AsyncFileDialog::new();
        if on_android() {
            // Where any file will do, Chrome on Android offers to take a
            // picture or to record a sound, too, and asks to be allowed to.
            // It does not where files are named that are neither. As it
            // does not know all of these, it still lets any file be picked.
            // Safari on an iPhone would leave out those that it does not
            // know, so they are named on Android only.
            let mut extensions = SURFACE_EXTENSIONS.to_vec();
            extensions.extend(["json", "geom"]);
            dialog = dialog.add_filter("PenguinMesh", &extensions);
        }
        let chosen = dialog.pick_files().await.unwrap_or_default();
        let mut paths = Vec::new();
        for file in chosen {
            let path = in_page(&file.file_name());
            files::put(&path, file.read().await);
            paths.push(path);
        }
        hand_over(many, paths);
    });
}

/// Read the files dropped on the page, to import them.
pub fn take_dropped(dropped: &[egui::DroppedFileHandle]) {
    if dropped.is_empty() {
        return;
    }
    let dropped = dropped.to_vec();
    wasm_bindgen_futures::spawn_local(async move {
        let mut paths = Vec::new();
        for file in &dropped {
            if let Ok(bytes) = file.bytes_async().await {
                let path = in_page(&name_of(file.path()));
                files::put(&path, bytes);
                paths.push(path);
            }
        }
        hand_over(true, paths);
    });
}

/// Give the files that were read into the memory to the window: all of
/// them to import (`many`), or one to open, the project if there is one.
/// A geometry file is not opened itself: its project reads it.
fn hand_over(many: bool, mut paths: Vec<PathBuf>) {
    paths.retain(|path| path.extension().is_none_or(|e| e != "geom"));
    if !many {
        let opened = paths
            .iter()
            .find(|path| penguinmesh_core::project::is_project_path(path))
            .or(paths.first())
            .cloned();
        paths = opened.into_iter().collect();
    }
    PICKED
        .lock()
        .expect("nothing fails with the list held")
        .extend(paths.into_iter().map(|path| (many, path)));
    if let Some(context) = CONTEXT.get() {
        context.request_repaint();
    }
}

/// Draw the window again soon: something arrived that it shows.
pub(crate) fn repaint() {
    if let Some(context) = CONTEXT.get() {
        context.request_repaint();
    }
}

pub use crate::background::work_for_page;

/// The files picked or dropped since the last call.
pub fn picked() -> Vec<(bool, PathBuf)> {
    std::mem::take(&mut PICKED.lock().expect("nothing fails with the list held"))
}

/// Where to write a file named like `default` that is then downloaded.
/// It is in a folder of its own, away from the files that were opened: a
/// part is read again from the file it came from.
pub fn save_as(default: &Path) -> Option<PathBuf> {
    let path = Path::new("/download").join(default.file_name()?);
    download_when_written(&path);
    Some(path)
}

/// Download the file at `path` once it is written.
pub fn download_when_written(path: &Path) {
    WANTED
        .lock()
        .expect("nothing fails with the list held")
        .push(path.to_owned());
}

/// Download the files of [`download_when_written`] that have been
/// written, and take them out of the memory: what could not be written
/// leaves nothing to download, and nothing of an earlier time is there.
pub fn download_written() {
    let wanted = std::mem::take(&mut *WANTED.lock().expect("nothing fails with the list held"));
    for path in wanted {
        if let Some(bytes) = files::take(&path) {
            let _ = download(&name_of(&path), &bytes);
        }
        // The geometry file goes with its project.
        if penguinmesh_core::project::is_project_path(&path) {
            let geometry = penguinmesh_core::geom::path_of(&path);
            if let Some(bytes) = files::take(&geometry) {
                let _ = download(&name_of(&geometry), &bytes);
            }
        }
    }
}

fn download(name: &str, bytes: &[u8]) -> Result<(), JsValue> {
    let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
    let blob = web_sys::Blob::new_with_u8_array_sequence(&parts)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)?;
    let document = web_sys::window()
        .and_then(|window| window.document())
        .ok_or("the page has no document")?;
    let link: web_sys::HtmlAnchorElement = document.create_element("a")?.dyn_into()?;
    link.set_href(&url);
    link.set_download(name);
    link.click();
    // The address is given up a while later: some browsers start the
    // download after this returns.
    let give_up = eframe::wasm_bindgen::closure::Closure::once_into_js(move || {
        let _ = web_sys::Url::revoke_object_url(&url);
    });
    if let Some(window) = web_sys::window() {
        window.set_timeout_with_callback_and_timeout_and_arguments_0(
            give_up.unchecked_ref(),
            60_000,
        )?;
    }
    Ok(())
}
