//! PenguinMesh as a web page: the window of `pmesh-gui` in the canvas of
//! `index.html`.

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast;

    // The page starts this program a second time, as a worker, for every
    // long computation: that one computes and opens no window.
    if penguinmesh_gui::web::work_for_page() {
        return;
    }
    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .and_then(|window| window.document())
            .and_then(|document| document.get_element_by_id("window"))
            .and_then(|element| element.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("the page has the canvas of the window");
        // A window that does not open is told to the page by `start`.
        let _ = penguinmesh_gui::web::start(canvas).await;
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!("penguinmesh-web runs in a web browser: `trunk serve` in crates/penguinmesh-web");
}
