//! Work that goes on while the window stays in use.

/// Start `work` beside the window. A program in a web browser cannot
/// start threads: there, `work` is done before this returns.
pub fn run(work: impl FnOnce() + Send + 'static) {
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(work);
    #[cfg(target_arch = "wasm32")]
    work();
}
