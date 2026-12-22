//! Threads that share a piece of work.

/// Run `work` on `threads` threads at once and, on the calling thread,
/// `meanwhile`; return when all have returned. A program in a web browser
/// cannot start threads: there, `work` runs once on the calling thread,
/// and `meanwhile` after it.
pub(crate) fn run(threads: usize, work: impl Fn() + Sync, meanwhile: impl FnOnce()) {
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(&work);
        }
        meanwhile();
    });
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        work();
        meanwhile();
    }
}
