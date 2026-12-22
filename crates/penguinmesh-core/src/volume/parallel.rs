//! Work that is the same for every tetrahedron and changes nothing, shared
//! out among threads. The results come back in the order of the
//! tetrahedra, so they do not depend on the number of threads (theory
//! guide, volume meshing 6.3).

/// Below this many items the work is done on one thread: starting threads
/// would take longer.
const SMALLEST_SHARE: usize = 4096;

/// The number of threads to use: `0` for one on every processor.
pub(super) fn thread_count(threads: usize) -> usize {
    // A program in a web browser cannot start threads.
    if cfg!(target_arch = "wasm32") {
        return 1;
    }
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// `f` of each of `items`, in their order, computed on up to `threads`
/// threads.
pub(super) fn map<I: Sync, T: Send>(
    items: &[I],
    threads: usize,
    f: impl Fn(&I) -> T + Sync,
) -> Vec<T> {
    filter_map(items, threads, |item| Some(f(item)))
}

/// The values of `f` of `items` that are there, in the order of the
/// items, computed on up to `threads` threads.
pub(super) fn filter_map<I: Sync, T: Send>(
    items: &[I],
    threads: usize,
    f: impl Fn(&I) -> Option<T> + Sync,
) -> Vec<T> {
    let threads = thread_count(threads)
        .min(items.len() / SMALLEST_SHARE)
        .max(1);
    if threads == 1 {
        return items.iter().filter_map(f).collect();
    }
    let share = items.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let parts: Vec<_> = items
            .chunks(share)
            .map(|part| scope.spawn(|| part.iter().filter_map(&f).collect::<Vec<T>>()))
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().expect("a thread of the volume mesher failed"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_results_are_in_order_whatever_the_threads() {
        let items: Vec<u64> = (0..50_000).collect();
        let one = map(&items, 1, |&x| x * x % 977);
        for threads in [0, 2, 3, 7, 64] {
            assert_eq!(map(&items, threads, |&x| x * x % 977), one);
        }
        let odd = |&x: &u64| (x % 3 == 1).then_some(x * 7 % 101);
        let some: Vec<u64> = items.iter().filter_map(odd).collect();
        for threads in [1, 0, 2, 3, 7, 64] {
            assert_eq!(filter_map(&items, threads, odd), some);
        }
    }
}
