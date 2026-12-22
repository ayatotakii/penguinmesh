//! The files that the core reads and writes.
//!
//! On a computer they are the files of the system. A program in a web
//! browser has no files: there, what is written is kept in memory under
//! its path, and what is read comes from there. The page puts in what the
//! user chose to open ([`put`]) and takes out what is to be downloaded
//! ([`take`]).

use std::io;
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
mod place {
    use super::*;

    pub type Created = std::fs::File;

    pub fn read(path: &Path) -> io::Result<Vec<u8>> {
        std::fs::read(path)
    }

    pub fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
        std::fs::write(path, bytes)
    }

    pub fn create(path: &Path) -> io::Result<Created> {
        std::fs::File::create(path)
    }

    pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
        std::fs::rename(from, to)
    }

    pub fn is_file(path: &Path) -> bool {
        path.is_file()
    }

    pub fn absolute(path: &Path) -> io::Result<PathBuf> {
        std::path::absolute(path)
    }
}

#[cfg(target_arch = "wasm32")]
mod place {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    static KEPT: Mutex<BTreeMap<PathBuf, Vec<u8>>> = Mutex::new(BTreeMap::new());

    fn kept() -> std::sync::MutexGuard<'static, BTreeMap<PathBuf, Vec<u8>>> {
        KEPT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// What is written to it is kept under its path when it is dropped.
    pub struct Created {
        path: PathBuf,
        bytes: Vec<u8>,
    }

    impl io::Write for Created {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Created {
        fn drop(&mut self) {
            kept().insert(self.path.clone(), std::mem::take(&mut self.bytes));
        }
    }

    pub fn read(path: &Path) -> io::Result<Vec<u8>> {
        kept()
            .get(path)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such file in this page"))
    }

    pub fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
        kept().insert(path.to_owned(), bytes.to_vec());
        Ok(())
    }

    pub fn create(path: &Path) -> io::Result<Created> {
        Ok(Created {
            path: path.to_owned(),
            bytes: Vec::new(),
        })
    }

    pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
        let bytes = kept()
            .remove(from)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such file in this page"))?;
        kept().insert(to.to_owned(), bytes);
        Ok(())
    }

    pub fn is_file(path: &Path) -> bool {
        kept().contains_key(path)
    }

    pub fn absolute(path: &Path) -> io::Result<PathBuf> {
        Ok(Path::new("/").join(path))
    }

    /// Keep `bytes` as the file at `path`.
    pub fn put(path: &Path, bytes: Vec<u8>) {
        kept().insert(path.to_owned(), bytes);
    }

    /// Take the file at `path` out of the memory.
    pub fn take(path: &Path) -> Option<Vec<u8>> {
        kept().remove(path)
    }
}

pub use place::Created;
#[cfg(target_arch = "wasm32")]
pub use place::{put, take};

/// The bytes of the file at `path`.
pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    place::read(path.as_ref())
}

/// The text of the file at `path`.
pub fn read_to_string(path: impl AsRef<Path>) -> io::Result<String> {
    String::from_utf8(read(path)?)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "the file is not UTF-8 text"))
}

/// Write `bytes` as the file at `path`.
pub fn write(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    place::write(path.as_ref(), bytes.as_ref())
}

/// A new file at `path` to write to.
pub fn create(path: impl AsRef<Path>) -> io::Result<Created> {
    place::create(path.as_ref())
}

/// Give the file at `from` the path `to`.
pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    place::rename(from.as_ref(), to.as_ref())
}

/// Whether there is a file at `path`.
pub fn is_file(path: impl AsRef<Path>) -> bool {
    place::is_file(path.as_ref())
}

/// `path` from the root: a relative one is taken from the folder that the
/// program runs in (in a browser, from the root of the memory).
pub fn absolute(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    place::absolute(path.as_ref())
}
