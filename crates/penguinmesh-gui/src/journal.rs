//! A log of what is done in the window, written to a file as it happens,
//! to find out afterwards how a state came about, and to do the same
//! again with `pmesh-gui --replay` (ADR 0010).
//!
//! Every line begins with the time of day. A line with an action
//! (`action.rs`) follows; what merely happened (a result, an error) is
//! written as a comment, after a `#`.

use std::fs::File;
use std::io::{LineWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::action::Action;

/// How many logs of earlier sessions are kept.
const KEPT_LOGS: usize = 30;

/// The log of one session. Cloning gives another handle to the same log.
#[derive(Clone, Default)]
pub struct Journal {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Default)]
struct Inner {
    file: Option<LineWriter<File>>,
    path: Option<PathBuf>,
    /// A setting that is still being changed: only its last value is
    /// written, once something else is done.
    pending: Option<(String, String)>,
    /// What is noted while someone listens (see [`Journal::listen`]).
    heard: Option<Vec<String>>,
}

impl Journal {
    /// A log that writes nothing.
    pub fn off() -> Self {
        Journal::default()
    }

    /// Start the log of this session in the folder for logs, unless the
    /// environment variable `PENGUINMESH_LOG` is `off`. If the file cannot
    /// be made, nothing is logged; the work goes on all the same.
    pub fn start() -> Self {
        let journal = Journal::default();
        if std::env::var("PENGUINMESH_LOG").is_ok_and(|value| value == "off" || value == "0") {
            return journal;
        }
        let Some(folder) = log_folder() else {
            return journal;
        };
        if std::fs::create_dir_all(&folder).is_err() {
            return journal;
        }
        remove_old_logs(&folder);
        let now = now();
        let name = format!(
            "session-{}-{}.log",
            stamp(now)
                .replace(['-', ':'], "")
                .replace('T', "-")
                .trim_end_matches('Z'),
            std::process::id()
        );
        let Some(journal) = Journal::to_file(&folder.join(name)) else {
            return Journal::default();
        };
        journal.note(&format!(
            "PenguinMesh {} on {}, started {} (times are UTC)",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            stamp(now)
        ));
        journal.note("Replay with: pmesh-gui --replay FILE");
        journal
    }

    /// A log written to this file, which is made anew.
    pub fn to_file(path: &Path) -> Option<Self> {
        let file = File::create(path).ok()?;
        let journal = Journal::default();
        {
            let mut inner = journal.inner.lock().ok()?;
            inner.file = Some(LineWriter::new(file));
            inner.path = Some(path.to_path_buf());
        }
        Some(journal)
    }

    /// The file the log is written to, if it is.
    pub fn path(&self) -> Option<PathBuf> {
        self.inner.lock().ok()?.path.clone()
    }

    /// Something is about to be done to the document.
    pub fn action(&self, action: &Action) {
        self.write(|inner| {
            inner.flush_pending();
            inner.line(&format!("{}  {action}", clock(now())));
        });
    }

    /// A setting is changed. While the same setting (`key`) is changed
    /// again and again, as when it is dragged, only its last value is
    /// written: when something else is done, or the setting is let go of
    /// (`settle`).
    pub fn setting(&self, key: &str, action: &Action) {
        self.write(|inner| {
            if inner
                .pending
                .as_ref()
                .is_some_and(|(pending, _)| pending != key)
            {
                inner.flush_pending();
            }
            inner.pending = Some((key.to_string(), format!("{}  {action}", clock(now()))));
        });
    }

    /// The setting that was being changed is let go of.
    pub fn settle(&self) {
        self.write(Inner::flush_pending);
    }

    /// Something happened that is not an action: a result or an error.
    pub fn note(&self, text: &str) {
        self.write(|inner| {
            inner.flush_pending();
            for line in text.lines() {
                inner.line(&format!("{}  # {line}", clock(now())));
                if let Some(heard) = &mut inner.heard {
                    heard.push(line.to_string());
                }
            }
        });
    }

    /// Begin to keep what is noted from now on, the results and the
    /// errors, for [`Journal::heard`] to give: so that who asked for
    /// something can be told what came of it, in the words of the log. A
    /// log that writes nothing can be listened to all the same.
    pub fn listen(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.heard = Some(Vec::new());
        }
    }

    /// What was noted since [`Journal::listen`], which goes on.
    pub fn heard(&self) -> Vec<String> {
        let Ok(mut inner) = self.inner.lock() else {
            return Vec::new();
        };
        inner.heard.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Keep what is noted no longer.
    pub fn listen_no_more(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.heard = None;
        }
    }

    fn write(&self, what: impl FnOnce(&mut Inner)) {
        if let Ok(mut inner) = self.inner.lock()
            && (inner.file.is_some() || inner.heard.is_some())
        {
            what(&mut inner);
        }
    }
}

impl Inner {
    fn flush_pending(&mut self) {
        if let Some((_, line)) = self.pending.take() {
            self.line(&line);
        }
    }

    fn line(&mut self, line: &str) {
        if let Some(file) = &mut self.file {
            // A log that can no longer be written is given up, not the work.
            if writeln!(file, "{line}").is_err() {
                self.file = None;
            }
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.flush_pending();
    }
}

/// The action on a line of a log, if it has one: `Ok(None)` for a comment
/// and for an empty line.
pub fn action_of(line: &str) -> Result<Option<Action>, String> {
    let line = line.trim();
    // The time of day comes first.
    let rest = match line.split_once(char::is_whitespace) {
        Some((time, rest))
            if time.len() == 8 && time.chars().all(|c| c.is_ascii_digit() || c == ':') =>
        {
            rest.trim_start()
        }
        _ => line,
    };
    if rest.is_empty() || rest.starts_with('#') {
        return Ok(None);
    }
    rest.parse().map(Some)
}

/// A word of a line, in quotes if it needs them.
pub fn quoted(text: &str) -> String {
    let plain = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./=,:+@%".contains(c));
    if plain {
        text.to_string()
    } else {
        format!("'{}'", text.replace('\'', "'\\''"))
    }
}

/// A path as a word of a line. It is written in full, so that the line
/// means the same from any folder.
pub fn quoted_path(path: &Path) -> String {
    let full = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    quoted(&full.display().to_string())
}

/// The folder for the logs, as the system has it for programs: the state
/// folder on Linux, the log folder on macOS, the local data on Windows.
pub fn log_folder() -> Option<PathBuf> {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(target_os = "windows") {
        Some(var("LOCALAPPDATA")?.join("PenguinMesh").join("logs"))
    } else if cfg!(target_os = "macos") {
        Some(var("HOME")?.join("Library/Logs/PenguinMesh"))
    } else {
        let state = var("XDG_STATE_HOME").or_else(|| Some(var("HOME")?.join(".local/state")))?;
        Some(state.join("penguinmesh").join("logs"))
    }
}

/// Keep the newest logs only. Their names sort by the time they began.
fn remove_old_logs(folder: &Path) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    let mut logs: Vec<PathBuf> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            name.starts_with("session-") && name.ends_with(".log")
        })
        .collect();
    logs.sort();
    let excess = logs.len().saturating_sub(KEPT_LOGS - 1);
    for old in &logs[..excess] {
        let _ = std::fs::remove_file(old);
    }
}

/// The time now as a date and a time of day (UTC), as the log begins
/// with.
pub fn stamp_now() -> String {
    stamp(now())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The time of day, UTC.
fn clock(seconds: u64) -> String {
    let day = seconds % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, day / 60 % 60, day % 60)
}

/// Date and time, UTC, as in `2026-11-19T06:28:03Z`.
fn stamp(seconds: u64) -> String {
    // Days since 1970-01-01 to a date of the calendar (the algorithm of
    // Howard Hinnant's "civil_from_days").
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let of_era = days.rem_euclid(146_097);
    let year_of_era = (of_era - of_era / 1460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * of_year + 2) / 153;
    let day = of_year - (153 * shifted + 2) / 5 + 1;
    let month = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{}Z", clock(seconds))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_follow_the_calendar() {
        assert_eq!(stamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(stamp(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(stamp(1_795_069_683), "2026-11-19T06:28:03Z");
    }

    #[test]
    fn arguments_are_quoted_where_a_shell_needs_it() {
        assert_eq!(quoted("body"), "body");
        assert_eq!(quoted("0.25"), "0.25");
        assert_eq!(quoted("--min=-1,0,2"), "--min=-1,0,2");
        assert_eq!(quoted("inlet rim"), "'inlet rim'");
        assert_eq!(quoted("it's"), "'it'\\''s'");
        assert_eq!(quoted(""), "''");
    }

    #[test]
    fn a_setting_that_is_dragged_is_written_once() {
        let folder = std::env::temp_dir().join(format!("pmesh-journal-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("test.log");
        let journal = Journal::to_file(&path).unwrap();
        journal.action(&Action::ClearRidges);
        for size in [0.1, 0.11, 0.12] {
            journal.setting("size", &Action::SegmentSize(size));
        }
        journal.settle();
        // Let go of and taken again: a change of its own.
        journal.setting("size", &Action::SegmentSize(0.2));
        journal.setting("opacity", &Action::PartOpacity(0, 0.5));
        journal.note("surface mesh: 100 triangles");
        let text = std::fs::read_to_string(&path).unwrap();
        let actions: Vec<Option<Action>> =
            text.lines().map(|line| action_of(line).unwrap()).collect();
        assert_eq!(
            actions,
            [
                Some(Action::ClearRidges),
                Some(Action::SegmentSize(0.12)),
                Some(Action::SegmentSize(0.2)),
                Some(Action::PartOpacity(0, 0.5)),
                None,
            ]
        );
        assert!(
            text.lines()
                .last()
                .unwrap()
                .ends_with("# surface mesh: 100 triangles")
        );
        // Without a file nothing is written and nothing fails.
        Journal::off().action(&Action::Undo);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
