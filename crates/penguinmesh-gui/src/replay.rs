//! Doing again what the log of a session says (ADR 0010).

use std::path::Path;
use std::time::Duration;

use crate::action::Action;
use crate::document::Document;
use crate::journal::{Journal, action_of};

/// Do the actions of a log, in their order, through the same functions of
/// the document as the window calls. Returns the document they leave, if
/// they open one.
///
/// - Every line is passed to `tell` before it is done, so that the line at
///   which the program stops is known.
/// - An action that fails is told and passed over, as the window goes on
///   after showing an error.
/// - Generating is waited for, unless the log cancels it next.
/// - Nothing is written to files: saving and exporting are left out.
/// - What is done is written to `journal`, the log of this session.
pub fn replay(
    log: &Path,
    journal: &Journal,
    mut tell: impl FnMut(&str),
) -> Result<Option<Document>, String> {
    let text = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
    // Read all of it first: a log that is not understood is not begun.
    let mut actions = Vec::new();
    for (number, line) in text.lines().enumerate() {
        match action_of(line) {
            Ok(Some(action)) => actions.push(action),
            Ok(None) => {}
            Err(e) => return Err(format!("{}, line {}: {e}", log.display(), number + 1)),
        }
    }
    journal.note(&format!("replay of {}", log.display()));
    let mut document: Option<Document> = None;
    for (at, action) in actions.iter().enumerate() {
        tell(&action.to_string());
        if matches!(action, Action::Open(_) | Action::New) {
            journal.action(action);
            let opened = match action {
                Action::Open(path) => Document::open(path),
                _ => Document::empty(),
            };
            match opened {
                Ok(mut opened) => {
                    opened.journal = journal.clone();
                    document = Some(opened);
                }
                Err(e) => {
                    journal.note(&format!("open failed: {e}"));
                    tell(&format!("  failed: {e}"));
                }
            }
            continue;
        }
        let Some(document) = &mut document else {
            tell("  failed: nothing is open");
            continue;
        };
        if let Err(e) = document.apply(action) {
            tell(&format!("  failed: {e}"));
            continue;
        }
        let next = actions.get(at + 1);
        let outcome = match action {
            Action::GenerateSurface { .. } if next != Some(&Action::CancelSurface) => {
                wait(document, Document::poll_surface)
            }
            Action::GenerateVolume { .. } | Action::ImproveVolume { .. }
                if next != Some(&Action::CancelVolume) =>
            {
                wait(document, Document::poll_volume)
            }
            _ => Ok(()),
        };
        if let Err(e) = outcome {
            tell(&format!("  failed: {e}"));
        }
    }
    journal.note("end of the replay");
    Ok(document)
}

/// Wait for a mesh that is being generated.
fn wait(
    document: &mut Document,
    poll: impl Fn(&mut Document) -> Option<Result<(), String>>,
) -> Result<(), String> {
    loop {
        if let Some(outcome) = poll(document) {
            return outcome;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::project::Source;

    fn sample() -> std::path::PathBuf {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        ))
        .to_path_buf()
    }

    /// The states a document goes back through by undoing, newest first.
    fn history(mut document: Document) -> Vec<penguinmesh_core::project::Project> {
        let mut states = vec![document.project().clone()];
        while document.can_undo() {
            document.undo();
            states.push(document.project().clone());
        }
        states
    }

    /// A session with settings that are dragged, undo and redo, and
    /// actions that fail, leaves the same document when its log is
    /// replayed, with the same steps to undo.
    #[test]
    fn a_replayed_log_leaves_the_same_document() {
        let folder = std::env::temp_dir().join(format!("pmesh-replay-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let log = folder.join("session.log");
        let journal = Journal::to_file(&log).unwrap();

        journal.action(&Action::Open(sample()));
        let mut doc = Document::open(&sample()).unwrap();
        doc.journal = journal.clone();
        // A surface that is opened has no ridges.
        doc.detect();
        // Dragged: one step to undo, and one line.
        doc.set_segment_size(0.2);
        doc.set_segment_size(0.15);
        doc.end_drag();
        // Dragged again: a step of its own.
        doc.set_segment_size(0.12);
        doc.end_drag();
        doc.set_ridge_segments(&[0, 1], 12);
        doc.end_drag();
        doc.set_ridge_growth(&[1], 2.0);
        doc.end_drag();
        doc.set_ridges_locked(&[0], true);
        doc.set_ridge_name(2, "inlet rim").unwrap();
        // The top of the box has a hole and cannot be a grid of
        // quadrilaterals: fails, here and when replayed, and the replay
        // goes on.
        assert!(
            doc.set_patch_method(6, penguinmesh_core::surface::PatchMethod::StructuredQuads)
                .is_err()
        );
        let ridge = doc.graph.ridges[5].points.clone();
        doc.delete_ridges(&[5]);
        doc.undo();
        doc.undo();
        doc.redo();
        doc.delete_ridges(&[3]);
        doc.add_ridge(&ridge[..2]);
        let part = doc
            .add_shape(Source::Box {
                min: [-3.0, -3.0, -3.0],
                max: [5.0, 5.0, 5.0],
            })
            .unwrap();
        doc.rename_part(part, "far field").unwrap();
        // A name that is taken: fails, here and when replayed.
        assert!(doc.rename_part(part, "box_cylinder").is_err());
        doc.set_part_mesh_size(part, Some(1.0));
        doc.end_drag();
        doc.set_part_opacity(part, 0.4);
        doc.set_part_visible(0, false);
        doc.set_shape(
            part,
            Source::Sphere {
                center: [1.0, 1.0, 0.5],
                radius: 6.0,
                subdivisions: 3,
            },
        )
        .unwrap();
        doc.undo();
        doc.save(&folder.join("case.pmesh.json")).unwrap();
        doc.surface_max_size = 0.3;
        doc.start_surface();
        wait(&mut doc, Document::poll_surface).unwrap();
        let triangles = doc.generated.as_ref().unwrap().surface.mesh.triangles.len();
        std::fs::remove_file(folder.join("case.pmesh.json")).unwrap();

        let mut told = Vec::new();
        let again = replay(&log, &Journal::off(), |line| told.push(line.to_string()))
            .unwrap()
            .unwrap();
        assert_eq!(
            told.iter()
                .filter(|line| line.starts_with("  failed"))
                .count(),
            2
        );
        assert!(
            told.iter().any(|line| line.starts_with(
                "  failed: patch 6 of part 'box_cylinder' cannot be a structured grid"
            )),
            "{told:?}"
        );

        assert_eq!(
            again
                .generated
                .as_ref()
                .unwrap()
                .surface
                .mesh
                .triangles
                .len(),
            triangles
        );
        // Replaying saves nothing.
        assert!(!folder.join("case.pmesh.json").exists());
        assert_eq!(history(again), history(doc));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_log_that_is_not_understood_is_not_begun() {
        let folder = std::env::temp_dir().join(format!("pmesh-replay-bad-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let log = folder.join("bad.log");
        std::fs::write(
            &log,
            "08:00:00  # a note\n08:00:01  undo\n08:00:02  fly away\n",
        )
        .unwrap();
        let error = replay(&log, &Journal::off(), |_| panic!("nothing is done"))
            .err()
            .unwrap();
        assert!(error.contains("line 3"), "{error}");
        std::fs::remove_dir_all(folder).unwrap();
    }
}
