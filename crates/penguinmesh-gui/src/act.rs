//! Doing lines of actions that were asked for over the connection for AI
//! clients (`docs/mcp-interface.md`, 4.7): in their order, through the
//! same functions of the document as the window calls and a replayed log
//! does (ADR 0010), each line a step to undo.
//!
//! The lines are done between the frames of the window. Generating a mesh
//! is waited for over as many frames as it takes, while the window goes
//! on: [`Act::advance`] is called again every frame until it gives the
//! answer.

use penguinmesh_mcp::tools::REFUSED;
use serde_json::{Value, json};

use crate::action::Action;
use crate::document::Document;

/// What a line waits for before the next is done.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Waiting {
    Nothing,
    /// The surface mesh being generated.
    Surface,
    /// The volume mesh being generated, or improved again.
    Volume,
    /// The volume layers, which are made again whenever
    /// something they depend on is set.
    Layers,
}

/// Lines being done.
pub struct Act {
    lines: Vec<(String, Action)>,
    /// How many lines were begun.
    at: usize,
    /// What is told of the lines that are done.
    done: Vec<Value>,
    waiting: Waiting,
    /// How a mesh that was waited for came out, once it has.
    outcome: Option<Result<(), String>>,
    /// Why the lines were stopped, if they were.
    stopped: Option<String>,
}

impl Act {
    /// Read the lines. If one cannot be read, or is of a kind that is not
    /// taken over the connection, none is done: the reason tells which.
    pub fn read(lines: &[String]) -> Result<Act, String> {
        let mut read = Vec::new();
        for (number, line) in lines.iter().enumerate() {
            let at = || format!("line {} ({})", number + 1, line.trim());
            let word = line.split_whitespace().next().unwrap_or_default();
            if REFUSED.contains(&word) {
                return Err(format!(
                    "{}: `{word}` is not done over this connection; opening, saving and \
                     exporting files are for the user to do in the window. No line was done.",
                    at()
                ));
            }
            let action: Action = line.parse().map_err(|e| {
                format!(
                    "{}: {e}. No line was done; `actions` lists what can be written.",
                    at()
                )
            })?;
            read.push((line.trim().to_string(), action));
        }
        if read.is_empty() {
            return Err("there are no lines".into());
        }
        Ok(Act {
            lines: read,
            at: 0,
            done: Vec::new(),
            waiting: Waiting::Nothing,
            outcome: None,
            stopped: None,
        })
    }

    /// The line that is being done or was done last.
    pub fn line(&self) -> &str {
        &self.lines[self.at.saturating_sub(1)].0
    }

    /// Tell how the surface mesh that was being generated came out, as
    /// the window finds it out.
    pub fn surface_came(&mut self, outcome: &Result<(), String>) {
        if self.waiting == Waiting::Surface {
            self.outcome = Some(outcome.clone());
        }
    }

    /// The same for the volume mesh.
    pub fn volume_came(&mut self, outcome: &Result<(), String>) {
        if self.waiting == Waiting::Volume {
            self.outcome = Some(outcome.clone());
        }
    }

    /// Do lines until one has to be waited for, or all are done. Returns
    /// the answer once there is nothing more to do: what was done and
    /// noted line by line, and whether and why the lines were stopped.
    pub fn advance(&mut self, document: &mut Document) -> Option<Value> {
        loop {
            // The line that was begun last.
            let failed = match self.waiting {
                Waiting::Nothing => None,
                Waiting::Layers if document.is_layering() => return None,
                Waiting::Layers => None,
                Waiting::Surface | Waiting::Volume => {
                    let busy = match self.waiting {
                        Waiting::Surface => document.is_generating(),
                        _ => document.is_filling(),
                    };
                    match self.outcome.take() {
                        // The volume layers are made again on
                        // a new surface mesh: the line waits for them too.
                        Some(Ok(())) if self.waiting == Waiting::Surface => {
                            self.waiting = Waiting::Layers;
                            continue;
                        }
                        Some(Ok(())) => None,
                        Some(Err(why)) => Some(why),
                        None if busy => return None,
                        // Neither being made nor made: it was stopped in
                        // the window.
                        None => Some("generating was cancelled in the window".to_string()),
                    }
                }
            };
            self.waiting = Waiting::Nothing;
            if self.done.len() < self.at {
                self.finish_line(document, failed);
            }
            if self.stopped.is_some() || self.at == self.lines.len() {
                document.journal.listen_no_more();
                return Some(self.answer(document));
            }
            // The next line.
            let action = self.lines[self.at].1.clone();
            if self.at == 0 {
                document.journal.note("from the AI connection:");
            }
            self.at += 1;
            document.journal.listen();
            if let Err(why) = document.apply(&action) {
                self.finish_line(document, Some(why));
                continue;
            }
            self.waiting = match action {
                Action::GenerateSurface { .. } => Waiting::Surface,
                Action::GenerateVolume { .. } | Action::ImproveVolume { .. } => Waiting::Volume,
                _ if document.is_layering() => Waiting::Layers,
                _ => Waiting::Nothing,
            };
        }
    }

    /// Put down what came of the line that was begun last.
    fn finish_line(&mut self, document: &mut Document, failed: Option<String>) {
        let line = &self.lines[self.at - 1].0;
        let mut told = json!({ "line": line, "done": failed.is_none() });
        if let Some(why) = &failed {
            told["error"] = why.as_str().into();
            self.stopped = Some(format!("line {} ({line}): {why}", self.at));
        }
        let noted = document.journal.heard();
        if !noted.is_empty() {
            told["noted"] = noted.into();
        }
        self.done.push(told);
    }

    fn answer(&self, document: &Document) -> Value {
        let done = self.done.iter().filter(|told| told["done"] == true).count();
        let (undo, redo) = document.undo_steps();
        let mut answer = json!({
            "lines": self.done,
            "done": done,
            "of": self.lines.len(),
            "undo_steps": undo,
            "redo_steps": redo,
        });
        if let Some(why) = &self.stopped {
            answer["stopped"] = why.as_str().into();
            answer["note"] = "The lines before the one that stopped are done and stay; `undo` \
                              takes them back one by one."
                .into();
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        let mut document = Document::open(Path::new(path)).unwrap();
        document.detect();
        document
    }

    fn lines(lines: &[&str]) -> Vec<String> {
        lines.iter().map(|line| line.to_string()).collect()
    }

    /// Do the lines as the window does, frame after frame.
    fn run(document: &mut Document, act: &mut Act) -> Value {
        for _ in 0..60_000 {
            if let Some(outcome) = document.poll_surface() {
                act.surface_came(&outcome);
            }
            if let Some(outcome) = document.poll_volume() {
                act.volume_came(&outcome);
            }
            document.poll_layers();
            if let Some(answer) = act.advance(document) {
                return answer;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("the lines were not done");
    }

    // 5: what `act` does is what the same actions do in the window, each
    // line a step to undo; undone, the project is as before.
    #[test]
    fn lines_are_done_as_in_the_window_and_can_be_undone() {
        let mut by_hand = sample();
        by_hand.set_segment_size(0.2);
        by_hand.end_drag();
        by_hand.set_ridge_segments(&[0, 1], 12);
        by_hand.end_drag();
        by_hand.set_ridges_locked(&[0], true);

        let mut document = sample();
        let before = document.project().clone();
        let steps = document.undo_steps().0;
        let ids: Vec<u32> = document.graph.ridges[..2]
            .iter()
            .map(|ridge| ridge.id)
            .collect();
        let text = [
            "segment-size 0.2".to_string(),
            format!("ridge-segments {},{} 12", ids[0], ids[1]),
            format!("lock-ridges {}", ids[0]),
        ];
        let mut act = Act::read(&text).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(
            (answer["done"].clone(), answer["of"].clone()),
            (3.into(), 3.into())
        );
        assert!(answer.get("stopped").is_none());
        assert_eq!(answer["lines"][1]["line"], text[1].as_str());
        assert_eq!(answer["undo_steps"], steps + 3);
        assert_eq!(document.project(), by_hand.project());
        for _ in 0..3 {
            document.undo();
        }
        assert_eq!(document.project(), &before);
        assert_eq!(document.undo_steps().0, steps);
    }

    // The knife along the surface, as `pmesh project knife --along`: the
    // numbers of the points along the line are noted, and with a distance
    // to snap within, a place close to a point of the part is that point.
    // The sample has 72 points, and its bottom is flat.
    #[test]
    fn a_line_along_the_surface_tells_its_points() {
        let first = |line: &str| -> u32 {
            let mut document = sample();
            let before = document.project().clone();
            let mut act = Act::read(&lines(&[line])).unwrap();
            let answer = run(&mut document, &mut act);
            assert_eq!(answer["done"], 1, "{answer}");
            let noted = answer["lines"][0]["noted"][0].as_str().unwrap().to_string();
            let points = noted.strip_prefix("line: points ").expect(&noted);
            assert!(points.split(',').count() >= 2, "{noted}");
            document.undo();
            assert_eq!(document.project(), &before);
            points.split(',').next().unwrap().parse().unwrap()
        };
        assert!(first("knife-along 0 0,0,1 0.00001,0.00002,0 1.5,0.7,0") >= 72);
        assert!(first("knife-along 0 0,0,1 s0.001 0.00001,0.00002,0 1.5,0.7,0") < 72);
        // Through all of the part: the line goes all around it.
        let mut document = sample();
        let through = lines(&["knife-through 0 1,0.5,9 s0.001 / d-2,-0.2,-8 d2,0.1,-8"]);
        let answer = run(&mut document, &mut Act::read(&through).unwrap());
        assert_eq!(answer["done"], 1, "{answer}");
        let noted = answer["lines"][0]["noted"][0].as_str().unwrap();
        assert!(noted.starts_with("line: points "), "{noted}");
        // A distance to snap within is not taken for a line that is cut
        // into what is seen alone.
        assert!(
            Act::read(&lines(&[
                "knife 0 1,0.5,9 s0.001 / d-0.4,-0.2,-8 d0.4,0.1,-8"
            ]))
            .is_err()
        );
    }

    // 4.7: a line that cannot be done stops the lines; those before it
    // stay done.
    #[test]
    fn a_line_that_cannot_be_done_stops_the_rest() {
        let mut document = sample();
        let steps = document.undo_steps().0;
        let text = lines(&[
            "segment-size 0.2",
            "ridge-segments 9999 4",
            "segment-size 0.3",
        ]);
        let mut act = Act::read(&text).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(
            (answer["done"].clone(), answer["of"].clone()),
            (1.into(), 3.into())
        );
        let stopped = answer["stopped"].as_str().unwrap();
        assert!(
            stopped.starts_with("line 2 (ridge-segments 9999 4):"),
            "{stopped}"
        );
        assert_eq!(answer["lines"].as_array().unwrap().len(), 2);
        assert_eq!(answer["lines"][1]["done"], false);
        assert_eq!(document.project().segment_size, Some(0.2));
        assert_eq!(document.undo_steps().0, steps + 1);
    }

    // 4.7, 5: no line is done if one cannot be read, and files are
    // neither opened nor written.
    #[test]
    fn lines_that_are_not_read_or_not_taken_do_nothing() {
        let unread = Act::read(&lines(&["segment-size 0.2", "fly away"]))
            .err()
            .unwrap();
        assert!(unread.starts_with("line 2 (fly away):"), "{unread}");
        assert!(unread.contains("No line was done"));
        for line in [
            "open /tmp/other.pmesh.json",
            "save /tmp/pmesh-act-must-not-be.pmesh.json",
            "export-surface /tmp/pmesh-act-must-not-be.vtk",
            "export-volume /tmp/pmesh-act-must-not-be.vtk",
            "export-part 0 /tmp/pmesh-act-must-not-be.stl",
        ] {
            let refused = Act::read(&lines(&["segment-size 0.2", line]))
                .err()
                .unwrap();
            assert!(
                refused.contains("is not done over this connection"),
                "{refused}"
            );
        }
        assert!(Act::read(&[]).is_err());
    }

    // 4.7: generating is waited for, and what the log notes of it is
    // told with its line.
    #[test]
    fn generating_is_waited_for_and_what_is_noted_is_told() {
        let mut document = sample();
        let text = lines(&[
            "segment-size 0.2",
            "generate-surface 0.3 0.25 0.5",
            "segment-size 0.25",
        ]);
        let mut act = Act::read(&text).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(answer["done"], 3, "{answer}");
        let noted = answer["lines"][1]["noted"][0].as_str().unwrap();
        assert!(noted.starts_with("surface mesh: "), "{noted}");
        assert!(noted.contains("triangles"), "{noted}");
        // The line after it was done once the mesh was there, which made
        // the mesh out of date.
        assert!(document.generated.is_some());
        assert!(document.surface_is_stale());
        // A volume mesh without a surface mesh that is up to date: the
        // line fails, and tells why.
        let mut act = Act::read(&lines(&["generate-volume none 0.25"])).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(answer["done"], 0, "{answer}");
        assert!(answer["stopped"].as_str().unwrap().starts_with("line 1"));
    }

    // 4.7: improving the volume mesh again is waited for, as generating
    // is, and what the log notes of it is told with its line. A line that
    // would change nothing says why.
    #[test]
    fn improving_the_volume_mesh_again_is_waited_for() {
        let mut document = sample();
        let text = lines(&[
            "segment-size 0.25",
            "generate-surface 0.25 0.25 0.5",
            "generate-volume none 0.25 30 0",
            "improve-volume 30 10",
        ]);
        let mut act = Act::read(&text).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(answer["done"], 4, "{answer}");
        let noted = answer["lines"][3]["noted"][0].as_str().unwrap();
        assert!(noted.starts_with("volume mesh improved: "), "{noted}");
        assert_eq!(
            (
                document.volume_improve_angle,
                document.volume_improve_rounds
            ),
            (30.0, 10)
        );
        assert!(!document.volume_is_stale() && !document.is_filling());
        let mut act = Act::read(&lines(&["improve-volume 30 0"])).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(answer["done"], 0, "{answer}");
        let stopped = answer["stopped"].as_str().unwrap();
        assert!(stopped.contains("nothing would change"), "{stopped}");
    }

    // 4.7: the volume layers are made again on a new surface
    // mesh, and the line that generated it waits for them: what is asked
    // for after the answer finds them there.
    #[test]
    fn the_layers_made_on_a_new_surface_mesh_are_waited_for() {
        let mut document = sample();
        let text = lines(&[
            "segment-size 0.25",
            "generate-surface 0.25 0.25 0.5",
            "patch-layers 0:0 0.02 1.5 3",
            "generate-surface 0.25 0.25 0.5",
        ]);
        let mut act = Act::read(&text).unwrap();
        let answer = run(&mut document, &mut act);
        assert_eq!(answer["done"], 4, "{answer}");
        assert!(!document.is_layering());
        assert!(document.layers.is_some() || document.layers_problem.is_some());
        let noted = answer["lines"][3]["noted"].as_array().unwrap();
        let of_layers = |note: &Value| note.as_str().unwrap().starts_with("layers");
        assert!(noted.iter().any(of_layers), "{noted:?}");
    }
}
