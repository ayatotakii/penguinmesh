//! The knife of the Geometry step: a line drawn in the view is cut into
//! the surface of the part under it, which gets points along it (see
//! `penguinmesh_core::score`). The line is drawn by dragging, from
//! anywhere in the view to anywhere: it is cut wherever a part is seen
//! under it. It is straight from where the drag began while Shift is held
//! or an axis is set, and with an axis it goes along that axis as the
//! view shows it. The line is cut into the surface that is seen, or, with
//! `through`, into all of the part under it, behind what is seen as well.

use glam::{DVec3, Vec2};
use penguinmesh_core::knife::Cut;
use penguinmesh_core::score::{Glance, Place};

use crate::camera::Camera;
use crate::document::Document;
use crate::pick::{Pointer, pick_place};

/// How far the pointer moves, in pixels, before a line drawn by hand gets
/// its next point.
const STEP: f32 = 4.0;
/// How far a line drawn by hand may pass a point of it that is left out,
/// in pixels: the line is cut in as few straight pieces as follow it so
/// closely.
const SLACK: f32 = 1.5;
/// How far apart the looks along a piece of the line are, in pixels: they
/// tell where a part is seen under it.
const LOOK: f32 = 3.0;

/// Which of the knife's keys counts as pressed, given which went down and
/// whether Ctrl, the command key or Alt is held: the first that went down,
/// and none with one of those held, when the keys mean something else
/// (Ctrl+Z undoes, Ctrl+Y does again, Ctrl+C copies).
pub fn key_alone<const N: usize>(pressed: [bool; N], with_command: bool) -> Option<usize> {
    if with_command {
        return None;
    }
    pressed.iter().position(|&key| key)
}

/// What the pointer does in the view, in pixels of the view.
#[derive(Debug, Clone, Copy, Default)]
pub struct Input {
    /// The button went down here and a drag began.
    pub pressed: Option<Vec2>,
    /// The button is down and the pointer is here.
    pub held: Option<Vec2>,
    /// The button came up.
    pub released: bool,
    /// The line is to be straight (Shift).
    pub straight: bool,
}

#[derive(Default)]
pub struct KnifeTool {
    /// Whether dragging in the view cuts a line.
    pub on: bool,
    /// The axis the line goes along, if it is held to one: 0 for x.
    pub axis: Option<usize>,
    /// Whether the line is cut through all of the part under it, behind
    /// what is seen as well.
    pub through: bool,
    /// With `through`: a point of the part closer to the line than this
    /// is taken to be on it.
    pub snap: f64,
    /// The line being drawn, as the pointer went.
    line: Option<Vec<Vec2>>,
}

/// The points of a line that are needed to follow it within `SLACK`
/// (Ramer, Douglas and Peucker): its ends, and between two points that
/// are kept, the point furthest from the straight line between them, as
/// long as one is further than that.
fn corners(line: &[Vec2]) -> Vec<Vec2> {
    let mut kept = vec![false; line.len()];
    if let (Some(first), Some(last)) = (kept.first_mut(), line.len().checked_sub(1)) {
        *first = true;
        kept[last] = true;
        let mut open = vec![(0, last)];
        while let Some((a, b)) = open.pop() {
            let along = (line[b] - line[a]).normalize_or_zero();
            let off = |p: Vec2| {
                let from = p - line[a];
                (from - along * from.dot(along)).length()
            };
            let furthest = (a + 1..b).max_by(|&i, &j| off(line[i]).total_cmp(&off(line[j])));
            if let Some(i) = furthest.filter(|&i| off(line[i]) > SLACK) {
                kept[i] = true;
                open.extend([(a, i), (i, b)]);
            }
        }
    }
    let points = line.iter().zip(kept);
    points.filter(|&(_, kept)| kept).map(|(&p, _)| p).collect()
}

impl KnifeTool {
    /// Drop the line being drawn.
    pub fn cancel(&mut self) {
        self.line = None;
    }

    pub fn is_drawing(&self) -> bool {
        self.line.is_some()
    }

    /// The line being drawn, in pixels of the view.
    pub fn pixels(&self) -> &[Vec2] {
        self.line.as_deref().unwrap_or(&[])
    }

    /// Follow the pointer: begin a line where the button goes down, draw
    /// it while it is dragged, and cut it into the part under it when the
    /// button comes up. Returns what was done then, in words, or why it
    /// could not be; nothing for a line that is too short to be one or
    /// passes over no part.
    pub fn follow(
        &mut self,
        input: &Input,
        document: &mut Document,
        camera: &Camera,
        view_size: Vec2,
        cuts: &[Cut],
    ) -> Option<Result<String, String>> {
        if let Some(position) = input.pressed {
            self.line = Some(vec![position]);
        }
        // In an orthographic view the eye is far away, and a direction to
        // look in is the way all along from there: only its end is told
        // well enough by numbers that are rounded.
        let eye = camera.seen_from();
        let to = |point: DVec3| {
            if camera.orthographic {
                point - eye
            } else {
                (point - eye).normalize()
            }
        };
        // As far from the eye as the middle of the scene: well in the view.
        let middle = (document.scene.origin - eye)
            .length()
            .max(f64::from(document.scene.radius));
        let reach = if camera.orthographic { 1.0 } else { middle };
        // A point of the line of sight through a pixel, about there.
        let under = |document: &Document, pixel: Vec2| {
            let (from, direction) = camera.ray(pixel, view_size);
            let far = if camera.orthographic {
                f64::from(document.scene.radius)
            } else {
                middle
            };
            document.scene.origin + from.as_dvec3() + direction.as_dvec3() * far
        };
        let pixel_of = |document: &Document, point: DVec3| {
            let seen = camera.project(document.scene.to_local(point.to_array()), view_size);
            seen.map(|(pixel, _)| pixel)
        };
        if let (Some(line), Some(mut position)) = (&mut self.line, input.held) {
            // Along an axis: the pointer is taken to the line through the
            // start that the axis is seen as. Lines along an axis are all
            // seen to run to one point of the view, where the eye looks
            // along the axis; seen from the side, they are parallel.
            let start = line[0];
            if let Some(axis) = self.axis {
                let mut along = DVec3::ZERO;
                along[axis] = middle.min(1e3 * f64::from(document.scene.radius));
                // Seen orthographically, they are all parallel.
                let vanishing = if camera.orthographic {
                    None
                } else {
                    pixel_of(document, eye + along).or_else(|| pixel_of(document, eye - along))
                };
                let direction = match vanishing {
                    Some(vanishing) => (vanishing - start).normalize_or_zero(),
                    None => {
                        let start_at = under(document, start);
                        let seen = pixel_of(document, start_at + along * 0.01);
                        seen.map_or(Vec2::ZERO, |to| (to - start).normalize_or_zero())
                    }
                };
                position = start + direction * (position - start).dot(direction);
            }
            if input.straight || self.axis.is_some() {
                line.truncate(1);
                line.push(position);
            } else if line
                .last()
                .is_none_or(|last| position.distance(*last) >= STEP)
            {
                line.push(position);
            }
        }
        if !input.released {
            return None;
        }
        let drawn = self.line.take()?;
        let drawn = corners(&drawn);
        let length: f32 = drawn.windows(2).map(|w| w[0].distance(w[1])).sum();
        // A click, or a drag too short to be a line: nothing is cut, and
        // nothing is said, as when a line is drawn beside the parts. Lines
        // are tried out.
        if drawn.len() < 2 || length < LOOK {
            return None;
        }
        // A look at a pixel: the direction of sight, and what is under it.
        let look = |document: &Document, position: Vec2, snap: bool| {
            let pointer = Pointer {
                reach: crate::pick::REACH,
                camera,
                scene: &document.scene,
                position,
                view_size,
                cuts,
                hidden: &[],
            };
            match pick_place(document.mesh(), &pointer, snap) {
                // To a point or an edge that the place is taken to.
                Some((triangle, place, at)) => (to(DVec3::from(at)), Some((triangle, place))),
                None => (to(under(document, position)), None),
            }
        };
        // The ends of the straight pieces first, then the looks between.
        let ends: Vec<_> = drawn.iter().map(|&p| look(document, p, true)).collect();
        let mut pieces = Vec::new();
        for (pixels, pair) in drawn.windows(2).zip(ends.windows(2)) {
            let steps = (pixels[0].distance(pixels[1]) / LOOK).ceil().max(1.0) as usize;
            let mut piece = vec![pair[0]];
            for i in 1..steps {
                let part = i as f64 / steps as f64;
                let direction = pair[0].0.lerp(pair[1].0, part);
                let seen = pixel_of(document, eye + direction * reach)
                    .and_then(|pixel| look(document, pixel, false).1);
                piece.push((direction, seen));
            }
            piece.push(pair[1]);
            pieces.push(piece);
        }
        // The part the line is cut into: the first it is seen over.
        let seen = pieces.iter().flatten().filter_map(|&(_, seen)| seen);
        let part = seen
            .filter_map(|(triangle, _)| document.part_of_triangle(triangle))
            .next();
        let part = part?;
        let glance = |&(direction, seen): &(DVec3, Option<_>)| Glance {
            direction: direction.to_array(),
            place: seen
                .and_then(|(triangle, place)| document.own_place(triangle, place))
                .filter(|&(of, _)| of == part)
                .map(|(_, place)| place),
        };
        let pieces: Vec<Vec<Glance>> = if self.through {
            // Through the part: the corners of the line alone, each with
            // the point or the edge it was taken to.
            let corners = ends.iter().map(glance).map(|corner| Glance {
                place: corner
                    .place
                    .filter(|place| !matches!(place, Place::Face(..))),
                ..corner
            });
            vec![corners.collect()]
        } else {
            pieces
                .iter()
                .map(|piece| piece.iter().map(glance).collect())
                .collect()
        };
        Some(document.score(part, eye.to_array(), &pieces, self.through, self.snap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const SIZE: Vec2 = Vec2::new(800.0, 600.0);

    fn cube() -> Document {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/cases/cube.stl");
        Document::open_detected(Path::new(path))
    }

    fn drag(
        knife: &mut KnifeTool,
        document: &mut Document,
        camera: &Camera,
        through: &[Vec2],
        straight: bool,
    ) -> Option<Result<String, String>> {
        let press = Input {
            pressed: Some(through[0]),
            held: Some(through[0]),
            straight,
            ..Input::default()
        };
        knife.follow(&press, document, camera, SIZE, &[]);
        for pair in through.windows(2) {
            for step in 1..=20 {
                let held = Input {
                    held: Some(pair[0] + (pair[1] - pair[0]) * step as f32 / 20.0),
                    straight,
                    ..Input::default()
                };
                knife.follow(&held, document, camera, SIZE, &[]);
            }
        }
        let release = Input {
            released: true,
            ..Input::default()
        };
        knife.follow(&release, document, camera, SIZE, &[])
    }

    #[test]
    fn keys_held_with_ctrl_set_no_axis() {
        // Z alone sets the axis.
        assert_eq!(key_alone([false, false, true], false), Some(2));
        assert_eq!(key_alone([true, false, false], false), Some(0));
        assert_eq!(key_alone([false, false, false], false), None);
        // Ctrl+Z undoes and Ctrl+Y does again: neither sets an axis.
        assert_eq!(key_alone([false, false, true], true), None);
        assert_eq!(key_alone([false, true, false], true), None);
    }

    // A drag from beside a cube, across it, to beside it again cuts a
    // line into the faces that are seen under it: the cube gets points,
    // keeps its ridges, and Undo takes the line away.
    #[test]
    fn a_drag_from_beside_a_part_to_beside_it_cuts_a_line() {
        for orthographic in [false, true] {
            let mut document = cube();
            let mut camera = document.scene.fitted_camera();
            camera.orthographic = orthographic;
            let before = document.mesh().points.len();
            let ridges = document.graph.ridges.len();
            let mut knife = KnifeTool::default();
            // The corners of the view are beside the cube.
            let (from, to) = (Vec2::new(5.0, 280.0), Vec2::new(795.0, 330.0));
            let done = drag(&mut knife, &mut document, &camera, &[from, to], false);
            let done = done.unwrap().unwrap();
            assert!(done.contains("Cut a line"), "{done}");
            assert!(!knife.is_drawing());
            assert!(document.mesh().points.len() > before);
            assert_eq!(document.graph.ridges.len(), ridges);
            // Nearly straight by hand: cut as one straight piece, with points
            // on edges only. Two faces are seen under the line, each of two
            // triangles: a point on each of the two edges where the cube
            // turns away from the eye, on the edge between the faces, and on
            // the diagonal of each face.
            assert_eq!(document.mesh().points.len(), before + 5);
            let mesh = document.mesh();
            for p in &mesh.points[before..] {
                let on_edge = p.iter().filter(|&&x| x == 0.0 || x == 1.0).count() >= 2;
                let on_diagonal = p.iter().any(|&x| x == 0.0 || x == 1.0);
                assert!(on_edge || on_diagonal, "{p:?} is inside a triangle");
                // And under the line that was drawn.
                let seen = camera.project(document.scene.to_local(*p), SIZE).unwrap().0;
                let along = (to - from).normalize();
                let off = ((seen - from) - along * (seen - from).dot(along)).length();
                assert!(off < 1.0, "{p:?} is seen {off} pixels off the line");
            }
            document.undo();
            assert_eq!(document.mesh().points.len(), before);
            // Beside the cube altogether: nothing is cut, and it is no
            // failure.
            let beside = [Vec2::new(5.0, 5.0), Vec2::new(60.0, 20.0)];
            let done = drag(&mut knife, &mut document, &camera, &beside, false);
            assert!(done.is_none());
            assert_eq!(document.mesh().points.len(), before);
            assert!(!knife.is_drawing());
        }
    }

    // Cut through, the same drag cuts the faces behind as well: the line
    // goes all around the cube, and every point of it is seen under the
    // line that was drawn.
    #[test]
    fn a_drag_cuts_through_the_part_behind_what_is_seen() {
        for orthographic in [false, true] {
            let mut document = cube();
            let mut camera = document.scene.fitted_camera();
            camera.orthographic = orthographic;
            let before = document.mesh().points.len();
            let (from, to) = (Vec2::new(5.0, 280.0), Vec2::new(795.0, 330.0));
            let mut knife = KnifeTool::default();
            drag(&mut knife, &mut document, &camera, &[from, to], false)
                .unwrap()
                .unwrap();
            let seen_only = document.mesh().points.len() - before;
            document.undo();
            knife.through = true;
            let done = drag(&mut knife, &mut document, &camera, &[from, to], false);
            let done = done.unwrap().unwrap();
            assert!(done.contains("Cut a line"), "{done}");
            let mesh = document.mesh();
            // As many points again behind: around the cube, the line crosses
            // an edge or a diagonal of every face it passes.
            assert!(mesh.points.len() - before > seen_only, "{done}");
            for p in &mesh.points[before..] {
                let seen = camera.project(document.scene.to_local(*p), SIZE).unwrap().0;
                let along = (to - from).normalize();
                let off = ((seen - from) - along * (seen - from).dot(along)).length();
                assert!(off < 1.0, "{p:?} is seen {off} pixels off the line");
            }
            // Every edge of the cube's surface still has two triangles.
            let mut sides = std::collections::BTreeMap::new();
            for t in &mesh.triangles {
                for i in 0..3 {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    *sides.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            assert!(sides.values().all(|&n| n == 2));
            document.undo();
            assert_eq!(document.mesh().points.len(), before);
        }
    }

    // With Shift the line is straight from where the drag began, and with
    // an axis it goes along the axis as the view shows it.
    #[test]
    fn a_line_is_straight_or_along_an_axis() {
        let mut document = cube();
        let camera = document.scene.fitted_camera();
        let center = SIZE / 2.0;
        let from = center + Vec2::new(-30.0, 20.0);
        let wander = [
            from,
            from + Vec2::new(20.0, -30.0),
            from + Vec2::new(50.0, 5.0),
            from + Vec2::new(60.0, 25.0),
        ];
        let mut knife = KnifeTool::default();
        let hold = |knife: &mut KnifeTool, document: &mut Document, straight: bool| {
            for (i, &at) in wander.iter().enumerate() {
                let held = Input {
                    pressed: (i == 0).then_some(at),
                    held: Some(at),
                    straight,
                    ..Input::default()
                };
                knife.follow(&held, document, &camera, SIZE, &[]);
            }
        };
        hold(&mut knife, &mut document, false);
        assert_eq!(knife.pixels().len(), 4);
        hold(&mut knife, &mut document, true);
        assert_eq!(knife.pixels(), [from, wander[3]]);
        // Along an axis: the end is on the line through the start that
        // the axis is seen as.
        for axis in 0..3 {
            knife.axis = Some(axis);
            hold(&mut knife, &mut document, false);
            let line = knife.pixels().to_vec();
            assert_eq!(line.len(), 2);
            // Every line along the axis is seen to run to the point where
            // the eye looks along the axis.
            let eye = document.scene.origin + camera.eye().as_dvec3();
            let mut along = DVec3::ZERO;
            along[axis] = 10.0;
            let pixel = |p: DVec3| {
                let seen = camera.project(document.scene.to_local(p.to_array()), SIZE);
                seen.map(|(pixel, _)| pixel)
            };
            let vanishing = pixel(eye + along).or(pixel(eye - along)).unwrap();
            let direction = (vanishing - from).normalize();
            let end = line[1] - from;
            let off = (end - direction * end.dot(direction)).length();
            assert!(off < 2.0, "axis {axis}: {off} pixels off its line");
        }
        knife.cancel();
        assert!(!knife.is_drawing());
        // Seen orthographically, every line along an axis is seen the same
        // way: as the axis is in the corner of the view.
        let mut camera = camera;
        camera.orthographic = true;
        for (axis, seen) in camera.axes_on_screen().into_iter().enumerate() {
            let mut knife = KnifeTool {
                axis: Some(axis),
                ..KnifeTool::default()
            };
            for (i, &at) in wander.iter().enumerate() {
                let held = Input {
                    pressed: (i == 0).then_some(at),
                    held: Some(at),
                    ..Input::default()
                };
                knife.follow(&held, &mut document, &camera, SIZE, &[]);
            }
            let end = knife.pixels()[1] - from;
            let direction = Vec2::new(seen.x, -seen.y).normalize();
            let off = (end - direction * end.dot(direction)).length();
            assert!(off < 0.5, "axis {axis}: {off} pixels off its line");
        }
    }

    #[test]
    fn a_line_by_hand_keeps_the_points_it_turns_at() {
        let straight: Vec<Vec2> = (0..=10).map(|i| Vec2::new(i as f32 * 10.0, 0.4)).collect();
        assert_eq!(corners(&straight).len(), 2);
        let mut bent = straight.clone();
        bent.extend((1..=10).map(|i| Vec2::new(100.0, i as f32 * 10.0)));
        assert_eq!(
            corners(&bent),
            [
                Vec2::new(0.0, 0.4),
                Vec2::new(100.0, 0.4),
                Vec2::new(100.0, 100.0)
            ]
        );
    }
}
