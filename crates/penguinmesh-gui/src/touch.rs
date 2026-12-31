//! Fingers on a touch screen, as the pointer that the window works with.
//!
//! What comes from a touch screen comes twice: as touches, and as a mouse
//! that follows the first finger. The mouse alone is not enough: a second
//! finger would drag what the first one holds, a finger lifted after a
//! pinch would click, and a swipe over a panel would change the number that
//! it began on. So the mouse is made again here from the touches:
//!
//! - one finger is the left button, pressed as long as it is down;
//! - with a second finger the button is let go, without a click, until all
//!   fingers are lifted: two fingers move the 3D view and zoom it, which
//!   the view reads from the touches themselves;
//! - over what scrolls, a finger is held back until it is clear what it
//!   does: up or down scrolls, whatever it is on; sideways drags; staying
//!   or lifted presses.

use std::collections::BTreeSet;

use eframe::egui::{
    Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, Rect, TouchId,
    TouchPhase, Vec2,
};

/// How far a finger moves, in points, before it is a drag or a swipe.
const SLACK: f32 = 6.0;
/// How long a finger stays, in seconds, before it is a press.
const STAY: f64 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Doing {
    /// No finger is down.
    Nothing,
    /// A finger is down, and it is not clear yet what it does.
    Held { at: Pos2, since: f64 },
    /// The button is pressed, by a finger that is there now.
    Pressed { at: Pos2 },
    /// A swipe, up or down: the pointer stays where it began.
    Scrolling { last: Pos2 },
    /// More than one finger is down, or was since the first came down.
    Several,
}

#[derive(Debug)]
pub struct Fingers {
    down: BTreeSet<TouchId>,
    doing: Doing,
    /// Whether the pointer is a finger, or was one when it was there last.
    pointing: bool,
}

impl Default for Fingers {
    fn default() -> Self {
        Fingers {
            down: BTreeSet::new(),
            doing: Doing::Nothing,
            pointing: false,
        }
    }
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

impl Fingers {
    /// Whether a finger waits for what it does to become clear: this must
    /// be asked again soon, also when nothing else happens.
    pub fn waiting(&self) -> bool {
        matches!(self.doing, Doing::Held { .. })
    }

    /// Whether the pointer is a finger, and not a mouse: until a mouse is
    /// moved or pressed.
    pub fn pointing(&self) -> bool {
        self.pointing
    }

    /// The events of a frame, with the pointer made from the fingers, where
    /// there are any; those of a mouse stay as they are. `scrolls` are the
    /// places of the window where a finger scrolls.
    pub fn follow(&mut self, events: Vec<Event>, time: f64, scrolls: &[Rect]) -> Vec<Event> {
        let touched = |event: &Event| matches!(event, Event::Touch { .. });
        if self.down.is_empty() && !events.iter().any(touched) {
            let mouse = |event: &Event| {
                matches!(event, Event::PointerMoved(_) | Event::PointerButton { .. })
            };
            if events.iter().any(mouse) {
                self.pointing = false;
            }
            return events;
        }
        self.pointing = true;
        let mut out = Vec::with_capacity(events.len() + 3);
        for event in events {
            match event {
                Event::PointerMoved(_)
                | Event::PointerGone
                | Event::PointerButton {
                    button: PointerButton::Primary,
                    ..
                } => {}
                Event::Touch { id, phase, pos, .. } => {
                    out.push(event);
                    match phase {
                        TouchPhase::Start => self.start(id, pos, time, scrolls, &mut out),
                        TouchPhase::Move => self.moved(id, pos, &mut out),
                        TouchPhase::End => self.end(id, true, &mut out),
                        TouchPhase::Cancel => self.end(id, false, &mut out),
                    }
                }
                other => out.push(other),
            }
        }
        if let Doing::Held { at, since } = self.doing
            && time - since >= STAY
        {
            self.press(at, &mut out);
        }
        out
    }

    fn press(&mut self, at: Pos2, out: &mut Vec<Event>) {
        out.push(Event::PointerMoved(at));
        out.push(button(at, true));
        self.doing = Doing::Pressed { at };
    }

    /// Let the button go where it is, so that nothing is clicked.
    fn let_go(at: Pos2, out: &mut Vec<Event>) {
        // Something that moved this far was no click, also back where it
        // was.
        out.push(Event::PointerMoved(at + Vec2::splat(1e3)));
        out.push(Event::PointerMoved(at));
        out.push(button(at, false));
        out.push(Event::PointerGone);
    }

    fn start(&mut self, id: TouchId, at: Pos2, time: f64, scrolls: &[Rect], out: &mut Vec<Event>) {
        self.down.insert(id);
        if self.down.len() > 1 {
            match self.doing {
                Doing::Pressed { at } => Fingers::let_go(at, out),
                _ => out.push(Event::PointerGone),
            }
            self.doing = Doing::Several;
        } else if scrolls.iter().any(|place| place.contains(at)) {
            self.doing = Doing::Held { at, since: time };
        } else {
            self.press(at, out);
        }
    }

    fn moved(&mut self, id: TouchId, to: Pos2, out: &mut Vec<Event>) {
        if !self.down.contains(&id) {
            return;
        }
        match self.doing {
            Doing::Held { at, .. } => {
                let way = to - at;
                if way.length() <= SLACK {
                } else if way.y.abs() > way.x.abs() {
                    out.push(Event::PointerMoved(at));
                    self.doing = Doing::Scrolling { last: at };
                    self.moved(id, to, out);
                } else {
                    self.press(at, out);
                    self.moved(id, to, out);
                }
            }
            Doing::Pressed { .. } => {
                out.push(Event::PointerMoved(to));
                self.doing = Doing::Pressed { at: to };
            }
            Doing::Scrolling { last } => {
                out.push(Event::MouseWheel {
                    unit: MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, to.y - last.y),
                    phase: TouchPhase::Move,
                    source: MouseWheelSource::Unknown,
                    modifiers: Modifiers::NONE,
                });
                self.doing = Doing::Scrolling { last: to };
            }
            Doing::Nothing | Doing::Several => {}
        }
    }

    /// A finger is lifted, or with `clicks` false taken away by the system.
    fn end(&mut self, id: TouchId, clicks: bool, out: &mut Vec<Event>) {
        if !self.down.remove(&id) || !self.down.is_empty() {
            return;
        }
        match self.doing {
            Doing::Held { at, .. } if clicks => {
                self.press(at, out);
                out.push(button(at, false));
                out.push(Event::PointerGone);
            }
            Doing::Pressed { at } if clicks => {
                out.push(button(at, false));
                out.push(Event::PointerGone);
            }
            Doing::Pressed { at } => Fingers::let_go(at, out),
            _ => out.push(Event::PointerGone),
        }
        self.doing = Doing::Nothing;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{TouchDeviceId, pos2};

    fn touch(id: u64, phase: TouchPhase, x: f32, y: f32) -> Event {
        Event::Touch {
            device_id: TouchDeviceId(0),
            id: TouchId(id),
            phase,
            pos: pos2(x, y),
            force: None,
        }
    }

    /// What the fingers do to the pointer, in short: the button pressed and
    /// let go, moves, turns of the wheel, and the pointer gone.
    fn told(events: &[Event]) -> String {
        (events.iter())
            .filter_map(|event| match event {
                Event::PointerButton { pressed, .. } => Some(if *pressed { 'P' } else { 'R' }),
                Event::PointerMoved(_) => Some('m'),
                Event::PointerGone => Some('g'),
                Event::MouseWheel { .. } => Some('w'),
                _ => None,
            })
            .collect()
    }

    const PANEL: Rect = Rect {
        min: pos2(0.0, 500.0),
        max: pos2(400.0, 800.0),
    };

    fn play(steps: &[(f64, Event)]) -> Vec<String> {
        let mut fingers = Fingers::default();
        (steps.iter())
            .map(|(time, event)| told(&fingers.follow(vec![event.clone()], *time, &[PANEL])))
            .collect()
    }

    use TouchPhase::{Cancel, End, Move, Start};

    #[test]
    fn a_mouse_is_left_alone() {
        let events = vec![
            Event::PointerMoved(pos2(1.0, 2.0)),
            button(pos2(1.0, 2.0), true),
        ];
        let mut fingers = Fingers::default();
        assert_eq!(fingers.follow(events.clone(), 0.0, &[PANEL]), events);
        // Also after a finger was there.
        fingers.follow(vec![touch(1, Start, 5.0, 5.0)], 1.0, &[]);
        fingers.follow(vec![touch(1, End, 5.0, 5.0)], 1.1, &[]);
        assert_eq!(fingers.follow(events.clone(), 2.0, &[PANEL]), events);
    }

    #[test]
    fn the_mouse_that_comes_with_a_finger_is_not_taken_twice() {
        let mut fingers = Fingers::default();
        let at = pos2(10.0, 10.0);
        let events = vec![button(at, true), touch(1, Start, 10.0, 10.0)];
        assert_eq!(told(&fingers.follow(events, 0.0, &[])), "mP");
        let events = vec![
            button(at, false),
            Event::PointerGone,
            touch(1, End, 10.0, 10.0),
        ];
        assert_eq!(told(&fingers.follow(events, 0.1, &[])), "Rg");
    }

    #[test]
    fn a_second_finger_lets_go_until_all_are_lifted() {
        let steps = [
            (0.0, touch(1, Start, 100.0, 100.0)),
            (0.1, touch(1, Move, 120.0, 100.0)),
            (0.2, touch(2, Start, 200.0, 100.0)),
            (0.3, touch(1, Move, 90.0, 100.0)),
            (0.4, touch(1, End, 90.0, 100.0)),
            (0.5, touch(2, Move, 210.0, 100.0)),
            (0.6, touch(2, End, 210.0, 100.0)),
            (0.7, touch(3, Start, 100.0, 100.0)),
        ];
        assert_eq!(play(&steps), ["mP", "m", "mmRg", "", "", "", "g", "mP"]);
    }

    #[test]
    fn a_finger_on_a_panel_scrolls_drags_or_clicks() {
        // Up or down: nothing is pressed, whatever is under the finger.
        let steps = [
            (0.0, touch(1, Start, 100.0, 600.0)),
            (0.02, touch(1, Move, 101.0, 604.0)),
            (0.04, touch(1, Move, 102.0, 612.0)),
            (0.06, touch(1, Move, 160.0, 615.0)),
            (0.08, touch(1, End, 160.0, 615.0)),
        ];
        assert_eq!(play(&steps), ["", "", "mw", "w", "g"]);
        // Sideways: a drag, from where the finger came down.
        let steps = [
            (0.0, touch(1, Start, 100.0, 600.0)),
            (0.02, touch(1, Move, 110.0, 602.0)),
            (0.04, touch(1, Move, 120.0, 650.0)),
            (0.06, touch(1, End, 120.0, 650.0)),
        ];
        assert_eq!(play(&steps), ["", "mPm", "m", "Rg"]);
        // Lifted at once: a click.
        let steps = [
            (0.0, touch(1, Start, 100.0, 600.0)),
            (0.1, touch(1, End, 100.0, 600.0)),
        ];
        assert_eq!(play(&steps), ["", "mPRg"]);
    }

    #[test]
    fn a_finger_that_stays_on_a_panel_presses() {
        let mut fingers = Fingers::default();
        fingers.follow(vec![touch(1, Start, 100.0, 600.0)], 0.0, &[PANEL]);
        assert!(fingers.waiting());
        assert_eq!(told(&fingers.follow(Vec::new(), 0.1, &[PANEL])), "");
        assert_eq!(told(&fingers.follow(Vec::new(), 0.3, &[PANEL])), "mP");
        assert!(!fingers.waiting());
    }

    #[test]
    fn a_touch_taken_away_by_the_system_clicks_nothing() {
        let steps = [
            (0.0, touch(1, Start, 100.0, 100.0)),
            (0.1, touch(1, Cancel, 100.0, 100.0)),
            (0.2, touch(1, Start, 100.0, 600.0)),
            (0.3, touch(1, Cancel, 100.0, 600.0)),
        ];
        assert_eq!(play(&steps), ["mP", "mmRg", "", "g"]);
    }
}
