//! The plane a mesh is cut open at for looking inside, and the handle in
//! the 3D view that the plane is moved and tilted by.
//!
//! The plane is kept as a direction and a place between the two ends of
//! what it cuts, so that it stays inside when that is made anew. The
//! handle is worked out here from the camera alone; the window draws it
//! and feeds the pointer in.

use glam::{DVec3, Vec2, Vec3};

use crate::camera::Camera;

/// A box, by its lowest and its highest corner.
pub type Bounds = ([f64; 3], [f64; 3]);

/// The box around points, if there are any.
pub fn bounds_of(points: impl IntoIterator<Item = [f64; 3]>) -> Option<Bounds> {
    let mut bounds: Option<Bounds> = None;
    for p in points {
        let (low, high) = bounds.get_or_insert((p, p));
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    bounds
}

/// A plane in the coordinates of the model: the points `p` with
/// `normal · p = offset`. What lies on the side its normal points to is
/// taken away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    pub normal: [f64; 3],
    pub offset: f64,
}

impl Plane {
    /// Whether something with its middle at `p` is kept.
    pub fn keeps(&self, p: [f64; 3]) -> bool {
        DVec3::from(self.normal).dot(DVec3::from(p)) < self.offset
    }

    /// The point of the plane nearest to `p`.
    pub fn nearest(&self, p: DVec3) -> DVec3 {
        let normal = DVec3::from(self.normal);
        p + (self.offset - normal.dot(p)) * normal
    }

    /// Where the plane passes through the box: the corners of a convex
    /// polygon, going around. Fewer than three where it misses the box.
    pub fn outline(&self, bounds: &Bounds) -> Vec<DVec3> {
        let normal = DVec3::from(self.normal);
        let corner = |k: usize| {
            DVec3::new(
                if k & 1 == 0 { bounds.0[0] } else { bounds.1[0] },
                if k & 2 == 0 { bounds.0[1] } else { bounds.1[1] },
                if k & 4 == 0 { bounds.0[2] } else { bounds.1[2] },
            )
        };
        let mut found: Vec<DVec3> = Vec::new();
        for a in 0..8usize {
            for axis in 0..3 {
                let b = a | 1 << axis;
                if b == a {
                    continue;
                }
                let (p, q) = (corner(a), corner(b));
                let (dp, dq) = (normal.dot(p) - self.offset, normal.dot(q) - self.offset);
                if (dp <= 0.0) != (dq <= 0.0) {
                    found.push(p + (q - p) * (dp / (dp - dq)));
                }
            }
        }
        if found.len() < 3 {
            return Vec::new();
        }
        // Around their middle, in the plane.
        let middle = found.iter().copied().sum::<DVec3>() / found.len() as f64;
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        found.sort_by(|p, q| {
            let angle = |p: &DVec3| (*p - middle).dot(v).atan2((*p - middle).dot(u));
            angle(p).total_cmp(&angle(q))
        });
        found
    }
}

/// Where something is cut open: the direction of the plane, and its place
/// between the two ends of the thing along that direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clip {
    /// The unit normal of the plane. What lies on the side it points to
    /// is taken away.
    pub normal: [f64; 3],
    /// The place of the plane, from 0 at the end the normal points away
    /// from to 1 at the end it points to.
    pub position: f64,
}

/// The fold within which a normal that is tilted by hand is set straight
/// along an axis: its cosine.
const SNAP_COS: f64 = 0.9976; // 4 degrees

impl Clip {
    /// A plane across an axis (0, 1 or 2 for x, y, z) that takes away
    /// what lies further along it.
    pub fn across(axis: usize, position: f64) -> Clip {
        let mut normal = [0.0; 3];
        normal[axis.min(2)] = 1.0;
        Clip { normal, position }
    }

    /// The same with a normal of length one and a place from 0 to 1.
    pub fn valid(self) -> Clip {
        let normal = DVec3::from(self.normal);
        let normal = if normal.is_finite() {
            normal.try_normalize().unwrap_or(DVec3::X)
        } else {
            DVec3::X
        };
        Clip {
            normal: normal.to_array(),
            position: if self.position.is_finite() {
                self.position.clamp(0.0, 1.0)
            } else {
                0.5
            },
        }
    }

    /// The two ends of the box along the normal.
    fn range(&self, bounds: &Bounds) -> (f64, f64) {
        let normal = DVec3::from(self.normal);
        let middle = 0.5 * (DVec3::from(bounds.0) + DVec3::from(bounds.1));
        let half = 0.5 * (DVec3::from(bounds.1) - DVec3::from(bounds.0));
        let reach = normal.abs().dot(half);
        let at = normal.dot(middle);
        (at - reach, at + reach)
    }

    /// The plane, for something in this box.
    pub fn plane(&self, bounds: &Bounds) -> Plane {
        let (low, high) = self.range(bounds);
        Plane {
            normal: self.normal,
            offset: low + self.position * (high - low),
        }
    }

    /// The plane with this normal through this point, for something in
    /// this box: no further out than the ends of the box.
    pub fn through(normal: DVec3, point: DVec3, bounds: &Bounds) -> Clip {
        let clip = Clip {
            normal: normal.to_array(),
            position: 0.0,
        }
        .valid();
        let (low, high) = clip.range(bounds);
        let position = if high > low {
            (DVec3::from(clip.normal).dot(point) - low) / (high - low)
        } else {
            0.5
        };
        Clip { position, ..clip }.valid()
    }

    /// The same plane, taking away the other side.
    pub fn flipped(self) -> Clip {
        Clip {
            normal: (-DVec3::from(self.normal)).to_array(),
            position: 1.0 - self.position,
        }
    }

    /// The axis the normal lies along, if it lies along one exactly, and
    /// whether it points the way the axis does.
    pub fn axis(&self) -> Option<(usize, bool)> {
        (0..3).find_map(|axis| {
            let along = self.normal[axis];
            (along.abs() == 1.0 && (0..3).all(|k| k == axis || self.normal[k] == 0.0))
                .then_some((axis, along > 0.0))
        })
    }
}

/// A direction set straight along an axis where it is within a few
/// degrees of it.
pub fn snapped(normal: DVec3) -> DVec3 {
    for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
        let along = normal.dot(axis);
        if along.abs() > SNAP_COS {
            return axis * along.signum();
        }
    }
    normal
}

/// What of the handle the pointer is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grip {
    /// The knob at the end of the stem: it tilts the plane.
    Knob,
    /// The stem: it moves the plane along its normal.
    Stem,
    /// The plane itself, which moves as the stem does.
    Sheet,
}

/// The length of the stem on the screen, the size of the knob, and how
/// near the pointer has to be, in pixels.
const STEM: f32 = 58.0;
pub const KNOB: f32 = 6.0;
const NEAR: f32 = 10.0;

/// The handle of a plane as the camera sees it. Positions on the screen
/// are in pixels of the view, from its top left corner; points are in the
/// local frame of the scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Handle {
    /// The plane where it passes through the box, as far as it lies in
    /// front of the camera.
    pub outline: Vec<Vec2>,
    /// The foot of the stem, on the plane.
    pub anchor: Vec3,
    pub anchor_at: Vec2,
    /// The end of the stem, where the knob is.
    pub knob_at: Vec2,
    /// The unit normal of the plane.
    pub normal: Vec3,
    /// The length of the stem in the scene.
    pub stem: f32,
}

impl Handle {
    /// The handle of the plane through the corners `outline` (going
    /// around, in the local frame) with the unit normal `normal`. Its stem
    /// stands at `foot` if that is given: the point a plane that is
    /// being tilted turns about. None where nothing of the plane is in
    /// the view.
    pub fn new(
        camera: &Camera,
        view_size: Vec2,
        outline: &[Vec3],
        normal: Vec3,
        foot: Option<Vec3>,
    ) -> Option<Handle> {
        if outline.len() < 3 {
            return None;
        }
        // What lies in front of the camera, a little beyond its near
        // plane.
        let depth = |p: Vec3| camera.in_front(p);
        let mut front: Vec<Vec3> = Vec::new();
        for (k, &p) in outline.iter().enumerate() {
            let q = outline[(k + 1) % outline.len()];
            let (dp, dq) = (depth(p), depth(q));
            if dp >= 0.0 {
                front.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                front.push(p + (q - p) * (dp / (dp - dq)));
            }
        }
        if front.len() < 3 {
            return None;
        }
        let on_screen: Vec<Vec2> = front
            .iter()
            .filter_map(|&p| camera.project(p, view_size).map(|(pixel, _)| pixel))
            .collect();
        if on_screen.len() < 3 {
            return None;
        }
        // The stem stands in the middle of the plane, or of what is seen
        // of the plane if that middle is out of the view.
        let inside = |p: Vec2| {
            let margin = STEM;
            p.x >= margin
                && p.y >= margin
                && p.x <= view_size.x - margin
                && p.y <= view_size.y - margin
        };
        let middle = front.iter().copied().sum::<Vec3>() / front.len() as f32;
        let anchor = match (foot, camera.project(middle, view_size)) {
            (Some(foot), _) => foot,
            (None, Some((pixel, _))) if inside(pixel) => middle,
            _ => {
                let seen = clipped_to_view(&on_screen, view_size);
                if seen.len() < 3 {
                    return None;
                }
                let pixel = seen.iter().copied().sum::<Vec2>() / seen.len() as f32;
                let (from, ray) = camera.ray(pixel, view_size);
                let across = ray.dot(normal);
                if across.abs() < 1e-6 {
                    return None;
                }
                from + ray * ((middle - from).dot(normal) / across)
            }
        };
        let (anchor_at, depth) = camera.project(anchor, view_size)?;
        let stem = STEM * camera.length_per_pixel(depth, view_size.y);
        // Seen along the normal the stem has no length on the screen; the
        // knob then lies on its foot.
        let knob_at = camera
            .project(anchor + stem * normal, view_size)
            .map_or(anchor_at, |(pixel, _)| pixel);
        Some(Handle {
            outline: on_screen,
            anchor,
            anchor_at,
            knob_at,
            normal,
            stem,
        })
    }

    /// What of the handle is at this place of the screen.
    pub fn grip_at(&self, pointer: Vec2, finger: bool) -> Option<Grip> {
        let near = if finger { 2.0 * NEAR } else { NEAR };
        if pointer.distance(self.knob_at) <= near {
            return Some(Grip::Knob);
        }
        let along = self.knob_at - self.anchor_at;
        let share = if along.length_squared() > 0.0 {
            ((pointer - self.anchor_at).dot(along) / along.length_squared()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if pointer.distance(self.anchor_at + share * along) <= 0.6 * near {
            return Some(Grip::Stem);
        }
        within(&self.outline, pointer).then_some(Grip::Sheet)
    }
}

/// A convex polygon cut down to the view.
fn clipped_to_view(polygon: &[Vec2], view_size: Vec2) -> Vec<Vec2> {
    // Each side of the view as a direction and the least value along it.
    let sides = [
        (Vec2::X, 0.0),
        (Vec2::NEG_X, -view_size.x),
        (Vec2::Y, 0.0),
        (Vec2::NEG_Y, -view_size.y),
    ];
    let mut now = polygon.to_vec();
    for (way, least) in sides {
        let mut next = Vec::with_capacity(now.len() + 1);
        for (k, &p) in now.iter().enumerate() {
            let q = now[(k + 1) % now.len()];
            let (dp, dq) = (p.dot(way) - least, q.dot(way) - least);
            if dp >= 0.0 {
                next.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                next.push(p + (q - p) * (dp / (dp - dq)));
            }
        }
        now = next;
        if now.len() < 3 {
            return Vec::new();
        }
    }
    now
}

/// Whether a point lies in a convex polygon, whichever way it goes around.
fn within(polygon: &[Vec2], point: Vec2) -> bool {
    let mut sign = 0.0f32;
    for (k, &p) in polygon.iter().enumerate() {
        let q = polygon[(k + 1) % polygon.len()];
        let side = (q - p).perp_dot(point - p);
        if side != 0.0 {
            if sign != 0.0 && side.signum() != sign {
                return false;
            }
            sign = side.signum();
        }
    }
    polygon.len() >= 3
}

/// A plane being moved or tilted by the pointer. It is set up where the
/// button goes down and tells the plane for every place of the pointer
/// after that, so that nothing adds up while the pointer moves.
#[derive(Debug, Clone, PartialEq)]
pub enum Drag {
    /// Along the normal: the point of the plane that was taken hold of
    /// follows the pointer.
    Move {
        /// The point taken hold of, in the coordinates of the model, and
        /// the unit normal.
        point: DVec3,
        normal: DVec3,
        /// Where the pointer went down.
        from: Vec2,
        /// How far the pointer goes on the screen for a unit length along
        /// the normal.
        on_screen: Vec2,
    },
    /// About a point of the plane: the knob follows the pointer on a
    /// sphere around that point.
    Tilt {
        /// The point the plane turns about, in the local frame and in the
        /// coordinates of the model.
        pivot: Vec3,
        pivot_model: DVec3,
        radius: f32,
        /// The pointer is this far from the knob it holds.
        hold: Vec2,
        /// The knob is on the side of the sphere that faces the camera.
        front: bool,
    },
}

impl Drag {
    /// Take hold of `grip` of the handle with the pointer at `pointer`.
    pub fn start(
        handle: &Handle,
        grip: Grip,
        pointer: Vec2,
        camera: &Camera,
        view_size: Vec2,
    ) -> Option<Drag> {
        let normal = handle.normal;
        let to_model = |p: Vec3| camera.origin + p.as_dvec3();
        match grip {
            Grip::Knob => {
                // The ray to the knob meets the sphere twice: the knob is
                // the nearer of the two where it lies on this side of
                // the rim that the camera sees.
                let to_eye = camera.towards_eye(handle.anchor);
                let front = if camera.orthographic {
                    normal.dot(to_eye) >= 0.0
                } else {
                    handle.stem <= normal.dot(to_eye)
                };
                Some(Drag::Tilt {
                    pivot: handle.anchor,
                    pivot_model: to_model(handle.anchor),
                    radius: handle.stem,
                    hold: pointer - handle.knob_at,
                    front,
                })
            }
            Grip::Stem | Grip::Sheet => {
                // The point of the plane under the pointer; for the stem,
                // its foot.
                let (from, ray) = camera.ray(pointer, view_size);
                let across = ray.dot(normal);
                let point = if grip == Grip::Sheet && across.abs() > 1e-6 {
                    from + ray * ((handle.anchor - from).dot(normal) / across)
                } else {
                    handle.anchor
                };
                let (at, depth) = camera.project(point, view_size)?;
                let per_pixel = camera.length_per_pixel(depth, view_size.y);
                let step = handle.stem;
                let on_screen = camera
                    .project(point + step * normal, view_size)
                    .map_or(Vec2::ZERO, |(pixel, _)| (pixel - at) / step);
                // Seen nearly along the normal, the pointer has no way
                // to go along it: up then pushes the plane away, down
                // pulls it nearer.
                let on_screen = if on_screen.length() * per_pixel < 0.25 {
                    let away = if normal.dot(camera.towards_eye(point)) < 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    Vec2::new(0.0, -away / per_pixel)
                } else {
                    on_screen
                };
                Some(Drag::Move {
                    point: to_model(point),
                    normal: normal.as_dvec3().normalize_or(DVec3::X),
                    from: pointer,
                    on_screen,
                })
            }
        }
    }

    /// The plane with the pointer at `pointer`: its unit normal and a
    /// point of it, in the coordinates of the model.
    pub fn plane_at(&self, pointer: Vec2, camera: &Camera, view_size: Vec2) -> (DVec3, DVec3) {
        match self {
            Drag::Move {
                point,
                normal,
                from,
                on_screen,
            } => {
                let along = (pointer - *from).dot(*on_screen) / on_screen.length_squared();
                (*normal, *point + f64::from(along) * *normal)
            }
            Drag::Tilt {
                pivot,
                pivot_model,
                radius,
                hold,
                front,
            } => {
                let (from, ray) = camera.ray(pointer - *hold, view_size);
                // From the point the plane turns about to where the ray
                // passes it most closely.
                let to_pivot = *pivot - from;
                let off = ray.dot(to_pivot) * ray - to_pivot;
                let inside = radius * radius - off.length_squared();
                // Where the ray meets the sphere, on the side the knob is
                // on; past its rim, the point of the rim nearest the ray.
                let along = match (inside >= 0.0, front) {
                    (true, true) => -inside.sqrt(),
                    (true, false) => inside.sqrt(),
                    (false, _) => 0.0,
                };
                let normal = (off + along * ray)
                    .as_dvec3()
                    .try_normalize()
                    .unwrap_or(DVec3::X);
                (snapped(normal), *pivot_model)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOX: Bounds = ([0.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    #[test]
    fn a_clip_tells_its_plane_and_is_found_again_from_it() {
        let clip = Clip::across(0, 0.25);
        let plane = clip.plane(&BOX);
        assert_eq!(plane.normal, [1.0, 0.0, 0.0]);
        assert_eq!(plane.offset, 0.5);
        assert!(plane.keeps([0.4, 0.5, 0.5]));
        assert!(!plane.keeps([0.6, 0.5, 0.5]));
        // Flipped, the plane is the same and the other side is kept.
        let other = clip.flipped().plane(&BOX);
        assert_eq!(other.offset, -0.5);
        assert!(!other.keeps([0.4, 0.5, 0.5]));
        assert!(other.keeps([0.6, 0.5, 0.5]));
        assert_eq!(clip.axis(), Some((0, true)));
        assert_eq!(clip.flipped().axis(), Some((0, false)));
        // Through a point with another normal, and no further than the
        // ends of the box.
        let normal = DVec3::new(1.0, 1.0, 0.0);
        let tilted = Clip::through(normal, DVec3::new(1.0, 0.5, 0.5), &BOX);
        assert_eq!(tilted.axis(), None);
        assert!((tilted.position - 0.5).abs() < 1e-12);
        let plane = tilted.plane(&BOX);
        assert!(
            (plane.nearest(DVec3::new(1.0, 0.5, 0.5)) - DVec3::new(1.0, 0.5, 0.5)).length() < 1e-12
        );
        let beyond = Clip::through(DVec3::X, DVec3::new(9.0, 0.0, 0.0), &BOX);
        assert_eq!(beyond.position, 1.0);
        // A normal without a direction is set along x.
        let none = Clip {
            normal: [0.0; 3],
            position: f64::NAN,
        }
        .valid();
        assert_eq!((none.normal, none.position), ([1.0, 0.0, 0.0], 0.5));
    }

    #[test]
    fn the_outline_goes_round_where_the_plane_passes_through_the_box() {
        let outline = Clip::across(0, 0.25).plane(&BOX).outline(&BOX);
        assert_eq!(outline.len(), 4);
        for (k, p) in outline.iter().enumerate() {
            assert!((p.x - 0.5).abs() < 1e-12);
            // Neighbors share a side of the rectangle: one coordinate.
            let q = outline[(k + 1) % 4];
            assert!((p.y - q.y).abs() < 1e-12 || (p.z - q.z).abs() < 1e-12);
        }
        // Across a corner it is a triangle; beyond the box, nothing.
        let corner = Clip::through(DVec3::ONE, DVec3::new(0.1, 0.0, 0.0), &BOX).plane(&BOX);
        assert_eq!(corner.outline(&BOX).len(), 3);
        let outside = Plane {
            normal: [1.0, 0.0, 0.0],
            offset: 5.0,
        };
        assert!(outside.outline(&BOX).is_empty());
    }

    #[test]
    fn a_tilted_normal_is_set_straight_near_an_axis() {
        let near = DVec3::new(0.03, -1.0, 0.02).normalize();
        assert_eq!(snapped(near), DVec3::NEG_Y);
        let far = DVec3::new(0.3, 1.0, 0.0).normalize();
        assert_eq!(snapped(far), far);
    }

    /// A camera that looks at the middle of the box from the side: along
    /// y, with x to the right... as the orbit camera has it.
    fn camera(orthographic: bool) -> Camera {
        let mut camera = Camera::fit_to(2.0, DVec3::ZERO, DVec3::new(1.0, 0.5, 0.5), 1.5);
        camera.yaw = -std::f32::consts::FRAC_PI_2;
        camera.pitch = 0.0;
        camera.orthographic = orthographic;
        camera
    }

    fn handle_of(clip: Clip, camera: &Camera, size: Vec2) -> Handle {
        let plane = clip.plane(&BOX);
        let outline: Vec<Vec3> = plane
            .outline(&BOX)
            .iter()
            .map(|p| (*p - camera.origin).as_vec3())
            .collect();
        Handle::new(
            camera,
            size,
            &outline,
            DVec3::from(plane.normal).as_vec3(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn the_stem_moves_the_plane_along_its_normal() {
        for orthographic in [false, true] {
            let (camera, size) = (camera(orthographic), Vec2::new(800.0, 600.0));
            let clip = Clip::across(0, 0.5);
            let handle = handle_of(clip, &camera, size);
            // The stem lies along x on the screen, as long as it is made.
            let along = handle.knob_at - handle.anchor_at;
            assert!((along.length() - STEM).abs() < 1.0, "{along:?}");
            assert!(along.y.abs() < 1e-2);
            assert_eq!(handle.grip_at(handle.knob_at, false), Some(Grip::Knob));
            let on_stem = handle.anchor_at + 0.4 * along;
            assert_eq!(handle.grip_at(on_stem, false), Some(Grip::Stem));
            // Dragged as far as the stem is long, the plane goes as far as
            // the stem is long in the scene.
            let drag = Drag::start(&handle, Grip::Stem, on_stem, &camera, size).unwrap();
            let (normal, point) = drag.plane_at(on_stem + along, &camera, size);
            assert_eq!(normal, DVec3::X);
            assert!(
                (point.x - 1.0 - f64::from(handle.stem)).abs() < 2e-3,
                "{point:?}"
            );
            // Back where it was taken hold of, it is where it was.
            let (_, point) = drag.plane_at(on_stem, &camera, size);
            assert!((point.x - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn seen_along_the_normal_the_plane_is_pushed_and_pulled() {
        for orthographic in [false, true] {
            let (camera, size) = (camera(orthographic), Vec2::new(800.0, 600.0));
            // The camera looks along +y from the side of -y: a normal along
            // -y points at it.
            let clip = Clip::through(DVec3::NEG_Y, DVec3::new(1.0, 0.5, 0.5), &BOX);
            let handle = handle_of(clip, &camera, size);
            assert!(handle.knob_at.distance(handle.anchor_at) < 2.0);
            let at = handle.anchor_at + Vec2::new(60.0, 20.0);
            assert_eq!(handle.grip_at(at, false), Some(Grip::Sheet));
            let drag = Drag::start(&handle, Grip::Sheet, at, &camera, size).unwrap();
            // Up pushes the plane away from the camera: to larger y.
            let (_, up) = drag.plane_at(at - Vec2::new(0.0, 50.0), &camera, size);
            let (_, down) = drag.plane_at(at + Vec2::new(0.0, 50.0), &camera, size);
            assert!(up.y > 0.5 && down.y < 0.5, "{up:?} {down:?}");
        }
    }

    #[test]
    fn the_knob_tilts_the_plane_about_the_foot_of_the_stem() {
        for orthographic in [false, true] {
            let (camera, size) = (camera(orthographic), Vec2::new(800.0, 600.0));
            let handle = handle_of(Clip::across(0, 0.5), &camera, size);
            let drag = Drag::start(&handle, Grip::Knob, handle.knob_at, &camera, size).unwrap();
            // Held still, the normal stays.
            let (normal, pivot) = drag.plane_at(handle.knob_at, &camera, size);
            assert_eq!(normal, DVec3::X);
            assert!((pivot - DVec3::new(1.0, 0.5, 0.5)).length() < 1e-6);
            // Taken straight up above the foot, the normal points up.
            let up = handle.anchor_at - Vec2::new(0.0, STEM);
            let (normal, _) = drag.plane_at(up, &camera, size);
            assert_eq!(normal, DVec3::Z);
            // Halfway around, it lies between the two.
            let between = handle.anchor_at + Vec2::new(0.6, -0.6) * STEM;
            let (normal, _) = drag.plane_at(between, &camera, size);
            assert!(normal.x > 0.5 && normal.z > 0.5, "{normal:?}");
            // A knob that points at the camera stays on the side of it.
            let facing = Clip::through(DVec3::new(0.3, -1.0, 0.0), DVec3::new(1.0, 0.5, 0.5), &BOX);
            let handle = handle_of(facing, &camera, size);
            let drag = Drag::start(&handle, Grip::Knob, handle.knob_at, &camera, size).unwrap();
            let (normal, _) = drag.plane_at(handle.knob_at + Vec2::new(10.0, -10.0), &camera, size);
            assert!(normal.y < -0.5 && normal.z > 0.0, "{normal:?}");
            // Past the rim of the sphere, it points to where the pointer is.
            let far = handle.anchor_at + Vec2::new(-400.0, -400.0);
            let (normal, _) = drag.plane_at(far, &camera, size);
            assert!(normal.x < -0.5 && normal.z > 0.5, "{normal:?}");
        }
    }
}
