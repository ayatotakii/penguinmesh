//! Orbit camera: it turns as on a turntable, with the z axis up, or as a
//! trackball, any way, and sees in perspective or orthographically, all
//! along one direction.
//!
//! The camera looks at a point given in the coordinates of the model. What
//! it gives for drawing and picking (the eye, the matrices, rays) is in the
//! scene's local frame, which is the model moved so that it is centered at
//! `origin` and fits in a sphere of radius `scene_radius`: the GPU works in
//! single precision, which a model far from the origin of its file would
//! not have enough of.

use glam::{DVec3, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

const FOV_Y: f32 = 35.0 * std::f32::consts::PI / 180.0;
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Point the camera looks at and orbits around, in the coordinates of
    /// the model. It stays when the scene is centered anew.
    pub target: DVec3,
    /// The origin of the scene's local frame, in the coordinates of the
    /// model.
    pub origin: DVec3,
    pub distance: f32,
    /// Rotation around the z axis, in radians.
    pub yaw: f32,
    /// Elevation above the xy plane, in radians.
    pub pitch: f32,
    /// How far the picture is turned about the direction of view, in
    /// radians: at 0 the z axis is up.
    pub roll: f32,
    pub scene_radius: f32,
    /// Whether all is seen along one direction. The distance then tells
    /// the size alone: what is as far as the target is as large as in
    /// perspective, and nothing is too near to be seen.
    pub orthographic: bool,
}

/// A line of sight to a point, in the coordinates of the model: it starts
/// in front of all there is, and what it meets within `slack` of the point
/// does not hide it, as the surface that the point lies on.
#[derive(Debug, Clone, Copy)]
pub struct LineOfSight {
    pub from: DVec3,
    pub slack: f64,
}

impl Camera {
    /// A view of the whole scene from the front, slightly from above.
    pub fn fit(scene_radius: f32) -> Self {
        Camera::fit_to(scene_radius, DVec3::ZERO, DVec3::ZERO, scene_radius)
    }

    /// A view of the sphere with this center and radius, in a scene of
    /// `scene_radius` about `origin`, from the front, slightly from above.
    pub fn fit_to(scene_radius: f32, origin: DVec3, center: DVec3, radius: f32) -> Self {
        Camera {
            target: center,
            origin,
            distance: 1.15 * radius / (0.5 * FOV_Y).sin(),
            yaw: -60f32.to_radians(),
            pitch: 25f32.to_radians(),
            roll: 0.0,
            scene_radius,
            orthographic: false,
        }
    }

    /// The target in the scene's local frame.
    pub fn look(&self) -> Vec3 {
        (self.target - self.origin).as_vec3()
    }

    pub fn eye(&self) -> Vec3 {
        self.look() + self.distance * self.frame()[2]
    }

    /// What the shaders draw with as the eye: its position, with 1 as the
    /// fourth number, or for an orthographic view the direction towards
    /// it, as long as it is far, with 0.
    pub fn eye_or_direction(&self) -> Vec4 {
        if self.orthographic {
            (self.distance * self.frame()[2]).extend(0.0)
        } else {
            self.eye().extend(1.0)
        }
    }

    /// From a point towards the eye, as far as it is.
    pub fn towards_eye(&self, point: Vec3) -> Vec3 {
        if self.orthographic {
            self.distance * self.frame()[2]
        } else {
            self.eye() - point
        }
    }

    /// How far a point is behind a plane across the view that is in front
    /// of the whole scene. For an orthographic view, where nothing is in
    /// front of the eye.
    fn behind_front(&self, point: Vec3) -> f32 {
        1.1 * self.scene_radius - point.dot(self.frame()[2])
    }

    /// How far in front of the near plane a point is, and a little less;
    /// negative behind it. In an orthographic view everything is.
    pub fn in_front(&self, point: Vec3) -> f32 {
        if self.orthographic {
            1.0
        } else {
            -(point - self.eye()).dot(self.frame()[2]) - 1.05 * self.near()
        }
    }

    /// The line of sight to a point of the model.
    pub fn line_of_sight(&self, point: DVec3) -> LineOfSight {
        if self.orthographic {
            let local = (point - self.origin).as_vec3();
            let towards = self.frame()[2].as_dvec3();
            let back = f64::from(self.behind_front(local).max(0.0));
            LineOfSight {
                from: point + back * towards,
                slack: 2e-3 * f64::from(self.distance),
            }
        } else {
            let from = self.origin + self.eye().as_dvec3();
            LineOfSight {
                from,
                slack: 2e-3 * from.distance(point),
            }
        }
    }

    /// A position that the model is seen from, in its coordinates, for
    /// what works with one: the eye, or for an orthographic view one so
    /// far away that what is seen from there is the same to a small part
    /// of a pixel.
    pub fn seen_from(&self) -> DVec3 {
        if self.orthographic {
            let far = 1e5 * f64::from(self.scene_radius.max(self.distance));
            self.target + far * self.frame()[2].as_dvec3()
        } else {
            self.origin + self.eye().as_dvec3()
        }
    }

    /// Half the height of what is seen at the distance of the target.
    fn half_height(&self) -> f32 {
        self.distance * (0.5 * FOV_Y).tan()
    }

    /// The directions to the right and up on the screen, and towards the
    /// viewer. Straight from above and below, the yaw tells what is to
    /// the right.
    fn frame(&self) -> [Vec3; 3] {
        let (right, up, towards) = self.level_frame();
        let (sin, cos) = self.roll.sin_cos();
        [cos * right + sin * up, cos * up - sin * right, towards]
    }

    /// The frame without the roll.
    fn level_frame(&self) -> (Vec3, Vec3, Vec3) {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let towards = Vec3::new(cos_pitch * cos_yaw, cos_pitch * sin_yaw, sin_pitch);
        let right = Vec3::new(-sin_yaw, cos_yaw, 0.0);
        (right, towards.cross(right), towards)
    }

    /// The direction that is up on the screen.
    pub fn up(&self) -> Vec3 {
        self.frame()[1]
    }

    /// Look the way another camera looks, as it sees.
    pub fn turn_as(&mut self, other: &Camera) {
        (self.yaw, self.pitch, self.roll) = (other.yaw, other.pitch, other.roll);
        self.orthographic = other.orthographic;
    }

    /// Look as on the way from how this camera looks to how another does,
    /// by the one turn that leads there: `part` is 0 at the start and 1
    /// at the end, where it is as the other looks, exactly.
    pub fn turn_towards(&mut self, from: &Camera, to: &Camera, part: f32) {
        if part >= 1.0 {
            (self.yaw, self.pitch, self.roll) = (to.yaw, to.pitch, to.roll);
            return;
        }
        let turn = |camera: &Camera| {
            Quat::from_mat3(&Mat3::from_cols_array_2d(
                &camera.frame().map(|v| v.to_array()),
            ))
        };
        let now = turn(from).slerp(turn(to), part.max(0.0));
        self.look_from(now * Vec3::Z, now * Vec3::Y);
    }

    /// Look from a direction, with another one up on the screen; only the
    /// part of it across the view counts, and the z axis is up where
    /// nothing of it is left. From straight above or below, the yaw stays
    /// and the roll tells what is up.
    pub fn look_from(&mut self, towards: Vec3, up: Vec3) {
        let towards = towards.normalize_or(Vec3::Z);
        let flat = towards.x.hypot(towards.y);
        self.pitch = towards.z.atan2(flat);
        if flat > 1e-6 {
            self.yaw = towards.y.atan2(towards.x);
        }
        let (right, level_up, _) = self.level_frame();
        let (across, along) = (up.dot(right), up.dot(level_up));
        self.roll = if across.hypot(along) > 1e-6 {
            (-across).atan2(along)
        } else {
            0.0
        };
    }

    /// Near and far planes that enclose the scene wherever the camera is.
    /// From inside the scene, the near plane stays well in front of the
    /// target, so that a small part seen up close inside a large one is
    /// not cut.
    fn clip_planes(&self) -> (f32, f32) {
        let to_center = self.eye().length();
        let close = (2e-3 * self.scene_radius).min(0.05 * self.distance);
        let near = (to_center - 1.01 * self.scene_radius).max(close);
        (near, to_center + 1.01 * self.scene_radius)
    }

    /// How far in front of the eye something must be to be seen; 0 for an
    /// orthographic view, where everything is.
    pub fn near(&self) -> f32 {
        if self.orthographic {
            0.0
        } else {
            self.clip_planes().0
        }
    }

    pub fn view_proj(&self, size: Vec2) -> Mat4 {
        let aspect = size.x / size.y.max(1.0);
        let projection = if self.orthographic {
            // The whole scene, in front of the eye and behind it.
            let to_center = self.eye().dot(self.frame()[2]);
            let reach = 1.01 * self.scene_radius;
            orthographic(
                self.half_height(),
                aspect,
                to_center - reach,
                to_center + reach,
            )
        } else {
            let (near, far) = self.clip_planes();
            perspective(FOV_Y, aspect, near, far)
        };
        projection * look_at(self.eye(), self.frame())
    }

    /// Where the three axes of the model point on the screen: for each of
    /// x, y and z, how far it goes to the right, how far up, and how far
    /// towards the viewer, for a unit length.
    pub fn axes_on_screen(&self) -> [Vec3; 3] {
        let [right, up, towards] = self.frame();
        [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| Vec3::new(axis.dot(right), axis.dot(up), axis.dot(towards)))
    }

    /// Look from the side of an axis (0 for x, 1 for y, 2 for z), or,
    /// where it does so already, from the other side. The z axis is up;
    /// seen along z, x is to the right.
    pub fn look_along(&mut self, axis: usize) {
        let direction = Vec3::AXES[axis];
        let there = self.frame()[2].dot(direction) > 1.0 - 1e-5;
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.look_from(if there { -direction } else { direction }, Vec3::Z);
    }

    /// Rotate around the target by a pointer movement in pixels, as on a
    /// turntable: around the z axis, and up and down as far as straight
    /// above and below. The z axis is up.
    pub fn orbit(&mut self, delta: Vec2) {
        self.roll = 0.0;
        self.yaw -= delta.x * 0.008;
        self.pitch = (self.pitch + delta.y * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Rotate around the target by a movement of the pointer from one
    /// pixel of the view to another, as a trackball: the scene turns as a
    /// ball in the middle of the view does that the pointer rolls. There
    /// is no stop, and near the edge of the view the picture rolls.
    pub fn roll_ball(&mut self, from: Vec2, to: Vec2, size: Vec2) {
        // The ball, which goes over into a sheet that falls off to the
        // sides, so that every pixel has a place on it.
        let radius = 0.4 * size.min_element().max(1.0);
        let on_ball = |pixel: Vec2| {
            let p = (pixel - 0.5 * size) / radius;
            let square = p.length_squared();
            let height = if square <= 0.5 {
                (1.0 - square).sqrt()
            } else {
                0.5 / square.sqrt()
            };
            Vec3::new(p.x, -p.y, height)
        };
        let (a, b) = (on_ball(from), on_ball(to));
        let axis = a.cross(b);
        if axis.length_squared() < 1e-18 {
            return;
        }
        // Twice the angle: about as fast as the turntable.
        let angle = 2.0 * axis.length().atan2(a.dot(b));
        let [right, up, towards] = self.frame();
        let axis = (axis.x * right + axis.y * up + axis.z * towards).normalize();
        // The scene turns one way, the camera the other.
        let turn = Quat::from_axis_angle(axis, -angle);
        self.look_from(turn * towards, turn * up);
    }

    /// Move the target so that the scene follows the pointer.
    pub fn pan(&mut self, delta: Vec2, viewport_height: f32) {
        let [right, up, _] = self.frame();
        let per_pixel = 2.0 * self.half_height() / viewport_height.max(1.0);
        self.target += ((-delta.x * right + delta.y * up) * per_pixel).as_dvec3();
    }

    /// The length in the scene that one pixel covers, this far in front
    /// of the camera.
    pub fn length_per_pixel(&self, depth: f32, viewport_height: f32) -> f32 {
        if self.orthographic {
            2.0 * self.half_height() / viewport_height.max(1.0)
        } else {
            2.0 * depth * (0.5 * FOV_Y).tan() / viewport_height.max(1.0)
        }
    }

    /// Move towards the target (positive) or away from it (negative).
    pub fn zoom(&mut self, amount: f32) {
        self.scale((amount * 0.0015).exp());
    }

    /// Show what is at the target this many times as large.
    pub fn scale(&mut self, factor: f32) {
        let limits = (1e-3 * self.scene_radius, 1e3 * self.scene_radius);
        self.distance = (self.distance / factor).clamp(limits.0, limits.1);
    }

    /// The line of sight through a pixel of the view, in the coordinates
    /// of the scene: where it starts, in front of all that is seen, and its
    /// direction.
    pub fn ray(&self, pixel: Vec2, size: Vec2) -> (Vec3, Vec3) {
        let ndc = Vec2::new(2.0 * pixel.x / size.x - 1.0, 1.0 - 2.0 * pixel.y / size.y);
        if self.orthographic {
            let [right, up, towards] = self.frame();
            let half = self.half_height() * Vec2::new(size.x / size.y.max(1.0), 1.0);
            let at = self.look() + ndc.x * half.x * right + ndc.y * half.y * up;
            return (at + self.behind_front(at) * towards, -towards);
        }
        let point = self.view_proj(size).inverse() * ndc.extend(0.5).extend(1.0);
        let eye = self.eye();
        (eye, (point.truncate() / point.w - eye).normalize_or_zero())
    }

    /// Pixel position of a point, and its distance in front of the camera
    /// (in an orthographic view, behind a plane in front of the scene).
    /// `None` when the point is behind the near plane.
    pub fn project(&self, point: Vec3, size: Vec2) -> Option<(Vec2, f32)> {
        let clip = self.view_proj(size) * point.extend(1.0);
        if clip.w < self.near() {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let pixel = Vec2::new(0.5 * (ndc.x + 1.0) * size.x, 0.5 * (1.0 - ndc.y) * size.y);
        let depth = if self.orthographic {
            self.behind_front(point)
        } else {
            clip.w
        };
        Some((pixel, depth))
    }

    /// The distance in front of the camera, as [`Camera::project`] tells
    /// it, at a place in a triangle on the screen: from those of the
    /// corners and the barycentric coordinates of the place.
    pub fn depth_between(&self, corners: [f32; 3], [u, v, w]: [f32; 3]) -> f32 {
        let [a, b, c] = corners;
        if self.orthographic {
            u * a + v * b + w * c
        } else {
            // Its reciprocal varies linearly over the view.
            1.0 / (u / a + v / b + w / c)
        }
    }
}

impl Camera {
    /// The pixel positions of the two ends of a line, as much of it as
    /// lies in front of the eye. Unlike [`Camera::project`], it keeps
    /// what is nearer than the near plane: for lines drawn over the view,
    /// of things that may reach outside the scene.
    pub fn project_line(&self, a: Vec3, b: Vec3, size: Vec2) -> Option<[Vec2; 2]> {
        let transform = self.view_proj(size);
        let (mut a, mut b) = (transform * a.extend(1.0), transform * b.extend(1.0));
        // `w` is the distance in front of the eye.
        let least = if self.orthographic {
            0.0
        } else {
            1e-3 * self.distance.max(f32::MIN_POSITIVE)
        };
        if a.w < least && b.w < least {
            return None;
        }
        if a.w < least {
            a = a + (b - a) * ((least - a.w) / (b.w - a.w));
        } else if b.w < least {
            b = b + (a - b) * ((least - b.w) / (a.w - b.w));
        }
        let pixel = |clip: Vec4| {
            Vec2::new(
                0.5 * (clip.x / clip.w + 1.0) * size.x,
                0.5 * (1.0 - clip.y / clip.w) * size.y,
            )
        };
        Some([pixel(a), pixel(b)])
    }
}

/// View matrix of a right-handed camera at `eye`, with the directions to
/// the right and up on the screen and towards the viewer. In view space
/// the camera looks along -z.
fn look_at(eye: Vec3, [right, up, towards]: [Vec3; 3]) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(right.x, up.x, towards.x, 0.0),
        Vec4::new(right.y, up.y, towards.y, 0.0),
        Vec4::new(right.z, up.z, towards.z, 0.0),
        Vec4::new(-right.dot(eye), -up.dot(eye), -towards.dot(eye), 1.0),
    )
}

/// Orthographic projection to wgpu's clip space, of `half_height` above and
/// below the middle: depth 0 at `near`, 1 at `far`.
fn orthographic(half_height: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let range = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(1.0 / (half_height * aspect), 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / half_height, 0.0, 0.0),
        Vec4::new(0.0, 0.0, range, 0.0),
        Vec4::new(0.0, 0.0, near * range, 1.0),
    )
}

/// Perspective projection to wgpu's clip space: depth 0 at `near`, 1 at `far`.
fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let focal = 1.0 / (0.5 * fov_y).tan();
    let range = far / (near - far);
    Mat4::from_cols(
        Vec4::new(focal / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, focal, 0.0, 0.0),
        Vec4::new(0.0, 0.0, range, -1.0),
        Vec4::new(0.0, 0.0, near * range, 0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Vec2 = Vec2::new(800.0, 600.0);

    #[test]
    fn target_projects_to_the_center_of_the_view() {
        let mut camera = Camera::fit(2.0);
        camera.orbit(Vec2::new(123.0, -45.0));
        let (pixel, depth) = camera.project(camera.look(), SIZE).unwrap();
        assert!((pixel - 0.5 * SIZE).length() < 1e-2);
        assert!((depth - camera.distance).abs() < 1e-3 * camera.distance);
    }

    #[test]
    fn fitted_scene_is_inside_the_view() {
        let camera = Camera::fit(2.0);
        for corner in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
            let (pixel, _) = camera.project(2.0 * corner, SIZE).unwrap();
            assert!(pixel.x > 0.0 && pixel.x < SIZE.x && pixel.y > 0.0 && pixel.y < SIZE.y);
        }
    }

    #[test]
    fn pan_moves_the_scene_with_the_pointer() {
        let mut camera = Camera::fit(2.0);
        let point = camera.look();
        camera.pan(Vec2::new(40.0, -25.0), SIZE.y);
        let (pixel, _) = camera.project(point, SIZE).unwrap();
        assert!((pixel - (0.5 * SIZE + Vec2::new(40.0, -25.0))).length() < 0.5);
    }

    fn assert_near(a: [Vec3; 3], b: [Vec3; 3], within: f32) {
        for (a, b) in a.into_iter().zip(b) {
            assert!((a - b).length() < within, "{a} {b}");
        }
    }

    // The turntable stops straight above and below, where the picture is
    // still that of the yaw, and keeps the z axis up.
    #[test]
    fn the_turntable_stops_at_the_top_and_keeps_z_up() {
        let mut camera = Camera::fit(2.0);
        camera.yaw = 0.0;
        camera.orbit(Vec2::new(0.0, 1e4));
        let [right, up, towards] = camera.frame();
        assert_near([right, up, towards], [Vec3::Y, -Vec3::X, Vec3::Z], 1e-6);
        camera.orbit(Vec2::new(0.0, 100.0));
        assert_near(camera.frame(), [right, up, towards], 1e-6);
        camera.orbit(Vec2::new(30.0, -100.0));
        assert!(camera.up().z > 0.0);
        // A view that was rolled is level again.
        camera.roll = 1.0;
        camera.orbit(Vec2::new(5.0, 0.0));
        assert_eq!(camera.roll, 0.0);
    }

    // A point of the scene that is on the ball follows the pointer, at
    // twice the angle, wherever the camera is: also straight above, where
    // the turntable stops, and upside down.
    #[test]
    fn the_trackball_turns_any_way_without_a_stop() {
        let mut camera = Camera::fit(2.0);
        let middle = 0.5 * SIZE;
        let first = camera.frame();
        // Down and down again goes over the top and all the way around.
        let step = Vec2::new(0.0, 12.0);
        let mut over = 0;
        let mut turned = 0.0;
        for _ in 0..200 {
            let before = camera.frame();
            camera.roll_ball(middle, middle + step, SIZE);
            let after = camera.frame();
            // About the axis to the right, which stays.
            assert!((after[0] - first[0]).length() < 1e-3, "{:?}", after[0]);
            let angle = before[2]
                .cross(after[2])
                .length()
                .atan2(before[2].dot(after[2]));
            // The scene follows the pointer down: the eye goes up.
            assert!(after[2].dot(before[1]) > 0.0);
            turned += angle;
            over += usize::from(after[1].z < 0.0);
            // The same turn every time, also at the top and the bottom.
            assert!(
                (angle - 2.0 * (12.0f32 / 240.0).asin()).abs() < 2e-3,
                "{angle}"
            );
            // The frame stays one.
            let [r, u, t] = after;
            assert!((r.cross(u) - t).length() < 1e-5);
        }
        assert!(turned > 2.0 * std::f32::consts::TAU);
        assert!(over > 50, "{over}");
        // There and back is where it was.
        let before = camera.frame();
        let (a, b) = (
            middle + Vec2::new(40.0, -20.0),
            middle + Vec2::new(-30.0, 70.0),
        );
        camera.roll_ball(a, b, SIZE);
        camera.roll_ball(b, a, SIZE);
        assert_near(camera.frame(), before, 1e-4);
        // The target stays in the middle of the view.
        let (pixel, _) = camera.project(camera.look(), SIZE).unwrap();
        assert!((pixel - middle).length() < 1e-2);
    }

    // A drag around the edge of the view rolls the picture, and not much
    // else: the scene turns with the pointer.
    #[test]
    fn a_drag_round_the_edge_rolls_the_picture() {
        let mut camera = Camera::fit(2.0);
        camera.look_from(Vec3::X, Vec3::Z);
        let at = |angle: f32| 0.5 * SIZE + 290.0 * Vec2::new(angle.cos(), -angle.sin());
        for k in 0..20 {
            camera.roll_ball(at(0.02 * k as f32), at(0.02 * (k + 1) as f32), SIZE);
        }
        // Counterclockwise on the screen, the scene too: what was up is to
        // the left.
        let [_, up, towards] = camera.frame();
        assert!(towards.dot(Vec3::X) > 0.8, "{towards}");
        assert!(up.dot(Vec3::Y) > 0.3, "{up}");
    }

    // An axis is looked along from its side, then from the other, then
    // from the first again, whatever the camera was like before.
    #[test]
    fn the_camera_looks_along_an_axis_from_either_side() {
        let mut camera = Camera::fit(2.0);
        camera.roll = 0.7;
        let sides = [
            (
                0,
                [Vec3::Y, Vec3::Z, Vec3::X],
                [-Vec3::Y, Vec3::Z, -Vec3::X],
            ),
            (
                1,
                [-Vec3::X, Vec3::Z, Vec3::Y],
                [Vec3::X, Vec3::Z, -Vec3::Y],
            ),
            (
                2,
                [Vec3::X, Vec3::Y, Vec3::Z],
                [Vec3::X, -Vec3::Y, -Vec3::Z],
            ),
        ];
        for (axis, first, other) in sides {
            for frame in [first, other, first] {
                camera.look_along(axis);
                assert_near(camera.frame(), frame, 1e-6);
            }
        }
        // Turned away a little, it is looked along from its own side.
        camera.orbit(Vec2::new(0.0, -20.0));
        camera.look_along(2);
        assert_near(camera.frame(), sides[2].1, 1e-6);
    }

    // Any direction to look from with any direction up is taken, straight
    // above and below too.
    #[test]
    fn the_camera_looks_from_a_direction_with_another_one_up() {
        let mut camera = Camera::fit(2.0);
        let directions = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(1.0, -2.0, 0.5),
            Vec3::new(1e-4, 0.0, -1.0),
        ];
        for towards in directions {
            for up in directions {
                if towards.normalize().cross(up.normalize()).length() < 1e-2 {
                    continue;
                }
                camera.look_from(towards, up);
                let [_, on_screen, eye] = camera.frame();
                assert!((eye - towards.normalize()).length() < 1e-5);
                let across = (up - up.dot(eye) * eye).normalize();
                assert!((on_screen - across).length() < 1e-4, "{towards} {up}");
            }
            // Nothing of it across the view: level.
            camera.look_from(towards, towards);
            assert_eq!(camera.roll, 0.0);
        }
    }

    // The scene is centered anew when parts change: the camera keeps
    // looking at the same point of the model, from the same distance.
    #[test]
    fn the_target_stays_when_the_scene_is_centered_anew() {
        let mut camera = Camera::fit(2.0);
        camera.target = DVec3::new(1.0, 2.0, 3.0);
        let eye = camera.origin + camera.eye().as_dvec3();
        camera.origin = DVec3::new(10.0, -4.0, 0.5);
        let moved = camera.origin + camera.eye().as_dvec3();
        assert!((moved - eye).length() < 1e-5);
        assert_eq!(camera.target, DVec3::new(1.0, 2.0, 3.0));
        let (pixel, _) = camera.project(camera.look(), SIZE).unwrap();
        assert!((pixel - 0.5 * SIZE).length() < 1e-2);
    }

    #[test]
    fn depth_runs_from_zero_at_the_near_plane_to_one_at_the_far_plane() {
        let projection = perspective(FOV_Y, 1.5, 2.0, 10.0);
        let depth = |z: f32| {
            let clip = projection * Vec4::new(0.0, 0.0, z, 1.0);
            clip.z / clip.w
        };
        assert!(depth(-2.0).abs() < 1e-6);
        assert!((depth(-10.0) - 1.0).abs() < 1e-6);
    }

    // In an orthographic view the target is where and as large as in
    // perspective, a point is at the same pixel however deep it is, and
    // the ray through a pixel meets what is seen there, from in front of
    // everything.
    #[test]
    fn an_orthographic_view_sees_along_one_direction() {
        for roll in [0.0, 0.8] {
            let mut camera = Camera::fit(2.0);
            camera.target = DVec3::new(0.3, -0.2, 0.5);
            camera.roll = roll;
            let [right, up, towards] = camera.frame();
            let beside = camera.look() + 0.2 * right + 0.3 * up;
            let (seen, _) = camera.project(beside, SIZE).unwrap();
            camera.orthographic = true;
            let (pixel, _) = camera.project(camera.look(), SIZE).unwrap();
            assert!((pixel - 0.5 * SIZE).length() < 1e-2);
            let (pixel, depth) = camera.project(beside, SIZE).unwrap();
            assert!((pixel - seen).length() < 1e-2, "{pixel} {seen}");
            // Also behind the eye.
            for along in [-1.5, 0.7, 10.0] {
                let point = beside + along * towards;
                let (other, nearer) = camera.project(point, SIZE).unwrap();
                assert!((other - pixel).length() < 1e-2);
                assert!((depth - nearer - along).abs() < 1e-4);
                let (from, direction) = camera.ray(pixel, SIZE);
                assert!((direction + towards).length() < 1e-5);
                let off = point - from;
                assert!((off - off.dot(direction) * direction).length() < 1e-4);
            }
            for corner in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
                let sight = camera.line_of_sight(camera.origin + (2.0 * corner).as_dvec3());
                let from = (sight.from - camera.origin).as_vec3();
                assert!(from.dot(towards) > 2.0);
                let (_, depth) = camera.project(2.0 * corner, SIZE).unwrap();
                assert!(depth > 0.0);
            }
            // A pixel covers the same length everywhere, and a pan moves
            // all of the scene with the pointer.
            let length = camera.length_per_pixel(123.0, SIZE.y);
            let (a, b) = (beside, beside + 10.0 * length * right);
            let (a, b) = (
                camera.project(a, SIZE).unwrap().0,
                camera.project(b, SIZE).unwrap().0,
            );
            assert!((a.distance(b) - 10.0).abs() < 1e-2);
            let point = beside - 1.2 * towards;
            let before = camera.project(point, SIZE).unwrap().0;
            camera.pan(Vec2::new(40.0, -25.0), SIZE.y);
            let after = camera.project(point, SIZE).unwrap().0;
            assert!((after - before - Vec2::new(40.0, -25.0)).length() < 0.1);
        }
    }

    // All of the scene is between the near and the far plane of an
    // orthographic view, also where the eye is inside it.
    #[test]
    fn an_orthographic_view_cuts_nothing_off() {
        let mut camera = Camera::fit(2.0);
        camera.orthographic = true;
        for distance in [1e-2, 1.0, 50.0] {
            camera.distance = distance;
            let transform = camera.view_proj(SIZE);
            for corner in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
                let clip = transform * (2.0 * corner).extend(1.0);
                assert!((0.0..=1.0).contains(&clip.z) && clip.w == 1.0, "{clip}");
            }
        }
    }

    // A position so far away sees the same as the orthographic view, to a
    // small part of a pixel.
    #[test]
    fn an_orthographic_view_is_as_seen_from_far_away() {
        let mut camera = Camera::fit(2.0);
        camera.orthographic = true;
        let eye = camera.seen_from() - camera.origin;
        let [_, _, towards] = camera.frame();
        for corner in [Vec3::X, Vec3::Y, Vec3::Z] {
            // Where the line from there through the point is at the depth
            // of the target.
            let point = (2.0 * corner).as_dvec3();
            let along = towards.as_dvec3();
            let part = (camera.look().as_dvec3() - eye).dot(along) / (point - eye).dot(along);
            let at = (eye + part * (point - eye)).as_vec3();
            let (a, b) = (
                camera.project(point.as_vec3(), SIZE),
                camera.project(at, SIZE),
            );
            assert!(a.unwrap().0.distance(b.unwrap().0) < 0.05);
        }
    }

    #[test]
    fn points_behind_the_camera_do_not_project() {
        let camera = Camera::fit(2.0);
        let behind = camera.eye() + (camera.eye() - camera.look());
        assert!(camera.project(behind, SIZE).is_none());
    }
    #[test]
    fn a_turn_to_another_view_goes_evenly_and_ends_there() {
        let mut from = Camera::fit(1.0);
        from.look_from(Vec3::new(1.0, -2.0, 0.7), Vec3::new(0.3, 0.1, 1.0));
        for axis in 0..3 {
            let mut to = from;
            to.look_along(axis);
            let mut other = to;
            other.look_along(axis);
            for (from, to) in [(from, to), (to, other), (other, from)] {
                let mut camera = from;
                let mut last = from.frame();
                let steps = 16;
                let mut step = None;
                for n in 1..=steps {
                    camera.turn_towards(&from, &to, n as f32 / steps as f32);
                    let frame = camera.frame();
                    // A frame all the way, and each step as large as the
                    // others.
                    assert!((frame[0].cross(frame[1]) - frame[2]).length() < 1e-4);
                    let moved = (0..3)
                        .map(|k| (frame[k] - last[k]).length_squared())
                        .sum::<f32>();
                    let first = *step.get_or_insert(moved);
                    assert!((moved - first).abs() < 1e-3, "{moved} {first}");
                    last = frame;
                }
                assert_eq!(
                    (camera.yaw, camera.pitch, camera.roll),
                    (to.yaw, to.pitch, to.roll)
                );
            }
        }
    }
}
