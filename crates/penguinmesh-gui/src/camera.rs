//! Orbit camera with the z axis up.
//!
//! The camera works in the scene's local frame: the model is centred at the
//! origin and fits in a sphere of radius `scene_radius`.

use glam::{Mat4, Vec2, Vec3, Vec4};

const FOV_Y: f32 = 35.0 * std::f32::consts::PI / 180.0;
const MAX_PITCH: f32 = 89.0 * std::f32::consts::PI / 180.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Point the camera looks at and orbits around.
    pub target: Vec3,
    pub distance: f32,
    /// Rotation around the z axis, in radians.
    pub yaw: f32,
    /// Elevation above the xy plane, in radians.
    pub pitch: f32,
    pub scene_radius: f32,
}

impl Camera {
    /// A view of the whole scene from the front, slightly from above.
    pub fn fit(scene_radius: f32) -> Self {
        Camera::fit_to(scene_radius, Vec3::ZERO, scene_radius)
    }

    /// A view of the sphere with this centre and radius, in a scene of
    /// `scene_radius`, from the front, slightly from above.
    pub fn fit_to(scene_radius: f32, center: Vec3, radius: f32) -> Self {
        Camera {
            target: center,
            distance: 1.15 * radius / (0.5 * FOV_Y).sin(),
            yaw: -60f32.to_radians(),
            pitch: 25f32.to_radians(),
            scene_radius,
        }
    }

    pub fn eye(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        self.target + self.distance * Vec3::new(cos_pitch * cos_yaw, cos_pitch * sin_yaw, sin_pitch)
    }

    /// Near and far planes that enclose the scene wherever the camera is.
    /// From inside the scene, the near plane stays well in front of the
    /// target, so that a small part seen up close inside a large one is
    /// not cut.
    fn clip_planes(&self) -> (f32, f32) {
        let to_centre = self.eye().length();
        let close = (2e-3 * self.scene_radius).min(0.05 * self.distance);
        let near = (to_centre - 1.01 * self.scene_radius).max(close);
        (near, to_centre + 1.01 * self.scene_radius)
    }

    pub fn near(&self) -> f32 {
        self.clip_planes().0
    }

    pub fn view_proj(&self, size: Vec2) -> Mat4 {
        let (near, far) = self.clip_planes();
        perspective(FOV_Y, size.x / size.y.max(1.0), near, far) * look_at(self.eye(), self.target)
    }

    /// Where the three axes of the model point on the screen: for each of
    /// x, y and z, how far it goes to the right, how far up, and how far
    /// towards the viewer, for a unit length.
    pub fn axes_on_screen(&self) -> [Vec3; 3] {
        let towards = (self.eye() - self.target).normalize();
        let right = Vec3::Z.cross(towards).normalize();
        let up = towards.cross(right);
        [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| Vec3::new(axis.dot(right), axis.dot(up), axis.dot(towards)))
    }

    /// Rotate around the target by a pointer movement in pixels.
    pub fn orbit(&mut self, delta: Vec2) {
        self.yaw -= delta.x * 0.008;
        self.pitch = (self.pitch + delta.y * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Move the target so that the scene follows the pointer.
    pub fn pan(&mut self, delta: Vec2, viewport_height: f32) {
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward);
        let per_pixel = 2.0 * self.distance * (0.5 * FOV_Y).tan() / viewport_height.max(1.0);
        self.target += (-delta.x * right + delta.y * up) * per_pixel;
    }

    /// Move towards the target (positive) or away from it (negative).
    pub fn zoom(&mut self, amount: f32) {
        let limits = (1e-3 * self.scene_radius, 1e3 * self.scene_radius);
        self.distance = (self.distance * (-amount * 0.0015).exp()).clamp(limits.0, limits.1);
    }

    /// The direction, in the coordinates of the scene, from the eye through
    /// a pixel of the view.
    pub fn ray(&self, pixel: Vec2, size: Vec2) -> Vec3 {
        let ndc = Vec2::new(2.0 * pixel.x / size.x - 1.0, 1.0 - 2.0 * pixel.y / size.y);
        let point = self.view_proj(size).inverse() * ndc.extend(0.5).extend(1.0);
        (point.truncate() / point.w - self.eye()).normalize_or_zero()
    }

    /// Pixel position of a point, and its distance in front of the camera.
    /// `None` when the point is behind the near plane.
    pub fn project(&self, point: Vec3, size: Vec2) -> Option<(Vec2, f32)> {
        let clip = self.view_proj(size) * point.extend(1.0);
        if clip.w < self.near() {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let pixel = Vec2::new(0.5 * (ndc.x + 1.0) * size.x, 0.5 * (1.0 - ndc.y) * size.y);
        Some((pixel, clip.w))
    }
}

/// View matrix of a right-handed camera at `eye` looking at `target`, z up.
/// In view space the camera looks along -z.
fn look_at(eye: Vec3, target: Vec3) -> Mat4 {
    let forward = (target - eye).normalize();
    let side = forward.cross(Vec3::Z).normalize();
    let up = side.cross(forward);
    Mat4::from_cols(
        Vec4::new(side.x, up.x, -forward.x, 0.0),
        Vec4::new(side.y, up.y, -forward.y, 0.0),
        Vec4::new(side.z, up.z, -forward.z, 0.0),
        Vec4::new(-side.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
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
    fn target_projects_to_the_centre_of_the_view() {
        let mut camera = Camera::fit(2.0);
        camera.orbit(Vec2::new(123.0, -45.0));
        let (pixel, depth) = camera.project(camera.target, SIZE).unwrap();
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
        let point = camera.target;
        camera.pan(Vec2::new(40.0, -25.0), SIZE.y);
        let (pixel, _) = camera.project(point, SIZE).unwrap();
        assert!((pixel - (0.5 * SIZE + Vec2::new(40.0, -25.0))).length() < 0.5);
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

    #[test]
    fn points_behind_the_camera_do_not_project() {
        let camera = Camera::fit(2.0);
        let behind = camera.eye() + (camera.eye() - camera.target);
        assert!(camera.project(behind, SIZE).is_none());
    }
}
