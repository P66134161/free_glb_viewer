use glam::{DMat4, DVec3, DVec4, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Orbit,
    Fly,
}

#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    // Each plane is (nx, ny, nz, d) in world space with inward-pointing normal: dot(n, p) + d >= 0.
    pub planes: [[f32; 4]; 6],
}

impl Frustum {
    pub fn from_view_proj(vp: DMat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        // Reverse-Z infinite perspective in wgpu NDC (x,y in [-w,w], z in [0,w], z_near -> w, inf -> 0).
        let raw = [
            r3 + r0, // Left
            r3 - r0, // Right
            r3 + r1, // Bottom
            r3 - r1, // Top
            r3 - r2, // Near (z_clip <= w_clip)
            r2,      // Far / in front of eye (z_clip >= 0)
        ];

        let mut planes = [[0.0f32; 4]; 6];
        for (i, p) in raw.iter().enumerate() {
            let len = p.truncate().length();
            let norm: DVec4 = if len > 1e-12 { *p / len } else { *p };
            planes[i] = [norm.x as f32, norm.y as f32, norm.z as f32, norm.w as f32];
        }
        Self { planes }
    }

    #[inline]
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { max[0] } else { min[0] };
            let py = if p[1] >= 0.0 { max[1] } else { min[1] };
            let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

pub struct Camera {
    pub mode: CameraMode,
    pub target: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
    pub desired_target: DVec3,
    pub desired_yaw: f64,
    pub desired_pitch: f64,
    pub desired_distance: f64,
    pub fly_pos: DVec3,
    pub fly_speed: f64,
    pub fov_y_deg: f64,
    pub scene_radius: f64,
    has_fitted: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            mode: CameraMode::Orbit,
            target: DVec3::ZERO,
            yaw: 0.75,
            pitch: 0.55,
            distance: 10.0,
            desired_target: DVec3::ZERO,
            desired_yaw: 0.75,
            desired_pitch: 0.55,
            desired_distance: 10.0,
            fly_pos: DVec3::new(0.0, 5.0, 10.0),
            fly_speed: 500.0,
            fov_y_deg: 50.0,
            scene_radius: 10.0,
            has_fitted: false,
        }
    }
}

impl Camera {
    /// Immediately snaps smoothed camera state to its desired target values.
    pub fn snap(&mut self) {
        self.target = self.desired_target;
        self.yaw = self.desired_yaw;
        self.pitch = self.desired_pitch;
        self.distance = self.desired_distance;
        self.fly_pos = self.eye_position();
    }

    pub fn fit_bounds(&mut self, min: DVec3, max: DVec3) {
        let center = (min + max) * 0.5;
        let extent = max - min;
        let radius = (extent.length() * 0.5).max(0.1);
        self.scene_radius = radius;
        let fov_rad = self.fov_y_deg.to_radians();
        self.desired_target = center;
        self.desired_distance = (radius / (fov_rad * 0.5).sin()) * 0.92;
        self.desired_yaw = 0.65;
        self.desired_pitch = 0.52;
        self.fly_speed = (radius * 0.15).max(1.0);
        if !self.has_fitted {
            self.has_fitted = true;
            self.snap();
        }
    }

    pub fn set_preset_top(&mut self) {
        self.mode = CameraMode::Orbit;
        self.desired_yaw = 0.0;
        self.desired_pitch = 1.54;
    }

    pub fn set_preset_front(&mut self) {
        self.mode = CameraMode::Orbit;
        self.desired_yaw = 0.0;
        self.desired_pitch = 0.08;
    }

    pub fn set_preset_side(&mut self) {
        self.mode = CameraMode::Orbit;
        self.desired_yaw = std::f64::consts::FRAC_PI_2;
        self.desired_pitch = 0.12;
    }

    pub fn set_preset_iso(&mut self) {
        self.mode = CameraMode::Orbit;
        self.desired_yaw = 0.65;
        self.desired_pitch = 0.52;
    }

    pub fn toggle_mode(&mut self) {
        match self.mode {
            CameraMode::Orbit => {
                self.snap();
                self.fly_pos = self.eye_position();
                self.mode = CameraMode::Fly;
            }
            CameraMode::Fly => {
                let fwd = self.forward();
                let dist = self.distance.clamp(self.scene_radius * 0.005, self.scene_radius * 2.0);
                self.target = self.fly_pos + fwd * dist;
                self.distance = dist;
                self.desired_target = self.target;
                self.desired_distance = self.distance;
                self.desired_yaw = self.yaw;
                self.desired_pitch = self.pitch;
                self.mode = CameraMode::Orbit;
            }
        }
    }

    pub fn forward(&self) -> DVec3 {
        let cp = self.pitch.cos();
        DVec3::new(
            -self.yaw.sin() * cp,
            -self.pitch.sin(),
            -self.yaw.cos() * cp,
        )
        .normalize()
    }

    pub fn right(&self) -> DVec3 {
        self.forward().cross(DVec3::Y).normalize_or(DVec3::X)
    }

    pub fn eye_position(&self) -> DVec3 {
        match self.mode {
            CameraMode::Orbit => self.target - self.forward() * self.distance,
            CameraMode::Fly => self.fly_pos,
        }
    }

    pub fn orbit_drag(&mut self, dx: f64, dy: f64) {
        self.desired_yaw -= dx * 0.006;
        self.desired_pitch = (self.desired_pitch + dy * 0.006).clamp(-1.55, 1.55);
        if self.mode == CameraMode::Fly {
            self.yaw = self.desired_yaw;
            self.pitch = self.desired_pitch;
        }
    }

    pub fn pan_drag(&mut self, dx: f64, dy: f64, viewport_h: f64) {
        let scale = (2.0 * self.desired_distance * (self.fov_y_deg.to_radians() * 0.5).tan())
            / viewport_h.max(1.0);
        let right = self.right();
        let up = right.cross(self.forward()).normalize();
        let delta = (-right * dx + up * dy) * scale;
        self.desired_target += delta;
        self.fly_pos += delta;
    }

    pub fn zoom(&mut self, scroll_delta: f64) {
        match self.mode {
            CameraMode::Orbit => {
                let factor = (-scroll_delta * 0.12).exp();
                let min_d = (self.scene_radius * 1e-4).max(0.05);
                let max_d = self.scene_radius * 20.0;
                self.desired_distance = (self.desired_distance * factor).clamp(min_d, max_d);
            }
            CameraMode::Fly => {
                let factor = (scroll_delta * 0.15).exp();
                self.fly_speed = (self.fly_speed * factor).clamp(0.1, self.scene_radius * 2.0);
            }
        }
    }

    /// Advances smooth exponential damping (and optional orbit turntable rotation).
    pub fn step_smooth(&mut self, dt: f64, auto_rotate: bool) {
        if self.mode != CameraMode::Orbit {
            return;
        }
        if auto_rotate {
            self.desired_yaw += 0.35 * dt;
        }
        let alpha = 1.0 - (-18.0 * dt.max(0.0)).exp();
        self.yaw += (self.desired_yaw - self.yaw) * alpha;
        self.pitch += (self.desired_pitch - self.pitch) * alpha;
        self.distance += (self.desired_distance - self.distance) * alpha;
        self.target = self.target.lerp(self.desired_target, alpha);

        if (self.desired_yaw - self.yaw).abs() < 1e-6 {
            self.yaw = self.desired_yaw;
        }
        if (self.desired_pitch - self.pitch).abs() < 1e-6 {
            self.pitch = self.desired_pitch;
        }
        if (self.desired_distance - self.distance).abs() < 1e-5 * self.distance.max(1.0) {
            self.distance = self.desired_distance;
        }
        if self.desired_target.distance_squared(self.target) < 1e-8 {
            self.target = self.desired_target;
        }
    }

    pub fn fly_step(&mut self, forward_in: f64, right_in: f64, up_in: f64, boost: bool, dt: f64) {
        let mut dir = DVec3::ZERO;
        if forward_in.abs() > 0.0 {
            dir += self.forward() * forward_in;
        }
        if right_in.abs() > 0.0 {
            dir += self.right() * right_in;
        }
        if up_in.abs() > 0.0 {
            dir += DVec3::Y * up_in;
        }
        if dir.length_squared() > 1e-8 {
            let speed = self.fly_speed * if boost { 4.0 } else { 1.0 };
            self.fly_pos += dir.normalize() * speed * dt;
        }
    }

    pub fn view_matrix(&self) -> DMat4 {
        let eye = self.eye_position();
        let center = eye + self.forward();
        DMat4::look_at_rh(eye, center, DVec3::Y)
    }

    pub fn z_near(&self) -> f64 {
        let ref_dist = match self.mode {
            CameraMode::Orbit => self.distance,
            CameraMode::Fly => self.scene_radius * 0.1,
        };
        (ref_dist * 0.002)
            .clamp(self.scene_radius * 1e-5, self.scene_radius * 0.05)
            .max(0.01)
    }

    pub fn proj_matrix(&self, aspect: f64) -> DMat4 {
        let fov = self.fov_y_deg.to_radians();
        DMat4::perspective_infinite_reverse_rh(fov, aspect.max(0.01), self.z_near())
    }

    pub fn view_proj_matrix(&self, aspect: f64) -> DMat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Approximate screen-space bounding sphere diameter in pixels (for LOD selection).
    pub fn project_diameter_px(&self, center: Vec3, radius: f32, viewport_h: f32) -> f32 {
        let eye = self.eye_position().as_vec3();
        let dist = (center - eye).length().max(radius * 0.25).max(0.01);
        let half_tan = (self.fov_y_deg.to_radians() * 0.5).tan() as f32;
        (radius / (dist * half_tan)) * viewport_h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reverse_z_frustum_culling() {
        let mut cam = Camera::default();
        cam.target = DVec3::ZERO;
        cam.yaw = 0.0;
        cam.pitch = 0.0;
        cam.distance = 100.0;
        cam.scene_radius = 50.0;

        let vp = cam.view_proj_matrix(16.0 / 9.0);
        let frustum = Frustum::from_view_proj(vp);

        // Origin is directly in front of camera (at z=0, eye at z=+100 looking -Z).
        assert!(frustum.intersects_aabb([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]));
        // Far in front (at z=-10000).
        assert!(frustum.intersects_aabb([-10.0, -10.0, -10010.0], [10.0, 10.0, -9990.0]));
        // Behind camera (at z=+200).
        assert!(!frustum.intersects_aabb([-5.0, -5.0, 195.0], [5.0, 5.0, 205.0]));
        // Far to the right (x=+500 at z=0).
        assert!(!frustum.intersects_aabb([495.0, -5.0, -5.0], [505.0, 5.0, 5.0]));
        // Far above (y=+500 at z=0).
        assert!(!frustum.intersects_aabb([-5.0, 495.0, -5.0], [5.0, 505.0, 5.0]));
    }

    #[test]
    fn test_camera_smooth_and_snap() {
        let mut cam = Camera::default();
        cam.fit_bounds(DVec3::splat(-10.0), DVec3::splat(10.0));
        cam.set_preset_top();
        let initial_pitch = cam.pitch;
        cam.step_smooth(0.1, false);
        assert!(cam.pitch > initial_pitch);
        assert!(cam.pitch < cam.desired_pitch);
        cam.snap();
        assert!((cam.pitch - cam.desired_pitch).abs() < 1e-9);
        assert!((cam.yaw - cam.desired_yaw).abs() < 1e-9);
    }
}
