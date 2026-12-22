//! One free-flying camera, from deep space down into the clouds.
//!
//! It turns and rolls about its own axes, and speed scales with height so the same
//! keys work at every distance. Close to the planet it is carried around by the
//! rotation and follows the curve of the ground, so a level view stays level.

use crate::volume::{FLASHES, Flash, Lightning};
use glam::{DMat3, DQuat, DVec3, Vec3};

/// Scales the oblate planet to a unit sphere. Matches OBLATENESS in clouds.wgsl.
pub const SQUASH: DVec3 = DVec3::new(1.0, 1.0, 1.0 / (1.0 - 0.065));

/// Allowed heights above the mean cloud tops, in planet radii.
/// The lowest is where hydrogen turns to metal; matches SEA in volume.wgsl.
pub const LOWEST: f64 = -0.1990;
pub const HIGHEST: f64 = 40.0;
const FAR_FOV: f64 = 30.0;
const NEAR_FOV: f64 = 64.0;
/// Radians of turn per unit of mouse travel at the widest field of view.
const LOOK: f64 = 0.0024;
const ROLL_RATE: f64 = 1.3;

/// A resolved viewpoint, in planet radii with +z along the spin axis.
pub struct View {
    pub position: DVec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    pub sun: Vec3,
    pub fov_y: f32,
    pub flashes: [Flash; FLASHES],
    /// Seconds since the start, for things that move by themselves.
    pub time: f32,
}

/// What the pilot is asking for, each axis -1..1.
#[derive(Clone, Copy, Default)]
pub struct Controls {
    pub forward: f32,
    pub right: f32,
    /// Positive rolls clockwise, as seen by the pilot.
    pub roll: f32,
    pub boost: bool,
}

pub struct Camera {
    position: DVec3,
    /// Camera axes to world: +x right, +y up, -z forward.
    orientation: DQuat,
    /// Smoothed controls: right, forward, roll.
    motion: DVec3,
    /// Cruise speed multiplier.
    pub throttle: f64,
    sun: DVec3,
    lightning: Lightning,
    flashes: [Flash; FLASHES],
    clock: f64,
}

fn direction(longitude: f32, latitude: f32) -> DVec3 {
    let (lon, lat) = (longitude.to_radians() as f64, latitude.to_radians() as f64);
    DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
}

fn orientation(forward: DVec3, up: DVec3) -> DQuat {
    let right = forward.cross(up).normalize();
    DQuat::from_mat3(&DMat3::from_cols(right, right.cross(forward), -forward)).normalize()
}

/// 1 at or below height `near`, 0 above `far`, smooth in the logarithm between.
fn closeness(height: f64, near: f64, far: f64) -> f64 {
    let t = ((height.max(near) / near).ln() / (far / near).ln()).min(1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

impl Camera {
    /// Above a point on the planet, looking at its centre. Angles in degrees.
    pub fn new(latitude: f32, longitude: f32, distance: f32, sun: (f32, f32)) -> Self {
        let out = direction(longitude, latitude);
        Self {
            position: out * distance as f64,
            orientation: orientation(-out, DVec3::Z),
            motion: DVec3::ZERO,
            throttle: 1.0,
            sun: direction(sun.0, sun.1),
            lightning: Lightning::new(),
            flashes: Default::default(),
            clock: 0.0,
        }
    }

    /// Drops to `height` and looks towards the horizon. `heading` is degrees east of
    /// north; by default the view is across the light, which shows clouds best.
    pub fn descend(&mut self, height: f64, heading: Option<f32>, pitch: f32) {
        self.set_height(height);
        let up = self.vertical();
        let east = DVec3::Z.cross(up).normalize_or(DVec3::X);
        let north = up.cross(east);
        let level = match heading {
            Some(h) => {
                let (s, c) = (h as f64).to_radians().sin_cos();
                north * c + east * s
            }
            None => {
                let sun = (self.sun - up * self.sun.dot(up)).normalize_or(north);
                let across = [0.95, -0.95].map(|a| DQuat::from_axis_angle(up, a) * sun);
                if across[0].dot(north) > across[1].dot(north) {
                    across[0]
                } else {
                    across[1]
                }
            }
        };
        let (s, c) = (pitch as f64).to_radians().sin_cos();
        self.orientation = orientation(level * c + up * s, up);
    }

    /// Height above the mean cloud tops.
    pub fn height(&self) -> f64 {
        (self.position * SQUASH).length() - 1.0
    }

    fn set_height(&mut self, height: f64) {
        let p = self.position * SQUASH;
        self.position = p * ((1.0 + height.clamp(LOWEST, HIGHEST)) / p.length()) / SQUASH;
    }

    /// Local up: the normal of the oblate cloud surface.
    fn vertical(&self) -> DVec3 {
        (self.position * SQUASH * SQUASH).normalize()
    }

    fn fov(&self) -> f64 {
        let k = closeness(self.height(), 0.02, 2.5);
        (FAR_FOV + (NEAR_FOV - FAR_FOV) * k).to_radians()
    }

    /// Mouse look: moving right turns right, moving down (positive `dy`) looks down.
    pub fn look(&mut self, dx: f64, dy: f64) {
        let k = LOOK * self.fov() / NEAR_FOV.to_radians();
        let turn = DQuat::from_rotation_y(-dx * k) * DQuat::from_rotation_x(-dy * k);
        self.orientation = (self.orientation * turn).normalize();
    }

    /// Whether the sun is in front of the camera; decides which way a drag turns it.
    pub fn sun_ahead(&self) -> bool {
        self.sun.dot(self.orientation * DVec3::NEG_Z) > 0.0
    }

    /// Moves the sun so that it (or, when it is behind the camera, the light it
    /// casts) follows the mouse. `dx` and `dy` are fractions of the window height.
    pub fn drag_sun(&mut self, dx: f64, dy: f64, ahead: bool) {
        let side = if ahead { -1.0 } else { 1.0 };
        let up = self.orientation * DVec3::Y;
        let right = self.orientation * DVec3::X;
        let turn = DQuat::from_axis_angle(up, dx * 2.5 * side)
            * DQuat::from_axis_angle(right, dy * 2.5 * side);
        self.sun = (turn * self.sun).normalize();
    }

    /// `turned` is how far the planet rotated this frame, to a new total of `rotation`.
    pub fn update(&mut self, seconds: f32, controls: Controls, turned: f64, rotation: f64) {
        let dt = seconds as f64;
        self.clock += dt;
        // Ride along with the rotation when close enough for it to matter.
        let carry = DQuat::from_rotation_z(turned * closeness(self.height(), 0.05, 1.2));
        self.position = carry * self.position;
        self.orientation = carry * self.orientation;

        let wanted = DVec3::new(
            controls.right as f64,
            controls.forward as f64,
            controls.roll as f64,
        );
        self.motion += (wanted - self.motion) * (1.0 - (-5.0 * dt).exp());
        self.orientation = (self.orientation
            * DQuat::from_rotation_z(-self.motion.z * ROLL_RATE * dt))
        .normalize();

        let boost = if controls.boost { 4.0 } else { 1.0 };
        let speed = 0.0024 * self.throttle * boost * (1.0 + (self.height() / 0.005).max(0.0));
        let push = DVec3::new(self.motion.x, 0.0, -self.motion.y).clamp_length_max(1.0);
        let before = self.vertical();
        self.position += self.orientation * push * speed.min(6.0) * dt;
        self.set_height(self.height());

        // Follow the curve of the planet while skimming it.
        let follow = closeness(self.height(), 0.02, 0.25);
        let bend = DQuat::from_rotation_arc(before, self.vertical());
        self.orientation = (DQuat::IDENTITY.slerp(bend, follow) * self.orientation).normalize();

        self.flashes = if self.height() < 0.0 {
            let eye = DQuat::from_rotation_z(-rotation) * self.position * SQUASH;
            self.lightning.update(seconds, eye)
        } else {
            Default::default()
        };
    }

    /// How fast weather and rotation run: time slows as the scenery gets closer.
    pub fn time_scale(&self) -> f64 {
        1.0 - 0.965 * closeness(self.height(), 0.02, 1.2)
    }

    pub fn brightest_flash(&self) -> f32 {
        self.flashes.iter().fold(0.0, |m, f| m.max(f.power))
    }

    pub fn view(&self) -> View {
        View {
            position: self.position,
            right: (self.orientation * DVec3::X).as_vec3(),
            up: (self.orientation * DVec3::Y).as_vec3(),
            forward: (self.orientation * DVec3::NEG_Z).as_vec3(),
            sun: self.sun.as_vec3(),
            fov_y: self.fov() as f32,
            flashes: self.flashes,
            time: (self.clock % 3600.0) as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera::new(-20.0, 40.0, 4.0, (10.0, 3.0))
    }

    #[test]
    fn mouse_look_is_not_inverted() {
        let start = camera().view();
        let mut c = camera();
        c.look(50.0, 0.0);
        assert!(
            c.view().forward.dot(start.right) > 0.01,
            "mouse right must look right"
        );
        let mut c = camera();
        c.look(0.0, 50.0);
        assert!(
            c.view().forward.dot(start.up) < -0.01,
            "mouse down must look down"
        );
    }

    #[test]
    fn keys_move_and_roll_the_right_way() {
        let start = camera().view();
        let run = |controls| {
            let mut c = camera();
            for _ in 0..30 {
                c.update(0.016, controls, 0.0, 0.0);
            }
            c.view()
        };
        let moved = |v: &View| (v.position - start.position).as_vec3();
        let w = run(Controls {
            forward: 1.0,
            ..Default::default()
        });
        assert!(moved(&w).dot(start.forward) > 0.0);
        let d = run(Controls {
            right: 1.0,
            ..Default::default()
        });
        assert!(moved(&d).dot(start.right) > 0.0);
        // Rolling clockwise tips the camera's up towards its right.
        let e = run(Controls {
            roll: 1.0,
            ..Default::default()
        });
        assert!(e.up.dot(start.right) > 0.05 && e.forward.dot(start.forward) > 0.9999);
    }

    #[test]
    fn dragged_light_follows_the_mouse() {
        for longitude in [30.0, 215.0] {
            let mut c = Camera::new(0.0, 40.0, 4.0, (longitude, 0.0));
            let v = c.view();
            let ahead = c.sun_ahead();
            c.drag_sun(0.1, -0.1, ahead);
            let change = c.view().sun - v.sun;
            assert!(change.dot(v.right) > 0.05 && change.dot(v.up) > 0.05);
        }
    }

    #[test]
    fn cruising_stays_level_and_in_bounds() {
        let mut c = camera();
        c.descend(0.002, Some(30.0), 0.0);
        let forward = Controls {
            forward: 1.0,
            boost: true,
            ..Default::default()
        };
        for _ in 0..5000 {
            c.update(0.016, forward, 1e-5, 0.0);
        }
        let v = c.view();
        assert!(
            v.right.as_dvec3().dot(c.vertical()).abs() < 1e-3,
            "horizon tilted"
        );
        assert!(
            v.forward.as_dvec3().dot(c.vertical()).abs() < 0.02,
            "nose drifted"
        );
        assert!(
            (c.height() - 0.002).abs() < 0.002,
            "height drifted to {}",
            c.height()
        );

        c.descend(0.0, None, -80.0);
        for _ in 0..5000 {
            c.update(0.016, forward, 0.0, 0.0);
        }
        assert!((c.height() - LOWEST).abs() < 1e-9);
    }
}
