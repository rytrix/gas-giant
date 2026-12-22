//! Latitude structure of the planet: zonal jets, cloud bands and the
//! precomputed coefficients of the spherical Poisson solve.
//!
//! Units: planet radius = 1, and a wind speed of 1 is about 100 m/s.

use bytemuck::{Pod, Zeroable};
use std::f64::consts::PI;

pub const ROWS: usize = 4096;
/// Twice the planet's rotation rate. Sets how strongly turbulence organises into bands.
const TWO_OMEGA: f64 = 90.0;
/// Deformation radius: the natural size of coherent vortices.
const DEFORMATION_RADIUS: f64 = 0.045;

/// Matches `Lat` in sim_common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Lat {
    pub u: f32,
    pub pv: f32,
    pub band: f32,
    pub turb: f32,
    pub festoon: f32,
    pub _pad: [f32; 3],
}

/// (latitude, peak speed, half width) of each jet, in degrees, after Jupiter's measured
/// winds, with the temperate jets strengthened so their bands stay distinct.
const JETS: &[(f64, f64, f64)] = &[
    (7.0, 1.00, 3.6),
    (0.0, 0.62, 4.5),
    (-7.0, 1.15, 3.6),
    (17.0, -0.42, 2.6),
    (23.8, 1.45, 1.7),
    (30.5, -0.40, 2.2),
    (35.5, 0.63, 2.0),
    (39.5, -0.33, 1.8),
    (43.0, 0.54, 1.9),
    (48.0, 0.57, 1.9),
    (56.0, 0.48, 2.0),
    (64.0, 0.42, 2.2),
    (72.0, 0.22, 2.4),
    (-18.8, -0.72, 2.6),
    (-27.0, 0.56, 2.0),
    (-32.0, -0.51, 1.9),
    (-36.3, 0.63, 1.8),
    (-40.0, -0.24, 1.6),
    (-43.8, 0.69, 1.8),
    (-52.5, 0.66, 2.0),
    (-59.0, 0.45, 2.0),
    (-67.0, 0.45, 2.4),
    (-75.0, 0.20, 2.4),
];

/// (latitude, darkness) knots of the belt/zone pattern: 0 = white zone, 1 = darkest belt.
const BANDS: &[(f64, f64)] = &[
    (-90.0, 0.52),
    (-68.0, 0.50),
    (-62.0, 0.40),
    (-56.0, 0.68),
    (-51.0, 0.28),
    (-46.0, 0.72),
    (-41.0, 0.24),
    (-37.0, 0.62),
    (-33.5, 0.14),
    (-30.0, 0.66),
    (-27.0, 0.44),
    (-24.5, 0.10),
    (-20.8, 0.12),
    (-18.8, 0.74),
    (-15.0, 0.62),
    (-12.0, 0.70),
    (-8.5, 0.80),
    (-6.3, 0.22),
    (-3.0, 0.10),
    (-0.5, 0.26),
    (2.5, 0.10),
    (6.0, 0.18),
    (8.0, 0.84),
    (12.0, 0.90),
    (16.0, 0.78),
    (18.3, 0.18),
    (22.0, 0.10),
    (24.0, 0.74),
    (27.5, 0.58),
    (30.5, 0.12),
    (34.0, 0.24),
    (36.5, 0.68),
    (40.0, 0.18),
    (44.0, 0.70),
    (48.0, 0.24),
    (53.0, 0.66),
    (58.0, 0.38),
    (64.0, 0.52),
    (90.0, 0.54),
];

fn gauss(x: f64, center: f64, width: f64) -> f64 {
    (-((x - center) / width).powi(2)).exp()
}

fn zonal_wind(lat: f64) -> f64 {
    let deg = lat.to_degrees();
    JETS.iter().map(|&(c, a, w)| a * gauss(deg, c, w)).sum()
}

/// Zonal wind for the CPU-side storm tracker.
pub fn wind_at(lat: f32) -> f32 {
    zonal_wind(lat as f64) as f32
}

fn band(lat: f64) -> f64 {
    let deg = lat.to_degrees();
    let i = BANDS
        .partition_point(|k| k.0 <= deg)
        .clamp(1, BANDS.len() - 1);
    let (a, b) = (BANDS[i - 1], BANDS[i]);
    let t = ((deg - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    a.1 + (b.1 - a.1) * t * t * (3.0 - 2.0 * t)
}

/// Potential vorticity of the undisturbed jets: planetary plus relative.
fn jet_pv(lat: f64) -> f64 {
    let h = 1e-4;
    let flux = |l: f64| zonal_wind(l) * l.cos();
    let relative = -(flux(lat + h) - flux(lat - h)) / (2.0 * h) / lat.cos().max(1e-3);
    TWO_OMEGA * lat.sin() + relative
}

pub fn lat_table() -> Vec<Lat> {
    (0..ROWS)
        .map(|i| {
            let lat = (i as f64 / (ROWS - 1) as f64 - 0.5) * PI;
            let deg = lat.to_degrees();
            let b = band(lat);
            // Belts convect; the wake west of the great spot and the poles do so most.
            let turb =
                0.30 + 0.75 * b + 0.45 * gauss(deg, -14.5, 4.0) + 0.25 * gauss(deg, 13.0, 4.0)
                    - 0.35 * gauss(deg.abs(), 43.0, 11.0)
                    + 0.25 * (deg.abs() / 65.0).min(1.0).powi(3);
            Lat {
                u: zonal_wind(lat) as f32,
                pv: jet_pv(lat) as f32,
                band: b as f32,
                turb: turb as f32,
                festoon: gauss(deg, 6.6, 1.3) as f32,
                _pad: [0.0; 3],
            }
        })
        .collect()
}

pub struct Tridiagonal {
    /// Sub-diagonal, one entry per row.
    pub lower: Vec<f32>,
    /// `[c', 1/denominator]` for each wavenumber 0..=w/2, then row.
    pub factors: Vec<[f32; 2]>,
}

/// Thomas factors of (laplacian - 1/Ld^2) for every zonal wavenumber on a w x h grid.
pub fn poisson_factors(w: usize, h: usize) -> Tridiagonal {
    let d = PI / h as f64;
    let edge = |j: usize| (j as f64 * d - PI / 2.0).cos().max(0.0);
    let center = |j: usize| ((j as f64 + 0.5) * d - PI / 2.0).cos();
    // No flux through the poles: the cosine at the outer cell edges vanishes.
    let sub = |j: usize| {
        if j == 0 {
            0.0
        } else {
            edge(j) / (center(j) * d * d)
        }
    };
    let sup = |j: usize| {
        if j + 1 == h {
            0.0
        } else {
            edge(j + 1) / (center(j) * d * d)
        }
    };

    let mut factors = Vec::with_capacity((w / 2 + 1) * h);
    for m in 0..=w / 2 {
        let mut c = 0.0;
        for j in 0..h {
            let zonal = (m as f64 / center(j)).powi(2);
            let diag = -sub(j) - sup(j) - zonal - DEFORMATION_RADIUS.powi(-2);
            let inv = 1.0 / (diag - sub(j) * c);
            c = sup(j) * inv;
            factors.push([c as f32, inv as f32]);
        }
    }
    Tridiagonal {
        lower: (0..h).map(|j| sub(j) as f32).collect(),
        factors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Applying the operator to the solution must give back the right-hand side.
    #[test]
    fn poisson_factors_invert_the_operator() {
        let (w, h) = (64, 128);
        let t = poisson_factors(w, h);
        let d = PI / h as f64;
        let cos = |j: f64| (j * d - PI / 2.0).cos();
        for m in [0usize, 1, 5, 32] {
            let rhs: Vec<f64> = (0..h).map(|j| (j as f64 * 0.21).sin()).collect();
            let f = &t.factors[m * h..(m + 1) * h];
            let mut x = vec![0.0f64; h];
            let mut prev = 0.0;
            for j in 0..h {
                prev = (rhs[j] - t.lower[j] as f64 * prev) * f[j][1] as f64;
                x[j] = prev;
            }
            for j in (0..h - 1).rev() {
                x[j] -= f[j][0] as f64 * x[j + 1];
            }
            for j in 1..h - 1 {
                let c = cos(j as f64 + 0.5);
                let lap = (cos(j as f64 + 1.0) * (x[j + 1] - x[j])
                    - cos(j as f64) * (x[j] - x[j - 1]))
                    / (c * d * d)
                    - (m as f64 / c).powi(2) * x[j]
                    - x[j] / DEFORMATION_RADIUS.powi(2);
                assert!(
                    (lap - rhs[j]).abs() < 1e-3,
                    "m={m} j={j}: {lap} vs {}",
                    rhs[j]
                );
            }
        }
    }

    #[test]
    fn profiles_are_finite_and_in_range() {
        for l in lat_table() {
            assert!(l.u.is_finite() && l.pv.is_finite() && l.u.abs() < 3.0);
            assert!((0.0..=1.0).contains(&l.band) && l.turb > 0.0);
        }
    }
}
