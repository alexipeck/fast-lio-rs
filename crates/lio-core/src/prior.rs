//! The rerun stage of the refinement loop (UAV document 22): FAST-LIO run again over the same raw
//! data, nudged by an earlier pass's corrected keyframe poses and matched against that pass's
//! corrected map. Not part of FAST-LIO; off unless [`crate::lio::Lio::set_rerun`] is called.
//!
//! **Frames.** The corrected poses and map come in the *levelled* world: FAST-LIO's world (the
//! sensor's attitude when the IMU initialised) turned by the shortest rotation that takes the
//! filter's gravity onto −z, the convention of the drivers' outputs. The filter works out that
//! rotation from its own gravity once the IMU is initialised and carries the priors and the map
//! into its own world there; [`crate::lio::Lio::levelling`] hands it to the driver, which must
//! level its output with it so the rerun's path comes out in the frame its priors came in.
//!
//! **Pose priors.** The corrected path is given densely (`path`, every frame of the earlier pass)
//! with the times of its keyframes (`keyframe_times`). A keyframe's prior goes to the first frame
//! ending at or after the keyframe's time (within `time_tol`; the earlier pass may have grouped
//! sweeps into frames differently), with the corrected pose interpolated to that frame's end. It
//! adds four rows to the same iterated update as the scan's point-to-plane rows: the position
//! (levelled x, y, z with `sigma_h`, `sigma_h`, `sigma_v`) and the heading about the filter's
//! gravity (`sigma_yaw`). Roll and pitch are left to gravity. Each row is whitened to the scan
//! rows' noise (`LASER_POINT_COV`), so scans and prior are fused jointly; a prior further than
//! `huber` sigmas from the state is down-weighted (Huber), so a wrong prior cannot drag the scans.
//!
//! **Corrected map.** A second, static ikd-tree of the given points. Each scan point looks for its
//! plane there first; only where that map has no five neighbours within FAST-LIO's 2.24 m does it
//! fall back to the filter's own map. The own map still grows by FAST-LIO's rule, judged against
//! the nearest points found (the corrected map's where it has them), so it fills in only where the
//! corrected map is empty.

use crate::mat::{Mat3, Vec3};
use crate::so3::Quat;

/// One corrected pose, in the levelled world: the IMU's position and attitude at time `t`.
#[derive(Clone, Copy, Debug)]
pub struct PosePrior {
    pub t: f64,
    pub pos: Vec3,
    pub rot: Quat,
}

#[derive(Clone, Copy, Debug)]
pub struct PriorConfig {
    /// Horizontal position sigma (m).
    pub sigma_h: f64,
    /// Vertical position sigma (m).
    pub sigma_v: f64,
    /// Heading sigma about gravity (rad).
    pub sigma_yaw: f64,
    /// Down-weight a prior beyond this many sigmas (Huber); 0 = never.
    pub huber: f64,
    /// A keyframe's prior goes to the first frame ending at or after its time, if within this (s).
    pub time_tol: f64,
    /// Voxel (m) for thinning the corrected map: one point per cell; 0 keeps every point.
    pub map_voxel: f64,
    /// A prior in every frame (the path interpolated to the frame's end), not only at keyframes.
    pub every_frame: bool,
    /// If > 0, each prior row's sigma is set so that its information is this share of the
    /// frame's scan rows' information along the same direction (position along the levelled
    /// axis, rotation about gravity), in place of `sigma_h`, `sigma_v`, `sigma_yaw`.
    pub share: f64,
}

impl Default for PriorConfig {
    fn default() -> Self {
        Self {
            sigma_h: 0.05,
            sigma_v: 0.05,
            sigma_yaw: 0.2f64.to_radians(),
            huber: 3.0,
            time_tol: 0.15,
            map_voxel: 0.1,
            every_frame: false,
            share: 0.0,
        }
    }
}

/// What a rerun is given, in the levelled world: the corrected path (every frame, by time), the
/// times of the keyframes at which it is a prior (empty: no priors) and the corrected map.
///
/// `track`, if not empty, is the corrected motion densely (e.g. at every IMU sample, by time):
/// each frame is then de-skewed by it, every point moved by the track's motion from its time to
/// the frame's end, instead of by the IMU propagated from the filter's state. Only its motion
/// within a frame is used, so its world frame does not matter.
#[derive(Clone, Debug, Default)]
pub struct RerunInput {
    pub path: Vec<PosePrior>,
    pub keyframe_times: Vec<f64>,
    pub map: Vec<[f32; 3]>,
    pub cfg: PriorConfig,
    pub track: Vec<PosePrior>,
}

/// `path` (sorted by time) at `t`: position linear, rotation slerped; None outside it.
pub fn interpolate(path: &[PosePrior], t: f64) -> Option<PosePrior> {
    let i = path.partition_point(|p| p.t < t);
    if i == 0 {
        return path.first().filter(|p| (p.t - t).abs() < 1e-9).copied();
    }
    let (a, b) = (path.get(i - 1)?, path.get(i)?);
    let u = if b.t > a.t {
        (t - a.t) / (b.t - a.t)
    } else {
        0.0
    };
    let d = crate::so3::log(&(a.rot.conjugate() * b.rot));
    Some(PosePrior {
        t,
        pos: a.pos + (b.pos - a.pos) * u,
        rot: a.rot * crate::so3::exp(&d, u),
    })
}

/// How one prior fared in its frame's update: the normalised innovation (residual over sigma;
/// x, y, z levelled, then heading) before the update (the propagated state) and after it, and the
/// Huber weight of the last iteration.
#[derive(Clone, Copy, Debug, Default)]
pub struct PriorUse {
    pub t: f64,
    pub before: [f64; 4],
    pub after: [f64; 4],
    pub weight: f64,
}

/// The shortest rotation taking `g` (gravity in the filter's world) onto −z, as
/// `nalgebra::UnitQuaternion::rotation_between` gives it.
pub fn levelling_from_gravity(g: &Vec3) -> Quat {
    let a = g.normalized();
    let b = Vec3::new(0.0, 0.0, -1.0);
    let c = a.cross(&b);
    let s = c.norm();
    let d = a.dot(&b);
    if s < 1e-12 {
        if d > 0.0 {
            return Quat::IDENTITY;
        }
        // Opposite: half a turn about x, as the drivers fall back to.
        return Quat::new(0.0, 1.0, 0.0, 0.0);
    }
    let angle = s.atan2(d);
    let axis = c / s;
    let h = 0.5 * angle;
    Quat::new(
        h.cos(),
        axis[0] * h.sin(),
        axis[1] * h.sin(),
        axis[2] * h.sin(),
    )
}

/// The prior's rows for the iterated update, at state (`pos`, `rot`); the prior `p` and the
/// state are both in the filter's world (the levelled prior turned by `lv`⁻¹).
/// `lv` turns the filter's world into the levelled one, `up` is the filter's up (−gravity, unit).
/// Returns (rows over [pos, rot] as the 12-wide measurement rows, residuals, normalised
/// residuals before weighting, Huber weight). `r` is the scan rows' noise. `sig` replaces the
/// configured sigmas (x, y, z, heading) if given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prior_rows(
    p: &PosePrior,
    cfg: &PriorConfig,
    sig: Option<[f64; 4]>,
    lv: &Quat,
    up: &Vec3,
    pos: &Vec3,
    rot: &Quat,
    r: f64,
) -> ([[f64; 12]; 4], [f64; 4], [f64; 4], f64) {
    // Position, in the levelled frame: residual lv·(p_prior − pos), d(lv·pos)/d(pos) = lv.
    let lvm: Mat3 = lv.to_matrix();
    let d = lv.rotate(&(p.pos - *pos));
    // Heading: the world-frame rotation from the state to the prior, about up. A body-frame
    // increment δ moves the state's world rotation by rot·δ, so the row is (rotᵀ·up)ᵀ.
    let dq = p.rot * rot.conjugate();
    let w = crate::so3::log(&dq);
    let yaw = up.dot(&w);
    let row_yaw = rot.conjugate().rotate(up);
    let sig = sig.unwrap_or([cfg.sigma_h, cfg.sigma_h, cfg.sigma_v, cfg.sigma_yaw]);
    let res = [d[0], d[1], d[2], yaw];
    let norm: [f64; 4] = std::array::from_fn(|i| res[i] / sig[i]);
    let e = norm.iter().map(|v| v * v).sum::<f64>().sqrt();
    let weight = if cfg.huber > 0.0 && e > cfg.huber {
        cfg.huber / e
    } else {
        1.0
    };
    let mut rows = [[0.0; 12]; 4];
    let mut h = [0.0; 4];
    for i in 0..4 {
        // Whitened to the scan rows' noise r: row·sqrt(r·w)/sigma.
        let s = (r * weight).sqrt() / sig[i];
        if i < 3 {
            for c in 0..3 {
                rows[i][c] = lvm[(i, c)] * s;
            }
        } else {
            for c in 0..3 {
                rows[i][3 + c] = row_yaw[c] * s;
            }
        }
        h[i] = res[i] * s;
    }
    (rows, h, norm, weight)
}

/// The prior's sigmas for [`PriorConfig::share`]: for each prior row, the scan rows'
/// information along its direction, Σ (row · direction)² / `r` (levelled x, y, z on the
/// position columns; the body's up, `rot`ᵀ·`up`, on the rotation columns), and the sigma that
/// gives the prior `share` of it. Rows with no information get a sigma of 1e9 (no pull).
pub(crate) fn share_sigmas(
    h_x: &[[f64; 12]],
    lv: &Quat,
    up: &Vec3,
    rot: &Quat,
    share: f64,
    r: f64,
) -> [f64; 4] {
    let lvm: Mat3 = lv.to_matrix();
    let yaw = rot.conjugate().rotate(up);
    let mut info = [0.0; 4];
    for row in h_x {
        for (i, v) in info.iter_mut().take(3).enumerate() {
            let a = lvm[(i, 0)] * row[0] + lvm[(i, 1)] * row[1] + lvm[(i, 2)] * row[2];
            *v += a * a;
        }
        let b = yaw[0] * row[3] + yaw[1] * row[4] + yaw[2] * row[5];
        info[3] += b * b;
    }
    info.map(|v| {
        if v > 0.0 {
            (r / (share * v)).sqrt()
        } else {
            1e9
        }
    })
}

/// One point per `voxel` cell (the first given), all of them if `voxel` is 0.
pub fn thin(points: &[[f32; 3]], voxel: f64) -> Vec<[f32; 3]> {
    if voxel <= 0.0 {
        return points.to_vec();
    }
    let mut seen = std::collections::HashSet::with_capacity(points.len());
    let inv = 1.0 / voxel;
    points
        .iter()
        .filter(|p| {
            let k = [0, 1, 2].map(|i| (f64::from(p[i]) * inv).floor() as i64);
            seen.insert(k)
        })
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levelling_takes_gravity_down() {
        let g = Vec3::new(0.3, -0.2, -9.7);
        let q = levelling_from_gravity(&g);
        let v = q.rotate(&g.normalized());
        assert!((v[2] + 1.0).abs() < 1e-12 && v[0].abs() < 1e-12 && v[1].abs() < 1e-12);
    }

    #[test]
    fn interpolates_between_poses() {
        let a = PosePrior {
            t: 1.0,
            pos: Vec3::new(0.0, 0.0, 0.0),
            rot: Quat::IDENTITY,
        };
        let b = PosePrior {
            t: 2.0,
            pos: Vec3::new(1.0, 2.0, 0.0),
            rot: crate::so3::exp(&Vec3::new(0.0, 0.0, 0.4), 1.0),
        };
        let m = interpolate(&[a, b], 1.25).unwrap();
        assert!((m.pos - Vec3::new(0.25, 0.5, 0.0)).norm() < 1e-12);
        assert!((crate::so3::log(&m.rot) - Vec3::new(0.0, 0.0, 0.1)).norm() < 1e-12);
        assert!(interpolate(&[a, b], 2.5).is_none() && interpolate(&[a, b], 0.5).is_none());
    }

    #[test]
    fn rows_point_from_state_to_prior() {
        let cfg = PriorConfig::default();
        let lv = Quat::IDENTITY;
        let up = Vec3::new(0.0, 0.0, 1.0);
        let yaw = 0.01;
        let prior = PosePrior {
            t: 0.0,
            pos: Vec3::new(0.02, 0.0, 0.0),
            rot: crate::so3::exp(&Vec3::new(0.0, 0.0, yaw), 1.0),
        };
        let (rows, h, norm, w) = prior_rows(
            &prior,
            &cfg,
            None,
            &lv,
            &up,
            &Vec3::zeros(),
            &Quat::IDENTITY,
            0.001,
        );
        assert!((norm[0] - 0.4).abs() < 1e-9 && (norm[3] - yaw / cfg.sigma_yaw).abs() < 1e-9);
        assert_eq!(w, 1.0); // 2.9 sigma in all: inside the Huber bound
        let _ = (rows, h);
    }

    /// The prior's rows alone in FAST-LIO's iterated update: a tight prior puts the state on it,
    /// a loose one leaves the state where it was.
    fn update_with(sigma: f64) -> crate::state::State {
        use crate::esekf::Esekf;
        let cfg = PriorConfig {
            sigma_h: sigma,
            sigma_v: sigma,
            sigma_yaw: sigma,
            huber: 0.0,
            ..PriorConfig::default()
        };
        let lv = crate::so3::exp(&Vec3::new(0.05, -0.03, 0.0), 1.0);
        let up = lv.conjugate().rotate(&Vec3::new(0.0, 0.0, 1.0));
        let prior = PosePrior {
            t: 0.0,
            pos: Vec3::new(0.3, -0.2, 0.1),
            rot: lv * crate::so3::exp(&Vec3::new(0.0, 0.0, 0.02), 1.0),
        };
        let mut kf = Esekf::default();
        let limit = [0.001; crate::state::DOF];
        kf.update_iterated_dyn_share_modified(0.001, 4, &limit, |s, d| {
            let (rows, h, _, _) = prior_rows(&prior, &cfg, None, &lv, &up, &s.pos, &s.rot, 0.001);
            d.h_x = rows.to_vec();
            d.h = h.to_vec();
        });
        kf.x
    }

    #[test]
    fn tight_prior_lands_loose_prior_leaves() {
        let x = update_with(1e-4);
        let lv = crate::so3::exp(&Vec3::new(0.05, -0.03, 0.0), 1.0);
        // prior_rows takes the prior already in the filter's world.
        let want = Vec3::new(0.3, -0.2, 0.1);
        assert!((x.pos - want).norm() < 1e-3, "{:?} vs {:?}", x.pos, want);
        let up = lv.conjugate().rotate(&Vec3::new(0.0, 0.0, 1.0));
        let w = crate::so3::log(
            &(lv * crate::so3::exp(&Vec3::new(0.0, 0.0, 0.02), 1.0) * x.rot.conjugate()),
        );
        assert!(up.dot(&w).abs() < 1e-4, "heading left {}", up.dot(&w));
        let y = update_with(1e3);
        assert!(y.pos.norm() < 1e-6 && crate::so3::log(&y.rot).norm() < 1e-6);
    }
}
