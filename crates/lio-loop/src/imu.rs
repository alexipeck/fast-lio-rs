//! IMU factors between keyframes (`--imu-factors`, `--imu-bias`), as GLIM's global mapping has
//! them: the IMU's samples between two neighbouring keyframes preintegrated into one change of
//! rotation, velocity and position (Forster et al., "On-Manifold Preintegration", 2017), which
//! the two keyframes' poses and velocities must agree with under gravity. The odometry's edges
//! stay in the graph: the LiDAR holds position far better than an integrated accelerometer,
//! the gyro holds rotation between neighbours better than the odometry's sigma, and gravity
//! ties the accelerations to the vertical; the IMU factors add what the sensor's own motion
//! says, so the corrected path stays one the sensor could have flown.
//!
//! States the solve adds to each keyframe's pose: its velocity (world, of the IMU's origin),
//! and with `--imu-bias` its own gyro and accelerometer bias, walking from keyframe to keyframe
//! at the bias random walk. Without `--imu-bias` the bias is one constant for the run, solved
//! with the path. Last in the order come the run's few shared unknowns: the direction of
//! gravity in the path's world (two angles; FAST-LIO's levelled world need not be the IMU's,
//! the sim's is tilted 0.64° against the truth), and the constant bias.
//!
//! Frames: `imu.bin` carries the IMU's rotation into the frame of the keyframe poses and its
//! origin there (lever arm). The samples are turned into the pose frame on reading; the
//! factors then hold the IMU's origin, `t + R l`, and its velocity. Times are on the poses'
//! clock.
//!
//! Before the first solve, [`ImuChain::prefit`] fits the velocities, the gravity direction and
//! the bias to the path the solve starts from, with the poses held: what the IMU and the path
//! as given agree on, and where the solve starts. With the IMU, keyframe 0 is held only in place
//! and heading: gravity fixes its tilt. The fitted gravity direction alone can level the output
//! (`--imu-level`), with or without the factors in the solve.
//!
//! The noise is per sample (the sim injects 0.003 rad/s and 0.03 m/s² at 200 Hz); on the sim's
//! truth with the injected bias the factors' χ² is 0.6 a term (median), so the model holds. The
//! odometry's edges are far looser than the sim's odometry is (2.5 cm against a few mm a step),
//! so at the true accelerometer noise the IMU's dead reckoning takes the positions over.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::graph::{self, GraphConfig};
use crate::math::{I3, M3, Pose, V3, add, apply, exp, hat, log, mul, scale, sub, transpose};

pub const IMU_MAGIC: &[u8; 8] = b"LIOIMU01";

/// One IMU sample in the frame of the keyframe poses: rate (rad/s) and specific force (m/s²).
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub t: f64,
    pub w: V3,
    pub a: V3,
}

#[derive(Clone, Debug)]
pub struct ImuData {
    pub samples: Vec<Sample>,
    /// The IMU's origin in the pose frame (m).
    pub lever: V3,
    /// The accelerometer's unit as read: 1 for m/s², g for a file in g.
    pub acc_unit: f64,
}

/// Reads `imu.bin` (`rescan keyframes`; see [`IMU_MAGIC`]): the magic, the IMU's rotation into
/// the pose frame (quaternion x y z w) and its origin there (3 `f64`), then per sample `f64`
/// time, gyro (3 `f64`, rad/s) and accelerometer (3 `f64`) in the IMU's frame. An accelerometer
/// whose median magnitude is under 2 is taken to read in g and is multiplied by `g`.
pub fn read_imu(path: &Path, g: f64) -> io::Result<ImuData> {
    let mut raw = Vec::new();
    BufReader::new(File::open(path)?).read_to_end(&mut raw)?;
    if raw.len() < 64 || &raw[..8] != IMU_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not an IMU file",
        ));
    }
    let f = |o: usize| f64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
    let turn = Pose::from_quat([0.0; 3], [f(8), f(16), f(24), f(32)]).r;
    let lever = [f(40), f(48), f(56)];
    let mut samples: Vec<Sample> = raw[64..]
        .chunks_exact(56)
        .map(|c| {
            let v = |i: usize| f64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
            Sample {
                t: v(0),
                w: apply(&turn, [v(1), v(2), v(3)]),
                a: apply(&turn, [v(4), v(5), v(6)]),
            }
        })
        .collect();
    samples.sort_by(|a, b| a.t.total_cmp(&b.t));
    samples.dedup_by(|a, b| a.t == b.t);
    let mut mag: Vec<f64> = samples.iter().map(|s| crate::math::norm(s.a)).collect();
    mag.sort_by(f64::total_cmp);
    let acc_unit = if mag.get(mag.len() / 2).is_some_and(|m| *m < 2.0) {
        g
    } else {
        1.0
    };
    if acc_unit != 1.0 {
        for s in &mut samples {
            s.a = scale(s.a, acc_unit);
        }
    }
    Ok(ImuData {
        samples,
        lever,
        acc_unit,
    })
}

/// How the bias is carried.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BiasMode {
    /// Held at these values (gyro rad/s, then accelerometer m/s²): no bias unknowns.
    Fixed([f64; 6]),
    /// One constant for the run, solved with the path (`--imu-factors`).
    Constant,
    /// A bias state at every keyframe, walking between them (`--imu-bias`).
    Walk,
}

#[derive(Clone, Copy, Debug)]
pub struct ImuConfig {
    /// White noise of one sample: gyro (rad/s) and accelerometer (m/s²). The sim's injected
    /// values (`injected.json`: 0.003 and 0.03 at 200 Hz) by default.
    pub gyro_noise: f64,
    pub acc_noise: f64,
    /// Bias random walk between keyframes: gyro (rad/s/√s) and accelerometer (m/s²/√s).
    pub gyro_walk: f64,
    pub acc_walk: f64,
    /// Gravity (m/s²).
    pub g: f64,
    pub bias: BiasMode,
    /// Every sigma of the factors multiplied by this (1: as the noise says).
    pub sigma_scale: f64,
    /// Loose priors keeping the shared unknowns defined: the bias about zero (rad/s, m/s²) and
    /// the gravity direction about the world's vertical (rad).
    pub bias_prior: [f64; 2],
    pub tilt_prior: f64,
}

impl Default for ImuConfig {
    fn default() -> Self {
        Self {
            gyro_noise: 0.003,
            acc_noise: 0.03,
            gyro_walk: 1e-5,
            acc_walk: 1e-4,
            g: 9.81,
            bias: BiasMode::Constant,
            sigma_scale: 1.0,
            bias_prior: [0.1, 1.0],
            tilt_prior: 5f64.to_radians(),
        }
    }
}

/// The right Jacobian of SO(3) at `p`.
pub fn right_jacobian(p: V3) -> M3 {
    let th = crate::math::norm(p);
    let k = hat(p);
    let k2 = mul(&k, &k);
    let (a, b) = if th < 1e-5 {
        (0.5 - th * th / 24.0, 1.0 / 6.0 - th * th / 120.0)
    } else {
        (
            (1.0 - th.cos()) / (th * th),
            (th - th.sin()) / (th * th * th),
        )
    };
    let mut m = I3;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] += -a * k[i][j] + b * k2[i][j];
        }
    }
    m
}

type M9 = [[f64; 9]; 9];

/// The samples between two times preintegrated at one bias: the change of rotation, velocity
/// and position in the first time's frame, without gravity, their first-order change with the
/// bias, and their covariance (rotation, velocity, position) with its Cholesky factor.
#[derive(Clone, Debug)]
pub struct Preint {
    pub dt: f64,
    pub dr: M3,
    pub dv: V3,
    pub dp: V3,
    pub jrg: M3,
    pub jvg: M3,
    pub jva: M3,
    pub jpg: M3,
    pub jpa: M3,
    pub cov: M9,
    /// Lower Cholesky factor of `cov`.
    pub chol: M9,
    /// The bias it was integrated at (gyro, accelerometer).
    pub bias: [f64; 6],
}

fn lerp(a: &Sample, b: &Sample, t: f64) -> Sample {
    let u = if b.t > a.t {
        ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Sample {
        t,
        w: add(scale(a.w, 1.0 - u), scale(b.w, u)),
        a: add(scale(a.a, 1.0 - u), scale(b.a, u)),
    }
}

/// The samples' readings at `t` (linear between the neighbours).
fn at(s: &[Sample], t: f64) -> Sample {
    let i = s.partition_point(|x| x.t <= t);
    match (i.checked_sub(1), s.get(i)) {
        (Some(a), Some(b)) => lerp(&s[a], b, t),
        (Some(a), None) => Sample { t, ..s[a] },
        (None, Some(b)) => Sample { t, ..*b },
        (None, None) => Sample {
            t,
            w: [0.0; 3],
            a: [0.0; 3],
        },
    }
}

fn cholesky9(m: &M9) -> M9 {
    let mut l = [[0.0; 9]; 9];
    for i in 0..9 {
        for j in 0..=i {
            let mut s = m[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][i] = s.max(1e-30).sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    l
}

/// Preintegrates `samples` from `t0` to `t1` at the bias `bias` (trapezoid on the turned
/// specific force, midpoint on the rate).
pub fn preintegrate(
    samples: &[Sample],
    t0: f64,
    t1: f64,
    bias: [f64; 6],
    cfg: &ImuConfig,
) -> Preint {
    let bg = [bias[0], bias[1], bias[2]];
    let ba = [bias[3], bias[4], bias[5]];
    let mut p = Preint {
        dt: t1 - t0,
        dr: I3,
        dv: [0.0; 3],
        dp: [0.0; 3],
        jrg: [[0.0; 3]; 3],
        jvg: [[0.0; 3]; 3],
        jva: [[0.0; 3]; 3],
        jpg: [[0.0; 3]; 3],
        jpa: [[0.0; 3]; 3],
        cov: [[0.0; 9]; 9],
        chol: [[0.0; 9]; 9],
        bias,
    };
    let sg = (cfg.gyro_noise * cfg.sigma_scale).powi(2);
    let sa = (cfg.acc_noise * cfg.sigma_scale).powi(2);
    // The knots: t0, every sample strictly inside, t1.
    let lo = samples.partition_point(|s| s.t <= t0);
    let hi = samples.partition_point(|s| s.t < t1);
    let mut knots = Vec::with_capacity(hi.saturating_sub(lo) + 2);
    knots.push(at(samples, t0));
    knots.extend_from_slice(&samples[lo..hi.max(lo)]);
    knots.push(at(samples, t1));
    for w in knots.windows(2) {
        let h = w[1].t - w[0].t;
        if h <= 0.0 {
            continue;
        }
        let rate = sub(scale(add(w[0].w, w[1].w), 0.5), bg);
        let (a0, a1) = (sub(w[0].a, ba), sub(w[1].a, ba));
        let am = scale(add(a0, a1), 0.5);
        let phi = scale(rate, h);
        let e = exp(phi);
        let jr = right_jacobian(phi);
        let next = mul(&p.dr, &e);
        let aw = scale(add(apply(&p.dr, a0), apply(&next, a1)), 0.5);
        // Covariance: A Σ Aᵀ + noise, with the state (rotation, velocity, position).
        let ra = mul(&p.dr, &hat(am));
        let mut a = [[0.0; 9]; 9];
        let et = transpose(&e);
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = et[i][j];
                a[3 + i][j] = -ra[i][j] * h;
                a[6 + i][j] = -0.5 * ra[i][j] * h * h;
            }
            a[3 + i][3 + i] = 1.0;
            a[6 + i][3 + i] = h;
            a[6 + i][6 + i] = 1.0;
        }
        let mut ac = [[0.0; 9]; 9];
        for i in 0..9 {
            for j in 0..9 {
                ac[i][j] = (0..9).map(|k| a[i][k] * p.cov[k][j]).sum();
            }
        }
        let mut c = [[0.0; 9]; 9];
        for i in 0..9 {
            for j in 0..9 {
                c[i][j] = (0..9).map(|k| ac[i][k] * a[j][k]).sum();
            }
        }
        // Gyro noise through Jr h, accelerometer noise through ΔR h and ½ ΔR h².
        let jj = mul(&jr, &transpose(&jr));
        let rr = mul(&p.dr, &transpose(&p.dr));
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += sg * h * h * jj[i][j];
                c[3 + i][3 + j] += sa * h * h * rr[i][j];
                c[3 + i][6 + j] += sa * 0.5 * h * h * h * rr[i][j];
                c[6 + i][3 + j] += sa * 0.5 * h * h * h * rr[i][j];
                c[6 + i][6 + j] += sa * 0.25 * h.powi(4) * rr[i][j];
            }
        }
        p.cov = c;
        // Bias Jacobians (position first, from the old velocity terms).
        let rah = mul(&ra, &p.jrg);
        for i in 0..3 {
            for j in 0..3 {
                p.jpa[i][j] += p.jva[i][j] * h - 0.5 * p.dr[i][j] * h * h;
                p.jpg[i][j] += p.jvg[i][j] * h - 0.5 * rah[i][j] * h * h;
                p.jva[i][j] -= p.dr[i][j] * h;
                p.jvg[i][j] -= rah[i][j] * h;
            }
        }
        let rot = mul(&et, &p.jrg);
        for i in 0..3 {
            for j in 0..3 {
                p.jrg[i][j] = rot[i][j] - jr[i][j] * h;
            }
        }
        p.dp = add(p.dp, add(scale(p.dv, h), scale(aw, 0.5 * h * h)));
        p.dv = add(p.dv, scale(aw, h));
        p.dr = next;
    }
    // A floor under the covariance, so a short step stays well conditioned.
    for i in 0..9 {
        p.cov[i][i] += 1e-12;
    }
    p.chol = cholesky9(&p.cov);
    p
}

/// Gravity in the world for the two tilt angles (about the world's x and y).
pub fn gravity(tilt: [f64; 2], g: f64) -> V3 {
    apply(&exp([tilt[0], tilt[1], 0.0]), [0.0, 0.0, -g])
}

/// The IMU factor's residual between keyframes i and j, whitened by the preintegration's
/// covariance: rotation, velocity, position.
#[allow(clippy::too_many_arguments)]
pub fn residual(
    p: &Preint,
    xi: &Pose,
    xj: &Pose,
    vi: V3,
    vj: V3,
    bias: &[f64; 6],
    gw: V3,
    lever: V3,
) -> [f64; 9] {
    let db: Vec<f64> = (0..6).map(|k| bias[k] - p.bias[k]).collect();
    let (dg, da) = ([db[0], db[1], db[2]], [db[3], db[4], db[5]]);
    let dr = mul(&p.dr, &exp(apply(&p.jrg, dg)));
    let dv = add(p.dv, add(apply(&p.jvg, dg), apply(&p.jva, da)));
    let dp = add(p.dp, add(apply(&p.jpg, dg), apply(&p.jpa, da)));
    let rit = transpose(&xi.r);
    let r_r = log(&mul(&transpose(&dr), &mul(&rit, &xj.r)));
    let dt = p.dt;
    let r_v = sub(apply(&rit, sub(sub(vj, vi), scale(gw, dt))), dv);
    let pi = add(xi.t, apply(&xi.r, lever));
    let pj = add(xj.t, apply(&xj.r, lever));
    let r_p = sub(
        apply(
            &rit,
            sub(sub(sub(pj, pi), scale(vi, dt)), scale(gw, 0.5 * dt * dt)),
        ),
        dp,
    );
    let r = [
        r_r[0], r_r[1], r_r[2], r_v[0], r_v[1], r_v[2], r_p[0], r_p[1], r_p[2],
    ];
    // Whitened: L⁻¹ r with cov = L Lᵀ.
    let mut y = [0.0; 9];
    for i in 0..9 {
        let mut s = r[i];
        for k in 0..i {
            s -= p.chol[i][k] * y[k];
        }
        y[i] = s / p.chol[i][i];
    }
    y
}

/// The unknowns the IMU adds: a velocity a keyframe, the bias (one, or one a keyframe), and
/// the gravity direction.
#[derive(Clone, Debug)]
pub struct ImuState {
    pub v: Vec<V3>,
    pub b: Vec<[f64; 6]>,
    pub tilt: [f64; 2],
}

/// An [`ImuChain`]'s unknowns and integrated steps at one moment ([`ImuChain::memory`]).
pub struct Memory {
    state: ImuState,
    preint: Vec<Preint>,
}

/// The IMU between a run's keyframes, for the graph ([`GraphConfig::imu`]).
pub struct ImuChain {
    pub cfg: ImuConfig,
    pub data: ImuData,
    pub times: Vec<f64>,
    state: Mutex<ImuState>,
    preint: Mutex<Vec<Preint>>,
    frozen: AtomicBool,
}

impl std::fmt::Debug for ImuChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ImuChain({} keyframes)", self.times.len())
    }
}

/// Per-interval residual sizes before whitening: (rotation rad, velocity m/s, position m, χ²).
pub type Misfit = (f64, f64, f64, f64);

impl ImuChain {
    /// The chain for keyframes at `times`, the velocities first taken from `frames` (the path
    /// at every frame) by central differences at the keyframes' times.
    pub fn new(cfg: ImuConfig, data: ImuData, times: Vec<f64>, frames: &[(f64, Pose)]) -> ImuChain {
        let n = times.len();
        let lever = data.lever;
        let v = times
            .iter()
            .map(|&t| {
                let i = frames.partition_point(|f| f.0 < t - 1e-6);
                let (a, b) = (i.saturating_sub(1), (i + 1).min(frames.len() - 1));
                if b <= a {
                    return [0.0; 3];
                }
                let pa = add(frames[a].1.t, apply(&frames[a].1.r, lever));
                let pb = add(frames[b].1.t, apply(&frames[b].1.r, lever));
                scale(sub(pb, pa), 1.0 / (frames[b].0 - frames[a].0))
            })
            .collect();
        let b0 = match cfg.bias {
            BiasMode::Fixed(b) => b,
            _ => [0.0; 6],
        };
        let b = match cfg.bias {
            BiasMode::Walk => vec![b0; n],
            _ => vec![b0],
        };
        let preint = times
            .windows(2)
            .map(|w| preintegrate(&data.samples, w[0], w[1], b0, &cfg))
            .collect();
        ImuChain {
            cfg,
            data,
            times,
            state: Mutex::new(ImuState {
                v,
                b,
                tilt: [0.0; 2],
            }),
            preint: Mutex::new(preint),
            frozen: AtomicBool::new(false),
        }
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Unknowns a keyframe: pose 6, velocity 3, and its bias 6 with `--imu-bias`.
    pub fn dim(&self) -> usize {
        if self.cfg.bias == BiasMode::Walk {
            15
        } else {
            9
        }
    }

    /// Shared unknowns, after every keyframe's: gravity's tilt 2, and the constant bias 6.
    pub fn globals(&self) -> usize {
        if self.cfg.bias == BiasMode::Constant {
            8
        } else {
            2
        }
    }

    /// The poses are held where they are (the fit before the first solve).
    pub fn frozen(&self) -> bool {
        self.frozen.load(Ordering::Relaxed)
    }

    pub fn state(&self) -> ImuState {
        self.state.lock().unwrap().clone()
    }

    pub fn set_state(&self, s: ImuState) {
        *self.state.lock().unwrap() = s;
    }

    /// All that a solve changes in the chain, to go back to with [`ImuChain::recall`].
    pub fn memory(&self) -> Memory {
        Memory {
            state: self.state(),
            preint: self.preint.lock().unwrap().clone(),
        }
    }

    pub fn recall(&self, m: Memory) {
        self.set_state(m.state);
        *self.preint.lock().unwrap() = m.preint;
    }

    fn bias_of(&self, s: &ImuState, k: usize) -> [f64; 6] {
        if self.cfg.bias == BiasMode::Walk {
            s.b[k]
        } else {
            s.b[0]
        }
    }

    /// Integrates again every step whose bias has moved from where it was integrated.
    pub fn refresh(&self, s: &ImuState) {
        let mut pre = self.preint.lock().unwrap();
        for (k, p) in pre.iter_mut().enumerate() {
            let b = self.bias_of(s, k);
            let moved = (0..3).any(|i| (b[i] - p.bias[i]).abs() > 1e-4)
                || (3..6).any(|i| (b[i] - p.bias[i]).abs() > 1e-3);
            if moved {
                *p = preintegrate(
                    &self.data.samples,
                    self.times[k],
                    self.times[k + 1],
                    b,
                    &self.cfg,
                );
            }
        }
    }

    fn walk_sigma(&self, dt: f64) -> [f64; 6] {
        let s = self.cfg.sigma_scale * dt.max(1e-3).sqrt();
        let (g, a) = (self.cfg.gyro_walk * s, self.cfg.acc_walk * s);
        [g, g, g, a, a, a]
    }

    /// The IMU's part of the cost at the poses `x`.
    pub fn cost(&self, x: &[Pose], s: &ImuState) -> f64 {
        let pre = self.preint.lock().unwrap();
        let gw = gravity(s.tilt, self.cfg.g);
        let mut c = 0.0;
        for (k, p) in pre.iter().enumerate() {
            let r = residual(
                p,
                &x[k],
                &x[k + 1],
                s.v[k],
                s.v[k + 1],
                &self.bias_of(s, k),
                gw,
                self.data.lever,
            );
            c += r.iter().map(|v| v * v).sum::<f64>();
            if self.cfg.bias == BiasMode::Walk {
                let sw = self.walk_sigma(p.dt);
                c += (0..6)
                    .map(|i| ((s.b[k + 1][i] - s.b[k][i]) / sw[i]).powi(2))
                    .sum::<f64>();
            }
        }
        c + self.prior_cost(s)
    }

    fn prior_cost(&self, s: &ImuState) -> f64 {
        let [pg, pa] = self.cfg.bias_prior;
        let mut c = (s.tilt[0].powi(2) + s.tilt[1].powi(2)) / self.cfg.tilt_prior.powi(2);
        if !matches!(self.cfg.bias, BiasMode::Fixed(_)) {
            let b = &s.b[0];
            c += (0..3).map(|i| (b[i] / pg).powi(2)).sum::<f64>()
                + (3..6).map(|i| (b[i] / pa).powi(2)).sum::<f64>();
        }
        c
    }

    /// Adds the IMU's terms to the normal equations: `h(i, j, v)` adds `v` at row `i`, column
    /// `j ≤ i`; `g` is the gradient. Keyframe `k`'s unknowns start at `dim × k` (pose 6, then
    /// velocity, then bias with `--imu-bias`); the shared ones at `dim × n` (tilt, then the
    /// constant bias).
    pub fn linearise(
        &self,
        x: &[Pose],
        s: &ImuState,
        h: &mut dyn FnMut(usize, usize, f64),
        g: &mut [f64],
    ) {
        let n = x.len();
        let d = self.dim();
        let base = d * n;
        let walk = self.cfg.bias == BiasMode::Walk;
        let constant = self.cfg.bias == BiasMode::Constant;
        let pre = self.preint.lock().unwrap();
        let lever = self.data.lever;
        let rows = |h: &mut dyn FnMut(usize, usize, f64),
                    idx: &[usize],
                    j: &[[f64; 9]],
                    r: &[f64; 9],
                    g: &mut [f64]| {
            for (a, &ia) in idx.iter().enumerate() {
                g[ia] += (0..9).map(|m| j[a][m] * r[m]).sum::<f64>();
                for (b, &ib) in idx.iter().enumerate() {
                    if ib <= ia {
                        h(ia, ib, (0..9).map(|m| j[a][m] * j[b][m]).sum::<f64>());
                    }
                }
            }
        };
        for (k, p) in pre.iter().enumerate() {
            // The unknowns this factor touches: pose i, velocity i, pose j, velocity j, the
            // bias (keyframe i's or the shared one) and the tilt.
            let mut idx: Vec<usize> = Vec::with_capacity(26);
            idx.extend((0..9).map(|a| d * k + a));
            idx.extend((0..9).map(|a| d * (k + 1) + a));
            let bias_at = if walk {
                Some(d * k + 9)
            } else if constant {
                Some(base + 2)
            } else {
                None
            };
            if let Some(b0) = bias_at {
                idx.extend(b0..b0 + 6);
            }
            idx.extend([base, base + 1]);
            let gw = gravity(s.tilt, self.cfg.g);
            let r0 = residual(
                p,
                &x[k],
                &x[k + 1],
                s.v[k],
                s.v[k + 1],
                &self.bias_of(s, k),
                gw,
                lever,
            );
            // Central differences, each unknown nudged as the solve's step moves it (rotation
            // on the right, shift in the keyframe's own frame).
            let mut jac = vec![[0.0; 9]; idx.len()];
            for (c, col) in jac.iter_mut().enumerate() {
                let eps = 1e-6;
                let eval = |sgn: f64| {
                    let (mut xi, mut xj) = (x[k], x[k + 1]);
                    let (mut vi, mut vj) = (s.v[k], s.v[k + 1]);
                    let mut b = self.bias_of(s, k);
                    let mut tilt = s.tilt;
                    let e = sgn * eps;
                    let nudge = |pose: &mut Pose, a: usize| {
                        if a < 3 {
                            let mut w = [0.0; 3];
                            w[a] = e;
                            pose.r = mul(&pose.r, &exp(w));
                        } else {
                            let mut v = [0.0; 3];
                            v[a - 3] = e;
                            pose.t = add(pose.t, apply(&pose.r, v));
                        }
                    };
                    match c {
                        0..=5 => nudge(&mut xi, c),
                        6..=8 => vi[c - 6] += e,
                        9..=14 => nudge(&mut xj, c - 9),
                        15..=17 => vj[c - 15] += e,
                        _ if bias_at.is_some() && c < 24 => b[c - 18] += e,
                        _ => tilt[c + 2 - idx.len()] += e,
                    }
                    residual(p, &xi, &xj, vi, vj, &b, gravity(tilt, self.cfg.g), lever)
                };
                let (rp, rm) = (eval(1.0), eval(-1.0));
                for m in 0..9 {
                    col[m] = (rp[m] - rm[m]) / (2.0 * eps);
                }
            }
            rows(&mut *h, &idx, &jac, &r0, g);
            if walk {
                let sw = self.walk_sigma(p.dt);
                for i in 0..6 {
                    let (a, b) = (d * k + 9 + i, d * (k + 1) + 9 + i);
                    let w = 1.0 / (sw[i] * sw[i]);
                    let r = s.b[k + 1][i] - s.b[k][i];
                    g[a] -= w * r;
                    g[b] += w * r;
                    h(a, a, w);
                    h(b, b, w);
                    h(b, a, -w);
                }
            }
        }
        // The loose priors.
        let wt = 1.0 / self.cfg.tilt_prior.powi(2);
        for i in 0..2 {
            g[base + i] += wt * s.tilt[i];
            h(base + i, base + i, wt);
        }
        let b0 = if walk {
            Some(9)
        } else if constant {
            Some(base + 2)
        } else {
            None
        };
        if let Some(b0) = b0 {
            let [pg, pa] = self.cfg.bias_prior;
            for i in 0..6 {
                let w = 1.0 / if i < 3 { pg * pg } else { pa * pa };
                g[b0 + i] += w * s.b[0][i];
                h(b0 + i, b0 + i, w);
            }
        }
    }

    /// The state after the solve's step `delta` (the state moves by −delta, as the poses do).
    pub fn step(&self, s: &ImuState, delta: &[f64], n: usize) -> ImuState {
        let d = self.dim();
        let base = d * n;
        let mut o = s.clone();
        for k in 0..n {
            for a in 0..3 {
                o.v[k][a] -= delta[d * k + 6 + a];
            }
            if self.cfg.bias == BiasMode::Walk {
                for a in 0..6 {
                    o.b[k][a] -= delta[d * k + 9 + a];
                }
            }
        }
        o.tilt[0] -= delta[base];
        o.tilt[1] -= delta[base + 1];
        if self.cfg.bias == BiasMode::Constant {
            for a in 0..6 {
                o.b[0][a] -= delta[base + 2 + a];
            }
        }
        o
    }

    /// Each step's misfit at the poses `x` and the stored state.
    pub fn misfits(&self, x: &[Pose]) -> Vec<Misfit> {
        let s = self.state();
        self.refresh(&s);
        let pre = self.preint.lock().unwrap();
        let gw = gravity(s.tilt, self.cfg.g);
        pre.iter()
            .enumerate()
            .map(|(k, p)| {
                let w = residual(
                    p,
                    &x[k],
                    &x[k + 1],
                    s.v[k],
                    s.v[k + 1],
                    &self.bias_of(&s, k),
                    gw,
                    self.data.lever,
                );
                // Unwhitened: L w.
                let mut r = [0.0; 9];
                for i in 0..9 {
                    r[i] = (0..=i).map(|m| p.chol[i][m] * w[m]).sum();
                }
                let n3 = |o: usize| (r[o].powi(2) + r[o + 1].powi(2) + r[o + 2].powi(2)).sqrt();
                (n3(0), n3(3), n3(6), w.iter().map(|v| v * v).sum())
            })
            .collect()
    }

    /// Fits the velocities, the bias and the gravity direction to the poses `x`, holding them:
    /// where the solve starts. Returns the misfits after.
    pub fn prefit(&'static self, x: &[Pose], iterations: usize) -> Vec<Misfit> {
        self.frozen.store(true, Ordering::Relaxed);
        let cfg = GraphConfig {
            imu: Some(self),
            iterations,
            ..GraphConfig::default()
        };
        // Held twice: the bias moves far from zero on the first, and the steps are integrated
        // again at the new bias on the second.
        let _ = graph::solve_with(x, x, &[], &[], &[], &cfg);
        let _ = graph::solve_with(x, x, &[], &[], &[], &cfg);
        self.frozen.store(false, Ordering::Relaxed);
        self.misfits(x)
    }
}

/// Gravity as measured at each keyframe (`--gravity-imu`): the tilt factor that takes the place
/// of the hold to the odometry's tilt ([`crate::graph::GraphConfig::up`]).
///
/// Each keyframe's measured up is the mean specific force over a window about it, every sample
/// carried into the keyframe's frame by the gyro, less the motion's mean acceleration over the
/// window (the change of the IMU origin's velocity along the path, lever arm included, turned
/// into the keyframe's frame by the start path). What the path predicts there is its rotation's
/// view of the world's up, `Rₖᵀ e_z`, which a turn about the vertical leaves alone. The
/// residual is that prediction less `Exp(o) mₖ`, `o` a fixed turn of the IMU against the poses'
/// frame about the two axes across the mean measured up (an accelerometer offset or a mount
/// error look the same); `o` is solved with the path, held to `prior` by `prior_sigma`.
#[derive(Clone, Debug)]
pub struct UpTargets {
    /// Each keyframe's measured up (unit, the poses' frame); None where the IMU does not cover
    /// enough of its window.
    pub m: Vec<Option<V3>>,
    /// Each keyframe's world direction the measurement is compared with (unit; e_z from
    /// [`up_targets`]).
    pub world: Vec<V3>,
    /// The two axes of the offset (unit, the poses' frame, across the mean measured up).
    pub axes: [V3; 2],
    /// One keyframe's sigma (rad, on the unit vectors: about the angle).
    pub sigma: f64,
    /// The offset about `axes` that the solve starts from and is held to (rad).
    pub prior: [f64; 2],
    /// The offset's sigma about `prior` (rad); 0: held at `prior`, not solved.
    pub prior_sigma: f64,
}

impl UpTargets {
    pub fn len(&self) -> usize {
        self.m.len()
    }

    pub fn is_empty(&self) -> bool {
        self.m.is_empty()
    }

    /// The offset's unknowns in the solve: 2, or 0 when it is held.
    pub fn unknowns(&self) -> usize {
        if self.prior_sigma > 0.0 { 2 } else { 0 }
    }

    /// The turn the offset `o` makes (about `axes`).
    pub fn turn(&self, o: [f64; 2]) -> M3 {
        exp(add(scale(self.axes[0], o[0]), scale(self.axes[1], o[1])))
    }

    /// Keyframe `k`'s residual at rotation `r` and offset `o`: the prediction `rᵀ world`, the
    /// measurement turned by the offset, and their difference. None without a measurement.
    pub fn residual(&self, k: usize, r: &M3, o: [f64; 2]) -> Option<(V3, V3, V3)> {
        let m = self.m[k]?;
        let u = apply(&transpose(r), self.world[k]);
        let mo = apply(&self.turn(o), m);
        Some((sub(u, mo), u, mo))
    }

    /// The angle (rad) between keyframe `k`'s prediction at `r` and its measurement at `o`.
    pub fn angle(&self, k: usize, r: &M3, o: [f64; 2]) -> Option<f64> {
        let (_, u, mo) = self.residual(k, r, o)?;
        Some(crate::math::norm(crate::math::cross(u, mo)).atan2(crate::math::dot(u, mo)))
    }
}

/// Each keyframe's measured up for [`UpTargets`]: the samples within `window` s about each of
/// `times`, each carried into the keyframe's frame by the gyro from the keyframe's time, their
/// mean specific force less ā (the change of the IMU origin's velocity on `frames` across the
/// samples' span over that span, turned into the keyframe's frame by the frame at its time),
/// made a unit vector; and the world's up (e_z) it is compared with. A keyframe whose window
/// holds fewer than 10 samples has no measurement. The offset's axes are across the mean of the
/// measurements.
pub fn up_targets(
    data: &ImuData,
    times: &[f64],
    frames: &[(f64, Pose)],
    window: f64,
    g: f64,
) -> (Vec<Option<V3>>, Vec<V3>, [V3; 2]) {
    let s = &data.samples;
    let lever = data.lever;
    // The IMU origin's velocity at `t` on the frames' path (central differences).
    let vel = |t: f64| -> V3 {
        let i = frames.partition_point(|f| f.0 < t);
        let (a, b) = (i.saturating_sub(1), i.min(frames.len() - 1));
        let (a, b) = if b > a {
            (a, b)
        } else {
            (a.saturating_sub(1), (b + 1).min(frames.len() - 1))
        };
        if b <= a {
            return [0.0; 3];
        }
        let pa = add(frames[a].1.t, apply(&frames[a].1.r, lever));
        let pb = add(frames[b].1.t, apply(&frames[b].1.r, lever));
        scale(sub(pb, pa), 1.0 / (frames[b].0 - frames[a].0))
    };
    let (f0, f1) = (
        frames.first().map_or(f64::NAN, |f| f.0),
        frames.last().map_or(f64::NAN, |f| f.0),
    );
    let mut m = Vec::with_capacity(times.len());
    let mut world = Vec::with_capacity(times.len());
    for &tk in times {
        let (t0, t1) = ((tk - 0.5 * window).max(f0), (tk + 0.5 * window).min(f1));
        let i0 = s.partition_point(|x| x.t < t0);
        let i1 = s.partition_point(|x| x.t <= t1);
        if i1 < i0 + 10 {
            m.push(None);
            world.push([0.0, 0.0, 1.0]);
            continue;
        }
        let ic = s.partition_point(|x| x.t < tk).clamp(i0, i1);
        let mut sum = [0.0; 3];
        // Forward from the keyframe: the body at t in the keyframe's frame, ΔR(t + dt) =
        // ΔR(t) Exp(ω dt).
        let (mut r, mut tp) = (I3, tk);
        for x in &s[ic..i1] {
            let w = at(s, 0.5 * (tp + x.t)).w;
            r = mul(&r, &exp(scale(w, x.t - tp)));
            sum = add(sum, apply(&r, x.a));
            tp = x.t;
        }
        // Backward: ΔR(t − dt) = ΔR(t) Exp(−ω dt).
        let (mut r, mut tp) = (I3, tk);
        for x in s[i0..ic].iter().rev() {
            let w = at(s, 0.5 * (tp + x.t)).w;
            r = mul(&r, &exp(scale(w, x.t - tp)));
            sum = add(sum, apply(&r, x.a));
            tp = x.t;
        }
        let mean = scale(sum, 1.0 / (i1 - i0) as f64);
        let (ta, tb) = (s[i0].t, s[i1 - 1].t);
        let acc = if tb > ta {
            scale(sub(vel(tb), vel(ta)), 1.0 / (tb - ta))
        } else {
            [0.0; 3]
        };
        // The motion taken out of the measurement, in the keyframe's frame as the frames' path
        // has it there: its tilt error turns ā by a few degrees, which is a few hundredths of a
        // degree of up. In the prediction instead, ā would tie the keyframe's heading to the
        // path's world (flight-1 without loops: the path turned 3.7° and the pad 4.8 m off).
        let fi = frames.partition_point(|f| f.0 < tk).min(frames.len() - 1);
        let f = sub(mean, apply(&transpose(&frames[fi].1.r), acc));
        let n = crate::math::norm(f);
        m.push((n > 0.0 && g > 0.0).then(|| scale(f, 1.0 / n)));
        world.push([0.0, 0.0, 1.0]);
    }
    let mean = m.iter().flatten().fold([0.0; 3], |a, v| add(a, *v));
    let n = crate::math::norm(mean);
    let up = if n > 0.0 {
        scale(mean, 1.0 / n)
    } else {
        [0.0, 0.0, 1.0]
    };
    // The first axis across `up` along whichever of the frame's axes is least along it.
    let e = (0..3)
        .min_by(|&a, &b| up[a].abs().total_cmp(&up[b].abs()))
        .unwrap();
    let mut ax = [0.0; 3];
    ax[e] = 1.0;
    let a0 = sub(ax, scale(up, crate::math::dot(ax, up)));
    let a0 = scale(a0, 1.0 / crate::math::norm(a0));
    let a1 = crate::math::cross(up, a0);
    (m, world, [a0, a1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sensor on a smooth tumbling path with its IMU sampled exactly at 200 Hz, with a bias.
    struct Run {
        samples: Vec<Sample>,
        poses: Vec<(f64, Pose)>,
        vel: Vec<V3>,
    }

    fn pva(t: f64) -> (V3, V3, V3, M3, V3) {
        let p = [
            2.0 * (0.3 * t).sin() + 0.5 * t,
            1.5 * (0.2 * t).cos(),
            0.3 * (0.5 * t).sin(),
        ];
        let v = [
            0.6 * (0.3 * t).cos() + 0.5,
            -0.3 * (0.2 * t).sin(),
            0.15 * (0.5 * t).cos(),
        ];
        let a = [
            -0.18 * (0.3 * t).sin(),
            -0.06 * (0.2 * t).cos(),
            -0.075 * (0.5 * t).sin(),
        ];
        // Rotation exp(phi(t)) with a known body rate by differencing.
        let phi = |t: f64| [0.2 * (0.7 * t).sin(), 0.1 * (0.4 * t).cos(), 0.5 * t];
        let r = exp(phi(t));
        let h = 1e-5;
        let w = scale(
            log(&mul(&transpose(&exp(phi(t - h))), &exp(phi(t + h)))),
            0.5 / h,
        );
        (p, v, a, r, w)
    }

    fn run(bias: [f64; 6], g: V3) -> Run {
        let mut samples = Vec::new();
        for k in 0..=4000 {
            let t = k as f64 * 0.005;
            let (_, _, a, r, w) = pva(t);
            let f = apply(&transpose(&r), sub(a, g));
            samples.push(Sample {
                t,
                w: add(w, [bias[0], bias[1], bias[2]]),
                a: add(f, [bias[3], bias[4], bias[5]]),
            });
        }
        let mut poses = Vec::new();
        let mut vel = Vec::new();
        let mut t = 0.5;
        while t < 19.5 {
            let (p, v, _, r, _) = pva(t);
            poses.push((t, Pose { r, t: p }));
            vel.push(v);
            t += 1.3;
        }
        Run {
            samples,
            poses,
            vel,
        }
    }

    /// Preintegrated at the true bias, a step agrees with the true path to well under a
    /// millimetre, and the first-order bias correction matches integrating again.
    #[test]
    fn preintegration_matches_the_path() {
        let bias = [0.01, -0.02, 0.005, 0.05, -0.03, 0.02];
        let gw = [0.0, 0.0, -9.81];
        let r = run(bias, gw);
        let cfg = ImuConfig::default();
        for w in r.poses.windows(2).zip(r.vel.windows(2)) {
            let ((a, b), (va, vb)) = ((&w.0[0], &w.0[1]), (w.1[0], w.1[1]));
            let p = preintegrate(&r.samples, a.0, b.0, bias, &cfg);
            let res = residual(&p, &a.1, &b.1, va, vb, &bias, gw, [0.0; 3]);
            let mut raw = [0.0; 9];
            for i in 0..9 {
                raw[i] = (0..=i).map(|m| p.chol[i][m] * res[m]).sum();
            }
            assert!(raw[0..3].iter().all(|v| v.abs() < 1e-5), "rot {raw:?}");
            assert!(raw[3..6].iter().all(|v| v.abs() < 2e-4), "vel {raw:?}");
            assert!(raw[6..9].iter().all(|v| v.abs() < 2e-4), "pos {raw:?}");
            // Integrated at zero bias, then corrected to first order.
            let p0 = preintegrate(&r.samples, a.0, b.0, [0.0; 6], &cfg);
            let res0 = residual(&p0, &a.1, &b.1, va, vb, &bias, gw, [0.0; 3]);
            let mut raw0 = [0.0; 9];
            for i in 0..9 {
                raw0[i] = (0..=i).map(|m| p0.chol[i][m] * res0[m]).sum();
            }
            assert!(raw0[0..3].iter().all(|v| v.abs() < 1e-4), "rot {raw0:?}");
            assert!(
                raw0[3..9].iter().all(|v| v.abs() < 5e-3),
                "vel/pos {raw0:?}"
            );
        }
    }

    /// With the poses held, the fit finds the bias and a tilted gravity from the samples.
    #[test]
    fn prefit_finds_bias_and_gravity() {
        let bias = [0.01, -0.02, 0.005, 0.05, -0.03, 0.02];
        let tilt = [0.011, -0.007];
        let gw = gravity(tilt, 9.81);
        let r = run(bias, gw);
        let data = ImuData {
            samples: r.samples.clone(),
            lever: [0.0; 3],
            acc_unit: 1.0,
        };
        let times: Vec<f64> = r.poses.iter().map(|p| p.0).collect();
        let x: Vec<Pose> = r.poses.iter().map(|p| p.1).collect();
        let chain: &'static ImuChain = Box::leak(Box::new(ImuChain::new(
            ImuConfig::default(),
            data,
            times,
            &r.poses,
        )));
        chain.prefit(&x, 30);
        let s = chain.state();
        for i in 0..6 {
            assert!((s.b[0][i] - bias[i]).abs() < 2e-3, "{:?}", s.b[0]);
        }
        assert!((s.tilt[0] - tilt[0]).abs() < 2e-3 && (s.tilt[1] - tilt[1]).abs() < 2e-3);
        for (v, t) in s.v.iter().zip(&r.vel) {
            assert!(crate::math::norm(sub(*v, *t)) < 0.01, "{v:?} {t:?}");
        }
    }

    /// With a bias state at every keyframe (`--imu-bias`), the fit finds the same constant bias at
    /// both ends of the run.
    #[test]
    fn walking_bias_finds_a_constant_bias() {
        let bias = [0.01, -0.02, 0.005, 0.05, -0.03, 0.02];
        let gw = [0.0, 0.0, -9.81];
        let r = run(bias, gw);
        let data = ImuData {
            samples: r.samples.clone(),
            lever: [0.0; 3],
            acc_unit: 1.0,
        };
        let times: Vec<f64> = r.poses.iter().map(|p| p.0).collect();
        let x: Vec<Pose> = r.poses.iter().map(|p| p.1).collect();
        let cfg = ImuConfig {
            bias: BiasMode::Walk,
            ..ImuConfig::default()
        };
        let chain: &'static ImuChain =
            Box::leak(Box::new(ImuChain::new(cfg, data, times, &r.poses)));
        assert_eq!(chain.dim(), 15);
        chain.prefit(&x, 30);
        let s = chain.state();
        for b in [&s.b[0], s.b.last().unwrap()] {
            for i in 0..6 {
                assert!((b[i] - bias[i]).abs() < 3e-3, "{b:?}");
            }
        }
    }

    /// A path whose heading is turned a little more at every keyframe (the sim's injected drift)
    /// is pulled back by the IMU factors when the bias is known, and the odometry's own steps
    /// alone leave it.
    #[test]
    fn imu_factors_pull_heading_drift() {
        let bias = [0.01, -0.02, 0.005, 0.05, -0.03, 0.02];
        let gw = [0.0, 0.0, -9.81];
        let r = run(bias, gw);
        let truth: Vec<Pose> = r.poses.iter().map(|p| p.1).collect();
        // Heading drift about the world's vertical, growing with the keyframe.
        let mut odo = vec![truth[0]];
        for k in 1..truth.len() {
            let step = truth[k - 1].inv().mul(&truth[k]);
            let mut next = odo[k - 1].mul(&step);
            let turn = exp([0.0, 0.0, 0.004]);
            next.r = mul(&turn, &next.r);
            next.t = add(odo[k - 1].t, apply(&turn, sub(next.t, odo[k - 1].t)));
            odo.push(next);
        }
        let frames: Vec<(f64, Pose)> = r.poses.iter().zip(&odo).map(|(a, p)| (a.0, *p)).collect();
        let data = ImuData {
            samples: r.samples.clone(),
            lever: [0.0; 3],
            acc_unit: 1.0,
        };
        let times: Vec<f64> = r.poses.iter().map(|p| p.0).collect();
        let cfg = ImuConfig {
            bias: BiasMode::Fixed(bias),
            ..ImuConfig::default()
        };
        let chain: &'static ImuChain =
            Box::leak(Box::new(ImuChain::new(cfg, data, times, &frames)));
        chain.prefit(&odo, 30);
        let gcfg = GraphConfig::default();
        let edges = graph::odometry_edges(&odo, &gcfg);
        let plain = graph::solve(&odo, &edges, &gcfg);
        let with = graph::solve(
            &odo,
            &edges,
            &GraphConfig {
                imu: Some(chain),
                ..gcfg
            },
        );
        let heading = |x: &[Pose]| {
            let n = x.len() - 1;
            let d = mul(&x[n].r, &transpose(&truth[n].r));
            d[1][0].atan2(d[0][0]).abs()
        };
        assert!(heading(&plain) > 0.04, "{}", heading(&plain));
        assert!(heading(&with) < 0.01, "{}", heading(&with));
    }

    /// A solve that is undone ([`crate::graph::traces`]) leaves no mark on the chain, nor on what is
    /// told of the last solve.
    #[test]
    fn a_solve_undone_leaves_no_mark() {
        let r = run([0.01, -0.02, 0.005, 0.05, -0.03, 0.02], [0.0, 0.0, -9.81]);
        let data = ImuData {
            samples: r.samples.clone(),
            lever: [0.0; 3],
            acc_unit: 1.0,
        };
        let times: Vec<f64> = r.poses.iter().map(|p| p.0).collect();
        let x: Vec<Pose> = r.poses.iter().map(|p| p.1).collect();
        let chain: &'static ImuChain = Box::leak(Box::new(ImuChain::new(
            ImuConfig::default(),
            data,
            times,
            &r.poses,
        )));
        let cfg = GraphConfig {
            imu: Some(chain),
            scale: Some(crate::graph::ScaleConfig::default()),
            ..GraphConfig::default()
        };
        let edges = crate::graph::odometry_edges(&x, &cfg);
        let seen = || {
            let (state, preint) = (chain.state(), chain.preint.lock().unwrap().clone());
            format!("{state:?} {preint:?} {:?}", crate::graph::last_scale())
        };
        let before = seen();
        let traces = crate::graph::traces(&cfg);
        crate::graph::solve_with(&x, &x, &edges, &[], &[], &cfg);
        assert_ne!(seen(), before, "the solve found no bias, or no scale");
        traces.put_back();
        assert_eq!(seen(), before);
    }
}
