//! Not FAST-LIO: a hold on the level, from the motion sensor.
//!
//! FAST-LIO takes its attitude from the scans: the gyro only carries it from one scan to the
//! next, and a steady turn that the scan match asks for is booked as a gyro bias. Where the scan
//! match is itself a little wrong in a steady way, the path's level leans further with every
//! metre. This module gives the filter a second opinion on which way is up, one that does not
//! come from the scans:
//!
//! * **Up is carried by the gyro.** The gyro's bias is taken once, from a stretch at the start in
//!   which the sensor is seen to stand still ([`LevelHold::stand`] seconds; a stretch in which the
//!   gyro or the accelerometer moves is thrown away and looked for again).
//! * **It is drawn to the accelerometer** with a time constant of [`LevelHold::tau`] seconds, one
//!   scan at a time. The accelerometer reads "up" only while the sensor's speed is steady, so
//!   with [`LevelHold::aid`] the change of the filter's own speed over the scan is taken off the
//!   reading first: a steady push, a braking and a banked turn then read as what they are.
//! * **A guard.** A scan's reading is used only if its length is within [`LevelHold::band`] of
//!   the standing length and the mean turning rate over the scan is at most
//!   [`LevelHold::rate`]. A reading that fails is left out, and up goes on by the gyro alone.
//! * **It is given to every scan update** as a measurement of the level, to
//!   [`LevelHold::sigma`] radians, in one of two ways ([`Give`]).
//!
//! The hold says nothing about heading: its two rows have no part about the up axis.
//!
//! Off ([`crate::lio::LioConfig::level`] is `None`, the default), nothing here runs.

use crate::imu_init::{G_M_S2, ImuMeasurement};
use crate::mat::{Mat, Vec3};
use crate::so3;
use crate::state::State;

/// The longest step between two motion samples that is integrated as one step (s). A longer
/// silence is stepped over as this much, and the scan it falls in gives no accelerometer reading.
const MAX_GAP: f64 = 0.05;

/// How the hold is given to the scan update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Give {
    /// Two rows beside the scan's rows, all solved together. The scan's rows still speak about
    /// the level, so a turn they ask for and the hold forbids is fitted by what is left free:
    /// heading and place.
    Joint,
    /// The scan's rows are first freed from the level ([`Freed`]): the level is taken out of
    /// them as an unknown of its own, so they say what they say about heading and place whatever
    /// the level is. The hold's two rows alone say what the level is.
    Apart,
}

/// The hold's settings. [`LevelHold::default`] is what a run with the hold "on" gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelHold {
    /// How firmly the level is given to each scan update: one standard deviation, radians.
    pub sigma: f64,
    /// Seconds over which up is drawn to the accelerometer.
    pub tau: f64,
    /// Seconds of standing still from which the gyro's bias and the first up are taken.
    pub stand: f64,
    /// Standing still: every gyro axis reads within this of nothing (rad/s). A steady turn is
    /// not a bias: a gyro whose bias is larger than this needs a larger value here.
    pub still_rate: f64,
    /// Standing still: every accelerometer axis stays within this share of the reading's
    /// length (so neither its length nor its direction moves).
    pub still_acc: f64,
    /// Take the change of the filter's speed over each scan off the accelerometer's reading.
    pub aid: bool,
    /// Guard: a scan's reading is used only if its length is within this share of the standing
    /// length. Infinity: no guard.
    pub band: f64,
    /// Guard: a scan's reading is used only if the mean turning rate over the scan is at most
    /// this (rad/s). Infinity: no guard.
    pub rate: f64,
    pub give: Give,
}

impl Default for LevelHold {
    fn default() -> Self {
        Self {
            sigma: 0.0003,
            tau: 20.0,
            stand: 2.0,
            still_rate: 0.02,
            still_acc: 0.02,
            aid: true,
            band: 0.05,
            rate: 2.0,
            give: Give::Apart,
        }
    }
}

impl LevelHold {
    /// Whether every value is one the hold can run with.
    pub fn valid(&self) -> bool {
        self.sigma > 0.0
            && self.sigma.is_finite()
            && self.tau > 0.0
            && self.tau.is_finite()
            && self.stand > 0.0
            && self.stand.is_finite()
            && self.still_rate > 0.0
            && self.still_acc > 0.0
            && self.band > 0.0
            && self.rate > 0.0
    }
}

/// What the hold did in a run, for the run's report.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LevelReport {
    /// The standing stretch the hold started from: its first and last sample's time.
    pub stand: Option<(f64, f64)>,
    /// Standing stretches thrown away because something moved.
    pub restarts: usize,
    /// The gyro's bias taken from the standing stretch (rad/s).
    pub bias: Vec3,
    /// Scan updates that were given the hold.
    pub frames: usize,
    /// Scans whose accelerometer reading was judged by the guard, and how many passed.
    pub judged: usize,
    pub accepted: usize,
    /// The angle between the hold's up, as the filter's attitude placed it, and the filter's own
    /// up (against its gravity) when the hold began (rad). The hold then holds the second.
    pub against_gravity: f64,
}

/// The scan's rows that are to say nothing about the level, and the two directions (in the
/// columns of a row) that are the level: see [`Give::Apart`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Freed {
    /// The first this many rows are the scan's.
    pub rows: usize,
    /// A tilt about each of the world's two level axes, as a direction in a row's 12 columns.
    pub dirs: [[f64; 12]; 2],
}

impl Freed {
    /// `HᵀH` and `Hᵀh` of all rows, with the first [`Freed::rows`] rows' part made blind to the
    /// two level directions: with `A` and `b` those rows' sums and `W` the two directions,
    /// `A − A·W·(Wᵀ·A·W)⁻¹·Wᵀ·A` and `b − A·W·(Wᵀ·A·W)⁻¹·Wᵀ·b`. That is what is left of the scan's
    /// say once a tilt of the scan is solved for as an unknown of its own: nothing along `W`,
    /// and about heading and place what the scan says whatever its tilt. The rows after them
    /// (the hold's) are added as they are.
    pub fn information(&self, h_x: &[[f64; 12]], h: &[f64]) -> (Mat<12, 12>, Mat<12, 1>) {
        let n = self.rows.min(h_x.len());
        let (mut a, mut b) = sums(&h_x[..n], &h[..n]);
        // q_k = A·W_k, c = Wᵀ·A·W, d = Wᵀ·b.
        let q: [Mat<12, 1>; 2] = [0, 1].map(|k| {
            Mat::<12, 1>::from_fn(|i, _| (0..12).map(|j| a[(i, j)] * self.dirs[k][j]).sum())
        });
        let dot = |u: &[f64; 12], v: &Mat<12, 1>| (0..12).map(|j| u[j] * v[j]).sum::<f64>();
        let c = [
            [dot(&self.dirs[0], &q[0]), dot(&self.dirs[0], &q[1])],
            [dot(&self.dirs[1], &q[0]), dot(&self.dirs[1], &q[1])],
        ];
        let d = [dot(&self.dirs[0], &b), dot(&self.dirs[1], &b)];
        let inv = pseudo_inverse(&c);
        for i in 0..12 {
            for j in 0..12 {
                let mut s = 0.0;
                for k in 0..2 {
                    for l in 0..2 {
                        s += q[k][i] * inv[k][l] * q[l][j];
                    }
                }
                a[(i, j)] -= s;
            }
            let mut s = 0.0;
            for k in 0..2 {
                for l in 0..2 {
                    s += q[k][i] * inv[k][l] * d[l];
                }
            }
            b[i] -= s;
        }
        let (a2, b2) = sums(&h_x[n..], &h[n..]);
        (a + a2, b + b2)
    }
}

fn sums(h_x: &[[f64; 12]], h: &[f64]) -> (Mat<12, 12>, Mat<12, 1>) {
    let mut a = Mat::<12, 12>::zeros();
    let mut b = Mat::<12, 1>::zeros();
    for (row, &hk) in h_x.iter().zip(h) {
        for i in 0..12 {
            for j in 0..12 {
                a[(i, j)] += row[i] * row[j];
            }
            b[i] += row[i] * hk;
        }
    }
    (a, b)
}

/// The inverse of a symmetric 2×2 matrix that is not negative, on the directions it sees: a
/// direction whose weight is under a billionth of the larger one's is left alone (a scan with
/// nothing to say about one level axis has nothing to be freed from there).
fn pseudo_inverse(c: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let (p, q, r) = (c[0][0], 0.5 * (c[0][1] + c[1][0]), c[1][1]);
    let mean = 0.5 * (p + r);
    let half = (0.25 * (p - r) * (p - r) + q * q).sqrt();
    let (l1, l2) = (mean + half, mean - half);
    if l1.is_nan() || l1 <= 0.0 {
        return [[0.0; 2]; 2];
    }
    // The unit eigenvector of l1; l2's is across it.
    let (mut x, mut y) = if q.abs() > 0.0 {
        (q, l1 - p)
    } else if p >= r {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let len = (x * x + y * y).sqrt();
    x /= len;
    y /= len;
    let (i1, i2) = (1.0 / l1, if l2 > 1e-9 * l1 { 1.0 / l2 } else { 0.0 });
    [
        [i1 * x * x + i2 * y * y, (i1 - i2) * x * y],
        [(i1 - i2) * x * y, i1 * y * y + i2 * x * x],
    ]
}

/// A sample whose gyro reads nothing, to within what counts as standing.
fn quiet(m: &ImuMeasurement, cfg: &LevelHold) -> bool {
    (0..3).all(|i| m.gyro[i].abs() <= cfg.still_rate)
}

/// A stretch of samples that may be the standing start.
#[derive(Clone, Debug)]
struct Stand {
    t0: f64,
    t1: f64,
    n: f64,
    gyro_sum: Vec3,
    acc_sum: Vec3,
    acc_min: Vec3,
    acc_max: Vec3,
}

impl Stand {
    fn begin(m: &ImuMeasurement) -> Self {
        Self {
            t0: m.t,
            t1: m.t,
            n: 1.0,
            gyro_sum: m.gyro,
            acc_sum: m.acc,
            acc_min: m.acc,
            acc_max: m.acc,
        }
    }

    /// Adds the sample if the stretch is still a standing one with it.
    fn take(&mut self, m: &ImuMeasurement, cfg: &LevelHold) -> bool {
        let reach = 2.0 * cfg.still_acc * m.acc.norm();
        let mut still = m.t >= self.t1 && quiet(m, cfg);
        let (mut lo, mut hi) = (self.acc_min, self.acc_max);
        for i in 0..3 {
            lo[i] = lo[i].min(m.acc[i]);
            hi[i] = hi[i].max(m.acc[i]);
            still &= hi[i] - lo[i] <= reach;
        }
        if !still {
            return false;
        }
        (self.acc_min, self.acc_max) = (lo, hi);
        self.gyro_sum += m.gyro;
        self.acc_sum += m.acc;
        self.n += 1.0;
        self.t1 = m.t;
        true
    }
}

/// A scan's worth of accelerometer, summed in the sensor's frame at the scan's end, waiting for
/// the filter's speed at that end.
#[derive(Clone, Copy, Debug)]
struct Interval {
    sum: Vec3,
    span: f64,
    turned: f64,
    v_start: Vec3,
}

#[derive(Clone, Debug)]
struct Running {
    bias: Vec3,
    /// The accelerometer's standing length, in its own units.
    g0: f64,
    /// Up in the motion sensor's frame at `t`.
    up: Vec3,
    t: f64,
    last: ImuMeasurement,
    /// The world's up: against the filter's gravity when the hold began.
    up_world: Option<Vec3>,
    /// The scan being gathered: ∫ reading dt in the sensor's frame at `t`, its seconds, the angle
    /// turned through, whether a silence fell in it, and the filter's speed at its start.
    sum: Vec3,
    span: f64,
    turned: f64,
    broken: bool,
    v_start: Option<Vec3>,
    waiting: Option<Interval>,
}

impl Running {
    /// Carries up, and the scan's sum, through `dt` seconds of turning at `w` with reading `f`.
    fn advance(&mut self, w: &Vec3, f: &Vec3, dt: f64) {
        // A vector fixed in the world, seen from a frame that turns by Exp(w·dt), turns back.
        let back = so3::exp(w, dt).conjugate();
        self.up = back.rotate(&self.up);
        self.sum = back.rotate(&self.sum) + *f * dt;
        self.span += dt;
        self.turned += w.norm() * dt;
    }

    fn sample(&mut self, m: &ImuMeasurement) {
        let dt = m.t - self.t;
        if dt > 0.0 {
            if dt > MAX_GAP {
                self.broken = true;
            }
            let w = (self.last.gyro + m.gyro) * 0.5 - self.bias;
            let f = (self.last.acc + m.acc) * 0.5;
            self.advance(&w, &f, dt.min(MAX_GAP));
            self.t = m.t;
        }
        self.last = *m;
    }

    /// The last reading held to the scan's end, as the filter's own prediction does.
    fn hold_to_end(&mut self, t_end: f64) {
        let dt = t_end - self.t;
        if dt > 0.0 {
            if dt > MAX_GAP {
                self.broken = true;
            }
            let (w, f) = (self.last.gyro - self.bias, self.last.acc);
            self.advance(&w, &f, dt.min(MAX_GAP));
            self.t = t_end;
        }
    }
}

/// The hold at work: the standing start, then up carried from scan to scan.
#[derive(Clone, Debug)]
pub struct Reference {
    cfg: LevelHold,
    stand: Option<Stand>,
    run: Option<Running>,
    report: LevelReport,
}

impl Reference {
    pub fn new(cfg: LevelHold) -> Self {
        Self {
            cfg,
            stand: None,
            run: None,
            report: LevelReport::default(),
        }
    }

    pub fn report(&self) -> LevelReport {
        self.report
    }

    /// Up in the motion sensor's frame at the last scan's end, and the world's up, once the hold
    /// has begun.
    pub fn up(&self) -> Option<(Vec3, Vec3)> {
        let r = self.run.as_ref()?;
        Some((r.up, r.up_world?))
    }

    /// One scan's motion samples, before its update. `before` is the filter's state at the last
    /// scan's end (corrected), `after` its state carried to this scan's end `t_end`; while the
    /// filter is not yet initialised (`initialised` false) neither is used.
    pub fn feed(
        &mut self,
        imu: &[ImuMeasurement],
        t_end: f64,
        before: &State,
        after: &State,
        initialised: bool,
    ) {
        if let Some(r) = self.run.as_mut() {
            // The scan that ended at the last update: its reading, now that the filter's speed
            // at its end is known. `up` and the sum are both in the sensor's frame at that end.
            if let Some(w) = r.waiting.take() {
                let mut reading = w.sum / (r.g0 * w.span);
                if self.cfg.aid {
                    let dv = before.vel - w.v_start;
                    reading -= before.rot.conjugate().rotate(&dv) / (G_M_S2 * w.span);
                }
                self.report.judged += 1;
                let near_g = (reading.norm() - 1.0).abs() <= self.cfg.band;
                let quiet = w.turned / w.span <= self.cfg.rate;
                if near_g && quiet {
                    self.report.accepted += 1;
                    let share = (w.span / self.cfg.tau).min(1.0);
                    r.up = (r.up + (reading - r.up) * share).normalized();
                }
            }
            r.v_start = initialised.then_some(before.vel);
        }
        for m in imu {
            match self.run.as_mut() {
                Some(r) => r.sample(m),
                None => self.standing(m),
            }
        }
        let Some(r) = self.run.as_mut() else { return };
        r.hold_to_end(t_end);
        if let Some(v_start) = r.v_start
            && !r.broken
            && r.span > 0.0
        {
            r.waiting = Some(Interval {
                sum: r.sum,
                span: r.span,
                turned: r.turned,
                v_start,
            });
        }
        (r.sum, r.span, r.turned, r.broken) = (Vec3::zeros(), 0.0, 0.0, false);
        if initialised && r.up_world.is_none() {
            // The world's up is the filter's own (against its gravity), not where its attitude of
            // this one moment puts the hold's up: that attitude carries the scan match's error of
            // the moment, which would stay in the hold for the whole run as a fixed lean.
            let up = after.rot.rotate(&r.up);
            let own = (after.grav.vec * -1.0).normalized();
            self.report.against_gravity = up.cross(&own).norm().atan2(up.dot(&own));
            r.up_world = Some(own);
        }
        if r.up_world.is_some() {
            self.report.frames += 1;
        }
    }

    /// A sample before the hold has begun: looks for the standing stretch.
    fn standing(&mut self, m: &ImuMeasurement) {
        let taken = self.stand.as_mut().is_some_and(|s| s.take(m, &self.cfg));
        if !taken {
            if self.stand.is_some() {
                self.report.restarts += 1;
            }
            // The stretch begins again at this sample, if this sample itself is a quiet one.
            self.stand = quiet(m, &self.cfg).then(|| Stand::begin(m));
        }
        let Some(s) = self.stand.as_ref() else { return };
        if s.t1 - s.t0 < self.cfg.stand {
            return;
        }
        let bias = s.gyro_sum / s.n;
        self.report.stand = Some((s.t0, s.t1));
        self.report.bias = bias;
        self.run = Some(Running {
            bias,
            g0: s.acc_sum.norm() / s.n,
            up: s.acc_sum.normalized(),
            t: m.t,
            last: *m,
            up_world: None,
            sum: Vec3::zeros(),
            span: 0.0,
            turned: 0.0,
            broken: false,
            v_start: None,
            waiting: None,
        });
        self.stand = None;
    }

    /// The hold's two rows for a scan update at state `s`, after the rows already in `h_x` and
    /// `h`, of which the first `scan_rows` are the scan's: "up, turned into the world by the
    /// state's attitude, has no part along either level axis", to [`LevelHold::sigma`] where a
    /// scan row's noise is `laser_cov`. Returns whether the rows were added (not before the hold
    /// has begun), and what [`Give::Apart`] frees the scan's rows from.
    pub fn rows(
        &self,
        s: &State,
        laser_cov: f64,
        scan_rows: usize,
        h_x: &mut Vec<[f64; 12]>,
        h: &mut Vec<f64>,
    ) -> (bool, Option<Freed>) {
        let Some((up, up_world)) = self.up() else {
            return (false, None);
        };
        let scale = laser_cov.sqrt() / self.cfg.sigma;
        let seen = s.rot.rotate(&up);
        let mut dirs = [[0.0; 12]; 2];
        for (k, e) in across(&up_world).iter().enumerate() {
            // e in the sensor's frame. A turn θ of the sensor moves e·(R·up) by θ·(up × Rᵀe):
            // nothing for a turn about up itself, so the hold has no say on heading.
            let w = s.rot.conjugate().rotate(e);
            let turn = up.cross(&w);
            let mut row = [0.0; 12];
            for i in 0..3 {
                row[3 + i] = turn[i] * scale;
                dirs[k][3 + i] = w[i];
            }
            h_x.push(row);
            h.push(-e.dot(&seen) * scale);
        }
        let freed = (self.cfg.give == Give::Apart).then_some(Freed {
            rows: scan_rows,
            dirs,
        });
        (true, freed)
    }
}

/// Two unit directions across `up` and across each other.
pub fn across(up: &Vec3) -> [Vec3; 2] {
    let seed = if up[0].abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let e1 = up.cross(&seed).normalized();
    [e1, up.cross(&e1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::esekf::{DynShare, Esekf};
    use crate::s2::S2;
    use crate::so3::Quat;
    use crate::state::DOF;

    const G: f64 = G_M_S2;
    const RATE: f64 = 200.0;
    const FRAME: f64 = 0.1;
    /// The sensor stands still for this long at the start of every made-up motion.
    const STILL: f64 = 2.5;

    fn axis(x: f64, y: f64, z: f64) -> Quat {
        so3::exp(&Vec3::new(x, y, z), 1.0)
    }

    /// 0 until `t0`, then a smooth rise to 1 over `ramp` seconds.
    fn rise(t: f64, t0: f64, ramp: f64) -> f64 {
        let s = ((t - t0) / ramp).clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    }

    /// A made-up motion: the sensor's velocity in the world (z up, m/s) and its attitude, at a
    /// time.
    type Motion<'a> = &'a dyn Fn(f64) -> (Vec3, Quat);

    /// The true motion sample of a motion: the turning rate in the sensor's frame and the
    /// specific force in m/s².
    fn sample(pose: Motion, t: f64) -> ImuMeasurement {
        let h = 1e-4;
        let ((v0, q0), (_, q1), (v2, q2)) = (pose(t - h), pose(t), pose(t + h));
        let acc = (v2 - v0) / (2.0 * h);
        ImuMeasurement {
            t,
            acc: q1.conjugate().rotate(&(acc + Vec3::new(0.0, 0.0, G))),
            gyro: so3::log(&(q0.conjugate() * q2)) / (2.0 * h),
        }
    }

    /// The filter's state if it knew the truth (the hold uses its attitude and velocity only).
    fn truth(pose: Motion, t: f64) -> State {
        let (v, q) = pose(t);
        State {
            rot: q,
            vel: v,
            grav: S2::new(&Vec3::new(0.0, 0.0, -1.0)),
            ..State::default()
        }
    }

    /// The hold fed the motion `pose` for `seconds`, scan by scan, by a filter that knows the
    /// truth; `spoil` may change each sample on its way. Returns the hold and the largest angle
    /// (rad), after `from` seconds, between the hold's up and the true up.
    fn fed(
        cfg: LevelHold,
        pose: Motion,
        seconds: f64,
        from: f64,
        spoil: &dyn Fn(&mut ImuMeasurement),
    ) -> (Reference, f64) {
        let mut hold = Reference::new(cfg);
        let (mut i, mut worst) = (0usize, 0.0f64);
        for k in 1..=(seconds / FRAME).round() as usize {
            let (t0, t1) = ((k - 1) as f64 * FRAME, k as f64 * FRAME);
            let mut imu = Vec::new();
            while i as f64 / RATE <= t1 + 1e-9 {
                let mut m = sample(pose, i as f64 / RATE);
                spoil(&mut m);
                imu.push(m);
                i += 1;
            }
            hold.feed(&imu, t1, &truth(pose, t0), &truth(pose, t1), true);
            if let Some((up, _)) = hold.up()
                && t1 >= from
            {
                let seen = pose(t1).1.rotate(&up);
                worst = worst.max(seen.cross(&Vec3::new(0.0, 0.0, 1.0)).norm().asin());
            }
        }
        (hold, worst)
    }

    fn stands(_: f64) -> (Vec3, Quat) {
        (Vec3::zeros(), axis(0.1, -0.2, 0.3))
    }

    fn plain() -> LevelHold {
        LevelHold::default()
    }

    /// No guard and no help from the path's speed: the accelerometer taken as it reads.
    fn bare() -> LevelHold {
        LevelHold {
            aid: false,
            band: f64::INFINITY,
            rate: f64::INFINITY,
            ..plain()
        }
    }

    #[test]
    fn the_hold_is_off_by_default() {
        assert!(crate::lio::LioConfig::default().level.is_none());
        assert!(plain().valid());
        assert!(
            !LevelHold {
                sigma: 0.0,
                ..plain()
            }
            .valid()
        );
        assert!(
            !LevelHold {
                tau: f64::NAN,
                ..plain()
            }
            .valid()
        );
    }

    /// The gyro's bias and the first up come from a stretch in which the sensor stands. One in
    /// which it turns is thrown away, however long: here the sensor turns steadily for three
    /// seconds and only then stands.
    #[test]
    fn the_start_is_taken_only_from_standing_still() {
        let turns_then_stands = |t: f64| (Vec3::zeros(), axis(0.0, 0.25 * t.min(3.0), 0.0));
        let (hold, _) = fed(plain(), &turns_then_stands, 6.0, 0.0, &|_| {});
        let r = hold.report();
        let (t0, t1) = r.stand.expect("a standing stretch");
        assert!(
            t0 >= 2.99 && t1 - t0 >= 2.0 && t1 < 5.2,
            "stood from {t0} to {t1}"
        );
        assert!(r.bias.norm() < 1e-6, "bias {:?}", r.bias);
        // A hold started while the sensor turned would have taken the turning for bias, and up
        // would then run away at that rate.
        let (_, worst) = fed(plain(), &turns_then_stands, 30.0, 6.0, &|_| {});
        assert!(worst < 1e-4, "up off by {worst} rad");
        // The sensor never stands: the hold never begins.
        let never = |t: f64| (Vec3::zeros(), axis(0.0, 0.25 * t, 0.0));
        let (hold, _) = fed(plain(), &never, 6.0, 0.0, &|_| {});
        assert!(hold.report().stand.is_none() && hold.up().is_none());
        assert_eq!(hold.report().frames, 0);
        // A lift (the accelerometer's length changing) is not standing either.
        let lifted = |t: f64| {
            let speed = if t < 3.0 { 1.2 * (4.0 * t).cos() } else { 0.0 };
            (Vec3::new(0.0, 0.0, speed), Quat::IDENTITY)
        };
        let (hold, _) = fed(plain(), &lifted, 6.0, 0.0, &|_| {});
        assert!(hold.report().stand.expect("a standing stretch").0 >= 2.9);
    }

    /// Between accelerometer readings up is the gyro's, less the bias found while standing: with
    /// the accelerometer given no say (a memory of years) and reading nonsense, up follows the
    /// sensor through any turning.
    #[test]
    fn the_gyro_carries_up() {
        let tumbles = |t: f64| {
            let s = (t - STILL).max(0.0);
            let c = |amp: f64, w: f64| amp * (1.0 - (w * s).cos());
            (
                Vec3::zeros(),
                axis(0.0, 0.0, c(0.9, 0.7))
                    * axis(0.0, c(0.4, 1.1), 0.0)
                    * axis(c(0.5, 0.9), 0.0, 0.0),
            )
        };
        let cfg = LevelHold { tau: 1e9, ..bare() };
        // The gyro has a bias, which the standing start has to find and take off.
        let bias = Vec3::new(0.008, -0.006, 0.01);
        let nonsense = |m: &mut ImuMeasurement| {
            m.gyro += bias;
            if m.t > STILL {
                m.acc += Vec3::new(3.0, -2.0, 1.0);
            }
        };
        let (hold, worst) = fed(cfg, &tumbles, 30.0, 0.0, &nonsense);
        assert!(hold.report().frames > 250);
        assert!((hold.report().bias - bias).norm() < 1e-9);
        assert!(worst < 2e-4, "up off by {worst} rad after 27 s of tumbling");
    }

    /// Up is drawn to the accelerometer over `tau` seconds: a gyro that is wrong by a steady
    /// rate leaves up off by that rate times `tau`, no more, however long it runs.
    #[test]
    fn up_is_drawn_to_the_accelerometer_over_tau() {
        for tau in [5.0, 20.0] {
            let wrong = |m: &mut ImuMeasurement| {
                if m.t > STILL {
                    m.gyro += Vec3::new(1e-3, 0.0, 0.0);
                }
            };
            let cfg = LevelHold { tau, ..plain() };
            let (hold, _) = fed(cfg, &stands, STILL + 8.0 * tau, 0.0, &wrong);
            let (up, up_world) = hold.up().unwrap();
            let off = stands(0.0).1.rotate(&up).cross(&up_world).norm().asin();
            assert!(
                (off / (1e-3 * tau) - 1.0).abs() < 0.05,
                "tau {tau}: up off by {off} rad, expected {}",
                1e-3 * tau
            );
        }
    }

    /// A steady push: 2 m/s² along the ground for five seconds. The accelerometer then reads
    /// 11.5 degrees off the true up. With the path's change of speed taken off, up stays; with
    /// only the guard, the reading is refused and up stays; with neither, up is dragged over.
    #[test]
    fn a_steady_push_does_not_tilt_up() {
        let pushed = |t: f64| {
            let s = (t - STILL).max(0.0);
            // Speeds along its own heading, 0.4 rad from the world's x.
            let speed = 2.0 * s.min(5.0);
            (
                Vec3::new(0.4f64.cos(), 0.4f64.sin(), 0.0) * speed,
                axis(0.0, 0.0, 0.4),
            )
        };
        let (hold, worst) = fed(plain(), &pushed, STILL + 8.0, 0.0, &|_| {});
        assert!(worst < 2e-4, "with the aid: up off by {worst} rad");
        assert!(hold.report().accepted * 10 >= hold.report().judged * 9);

        let guarded = LevelHold {
            aid: false,
            band: 0.01,
            ..plain()
        };
        let (hold, worst) = fed(guarded, &pushed, STILL + 8.0, 0.0, &|_| {});
        assert!(worst < 2e-4, "with the guard alone: up off by {worst} rad");
        let r = hold.report();
        assert!(
            r.judged - r.accepted >= 45,
            "{} of {} readings refused",
            r.judged - r.accepted,
            r.judged
        );

        let (_, worst) = fed(bare(), &pushed, STILL + 8.0, 0.0, &|_| {});
        assert!(worst > 0.03, "with neither: up off by only {worst} rad");
    }

    /// A banked turn flown cleanly: 10 m/s, banked 20 degrees. The accelerometer reads straight
    /// along the craft's own up axis, 6 % too long.
    #[test]
    fn a_banked_turn_does_not_tilt_up() {
        let (v, bank) = (10.0, 20f64.to_radians());
        let turn_rate = G * bank.tan() / v;
        let flown = move |t: f64| {
            let s = (t - STILL).max(0.0);
            // Speed and turning rate come in together over two seconds; the bank is the one
            // that keeps the reading in the craft's own up-and-forward plane.
            let k = rise(s, 0.0, 2.0);
            let u = (s / 2.0).min(1.0);
            let heading =
                turn_rate * (2.0 * (u * u * u - 0.5 * u * u * u * u) + (s - 2.0).max(0.0));
            let lean = (v * k * turn_rate * k / G).atan();
            // Forward is x, left is y: a left turn drops the left wing.
            (
                Vec3::new(heading.cos(), heading.sin(), 0.0) * (v * k),
                axis(0.0, 0.0, heading) * axis(-lean, 0.0, 0.0),
            )
        };
        // The made-up turn is a clean one: in it the reading lies along the craft's own up.
        let m = sample(&flown, STILL + 6.0);
        assert!(
            (m.acc.norm() / G - 1.0 / bank.cos()).abs() < 0.01,
            "{:?}",
            m.acc
        );
        assert!(m.acc[2] / m.acc.norm() > 0.9995, "{:?}", m.acc);
        assert!((m.gyro.norm() - turn_rate).abs() < 0.01);

        let (_, worst) = fed(plain(), &flown, STILL + 12.0, 0.0, &|_| {});
        assert!(worst < 5e-4, "with the aid: up off by {worst} rad");
        let guarded = LevelHold {
            aid: false,
            band: 0.03,
            ..plain()
        };
        let (_, worst) = fed(guarded, &flown, STILL + 12.0, 0.0, &|_| {});
        assert!(worst < 0.02, "with the guard alone: up off by {worst} rad");
        // With neither, up is drawn toward the craft's own up axis, 20 degrees off. It does not
        // get there: the gyro carries the error round the true up once a turn of the craft, so
        // the pull of one moment is undone half a turn later. What is left is about the bank
        // times 1 / (tau times the turning rate): 0.35 rad / (20 s x 0.36 rad/s) = 0.05 rad.
        let (_, worst) = fed(bare(), &flown, STILL + 12.0, 0.0, &|_| {});
        assert!(
            worst > 0.03 && worst < 0.08,
            "with neither: up off by {worst} rad"
        );
    }

    /// Vibration that shakes the reading about its mean is averaged away over a scan. A
    /// reading that vibration has made too long is refused by the guard.
    #[test]
    fn vibration_is_averaged_or_refused() {
        let shaken = |m: &mut ImuMeasurement| {
            if m.t > STILL {
                let p = std::f64::consts::TAU * 73.0 * m.t;
                m.acc += Vec3::new(p.sin(), (1.3 * p).cos(), (0.7 * p).sin()) * (0.5 * G);
            }
        };
        let (hold, worst) = fed(plain(), &stands, STILL + 40.0, 0.0, &shaken);
        assert!(worst < 1e-3, "shaken: up off by {worst} rad");
        assert!(hold.report().accepted * 10 >= hold.report().judged * 9);

        // A reading lengthened by a tenth, off to one side (as a clipped or rectified one is).
        let lengthened = |m: &mut ImuMeasurement| {
            if m.t > STILL {
                m.acc += Vec3::new(0.6, 0.0, 0.8) * (0.12 * G);
            }
        };
        let (hold, worst) = fed(plain(), &stands, STILL + 40.0, 0.0, &lengthened);
        assert!(worst < 1e-4, "lengthened, guarded: up off by {worst} rad");
        // All that is taken is the half second of standing before the lengthening began.
        let r = hold.report();
        assert!(
            r.accepted <= 6 && r.judged >= 400,
            "{} of {} taken",
            r.accepted,
            r.judged
        );
        let open = LevelHold {
            band: f64::INFINITY,
            ..plain()
        };
        let (_, worst) = fed(open, &stands, STILL + 40.0, 0.0, &lengthened);
        assert!(
            worst > 0.02,
            "lengthened, no guard: up off by only {worst} rad"
        );
    }

    /// A reading taken while the sensor turns fast is refused by the rate guard.
    #[test]
    fn fast_turning_is_refused() {
        let spins = |t: f64| (Vec3::zeros(), axis(0.0, 0.0, 3.0 * (t - STILL).max(0.0)));
        let (hold, _) = fed(plain(), &spins, STILL + 5.0, 0.0, &|_| {});
        let r = hold.report();
        // All that is taken is the half second of standing before the spin began.
        assert!(
            r.accepted <= 6 && r.judged >= 50,
            "{} of {} readings taken at 3 rad/s",
            r.accepted,
            r.judged
        );
        let (hold, _) = fed(
            LevelHold {
                rate: 4.0,
                ..plain()
            },
            &spins,
            STILL + 5.0,
            0.0,
            &|_| {},
        );
        assert!(hold.report().accepted >= 45);
    }

    /// The hold begun on a standing sensor whose attitude in the world is `q`.
    fn begun(cfg: LevelHold, q: Quat) -> Reference {
        let pose = move |_: f64| (Vec3::zeros(), q);
        fed(cfg, &pose, 3.0, 0.0, &|_| {}).0
    }

    /// The hold's rows measure the tilt and nothing else: no part about the up axis, nothing
    /// to say to a state that is only turned in heading, and for a tilted state the turn that
    /// brings it back.
    #[test]
    fn the_rows_say_the_level_and_nothing_about_heading() {
        let q = axis(0.2, -0.1, 0.7);
        let cfg = LevelHold {
            sigma: 1e-3,
            ..plain()
        };
        let hold = begun(cfg, q);
        let (up, up_world) = hold.up().unwrap();
        let scale = 0.001f64.sqrt() / 1e-3;
        let rows_at = |rot: Quat| {
            let (mut h_x, mut h) = (vec![[1.0; 12]; 3], vec![0.0; 3]);
            let s = State {
                rot,
                ..State::default()
            };
            let (given, freed) = hold.rows(&s, 0.001, 3, &mut h_x, &mut h);
            assert!(given && freed.is_some_and(|f| f.rows == 3));
            assert_eq!((h_x.len(), h.len()), (5, 5));
            (h_x[3..].to_vec(), h[3..].to_vec())
        };
        // Level, and turned in heading by half a radian: nothing to correct.
        for heading in [0.0, 0.5] {
            let (h_x, h) = rows_at(so3::exp(&up_world, heading) * q);
            for (row, hk) in h_x.iter().zip(&h) {
                assert!(hk.abs() < 1e-9 * scale, "residual {hk}");
                let about_up: f64 = (0..3).map(|i| row[3 + i] * up[i]).sum();
                assert!(
                    about_up.abs() < 1e-12 * scale,
                    "a part about up: {about_up}"
                );
                assert!(row[..3].iter().chain(&row[6..]).all(|v| *v == 0.0));
            }
        }
        // Tilted by 2 mrad about a level axis: the rows' least-squares turn brings up back.
        let tilt = across(&up_world)[0] * 2e-3;
        let tilted = so3::exp(&tilt, 1.0) * so3::exp(&up_world, 0.5) * q;
        let (h_x, h) = rows_at(tilted);
        let size = (h[0] * h[0] + h[1] * h[1]).sqrt() / scale;
        assert!(
            (size - 2e-3).abs() < 1e-8,
            "the rows measure {size} rad of 0.002"
        );
        // The smallest turn θ with row·θ = h for both rows: θ = Hᵀ(H·Hᵀ)⁻¹·h.
        let r = |k: usize| Vec3::new(h_x[k][3], h_x[k][4], h_x[k][5]);
        let (a, b, c) = (r(0).dot(&r(0)), r(0).dot(&r(1)), r(1).dot(&r(1)));
        let det = a * c - b * b;
        let (l0, l1) = ((c * h[0] - b * h[1]) / det, (a * h[1] - b * h[0]) / det);
        let back = tilted * so3::exp(&(r(0) * l0 + r(1) * l1), 1.0);
        let left = back.rotate(&up).cross(&up_world).norm();
        assert!(
            left < 1e-8,
            "after the rows' turn up is still {left} rad off"
        );
        // Before the hold has begun there are no rows.
        let (mut h_x, mut h) = (Vec::new(), Vec::new());
        let none = Reference::new(plain()).rows(&State::default(), 0.001, 0, &mut h_x, &mut h);
        assert!(none == (false, None) && h_x.is_empty());
    }

    /// Scan rows of a lopsided scene (everything ahead of the sensor, and higher the further) that ask
    /// for a tilt the hold forbids: one update of the filter, the hold given `give`.
    /// Returns the heading turned (rad), the place moved (m) and the tilt left (rad).
    fn false_tilt_update(give: Give) -> (f64, f64, f64) {
        let cfg = LevelHold {
            sigma: 1e-5,
            give,
            ..plain()
        };
        let hold = begun(cfg, Quat::IDENTITY);
        let (up, up_world) = hold.up().unwrap();
        // Points in the sensor's frame (x ahead, z up), planes facing sideways, up and back.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rows = Vec::new();
        for k in 0..600 {
            let ahead = 2.0 + 18.0 * next();
            let p = Vec3::new(
                ahead,
                -8.0 + 16.0 * next(),
                -1.5 + 0.5 * ahead + 2.0 * next(),
            );
            let n = [
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 0.0),
            ][k % 3];
            let a = p.cross(&n);
            let mut row = [0.0; 12];
            row[..3].copy_from_slice(&[n[0], n[1], n[2]]);
            row[3..6].copy_from_slice(&[a[0], a[1], a[2]]);
            rows.push(row);
        }
        // What the scan asks for: a roll of 1 mrad (about x, a level axis) and nothing else.
        let asked = Vec3::new(1e-3, 0.0, 0.0);
        let mut kf = Esekf::default();
        let start = kf.x;
        kf.update_iterated_dyn_share_modified(0.001, 4, &[1e-9; DOF], |s, d: &mut DynShare| {
            d.h_x.clear();
            d.h.clear();
            let turned = so3::log(&(start.rot.conjugate() * s.rot));
            let moved = s.pos - start.pos;
            for row in &rows {
                let mut h = 0.0;
                for i in 0..3 {
                    h += row[i] * (0.0 - moved[i]) + row[3 + i] * (asked[i] - turned[i]);
                }
                d.h_x.push(*row);
                d.h.push(h);
            }
            let (given, freed) = hold.rows(s, 0.001, rows.len(), &mut d.h_x, &mut d.h);
            assert!(given);
            d.freed = freed;
            d.valid = true;
        });
        let turned = so3::log(&(start.rot.conjugate() * kf.x.rot));
        (
            turned.dot(&up).abs(),
            (kf.x.pos - start.pos).norm(),
            kf.x.rot.rotate(&up).cross(&up_world).norm(),
        )
    }

    /// The rule the hold given apart is for: a tilt that the scans ask for and the hold forbids
    /// is not booked on heading or place. Given jointly, it is.
    #[test]
    fn given_apart_a_forbidden_tilt_is_not_booked_on_heading_or_place() {
        let (heading, place, tilt) = false_tilt_update(Give::Apart);
        assert!(tilt < 2e-5, "apart: tilt left {tilt} rad");
        assert!(heading < 1e-6, "apart: heading turned by {heading} rad");
        assert!(place < 1e-5, "apart: place moved by {place} m");
        let (heading, place, tilt) = false_tilt_update(Give::Joint);
        assert!(tilt < 2e-5, "joint: tilt left {tilt} rad");
        assert!(
            heading > 5e-5 && place > 1e-4,
            "joint: heading turned by {heading} rad, place moved by {place} m"
        );
    }

    /// The freed rows' sums are blind to the two level directions and otherwise the scan's own;
    /// rows after the scan's are added as they are.
    #[test]
    fn freed_rows_are_blind_to_the_level_only() {
        let mut rows = Vec::new();
        let mut h = Vec::new();
        for k in 0..40 {
            let f = k as f64;
            let mut row = [0.0; 12];
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((f + 1.0) * (j as f64 + 0.7)).sin();
            }
            rows.push(row);
            h.push((0.3 * f).cos());
        }
        let mut dirs = [[0.0; 12]; 2];
        dirs[0][3..6].copy_from_slice(&[0.6, 0.8, 0.0]);
        dirs[1][3..6].copy_from_slice(&[-0.8, 0.6, 0.0]);
        let (a, b) = Freed { rows: 38, dirs }.information(&rows, &h);
        let (plain_a, plain_b) = sums(&rows[..38], &h[..38]);
        let (last_a, last_b) = sums(&rows[38..], &h[38..]);
        let scan_a = a - last_a;
        let scan_b = b - last_b;
        for d in &dirs {
            for i in 0..12 {
                let v: f64 = (0..12).map(|j| scan_a[(i, j)] * d[j]).sum();
                assert!(v.abs() < 1e-9, "still sees the level: {v}");
            }
            let v: f64 = (0..12).map(|j| scan_b[j] * d[j]).sum();
            assert!(v.abs() < 1e-9);
        }
        // What was taken away has rank two: the scan's say along any direction that the scan
        // itself holds apart from the level is left as it was.
        let mut gone = plain_a - scan_a;
        let mut rank = 0;
        for col in 0..12 {
            let Some(pivot) = (rank..12).find(|&r| gone[(r, col)].abs() > 1e-7) else {
                continue;
            };
            for j in 0..12 {
                let t = gone[(rank, j)];
                gone[(rank, j)] = gone[(pivot, j)];
                gone[(pivot, j)] = t;
            }
            for r in rank + 1..12 {
                let f = gone[(r, col)] / gone[(rank, col)];
                for j in 0..12 {
                    gone[(r, j)] -= f * gone[(rank, j)];
                }
            }
            rank += 1;
        }
        assert_eq!(rank, 2);
        assert!((0..12).any(|i| (plain_b[i] - scan_b[i]).abs() > 1e-6));
        // A scan that says nothing about the level loses nothing.
        let flat: Vec<[f64; 12]> = rows
            .iter()
            .map(|r| {
                let mut r = *r;
                r[3..6].copy_from_slice(&[0.0; 3]);
                r
            })
            .collect();
        let (a, _) = Freed { rows: 40, dirs }.information(&flat, &h);
        let (plain_a, _) = sums(&flat, &h);
        assert!((0..12).all(|i| (0..12).all(|j| (a[(i, j)] - plain_a[(i, j)]).abs() < 1e-12)));
    }
}
