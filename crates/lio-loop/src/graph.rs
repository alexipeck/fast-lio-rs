//! The pose graph over keyframes: the odometry between neighbours, the redetections, and each
//! keyframe's roll and pitch held to the odometry's (which the accelerometer keeps level).
//! Solved by Gauss-Newton on a skyline Cholesky factor.

#[cfg(test)]
use crate::math::I3;
use crate::math::{M3, M6, Pose, V3, apply, exp, hat, log, mul, sub, transpose};

/// "Keyframe `b` sits at `z` in keyframe `a`'s frame", with the information of the residual
/// (rotation, then shift, in `b`'s frame).
#[derive(Clone, Debug)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub z: Pose,
    pub info: M6,
    /// An odometry step ([`odometry_edges`]): with a scale solved ([`ScaleConfig`]), its shift
    /// is the odometry's times (1 + the scale of its stretch of the path).
    pub odo: bool,
}

/// One sighting of a landmark: the point `q` in keyframe `k`'s frame, and the information of
/// its horizontal place in the world.
#[derive(Clone, Copy, Debug)]
pub struct PointObs {
    pub k: usize,
    pub q: V3,
    pub w: M2,
    /// A sighting that hangs on a camera's calibration (a photo bearing): the lens and how `q`
    /// moves with that lens's [`CAL`] unknowns (∂q/∂θ, in the keyframe's frame). The solve then
    /// finds the lens's unknowns with the poses ([`solve_cal`]).
    pub cal: Option<(usize, [[f64; CAL]; 3])>,
}

/// The unknowns of one lens's calibration ([`solve_cal`]): the turn of its mount in the body's
/// frame (rad, x y z), its clock (s, the job's stamp less the true shutter time) and the shift
/// of its centre in the body's frame (m, x y z).
pub const CAL: usize = 7;

/// A sighting's point in its keyframe's frame, with the lenses' calibration `theta`.
pub fn obs_q(o: &PointObs, theta: &[[f64; CAL]]) -> V3 {
    match o.cal {
        Some((l, d)) if l < theta.len() => {
            let mut q = o.q;
            for (m, row) in d.iter().enumerate() {
                q[m] += (0..CAL).map(|p| row[p] * theta[l][p]).sum::<f64>();
            }
            q
        }
        _ => o.q,
    }
}

/// A point that stands still in the world's horizontal plane (a trunk's centre at one height),
/// seen from several keyframes. Where it stands is not given: the solve finds it with the path.
#[derive(Clone, Debug, Default)]
pub struct Landmark {
    pub obs: Vec<PointObs>,
    /// Where the landmark is first taken to stand and the information of that (1/m²), if it is
    /// to be held there loosely. Without it nothing but keyframe 0 says where the far end of a
    /// path lies, and the landmarks and the path can swing about the start together.
    pub prior: Option<([f64; 2], f64)>,
}

pub type M2 = [[f64; 2]; 2];

/// One keyframe's sighting of a height landmark: a point `q` in the keyframe's frame whose
/// height in the world is the landmark's, with information `w` (1/m²).
#[derive(Clone, Copy, Debug)]
pub struct HeightObs {
    pub k: usize,
    pub q: V3,
    pub w: f64,
}

/// A height that stands still (the ground at a trunk), seen from several keyframes. As a
/// [`Landmark`], the height itself is found with the path; `prior` holds it loosely.
#[derive(Clone, Debug, Default)]
pub struct HeightMark {
    pub obs: Vec<HeightObs>,
    pub prior: Option<(f64, f64)>,
}

/// Where a height landmark stands by its sightings at the poses `x` (a robust weighted mean),
/// each sighting's height and the weight each was given.
pub fn height_centre(
    lm: &HeightMark,
    x: &[Pose],
    cfg: &GraphConfig,
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    if lm.obs.len() < 2 {
        return None;
    }
    let z: Vec<f64> = lm.obs.iter().map(|o| x[o.k].apply(o.q)[2]).collect();
    let mut v = z.clone();
    v.sort_by(f64::total_cmp);
    let mut c = v[v.len() / 2];
    let mut wt = vec![0.0; z.len()];
    for _ in 0..6 {
        let (mut s, mut b) = (0.0, 0.0);
        for (i, o) in lm.obs.iter().enumerate() {
            let m = (z[i] - c).abs() * o.w.sqrt();
            wt[i] = if m <= cfg.point_huber {
                1.0
            } else {
                cfg.point_huber / m
            };
            s += wt[i] * o.w;
            b += wt[i] * o.w * z[i];
        }
        if let Some((at, info)) = lm.prior {
            s += info;
            b += info * at;
        }
        if s <= 0.0 {
            return None;
        }
        c = b / s;
    }
    Some((c, z, wt))
}

pub fn inv2(m: &M2) -> Option<M2> {
    let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    (d.abs() > 1e-300 && d.is_finite())
        .then(|| [[m[1][1] / d, -m[0][1] / d], [-m[1][0] / d, m[0][0] / d]])
}

/// What [`landmark_centre`] gives: where the landmark stands, each sighting's horizontal
/// place, and the weight each was given.
pub type Centre = ([f64; 2], Vec<[f64; 2]>, Vec<f64>);

/// One sighting in a landmark's solve: its pose index, its Jacobian (2×6), the Jacobian
/// times the weighted information, and its residual.
type SightingRow = (usize, [[f64; 6]; 2], [[f64; 6]; 2], [f64; 2]);

/// Where a landmark stands by its sightings at the poses `x` (a robust weighted mean), each
/// sighting's horizontal place, and the weight each was given.
pub fn landmark_centre(lm: &Landmark, x: &[Pose], cfg: &GraphConfig) -> Option<Centre> {
    landmark_centre_cal(lm, x, &[], cfg)
}

/// As [`landmark_centre`], with the lenses' calibration `theta` ([`obs_q`]).
pub fn landmark_centre_cal(
    lm: &Landmark,
    x: &[Pose],
    theta: &[[f64; CAL]],
    cfg: &GraphConfig,
) -> Option<Centre> {
    let p: Vec<[f64; 2]> = lm
        .obs
        .iter()
        .map(|o| {
            let v = x[o.k].apply(obs_q(o, theta));
            [v[0], v[1]]
        })
        .collect();
    if p.len() < 2 {
        return None;
    }
    let median = |axis: usize| {
        let mut v: Vec<f64> = p.iter().map(|q| q[axis]).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut c = [median(0), median(1)];
    let mut wt = vec![0.0; p.len()];
    for _ in 0..6 {
        let (mut s, mut b) = ([[0.0; 2]; 2], [0.0; 2]);
        for (i, o) in lm.obs.iter().enumerate() {
            let r = [p[i][0] - c[0], p[i][1] - c[1]];
            let m = (r[0] * (o.w[0][0] * r[0] + o.w[0][1] * r[1])
                + r[1] * (o.w[1][0] * r[0] + o.w[1][1] * r[1]))
                .max(0.0)
                .sqrt();
            wt[i] = if m <= cfg.point_huber {
                1.0
            } else {
                cfg.point_huber / m
            };
            for a in 0..2 {
                for d in 0..2 {
                    s[a][d] += wt[i] * o.w[a][d];
                    b[a] += wt[i] * o.w[a][d] * p[i][d];
                }
            }
        }
        if wt.iter().filter(|w| **w > 0.0).count() < 2 {
            return None;
        }
        if let Some((at, info)) = lm.prior {
            for a in 0..2 {
                s[a][a] += info;
                b[a] += info * at[a];
            }
        }
        let si = inv2(&s)?;
        c = [
            si[0][0] * b[0] + si[0][1] * b[1],
            si[1][0] * b[0] + si[1][1] * b[1],
        ];
    }
    Some((c, p, wt))
}

#[derive(Clone, Copy, Debug)]
pub struct GraphConfig {
    /// Odometry between neighbours: shift sigma = `odo_t0 + odo_t1 × step` (m),
    pub odo_t0: f64,
    pub odo_t1: f64,
    /// rotation sigma = `odo_r0 + odo_r1 × step` (rad).
    pub odo_r0: f64,
    pub odo_r1: f64,
    /// Roll and pitch against the odometry's (rad).
    pub level: f64,
    /// Gravity (rad, 0: off): each keyframe's tilt held to the odometry's, whose attitude is
    /// levelled on the IMU's gravity and does not drift in tilt. The tilt is where the
    /// keyframe's rotation sends the world's up (Rᵀ e_z, which a turn about the vertical leaves
    /// alone), so the heading stays free. In place of `level` when on.
    pub gravity: f64,
    pub iterations: usize,
    /// Landmark sightings: full weight up to this many sigmas, falling off beyond.
    pub point_huber: f64,
    /// Each keyframe's pose held to where its windows' trunks put it (`--window`;
    /// [`crate::window`]): off when None.
    pub window: Option<&'static crate::window::Priors>,
    /// The information (1/σ²) holding each lens's calibration unknowns ([`CAL`]) to zero (the
    /// job's calibration); used only where lenses are solved ([`solve_cal`]).
    pub cal_info: [f64; CAL],
    /// IMU factors between neighbouring keyframes, with their velocity and bias unknowns
    /// (`--imu-factors`; [`crate::imu`]). Used by a solve over the chain's own keyframes.
    pub imu: Option<&'static crate::imu::ImuChain>,
    /// A scale on the odometry's steps, solved with the poses (`--scale`; off: None).
    pub scale: Option<ScaleConfig>,
    /// Each keyframe's tilt held to gravity as the IMU measured it there, with the IMU's fixed
    /// offset as two shared unknowns (`--gravity-imu`; [`crate::imu::UpTargets`]): in place of
    /// `level` and `gravity`, and keyframe 0 then held only in place and heading. Used by a solve
    /// over the targets' own keyframes. Off: None.
    pub up: Option<&'static crate::imu::UpTargets>,
    /// The odometry's own poses at the keyframes (`--odometry`; off: None): their steps make the
    /// odometry edges ([`odometry_edges`]) and their tilt the tilt held ([`tilt_cost`]) in place
    /// of the poses given there, which then only start the solve. A later pass of the
    /// refinement loop then keeps the first pass's odometry rather than the pass before's path.
    pub odometry: Option<&'static [Pose]>,
}

/// The odometry's scale as unknowns ([`solve_cal`]): every odometry step's shift is taken as
/// the odometry's times (1 + s), s the scale error of the stretch of path it lies in. One s for
/// the whole path (`segment` 0) or one for every `segment` m of odometry travelled, each held
/// to the one before by `walk` (a random walk). The first is held to zero by `sigma`. The
/// odometry's own information then no longer holds the path's size: what is metric across
/// keyframes (loops, trunks, the ground) does, against `sigma`.
#[derive(Clone, Copy, Debug)]
pub struct ScaleConfig {
    /// The first segment's scale about zero (a fraction: 0.01 is 1 %).
    pub sigma: f64,
    /// The segments' length (m of odometry travelled); 0: one scale for the whole path.
    pub segment: f64,
    /// How far a segment's scale may move from the one before (a fraction, per segment).
    pub walk: f64,
}

impl Default for ScaleConfig {
    fn default() -> Self {
        Self {
            sigma: 0.02,
            segment: 0.0,
            walk: 0.001,
        }
    }
}

/// Which scale unknown each edge's shift takes (None: not an odometry step, or no scale
/// solved), and how many there are.
pub fn scale_segments(edges: &[Edge], cfg: &GraphConfig) -> (Vec<Option<usize>>, usize) {
    let Some(sc) = cfg.scale else {
        return (vec![None; edges.len()], 0);
    };
    if !edges.iter().any(|e| e.odo) {
        return (vec![None; edges.len()], 0);
    }
    let mut travel = 0.0;
    let mut last = 0;
    let seg: Vec<Option<usize>> = edges
        .iter()
        .map(|e| {
            if !e.odo {
                return None;
            }
            let j = if sc.segment > 0.0 {
                (travel / sc.segment) as usize
            } else {
                0
            };
            travel += crate::math::norm(e.z.t);
            last = last.max(j);
            Some(j)
        })
        .collect();
    (seg, last + 1)
}

/// The edge with its shift scaled by (1 + `s`).
fn scaled(e: &Edge, s: f64) -> Edge {
    let mut e = e.clone();
    e.z.t = [
        e.z.t[0] * (1.0 + s),
        e.z.t[1] * (1.0 + s),
        e.z.t[2] * (1.0 + s),
    ];
    e
}

/// What a solve found of the odometry's scale ([`ScaleConfig`]): each segment's, its sigma
/// (the poses, landmarks and calibration marginalised; NaN if the information was not
/// positive), and where each segment starts (m of odometry travelled).
#[derive(Clone, Debug, Default)]
pub struct ScaleSolve {
    pub s: Vec<f64>,
    pub sd: Vec<f64>,
    pub from: Vec<f64>,
}

thread_local! {
    static LAST_SCALE: std::cell::RefCell<Option<ScaleSolve>> = const { std::cell::RefCell::new(None) };
}

/// What a solve found of the IMU's offset (`--gravity-imu`): about the targets' two axes (rad),
/// and its sigma (the rest marginalised; NaN if not positive).
#[derive(Clone, Copy, Debug)]
pub struct UpSolve {
    pub o: [f64; 2],
    pub sd: [f64; 2],
}

thread_local! {
    static LAST_UP: std::cell::Cell<Option<UpSolve>> = const { std::cell::Cell::new(None) };
}

/// The IMU offset the last solve on this thread found, if it solved one.
pub fn last_up() -> Option<UpSolve> {
    LAST_UP.with(|c| c.get())
}

/// The scale the last solve on this thread found, if it solved one.
pub fn last_scale() -> Option<ScaleSolve> {
    LAST_SCALE.with(|c| c.borrow().clone())
}

/// As [`last_scale`], and forgets it.
pub fn take_last_scale() -> Option<ScaleSolve> {
    LAST_SCALE.with(|c| c.borrow_mut().take())
}

/// What the solves so far have left behind besides the poses they returned: the scale and the
/// IMU offset of the last one on this thread, and the state of the IMU chain. Taken before a
/// solve that may be undone.
pub struct Traces {
    scale: Option<ScaleSolve>,
    up: Option<UpSolve>,
    imu: Option<(&'static crate::imu::ImuChain, crate::imu::Memory)>,
}

pub fn traces(cfg: &GraphConfig) -> Traces {
    Traces {
        scale: last_scale(),
        up: last_up(),
        imu: cfg.imu.map(|c| (c, c.memory())),
    }
}

impl Traces {
    /// As if no solve had run since they were taken.
    pub fn put_back(self) {
        LAST_SCALE.with(|c| *c.borrow_mut() = self.scale);
        LAST_UP.with(|c| c.set(self.up));
        if let Some((chain, m)) = self.imu {
            chain.recall(m);
        }
    }
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            odo_t0: 0.005,
            odo_t1: 0.02,
            odo_r0: 0.02f64.to_radians(),
            odo_r1: 0.1f64.to_radians(),
            level: 0.2f64.to_radians(),
            gravity: 0.0,
            iterations: 30,
            point_huber: 2.5,
            window: None,
            cal_info: [1.0; CAL],
            imu: None,
            scale: None,
            up: None,
            odometry: None,
        }
    }
}

/// The poses the odometry's steps and tilt are taken from: `cfg.odometry` where given (of the
/// same keyframes), else `odo`.
fn measured<'a>(odo: &'a [Pose], cfg: &GraphConfig) -> &'a [Pose] {
    match cfg.odometry {
        Some(o) => {
            assert_eq!(
                o.len(),
                odo.len(),
                "the odometry (--odometry) is of other keyframes"
            );
            o
        }
        None => odo,
    }
}

pub fn diagonal(rot_sigma: f64, shift_sigma: f64) -> M6 {
    let mut m = [[0.0; 6]; 6];
    for k in 0..3 {
        m[k][k] = 1.0 / (rot_sigma * rot_sigma);
        m[k + 3][k + 3] = 1.0 / (shift_sigma * shift_sigma);
    }
    m
}

/// The odometry edges of a chain of poses.
pub fn odometry_edges(odo: &[Pose], cfg: &GraphConfig) -> Vec<Edge> {
    measured(odo, cfg)
        .windows(2)
        .enumerate()
        .map(|(k, w)| {
            let z = w[0].inv().mul(&w[1]);
            let step = crate::math::norm(z.t);
            Edge {
                a: k,
                b: k + 1,
                z,
                info: diagonal(
                    cfg.odo_r0 + cfg.odo_r1 * step,
                    cfg.odo_t0 + cfg.odo_t1 * step,
                ),
                odo: true,
            }
        })
        .collect()
}

/// The residual of an edge and its Jacobians for `a` and `b` (perturbations: rotation on the
/// right, shift in the keyframe's own frame).
fn linearise(e: &Edge, x: &[Pose]) -> ([f64; 6], M6, M6) {
    let y = x[e.a].inv().mul(&x[e.b]);
    let err = e.z.inv().mul(&y);
    let w = log(&err.r);
    let r = [w[0], w[1], w[2], err.t[0], err.t[1], err.t[2]];
    let mut jb = [[0.0; 6]; 6];
    let mut ja = [[0.0; 6]; 6];
    let ryt = transpose(&y.r);
    let rzt = transpose(&e.z.r);
    let cross_block = mul(&rzt, &hat(y.t));
    for i in 0..3 {
        jb[i][i] = 1.0;
        for j in 0..3 {
            jb[i + 3][j + 3] = err.r[i][j];
            ja[i][j] = -ryt[i][j];
            ja[i + 3][j] = cross_block[i][j];
            ja[i + 3][j + 3] = -rzt[i][j];
        }
    }
    (r, ja, jb)
}

/// χ² of an edge at the poses `x`.
pub fn chi2(e: &Edge, x: &[Pose]) -> f64 {
    let (r, _, _) = linearise(e, x);
    let mut s = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            s += r[i] * e.info[i][j] * r[j];
        }
    }
    s
}

/// A symmetric positive-definite matrix kept by rows from each row's first non-zero column to
/// the diagonal.
#[derive(Clone)]
struct Skyline {
    first: Vec<usize>,
    start: Vec<usize>,
    data: Vec<f64>,
}

impl Skyline {
    fn new(first: Vec<usize>) -> Skyline {
        let mut start = Vec::with_capacity(first.len() + 1);
        let mut n = 0;
        for (i, f) in first.iter().enumerate() {
            start.push(n);
            n += i - f + 1;
        }
        start.push(n);
        Skyline {
            first,
            start,
            data: vec![0.0; n],
        }
    }

    fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        debug_assert!(j <= i && j >= self.first[i]);
        &mut self.data[self.start[i] + j - self.first[i]]
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.data[self.start[i]..self.start[i + 1]]
    }

    /// In place: the Cholesky factor L (A = L Lᵀ). False if A is not positive definite.
    fn factor(&mut self) -> bool {
        let n = self.first.len();
        for i in 0..n {
            let fi = self.first[i];
            for j in fi..=i {
                let fj = self.first[j];
                let lo = fi.max(fj);
                let (head, tail) = self.data.split_at_mut(self.start[i]);
                let ri = &mut tail[..i - fi + 1];
                let rj = &head[self.start[j].min(head.len())..];
                let mut s = ri[j - fi];
                if j < i {
                    for k in lo..j {
                        s -= ri[k - fi] * rj[k - fj];
                    }
                    ri[j - fi] = s / rj[j - fj];
                } else {
                    for k in fi..i {
                        s -= ri[k - fi] * ri[k - fi];
                    }
                    if s.is_nan() || s <= 0.0 {
                        return false;
                    }
                    ri[i - fi] = s.sqrt();
                }
            }
        }
        true
    }

    /// Solves L Lᵀ x = b in place.
    fn solve(&self, b: &mut [f64]) {
        let n = self.first.len();
        for i in 0..n {
            let fi = self.first[i];
            let row = self.row(i);
            let mut s = b[i];
            for k in fi..i {
                s -= row[k - fi] * b[k];
            }
            b[i] = s / row[i - fi];
        }
        for i in (0..n).rev() {
            let fi = self.first[i];
            let row = self.row(i);
            b[i] /= row[i - fi];
            let x = b[i];
            for k in fi..i {
                b[k] -= row[k - fi] * x;
            }
        }
    }
}

/// Element (`row`, `col`) of S⁻¹ B.
fn sbj(si: &M2, b: &[[f64; 6]; 2], row: usize, col: usize) -> f64 {
    si[row][0] * b[0][col] + si[row][1] * b[1][col]
}

fn jt_info(j: &M6, info: &M6) -> M6 {
    let mut m = [[0.0; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += j[k][a] * info[k][b];
            }
            m[a][b] = s;
        }
    }
    m
}

/// The world's up in a rotation's own frame (Rᵀ e_z): the rotation's tilt, without its heading.
pub fn up(r: &M3) -> V3 {
    [r[2][0], r[2][1], r[2][2]]
}

/// The tilt term of the cost: roll and pitch against the odometry's (`level`), or, with
/// `gravity` on, the world's up in each keyframe's frame against the odometry's.
pub fn tilt_cost(odo: &[Pose], x: &[Pose], cfg: &GraphConfig) -> f64 {
    tilt_cost_at(odo, x, cfg, &[])
}

/// The measured gravity's targets, if they are for these `n` keyframes.
fn up_of(cfg: &GraphConfig, n: usize) -> Option<&'static crate::imu::UpTargets> {
    cfg.up.filter(|u| u.len() == n)
}

/// The IMU offset at the solve's unknowns `og` (empty: held at the prior).
fn offset_of(u: &crate::imu::UpTargets, og: &[f64]) -> [f64; 2] {
    match og {
        [a, b] => [*a, *b],
        _ => u.prior,
    }
}

/// As [`tilt_cost`], with the IMU offset's unknowns `og` (`--gravity-imu`; empty: none).
fn tilt_cost_at(odo: &[Pose], x: &[Pose], cfg: &GraphConfig, og: &[f64]) -> f64 {
    let odo = measured(odo, cfg);
    let mut s = 0.0;
    if let Some(u) = up_of(cfg, x.len()) {
        let o = offset_of(u, og);
        let w = 1.0 / (u.sigma * u.sigma);
        for (k, p) in x.iter().enumerate() {
            if let Some((r, _, _)) = u.residual(k, &p.r, o) {
                s += w * crate::math::dot(r, r);
            }
        }
        if og.len() == 2 {
            let wp = 1.0 / (u.prior_sigma * u.prior_sigma);
            s += wp * ((og[0] - u.prior[0]).powi(2) + (og[1] - u.prior[1]).powi(2));
        }
        if let Some(w) = cfg.window {
            s += w.cost(x);
        }
        return s;
    }
    // Keyframe 0 is held whole without the IMU; with it, only its place and heading are, and
    // its tilt is weighed as the others'.
    let k0 = usize::from(!cfg.imu.is_some_and(|m| m.len() == x.len()));
    if cfg.gravity > 0.0 {
        let w = 1.0 / (cfg.gravity * cfg.gravity);
        for k in k0..x.len() {
            let d = sub(up(&x[k].r), up(&odo[k].r));
            s += w * crate::math::dot(d, d);
        }
    } else {
        let level = 1.0 / (cfg.level * cfg.level);
        for k in k0..x.len() {
            let d: V3 = log(&mul(&x[k].r, &transpose(&odo[k].r)));
            s += level * (d[0] * d[0] + d[1] * d[1]);
        }
    }
    if let Some(w) = cfg.window {
        s += w.cost(x);
    }
    s
}

/// What the solve lowers: the edges' χ², roll and pitch against the odometry's, and the
/// landmarks' sightings about where each landmark then stands (Huber).
pub fn cost(
    odo: &[Pose],
    x: &[Pose],
    edges: &[Edge],
    landmarks: &[Landmark],
    cfg: &GraphConfig,
) -> f64 {
    cost_with(odo, x, edges, landmarks, &[], cfg)
}

/// As [`cost`], with height landmarks.
pub fn cost_with(
    odo: &[Pose],
    x: &[Pose],
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
) -> f64 {
    cost_cal(odo, x, &[], edges, landmarks, heights, cfg)
}

/// As [`cost_with`], with the lenses' calibration `theta` and its prior ([`solve_cal`]).
pub fn cost_cal(
    odo: &[Pose],
    x: &[Pose],
    theta: &[[f64; CAL]],
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
) -> f64 {
    cost_scaled(odo, x, theta, &[], &[], &[], edges, landmarks, heights, cfg)
}

/// The scale unknowns' own terms: the first held to zero, each to the one before.
fn scale_prior_cost(sc: &[f64], cfg: &GraphConfig) -> f64 {
    let Some(c) = cfg.scale.filter(|_| !sc.is_empty()) else {
        return 0.0;
    };
    let mut s = (sc[0] / c.sigma).powi(2);
    for w in sc.windows(2) {
        s += ((w[1] - w[0]) / c.walk).powi(2);
    }
    s
}

/// As [`cost_cal`], with the odometry's scale `sc` on the edges `seg` gives one
/// ([`scale_segments`]; both empty: none).
#[allow(clippy::too_many_arguments)]
fn cost_scaled(
    odo: &[Pose],
    x: &[Pose],
    theta: &[[f64; CAL]],
    sc: &[f64],
    seg: &[Option<usize>],
    og: &[f64],
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
) -> f64 {
    let mut s: f64 = edges
        .iter()
        .enumerate()
        .map(|(i, e)| match seg.get(i).copied().flatten() {
            Some(j) => chi2(&scaled(e, sc[j]), x),
            None => chi2(e, x),
        })
        .sum();
    s += scale_prior_cost(sc, cfg);
    for t in theta {
        s += (0..CAL).map(|p| cfg.cal_info[p] * t[p] * t[p]).sum::<f64>();
    }
    for lm in heights {
        let Some((c, z, _)) = height_centre(lm, x, cfg) else {
            continue;
        };
        if let Some((at, info)) = lm.prior {
            s += info * (c - at).powi(2);
        }
        let k = cfg.point_huber;
        for (o, z) in lm.obs.iter().zip(&z) {
            let m2 = o.w * (z - c).powi(2);
            s += if m2 <= k * k {
                m2
            } else {
                2.0 * k * m2.sqrt() - k * k
            };
        }
    }
    s += tilt_cost_at(odo, x, cfg, og);
    for lm in landmarks {
        let Some((c, p, _)) = landmark_centre_cal(lm, x, theta, cfg) else {
            continue;
        };
        if let Some((at, info)) = lm.prior {
            s += info * ((c[0] - at[0]).powi(2) + (c[1] - at[1]).powi(2));
        }
        for (o, p) in lm.obs.iter().zip(&p) {
            let r = [p[0] - c[0], p[1] - c[1]];
            let m2 = (r[0] * (o.w[0][0] * r[0] + o.w[0][1] * r[1])
                + r[1] * (o.w[1][0] * r[0] + o.w[1][1] * r[1]))
                .max(0.0);
            let k = cfg.point_huber;
            s += if m2 <= k * k {
                m2
            } else {
                2.0 * k * m2.sqrt() - k * k
            };
        }
    }
    s
}

/// The keyframes' poses that best satisfy the edges, from the odometry's. Keyframe 0 stays put.
pub fn solve(odo: &[Pose], edges: &[Edge], cfg: &GraphConfig) -> Vec<Pose> {
    solve_from(odo, odo, edges, &[], cfg)
}

/// As [`solve`], starting at `start`, with landmarks: each is where its sightings agree it is,
/// found together with the poses (it is eliminated from the equations, so only poses are
/// solved for). Roll and pitch are still held to `odo`'s.
pub fn solve_from(
    odo: &[Pose],
    start: &[Pose],
    edges: &[Edge],
    landmarks: &[Landmark],
    cfg: &GraphConfig,
) -> Vec<Pose> {
    solve_with(odo, start, edges, landmarks, &[], cfg)
}

/// As [`solve_from`], with height landmarks too ([`HeightMark`]): each holds the world height
/// of a point seen from several keyframes to one value.
pub fn solve_with(
    odo: &[Pose],
    start: &[Pose],
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
) -> Vec<Pose> {
    solve_cal(odo, start, &[], edges, landmarks, heights, cfg).poses
}

/// Where the unknowns of [`solve_cal`] sit: each keyframe's `kd` in turn (its pose's 6, then,
/// with IMU factors, its velocity's 3 and, with `--imu-bias`, its bias's 6), then the IMU's
/// shared unknowns ([`crate::imu::ImuChain::globals`]), then from `cb` each lens's [`CAL`],
/// then from `cs` the odometry's scale segments ([`ScaleConfig`]), then from `co` the IMU
/// offset's 2 (`--gravity-imu`, when solved); `nv` in all.
struct Layout {
    imu: Option<&'static crate::imu::ImuChain>,
    up: Option<&'static crate::imu::UpTargets>,
    kd: usize,
    cb: usize,
    cs: usize,
    co: usize,
    nv: usize,
}

impl Layout {
    fn new(n: usize, nl: usize, ns: usize, cfg: &GraphConfig) -> Layout {
        let imu = cfg.imu.filter(|m| m.len() == n);
        let up = up_of(cfg, n);
        let kd = imu.map_or(6, |m| m.dim());
        let cb = kd * n + imu.map_or(0, |m| m.globals());
        let cs = cb + CAL * nl;
        let co = cs + ns;
        Layout {
            imu,
            up,
            kd,
            cb,
            cs,
            co,
            nv: co + up.map_or(0, |u| u.unknowns()),
        }
    }
}

/// What [`solve_cal`] gives.
pub struct CalSolve {
    pub poses: Vec<Pose>,
    /// Each lens's calibration unknowns ([`CAL`]).
    pub theta: Vec<[f64; CAL]>,
    /// Their covariance at the solution, the poses and landmarks marginalised: [`CAL`] × lenses
    /// square, in `theta`'s order. None without lenses, or if the information was not positive.
    pub cov: Option<Vec<Vec<f64>>>,
    /// The odometry's scale as solved (None: not solved).
    pub scale: Option<ScaleSolve>,
}

/// As [`solve_with`], with the calibration of the lenses whose sightings carry
/// [`PointObs::cal`] solved with the poses: `theta0` holds each lens's unknowns to start from
/// (empty: no lens is solved). They are not eliminated with the landmarks: they sit after the
/// poses in the equations, each held to zero by `cfg.cal_info`.
pub fn solve_cal(
    odo: &[Pose],
    start: &[Pose],
    theta0: &[[f64; CAL]],
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
) -> CalSolve {
    let n = odo.len();
    let nl = theta0.len();
    let (seg, ns) = scale_segments(edges, cfg);
    let lay = Layout::new(n, nl, ns, cfg);
    let (kd, cb, cs, dim) = (lay.kd, lay.cb, lay.cs, lay.nv);
    let imu = lay.imu;
    let mut st = imu.map(|m| m.state());
    let mut x = start.to_vec();
    let mut theta = theta0.to_vec();
    let mut sc = vec![0.0; ns];
    let co = lay.co;
    let no = dim - co;
    let mut og: Vec<f64> = match lay.up {
        Some(u) if no == 2 => u.prior.to_vec(),
        _ => Vec::new(),
    };
    let mut least: Vec<usize> = (0..n).collect();
    if imu.is_some() {
        // The IMU factors tie each keyframe to the one before.
        for k in 1..n {
            least[k] = least[k].min(k - 1);
        }
    }
    for e in edges {
        let (lo, hi) = (e.a.min(e.b), e.a.max(e.b));
        least[hi] = least[hi].min(lo);
    }
    for lm in landmarks {
        if let Some(lo) = lm.obs.iter().map(|o| o.k).min() {
            for o in &lm.obs {
                least[o.k] = least[o.k].min(lo);
            }
        }
    }
    for lm in heights {
        if let Some(lo) = lm.obs.iter().map(|o| o.k).min() {
            for o in &lm.obs {
                least[o.k] = least[o.k].min(lo);
            }
        }
    }
    // The IMU's shared unknowns and the calibration's rows come after the keyframes' and are
    // full.
    let first: Vec<usize> = (0..dim)
        .map(|v| if v < kd * n { kd * least[v / kd] } else { 0 })
        .collect();
    let frozen = imu.is_some_and(|m| m.frozen());
    let imu_cost = |y: &[Pose], s: &Option<crate::imu::ImuState>| match (imu, s) {
        (Some(m), Some(s)) => m.cost(y, s),
        _ => 0.0,
    };
    let mut damping = 0.0f64;
    for _ in 0..cfg.iterations {
        let (h, g) = assemble(
            odo,
            &x,
            &theta,
            (&sc, &seg),
            &og,
            st.as_ref(),
            edges,
            landmarks,
            heights,
            cfg,
            &first,
        );
        // Levenberg-Marquardt: a step is taken only if it lowers the cost; if it does not,
        // the diagonal is raised and the step tried again, shorter.
        let before = cost_scaled(
            odo, &x, &theta, &sc, &seg, &og, edges, landmarks, heights, cfg,
        ) + imu_cost(&x, &st);
        let mut biggest = 0.0f64;
        let mut taken = false;
        while damping < 1e8 {
            let mut hd = h.clone();
            for i in 0..dim {
                let d = *hd.at(i, i);
                *hd.at(i, i) = d * (1.0 + damping);
            }
            if !hd.factor() {
                damping = (damping * 10.0).max(1e-6);
                continue;
            }
            let mut d = g.clone();
            hd.solve(&mut d);
            if frozen {
                for k in 0..n {
                    d[kd * k..kd * k + 6].fill(0.0);
                }
            }
            let mut y = x.clone();
            let sy = match (imu, &st) {
                (Some(m), Some(s)) => Some(m.step(s, &d, n)),
                _ => None,
            };
            for k in 0..n {
                let d = &d[kd * k..kd * k + 6];
                let w = [-d[0], -d[1], -d[2]];
                let v = [-d[3], -d[4], -d[5]];
                y[k].t = crate::math::add(y[k].t, apply(&y[k].r, v));
                y[k].r = mul(&y[k].r, &exp(w));
            }
            let mut yt = theta.clone();
            for (l, t) in yt.iter_mut().enumerate() {
                for (p, v) in t.iter_mut().enumerate() {
                    *v -= d[cb + CAL * l + p];
                }
            }
            let ys: Vec<f64> = sc.iter().enumerate().map(|(j, v)| v - d[cs + j]).collect();
            let yo: Vec<f64> = og.iter().enumerate().map(|(j, v)| v - d[co + j]).collect();
            if cost_scaled(odo, &y, &yt, &ys, &seg, &yo, edges, landmarks, heights, cfg)
                + imu_cost(&y, &sy)
                <= before
            {
                biggest = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                x = y;
                theta = yt;
                sc = ys;
                og = yo;
                st = sy;
                damping /= 5.0;
                taken = true;
                break;
            }
            damping = (damping * 10.0).max(1e-6);
        }
        if !taken || biggest < 1e-7 {
            break;
        }
    }
    // The covariance of the calibration and the scale: their rows are last, so the
    // bottom-right block L_t of the factor of the whole information gives their marginal
    // information L_t L_tᵀ.
    let (cov, scale, up_sd) = if nl + ns + no > 0 {
        let (mut h, _) = assemble(
            odo,
            &x,
            &theta,
            (&sc, &seg),
            &og,
            st.as_ref(),
            edges,
            landmarks,
            heights,
            cfg,
            &first,
        );
        let joint = if h.factor() {
            let m = CAL * nl + ns + no;
            let lc: Vec<Vec<f64>> = (0..m)
                .map(|a| {
                    let row = h.row(cb + a);
                    (0..m)
                        .map(|b| if b <= a { row[cb + b] } else { 0.0 })
                        .collect()
                })
                .collect();
            let info: Vec<Vec<f64>> = (0..m)
                .map(|a| {
                    (0..m)
                        .map(|b| (0..m).map(|k| lc[a][k] * lc[b][k]).sum())
                        .collect()
                })
                .collect();
            invert(info)
        } else {
            None
        };
        let m = CAL * nl;
        let cov = joint
            .as_ref()
            .filter(|_| nl > 0)
            .map(|c| c[..m].iter().map(|r| r[..m].to_vec()).collect());
        let scale = (ns > 0).then(|| {
            let mut from = vec![f64::NAN; ns];
            let mut travel = 0.0;
            for (e, j) in edges.iter().zip(&seg) {
                if let Some(j) = j {
                    if from[*j].is_nan() {
                        from[*j] = travel;
                    }
                    travel += crate::math::norm(e.z.t);
                }
            }
            ScaleSolve {
                s: sc.clone(),
                sd: (0..ns)
                    .map(|j| joint.as_ref().map_or(f64::NAN, |c| c[m + j][m + j].sqrt()))
                    .collect(),
                from,
            }
        });
        let m = CAL * nl + ns;
        let up_sd: [f64; 2] = std::array::from_fn(|i| {
            if no == 2 {
                joint.as_ref().map_or(f64::NAN, |c| c[m + i][m + i].sqrt())
            } else {
                0.0
            }
        });
        (cov, scale, up_sd)
    } else {
        (None, None, [0.0; 2])
    };
    LAST_SCALE.with(|c| *c.borrow_mut() = scale.clone());
    LAST_UP.with(|c| {
        c.set(lay.up.map(|u| UpSolve {
            o: offset_of(u, &og),
            sd: up_sd,
        }))
    });
    if let (Some(m), Some(s)) = (imu, st) {
        m.set_state(s);
    }
    CalSolve {
        poses: x,
        theta,
        cov,
        scale,
    }
}

/// The inverse of a small square matrix (Gauss-Jordan, partial pivoting).
fn invert(mut a: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let m = a.len();
    let mut inv: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..m).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for c in 0..m {
        let p = (c..m).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        let pivot = a[p][c].abs();
        if pivot.is_nan() || pivot <= 0.0 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..m {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for i in 0..m {
            if i != c && a[i][c] != 0.0 {
                let f = a[i][c];
                for j in 0..m {
                    a[i][j] -= f * a[c][j];
                    inv[i][j] -= f * inv[c][j];
                }
            }
        }
    }
    Some(inv)
}

/// The normal equations of [`solve_cal`] at `x` and `theta`: the information (with each
/// landmark eliminated) and the gradient.
#[allow(clippy::too_many_arguments)]
fn assemble(
    odo: &[Pose],
    x: &[Pose],
    theta: &[[f64; CAL]],
    (sc, seg): (&[f64], &[Option<usize>]),
    og: &[f64],
    st: Option<&crate::imu::ImuState>,
    edges: &[Edge],
    landmarks: &[Landmark],
    heights: &[HeightMark],
    cfg: &GraphConfig,
    first: &[usize],
) -> (Skyline, Vec<f64>) {
    let odo = measured(odo, cfg);
    let n = x.len();
    let nl = theta.len();
    let lay = Layout::new(n, nl, sc.len(), cfg);
    let (kd, cb, cs, dim) = (lay.kd, lay.cb, lay.cs, lay.nv);
    debug_assert_eq!(dim, first.len());
    let imu = lay.imu;
    let upt = lay.up;
    // Keyframe 0's tilt is held by the gauge without the IMU and weighed with it.
    let k0 = usize::from(imu.is_none());
    let level = 1.0 / (cfg.level * cfg.level);
    let mut h = Skyline::new(first.to_vec());
    let mut g = vec![0.0; dim];
    let add = |h: &mut Skyline, p: usize, q: usize, m: &M6| {
        for a in 0..6 {
            for b in 0..6 {
                let (i, j) = (kd * p + a, kd * q + b);
                if j <= i {
                    *h.at(i, j) += m[a][b];
                }
            }
        }
    };
    for (i, e) in edges.iter().enumerate() {
        let j = seg.get(i).copied().flatten();
        let es;
        let e = match j {
            Some(j) => {
                es = scaled(e, sc[j]);
                &es
            }
            None => e,
        };
        let (r, ja, jb) = linearise(e, x);
        let (wa, wb) = (jt_info(&ja, &e.info), jt_info(&jb, &e.info));
        if let Some(j) = j {
            // The residual's shift is R_zᵀ (y.t − (1 + s) t_z): along s, −R_zᵀ t_z / (1 + s)
            // with z already scaled.
            let rzt = transpose(&e.z.r);
            let t = e.z.t.map(|v| v / (1.0 + sc[j]));
            let mut js = [0.0; 6];
            for a in 0..3 {
                js[3 + a] = -(0..3).map(|b| rzt[a][b] * t[b]).sum::<f64>();
            }
            // jsᵀ info: a row of 6.
            let wsr: [f64; 6] =
                std::array::from_fn(|b| (0..6).map(|k| js[k] * e.info[k][b]).sum::<f64>());
            let row = cs + j;
            g[row] += (0..6).map(|k| wsr[k] * r[k]).sum::<f64>();
            *h.at(row, row) += (0..6).map(|k| wsr[k] * js[k]).sum::<f64>();
            for a in 0..6 {
                *h.at(row, kd * e.a + a) += (0..6).map(|k| wsr[k] * ja[k][a]).sum::<f64>();
                *h.at(row, kd * e.b + a) += (0..6).map(|k| wsr[k] * jb[k][a]).sum::<f64>();
            }
        }
        let prod = |w: &M6, j: &M6| {
            let mut m = [[0.0; 6]; 6];
            for a in 0..6 {
                for b in 0..6 {
                    m[a][b] = (0..6).map(|k| w[a][k] * j[k][b]).sum();
                }
            }
            m
        };
        add(&mut h, e.a, e.a, &prod(&wa, &ja));
        add(&mut h, e.b, e.b, &prod(&wb, &jb));
        if e.b > e.a {
            add(&mut h, e.b, e.a, &prod(&wb, &ja));
        } else {
            add(&mut h, e.a, e.b, &prod(&wa, &jb));
        }
        for a in 0..6 {
            g[kd * e.a + a] += (0..6).map(|k| wa[a][k] * r[k]).sum::<f64>();
            g[kd * e.b + a] += (0..6).map(|k| wb[a][k] * r[k]).sum::<f64>();
        }
    }
    if let Some(u) = upt {
        // Measured gravity (`--gravity-imu`): r = Rᵀ w − Exp(o) m. Turned by δ on the right,
        // Rᵀ w becomes Rᵀ w + hat(Rᵀ w) δ; the offset turned by ε about its axes moves Exp(o) m
        // by ε × Exp(o) m, so r by hat(Exp(o) m) a_i ε_i. Every keyframe's, keyframe 0's too.
        let o = offset_of(u, og);
        let w = 1.0 / (u.sigma * u.sigma);
        let co = lay.co;
        let solved = og.len() == 2;
        for k in 0..n {
            let Some((r, pu, mo)) = u.residual(k, &x[k].r, o) else {
                continue;
            };
            let j = hat(pu);
            let jm = hat(mo);
            let jo: [V3; 2] = [apply(&jm, u.axes[0]), apply(&jm, u.axes[1])];
            for a in 0..3 {
                g[kd * k + a] += w * (0..3).map(|i| j[i][a] * r[i]).sum::<f64>();
                for b in 0..=a {
                    *h.at(kd * k + a, kd * k + b) +=
                        w * (0..3).map(|i| j[i][a] * j[i][b]).sum::<f64>();
                }
            }
            if solved {
                for p in 0..2 {
                    g[co + p] += w * crate::math::dot(jo[p], r);
                    for q in 0..=p {
                        *h.at(co + p, co + q) += w * crate::math::dot(jo[p], jo[q]);
                    }
                    for a in 0..3 {
                        *h.at(co + p, kd * k + a) +=
                            w * (0..3).map(|i| jo[p][i] * j[i][a]).sum::<f64>();
                    }
                }
            }
        }
        if solved {
            let wp = 1.0 / (u.prior_sigma * u.prior_sigma);
            for p in 0..2 {
                g[co + p] += wp * (og[p] - u.prior[p]);
                *h.at(co + p, co + p) += wp;
            }
        }
    } else if cfg.gravity > 0.0 {
        // Gravity: u = Rᵀ e_z against the odometry's. Turned by δ on the right, u becomes
        // u + hat(u) δ; the shift does not enter.
        let w = 1.0 / (cfg.gravity * cfg.gravity);
        for k in k0..n {
            let u = up(&x[k].r);
            let r = sub(u, up(&odo[k].r));
            let j = hat(u);
            for a in 0..3 {
                g[kd * k + a] += w * (0..3).map(|i| j[i][a] * r[i]).sum::<f64>();
                for b in 0..=a {
                    *h.at(kd * k + a, kd * k + b) +=
                        w * (0..3).map(|i| j[i][a] * j[i][b]).sum::<f64>();
                }
            }
        }
    } else {
        // Roll and pitch against the odometry's: the x and y of log(R R_odoᵀ).
        for k in k0..n {
            let d: V3 = log(&mul(&x[k].r, &transpose(&odo[k].r)));
            let rk: &M3 = &x[k].r;
            for row in 0..2 {
                for a in 0..3 {
                    g[kd * k + a] += level * rk[row][a] * d[row];
                    for b in 0..=a {
                        *h.at(kd * k + a, kd * k + b) += level * rk[row][a] * rk[row][b];
                    }
                }
            }
        }
    }
    if let Some(w) = cfg.window {
        w.linearise(
            x,
            &mut |k, a, b, v| *h.at(kd * k + a, kd * k + b) += v,
            &mut |k, a, v| g[kd * k + a] += v,
        );
    }
    for lm in landmarks {
        if nl > 0
            && lm
                .obs
                .iter()
                .any(|o| matches!(o.cal, Some((l, _)) if l < nl))
        {
            add_calibrated(&mut h, &mut g, lm, x, theta, cfg, kd, cb);
            continue;
        }
        let Some((c, p, wt)) = landmark_centre(lm, x, cfg) else {
            continue;
        };
        // Each sighting's Jacobian (2×6) times its weighted information, and the sum of
        // the weighted informations.
        let mut s = [[0.0; 2]; 2];
        let mut rows: Vec<SightingRow> = Vec::new();
        for (i, o) in lm.obs.iter().enumerate() {
            if wt[i] <= 0.0 {
                continue;
            }
            let r = &x[o.k].r;
            let rq = mul(r, &hat(o.q));
            let mut a = [[0.0; 6]; 2];
            for row in 0..2 {
                for col in 0..3 {
                    a[row][col] = -rq[row][col];
                    a[row][col + 3] = r[row][col];
                }
            }
            let w = [
                [wt[i] * o.w[0][0], wt[i] * o.w[0][1]],
                [wt[i] * o.w[1][0], wt[i] * o.w[1][1]],
            ];
            let mut b = [[0.0; 6]; 2];
            for row in 0..2 {
                for col in 0..6 {
                    b[row][col] = w[row][0] * a[0][col] + w[row][1] * a[1][col];
                }
                for col in 0..2 {
                    s[row][col] += w[row][col];
                }
            }
            rows.push((o.k, a, b, [p[i][0] - c[0], p[i][1] - c[1]]));
        }
        if let Some((_, info)) = lm.prior {
            s[0][0] += info;
            s[1][1] += info;
        }
        let Some(si) = inv2(&s) else { continue };
        for (ki, ai, bi, ri) in &rows {
            for a in 0..6 {
                g[kd * ki + a] += bi[0][a] * ri[0] + bi[1][a] * ri[1];
            }
            let mut own = [[0.0; 6]; 6];
            for a in 0..6 {
                for b in 0..6 {
                    own[a][b] = ai[0][a] * bi[0][b] + ai[1][a] * bi[1][b];
                }
            }
            add(&mut h, *ki, *ki, &own);
            for (kj, _, bj, _) in &rows {
                if kj > ki {
                    continue;
                }
                // −B_iᵀ S⁻¹ B_j, in the block of the later keyframe's rows.
                let mut m = [[0.0; 6]; 6];
                for a in 0..6 {
                    for b in 0..6 {
                        m[a][b] = -(bi[0][a] * sbj(&si, bj, 0, b) + bi[1][a] * sbj(&si, bj, 1, b));
                    }
                }
                add(&mut h, *ki, *kj, &m);
            }
        }
    }
    for lm in heights {
        let Some((c, z, wt)) = height_centre(lm, x, cfg) else {
            continue;
        };
        // Each sighting's Jacobian row (1×6), the same row times its weighted information,
        // and the residual; the height is eliminated as a landmark's place is.
        let mut s = 0.0;
        let mut rows: Vec<(usize, [f64; 6], [f64; 6], f64)> = Vec::new();
        for (i, o) in lm.obs.iter().enumerate() {
            if wt[i] <= 0.0 {
                continue;
            }
            let r = &x[o.k].r;
            let rq = mul(r, &hat(o.q));
            let mut a = [0.0; 6];
            for col in 0..3 {
                a[col] = -rq[2][col];
                a[col + 3] = r[2][col];
            }
            let w = wt[i] * o.w;
            s += w;
            rows.push((o.k, a, a.map(|v| w * v), z[i] - c));
        }
        if let Some((_, info)) = lm.prior {
            s += info;
        }
        if s <= 0.0 {
            continue;
        }
        for (ki, ai, bi, ri) in &rows {
            for a in 0..6 {
                g[kd * ki + a] += bi[a] * ri;
            }
            let mut own = [[0.0; 6]; 6];
            for a in 0..6 {
                for b in 0..6 {
                    own[a][b] = ai[a] * bi[b];
                }
            }
            add(&mut h, *ki, *ki, &own);
            for (kj, _, bj, _) in &rows {
                if kj > ki {
                    continue;
                }
                let mut m = [[0.0; 6]; 6];
                for a in 0..6 {
                    for b in 0..6 {
                        m[a][b] = -bi[a] * bj[b] / s;
                    }
                }
                add(&mut h, *ki, *kj, &m);
            }
        }
    }
    // Each lens's unknowns held to zero (the job's calibration).
    for (l, t) in theta.iter().enumerate() {
        for (p, v) in t.iter().enumerate() {
            let i = cb + CAL * l + p;
            g[i] += cfg.cal_info[p] * v;
            *h.at(i, i) += cfg.cal_info[p];
        }
    }
    // The scale: the first segment's held to zero, each to the one before.
    if let Some(c) = cfg.scale.filter(|_| !sc.is_empty()) {
        let w0 = 1.0 / (c.sigma * c.sigma);
        g[cs] += w0 * sc[0];
        *h.at(cs, cs) += w0;
        let w = 1.0 / (c.walk * c.walk);
        for j in 1..sc.len() {
            let r = sc[j] - sc[j - 1];
            g[cs + j] += w * r;
            g[cs + j - 1] -= w * r;
            *h.at(cs + j, cs + j) += w;
            *h.at(cs + j - 1, cs + j - 1) += w;
            *h.at(cs + j, cs + j - 1) -= w;
        }
    }
    if imu.is_none() && upt.is_none() {
        for a in 0..6 {
            *h.at(a, a) += 1e12;
        }
    } else {
        // With gravity known to the IMU (its factors, or `--gravity-imu`), keyframe 0 is held
        // only in place and heading (a
        // turn about the world's vertical, R₀ δ along e_z): its tilt is the odometry's
        // least settled (the filter's first frames), and holding it would bend the start.
        let r = x[0].r[2];
        for a in 0..3 {
            *h.at(3 + a, 3 + a) += 1e12;
            for b in 0..=a {
                *h.at(a, b) += 1e12 * r[a] * r[b];
            }
        }
    }
    if let (Some(m), Some(s)) = (imu, st) {
        m.refresh(s);
        m.linearise(x, s, &mut |i, j, v| *h.at(i, j) += v, &mut g);
        if m.frozen() {
            for k in 0..n {
                for a in 0..6 {
                    *h.at(kd * k + a, kd * k + a) += 1e12;
                }
            }
        }
    }
    for i in 0..dim {
        *h.at(i, i) += 1e-9;
    }
    (h, g)
}

/// A landmark some of whose sightings hang on a lens's calibration, eliminated into the
/// normal equations as in [`assemble`], each sighting's Jacobian reaching its keyframe's pose
/// and, for a calibrated sighting, its lens's unknowns.
#[allow(clippy::too_many_arguments)]
fn add_calibrated(
    h: &mut Skyline,
    g: &mut [f64],
    lm: &Landmark,
    x: &[Pose],
    theta: &[[f64; CAL]],
    cfg: &GraphConfig,
    kd: usize,
    cb: usize,
) {
    const W: usize = 6 + CAL;
    struct Row {
        cols: [usize; W],
        len: usize,
        a: [[f64; W]; 2],
        b: [[f64; W]; 2],
        r: [f64; 2],
    }
    let Some((c, p, wt)) = landmark_centre_cal(lm, x, theta, cfg) else {
        return;
    };
    let mut s = [[0.0; 2]; 2];
    let mut rows: Vec<Row> = Vec::new();
    for (i, o) in lm.obs.iter().enumerate() {
        if wt[i] <= 0.0 {
            continue;
        }
        let r = &x[o.k].r;
        let rq = mul(r, &hat(obs_q(o, theta)));
        let mut row = Row {
            cols: [0; W],
            len: 6,
            a: [[0.0; W]; 2],
            b: [[0.0; W]; 2],
            r: [p[i][0] - c[0], p[i][1] - c[1]],
        };
        for col in 0..6 {
            row.cols[col] = kd * o.k + col;
        }
        for rr in 0..2 {
            for col in 0..3 {
                row.a[rr][col] = -rq[rr][col];
                row.a[rr][col + 3] = r[rr][col];
            }
        }
        if let Some((l, d)) = o.cal.filter(|(l, _)| *l < theta.len()) {
            row.len = W;
            for q in 0..CAL {
                row.cols[6 + q] = cb + CAL * l + q;
                for rr in 0..2 {
                    row.a[rr][6 + q] = (0..3).map(|m| r[rr][m] * d[m][q]).sum();
                }
            }
        }
        let w = [
            [wt[i] * o.w[0][0], wt[i] * o.w[0][1]],
            [wt[i] * o.w[1][0], wt[i] * o.w[1][1]],
        ];
        for rr in 0..2 {
            for col in 0..row.len {
                row.b[rr][col] = w[rr][0] * row.a[0][col] + w[rr][1] * row.a[1][col];
            }
            for cc in 0..2 {
                s[rr][cc] += w[rr][cc];
            }
        }
        rows.push(row);
    }
    if let Some((_, info)) = lm.prior {
        s[0][0] += info;
        s[1][1] += info;
    }
    let Some(si) = inv2(&s) else { return };
    // S⁻¹ B of every sighting.
    let sb: Vec<[[f64; W]; 2]> = rows
        .iter()
        .map(|row| {
            let mut m = [[0.0; W]; 2];
            for rr in 0..2 {
                for col in 0..row.len {
                    m[rr][col] = si[rr][0] * row.b[0][col] + si[rr][1] * row.b[1][col];
                }
            }
            m
        })
        .collect();
    // Only the lower triangle is kept: every ordered pair is visited, each adding its part.
    let mut put = |i: usize, j: usize, v: f64| {
        if j <= i {
            *h.at(i, j) += v;
        }
    };
    for row in &rows {
        for u in 0..row.len {
            g[row.cols[u]] += row.b[0][u] * row.r[0] + row.b[1][u] * row.r[1];
            for v in 0..row.len {
                put(
                    row.cols[u],
                    row.cols[v],
                    row.a[0][u] * row.b[0][v] + row.a[1][u] * row.b[1][v],
                );
            }
        }
        for (other, sbo) in rows.iter().zip(&sb) {
            for u in 0..row.len {
                for v in 0..other.len {
                    put(
                        row.cols[u],
                        other.cols[v],
                        -(row.b[0][u] * sbo[0][v] + row.b[1][u] * sbo[1][v]),
                    );
                }
            }
        }
    }
}

/// Where a pose `f` that the odometry put between keyframes `a` and `b` belongs after the
/// solve: carried by each keyframe's correction, blended by `u` (0 at `a`, 1 at `b`).
pub fn carry(f: &Pose, odo_a: &Pose, new_a: &Pose, odo_b: &Pose, new_b: &Pose, u: f64) -> Pose {
    let pa = new_a.mul(&odo_a.inv().mul(f));
    let pb = new_b.mul(&odo_b.inv().mul(f));
    pa.blend(&pb, u)
}

/// The distance between two poses' positions.
pub fn apart(a: &Pose, b: &Pose) -> f64 {
    crate::math::norm(sub(a.t, b.t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the odometry given apart (`--odometry`), the poses the solve starts from are only a
    /// guess: started from a path bent away from the answer, it comes back to the answer, where
    /// the odometry taken from that path would hold it bent.
    #[test]
    fn given_odometry_only_starts_from_the_poses() {
        let step = Pose {
            r: exp([0.0, 0.0, std::f64::consts::FRAC_PI_2 / 5.0]),
            t: [1.0, 0.0, 0.0],
        };
        let drift = Pose {
            r: exp([0.0, 0.0, 0.004]),
            t: [0.01, 0.0, 0.002],
        };
        let (mut truth, mut odo) = (vec![Pose::IDENTITY], vec![Pose::IDENTITY]);
        for k in 0..40 {
            truth.push(truth[k].mul(&step));
            odo.push(odo[k].mul(&step).mul(&drift));
        }
        let loops: Vec<Edge> = [(0usize, 20usize), (20, 40), (1, 21)]
            .into_iter()
            .map(|(a, b)| Edge {
                a,
                b,
                z: truth[a].inv().mul(&truth[b]),
                info: diagonal(0.002, 0.02),
                odo: false,
            })
            .collect();
        let plain = GraphConfig::default();
        let mut edges = odometry_edges(&odo, &plain);
        edges.extend(loops.iter().cloned());
        let x = solve(&odo, &edges, &plain);
        // A start bent away from the answer: each keyframe turned and shifted a little more.
        let bent: Vec<Pose> = x
            .iter()
            .enumerate()
            .map(|(k, p)| {
                Pose {
                    r: exp([0.0, 0.0, 0.001 * k as f64]),
                    t: [0.003 * k as f64, 0.002 * k as f64, 0.0],
                }
                .mul(p)
            })
            .collect();
        assert!(apart(&bent[40], &x[40]) > 0.05);
        let given = GraphConfig {
            odometry: Some(Box::leak(odo.clone().into_boxed_slice())),
            ..GraphConfig::default()
        };
        let mut edges = odometry_edges(&bent, &given);
        edges.extend(loops.iter().cloned());
        let y = solve(&bent, &edges, &given);
        let far = (0..y.len())
            .map(|k| apart(&y[k], &x[k]))
            .fold(0.0, f64::max);
        assert!(far < 1e-3, "{far}");
        // The odometry taken from the bent start keeps the bend.
        let mut edges = odometry_edges(&bent, &plain);
        edges.extend(loops.iter().cloned());
        let z = solve(&bent, &edges, &plain);
        let kept = (0..z.len())
            .map(|k| apart(&z[k], &x[k]))
            .fold(0.0, f64::max);
        assert!(kept > 0.01, "{kept}");
    }

    /// A square walked twice with a drifting odometry: one redetection at the end of each lap
    /// brings the laps back onto each other.
    #[test]
    fn a_loop_pulls_the_chain() {
        let step = Pose {
            r: exp([0.0, 0.0, std::f64::consts::FRAC_PI_2 / 5.0]),
            t: [1.0, 0.0, 0.0],
        };
        let drift = Pose {
            r: exp([0.0, 0.0, 0.004]),
            t: [0.01, 0.0, 0.002],
        };
        let (mut truth, mut odo) = (vec![Pose::IDENTITY], vec![Pose::IDENTITY]);
        for k in 0..40 {
            truth.push(truth[k].mul(&step));
            odo.push(odo[k].mul(&step).mul(&drift));
        }
        let cfg = GraphConfig::default();
        let mut edges = odometry_edges(&odo, &cfg);
        for (a, b) in [(0usize, 20usize), (20, 40), (1, 21)] {
            edges.push(Edge {
                a,
                b,
                z: truth[a].inv().mul(&truth[b]),
                info: diagonal(0.002, 0.02),
                odo: false,
            });
        }
        let x = solve(&odo, &edges, &cfg);
        assert!(apart(&odo[40], &truth[40]) > 0.3);
        assert!(
            apart(&x[40], &truth[40]) < 0.03,
            "{}",
            apart(&x[40], &truth[40])
        );
        assert!(apart(&x[20], &truth[20]) < 0.03);
    }

    /// Out along a line and back with an odometry that climbs: the ground seen on both legs
    /// brings the way back down to the way out's height, and leaves the way across alone.
    #[test]
    fn height_landmarks_pull_the_height() {
        let step = Pose {
            r: I3,
            t: [1.0, 0.0, 0.0],
        };
        let turn = Pose {
            r: exp([0.0, 0.0, std::f64::consts::PI]),
            t: [0.0, 0.5, 0.0],
        };
        let climb = Pose {
            r: I3,
            t: [0.0, 0.0, 0.01],
        };
        let (mut truth, mut odo) = (vec![Pose::IDENTITY], vec![Pose::IDENTITY]);
        for k in 0..40 {
            let s = if k == 19 { turn } else { step };
            truth.push(truth[k].mul(&s));
            odo.push(odo[k].mul(&s).mul(&climb));
        }
        let cfg = GraphConfig::default();
        let edges = odometry_edges(&odo, &cfg);
        // The ground at x = 2, 4, …, 18 (height 0), seen from the keyframes within 3 m on each leg.
        let mut heights = Vec::new();
        for g in (2..19).step_by(2) {
            let at = [g as f64, 0.2, -1.5];
            let obs: Vec<HeightObs> = (0..truth.len())
                .filter(|&k| (truth[k].t[0] - at[0]).abs() <= 3.0)
                .map(|k| HeightObs {
                    k,
                    q: truth[k].inv().apply(at),
                    w: 1.0 / 0.01f64.powi(2),
                })
                .collect();
            heights.push(HeightMark { obs, prior: None });
        }
        let x = solve_with(&odo, &odo, &edges, &[], &heights, &cfg);
        let dz = |p: &[Pose], k: usize| (p[k].t[2] - truth[k].t[2]).abs();
        assert!(dz(&odo, 38) > 0.3, "{}", dz(&odo, 38));
        assert!(dz(&x, 38) < 0.03, "{}", dz(&x, 38));
        let side = |p: &[Pose], k: usize| (p[k].t[1] - truth[k].t[1]).abs();
        assert!(side(&x, 38) < 0.01, "{}", side(&x, 38));
    }

    /// Out and back with an odometry that climbs, each keyframe seeing the ground only ahead of
    /// it: tilting a keyframe forward would take up its height error. Held loosely, the tilts
    /// move; with gravity on they stay at the odometry's, the height is still pulled back, and a
    /// turn of every keyframe about the vertical costs nothing.
    #[test]
    fn gravity_holds_the_tilt() {
        let step = Pose {
            r: I3,
            t: [1.0, 0.0, 0.0],
        };
        let turn = Pose {
            r: exp([0.0, 0.0, std::f64::consts::PI]),
            t: [0.0, 0.5, 0.0],
        };
        let climb = Pose {
            r: I3,
            t: [0.0, 0.0, 0.01],
        };
        // A sensor tilted 10° on its mount, as on the drone.
        let mount = Pose {
            r: exp([0.17, 0.05, 0.0]),
            t: [0.0; 3],
        };
        let (mut truth, mut odo) = (vec![mount], vec![mount]);
        for k in 0..40 {
            let s = mount
                .inv()
                .mul(&if k == 19 { turn } else { step })
                .mul(&mount);
            truth.push(truth[k].mul(&s));
            odo.push(odo[k].mul(&s).mul(&mount.inv().mul(&climb).mul(&mount)));
        }
        let mut heights = Vec::new();
        for g in -8..28 {
            let at = [g as f64, 0.25, -1.5];
            let obs: Vec<HeightObs> = (0..truth.len())
                .filter(|&k| {
                    let ahead = truth[k].inv().apply(at);
                    let fwd = apply(&truth[k].r, ahead);
                    let dir = apply(&truth[k].r, [1.0, 0.0, 0.0]);
                    let along = crate::math::dot(sub(fwd, [0.0; 3]), dir);
                    (4.0..=10.0).contains(&along)
                })
                .map(|k| HeightObs {
                    k,
                    q: truth[k].inv().apply(at),
                    w: 1.0 / 0.01f64.powi(2),
                })
                .collect();
            if obs.len() >= 2 {
                heights.push(HeightMark { obs, prior: None });
            }
        }
        let edges = odometry_edges(&odo, &GraphConfig::default());
        let tilt = |x: &[Pose]| {
            x.iter()
                .zip(&odo)
                .map(|(p, o)| crate::math::norm(sub(up(&p.r), up(&o.r))).to_degrees())
                .fold(0.0f64, f64::max)
        };
        let loose = GraphConfig {
            level: 5f64.to_radians(),
            ..GraphConfig::default()
        };
        let x = solve_with(&odo, &odo, &edges, &[], &heights, &loose);
        assert!(tilt(&x) > 0.1, "loose: {}", tilt(&x));
        let held = GraphConfig {
            gravity: 0.05f64.to_radians(),
            ..loose
        };
        let x = solve_with(&odo, &odo, &edges, &[], &heights, &held);
        assert!(tilt(&x) < 0.05, "gravity: {}", tilt(&x));
        let dz = |p: &[Pose], k: usize| (p[k].t[2] - truth[k].t[2]).abs();
        assert!(dz(&odo, 38) > 0.3, "{}", dz(&odo, 38));
        assert!(dz(&x, 38) < 0.05, "{}", dz(&x, 38));
        // Heading is free: every keyframe turned about the vertical by its own angle.
        let turned: Vec<Pose> = odo
            .iter()
            .enumerate()
            .map(|(k, p)| Pose {
                r: mul(&exp([0.0, 0.0, 0.01 * k as f64]), &p.r),
                t: p.t,
            })
            .collect();
        assert!(
            tilt_cost(&odo, &turned, &held) < 1e-12,
            "{}",
            tilt_cost(&odo, &turned, &held)
        );
    }

    /// An out-and-back path of 1 m steps (heading 0, then a half turn after `n / 2`) and its
    /// odometry bent as a map is by a tilt wander: every step and rotation turned by a tilt
    /// about the world's y that rises to `peak` (rad) and falls back. Returns the truth and the
    /// odometry.
    fn bent_walk(peak: f64, n: usize) -> (Vec<Pose>, Vec<Pose>) {
        let mut truth = vec![Pose {
            r: exp([0.01, -0.02, 0.0]),
            t: [0.0; 3],
        }];
        for k in 1..n {
            let yaw = if k <= n / 2 {
                0.0
            } else {
                std::f64::consts::PI
            };
            let last = truth[k - 1];
            let dir = [yaw.cos(), yaw.sin(), 0.0];
            truth.push(Pose {
                r: mul(&exp([0.0, 0.0, yaw]), &exp([0.01, -0.02, 0.0])),
                t: crate::math::add(last.t, dir),
            });
        }
        let tilt = |k: usize| {
            exp([
                0.0,
                peak * (std::f64::consts::PI * k as f64 / (n - 1) as f64).sin(),
                0.0,
            ])
        };
        let mut odo = vec![truth[0]];
        for k in 1..n {
            let step = sub(truth[k].t, truth[k - 1].t);
            odo.push(Pose {
                r: mul(&tilt(k), &truth[k].r),
                // The step in the frame of the pose it leaves, as the truth's.
                t: crate::math::add(odo[k - 1].t, apply(&tilt(k - 1), step)),
            });
        }
        (truth, odo)
    }

    /// Measured gravity at every keyframe of `truth`, seen through an IMU turned by `o` about
    /// the x and y of the poses' frame.
    fn up_from(truth: &[Pose], o: [f64; 2], sigma: f64, prior_sigma: f64) -> crate::imu::UpTargets {
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let turn = exp([o[0], o[1], 0.0]);
        crate::imu::UpTargets {
            m: truth
                .iter()
                .map(|p| Some(apply(&transpose(&turn), up(&p.r))))
                .collect(),
            world: vec![[0.0, 0.0, 1.0]; truth.len()],
            axes,
            sigma,
            prior: [0.0; 2],
            prior_sigma,
        }
    }

    /// The measured-gravity term's gradient and its pose-by-offset information, against
    /// finite differences of the cost.
    #[test]
    fn gravity_imu_gradient_matches_the_cost() {
        let (truth, odo) = bent_walk(4f64.to_radians(), 41);
        let t: &'static crate::imu::UpTargets = Box::leak(Box::new(up_from(
            &truth,
            [0.012, -0.006],
            0.2f64.to_radians(),
            1f64.to_radians(),
        )));
        let cfg = GraphConfig {
            up: Some(t),
            ..GraphConfig::default()
        };
        let n = odo.len();
        let og = [0.004, 0.002];
        let lay = Layout::new(n, 0, 0, &cfg);
        assert_eq!(lay.nv, 6 * n + 2);
        let first = vec![0; lay.nv];
        let grad = |x: &[Pose], og: &[f64]| {
            assemble(
                &odo,
                x,
                &[],
                (&[], &[]),
                og,
                None,
                &[],
                &[],
                &[],
                &cfg,
                &first,
            )
        };
        let (mut h, g) = grad(&odo, &og);
        let c = |x: &[Pose], og: &[f64]| tilt_cost_at(&odo, x, &cfg, og);
        let e = 1e-7;
        for k in [0usize, 7, 25, 40] {
            for a in 0..3 {
                let mut d = [0.0; 3];
                d[a] = e;
                let mut xp = odo.clone();
                xp[k].r = mul(&xp[k].r, &exp(d));
                let mut xm = odo.clone();
                d[a] = -e;
                xm[k].r = mul(&xm[k].r, &exp(d));
                let num = (c(&xp, &og) - c(&xm, &og)) / (2.0 * e);
                let ana = 2.0 * g[6 * k + a];
                assert!(
                    (num - ana).abs() < 1e-4 * (1.0 + ana.abs()),
                    "pose {k} {a}: {num} against {ana}"
                );
            }
        }
        for p in 0..2 {
            let (mut op, mut om) = (og, og);
            op[p] += e;
            om[p] -= e;
            let num = (c(&odo, &op) - c(&odo, &om)) / (2.0 * e);
            let ana = 2.0 * g[6 * n + p];
            assert!(
                (num - ana).abs() < 1e-4 * (1.0 + ana.abs()),
                "offset {p}: {num} against {ana}"
            );
            // The pose-by-offset information as the change of the offset's gradient with the
            // pose (Gauss-Newton: exact up to the residual's curvature, small here).
            for k in [3usize, 30] {
                for a in 0..3 {
                    let mut d = [0.0; 3];
                    d[a] = 1e-6;
                    let mut xp = odo.clone();
                    xp[k].r = mul(&xp[k].r, &exp(d));
                    let (_, gp) = grad(&xp, &og);
                    let num = (gp[6 * n + p] - g[6 * n + p]) / 1e-6;
                    let ana = *h.at(6 * n + p, 6 * k + a);
                    assert!(
                        (num - ana).abs() < 1e-2 * (1.0 + ana.abs()),
                        "offset {p} by pose {k} {a}: {num} against {ana}"
                    );
                }
            }
        }
    }

    /// A map bent by a 4° tilt wander, which the odometry's relative steps cannot see: the
    /// measured gravity takes the tilt and the height back, finds the IMU's offset, and off it
    /// changes nothing.
    #[test]
    fn gravity_imu_unbends_the_path() {
        let (truth, odo) = bent_walk(4f64.to_radians(), 161);
        let o_true = [0.65f64.to_radians(), -0.34f64.to_radians()];
        let t: &'static crate::imu::UpTargets = Box::leak(Box::new(up_from(
            &truth,
            o_true,
            0.2f64.to_radians(),
            1f64.to_radians(),
        )));
        let edges = odometry_edges(&odo, &GraphConfig::default());
        let tilt = |x: &[Pose]| {
            x.iter()
                .zip(&truth)
                .map(|(p, q)| crate::math::norm(sub(up(&p.r), up(&q.r))).to_degrees())
                .fold(0.0f64, f64::max)
        };
        let dz = |x: &[Pose]| {
            x.iter()
                .zip(&truth)
                .map(|(p, q)| (p.t[2] - q.t[2]).abs())
                .fold(0.0f64, f64::max)
        };
        let plain = solve(&odo, &edges, &GraphConfig::default());
        assert!(tilt(&plain) > 3.5, "plain tilt {}", tilt(&plain));
        assert!(dz(&plain) > 1.0, "plain height {}", dz(&plain));
        let cfg = GraphConfig {
            up: Some(t),
            ..GraphConfig::default()
        };
        let x = solve(&odo, &edges, &cfg);
        let u = last_up().unwrap();
        // The ends, held by one edge each where the bend is steepest, keep a tenth of a degree.
        assert!(tilt(&x) < 0.15, "tilt {}", tilt(&x));
        let inner = (10..x.len() - 10)
            .map(|k| crate::math::norm(sub(up(&x[k].r), up(&truth[k].r))).to_degrees())
            .fold(0.0f64, f64::max);
        assert!(inner < 0.02, "tilt inside {inner}");
        assert!(dz(&x) < 0.03, "height {}", dz(&x));
        for p in 0..2 {
            assert!(
                (u.o[p] - o_true[p]).abs() < 0.03f64.to_radians(),
                "offset {:?} against {:?}",
                u.o.map(f64::to_degrees),
                o_true.map(f64::to_degrees)
            );
            assert!(
                u.sd[p] > 0.0 && u.sd[p] < 0.2f64.to_radians(),
                "sd {:?}",
                u.sd
            );
        }
        // Held at a wrong offset, the tilt follows the measurement's error.
        let held = up_from(&truth, o_true, 0.2f64.to_radians(), 0.0);
        let held: &'static crate::imu::UpTargets = Box::leak(Box::new(held));
        let x = solve(
            &odo,
            &edges,
            &GraphConfig {
                up: Some(held),
                ..GraphConfig::default()
            },
        );
        assert!(tilt(&x) > 0.5, "held tilt {}", tilt(&x));
        // Off: the solve is the plain one, bit for bit.
        let off = solve(&odo, &edges, &GraphConfig::default());
        for (a, b) in off.iter().zip(&plain) {
            assert_eq!(a.t, b.t);
            assert_eq!(a.r, b.r);
        }
    }

    /// A solve that is undone ([`traces`]) leaves the IMU offset told of the last solve
    /// (`--gravity-imu`) as the solve before it found it.
    #[test]
    fn a_solve_undone_leaves_the_gravity_offset_of_the_one_before() {
        let (truth, odo) = bent_walk(4f64.to_radians(), 41);
        let targets = |o: [f64; 2]| -> &'static crate::imu::UpTargets {
            Box::leak(Box::new(up_from(
                &truth,
                o,
                0.2f64.to_radians(),
                1f64.to_radians(),
            )))
        };
        let cfg = |o| GraphConfig {
            up: Some(targets(o)),
            ..GraphConfig::default()
        };
        let edges = odometry_edges(&odo, &GraphConfig::default());
        let seen = || format!("{:?}", last_up());
        let first = cfg([0.011, -0.006]);
        solve(&odo, &edges, &first);
        let before = seen();
        assert_ne!(before, "None", "the first solve found no offset");
        let traces = traces(&first);
        solve(&odo, &edges, &cfg([-0.004, 0.009]));
        assert_ne!(seen(), before, "the second solve found the same offset");
        traces.put_back();
        assert_eq!(seen(), before);
    }

    /// Out along a line and back with a drifting odometry and no redetection: trees seen on
    /// both legs bring the way back onto the way out.
    #[test]
    fn landmarks_pull_the_chain() {
        let step = Pose {
            r: I3,
            t: [1.0, 0.0, 0.0],
        };
        let turn = Pose {
            r: exp([0.0, 0.0, std::f64::consts::PI]),
            t: [0.0, 0.5, 0.0],
        };
        let drift = Pose {
            r: exp([0.0, 0.0, 0.003]),
            t: [0.008, -0.004, 0.0],
        };
        let (mut truth, mut odo) = (vec![Pose::IDENTITY], vec![Pose::IDENTITY]);
        for k in 0..40 {
            let s = if k == 20 { turn } else { step };
            truth.push(truth[k].mul(&s));
            odo.push(odo[k].mul(&s).mul(&drift));
        }
        // A tree every 2 m, 3 m to one side or the other, seen from within 6 m.
        let mut landmarks = Vec::new();
        for i in 0..11 {
            let tree = [2.0 * i as f64, if i % 2 == 0 { 3.0 } else { -3.0 }, 1.0];
            let obs: Vec<PointObs> = truth
                .iter()
                .enumerate()
                .filter(|(_, p)| crate::math::norm(sub(p.t, tree)) < 6.0)
                .map(|(k, p)| PointObs {
                    k,
                    q: p.inv().apply(tree),
                    w: [[1e4, 0.0], [0.0, 1e4]],
                    cal: None,
                })
                .collect();
            landmarks.push(Landmark { obs, prior: None });
        }
        let cfg = GraphConfig::default();
        let edges = odometry_edges(&odo, &cfg);
        let x = solve_from(&odo, &odo, &edges, &landmarks, &cfg);
        assert!(apart(&odo[40], &truth[40]) > 0.3);
        assert!(
            apart(&x[40], &truth[40]) < 0.03,
            "{}",
            apart(&x[40], &truth[40])
        );
        // The far end has no fixed reference, but the two legs must agree there.
        let gap = |p: &[Pose]| p[19].inv().mul(&p[22]).t;
        let d = sub(gap(&x), gap(&truth));
        assert!(crate::math::norm(d) < 0.02, "{d:?}");
    }

    /// A lawn of trees and a path that goes out and back past them twice (four legs 4 m
    /// apart), its odometry's steps `stretch`ed: the truth's steps times stretch[leg].
    fn stretched_walk(stretch: [f64; 4]) -> (Vec<Pose>, Vec<Pose>, Vec<Landmark>) {
        let step = Pose {
            r: I3,
            t: [1.0, 0.0, 0.0],
        };
        let turn = |side: f64| Pose {
            r: exp([0.0, 0.0, std::f64::consts::PI]),
            t: [0.0, side * 4.0, 0.0],
        };
        let (mut truth, mut odo) = (vec![Pose::IDENTITY], vec![Pose::IDENTITY]);
        for k in 0..160 {
            let leg = k / 40;
            let s = match k % 40 {
                39 if leg < 3 => turn(if leg % 2 == 0 { -1.0 } else { 1.0 }),
                _ => step,
            };
            truth.push(truth[k].mul(&s));
            let mut st = s;
            st.t = st.t.map(|v| v * stretch[leg]);
            odo.push(odo[k].mul(&st));
        }
        let mut landmarks = Vec::new();
        for i in 0..20 {
            let tree = [2.0 * i as f64, -6.0 + 4.0 * (i % 4) as f64 + 1.0, 1.0];
            let obs: Vec<PointObs> = truth
                .iter()
                .enumerate()
                .filter(|(_, p)| crate::math::norm(sub(p.t, tree)) < 8.0)
                .map(|(k, p)| PointObs {
                    k,
                    q: p.inv().apply(tree),
                    w: [[1e4, 0.0], [0.0, 1e4]],
                    cal: None,
                })
                .collect();
            landmarks.push(Landmark { obs, prior: None });
        }
        (truth, odo, landmarks)
    }

    /// The odometry's steps 0.5 % long: trunks seen from keyframes metres apart find the
    /// scale, and the far end comes back; without the scale unknown it stays out.
    #[test]
    fn trunks_find_the_scale() {
        let (truth, odo, landmarks) = stretched_walk([1.005; 4]);
        let plain = GraphConfig::default();
        let edges = odometry_edges(&odo, &plain);
        assert!(edges.iter().all(|e| e.odo));
        let x = solve_from(&odo, &odo, &edges, &landmarks, &plain);
        let end = |x: &[Pose]| apart(&x[39], &truth[39]);
        assert!(end(&odo) > 0.15, "{}", end(&odo));
        let with = GraphConfig {
            scale: Some(ScaleConfig::default()),
            ..plain
        };
        let s = solve_cal(&odo, &odo, &[], &edges, &landmarks, &[], &with);
        let sc = s.scale.expect("a scale");
        assert_eq!(sc.s.len(), 1);
        let want = 1.0 / 1.005 - 1.0;
        assert!((sc.s[0] - want).abs() < 2e-4, "{:?} against {want}", sc.s);
        assert!(sc.sd[0] > 0.0 && sc.sd[0] < 0.003, "{:?}", sc.sd);
        assert!(
            end(&s.poses) < end(&x) / 3.0,
            "{} {}",
            end(&s.poses),
            end(&x)
        );
        assert!(last_scale().is_some_and(|l| l.s == sc.s));
    }

    /// With the odometry alone the scale stays at zero, and its sigma is the prior's.
    #[test]
    fn odometry_alone_keeps_the_scale() {
        let (_, odo, _) = stretched_walk([1.005; 4]);
        let cfg = GraphConfig {
            scale: Some(ScaleConfig::default()),
            ..GraphConfig::default()
        };
        let edges = odometry_edges(&odo, &cfg);
        let s = solve_cal(&odo, &odo, &[], &edges, &[], &[], &cfg);
        let sc = s.scale.unwrap();
        assert!(sc.s[0].abs() < 1e-9, "{:?}", sc.s);
        assert!((sc.sd[0] - 0.02).abs() < 1e-4, "{:?}", sc.sd);
        let moved = s
            .poses
            .iter()
            .zip(&odo)
            .map(|(a, b)| apart(a, b))
            .fold(0.0, f64::max);
        assert!(moved < 1e-6, "{moved}");
        // Off, nothing is solved or kept.
        let s = solve_cal(&odo, &odo, &[], &edges, &[], &[], &GraphConfig::default());
        assert!(s.scale.is_none() && last_scale().is_none());
    }

    /// A scale that changes along the path: segments of 40 m, loosely tied, find each leg's.
    #[test]
    fn segments_follow_a_changing_scale() {
        let stretch = [1.006, 1.002, 0.998, 0.994];
        let (_, odo, landmarks) = stretched_walk(stretch);
        let cfg = GraphConfig {
            scale: Some(ScaleConfig {
                segment: 40.0,
                walk: 0.01,
                ..ScaleConfig::default()
            }),
            ..GraphConfig::default()
        };
        let edges = odometry_edges(&odo, &cfg);
        let s = solve_cal(&odo, &odo, &[], &edges, &landmarks, &[], &cfg);
        let sc = s.scale.unwrap();
        assert!(sc.s.len() >= 4, "{:?}", sc.from);
        // Each leg's middle segment against the stretch it had.
        for (leg, f) in stretch.iter().enumerate() {
            let at = 40.0 * leg as f64 + 20.0;
            let j = sc.from.iter().rposition(|v| *v <= at).unwrap();
            let want = 1.0 / f - 1.0;
            assert!(
                (sc.s[j] - want).abs() < 1.5e-3,
                "leg {leg}: {} against {want} ({:?})",
                sc.s[j],
                sc.s
            );
        }
    }
}
