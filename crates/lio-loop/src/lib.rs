//! lio-loop: redetection for FAST-LIO's odometry.
//!
//! FAST-LIO matches every scan to one map and never corrects the past, so drift stays in: when
//! the sensor returns to a place a metre out, the new points are laid beside the old ones.
//! This crate adds the missing step. The odometry already says roughly where the sensor is and
//! holds roll and pitch, so a place seen before is looked for only near where it should be:
//!
//! 1. [`keyframe`]: every metre, the last second of points as a keyframe.
//! 2. [`candidates`]: for each keyframe, the older keyframes the odometry puts nearby, at the
//!    same height, with a radius that grows with the distance travelled since.
//! 3. [`register`]: a search over shift and heading in that window, then a point-to-plane fit.
//! 4. [`accept`]: a redetection is kept when a neighbouring keyframe found the same
//!    correction by itself.
//! 5. [`graph`]: a pose graph of the odometry, the redetections and the odometry's roll and
//!    pitch, which moves the whole path.
//!
//! [`anchor`] is a second pass with the trees found in the first pass's cloud: each trunk is a
//! landmark that all its sightings must agree on.
//!
//! The fits run on Pipefitter (one scalable node); everything else is a pure function of the
//! keyframes, so a run gives the same result every time.

pub mod anchor;
pub mod constellation;
pub mod graph;
pub mod imu;
pub mod keyframe;
pub mod math;
pub mod overlap;
pub mod register;
pub mod session;
pub mod terrain;
pub mod wide;
pub mod window;

use std::sync::{Arc, OnceLock};

use keyframe::Keyframe;
use math::{Pose, mul, norm, sub, transpose};
use pipefitter::{Node, NodeContext, Pipefitter, PipefitterConfig, PipelineGraphBuilder, anchor};
use register::{Match, RegisterConfig, Target, Window, register};

/// Which pairs of keyframes are searched ([`opposite`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ways {
    All,
    /// The pairs travelled in opposite directions are left out.
    NoOpposite,
    /// Only those are searched.
    OnlyOpposite,
}

#[derive(Clone, Copy, Debug)]
pub struct LoopConfig {
    /// An older keyframe is tried only after this much travel since it (m).
    pub min_travel: f64,
    /// Drift allowed for in the search: `drift0 + drift1 × travel since`, at most `drift_max` (m).
    pub drift0: f64,
    pub drift1: f64,
    pub drift_max: f64,
    /// Two keyframes can see the same place from this far apart (m).
    pub reach: f64,
    /// Height difference allowed: `height0 + height1 × travel since` (m).
    pub height0: f64,
    pub height1: f64,
    /// Heading drift allowed for: `yaw0 + yaw1 × travel since`, at most `yaw_max` (rad).
    pub yaw0: f64,
    pub yaw1: f64,
    pub yaw_max: f64,
    /// Older keyframes are taken at every n-th one, so old maps are shared between searches.
    pub target_stride: usize,
    /// Old passes tried a keyframe.
    pub passes: usize,
    /// Which pairs of keyframes are searched, by the directions of travel at the two.
    pub ways: Ways,
    /// A fit is kept from this many agreeing points, or from `few_inliers` of them when they
    /// are `min_share` of the keyframe's points (a keyframe that sees little, as on a bench),
    pub min_inliers: usize,
    pub few_inliers: usize,
    pub min_share: f64,
    /// whatever its count, with at least this share of the keyframe's points agreeing (0: not
    /// asked). Two passes in opposite directions can agree on points enough and yet share only
    /// a few in a hundred: such a fit is thin, and its error is not shown by its RMS,
    pub least_share: f64,
    /// with this share of the points that have an old surface near them agreeing,
    pub min_agree: f64,
    /// with the weakest direction held at least this firmly,
    pub min_hold: f64,
    /// at most this RMS (m).
    pub max_rms: f64,
    /// A neighbour within this many keyframes must give the same correction within these.
    pub agree_within: usize,
    pub agree_shift: f64,
    pub agree_turn: f64,
    /// and, unless 0, have matched an old keyframe within this many of this one's
    /// ([`overlap`]: with several old passes a keyframe, a neighbour's match to another pass
    /// confirms nothing).
    pub agree_pair: usize,
    /// Scale of a redetection's information: metres of surface noise a point.
    pub loop_sigma: f64,
    /// A redetection says nothing on tilt (roll and pitch): its place and heading count as
    /// measured at the tilt it found, whatever tilt the solve gives the keyframe ([`no_tilt`]).
    pub tilt_free: bool,
    /// A fit that tips the keyframe's cloud by more than this against the odometry (rad; 0: not
    /// asked) is refused. The solve holds every keyframe's tilt near the odometry's, so a large
    /// tilt cannot be given and comes out as a shift.
    pub max_tilt: f64,
    /// A redetection that a range error of a metre, the same in both passes, would shift by more
    /// than this many metres says nothing in that direction ([`no_slide`]; 0: off).
    pub slide_free: f64,
    /// A kept redetection is dropped after the first solve above this χ².
    pub max_chi2: f64,
    pub register: RegisterConfig,
    pub graph: graph::GraphConfig,
    /// Worker threads for the fits (0: all).
    pub threads: usize,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            min_travel: 15.0,
            drift0: 1.0,
            drift1: 0.01,
            drift_max: 8.0,
            reach: 3.0,
            height0: 1.0,
            height1: 0.002,
            yaw0: 2f64.to_radians(),
            yaw1: 0.01f64.to_radians(),
            yaw_max: 8f64.to_radians(),
            target_stride: 3,
            passes: 2,
            ways: Ways::All,
            min_inliers: 800,
            few_inliers: 300,
            min_share: 0.25,
            least_share: 0.0,
            min_agree: 0.8,
            min_hold: 0.03,
            max_rms: 0.05,
            agree_within: 3,
            agree_shift: 0.2,
            agree_turn: 1f64.to_radians(),
            agree_pair: 0,
            loop_sigma: 0.03,
            tilt_free: false,
            max_tilt: 0.0,
            slide_free: 0.0,
            max_chi2: 30.0,
            register: RegisterConfig::default(),
            graph: graph::GraphConfig::default(),
            threads: 0,
        }
    }
}

/// One search to run: keyframe `i` against the old map at keyframe `j`.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub i: usize,
    pub j: usize,
    pub window: Window,
}

/// The level direction of travel at keyframe `i`, from the keyframe before it to the one after;
/// None where the sensor moved less than 0.3 m between the two.
fn heading(kfs: &[Keyframe], i: usize) -> Option<[f64; 2]> {
    let a = kfs[i.saturating_sub(1)].pose.t;
    let b = kfs[(i + 1).min(kfs.len() - 1)].pose.t;
    let d = [b[0] - a[0], b[1] - a[1]];
    let n = d[0].hypot(d[1]);
    (n >= 0.3).then(|| [d[0] / n, d[1] / n])
}

/// Whether keyframes `i` and `j` were passed in opposite directions: more than 120° apart.
pub fn opposite(kfs: &[Keyframe], i: usize, j: usize) -> bool {
    match (heading(kfs, i), heading(kfs, j)) {
        (Some(a), Some(b)) => a[0] * b[0] + a[1] * b[1] < -0.5,
        _ => false,
    }
}

/// The searches worth running, from the odometry alone.
pub fn candidates(kfs: &[Keyframe], cfg: &LoopConfig) -> Vec<Job> {
    let stride = cfg.target_stride.max(1);
    let mut jobs = Vec::new();
    for (i, k) in kfs.iter().enumerate() {
        // (pass's best distance, j, window) for each run of neighbouring old keyframes.
        let mut passes: Vec<(f64, usize, Window)> = Vec::new();
        let mut last_j = usize::MAX;
        for j in (0..i).step_by(stride) {
            let o = &kfs[j];
            let gap = k.travel - o.travel;
            if gap < cfg.min_travel {
                break;
            }
            let drift = (cfg.drift0 + cfg.drift1 * gap).min(cfg.drift_max);
            let d = sub(k.pose.t, o.pose.t);
            let flat = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let high = cfg.height0 + cfg.height1 * gap;
            if flat > cfg.reach + drift || d[2].abs() > high {
                continue;
            }
            let window = Window {
                xy: drift,
                z: high.min(1.2),
                yaw: (cfg.yaw0 + cfg.yaw1 * gap).min(cfg.yaw_max),
            };
            if last_j != usize::MAX && j - last_j <= 2 * stride {
                let p = passes.last_mut().unwrap();
                if flat < p.0 {
                    *p = (flat, j, window);
                }
            } else {
                passes.push((flat, j, window));
            }
            last_j = j;
        }
        passes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, j, window) in passes.into_iter().take(cfg.passes) {
            jobs.push(Job { i, j, window });
        }
    }
    match cfg.ways {
        Ways::All => {}
        Ways::NoOpposite => jobs.retain(|b| !opposite(kfs, b.i, b.j)),
        Ways::OnlyOpposite => jobs.retain(|b| opposite(kfs, b.i, b.j)),
    }
    jobs
}

struct Shared {
    kfs: Arc<Vec<Keyframe>>,
    targets: Vec<OnceLock<Target>>,
    cfg: RegisterConfig,
}

struct RegisterNode(Arc<Shared>);

impl Node for RegisterNode {
    type Input = Job;
    type Output = Match;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(
        &self,
        _state: &mut (),
        job: Job,
        ctx: &mut NodeContext<Match, String>,
    ) -> Result<(), String> {
        let s = &self.0;
        let target = s.targets[job.j].get_or_init(|| Target::build(&s.kfs, job.j, &s.cfg));
        ctx.emit(register(&s.kfs, job.i, job.j, target, &job.window, &s.cfg));
        Ok(())
    }
}

/// Runs the searches on a Pipefitter pipeline; the results come back in the jobs' order.
pub fn run_jobs(
    kfs: Arc<Vec<Keyframe>>,
    jobs: &[Job],
    cfg: &LoopConfig,
) -> Result<Vec<Match>, String> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let threads = match cfg.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let shared = Arc::new(Shared {
        targets: (0..kfs.len()).map(|_| OnceLock::new()).collect(),
        kfs,
        cfg: cfg.register,
    });
    let mut builder = PipelineGraphBuilder::<Job, String>::new();
    let input = builder.input();
    let out = builder.add_node(input, anchor(RegisterNode(shared)).fixed_threads(threads));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(out))
        .map_err(|e| e.to_string())?;
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let feed = jobs.to_vec();
    let feeder = std::thread::spawn(move || {
        for job in feed {
            if sender.send(job).is_err() {
                break;
            }
        }
    });
    let mut got = Vec::with_capacity(jobs.len());
    while got.len() < jobs.len() {
        match receiver.recv() {
            Ok(m) => got.push(m),
            Err(e) => return Err(format!("pipeline output: {e:?}")),
        }
    }
    feeder.join().map_err(|_| "feeder panicked".to_string())?;
    pipefitter.shutdown();
    pipefitter.join().map_err(|e| e.to_string())?;
    got.sort_by_key(|m| (m.i, m.j));
    Ok(got)
}

/// Why a search's result was kept or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Kept,
    /// The fit is poor: too few points agree, too loosely, or a direction is not held.
    PoorFit,
    /// No neighbouring keyframe found the same correction.
    Alone,
    /// Left out on request.
    Withheld,
    /// Dropped after the first solve: it disagrees with the rest.
    Outlier,
}

/// Fits that pass by themselves and are confirmed by a neighbour.
pub fn accept(kfs: &[Keyframe], matches: &[Match], cfg: &LoopConfig) -> Vec<Verdict> {
    let good: Vec<bool> = matches
        .iter()
        .map(|m| {
            (m.inliers >= cfg.min_inliers
                || (m.inliers >= cfg.few_inliers && m.share >= cfg.min_share))
                && m.share >= cfg.least_share
                && m.inliers as f64 >= cfg.min_agree * m.matched as f64
                && m.hold >= cfg.min_hold
                && m.rms <= cfg.max_rms
                && (cfg.max_tilt == 0.0 || tilt(&m.fix.r) <= cfg.max_tilt)
        })
        .collect();
    matches
        .iter()
        .enumerate()
        .map(|(a, m)| {
            if !good[a] {
                return Verdict::PoorFit;
            }
            let p = kfs[m.i].pose.t;
            let here = m.fix.apply(p);
            let confirmed = matches.iter().enumerate().any(|(b, o)| {
                good[b]
                    && o.i != m.i
                    && o.i.abs_diff(m.i) <= cfg.agree_within
                    && (cfg.agree_pair == 0 || o.j.abs_diff(m.j) <= cfg.agree_pair)
                    && norm(sub(o.fix.apply(p), here)) <= cfg.agree_shift
                    && Pose {
                        r: mul(&m.fix.r, &transpose(&o.fix.r)),
                        t: [0.0; 3],
                    }
                    .angle()
                        <= cfg.agree_turn
            });
            if confirmed {
                Verdict::Kept
            } else {
                Verdict::Alone
            }
        })
        .collect()
}

/// How far the rotation `r` tips the vertical (rad): its heading has no part in it.
pub fn tilt(r: &math::M3) -> f64 {
    r[0][2].hypot(r[1][2]).atan2(r[2][2])
}

/// The information `m` without its say in the direction `d` (a pose change, rotation then
/// shift): moving the pose by any amount along `d` then costs nothing.
pub fn no_slide(m: &math::M6, d: &math::V6) -> math::M6 {
    let md: math::V6 = m.map(|row| (0..6).map(|k| row[k] * d[k]).sum());
    let s: f64 = (0..6).map(|k| d[k] * md[k]).sum();
    if s <= 1e-12 {
        return *m;
    }
    let mut out = *m;
    for (x, row) in out.iter_mut().enumerate() {
        for (y, v) in row.iter_mut().enumerate() {
            *v -= md[x] * md[y] / s;
        }
    }
    out
}

/// The information `m` (in the keyframe's frame: rotation, then shift) with the two tilts, the
/// turns about the world's level axes, integrated out: what it says of the rest when the tilt is
/// free. `r` is the keyframe's rotation in the world.
pub fn no_tilt(m: &math::M6, r: &math::M3) -> math::M6 {
    // The level axes in the keyframe's frame, and m times them.
    let axes = [r[0], r[1]];
    let mt = axes.map(|a| {
        let mut v = [0.0; 6];
        for (x, row) in m.iter().enumerate() {
            v[x] = (0..3).map(|k| row[k] * a[k]).sum();
        }
        v
    });
    let on = |a: &math::V3, v: &math::V6| (0..3).map(|k| a[k] * v[k]).sum::<f64>();
    let c = [
        [on(&axes[0], &mt[0]), on(&axes[0], &mt[1])],
        [on(&axes[1], &mt[0]), on(&axes[1], &mt[1])],
    ];
    let Some(ci) = graph::inv2(&c) else {
        return *m;
    };
    let mut out = *m;
    for (x, row) in out.iter_mut().enumerate() {
        for (y, v) in row.iter_mut().enumerate() {
            for a in 0..2 {
                for b in 0..2 {
                    *v -= mt[a][x] * ci[a][b] * mt[b][y];
                }
            }
        }
    }
    out
}

/// The graph edge of a kept redetection.
pub fn loop_edge(kfs: &[Keyframe], m: &Match, cfg: &LoopConfig) -> graph::Edge {
    let z = kfs[m.j].pose.inv().mul(&m.fix.mul(&kfs[m.i].pose));
    let mut info = m.info;
    if cfg.tilt_free {
        info = no_tilt(&info, &mul(&m.fix.r, &kfs[m.i].pose.r));
    }
    if cfg.slide_free > 0.0 && norm([m.slide[3], m.slide[4], m.slide[5]]) > cfg.slide_free {
        info = no_slide(&info, &m.slide);
    }
    let s = 1.0 / (cfg.loop_sigma * cfg.loop_sigma);
    for row in &mut info {
        for v in row {
            *v *= s;
        }
    }
    graph::Edge {
        a: m.j,
        b: m.i,
        z,
        info,
        odo: false,
    }
}

/// The graph's edges: the odometry between neighbours and the kept redetections.
pub fn kept_edges(
    kfs: &[Keyframe],
    matches: &[Match],
    verdicts: &[Verdict],
    cfg: &LoopConfig,
) -> Vec<graph::Edge> {
    let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let mut edges = graph::odometry_edges(&odo, &cfg.graph);
    for (v, m) in verdicts.iter().zip(matches) {
        if *v == Verdict::Kept {
            edges.push(loop_edge(kfs, m, cfg));
        }
    }
    edges
}

pub struct Solution {
    pub poses: Vec<Pose>,
    pub verdicts: Vec<Verdict>,
}

/// Accepts, solves, drops what disagrees and solves again.
pub fn solve(
    kfs: &[Keyframe],
    matches: &[Match],
    withheld: &dyn Fn(&Match) -> bool,
    cfg: &LoopConfig,
) -> Solution {
    let mut verdicts = accept(kfs, matches, cfg);
    for (v, m) in verdicts.iter_mut().zip(matches) {
        if *v == Verdict::Kept && withheld(m) {
            *v = Verdict::Withheld;
        }
    }
    let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let chain = graph::odometry_edges(&odo, &cfg.graph);
    let run = |verdicts: &[Verdict]| {
        let mut edges = chain.clone();
        for (v, m) in verdicts.iter().zip(matches) {
            if *v == Verdict::Kept {
                edges.push(loop_edge(kfs, m, cfg));
            }
        }
        graph::solve(&odo, &edges, &cfg.graph)
    };
    let mut poses = run(&verdicts);
    let mut dropped = false;
    for (v, m) in verdicts.iter_mut().zip(matches) {
        if *v == Verdict::Kept && graph::chi2(&loop_edge(kfs, m, cfg), &poses) > cfg.max_chi2 {
            *v = Verdict::Outlier;
            dropped = true;
        }
    }
    if dropped {
        poses = run(&verdicts);
    }
    Solution { poses, verdicts }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_share_refuses_thin_fits_however_many_points_agree() {
        let kfs: Vec<Keyframe> = (0..4)
            .map(|k| Keyframe {
                id: k,
                t: f64::from(k),
                travel: f64::from(k),
                pose: Pose::IDENTITY,
                points: Vec::new(),
            })
            .collect();
        let fit = |i: usize, share: f64| Match {
            i,
            j: 0,
            fix: Pose::IDENTITY,
            coarse: 0.5,
            share,
            matched: (16000.0 * share) as usize,
            inliers: (15000.0 * share) as usize,
            rms: 0.03,
            hold: 0.1,
            info: [[0.0; 6]; 6],
            slide: [0.0; 6],
        };
        let fits = [fit(1, 0.08), fit(2, 0.30), fit(3, 0.30)];
        let plain = LoopConfig::default();
        let asked = LoopConfig {
            least_share: 0.2,
            ..plain
        };
        assert_eq!(accept(&kfs, &fits, &plain), [Verdict::Kept; 3]);
        assert_eq!(
            accept(&kfs, &fits, &asked),
            [Verdict::PoorFit, Verdict::Kept, Verdict::Kept]
        );
    }

    #[test]
    fn a_fit_that_tips_the_cloud_too_far_is_refused_on_request() {
        let kfs: Vec<Keyframe> = (0..3)
            .map(|k| Keyframe {
                id: k,
                t: f64::from(k),
                travel: f64::from(k),
                pose: Pose::IDENTITY,
                points: Vec::new(),
            })
            .collect();
        let fit = |i: usize, turn: math::V3| Match {
            i,
            j: 0,
            fix: Pose {
                r: math::exp(turn.map(f64::to_radians)),
                t: [0.0; 3],
            },
            coarse: 0.5,
            share: 0.3,
            matched: 3100,
            inliers: 3000,
            rms: 0.03,
            hold: 0.1,
            info: [[0.0; 6]; 6],
            slide: [0.0; 6],
        };
        // The same heading, 0.8 deg: only the tilt is asked.
        let fits = [fit(1, [0.1, 0.1, 0.8]), fit(2, [0.4, -0.4, 0.8])];
        let plain = LoopConfig::default();
        let asked = LoopConfig {
            max_tilt: 0.4f64.to_radians(),
            agree_within: 0,
            ..plain
        };
        assert_eq!(accept(&kfs, &fits, &plain), [Verdict::Kept; 2]);
        assert_eq!(
            accept(&kfs, &fits, &asked),
            [Verdict::Alone, Verdict::PoorFit]
        );
    }

    #[test]
    fn no_slide_takes_the_say_in_one_direction_only() {
        let mut m = [[0.0; 6]; 6];
        for k in 0..40 {
            let f = f64::from(k);
            let j = [1.3, 2.1, 0.7, 3.3, 1.9, 2.7].map(|w| (f * w + w).sin());
            for x in 0..6 {
                for y in 0..6 {
                    m[x][y] += j[x] * j[y];
                }
            }
        }
        let d = [0.1, 0.0, -0.2, 1.5, 0.3, 0.0];
        let free = no_slide(&m, &d);
        let on = |m: &math::M6, a: &math::V6, b: &math::V6| -> f64 {
            (0..6)
                .flat_map(|x| (0..6).map(move |y| (x, y)))
                .map(|(x, y)| a[x] * m[x][y] * b[y])
                .sum()
        };
        assert!(on(&free, &d, &d).abs() < 1e-9 * on(&m, &d, &d));
        // A direction the match holds independently of d keeps all its weight.
        let mut e = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let part = on(&m, &d, &e) / on(&m, &d, &d);
        for (v, w) in e.iter_mut().zip(d) {
            *v -= part * w;
        }
        assert!((on(&free, &e, &e) / on(&m, &e, &e) - 1.0).abs() < 1e-9);
    }

    /// A match of points metres above the sensor that finds the clouds tipped by 1 degree: with
    /// the keyframe's tilt held where it was, the match's own weight turns the tilt into a shift.
    #[test]
    fn a_tilt_refused_becomes_a_shift_unless_the_tilt_is_free() {
        let r = math::exp([0.3, -0.2, 1.1]);
        let to_body = transpose(&r);
        let mut info = [[0.0; 6]; 6];
        let mut n = 0.0;
        for i in 0..600 {
            let f = f64::from(i);
            let p = [
                8.0 * (f * 0.7).sin(),
                8.0 * (f * 1.3).cos(),
                2.0 + (f * 0.37) % 6.0,
            ];
            let s = [(f * 2.1).sin(), (f * 2.1).cos(), 0.3 * (f * 0.9).sin()];
            let (p, s) = (math::apply(&to_body, p), math::apply(&to_body, s));
            let a = math::cross(p, s);
            let j = [a[0], a[1], a[2], s[0], s[1], s[2]];
            for x in 0..6 {
                for y in 0..6 {
                    info[x][y] += j[x] * j[y];
                }
            }
            n += 1.0;
        }
        info.iter_mut().flatten().for_each(|v| *v /= n);
        // The shift that costs least when the tilt stays 1 degree off what the match found.
        let tilt = math::apply(&to_body, [1f64.to_radians(), 0.0, 0.0]);
        let shift = |m: &math::M6| {
            let (mut h, mut g) = ([[0.0; 6]; 6], [0.0; 6]);
            for x in 0..3 {
                h[x][x] = 1.0;
                for y in 0..3 {
                    h[x + 3][y + 3] = m[x + 3][y + 3];
                    g[x + 3] -= m[x + 3][y] * tilt[y];
                }
            }
            let d = math::solve6(&h, &g).unwrap();
            norm([d[3], d[4], d[5]])
        };
        assert!(shift(&info) > 0.05, "{}", shift(&info));
        let free = no_tilt(&info, &r);
        assert!(shift(&free) < 1e-6, "{}", shift(&free));
        // It still holds place and heading.
        let yaw = math::apply(&to_body, [0.0, 0.0, 1.0]);
        let v = [yaw[0], yaw[1], yaw[2], 0.0, 0.0, 0.0];
        let held: f64 = (0..6)
            .flat_map(|x| (0..6).map(move |y| (x, y)))
            .map(|(x, y)| v[x] * free[x][y] * v[y])
            .sum();
        assert!(held > 1.0, "{held}");
    }
}
