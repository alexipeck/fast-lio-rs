//! Windows: the trunks over stretches of the path longer than a keyframe (`--window`).
//!
//! A keyframe's piece of a trunk is a second of returns from one side: it holds the keyframe
//! across the line of sight and little else, and the solve holds every keyframe's roll and pitch
//! to the odometry's ([`crate::graph::GraphConfig::level`]). Where the odometry's tilt wanders
//! (JT128 flight-1: 0 → 4.8 → 0° over the flight), every trunk seen in a stretch of the path
//! leans with that stretch's tilt error, and nothing in a keyframe's piece says so. Over a window
//! of tens of seconds the sensor moves round a trunk: its returns, laid together at the path, give
//! the trunk's centre in each half-metre slice and so its axis, where it stands at breast height
//! and how it leans. The same trunk seen in another window leans with that window's error.
//!
//! 1. [`windows`]: the windows, `length` s long, each starting half a window after the one before.
//! 2. [`measure`]: each window's view of each trunk ([`Stem`]): the returns each keyframe found on
//!    the trunk in each slice (as [`crate::anchor::fits`] finds them), laid together at the path,
//!    a circle of the tree's radius fitted in each slice, and a straight axis through the slices.
//!    A stem is all the correction needs of a window's trunk, so another fitter (a partial-trunk
//!    Arbor) can stand in for this one ([`read_stems`], `--window-stems`).
//! 3. [`solve`]: each window's correction ([`Correction`]: a shift, a turn about the vertical and
//!    a tilt) and each tree's own centre and lean, by least squares over every stem (Huber): the
//!    tilt from the stems' leans, then the shift and turn from their centres with the tilt's
//!    lever taken out. A tree seen in one window says nothing of that window's correction (its own
//!    lean takes it up) unless the trees are taken to stand straight on average
//!    (`lean_prior`); seen in several it says how they differ. The correction at the path's start
//!    (carried back from the first two windows) is held at zero, as keyframe 0 is: the
//!    corrections are of the path's wander from its start.
//! 4. [`Priors`]: each keyframe's pose held to where the corrections of the windows about it put
//!    it (interpolated between the windows' middles), each window's information shared out among
//!    its keyframes: a factor in the pose graph ([`crate::graph::GraphConfig::window`]), with
//!    the parts asked for (tilt by default; the trunks' landmarks already hold shift and heading).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::ops::Range;
use std::path::Path;

use crate::anchor::{
    AnchorConfig, Group, SLICES, Sight, Tree, arc, fit_fixed, in_parallel, median, sights,
    slice_mid, slices, straight,
};
use crate::graph::inv2;
use crate::keyframe::Keyframe;
use crate::math::{M3, M6, Pose, V3, exp, log, mul, transpose};

type P2 = [f64; 2];

#[derive(Clone, Copy, Debug)]
pub struct WindowConfig {
    /// A window's length (s); each starts half a window after the one before.
    pub length: f64,
    /// A slice of a window's trunk needs this many returns on the circle,
    pub min_points: usize,
    /// a stem this many slices,
    pub min_slices: usize,
    /// spanning this much height (m, slice middles),
    pub min_span: f64,
    /// and a lean of at most this (rad).
    pub max_lean: f64,
    /// A slice's centre is trusted to this at best (m).
    pub floor: f64,
    /// Each tree's lean held about upright to this (rad); 0: free, and only how the windows'
    /// tilts differ is measured.
    pub lean_prior: f64,
    /// Stems further off than this many sigmas count less (Huber).
    pub huber: f64,
    /// A window is measured with this many stems of trees seen in another window too (with
    /// `lean_prior`, any stems).
    pub min_trees: usize,
    /// Which parts of the correction hold the keyframes: the tilt (roll and pitch), the
    /// heading, the horizontal shift.
    pub tilt: bool,
    pub heading: bool,
    pub shift: bool,
    /// The information of every window's correction is multiplied by this.
    pub weight: f64,
    /// Each keyframe's height held to where the path measured on put it, to this (m; 0: off).
    /// The odometry's steps are in each keyframe's own frame: where its tilt is corrected and
    /// its place was right (FAST-LIO's height closes where its tilt wanders), the steps tilt with
    /// it and would bend the path up or down.
    pub height: f64,
    /// Measure and solve this many times, each at the poses the one before arrived at.
    pub rounds: usize,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            length: 60.0,
            min_points: 40,
            min_slices: 3,
            min_span: 1.0,
            max_lean: 15f64.to_radians(),
            floor: 0.005,
            lean_prior: 0.0,
            huber: 3.0,
            min_trees: 3,
            tilt: true,
            heading: false,
            shift: false,
            weight: 1.0,
            height: 0.0,
            rounds: 1,
        }
    }
}

/// A stretch of the path: the keyframes `ks`, from `t0` to `t1` (s, sensor clock).
#[derive(Clone, Debug)]
pub struct Window {
    pub t0: f64,
    pub t1: f64,
    pub ks: Range<usize>,
}

impl Window {
    pub fn mid(&self) -> f64 {
        0.5 * (self.t0 + self.t1)
    }
}

/// The windows over the keyframes, `length` s long, half a window apart; the last ends at the
/// last keyframe.
pub fn windows(kfs: &[Keyframe], length: f64) -> Vec<Window> {
    let (Some(first), Some(last)) = (kfs.first(), kfs.last()) else {
        return Vec::new();
    };
    let (a, b) = (first.t, last.t);
    let step = 0.5 * length;
    let n = if b - a <= length {
        1
    } else {
        ((b - a - length) / step).ceil() as usize + 1
    };
    (0..n)
        .map(|j| {
            let (t0, t1) = if j + 1 == n && n > 1 {
                (b - length, b)
            } else {
                (a + j as f64 * step, (a + j as f64 * step + length).min(b))
            };
            window_of(kfs, t0, t1)
        })
        .collect()
}

/// The window from `t0` to `t1`, with the keyframes in it.
pub fn window_of(kfs: &[Keyframe], t0: f64, t1: f64) -> Window {
    let lo = kfs.partition_point(|k| k.t < t0 - 1e-6);
    let hi = kfs.partition_point(|k| k.t <= t1 + 1e-6);
    Window {
        t0,
        t1,
        ks: lo..hi.max(lo),
    }
}

/// One window's view of one trunk, in the world of the path it was measured on: where the
/// axis stands at breast height (`c`, at height `z`), how it leans (`a`, metres across per metre
/// up), and their covariance (`cov`, in the order cx cy ax ay); and where the sensor was
/// (`sensor`, the mean over the returns), about which the window's tilt turns the trunk.
#[derive(Clone, Debug)]
pub struct Stem {
    pub window: usize,
    /// Index into the tree list.
    pub tree: usize,
    pub sensor: V3,
    pub z: f64,
    pub c: P2,
    pub a: P2,
    pub cov: [[f64; 4]; 4],
    pub slices: usize,
    pub points: usize,
}

/// One keyframe's piece of one trunk, as [`crate::anchor::fits`] finds it: in each slice, the
/// trunk's returns (in the world, at the poses given) and the centre found from them.
struct Piece {
    k: usize,
    tree: usize,
    on: [Vec<P2>; SLICES],
    c: [Option<P2>; SLICES],
}

fn pieces(
    groups: &[Group],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    poses: &[Pose],
    cfg: &AnchorConfig,
) -> Vec<Piece> {
    in_parallel(groups, |g| {
        let (tree, pose) = (&trees[g.tree], &poses[g.k]);
        let sensor = [pose.t[0], pose.t[1]];
        let found: Vec<Vec<Sight>> = slices(g, tree, pose)
            .iter()
            .enumerate()
            .map(|(s, p)| sights(p, radius[g.tree][s], sensor, [tree.x, tree.y], cfg))
            .collect();
        let z: Vec<f64> = (0..SLICES).map(|s| slice_mid(tree, s)).collect();
        let pick: Vec<Option<usize>> = if cfg.straight_slices == 0 {
            found.iter().map(|l| (!l.is_empty()).then_some(0)).collect()
        } else {
            straight(&found, &z, cfg)
        };
        let mut piece = Piece {
            k: g.k,
            tree: g.tree,
            on: Default::default(),
            c: [None; SLICES],
        };
        for (s, i) in pick.iter().enumerate() {
            if let Some(f) = i.map(|i| &found[s][i]).or(found[s].first()) {
                piece.on[s] = f.on.clone();
                piece.c[s] = Some(f.c);
            }
        }
        piece
    })
}

/// Every window's view of every trunk it saw ([`Stem`]), at the poses given.
pub fn measure(
    groups: &[Group],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    poses: &[Pose],
    wins: &[Window],
    wcfg: &WindowConfig,
    cfg: &AnchorConfig,
) -> Vec<Stem> {
    let all = pieces(groups, trees, radius, poses, cfg);
    let mut by_tree: BTreeMap<usize, Vec<&Piece>> = BTreeMap::new();
    for p in &all {
        by_tree.entry(p.tree).or_default().push(p);
    }
    let work: Vec<(usize, usize)> = (0..wins.len())
        .flat_map(|w| by_tree.keys().map(move |&t| (w, t)))
        .collect();
    let found = in_parallel(&work, |&(w, t)| {
        let list: Vec<&Piece> = by_tree[&t]
            .iter()
            .filter(|p| wins[w].ks.contains(&p.k))
            .copied()
            .collect();
        stem(w, t, &list, &trees[t], &radius[t], poses, wcfg, cfg)
    });
    found.into_iter().flatten().collect()
}

#[allow(clippy::too_many_arguments)]
fn stem(
    window: usize,
    t: usize,
    list: &[&Piece],
    tree: &Tree,
    radius: &[f64; SLICES],
    poses: &[Pose],
    wcfg: &WindowConfig,
    cfg: &AnchorConfig,
) -> Option<Stem> {
    if list.is_empty() {
        return None;
    }
    let (mut sensor, mut weight) = ([0.0; 3], 0.0);
    // Each slice: (height above breast height, centre, variance).
    let mut rows: Vec<(f64, P2, f64)> = Vec::new();
    let mut points = 0;
    for s in 0..SLICES {
        let mut laid: Vec<P2> = Vec::new();
        let (mut start, mut n) = ([0.0; 2], 0.0);
        for p in list {
            if let Some(c) = p.c[s] {
                laid.extend_from_slice(&p.on[s]);
                start = [start[0] + c[0], start[1] + c[1]];
                n += 1.0;
                let w = p.on[s].len() as f64;
                let at = poses[p.k].t;
                for (i, v) in at.iter().enumerate() {
                    sensor[i] += w * v;
                }
                weight += w;
            }
        }
        if laid.len() < wcfg.min_points || n == 0.0 {
            continue;
        }
        let start = [start[0] / n, start[1] / n];
        let Some((c, h, on, rms)) = fit_fixed(&laid, radius[s], start, 0.08, cfg.inlier) else {
            continue;
        };
        if on.len() < wcfg.min_points || arc(&on, c) < cfg.min_arc {
            continue;
        }
        let Some(hi) = inv2(&h) else { continue };
        let sigma = rms.max(cfg.sigma_point);
        let var = sigma * sigma * hi[0][0].max(hi[1][1]) + wcfg.floor * wcfg.floor;
        rows.push((slice_mid(tree, s) - tree.z, c, var));
        points += on.len();
    }
    if rows.len() < wcfg.min_slices || weight == 0.0 {
        return None;
    }
    let span = rows.last()?.0 - rows.first()?.0;
    if span < wcfg.min_span {
        return None;
    }
    // A straight axis, c(u) = c + a u (u: height above breast height), weighted.
    let (mut sw, mut su, mut suu) = (0.0, 0.0, 0.0);
    let (mut sc, mut suc) = ([0.0; 2], [0.0; 2]);
    for (u, c, var) in &rows {
        let w = 1.0 / var;
        sw += w;
        su += w * u;
        suu += w * u * u;
        for i in 0..2 {
            sc[i] += w * c[i];
            suc[i] += w * u * c[i];
        }
    }
    let det = sw * suu - su * su;
    if det <= 0.0 {
        return None;
    }
    let c0 = [
        (suu * sc[0] - su * suc[0]) / det,
        (suu * sc[1] - su * suc[1]) / det,
    ];
    let a = [
        (sw * suc[0] - su * sc[0]) / det,
        (sw * suc[1] - su * sc[1]) / det,
    ];
    if a[0].hypot(a[1]) > wcfg.max_lean.tan() {
        return None;
    }
    // The fit's covariance, raised by its own misfit where that is the larger.
    let mut chi2 = 0.0;
    for (u, c, var) in &rows {
        for i in 0..2 {
            chi2 += (c[i] - c0[i] - a[i] * u).powi(2) / var;
        }
    }
    let dof = (2 * rows.len()).saturating_sub(4).max(1) as f64;
    let f = (chi2 / dof).max(1.0);
    let (vcc, vca, vaa) = (f * suu / det, -f * su / det, f * sw / det);
    let mut cov = [[0.0; 4]; 4];
    for i in 0..2 {
        cov[i][i] = vcc;
        cov[i][i + 2] = vca;
        cov[i + 2][i] = vca;
        cov[i + 2][i + 2] = vaa;
    }
    Some(Stem {
        window,
        tree: t,
        sensor: sensor.map(|v| v / weight),
        z: tree.z,
        c: c0,
        a,
        cov,
        slices: rows.len(),
        points,
    })
}

/// A window's correction: the shift (`u[0..2]`, m), the turn about the vertical through the
/// window's middle (`u[2]`, rad) and the tilt (`u[3..5]`: the lean it takes out of the window's
/// trunks, metres across per metre up; the keyframes turn by `-u[4]` about the world's x and
/// `u[3]` about its y), with its covariance. `measured`: enough stems said it.
#[derive(Clone, Debug)]
pub struct Correction {
    pub u: [f64; 5],
    pub cov: [[f64; 5]; 5],
    pub stems: usize,
    /// Of `stems`, those whose tree was seen in another window too.
    pub shared: usize,
    pub measured: bool,
    /// Where the window's keyframes were when it was measured (mean, horizontal): the turn is
    /// about this.
    pub centre: P2,
}

impl Correction {
    /// The keyframes' turn (rad, about the world's x, y and z).
    pub fn turn(&self) -> V3 {
        [-self.u[4], self.u[3], self.u[2]]
    }

    /// The covariance of [`Correction::turn`].
    pub fn turn_cov(&self) -> M3 {
        // turn = T u: x = -u4, y = u3, z = u2.
        let map = [(4usize, -1.0), (3, 1.0), (2, 1.0)];
        let mut m = [[0.0; 3]; 3];
        for (i, (a, sa)) in map.iter().enumerate() {
            for (j, (b, sb)) in map.iter().enumerate() {
                m[i][j] = sa * sb * self.cov[*a][*b];
            }
        }
        m
    }
}

/// What [`solve`] says of its fit as a whole.
#[derive(Clone, Debug, Default)]
pub struct WindowFit {
    pub stems: usize,
    pub trees: usize,
    /// Trees seen in two windows or more.
    pub shared: usize,
    /// The stems' misfit (sigmas, median) and the factor the covariance was raised by.
    pub misfit: f64,
    pub scale: f64,
    /// Stems weighed down by the Huber.
    pub down: usize,
}

/// The windows' corrections from their stems, with each tree's centre and lean as unknowns
/// too (eliminated), by Gauss-Newton with Huber weights, in two parts. The tilt from the stems'
/// leans alone: the breast-height centres would say it too (a tilt turns a trunk about the
/// sensor, so its centre moves with the height below the sensor), but they carry the sightings'
/// biases along the line of sight, which that lever turns into degrees. Then the shift and the
/// heading from the centres, with that tilt's lever taken out. The correction at the path's
/// start (the line through the first two measured windows' middles, carried back to it) is held
/// at zero, as keyframe 0 is; with `lean_prior` 0 so is its tilt (only how the windows' tilts
/// differ is seen), otherwise each tree's lean is held about upright and the tilts are the
/// world's.
pub fn solve(
    stems: &[Stem],
    wins: &[Window],
    poses: &[Pose],
    wcfg: &WindowConfig,
) -> (Vec<Correction>, WindowFit) {
    let nw = wins.len();
    let mut by_tree: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, s) in stems.iter().enumerate() {
        by_tree.entry(s.tree).or_default().push(i);
    }
    let centres: Vec<P2> = wins
        .iter()
        .map(|w| {
            let n = w.ks.len().max(1) as f64;
            let (mut x, mut y) = (0.0, 0.0);
            for k in w.ks.clone() {
                x += poses[k].t[0];
                y += poses[k].t[1];
            }
            [x / n, y / n]
        })
        .collect();
    let windows_of_tree: HashMap<usize, usize> = by_tree
        .iter()
        .map(|(t, l)| {
            let mut w: Vec<usize> = l.iter().map(|&i| stems[i].window).collect();
            w.sort();
            w.dedup();
            (*t, w.len())
        })
        .collect();
    let mut count = vec![(0usize, 0usize); nw];
    for s in stems {
        count[s.window].0 += 1;
        if windows_of_tree[&s.tree] > 1 {
            count[s.window].1 += 1;
        }
    }
    let absolute = wcfg.lean_prior > 0.0;
    let measured: Vec<bool> = count
        .iter()
        .map(|&(n, shared)| (if absolute { n } else { shared }) >= wcfg.min_trees)
        .collect();
    // The measured windows fall in groups that trees seen in both tie together; how one group
    // stands to another is not seen. When the path's start is in the first group's first window
    // the group's correction at the start is held at zero (the line through its first two
    // windows' middles carried back to the start), as keyframe 0 is. Otherwise, and for every
    // later group, the group's mean correction is held at zero: one thin window's reading, or a
    // line carried far back, would set the whole group's level from its noise.
    let mut group: Vec<usize> = (0..nw).collect();
    fn root(g: &mut [usize], mut i: usize) -> usize {
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    for list in by_tree.values() {
        let mut ws: Vec<usize> = list
            .iter()
            .map(|&i| stems[i].window)
            .filter(|&w| measured[w])
            .collect();
        ws.sort();
        ws.dedup();
        for pair in ws.windows(2) {
            let (a, b) = (root(&mut group, pair[0]), root(&mut group, pair[1]));
            group[a.max(b)] = a.min(b);
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for w in (0..nw).filter(|&w| measured[w]) {
        let r = root(&mut group, w);
        groups.entry(r).or_default().push(w);
    }
    let start = wins.iter().map(|w| w.t0).fold(f64::INFINITY, f64::min);
    let mut gauges: Vec<Vec<(usize, f64)>> = Vec::new();
    for (k, list) in groups.values().enumerate() {
        let a = list[0];
        let at_start = wins[a].mid() - start <= 0.5 * (wins[a].t1 - wins[a].t0) + 1e-6;
        if k > 0 || !at_start || list.len() < 2 {
            let n = list.len() as f64;
            gauges.push(list.iter().map(|&w| (w, 1.0 / n)).collect());
            continue;
        }
        let b = list[1];
        let u = (start - wins[a].mid()) / (wins[b].mid() - wins[a].mid());
        gauges.push(vec![(a, 1.0 - u), (b, u)]);
    }
    let ctx = Ctx {
        stems,
        by_tree: &by_tree,
        windows_of_tree: &windows_of_tree,
        centres: &centres,
        measured: &measured,
        gauges: &gauges,
        wcfg,
    };
    let (xt, ct, fit) = part(&ctx, Part::Tilt, &vec![0.0; 5 * nw]);
    let (xp, cp, _) = part(&ctx, Part::Place, &xt);
    let dim = 5 * nw;
    let out: Vec<Correction> = (0..nw)
        .map(|w| {
            let mut u = [0.0; 5];
            let mut c = [[0.0; 5]; 5];
            for p in 0..5 {
                let (x, cov) = if p < 3 { (&xp, &cp) } else { (&xt, &ct) };
                u[p] = x[5 * w + p];
                for q in 0..5 {
                    if (p < 3) == (q < 3) {
                        c[p][q] = cov[(5 * w + p) * dim + 5 * w + q];
                    }
                }
            }
            Correction {
                u,
                cov: c,
                stems: count[w].0,
                shared: count[w].1,
                measured: measured[w],
                centre: centres[w],
            }
        })
        .collect();
    (out, fit)
}

/// What both parts of [`solve`] share.
struct Ctx<'a> {
    stems: &'a [Stem],
    by_tree: &'a BTreeMap<usize, Vec<usize>>,
    windows_of_tree: &'a HashMap<usize, usize>,
    centres: &'a [P2],
    measured: &'a [bool],
    gauges: &'a [Vec<(usize, f64)>],
    wcfg: &'a WindowConfig,
}

/// The parts of [`solve`]: the tilt from the leans, the shift and heading from the centres.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Tilt,
    Place,
}

/// One part of [`solve`]: the windows' unknowns (5 each; the other part's held at zero) and
/// their covariance (raised by the misfit), with `tilt` (the tilt part's unknowns) taken out of
/// the centres in the place part. A stem's rows are its centre's (0, 1) and its lean's (2, 3).
fn part(c: &Ctx, which: Part, tilt: &[f64]) -> (Vec<f64>, Vec<f64>, WindowFit) {
    let (stems, wcfg) = (c.stems, c.wcfg);
    let nw = c.centres.len();
    let absolute = wcfg.lean_prior > 0.0;
    let ours = |p: usize| (p >= 3) == (which == Part::Tilt);
    // Block-diagonal weights: the centre's and the lean's, each from its own covariance.
    let weights: Vec<[[f64; 4]; 4]> = stems
        .iter()
        .map(|s| {
            let mut w = [[0.0; 4]; 4];
            for o in [0, 2] {
                let b = [
                    [s.cov[o][o], s.cov[o][o + 1]],
                    [s.cov[o + 1][o], s.cov[o + 1][o + 1]],
                ];
                if let Some(i) = inv2(&b) {
                    for p in 0..2 {
                        for q in 0..2 {
                            w[o + p][o + q] = i[p][q];
                        }
                    }
                }
            }
            w
        })
        .collect();
    // The rows this part fits: the leans for the tilt, the centres for the place.
    let rows: [bool; 4] = match which {
        Part::Tilt => [false, false, true, true],
        Part::Place => [true, true, false, false],
    };
    let a_of = |s: &Stem| -> [[f64; 5]; 4] {
        let m = c.centres[s.window];
        match which {
            Part::Tilt => [
                [0.0; 5],
                [0.0; 5],
                [0.0, 0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -1.0],
            ],
            Part::Place => [
                [-1.0, 0.0, s.c[1] - m[1], 0.0, 0.0],
                [0.0, -1.0, -(s.c[0] - m[0]), 0.0, 0.0],
                [0.0; 5],
                [0.0; 5],
            ],
        }
    };
    // With the tilt known, the centre it puts the trunk at: the tilt turns the trunk about the
    // sensor, moving the centre by the tilt times the height below the sensor.
    let b_of = |s: &Stem| {
        let h = s.z - s.sensor[2];
        let t = [tilt[5 * s.window + 3], tilt[5 * s.window + 4]];
        [s.c[0] + h * t[0], s.c[1] + h * t[1], s.a[0], s.a[1]]
    };
    let prior = |htt: &mut [[f64; 4]; 4]| {
        if absolute && which == Part::Tilt {
            let p = 1.0 / (wcfg.lean_prior * wcfg.lean_prior);
            htt[2][2] += p;
            htt[3][3] += p;
        }
    };
    let mut rho = vec![1.0; stems.len()];
    let dim = 5 * nw;
    let mut x = vec![0.0; dim];
    let mut cov = vec![0.0; dim * dim];
    let mut fit = WindowFit::default();
    for _ in 0..6 {
        let mut s = vec![0.0; dim * dim];
        let mut r = vec![0.0; dim];
        for list in c.by_tree.values() {
            let mut htt = [[0.0; 4]; 4];
            let mut gt = [0.0; 4];
            prior(&mut htt);
            // Per stem: its window and W A (4×5).
            let mut cross: Vec<(usize, [[f64; 5]; 4])> = Vec::new();
            for &i in list {
                let st = &stems[i];
                let w = scaled(&weights[i], rho[i]);
                let a = a_of(st);
                let b = b_of(st);
                let wa = mul45(&w, &a);
                let wb = mul4v(&w, &b);
                for p in 0..4 {
                    gt[p] += wb[p];
                    for q in 0..4 {
                        htt[p][q] += w[p][q];
                    }
                }
                let o = 5 * st.window;
                for p in 0..5 {
                    r[o + p] += (0..4).map(|q| a[q][p] * wb[q]).sum::<f64>();
                    for q in 0..5 {
                        s[(o + p) * dim + o + q] += (0..4).map(|k| a[k][p] * wa[k][q]).sum::<f64>();
                    }
                }
                cross.push((st.window, wa));
            }
            // The tree eliminated: S -= Bᵀ H⁻¹ B, r -= Bᵀ H⁻¹ g (B = H_tw, rows the tree's).
            let Some(hi) = spd_inverse(&flat4(&htt), 4).map(unflat4) else {
                continue;
            };
            let hg = mul4v(&hi, &gt);
            let hb: Vec<[[f64; 5]; 4]> = cross.iter().map(|(_, b)| mul45(&hi, b)).collect();
            for (wa_i, ba) in &cross {
                for p in 0..5 {
                    r[5 * wa_i + p] -= (0..4).map(|q| ba[q][p] * hg[q]).sum::<f64>();
                }
                for ((wb_i, _), hbb) in cross.iter().zip(&hb) {
                    for p in 0..5 {
                        for q in 0..5 {
                            s[(5 * wa_i + p) * dim + 5 * wb_i + q] -=
                                (0..4).map(|k| ba[k][p] * hbb[k][q]).sum::<f64>();
                        }
                    }
                }
            }
        }
        // Held: the other part's unknowns and the unmeasured windows at zero, and the
        // correction at the start firmly at zero (the line through the first two measured
        // windows' middles, or the first).
        for w in 0..nw {
            for p in 0..5 {
                let i = 5 * w + p;
                s[i * dim + i] += if !ours(p) {
                    1.0
                } else if c.measured[w] {
                    1e-9
                } else {
                    1e6
                };
            }
        }
        for p in (0..5).filter(|&p| ours(p) && !(absolute && p >= 3)) {
            for gauge in c.gauges {
                for &(a, ca) in gauge {
                    for &(b, cb) in gauge {
                        s[(5 * a + p) * dim + 5 * b + p] += 1e10 * ca * cb;
                    }
                }
            }
        }
        let Some(inv) = spd_inverse(&s, dim) else {
            break;
        };
        for i in 0..dim {
            x[i] = (0..dim).map(|j| inv[i * dim + j] * r[j]).sum();
        }
        cov = inv;
        // Each tree's unknowns back, then the stems' misfits and new weights.
        let mut m2s: Vec<f64> = Vec::new();
        let (mut chi2, mut ntrees, mut shared) = (0.0, 0, 0);
        for list in c.by_tree.values() {
            let mut htt = [[0.0; 4]; 4];
            let mut gt = [0.0; 4];
            prior(&mut htt);
            for &i in list {
                let st = &stems[i];
                let w = scaled(&weights[i], rho[i]);
                let a = a_of(st);
                let b = b_of(st);
                let ax = (0..4)
                    .map(|p| (0..5).map(|q| a[p][q] * x[5 * st.window + q]).sum::<f64>())
                    .collect::<Vec<f64>>();
                let rhs = [b[0] - ax[0], b[1] - ax[1], b[2] - ax[2], b[3] - ax[3]];
                let wr = mul4v(&w, &rhs);
                for p in 0..4 {
                    gt[p] += wr[p];
                    for q in 0..4 {
                        htt[p][q] += w[p][q];
                    }
                }
            }
            let Some(hi) = spd_inverse(&flat4(&htt), 4).map(unflat4) else {
                continue;
            };
            let xt = mul4v(&hi, &gt);
            ntrees += 1;
            if c.windows_of_tree[&stems[list[0]].tree] > 1 {
                shared += 1;
            }
            for &i in list {
                let st = &stems[i];
                let a = a_of(st);
                let b = b_of(st);
                let mut e = [0.0; 4];
                for p in (0..4).filter(|&p| rows[p]) {
                    e[p] =
                        xt[p] + (0..5).map(|q| a[p][q] * x[5 * st.window + q]).sum::<f64>() - b[p];
                }
                let we = mul4v(&weights[i], &e);
                let m2 = (0..4).map(|p| e[p] * we[p]).sum::<f64>().max(0.0);
                let m = m2.sqrt();
                rho[i] = if m <= wcfg.huber { 1.0 } else { wcfg.huber / m };
                chi2 += rho[i] * m2;
                m2s.push(m);
            }
        }
        let nmeas = c.measured.iter().filter(|&&m| m).count();
        let per = if which == Part::Tilt { 2 } else { 3 };
        let dof = (2 * stems.len()).saturating_sub(2 * ntrees + per * nmeas.saturating_sub(1));
        let scale = if dof > 0 {
            (chi2 / dof as f64).max(1.0)
        } else {
            1.0
        };
        fit = WindowFit {
            stems: stems.len(),
            trees: ntrees,
            shared,
            misfit: median(&mut m2s).unwrap_or(0.0),
            scale,
            down: rho.iter().filter(|&&r| r < 1.0).count(),
        };
    }
    for v in cov.iter_mut() {
        *v *= fit.scale;
    }
    (x, cov, fit)
}

fn scaled(w: &[[f64; 4]; 4], s: f64) -> [[f64; 4]; 4] {
    w.map(|r| r.map(|v| v * s))
}

fn mul45(a: &[[f64; 4]; 4], b: &[[f64; 5]; 4]) -> [[f64; 5]; 4] {
    let mut m = [[0.0; 5]; 4];
    for i in 0..4 {
        for j in 0..5 {
            m[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

fn mul4v(a: &[[f64; 4]; 4], v: &[f64; 4]) -> [f64; 4] {
    let mut o = [0.0; 4];
    for i in 0..4 {
        o[i] = (0..4).map(|k| a[i][k] * v[k]).sum();
    }
    o
}

fn flat4(m: &[[f64; 4]; 4]) -> Vec<f64> {
    m.iter().flatten().copied().collect()
}

fn unflat4(v: Vec<f64>) -> [[f64; 4]; 4] {
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = v[4 * i + j];
        }
    }
    m
}

/// The inverse of a symmetric positive-definite `n`×`n` matrix (row-major), by Cholesky.
pub fn spd_inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s.is_nan() || s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // L⁻¹, then (L⁻¹)ᵀ L⁻¹.
    let mut li = vec![0.0; n * n];
    for i in 0..n {
        li[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut s = 0.0;
            for k in j..i {
                s -= l[i * n + k] * li[k * n + j];
            }
            li[i * n + j] = s / l[i * n + i];
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (i..n).map(|k| li[k * n + i] * li[k * n + j]).sum();
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
    Some(out)
}

/// Each keyframe's pose held to where the corrections of the measured windows about it put it
/// (in the world: its turn, then its place), with the information of that (6×6, the turn's x y
/// z then the place's x y z, in the world's axes). A factor of the pose graph
/// ([`crate::graph::GraphConfig::window`]).
#[derive(Debug, Default)]
pub struct Priors {
    pub held: Vec<Option<(Pose, M6)>>,
}

/// The priors from the windows' corrections at the poses they were measured at: for each
/// keyframe, the corrections of the measured windows whose middles lie either side of it,
/// blended by time (the nearest alone beyond the first and last), each window's information
/// shared out among its keyframes.
pub fn priors(
    wins: &[Window],
    corr: &[Correction],
    kfs: &[Keyframe],
    poses: &[Pose],
    wcfg: &WindowConfig,
) -> Priors {
    let used: Vec<usize> = (0..wins.len()).filter(|&w| corr[w].measured).collect();
    let mut held = vec![None; kfs.len()];
    if used.is_empty() {
        return Priors { held };
    }
    // Each measured window's information, per keyframe of it.
    let info: Vec<M6> = (0..wins.len())
        .map(|w| {
            let mut m = [[0.0; 6]; 6];
            if !corr[w].measured {
                return m;
            }
            let n = wins[w].ks.len().max(1) as f64;
            let f = wcfg.weight / n;
            let tc = corr[w].turn_cov();
            if wcfg.tilt
                && let Some(i) = inv2(&[[tc[0][0], tc[0][1]], [tc[1][0], tc[1][1]]])
            {
                for a in 0..2 {
                    for b in 0..2 {
                        m[a][b] = f * i[a][b];
                    }
                }
            }
            if wcfg.heading && tc[2][2] > 0.0 {
                m[2][2] = f / tc[2][2];
            }
            let c = &corr[w].cov;
            if wcfg.shift
                && let Some(i) = inv2(&[[c[0][0], c[0][1]], [c[1][0], c[1][1]]])
            {
                for a in 0..2 {
                    for b in 0..2 {
                        m[3 + a][3 + b] = f * i[a][b];
                    }
                }
            }
            m
        })
        .collect();
    for (k, kf) in kfs.iter().enumerate() {
        let after = used.partition_point(|&w| wins[w].mid() <= kf.t);
        let blend: Vec<(usize, f64)> = if after == 0 {
            // From zero at the start (where the corrections are held) to the first window; with
            // the trees held upright the tilt is the world's, not held at the start: the first
            // window's alone.
            let (a, m) = (wins[0].t0, wins[used[0]].mid());
            let u = if m > a && wcfg.lean_prior <= 0.0 {
                (kf.t - a) / (m - a)
            } else {
                1.0
            };
            vec![(used[0], u.clamp(0.0, 1.0))]
        } else if after == used.len() {
            vec![(used[used.len() - 1], 1.0)]
        } else {
            let (a, b) = (used[after - 1], used[after]);
            let u = ((kf.t - wins[a].mid()) / (wins[b].mid() - wins[a].mid())).clamp(0.0, 1.0);
            vec![(a, 1.0 - u), (b, u)]
        };
        let p = &poses[k];
        let mut turn = [0.0; 3];
        let mut at = p.t;
        let mut m = [[0.0; 6]; 6];
        if wcfg.height > 0.0 {
            m[5][5] = 1.0 / (wcfg.height * wcfg.height);
        }
        for &(w, l) in &blend {
            let c = &corr[w];
            let d = c.turn();
            for i in 0..3 {
                turn[i] += l * d[i];
            }
            let rel = [p.t[0] - c.centre[0], p.t[1] - c.centre[1]];
            let moved = [c.u[0] - c.u[2] * rel[1], c.u[1] + c.u[2] * rel[0]];
            for i in 0..2 {
                at[i] += l * moved[i];
            }
            for a in 0..6 {
                for b in 0..6 {
                    m[a][b] += l * info[w][a][b];
                }
            }
        }
        if m.iter().flatten().all(|v| *v == 0.0) {
            continue;
        }
        let target = Pose {
            r: mul(&exp(turn), &p.r),
            t: at,
        };
        held[k] = Some((target, m));
    }
    Priors { held }
}

impl Priors {
    /// The keyframe's residual: the turn from its target (log(R R_targetᵀ), world axes) and the
    /// place less the target's.
    fn residual(x: &Pose, target: &Pose) -> [f64; 6] {
        let r: V3 = log(&mul(&x.r, &transpose(&target.r)));
        [
            r[0],
            r[1],
            r[2],
            x.t[0] - target.t[0],
            x.t[1] - target.t[1],
            x.t[2] - target.t[2],
        ]
    }

    pub fn cost(&self, x: &[Pose]) -> f64 {
        let mut s = 0.0;
        for (k, h) in self.held.iter().enumerate() {
            let (Some((target, m)), Some(p)) = (h, x.get(k)) else {
                continue;
            };
            let r = Self::residual(p, target);
            for a in 0..6 {
                for b in 0..6 {
                    s += r[a] * m[a][b] * r[b];
                }
            }
        }
        s
    }

    /// Adds the priors to the normal equations at `x`: `h(k, a, b, v)` adds v to keyframe k's
    /// block at (a, b), b ≤ a; `g(k, a, v)` to its gradient. A keyframe's pose is perturbed as
    /// the solve does it (R exp(w), t + R v), so the residual moves by R w and R v.
    pub fn linearise(
        &self,
        x: &[Pose],
        h: &mut dyn FnMut(usize, usize, usize, f64),
        g: &mut dyn FnMut(usize, usize, f64),
    ) {
        for (k, held) in self.held.iter().enumerate() {
            let (Some((target, m)), Some(p)) = (held, x.get(k)) else {
                continue;
            };
            let r = Self::residual(p, target);
            // J = blockdiag(R, R): column a of J is R's column a in its block.
            let j = |row: usize, col: usize| -> f64 {
                if (row < 3) == (col < 3) {
                    p.r[row % 3][col % 3]
                } else {
                    0.0
                }
            };
            let mr: Vec<f64> = (0..6)
                .map(|a| (0..6).map(|b| m[a][b] * r[b]).sum())
                .collect();
            for a in 0..6 {
                g(k, a, (0..6).map(|i| j(i, a) * mr[i]).sum());
            }
            // Jᵀ M J
            let mut mj = [[0.0; 6]; 6];
            for i in 0..6 {
                for b in 0..6 {
                    mj[i][b] = (0..6).map(|l| m[i][l] * j(l, b)).sum();
                }
            }
            for a in 0..6 {
                for b in 0..=a {
                    let v: f64 = (0..6).map(|i| j(i, a) * mj[i][b]).sum();
                    if v != 0.0 {
                        h(k, a, b, v);
                    }
                }
            }
        }
    }
}

/// Writes the windows and their corrections: one line a window, the correction's tilt as the
/// keyframes' turn about the world's x and y (deg).
pub fn write_windows(
    path: &Path,
    round: usize,
    wins: &[Window],
    corr: &[Correction],
    t0: f64,
    append: bool,
) -> io::Result<()> {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(path)?;
    let mut w = BufWriter::new(f);
    if !append {
        writeln!(
            w,
            "round\twindow\tt0\tt1\tkeyframes\tstems\tshared\tmeasured\tshift_x\tshift_y\tturn_z_deg\ttilt_x_deg\ttilt_y_deg\tsd_shift_x\tsd_shift_y\tsd_turn_z_deg\tsd_tilt_x_deg\tsd_tilt_y_deg"
        )?;
    }
    for (i, (win, c)) in wins.iter().zip(corr).enumerate() {
        let d = c.turn();
        let tc = c.turn_cov();
        writeln!(
            w,
            "{round}\t{i}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}\t{:+.4}\t{:+.4}\t{:+.4}\t{:+.4}\t{:+.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            win.t0 - t0,
            win.t1 - t0,
            win.ks.len(),
            c.stems,
            c.shared,
            u8::from(c.measured),
            c.u[0],
            c.u[1],
            d[2].to_degrees(),
            d[0].to_degrees(),
            d[1].to_degrees(),
            c.cov[0][0].max(0.0).sqrt(),
            c.cov[1][1].max(0.0).sqrt(),
            tc[2][2].max(0.0).sqrt().to_degrees(),
            tc[0][0].max(0.0).sqrt().to_degrees(),
            tc[1][1].max(0.0).sqrt().to_degrees(),
        )?;
    }
    w.flush()
}

const STEM_HEAD: &str = "round\tt0\tt1\ttree\tz\tsensor_x\tsensor_y\tsensor_z\tc_x\tc_y\ta_x\ta_y\tcov_cxcx\tcov_cxcy\tcov_cxax\tcov_cxay\tcov_cycy\tcov_cyax\tcov_cyay\tcov_axax\tcov_axay\tcov_ayay\tslices\tpoints";

/// Writes the stems (`--window-stems` reads this): times on the sensor clock, the world of the
/// path they were measured on.
pub fn write_stems(
    path: &Path,
    round: usize,
    stems: &[Stem],
    wins: &[Window],
    trees: &[Tree],
    append: bool,
) -> io::Result<()> {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(path)?;
    let mut w = BufWriter::new(f);
    if !append {
        writeln!(w, "{STEM_HEAD}")?;
    }
    for s in stems {
        let c = &s.cov;
        write!(
            w,
            "{round}\t{:.6}\t{:.6}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.5}\t{:.5}\t{:.6}\t{:.6}",
            wins[s.window].t0,
            wins[s.window].t1,
            trees[s.tree].id,
            s.z,
            s.sensor[0],
            s.sensor[1],
            s.sensor[2],
            s.c[0],
            s.c[1],
            s.a[0],
            s.a[1]
        )?;
        for i in 0..4 {
            for j in i..4 {
                write!(w, "\t{:.4e}", c[i][j])?;
            }
        }
        writeln!(w, "\t{}\t{}", s.slices, s.points)?;
    }
    w.flush()
}

/// Reads stems written as [`write_stems`] writes them (the last round in the file), for the
/// trees of `trees` (by id; others are left out). The windows are the file's (t0, t1) pairs.
pub fn read_stems(
    path: &Path,
    trees: &[Tree],
    kfs: &[Keyframe],
) -> io::Result<(Vec<Window>, Vec<Stem>)> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let by_id: HashMap<u32, usize> = trees.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let mut lines = BufReader::new(File::open(path)?).lines();
    let head = lines
        .next()
        .ok_or_else(|| bad("empty stems file".into()))??;
    let names: Vec<&str> = head.split('\t').collect();
    let col = |n: &str| {
        names
            .iter()
            .position(|c| *c == n)
            .ok_or_else(|| bad(format!("stems file has no column {n}")))
    };
    let cols: Vec<usize> = STEM_HEAD
        .split('\t')
        .map(col)
        .collect::<io::Result<Vec<usize>>>()?;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for line in lines {
        let line = line?;
        let f: Vec<&str> = line.split('\t').collect();
        let v: Option<Vec<f64>> = cols
            .iter()
            .map(|&c| f.get(c).and_then(|s| s.parse::<f64>().ok()))
            .collect();
        if let Some(v) = v {
            rows.push(v);
        }
    }
    let last = rows.iter().map(|r| r[0] as usize).max().unwrap_or(0);
    rows.retain(|r| r[0] as usize == last);
    let mut keys: Vec<(f64, f64)> = rows.iter().map(|r| (r[1], r[2])).collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    keys.dedup();
    let wins: Vec<Window> = keys.iter().map(|&(a, b)| window_of(kfs, a, b)).collect();
    let mut stems = Vec::new();
    for r in rows {
        let Some(&tree) = by_id.get(&(r[3] as u32)) else {
            continue;
        };
        let window = keys
            .iter()
            .position(|&(a, b)| a == r[1] && b == r[2])
            .unwrap_or(0);
        let mut cov = [[0.0; 4]; 4];
        let mut n = 12;
        for i in 0..4 {
            for j in i..4 {
                cov[i][j] = r[n];
                cov[j][i] = r[n];
                n += 1;
            }
        }
        stems.push(Stem {
            window,
            tree,
            z: r[4],
            sensor: [r[5], r[6], r[7]],
            c: [r[8], r[9]],
            a: [r[10], r[11]],
            cov,
            slices: r[22] as usize,
            points: r[23] as usize,
        });
    }
    Ok((wins, stems))
}

/// One line of what a round found: the windows measured, the stems, and the tilt correction
/// by block of `block` s (deg, the keyframes' turn about x and y; median of the windows whose
/// middle falls in it).
pub fn summary(
    wins: &[Window],
    corr: &[Correction],
    fit: &WindowFit,
    t0: f64,
    block: f64,
) -> String {
    let measured = corr.iter().filter(|c| c.measured).count();
    let mut blocks: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for (w, c) in wins.iter().zip(corr) {
        if c.measured {
            let d = c.turn();
            blocks
                .entry(((w.mid() - t0) / block) as usize)
                .or_default()
                .push((d[0].to_degrees(), d[1].to_degrees()));
        }
    }
    let by: Vec<String> = blocks
        .iter()
        .map(|(b, v)| {
            let mut x: Vec<f64> = v.iter().map(|p| p.0).collect();
            let mut y: Vec<f64> = v.iter().map(|p| p.1).collect();
            let (mx, my) = (median(&mut x).unwrap_or(0.0), median(&mut y).unwrap_or(0.0));
            format!(
                "{}:{:+.2},{:+.2}({:.2})",
                b * block as usize,
                mx,
                my,
                mx.hypot(my)
            )
        })
        .collect();
    let mut sd: Vec<f64> = corr
        .iter()
        .filter(|c| c.measured)
        .map(|c| {
            let t = c.turn_cov();
            (0.5 * (t[0][0] + t[1][1])).max(0.0).sqrt().to_degrees()
        })
        .collect();
    format!(
        "{} windows, {} measured; {} stems of {} trees, {} seen in two windows or more; misfit {:.2} sigmas (median), covariance raised {:.2}x, {} stems weighed down; tilt sigma {:.3} deg (median); tilt correction by {} s block (deg x,y (size)): {}",
        wins.len(),
        measured,
        fit.stems,
        fit.trees,
        fit.shared,
        fit.misfit,
        fit.scale,
        fit.down,
        median(&mut sd).unwrap_or(f64::NAN),
        block as usize,
        by.join(" ")
    )
}

/// The keyframes made denser: between two keyframes further apart than `spacing` s, frames
/// of the path taken as keyframes too, evenly, so that none is more than `spacing` s from the
/// next. They carry no points (the trunks' returns are grouped by frame, so the trunk solve
/// needs none; redetection does). Ids renumbered in order.
pub fn densify(kfs: &[Keyframe], frames: &[(f64, Pose)], spacing: f64) -> Vec<Keyframe> {
    let mut out: Vec<Keyframe> = Vec::with_capacity(kfs.len());
    for (i, k) in kfs.iter().enumerate() {
        out.push(k.clone());
        let Some(next) = kfs.get(i + 1) else { break };
        let gap = next.t - k.t;
        if gap <= spacing {
            continue;
        }
        let extra = (gap / spacing).ceil() as usize - 1;
        let mut last_t = k.t;
        for j in 1..=extra {
            let want = k.t + gap * j as f64 / (extra + 1) as f64;
            let f = frames.partition_point(|(t, _)| *t < want);
            let pick = [f.saturating_sub(1), f.min(frames.len().saturating_sub(1))]
                .into_iter()
                .filter(|&c| c < frames.len())
                .min_by(|&a, &b| {
                    (frames[a].0 - want)
                        .abs()
                        .total_cmp(&(frames[b].0 - want).abs())
                });
            let Some(f) = pick else { continue };
            let (t, pose) = frames[f];
            if t <= last_t + 1e-6 || t >= next.t - 1e-6 {
                continue;
            }
            let u = (t - k.t) / gap;
            out.push(Keyframe {
                id: 0,
                t,
                travel: k.travel + u * (next.travel - k.travel),
                pose,
                points: Vec::new(),
            });
            last_t = t;
        }
    }
    for (i, k) in out.iter_mut().enumerate() {
        k.id = i as u32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kf(t: f64, x: f64) -> Keyframe {
        Keyframe {
            id: 0,
            t,
            travel: x,
            pose: Pose {
                r: crate::math::I3,
                t: [x, 0.0, 3.0],
            },
            points: Vec::new(),
        }
    }

    #[test]
    fn windows_overlap_by_half_and_end_at_the_last() {
        let kfs: Vec<Keyframe> = (0..101).map(|i| kf(i as f64, i as f64)).collect();
        let w = windows(&kfs, 20.0);
        assert_eq!(w.len(), 9);
        assert_eq!((w[0].t0, w[0].t1), (0.0, 20.0));
        assert_eq!((w[1].t0, w[1].t1), (10.0, 30.0));
        assert_eq!((w[8].t0, w[8].t1), (80.0, 100.0));
        assert_eq!(w[0].ks, 0..21);
    }

    #[test]
    fn spd_inverse_inverts() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let i = spd_inverse(&a, 3).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                let v: f64 = (0..3).map(|k| a[r * 3 + k] * i[k * 3 + c]).sum();
                assert!((v - f64::from(u8::from(r == c))).abs() < 1e-12);
            }
        }
    }

    /// Trees seen from two windows, the second tilted: the solve finds the second's tilt
    /// (relative to the first), whatever each tree's own lean.
    #[test]
    fn solve_finds_the_tilt_between_windows() {
        let kfs: Vec<Keyframe> = (0..41).map(|i| kf(i as f64, i as f64 * 0.5)).collect();
        let wins = vec![window_of(&kfs, 0.0, 20.0), window_of(&kfs, 20.0, 40.0)];
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let tilt = [0.03, -0.02]; // lean added to the second window's trunks
        let mut stems = Vec::new();
        for t in 0..8 {
            let own = [0.01 * (t as f64 - 3.5), -0.005 * t as f64];
            let at = [t as f64 * 2.0, 4.0 + (t % 3) as f64];
            for w in 0..2 {
                let sensor = [if w == 0 { 5.0 } else { 15.0 }, 0.0, 3.0];
                let h = 1.3 - sensor[2];
                let (a, c) = if w == 0 {
                    (own, at)
                } else {
                    (
                        [own[0] + tilt[0], own[1] + tilt[1]],
                        [at[0] + tilt[0] * h, at[1] + tilt[1] * h],
                    )
                };
                let mut cov = [[0.0; 4]; 4];
                for i in 0..2 {
                    cov[i][i] = 1e-4;
                    cov[i + 2][i + 2] = 1e-4;
                }
                stems.push(Stem {
                    window: w,
                    tree: t,
                    sensor,
                    z: 1.3,
                    c,
                    a,
                    cov,
                    slices: 6,
                    points: 400,
                });
            }
        }
        let wcfg = WindowConfig::default();
        let (corr, fit) = solve(&stems, &wins, &poses, &wcfg);
        assert_eq!(fit.shared, 8);
        assert!(corr[0].measured && corr[1].measured);
        // The second window's correction takes the added lean out, against the first's; carried
        // back to the start (t 0, the middles at 10 and 30 s) the corrections are zero.
        for p in 0..5 {
            let (u0, u1) = (corr[0].u[p], corr[1].u[p]);
            let added = if p >= 3 { tilt[p - 3] } else { 0.0 };
            assert!((u1 - u0 + added).abs() < 1e-6, "{p}: {u0} {u1}");
            assert!((1.5 * u0 - 0.5 * u1).abs() < 1e-6, "{p}: {u0} {u1}");
        }
    }

    /// Upright trees seen from two windows, each tilted: with the trees held upright the solve
    /// finds each window's own tilt, not only their difference.
    #[test]
    fn lean_prior_finds_each_windows_tilt() {
        let kfs: Vec<Keyframe> = (0..41).map(|i| kf(i as f64, i as f64 * 0.5)).collect();
        let wins = vec![window_of(&kfs, 0.0, 20.0), window_of(&kfs, 20.0, 40.0)];
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let tilt = [[0.01, 0.02], [0.03, -0.01]];
        let mut stems = Vec::new();
        for t in 0..40 {
            let at = [t as f64 * 0.5, 4.0 + (t % 3) as f64];
            for (w, tl) in tilt.iter().enumerate() {
                let sensor = [
                    if w == 0 { 5.0 } else { 15.0 },
                    0.0,
                    3.0 + 0.1 * (t % 5) as f64,
                ];
                let h = 1.3 - sensor[2];
                let mut cov = [[0.0; 4]; 4];
                for i in 0..2 {
                    cov[i][i] = 1e-4;
                    cov[i + 2][i + 2] = 1e-4;
                }
                stems.push(Stem {
                    window: w,
                    tree: t,
                    sensor,
                    z: 1.3,
                    c: [at[0] + tl[0] * h, at[1] + tl[1] * h],
                    a: *tl,
                    cov,
                    slices: 6,
                    points: 400,
                });
            }
        }
        let wcfg = WindowConfig {
            lean_prior: 0.02,
            ..WindowConfig::default()
        };
        let (corr, _) = solve(&stems, &wins, &poses, &wcfg);
        for w in 0..2 {
            for c in 0..2 {
                assert!(
                    (corr[w].u[3 + c] + tilt[w][c]).abs() < 2e-3,
                    "{w} {c}: {:?}",
                    corr[w].u
                );
            }
        }
    }

    /// The prior's gradient is the cost's.
    #[test]
    fn priors_gradient_matches_cost() {
        let p = Pose {
            r: exp([0.1, -0.2, 0.3]),
            t: [1.0, 2.0, 3.0],
        };
        let target = Pose {
            r: exp([0.12, -0.17, 0.28]),
            t: [1.1, 1.9, 3.05],
        };
        let mut m = [[0.0; 6]; 6];
        for i in 0..6 {
            m[i][i] = 1.0 + i as f64;
        }
        m[0][1] = 0.3;
        m[1][0] = 0.3;
        let pr = Priors {
            held: vec![Some((target, m))],
        };
        let mut g = [0.0; 6];
        pr.linearise(&[p], &mut |_, _, _, _| {}, &mut |_, a, v| g[a] += v);
        for a in 0..6 {
            let e = 1e-6;
            let mut d = [0.0; 6];
            d[a] = e;
            let step = |s: f64| {
                let mut q = p;
                let v = [s * d[3], s * d[4], s * d[5]];
                q.t = crate::math::add(q.t, crate::math::apply(&q.r, v));
                q.r = mul(&q.r, &exp([s * d[0], s * d[1], s * d[2]]));
                pr.cost(&[q])
            };
            let num = (step(1.0) - step(-1.0)) / (2.0 * e);
            // cost = rᵀ M r: its gradient is 2 Jᵀ M r.
            assert!(
                (num - 2.0 * g[a]).abs() < 1e-3 * (1.0 + num.abs()),
                "{a}: {num} {}",
                g[a]
            );
        }
    }

    #[test]
    fn densify_adds_frames_between() {
        let kfs = vec![kf(0.0, 0.0), kf(2.0, 1.0), kf(2.4, 1.2)];
        let frames: Vec<(f64, Pose)> = (0..25)
            .map(|i| (i as f64 * 0.1, kf(i as f64 * 0.1, i as f64 * 0.05).pose))
            .collect();
        let d = densify(&kfs, &frames, 0.5);
        let t: Vec<f64> = d.iter().map(|k| (k.t * 10.0).round() / 10.0).collect();
        assert_eq!(t, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.4]);
        assert!(d.iter().enumerate().all(|(i, k)| k.id == i as u32));
    }
}
