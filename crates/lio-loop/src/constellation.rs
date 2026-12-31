//! Trunk constellations matched between times (`--wide`, the coarse step).
//!
//! Under drift of metres Arbor's table rarely holds a far pass over a trunk as a tree of its
//! own: the drifted cloud draws the trunk twice, and the copy seen on one short pass is too
//! thin for a stem to be measured. The trunk is still in that pass's own points. So the trees a
//! window of time saw well (its trunk sightings) are looked for, as one rigid pattern, in the
//! keyframes' own points of every other window: a search over a turn about the vertical and a
//! horizontal shift, each trunk scored by how much of a vertical column of returns stands
//! where the pattern puts it, less what stands in a ring around it. A pattern found clearly
//! (enough trunks, and well ahead of the next best place) becomes a relative-pose edge between
//! the two windows, which the coarse solve uses; the trunks themselves then join across the
//! passes ([`join`]) at the corrected poses.

use std::collections::{BTreeMap, HashMap};

use crate::anchor::{AnchorConfig, Fit, SLICES, Tree, median};
use crate::graph::Edge;
use crate::keyframe::Keyframe;
use crate::math::{M6, Pose, exp, mul, transpose};
use crate::wide::{Assoc, DROP, nodes};

type P2 = [f64; 2];

#[derive(Clone, Copy, Debug)]
pub struct ConstConfig {
    /// Windows of this long (s); windows less than `min_gap` apart are not matched.
    pub window: f64,
    pub min_gap: f64,
    /// The search: shifts up to `shift` (m) each way, turns up to `turn` (rad), first on a grid of
    /// `step` and `turn_step`, then `fine_step` and `fine_turn` round the best places.
    pub shift: f64,
    pub turn: f64,
    pub step: f64,
    pub turn_step: f64,
    pub fine_step: f64,
    pub fine_turn: f64,
    /// The keyframes' points on a grid of `cell` (m) and levels of `level` (m), within `reach`
    /// of their keyframe (m).
    pub cell: f64,
    pub level: f64,
    pub reach: f64,
    /// A trunk's column: from `band[0]` to `band[1]` about its breast height (m), widened by
    /// `dz` for the height drift between the two windows.
    pub band: [f64; 2],
    pub dz: f64,
    /// A window's trunks: trees with this many sightings in it.
    pub min_sightings: usize,
    /// A match needs this many trunks found (score ≥ 0.6 each; with 4, flight-1's drift-small
    /// arm after loop closure took a match 6.5 m wrong), and the next best place
    /// (further than 0.6 m or 2° from it) to score at most `ratio` of it.
    pub min_found: usize,
    pub ratio: f64,
    /// A pattern moved less than this (m, its trunks' median) is left to the anchor pass's own
    /// `pull`: a match is used only for drift of more.
    pub min_move: f64,
    /// The edge's sigmas in the world: across (m), heading (rad). The search's own precision on
    /// flight-1 as flown: about 0.2 m and 1°.
    pub sigma_xy: f64,
    pub sigma_yaw: f64,
    /// Passes over trunks join at the corrected poses within this (m) when of different trees
    /// in Arbor's table (the same tree's passes within the anchor pass's `pull`).
    pub join: f64,
}

impl Default for ConstConfig {
    fn default() -> Self {
        Self {
            window: 30.0,
            min_gap: 60.0,
            shift: 6.0,
            turn: 8f64.to_radians(),
            step: 0.2,
            turn_step: 1f64.to_radians(),
            fine_step: 0.05,
            fine_turn: 0.25f64.to_radians(),
            cell: 0.1,
            level: 0.15,
            reach: 25.0,
            band: [-0.5, 1.5],
            dz: 1.0,
            min_sightings: 3,
            min_found: 6,
            ratio: 0.7,
            min_move: 0.4,
            sigma_xy: 0.2,
            sigma_yaw: 1f64.to_radians(),
            join: 0.3,
        }
    }
}

/// One trunk of a window's pattern: its tree, centre (world, at the poses it was read at),
/// radius and breast height.
#[derive(Clone, Copy, Debug)]
pub struct Template {
    pub tree: usize,
    pub c: P2,
    pub r: f64,
    pub z: f64,
}

/// A window's keyframe points: per grid cell, the levels that hold a return (a bit each).
pub struct Raster {
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    cell: f64,
    z0: f64,
    level: f64,
    data: Vec<u128>,
}

impl Raster {
    pub fn build(
        kfs: &[Keyframe],
        poses: &[Pose],
        ks: &[usize],
        cfg: &ConstConfig,
    ) -> Option<Raster> {
        if ks.is_empty() {
            return None;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut zs = Vec::new();
        for &k in ks {
            for a in 0..2 {
                lo[a] = lo[a].min(poses[k].t[a] - cfg.reach);
                hi[a] = hi[a].max(poses[k].t[a] + cfg.reach);
            }
            zs.push(poses[k].t[2]);
        }
        let z0 = median(&mut zs)? - 12.0;
        let nx = ((hi[0] - lo[0]) / cfg.cell).ceil() as usize + 1;
        let ny = ((hi[1] - lo[1]) / cfg.cell).ceil() as usize + 1;
        let mut r = Raster {
            x0: lo[0],
            y0: lo[1],
            nx,
            ny,
            cell: cfg.cell,
            z0,
            level: cfg.level,
            data: vec![0; nx * ny],
        };
        let reach2 = cfg.reach * cfg.reach;
        for &k in ks {
            let p = &poses[k];
            for q in &kfs[k].points {
                let q = [f64::from(q[0]), f64::from(q[1]), f64::from(q[2])];
                if q[0] * q[0] + q[1] * q[1] > reach2 {
                    continue;
                }
                let w = p.apply(q);
                let l = ((w[2] - z0) / cfg.level).floor();
                if !(0.0..128.0).contains(&l) {
                    continue;
                }
                if let Some(i) = r.index(w[0], w[1]) {
                    r.data[i] |= 1u128 << (l as u32);
                }
            }
        }
        Some(r)
    }

    fn index(&self, x: f64, y: f64) -> Option<usize> {
        let i = ((x - self.x0) / self.cell).floor();
        let j = ((y - self.y0) / self.cell).floor();
        (i >= 0.0 && j >= 0.0 && (i as usize) < self.nx && (j as usize) < self.ny)
            .then(|| j as usize * self.nx + i as usize)
    }

    fn at(&self, x: f64, y: f64) -> u128 {
        self.index(x, y).map_or(0, |i| self.data[i])
    }

    fn covers(&self, c: P2, margin: f64) -> bool {
        c[0] - margin >= self.x0
            && c[1] - margin >= self.y0
            && c[0] + margin <= self.x0 + self.nx as f64 * self.cell
            && c[1] + margin <= self.y0 + self.ny as f64 * self.cell
    }

    /// The levels from `lo` to `hi` (world heights, m) as a mask.
    fn band(&self, lo: f64, hi: f64) -> u128 {
        let a = ((lo - self.z0) / self.level).floor().clamp(0.0, 128.0) as u32;
        let b = ((hi - self.z0) / self.level).ceil().clamp(0.0, 128.0) as u32;
        if b <= a {
            return 0;
        }
        let ones = |n: u32| {
            if n >= 128 {
                u128::MAX
            } else {
                (1u128 << n) - 1
            }
        };
        ones(b) & !ones(a)
    }

    /// How well a trunk of radius `r` stands at `c` (0 to 1.3): the levels of `band` that hold
    /// a return within the trunk (and one cell beyond), less those in a ring 0.35–0.6 m outside
    /// it, over 10 levels (to 1); and 0.3 times how near the circle the returns within it lie
    /// (the share of them weighted by 1 − |d − r| / 0.1), which centres the trunk: a column
    /// alone is found from anywhere it covers.
    pub fn trunk(&self, c: P2, r: f64, band: u128) -> f64 {
        let reach = r + self.cell;
        let (i0, i1) = (
            ((c[0] - reach - self.x0) / self.cell).floor() as i64,
            ((c[0] + reach - self.x0) / self.cell).floor() as i64,
        );
        let (j0, j1) = (
            ((c[1] - reach - self.y0) / self.cell).floor() as i64,
            ((c[1] + reach - self.y0) / self.cell).floor() as i64,
        );
        let (mut inside, mut total, mut shell) = (0u128, 0.0, 0.0);
        for j in j0.max(0)..=j1.min(self.ny as i64 - 1) {
            for i in i0.max(0)..=i1.min(self.nx as i64 - 1) {
                let x = self.x0 + (i as f64 + 0.5) * self.cell;
                let y = self.y0 + (j as f64 + 0.5) * self.cell;
                let d = (x - c[0]).hypot(y - c[1]);
                if d > reach {
                    continue;
                }
                let v = self.data[j as usize * self.nx + i as usize] & band;
                inside |= v;
                let n = f64::from(v.count_ones());
                total += n;
                shell += n * (1.0 - (d - r).abs() / 0.1).max(0.0);
            }
        }
        let mut ring = 0u128;
        for s in 0..16 {
            let a = f64::from(s) * std::f64::consts::TAU / 16.0;
            for d in [r + 0.35, r + 0.6] {
                ring |= self.at(c[0] + d * a.cos(), c[1] + d * a.sin());
            }
        }
        let n_in = f64::from(inside.count_ones());
        let n_ring = f64::from((ring & band).count_ones());
        let column = ((n_in - n_ring) / 10.0).clamp(0.0, 1.0);
        column
            + if total > 0.0 {
                0.3 * column * shell / total
            } else {
                0.0
            }
    }
}

/// A pattern found: window `a`'s trunks stand in window `b`'s points at `R(theta) (p - pivot) +
/// pivot + shift`.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub a: usize,
    pub b: usize,
    pub theta: f64,
    pub shift: P2,
    pub pivot: P2,
    pub score: f64,
    pub found: usize,
    pub second: f64,
    pub trunks: usize,
    /// How far the pattern moved its trunks (m, median).
    pub moved: f64,
}

impl Found {
    /// Where the pattern puts a point of window `a`'s world in window `b`'s.
    pub fn apply(&self, p: P2) -> P2 {
        let (s, c) = self.theta.sin_cos();
        let d = [p[0] - self.pivot[0], p[1] - self.pivot[1]];
        [
            c * d[0] - s * d[1] + self.pivot[0] + self.shift[0],
            s * d[0] + c * d[1] + self.pivot[1] + self.shift[1],
        ]
    }

    /// The same as a rigid motion of the world (a turn about the vertical and a shift).
    pub fn pose(&self) -> Pose {
        let r = exp([0.0, 0.0, self.theta]);
        let o = self.apply([0.0, 0.0]);
        Pose {
            r,
            t: [o[0], o[1], 0.0],
        }
    }
}

/// Each keyframe's window.
pub fn windows(kfs: &[Keyframe], cfg: &ConstConfig) -> Vec<usize> {
    let t0 = kfs.first().map_or(0.0, |k| k.t);
    kfs.iter()
        .map(|k| ((k.t - t0) / cfg.window).floor().max(0.0) as usize)
        .collect()
}

/// Each window's pattern: the trees in the solve with `min_sightings` LiDAR sightings in it,
/// at their median place at `poses`.
pub fn templates(
    fits: &[Fit],
    poses: &[Pose],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    used: &dyn Fn(usize) -> bool,
    win: &[usize],
    cfg: &ConstConfig,
) -> Vec<Vec<Template>> {
    let n = win.iter().max().map_or(0, |w| w + 1);
    let mut by: BTreeMap<(usize, usize), Vec<&Fit>> = BTreeMap::new();
    for f in fits.iter().filter(|f| !f.photo && used(f.tree)) {
        by.entry((win[f.k], f.tree)).or_default().push(f);
    }
    let mut out = vec![Vec::new(); n];
    for ((w, tree), list) in by {
        if list.len() < cfg.min_sightings {
            continue;
        }
        let c: Vec<[f64; 3]> = list.iter().map(|f| poses[f.k].apply(f.q)).collect();
        let mid =
            |a: usize| median(&mut c.iter().map(|v| v[a]).collect::<Vec<f64>>()).unwrap_or(0.0);
        // The sightings are at their slices' middle heights; the breast height is that less the
        // slice's offset, so the pattern's heights follow the poses too.
        let mid_above = |s: usize| -crate::anchor::BELOW + (s as f64 + 0.5) * crate::anchor::SLICE;
        let z = median(
            &mut list
                .iter()
                .zip(&c)
                .map(|(f, v)| v[2] - mid_above(f.slice))
                .collect::<Vec<f64>>(),
        )
        .unwrap_or(trees[tree].z);
        let mut r = radius[tree].to_vec();
        out[w].push(Template {
            tree,
            c: [mid(0), mid(1)],
            r: median(&mut r).unwrap_or(trees[tree].dbh / 2.0),
            z,
        });
    }
    out
}

/// Looks for the pattern `tpl` in `ras`.
pub fn search(
    tpl: &[Template],
    ras: &Raster,
    cfg: &ConstConfig,
) -> Option<(f64, P2, P2, f64, usize, f64)> {
    let inside: Vec<&Template> = tpl
        .iter()
        .filter(|t| ras.covers(t.c, cfg.shift + 1.0))
        .collect();
    if inside.len() < cfg.min_found {
        return None;
    }
    let n = inside.len() as f64;
    let pivot = [
        inside.iter().map(|t| t.c[0]).sum::<f64>() / n,
        inside.iter().map(|t| t.c[1]).sum::<f64>() / n,
    ];
    let bands: Vec<u128> = inside
        .iter()
        .map(|t| ras.band(t.z + cfg.band[0] - cfg.dz, t.z + cfg.band[1] + cfg.dz))
        .collect();
    let score = |theta: f64, s: P2| -> (f64, usize) {
        let (sn, cs) = theta.sin_cos();
        let mut total = 0.0;
        let mut found = 0;
        for (t, band) in inside.iter().zip(&bands) {
            let d = [t.c[0] - pivot[0], t.c[1] - pivot[1]];
            let c = [
                cs * d[0] - sn * d[1] + pivot[0] + s[0],
                sn * d[0] + cs * d[1] + pivot[1] + s[1],
            ];
            let v = ras.trunk(c, t.r, *band);
            total += v;
            found += usize::from(v >= 0.6);
        }
        (total, found)
    };
    // The grid, every place scored.
    let ns = (cfg.shift / cfg.step).round() as i32;
    let nt = (cfg.turn / cfg.turn_step).round() as i32;
    let mut all: Vec<(f64, f64, P2)> = Vec::new();
    for it in -nt..=nt {
        let theta = f64::from(it) * cfg.turn_step;
        for ix in -ns..=ns {
            for iy in -ns..=ns {
                let s = [f64::from(ix) * cfg.step, f64::from(iy) * cfg.step];
                all.push((score(theta, s).0, theta, s));
            }
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let apart = |a: &(f64, f64, P2), b: &(f64, f64, P2)| {
        (a.2[0] - b.2[0]).hypot(a.2[1] - b.2[1]) > 0.6 || (a.1 - b.1).abs() > 2f64.to_radians()
    };
    // The three best distinct places, each refined.
    let mut peaks: Vec<(f64, f64, P2)> = Vec::new();
    for h in &all {
        if peaks.len() == 3 {
            break;
        }
        if peaks.iter().all(|p| apart(p, h)) {
            peaks.push(*h);
        }
    }
    let mut refined: Vec<(f64, f64, P2, usize)> = Vec::new();
    for p in &peaks {
        let mut best = (p.0, p.1, p.2, score(p.1, p.2).1);
        let m = (cfg.step / cfg.fine_step).round() as i32 + 1;
        let mt = (cfg.turn_step / cfg.fine_turn).round() as i32;
        for it in -mt..=mt {
            let theta = p.1 + f64::from(it) * cfg.fine_turn;
            for ix in -m..=m {
                for iy in -m..=m {
                    let s = [
                        p.2[0] + f64::from(ix) * cfg.fine_step,
                        p.2[1] + f64::from(iy) * cfg.fine_step,
                    ];
                    let (v, f) = score(theta, s);
                    if v > best.0 {
                        best = (v, theta, s, f);
                    }
                }
            }
        }
        refined.push(best);
    }
    refined.sort_by(|a, b| b.0.total_cmp(&a.0));
    let best = refined[0];
    let second = refined
        .iter()
        .skip(1)
        .filter(|r| apart(&(r.0, r.1, r.2), &(best.0, best.1, best.2)))
        .map(|r| r.0)
        .fold(0.0f64, f64::max);
    Some((best.1, best.2, pivot, best.0, best.3, second))
}

/// Every window's pattern looked for in every other window's points at least `min_gap` apart.
/// Returns the matches accepted, and every search made (for the report).
pub fn find(
    kfs: &[Keyframe],
    poses: &[Pose],
    fits: &[Fit],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    used: &dyn Fn(usize) -> bool,
    cfg: &ConstConfig,
) -> (Vec<Found>, Vec<Found>) {
    let win = windows(kfs, cfg);
    let tpl = templates(fits, poses, trees, radius, used, &win, cfg);
    let n = tpl.len();
    let mut ks: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, w) in win.iter().enumerate() {
        ks[*w].push(k);
    }
    let rasters: Vec<Option<Raster>> =
        crate::anchor::in_parallel(&ks, |list| Raster::build(kfs, poses, list, cfg));
    let mid_t = |w: usize| ks[w].iter().map(|&k| kfs[k].t).sum::<f64>() / ks[w].len().max(1) as f64;
    let mut jobs = Vec::new();
    for a in 0..n {
        for b in 0..n {
            if a != b
                && !ks[a].is_empty()
                && !ks[b].is_empty()
                && (mid_t(a) - mid_t(b)).abs() >= cfg.min_gap
            {
                jobs.push((a, b));
            }
        }
    }
    let tried: Vec<Option<Found>> = crate::anchor::in_parallel(&jobs, |&(a, b)| {
        let ras = rasters[b].as_ref()?;
        let (theta, shift, pivot, score, found, second) = search(&tpl[a], ras, cfg)?;
        let mut f = Found {
            a,
            b,
            theta,
            shift,
            pivot,
            score,
            found,
            second,
            trunks: tpl[a].len(),
            moved: 0.0,
        };
        let mut d: Vec<f64> = tpl[a]
            .iter()
            .map(|t| {
                let p = f.apply(t.c);
                (p[0] - t.c[0]).hypot(p[1] - t.c[1])
            })
            .collect();
        f.moved = median(&mut d).unwrap_or(0.0);
        Some(f)
    });
    let tried: Vec<Found> = tried.into_iter().flatten().collect();
    let ok = |f: &Found| {
        f.found >= cfg.min_found && f.second <= cfg.ratio * f.score && f.moved >= cfg.min_move
    };
    let by: HashMap<(usize, usize), &Found> = tried
        .iter()
        .filter(|f| ok(f))
        .map(|f| ((f.a, f.b), f))
        .collect();
    // Where both directions were found they must agree: a's pattern carried to b and back.
    let agree = |f: &Found, g: &Found| {
        let p = g.apply(f.apply(f.pivot));
        (p[0] - f.pivot[0]).hypot(p[1] - f.pivot[1]) <= 0.3
            && (f.theta + g.theta).abs() <= 1f64.to_radians()
    };
    let kept: Vec<Found> = tried
        .iter()
        .filter(|f| ok(f))
        .filter(|f| by.get(&(f.b, f.a)).is_none_or(|g| agree(f, g)))
        .copied()
        .collect();
    (kept, tried)
}

/// The matches as edges between the middle keyframes of their two windows: window `b` belongs
/// where the pattern's motion, undone, puts it.
pub fn edges(found: &[Found], kfs: &[Keyframe], poses: &[Pose], cfg: &ConstConfig) -> Vec<Edge> {
    let win = windows(kfs, cfg);
    let middle = |w: usize| {
        let list: Vec<usize> = (0..kfs.len()).filter(|k| win[*k] == w).collect();
        list[list.len() / 2]
    };
    found
        .iter()
        .map(|f| {
            let (ka, kb) = (middle(f.a), middle(f.b));
            let fixed = f.pose().inv().mul(&poses[kb]);
            let z = poses[ka].inv().mul(&fixed);
            // Sigmas in the world (across, heading; height and tilt left to the odometry),
            // into keyframe b's frame.
            let w_rot = [1e-4, 1e-4, 1.0 / (cfg.sigma_yaw * cfg.sigma_yaw)];
            let w_t = [
                1.0 / (cfg.sigma_xy * cfg.sigma_xy),
                1.0 / (cfg.sigma_xy * cfg.sigma_xy),
                1e-4,
            ];
            let r = fixed.r;
            let rt = transpose(&r);
            let block = |w: [f64; 3]| {
                let d = [[w[0], 0.0, 0.0], [0.0, w[1], 0.0], [0.0, 0.0, w[2]]];
                mul(&rt, &mul(&d, &r))
            };
            let (a, b) = (block(w_rot), block(w_t));
            let mut info: M6 = [[0.0; 6]; 6];
            for i in 0..3 {
                for j in 0..3 {
                    info[i][j] = a[i][j];
                    info[i + 3][j + 3] = b[i][j];
                }
            }
            Edge {
                a: ka,
                b: kb,
                z,
                info,
                odo: false,
            }
        })
        .collect()
}

/// The trunks at the poses `poses` (after the coarse solve): each tree's passes ([`nodes`]),
/// joined where their centres lie within `join` (passes of different trees, of radii within
/// 30 % and 2 cm) or the anchor pass's `pull` (passes of one tree), never two trees seen at
/// the same time, never a tree in the solve with one held out of it. A tree's passes that do
/// not come together stay apart: the far ones were another stem.
pub fn join(
    fits: &[Fit],
    kfs: &[Keyframe],
    poses: &[Pose],
    radius: &[[f64; SLICES]],
    used: &dyn Fn(usize) -> bool,
    acfg: &AnchorConfig,
    cfg: &ConstConfig,
) -> Assoc {
    let node = nodes(fits, kfs, acfg.pass_gap);
    let n = node.iter().map(|v| *v as usize + 1).max().unwrap_or(0);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, f) in fits.iter().enumerate() {
        if !f.photo {
            members[node[i] as usize].push(i);
        }
    }
    struct Node {
        tree: usize,
        c: P2,
        r: f64,
        t: [f64; 2],
    }
    let info: Vec<Option<Node>> = members
        .iter()
        .map(|list| {
            let first = list.first()?;
            let tree = fits[*first].tree;
            let c: Vec<[f64; 3]> = list
                .iter()
                .map(|&i| poses[fits[i].k].apply(fits[i].q))
                .collect();
            let mid =
                |a: usize| median(&mut c.iter().map(|v| v[a]).collect::<Vec<f64>>()).unwrap_or(0.0);
            let ts: Vec<f64> = list.iter().map(|&i| kfs[fits[i].k].t).collect();
            let mut r = radius[tree].to_vec();
            Some(Node {
                tree,
                c: [mid(0), mid(1)],
                r: median(&mut r).unwrap_or(0.1),
                t: [
                    ts.iter().copied().fold(f64::INFINITY, f64::min),
                    ts.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ],
            })
        })
        .collect();
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    let cell = acfg.pull.max(cfg.join);
    let key = |c: P2| ((c[0] / cell).floor() as i64, (c[1] / cell).floor() as i64);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, v) in info.iter().enumerate() {
        if let Some(v) = v {
            grid.entry(key(v.c)).or_default().push(i);
        }
    }
    for (i, v) in info.iter().enumerate() {
        let Some(v) = v else { continue };
        let (gx, gy) = key(v.c);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for &j in grid.get(&(gx + dx, gy + dy)).map_or(&[][..], |l| &l[..]) {
                    if j <= i {
                        continue;
                    }
                    let w = info[j].as_ref().unwrap();
                    if used(v.tree) != used(w.tree) {
                        continue;
                    }
                    let d = (v.c[0] - w.c[0]).hypot(v.c[1] - w.c[1]);
                    let ok = if v.tree == w.tree {
                        d <= acfg.pull
                    } else {
                        d <= cfg.join && (v.r - w.r).abs() <= 0.3 * v.r.max(w.r) + 0.02
                    };
                    if ok {
                        pairs.push((d, i, j));
                    }
                }
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut parent: Vec<usize> = (0..n).collect();
    let mut comp: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for (_, i, j) in pairs {
        let (a, b) = (root(&mut parent, i), root(&mut parent, j));
        if a == b {
            continue;
        }
        // Two trees seen at the same time are two trunks.
        let clash = comp[a].iter().any(|&x| {
            comp[b].iter().any(|&y| {
                let (u, v) = (info[x].as_ref().unwrap(), info[y].as_ref().unwrap());
                u.tree != v.tree
                    && u.t[0] <= v.t[1] + acfg.pass_gap
                    && v.t[0] <= u.t[1] + acfg.pass_gap
            })
        });
        if clash {
            continue;
        }
        parent[b] = a;
        let moved = std::mem::take(&mut comp[b]);
        comp[a].extend(moved);
    }
    let group: Vec<u32> = fits
        .iter()
        .enumerate()
        .map(|(i, f)| {
            if f.photo {
                // A photo bearing joins the trunk of its tree's pass nearest in time.
                let t = kfs[f.k].t;
                let best = info
                    .iter()
                    .enumerate()
                    .filter_map(|(m, v)| v.as_ref().filter(|v| v.tree == f.tree).map(|v| (m, v)))
                    .min_by(|x, y| {
                        let d = |v: &Node| (v.t[0] - t).max(t - v.t[1]).max(0.0);
                        d(x.1).total_cmp(&d(y.1))
                    });
                best.map_or(DROP, |(m, _)| root(&mut parent, m) as u32)
            } else {
                root(&mut parent, node[i] as usize) as u32
            }
        })
        .collect();
    Assoc { group, node }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::I3;

    fn ring(c: P2, r: f64, z: f64) -> Vec<[f32; 3]> {
        // A trunk's face: a column of returns on a half circle, every 0.1 m of height.
        let mut out = Vec::new();
        for h in 0..30 {
            for s in 0..8 {
                let a = std::f64::consts::PI * (0.5 + f64::from(s) / 8.0);
                out.push([
                    (c[0] + r * a.cos()) as f32,
                    (c[1] + r * a.sin()) as f32,
                    (z - 1.0 + f64::from(h) * 0.1) as f32,
                ]);
            }
        }
        out
    }

    #[test]
    fn a_pattern_is_found_where_it_was_moved() {
        // Eight trunks; window b's points show them turned 3° about the pattern's middle and
        // shifted (2.4, −1.6) m. Ground everywhere.
        let trunks: Vec<P2> = vec![
            [3.0, 4.0],
            [7.0, -2.0],
            [-4.0, 5.0],
            [-6.0, -3.0],
            [1.0, -6.0],
            [9.0, 6.0],
            [-9.0, 1.0],
            [5.0, 9.0],
        ];
        let pivot = [
            trunks.iter().map(|t| t[0]).sum::<f64>() / 8.0,
            trunks.iter().map(|t| t[1]).sum::<f64>() / 8.0,
        ];
        let truth = Found {
            a: 0,
            b: 1,
            theta: 3f64.to_radians(),
            shift: [2.4, -1.6],
            pivot,
            score: 0.0,
            found: 0,
            second: 0.0,
            trunks: 8,
            moved: 0.0,
        };
        let mut points = Vec::new();
        for t in &trunks {
            points.extend(ring(truth.apply(*t), 0.15, 1.3));
        }
        for i in -100..100 {
            for j in -100..100 {
                points.push([i as f32 * 0.15, j as f32 * 0.15, 0.0]);
            }
        }
        let kf = Keyframe {
            id: 0,
            t: 0.0,
            travel: 0.0,
            pose: Pose { r: I3, t: [0.0; 3] },
            points,
        };
        let cfg = ConstConfig::default();
        let ras = Raster::build(std::slice::from_ref(&kf), &[kf.pose], &[0], &cfg).unwrap();
        let tpl: Vec<Template> = trunks
            .iter()
            .enumerate()
            .map(|(i, c)| Template {
                tree: i,
                c: *c,
                r: 0.15,
                z: 1.3,
            })
            .collect();
        let (theta, shift, p, score, found, second) = search(&tpl, &ras, &cfg).unwrap();
        let got = Found {
            a: 0,
            b: 1,
            theta,
            shift,
            pivot: p,
            score,
            found,
            second,
            trunks: 8,
            moved: 0.0,
        };
        assert_eq!(found, 8, "score {score}, second {second}");
        assert!(second < 0.7 * score, "score {score}, second {second}");
        for t in &trunks {
            let (u, v) = (got.apply(*t), truth.apply(*t));
            assert!((u[0] - v[0]).hypot(u[1] - v[1]) < 0.1, "{u:?} {v:?}");
        }
    }

    fn kf(id: usize, t: f64) -> Keyframe {
        Keyframe {
            id: id as u32,
            t,
            travel: t,
            pose: Pose { r: I3, t: [0.0; 3] },
            points: Vec::new(),
        }
    }

    fn sighting(k: usize, tree: usize, c: P2) -> Fit {
        Fit {
            k,
            tree,
            slice: 2,
            q: [c[0], c[1], 1.3],
            w: [[1e4, 0.0], [0.0, 1e4]],
            view: [1.0, 0.0],
            range: 5.0,
            straight: true,
            inliers: 50,
            arc: 2.0,
            rms: 0.01,
            photo: false,
            cal: None,
        }
    }

    #[test]
    fn passes_join_by_place_but_not_two_trees_at_once_nor_held_with_used() {
        // Keyframes 0-1 at t 0-5, 2-3 at t 100-105. Poses all at the origin, so a sighting's
        // q is its place.
        let kfs: Vec<Keyframe> = [0.0, 5.0, 100.0, 105.0]
            .iter()
            .enumerate()
            .map(|(i, t)| kf(i, *t))
            .collect();
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let mut fits = Vec::new();
        for k in 0..2 {
            fits.push(sighting(k, 0, [0.0, 0.0])); // tree 0, early
            fits.push(sighting(k, 2, [0.15, 0.0])); // tree 2, early, beside tree 0
            fits.push(sighting(k, 4, [10.0, 0.0])); // tree 4, early
        }
        for k in 2..4 {
            fits.push(sighting(k, 1, [0.1, 0.0])); // tree 1, late: nearest tree 2, then tree 0
            fits.push(sighting(k, 3, [0.05, 0.05])); // tree 3, late, held out
            fits.push(sighting(k, 4, [13.0, 0.0])); // tree 4's late pass is another stem
        }
        let radius = vec![[0.1; SLICES]; 5];
        let used = |t: usize| t != 3;
        let a = join(
            &fits,
            &kfs,
            &poses,
            &radius,
            &used,
            &AnchorConfig::default(),
            &ConstConfig::default(),
        );
        let g = |tree: usize, k: usize| {
            a.group[fits
                .iter()
                .position(|f| f.tree == tree && f.k == k)
                .unwrap()]
        };
        // Tree 1 joins one early tree, and never both (they were seen at once).
        assert!(g(1, 2) == g(0, 0) || g(1, 2) == g(2, 0));
        assert_ne!(g(0, 0), g(2, 0));
        // The held-out tree joins none of them.
        for t in [0, 1, 2] {
            assert_ne!(g(3, 2), g(t, if t == 1 { 2 } else { 0 }));
        }
        // Tree 4's two passes, 3 m apart, stay two trunks.
        assert_ne!(g(4, 0), g(4, 2));
    }

    #[test]
    fn an_edge_moves_the_later_window_back_onto_the_pattern() {
        // Window 0's pattern stands 1 m further along x in window 3's points: window 3's
        // keyframe belongs 1 m back.
        let mut kfs = vec![kf(0, 0.0), kf(1, 100.0)];
        kfs[1].pose.t = [5.0, 0.0, 0.0];
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let f = Found {
            a: 0,
            b: 3,
            theta: 0.0,
            shift: [1.0, 0.0],
            pivot: [2.0, 2.0],
            score: 8.0,
            found: 8,
            second: 1.0,
            trunks: 8,
            moved: 1.0,
        };
        let e = edges(&[f], &kfs, &poses, &ConstConfig::default());
        assert_eq!((e[0].a, e[0].b), (0, 1));
        assert!(
            (e[0].z.t[0] - 4.0).abs() < 1e-9 && e[0].z.t[1].abs() < 1e-9,
            "{:?}",
            e[0].z.t
        );
    }
}
