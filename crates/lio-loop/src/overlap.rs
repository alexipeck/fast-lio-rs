//! Matching every overlapping pair (`--overlap`).
//!
//! [`crate::candidates`] looks for a keyframe only in older keyframes the odometry puts within
//! `reach` (3 m) plus the drift allowed, at least `min_travel` (15 m) of travel back: a revisit
//! of the same place. Keyframes on neighbouring lanes 5 to 20 m apart see the same trees but are
//! never paired. This module pairs keyframes by what they see: each keyframe's points within the
//! fit's range, placed at the current poses, counted in coarse cells; two keyframes are paired
//! when a share of the smaller view's cells is in both. The searches then run as any other
//! ([`crate::run_jobs`]) and are accepted by the same checks, with two more: a confirming
//! neighbour must have matched the same stretch of old map ([`crate::LoopConfig::agree_pair`]),
//! and where trunk sightings exist, the trunks the match brings together must agree
//! ([`trunks_agree`]).

use std::collections::HashMap;

use crate::anchor::Fit;
use crate::keyframe::{Keyframe, cell_key};
use crate::math::{V3, add, sub};
use crate::register::{Match, Window};
use crate::{Job, LoopConfig};

#[derive(Clone, Copy, Debug)]
pub struct OverlapConfig {
    /// Side of the cells a keyframe's view is counted in (m).
    pub cell: f32,
    /// Points further than this from the sensor are left out of the view (m): the fit's range.
    pub range: f32,
    /// Two keyframes are paired when this share of the smaller view's cells is in both,
    pub min_share: f64,
    /// their sensors are at most this far apart, horizontally, plus the drift allowed (m),
    pub reach: f64,
    /// and at least `min_travel` (m, [`LoopConfig::min_travel`]) of travel lies between them.
    /// Outside the revisit gate, a pair counts only when the travel between them is at least
    /// `near_ratio` times the distance between the sensors: another pass (a neighbouring lane,
    /// the way back), not the track just followed, whose relative pose the odometry already
    /// holds (at 1.5, slow wiggling stretches of one lane on the sim still passed and recovered
    /// drift that was added after the fact). Pairs closer in travel than `min_travel` count when they are this far apart in
    /// travel (m, 0: none) and pass the same test: a turn onto the next lane.
    pub near_travel: f64,
    pub near_ratio: f64,
    /// Old passes tried a keyframe, most shared first.
    pub passes: usize,
    /// At most this many searches in all (0: no bound), most shared kept.
    pub max_jobs: usize,
    /// A neighbour confirming a match must have matched an old keyframe within this many.
    pub agree_pair: usize,
    /// The trunks a match brings together must agree to this (m, median horizontal distance;
    /// 0: not checked, the default: on flight-1 few matches had trunks seen from both sides,
    /// and real trunk centres seen from opposite sides differ by the near-face offset).
    pub trunk_tol: f64,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            cell: 2.0,
            range: 30.0,
            min_share: 0.3,
            reach: 20.0,
            near_travel: 0.0,
            near_ratio: 3.0,
            passes: 4,
            max_jobs: 4000,
            agree_pair: 9,
            trunk_tol: 0.0,
        }
    }
}

/// Which gate a pair passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Inside [`crate::candidates`]' gate: the same place, revisited.
    Revisit,
    /// Far in travel, further apart than that gate, on another pass: a neighbouring lane or
    /// the way back.
    Lane,
    /// Near in travel, on a turn ([`OverlapConfig::near_travel`]).
    Near,
}

/// A search found by view overlap.
#[derive(Clone, Copy, Debug)]
pub struct OverlapJob {
    pub job: Job,
    /// Share of the smaller view's cells in both views.
    pub share: f64,
    pub kind: Kind,
}

/// Each keyframe's view at `poses[k]`: the cells its points within `range` fall in, sorted.
pub fn views(kfs: &[Keyframe], cfg: &OverlapConfig) -> Vec<Vec<u64>> {
    let r2 = cfg.range * cfg.range;
    kfs.iter()
        .map(|k| {
            let mut v: Vec<u64> = k
                .points
                .iter()
                .filter(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= r2)
                .map(|p| {
                    let w = k
                        .pose
                        .apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                    cell_key([w[0] as f32, w[1] as f32, w[2] as f32], cfg.cell)
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect()
}

/// Cells in both views, for every pair `(a, b)` with `a < b` (at `a * n + b`).
pub fn shared(views: &[Vec<u64>]) -> Vec<u32> {
    let n = views.len();
    let mut by_cell: HashMap<u64, Vec<u32>> = HashMap::new();
    for (k, v) in views.iter().enumerate() {
        for &c in v {
            by_cell.entry(c).or_default().push(k as u32);
        }
    }
    let mut count = vec![0u32; n * n];
    for list in by_cell.values() {
        for (x, &a) in list.iter().enumerate() {
            let row = a as usize * n;
            for &b in &list[x + 1..] {
                count[row + b as usize] += 1;
            }
        }
    }
    count
}

/// The searches by view overlap, at the keyframes' current poses. The drift window and the
/// stride over old keyframes are [`crate::candidates`]' own.
pub fn overlap_candidates(
    kfs: &[Keyframe],
    cfg: &LoopConfig,
    ocfg: &OverlapConfig,
) -> Vec<OverlapJob> {
    let n = kfs.len();
    let views = views(kfs, ocfg);
    let count = shared(&views);
    let stride = cfg.target_stride.max(1);
    // An old keyframe this near in index shares the new one's own points in its map.
    let apart = 2 * cfg.register.target_span + 1;
    let mut jobs = Vec::new();
    for i in 0..n {
        let k = &kfs[i];
        // (share, j, kind, window) of the best old keyframe in each run of neighbouring ones.
        let mut passes: Vec<(f64, usize, Kind, Window)> = Vec::new();
        let mut last_j = usize::MAX;
        for j in (0..i).step_by(stride) {
            if i - j < apart || views[i].is_empty() || views[j].is_empty() {
                continue;
            }
            let o = &kfs[j];
            let gap = k.travel - o.travel;
            let d = sub(k.pose.t, o.pose.t);
            let flat = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let drift = (cfg.drift0 + cfg.drift1 * gap).min(cfg.drift_max);
            let kind = if gap >= cfg.min_travel {
                if flat <= cfg.reach + drift && d[2].abs() <= cfg.height0 + cfg.height1 * gap {
                    Kind::Revisit
                } else if gap >= ocfg.near_ratio * flat {
                    Kind::Lane
                } else {
                    // The track just followed: the odometry holds it.
                    continue;
                }
            } else if ocfg.near_travel > 0.0
                && gap >= ocfg.near_travel
                && gap >= ocfg.near_ratio * flat
            {
                Kind::Near
            } else {
                continue;
            };
            if flat > ocfg.reach + drift {
                continue;
            }
            let both = count[j * n + i] as usize;
            let share = both as f64 / views[i].len().min(views[j].len()) as f64;
            if share < ocfg.min_share {
                continue;
            }
            let window = Window {
                xy: drift,
                z: (cfg.height0 + cfg.height1 * gap).min(1.2),
                yaw: (cfg.yaw0 + cfg.yaw1 * gap).min(cfg.yaw_max),
            };
            if last_j != usize::MAX && j - last_j <= 2 * stride {
                let p = passes.last_mut().unwrap();
                if share > p.0 {
                    *p = (share, j, kind, window);
                }
            } else {
                passes.push((share, j, kind, window));
            }
            last_j = j;
        }
        passes.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (share, j, kind, window) in passes.into_iter().take(ocfg.passes) {
            jobs.push(OverlapJob {
                job: Job { i, j, window },
                share,
                kind,
            });
        }
    }
    if ocfg.max_jobs > 0 && jobs.len() > ocfg.max_jobs {
        jobs.sort_by(|a, b| {
            b.share
                .total_cmp(&a.share)
                .then((a.job.i, a.job.j).cmp(&(b.job.i, b.job.j)))
        });
        jobs.truncate(ocfg.max_jobs);
        jobs.sort_by_key(|o| (o.job.i, o.job.j));
    }
    jobs
}

/// What the trunks say of a match: (trunk slices seen from both sides, median horizontal
/// distance between their centres with the match's correction, and without it).
pub fn trunk_gap(
    kfs: &[Keyframe],
    m: &Match,
    by_kf: &[Vec<&Fit>],
    span: usize,
) -> (usize, f64, f64) {
    let lo = m.j.saturating_sub(span);
    let hi = (m.j + span).min(kfs.len() - 1);
    // The old map's centre of each trunk slice: the mean over its sightings in the span.
    let mut old: HashMap<(usize, usize), (V3, f64)> = HashMap::new();
    for k in lo..=hi {
        for f in &by_kf[k] {
            let c = kfs[k].pose.apply(f.q);
            let e = old.entry((f.tree, f.slice)).or_insert(([0.0; 3], 0.0));
            e.0 = add(e.0, c);
            e.1 += 1.0;
        }
    }
    let (mut with, mut without) = (Vec::new(), Vec::new());
    for f in &by_kf[m.i] {
        let Some((s, n)) = old.get(&(f.tree, f.slice)) else {
            continue;
        };
        let b = [s[0] / n, s[1] / n];
        let a0 = kfs[m.i].pose.apply(f.q);
        let a1 = m.fix.apply(a0);
        with.push((a1[0] - b[0]).hypot(a1[1] - b[1]));
        without.push((a0[0] - b[0]).hypot(a0[1] - b[1]));
    }
    let median = |v: &mut Vec<f64>| {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    (with.len(), median(&mut with), median(&mut without))
}

/// A match is kept by the trunks when none are seen from both sides, or their centres agree
/// to `tol` at the median with its correction.
pub fn trunks_agree(gap: (usize, f64, f64), tol: f64) -> bool {
    gap.0 == 0 || gap.1 <= tol
}

/// Every LiDAR sighting by its keyframe.
pub fn fits_by_keyframe(fits: &[Fit], n: usize) -> Vec<Vec<&Fit>> {
    let mut by: Vec<Vec<&Fit>> = vec![Vec::new(); n];
    for f in fits.iter().filter(|f| !f.photo) {
        by[f.k].push(f);
    }
    by
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Pose;

    /// A row of posts every 2 m along x at y = 0, 10 and 20 (three lanes of trees), seen as
    /// points in a keyframe's frame from a sensor at `at` (heading along x).
    fn keyframe(id: usize, at: V3, travel: f64) -> Keyframe {
        let mut points = Vec::new();
        for lane in 0..3 {
            for post in 0..60 {
                for h in 0..10 {
                    let w = [post as f64 * 2.0, lane as f64 * 10.0, h as f64 * 0.5];
                    let d = sub(w, at);
                    if d[0] * d[0] + d[1] * d[1] <= 25.0 * 25.0 {
                        points.push([d[0] as f32, d[1] as f32, d[2] as f32]);
                    }
                }
            }
        }
        Keyframe {
            id: id as u32,
            t: id as f64,
            travel,
            pose: Pose {
                r: crate::math::I3,
                t: at,
            },
            points,
        }
    }

    /// Three lanes 7 m apart, flown out, back and out again, one keyframe a metre, with turns
    /// of 7 m between them.
    fn lanes() -> Vec<Keyframe> {
        let mut kfs = Vec::new();
        let mut travel = 0.0;
        let mut push = |kfs: &mut Vec<Keyframe>, p: V3| {
            if let Some(last) = kfs.last() {
                let l: &Keyframe = last;
                travel += crate::math::norm(sub(p, l.pose.t));
            }
            let id = kfs.len();
            kfs.push(keyframe(id, p, travel));
        };
        for x in 0..=100 {
            push(&mut kfs, [x as f64, 3.0, 1.0]);
        }
        for y in 1..=7 {
            push(&mut kfs, [100.0, 3.0 + y as f64, 1.0]);
        }
        for x in (0..100).rev() {
            push(&mut kfs, [x as f64, 10.0, 1.0]);
        }
        for y in 1..=7 {
            push(&mut kfs, [0.0, 10.0 + y as f64, 1.0]);
        }
        for x in 1..=100 {
            push(&mut kfs, [x as f64, 17.0, 1.0]);
        }
        kfs
    }

    #[test]
    fn shared_cells_count_both_views() {
        let v = vec![vec![1, 2, 3], vec![2, 3, 4], vec![9]];
        let c = shared(&v);
        assert_eq!(c[1], 2);
        assert_eq!(c[2], 0);
        assert_eq!(c[3 + 2], 0);
    }

    #[test]
    fn neighbouring_lanes_are_paired() {
        let kfs = lanes();
        let cfg = LoopConfig::default();
        let ocfg = OverlapConfig::default();
        // The baseline never pairs lanes 7 m apart: they are further than its reach.
        let base = crate::candidates(&kfs, &cfg);
        let lane2 = 108..208;
        assert!(
            base.iter().all(|j| !lane2.contains(&j.i)),
            "{} baseline jobs on lane 2",
            base.len()
        );
        let jobs = overlap_candidates(&kfs, &cfg, &ocfg);
        // Every keyframe of the second lane away from the turns finds the first lane.
        for i in 115..200 {
            let found = jobs
                .iter()
                .any(|o| o.job.i == i && o.job.j <= 100 && o.kind == Kind::Lane);
            assert!(found, "keyframe {i} not paired with lane 1");
        }
        // The third lane finds both older lanes.
        let k = 260;
        let js: Vec<usize> = jobs
            .iter()
            .filter(|o| o.job.i == k)
            .map(|o| o.job.j)
            .collect();
        assert!(js.iter().any(|&j| j <= 100), "{js:?}");
        assert!(js.iter().any(|&j| (108..208).contains(&j)), "{js:?}");
        // No pair close enough in index to share the new keyframe's own points, none near in
        // time (off by default), at most `passes` a keyframe, and old keyframes on the stride.
        let apart = 2 * cfg.register.target_span + 1;
        for o in &jobs {
            assert!(o.job.i - o.job.j >= apart);
            if o.kind != Kind::Revisit {
                let d = sub(kfs[o.job.i].pose.t, kfs[o.job.j].pose.t);
                let gap = kfs[o.job.i].travel - kfs[o.job.j].travel;
                assert!(gap >= ocfg.near_ratio * d[0].hypot(d[1]), "{o:?}");
            }
            assert!(kfs[o.job.i].travel - kfs[o.job.j].travel >= cfg.min_travel);
            assert_eq!(o.job.j % cfg.target_stride, 0);
            assert!(o.share >= ocfg.min_share);
        }
        for i in 0..kfs.len() {
            assert!(jobs.iter().filter(|o| o.job.i == i).count() <= ocfg.passes);
        }
    }

    #[test]
    fn the_track_just_followed_is_not_paired() {
        // One lane: every pair is the track just followed, which the odometry holds.
        let kfs: Vec<Keyframe> = lanes().into_iter().take(101).collect();
        let jobs = overlap_candidates(&kfs, &LoopConfig::default(), &OverlapConfig::default());
        assert!(jobs.is_empty(), "{} pairs on one lane", jobs.len());
    }

    #[test]
    fn near_pairs_only_on_a_turn() {
        let kfs = lanes();
        let cfg = LoopConfig::default();
        let ocfg = OverlapConfig {
            near_travel: 5.0,
            near_ratio: 1.5,
            ..OverlapConfig::default()
        };
        let jobs = overlap_candidates(&kfs, &cfg, &ocfg);
        let near: Vec<&OverlapJob> = jobs.iter().filter(|o| o.kind == Kind::Near).collect();
        assert!(!near.is_empty());
        for o in near {
            let d = sub(kfs[o.job.i].pose.t, kfs[o.job.j].pose.t);
            let gap = kfs[o.job.i].travel - kfs[o.job.j].travel;
            assert!(gap >= ocfg.near_ratio * d[0].hypot(d[1]), "{o:?}");
        }
    }

    #[test]
    fn the_bound_keeps_the_most_shared() {
        let kfs = lanes();
        let cfg = LoopConfig::default();
        let all = overlap_candidates(&kfs, &cfg, &OverlapConfig::default());
        let ocfg = OverlapConfig {
            max_jobs: 50,
            ..OverlapConfig::default()
        };
        let few = overlap_candidates(&kfs, &cfg, &ocfg);
        assert_eq!(few.len(), 50);
        let least = few.iter().map(|o| o.share).fold(f64::MAX, f64::min);
        let left = all
            .iter()
            .filter(|o| !few.iter().any(|f| f.job.i == o.job.i && f.job.j == o.job.j))
            .map(|o| o.share)
            .fold(0.0, f64::max);
        assert!(left <= least);
    }

    #[test]
    fn trunks_judge_a_match() {
        // Keyframe 5 sees a trunk at (10, 0); keyframes 0..=2 see it at (10.3, 0): the old map
        // is 0.3 m off. A match that moves keyframe 5 by +0.3 m in x agrees, one by -0.3 m not.
        let kf = |id: usize, x: f64| Keyframe {
            id: id as u32,
            t: id as f64,
            travel: id as f64,
            pose: Pose {
                r: crate::math::I3,
                t: [x, 0.0, 0.0],
            },
            points: Vec::new(),
        };
        let kfs: Vec<Keyframe> = (0..6).map(|k| kf(k, k as f64)).collect();
        let fit = |k: usize, x: f64| Fit {
            k,
            tree: 0,
            slice: 1,
            q: [x - k as f64, 0.0, 1.3],
            w: [[1.0, 0.0], [0.0, 1.0]],
            view: [1.0, 0.0],
            range: 10.0,
            straight: true,
            inliers: 50,
            arc: 1.0,
            rms: 0.01,
            photo: false,
            cal: None,
        };
        let fits: Vec<Fit> = vec![fit(0, 10.3), fit(1, 10.3), fit(2, 10.3), fit(5, 10.0)];
        let by = fits_by_keyframe(&fits, kfs.len());
        let m = |dx: f64| Match {
            i: 5,
            j: 1,
            fix: Pose {
                r: crate::math::I3,
                t: [dx, 0.0, 0.0],
            },
            coarse: 1.0,
            share: 1.0,
            matched: 1000,
            inliers: 1000,
            rms: 0.01,
            hold: 0.2,
            info: [[0.0; 6]; 6],
            slide: [0.0; 6],
        };
        let good = trunk_gap(&kfs, &m(0.3), &by, 2);
        assert_eq!(good.0, 1);
        assert!(good.1 < 1e-9 && (good.2 - 0.3).abs() < 1e-9);
        assert!(trunks_agree(good, 0.15));
        let bad = trunk_gap(&kfs, &m(-0.3), &by, 2);
        assert!(!trunks_agree(bad, 0.15));
        // Nothing to judge by: kept.
        let none = trunk_gap(&kfs, &m(-0.3), &fits_by_keyframe(&[], 6), 2);
        assert!(trunks_agree(none, 0.15));
    }
}
