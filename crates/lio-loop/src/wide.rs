//! Trunks under large drift (`--wide`).
//!
//! The tree-anchor pass ([`crate::anchor`]) takes a sighting into its trunk's landmark only
//! within `pull` (0.5 m) of where most of the trunk's sightings put it. The trees come from
//! Arbor on the pass's own cloud, laid on the drifted path, so a trunk seen on two passes
//! metres apart is two trees in Arbor's table (or one, whose far sightings are another stem),
//! and the revisit gets no correction.
//!
//! This module says which sightings are of one trunk when the passes over it lie metres
//! apart ([`Assoc`]), and solves with that: first coarse, every pass's sightings of a trunk
//! held together only among themselves so that passes metres apart still pull on each other,
//! then fine, as [`crate::anchor::settle_from`] does, every sighting within `pull` of its
//! trunk's median.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::anchor::{AnchorConfig, Fit, Tree, median};
use crate::graph::{self, Edge, Landmark, PointObs};
use crate::keyframe::Keyframe;
use crate::math::{Pose, V3};

/// Which trunk each sighting is of, and the pass it belongs to: `group[i]` and `node[i]` for
/// sighting `i` of the list it was made for. Sightings of one group are one landmark (a slice
/// each); a node is one tree's sightings on one pass, held together by `pull` in the coarse
/// rounds. [`DROP`] leaves a sighting out.
#[derive(Clone, Debug, Default)]
pub struct Assoc {
    pub group: Vec<u32>,
    pub node: Vec<u32>,
}

pub const DROP: u32 = u32::MAX;

/// What `--wide` solves with: the association, the edges the trunk patterns gave
/// ([`crate::constellation`]) and the poses the coarse solve on them reached (where the
/// association was read). `plain`: nothing was found, and the pass runs as without `--wide`.
#[derive(Clone, Debug)]
pub struct Plan {
    pub assoc: Assoc,
    pub edges: Vec<Edge>,
    pub from: Vec<Pose>,
    pub plain: bool,
}

/// The passes over each tree: sightings of one tree with no gap longer than `pass_gap` between
/// keyframes. Returns a node number for each sighting (photos too).
pub fn nodes(fits: &[Fit], kfs: &[Keyframe], pass_gap: f64) -> Vec<u32> {
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, f) in fits.iter().enumerate() {
        by.entry(f.tree).or_default().push(i);
    }
    let mut node = vec![0u32; fits.len()];
    let mut next = 0u32;
    for list in by.values_mut() {
        list.sort_by(|a, b| {
            kfs[fits[*a].k]
                .t
                .total_cmp(&kfs[fits[*b].k].t)
                .then(a.cmp(b))
        });
        let mut last = f64::NEG_INFINITY;
        for &i in list.iter() {
            let t = kfs[fits[i].k].t;
            if t - last > pass_gap {
                next += 1;
            }
            last = t;
            node[i] = next - 1;
        }
    }
    node
}

/// The association of the anchor pass without `--wide`: each tree its own group.
pub fn by_tree(fits: &[Fit], kfs: &[Keyframe], pass_gap: f64) -> Assoc {
    Assoc {
        group: fits.iter().map(|f| f.tree as u32).collect(),
        node: nodes(fits, kfs, pass_gap),
    }
}

/// An association read from a file (`--wide-map`, for tests against a known answer): lines of
/// `treeID t0 t1 group` (tab or space separated, times on the sensor clock). A sighting of that
/// tree in a keyframe between t0 and t1 joins that group; sightings no line names stay their
/// tree's own.
pub fn read_map(
    path: &Path,
    fits: &[Fit],
    kfs: &[Keyframe],
    trees: &[Tree],
    pass_gap: f64,
) -> io::Result<Assoc> {
    let mut rows: HashMap<u32, Vec<(f64, f64, u32)>> = HashMap::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 4 {
            continue;
        }
        let (Ok(id), Ok(t0), Ok(t1), Ok(g)) = (
            f[0].parse::<u32>(),
            f[1].parse::<f64>(),
            f[2].parse::<f64>(),
            f[3].parse::<u32>(),
        ) else {
            continue;
        };
        rows.entry(id).or_default().push((t0, t1, g));
    }
    let base = trees.len() as u32;
    let mut a = by_tree(fits, kfs, pass_gap);
    for (i, f) in fits.iter().enumerate() {
        let t = kfs[f.k].t;
        if let Some(r) = rows.get(&trees[f.tree].id) {
            if let Some((_, _, g)) = r.iter().find(|(t0, t1, _)| (*t0..=*t1).contains(&t)) {
                a.group[i] = base + g;
            }
        }
    }
    Ok(a)
}

type P2 = [f64; 2];

/// As [`crate::anchor::landmarks`], with the trunks of `assoc`: one landmark a group and slice.
/// `coarse`: a sighting is kept within `pull` of its own pass's median (its node), so passes
/// metres apart stay in one landmark; else within `pull` of the whole landmark's median.
pub fn landmarks(
    fits: &[Fit],
    assoc: &Assoc,
    poses: &[Pose],
    start: &[Pose],
    used: &dyn Fn(usize) -> bool,
    coarse: bool,
    cfg: &AnchorConfig,
) -> Vec<Landmark> {
    let mut by: BTreeMap<(u32, usize), Vec<usize>> = BTreeMap::new();
    for (i, f) in fits.iter().enumerate() {
        if used(f.tree) && assoc.group[i] != DROP {
            by.entry((assoc.group[i], f.slice)).or_default().push(i);
        }
    }
    let place = |i: usize| -> V3 { poses[fits[i].k].apply(fits[i].q) };
    let within = |list: &[usize]| -> Vec<usize> {
        let c: Vec<V3> = list.iter().map(|&i| place(i)).collect();
        let mid = |axis: usize| median(&mut c.iter().map(|v| v[axis]).collect::<Vec<f64>>());
        let (Some(mx), Some(my)) = (mid(0), mid(1)) else {
            return Vec::new();
        };
        list.iter()
            .zip(&c)
            .filter(|(_, v)| (v[0] - mx).hypot(v[1] - my) <= cfg.pull)
            .map(|(i, _)| *i)
            .collect()
    };
    let mut kept: Vec<Vec<usize>> = Vec::new();
    let mut held: Vec<P2> = Vec::new();
    for list in by.into_values() {
        let near: Vec<usize> = if coarse {
            let mut per: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for &i in &list {
                per.entry(assoc.node[i]).or_default().push(i);
            }
            let mut out = Vec::new();
            for part in per.values() {
                // A photo bearing alone is not a pass: it says nothing along its line of sight.
                let w = within(part);
                if w.iter().any(|&i| !fits[i].photo) {
                    out.extend(w);
                }
            }
            out
        } else {
            within(&list)
        };
        if near.len() >= 2 {
            let at = |axis: usize| {
                median(
                    &mut near
                        .iter()
                        .map(|&i| start[fits[i].k].apply(fits[i].q)[axis])
                        .collect::<Vec<f64>>(),
                )
                .unwrap_or(0.0)
            };
            held.push([at(0), at(1)]);
            kept.push(near);
        }
    }
    let mut count: HashMap<usize, f64> = HashMap::new();
    for &i in kept.iter().flatten() {
        if !fits[i].photo {
            *count.entry(fits[i].k).or_default() += 1.0;
        }
    }
    kept.iter()
        .zip(&held)
        .map(|(list, at)| Landmark {
            prior: Some((*at, 1.0 / (cfg.hold * cfg.hold))),
            obs: list
                .iter()
                .map(|&i| {
                    let f = &fits[i];
                    let s = if f.photo {
                        1.0
                    } else {
                        (cfg.keyframe_cap / count[&f.k]).min(1.0)
                    };
                    PointObs {
                        k: f.k,
                        q: f.q,
                        w: [
                            [s * f.w[0][0], s * f.w[0][1]],
                            [s * f.w[1][0], s * f.w[1][1]],
                        ],
                        cal: f.cal,
                    }
                })
                .collect(),
        })
        .collect()
}

/// For looking at a run: each group of two nodes or more, its nodes' median places at `poses`.
fn debug_groups(fits: &[Fit], assoc: &Assoc, poses: &[Pose], used: &dyn Fn(usize) -> bool) {
    let mut by: BTreeMap<u32, BTreeMap<u32, Vec<usize>>> = BTreeMap::new();
    for (i, f) in fits.iter().enumerate() {
        if used(f.tree) && assoc.group[i] != DROP && !f.photo {
            by.entry(assoc.group[i])
                .or_default()
                .entry(assoc.node[i])
                .or_default()
                .push(i);
        }
    }
    for (g, nodes) in by.iter().filter(|(_, n)| n.len() > 1) {
        let mut line = format!("group {g}:");
        for (n, list) in nodes {
            let c: Vec<V3> = list
                .iter()
                .map(|&i| poses[fits[i].k].apply(fits[i].q))
                .collect();
            let m =
                |a: usize| median(&mut c.iter().map(|v| v[a]).collect::<Vec<f64>>()).unwrap_or(0.0);
            line += &format!(
                " node {n} tree {} k {}..{} n {} at ({:.2}, {:.2});",
                fits[list[0]].tree,
                fits[list[0]].k,
                fits[list[list.len() - 1]].k,
                list.len(),
                m(0),
                m(1)
            );
        }
        eprintln!("{line}");
    }
}

/// Settings of the `--wide` pass.
#[derive(Clone, Copy, Debug)]
pub struct WideConfig {
    /// The association is used in the solve (`--wide`); else only scored (`--wide-score`).
    pub solve: bool,
    /// Coarse rounds run until no keyframe moves this far (m), at most `coarse_rounds`.
    pub coarse_settle: f64,
    pub coarse_rounds: usize,
    /// In the coarse rounds a sighting has full weight up to this many sigmas (the fine
    /// rounds' Huber is `GraphConfig::point_huber`, 2.5). Large: the passes joined are pulled
    /// together in proportion to how far apart they lie, not with the constant force of
    /// Huber's tail, which the odometry would stop metres short.
    pub coarse_huber: f64,
    /// The fine rounds after them (off only to look at the coarse result).
    pub fine: bool,
    /// Each pass of a trunk is kept within `pull` of its own median (else, as without `--wide`,
    /// of the whole trunk's, which drops a joined pass the coarse rounds left further apart).
    pub by_pass: bool,
}

impl Default for WideConfig {
    fn default() -> Self {
        Self {
            solve: true,
            coarse_settle: 0.01,
            coarse_rounds: 10,
            coarse_huber: 1e3,
            fine: true,
            by_pass: true,
        }
    }
}

/// The solve with `assoc`: coarse rounds (each pass of a trunk held only among itself, so
/// passes metres apart pull on each other) until the keyframes settle, then fine rounds as
/// [`crate::anchor::settle_from`]. Returns the poses, the landmarks of the last round, and how
/// far the keyframe that moved most moved in each round (coarse rounds first, `coarse` of
/// them).
#[allow(clippy::too_many_arguments)]
pub fn settle(
    odo: &[Pose],
    start: &[Pose],
    from: &[Pose],
    edges: &[Edge],
    sightings: &[Fit],
    assoc: &Assoc,
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    cfg: &AnchorConfig,
    wcfg: &WideConfig,
    graph_cfg: &graph::GraphConfig,
) -> (Vec<Pose>, usize, Vec<f64>, usize) {
    let mut poses = from.to_vec();
    let (mut rounds, mut count) = (Vec::new(), 0);
    let mut coarse = 0;
    for coarse_now in [true, false] {
        let limit = match (coarse_now, wcfg.fine) {
            (true, _) => wcfg.coarse_rounds,
            (false, true) => cfg.rounds,
            (false, false) => 0,
        };
        let stop = if coarse_now {
            wcfg.coarse_settle
        } else {
            cfg.settle
        };
        for _ in 0..limit {
            // Both stages hold each pass of a trunk together by itself: the passes the
            // association joined may still lie a few decimetres apart after the coarse
            // rounds (a sighting is weak along its line of sight), and the fine rounds' Huber
            // bounds what a wrong join can do.
            let marks = landmarks(
                sightings,
                assoc,
                &poses,
                start,
                used,
                coarse_now || wcfg.by_pass,
                cfg,
            );
            count = marks.len();
            let g = graph::GraphConfig {
                point_huber: if coarse_now {
                    wcfg.coarse_huber
                } else {
                    graph_cfg.point_huber
                },
                ..*graph_cfg
            };
            let next = graph::solve_with(odo, &poses, edges, &marks, heights, &g);
            let moved = poses
                .iter()
                .zip(&next)
                .map(|(a, b)| graph::apart(a, b))
                .fold(0.0f64, f64::max);
            poses = next;
            rounds.push(moved);
            coarse += usize::from(coarse_now);
            if moved < stop {
                break;
            }
        }
        if coarse_now && std::env::var_os("LIO_WIDE_DEBUG").is_some() {
            debug_groups(sightings, assoc, &poses, used);
        }
    }
    (poses, count, rounds, coarse)
}

/// The sightings with each one's tree replaced by the first tree of its group (and those left
/// out dropped), so that [`crate::anchor::score`] scores the passes over one trunk as one
/// trunk's. Groups never mix trees held out of the solve with trees in it.
pub fn remap(fits: &[Fit], assoc: &Assoc) -> Vec<Fit> {
    let mut first: HashMap<u32, usize> = HashMap::new();
    for (f, g) in fits.iter().zip(&assoc.group) {
        let e = first.entry(*g).or_insert(f.tree);
        *e = (*e).min(f.tree);
    }
    fits.iter()
        .zip(&assoc.group)
        .filter(|(_, g)| **g != DROP)
        .map(|(f, g)| Fit {
            tree: first[g],
            ..*f
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::I3;

    fn kf(i: usize, t: f64) -> Keyframe {
        Keyframe {
            id: i as u32,
            t,
            travel: t,
            pose: Pose {
                r: I3,
                t: [t, 0.0, 0.0],
            },
            points: Vec::new(),
        }
    }

    fn fit(k: usize, tree: usize, q: V3) -> Fit {
        Fit {
            k,
            tree,
            slice: 2,
            q,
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
    fn passes_split_on_gaps() {
        let kfs: Vec<Keyframe> = (0..6)
            .map(|i| kf(i, [0.0, 1.0, 2.0, 100.0, 101.0, 300.0][i]))
            .collect();
        let fits: Vec<Fit> = (0..6).map(|k| fit(k, 0, [0.0; 3])).collect();
        assert_eq!(nodes(&fits, &kfs, 20.0), vec![0, 0, 0, 1, 1, 2]);
    }

    #[test]
    fn coarse_keeps_passes_metres_apart_fine_does_not() {
        // One trunk at x = 10 seen from two passes; the second pass's poses are 3 m off, so its
        // sightings land 3 m from the first's.
        let kfs: Vec<Keyframe> = (0..6)
            .map(|i| kf(i, [0.0, 1.0, 2.0, 100.0, 101.0, 102.0][i]))
            .collect();
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let mut fits = Vec::new();
        for k in 0..3 {
            fits.push(fit(k, 0, [10.0 - kfs[k].t, 0.0, 1.3]));
        }
        for k in 3..6 {
            fits.push(fit(k, 1, [10.0 - kfs[k].t + 3.0, 0.0, 1.3]));
        }
        let mut a = by_tree(&fits, &kfs, 20.0);
        // Apart, two landmarks of one pass each.
        let cfg = AnchorConfig::default();
        let marks = landmarks(&fits, &a, &poses, &poses, &|_| true, false, &cfg);
        assert_eq!(marks.len(), 2);
        // Joined: coarse keeps all six in one landmark, fine only the three of one side.
        for g in a.group.iter_mut() {
            *g = 7;
        }
        let marks = landmarks(&fits, &a, &poses, &poses, &|_| true, true, &cfg);
        assert_eq!(marks.len(), 1);
        assert_eq!(marks[0].obs.len(), 6);
        let marks = landmarks(&fits, &a, &poses, &poses, &|_| true, false, &cfg);
        assert_eq!(marks[0].obs.len(), 3);
    }

    #[test]
    fn a_trunk_joined_across_drift_pulls_the_revisit_back() {
        // A straight path out and back over one place: keyframes at x = 0..9 then the same
        // places again, the return drifted 2 m in y. Trunks at x = 2, 5, 8 (y = 4) seen from
        // each leg; the return's sightings are of other tree numbers. Joined by `assoc`, the
        // return comes back.
        let n = 10;
        let mut kfs = Vec::new();
        let mut truth = Vec::new();
        for i in 0..2 * n {
            let x = if i < n {
                i as f64
            } else {
                (2 * n - 1 - i) as f64
            };
            let t = i as f64 * 5.0 + if i >= n { 100.0 } else { 0.0 };
            let p = Pose {
                r: I3,
                t: [x, 0.0, 0.0],
            };
            truth.push(p);
            let mut k = kf(i, t);
            k.pose = Pose {
                r: I3,
                t: [x, if i >= n { 2.0 } else { 0.0 }, 0.0],
            };
            kfs.push(k);
        }
        let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let mut fits = Vec::new();
        for (j, tx) in [2.0, 5.0, 8.0].iter().enumerate() {
            for (i, p) in truth.iter().enumerate() {
                let q = [tx - p.t[0], 4.0 - p.t[1], 1.3];
                for s in 0..3 {
                    let mut f = fit(i, if i < n { j } else { j + 3 }, q);
                    f.slice = s;
                    fits.push(f);
                }
            }
        }
        let gcfg = graph::GraphConfig::default();
        let edges = graph::odometry_edges(&odo, &gcfg);
        let cfg = AnchorConfig::default();
        let mut a = by_tree(&fits, &kfs, 20.0);
        for (i, f) in fits.iter().enumerate() {
            a.group[i] = (f.tree % 3) as u32;
        }
        let (poses, _, _, coarse) = settle(
            &odo,
            &odo,
            &odo,
            &edges,
            &fits,
            &a,
            &|_| true,
            &[],
            &cfg,
            &WideConfig::default(),
            &gcfg,
        );
        assert!(coarse >= 1);
        // The return leg is back within a few centimetres of the out leg.
        for i in n..2 * n {
            assert!(poses[i].t[1].abs() < 0.05, "keyframe {i}: {:?}", poses[i].t);
        }
    }
}
