//! Several recordings of one site solved together (`lio-loop --session DUMP`).
//!
//! Each extra recording (a session) has its own odometry in its own world: where it started is
//! not known in the first recording's world. Gravity levels every world, so what is unknown is
//! a turn about the vertical and a shift (4 degrees of freedom), one [`Offset`] a session.
//!
//! 1. [`match_trees`]: the coarse offset, from the trunks both recordings' tree tables hold.
//!    Pairs of thick trees in the session's table are looked up among the first table's pairs
//!    of the same separation; each pairing puts the session's table on the first's, and the
//!    one under which most trees land on a tree of the first table (DBH agreeing) wins and is
//!    fitted again on all the trees that land. A table that fits two different ways nearly as
//!    well is refused.
//! 2. [`merge`]: the session's keyframes and frames are put in the first's world by that
//!    offset and appended. Its trees found in the first table take the first table's ids, so
//!    a trunk both recordings saw is one landmark; the rest join the table. Its trunk and
//!    ground returns are renumbered to the merged frames. Its clock is moved past the
//!    previous session's end, so that nothing takes two sessions' frames for one pass.
//! 3. [`chain`]: each session's odometry links only its own keyframes. A session's first
//!    keyframe is also held to its coarse place, so loosely (`PRIOR_SHIFT`, `PRIOR_TURN`) that
//!    it only gives the graph a gauge when nothing else links the session.
//! 4. [`candidates`]: redetections within each session as before, and between sessions in a
//!    fixed window about the coarse offset.
//!
//! The links between sessions are then the trunks they share (and the ground under them and
//! the terrain, where those are on) and the redetections between them; no odometry.

use std::collections::HashMap;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::anchor::{self, Tree, TrunkFrame, TrunkReturn};
use crate::graph::{self, Edge};
use crate::keyframe::{Keyframe, read_keyframes, read_tum};
use crate::math::{Pose, V3, exp, norm, sub};
use crate::register::{Match, Window};
use crate::{Job, LoopConfig, Solution, Verdict, accept, loop_edge};

/// A session's first keyframe is held to its coarse place this loosely: shift (m) and turn (rad).
pub const PRIOR_SHIFT: f64 = 50.0;
pub const PRIOR_TURN: f64 = 0.5;

/// Session `s`'s trees that are not in the first table take ids from `s` times this.
pub const ID_BASE: u32 = 1_000_000;

/// A turn about the vertical and a shift: a point `x` of a session's world is at
/// `Rz(yaw) x + t` in the first recording's world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Offset {
    pub yaw: f64,
    pub t: V3,
}

impl Offset {
    pub const NONE: Offset = Offset {
        yaw: 0.0,
        t: [0.0; 3],
    };

    pub fn pose(&self) -> Pose {
        Pose {
            r: exp([0.0, 0.0, self.yaw]),
            t: self.t,
        }
    }

    pub fn apply(&self, p: V3) -> V3 {
        self.pose().apply(p)
    }

    /// The level part of a pose: its heading and its shift.
    pub fn of(p: &Pose) -> Offset {
        Offset {
            yaw: p.r[1][0].atan2(p.r[0][0]),
            t: p.t,
        }
    }

    pub fn inv(&self) -> Offset {
        Offset::of(&self.pose().inv())
    }

    /// From `x,y,z,deg`.
    pub fn parse(s: &str) -> Result<Offset, String> {
        let v: Vec<f64> = s
            .split(',')
            .map(|x| x.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| format!("not x,y,z,deg: {s}"))?;
        match v[..] {
            [x, y, z, d] => Ok(Offset {
                yaw: d.to_radians(),
                t: [x, y, z],
            }),
            _ => Err(format!("not x,y,z,deg: {s}")),
        }
    }
}

impl std::fmt::Display for Offset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:+.3} {:+.3} {:+.3} m, {:+.3} deg",
            self.t[0],
            self.t[1],
            self.t[2],
            self.yaw.to_degrees()
        )
    }
}

/// The level offset that best puts the points `from` on `to`: the turn and the horizontal shift
/// by least squares, the height shift as the median difference.
pub fn fit_level(from: &[V3], to: &[V3]) -> Offset {
    let n = from.len().min(to.len());
    if n == 0 {
        return Offset::NONE;
    }
    let mean = |p: &[V3], a: usize| p[..n].iter().map(|v| v[a]).sum::<f64>() / n as f64;
    let (fx, fy, tx, ty) = (mean(from, 0), mean(from, 1), mean(to, 0), mean(to, 1));
    let (mut c, mut s) = (0.0, 0.0);
    for (f, t) in from.iter().zip(to) {
        let (a, b) = ([f[0] - fx, f[1] - fy], [t[0] - tx, t[1] - ty]);
        c += a[0] * b[0] + a[1] * b[1];
        s += a[0] * b[1] - a[1] * b[0];
    }
    let yaw = if n >= 2 { s.atan2(c) } else { 0.0 };
    let (sn, cs) = yaw.sin_cos();
    let mut dz: Vec<f64> = from.iter().zip(to).map(|(f, t)| t[2] - f[2]).collect();
    Offset {
        yaw,
        t: [
            tx - (cs * fx - sn * fy),
            ty - (sn * fx + cs * fy),
            median(&mut dz),
        ],
    }
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[derive(Clone, Copy, Debug)]
pub struct MatchConfig {
    /// Pairs of trees from `min_sep` to `max_sep` apart (m) are looked up,
    pub min_sep: f64,
    pub max_sep: f64,
    /// their separations agreeing within this (m),
    pub sep_tol: f64,
    /// and each tree's DBH within this share of the larger plus `dbh_abs` (m).
    pub dbh_tol: f64,
    pub dbh_abs: f64,
    /// A session tree lands on a first tree within this (m).
    pub inlier: f64,
    /// Pairs are taken among the session's this many thickest trees.
    pub base: usize,
    /// At least this many trees must land,
    pub min_trees: usize,
    /// and this many times as many as under any offset further than `distinct_shift` (m) or
    /// `distinct_turn` (rad) from it.
    pub ratio: f64,
    pub distinct_shift: f64,
    pub distinct_turn: f64,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            min_sep: 4.0,
            max_sep: 40.0,
            sep_tol: 0.3,
            dbh_tol: 0.25,
            dbh_abs: 0.03,
            inlier: 0.8,
            base: 40,
            min_trees: 6,
            ratio: 1.5,
            distinct_shift: 2.0,
            distinct_turn: 3f64.to_radians(),
        }
    }
}

/// The coarse offset of a session's tree table onto the first's.
#[derive(Clone, Debug)]
pub struct TreeMatch {
    pub offset: Offset,
    /// (first table's index, session table's index) of the trees that land on each other.
    pub pairs: Vec<(usize, usize)>,
    /// Their horizontal misfit (m, RMS) and their height differences' spread (m, median
    /// absolute deviation).
    pub rms: f64,
    pub z_spread: f64,
    /// Trees landing under the best offset (pairs counted before the fit), under the best
    /// offset distinct from it, and the number of offsets tried.
    pub best: usize,
    pub runner_up: usize,
    pub tried: usize,
}

/// The first table's trees on a grid, for the nearest tree to a point.
struct Grid {
    cell: f64,
    map: HashMap<(i64, i64), Vec<usize>>,
}

impl Grid {
    fn new(trees: &[Tree], cell: f64) -> Grid {
        let mut map: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, t) in trees.iter().enumerate() {
            map.entry(((t.x / cell).floor() as i64, (t.y / cell).floor() as i64))
                .or_default()
                .push(i);
        }
        Grid { cell, map }
    }

    /// The nearest tree within `r` (at most the cell) whose DBH agrees with `dbh`.
    fn nearest(
        &self,
        trees: &[Tree],
        p: [f64; 2],
        dbh: f64,
        r: f64,
        cfg: &MatchConfig,
    ) -> Option<(usize, f64)> {
        let (cx, cy) = (
            (p[0] / self.cell).floor() as i64,
            (p[1] / self.cell).floor() as i64,
        );
        let mut best: Option<(usize, f64)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let Some(list) = self.map.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &i in list {
                    let d = (trees[i].x - p[0]).hypot(trees[i].y - p[1]);
                    if d <= r
                        && dbh_agrees(trees[i].dbh, dbh, cfg)
                        && best.is_none_or(|(_, e)| d < e)
                    {
                        best = Some((i, d));
                    }
                }
            }
        }
        best
    }
}

fn dbh_agrees(a: f64, b: f64, cfg: &MatchConfig) -> bool {
    (a - b).abs() <= cfg.dbh_tol * a.max(b) + cfg.dbh_abs
}

fn moved(o: &Offset, t: &Tree) -> [f64; 2] {
    let p = o.apply([t.x, t.y, t.z]);
    [p[0], p[1]]
}

/// How many of `other`'s trees land on one of `first`'s under `o`.
fn landed(first: &[Tree], grid: &Grid, other: &[Tree], o: &Offset, cfg: &MatchConfig) -> usize {
    other
        .iter()
        .filter(|t| {
            grid.nearest(first, moved(o, t), t.dbh, cfg.inlier, cfg)
                .is_some()
        })
        .count()
}

/// The trees that land on each other under `o`, each the other's nearest: (first, other).
pub fn pairs_under(
    first: &[Tree],
    other: &[Tree],
    o: &Offset,
    cfg: &MatchConfig,
) -> Vec<(usize, usize)> {
    let grid = Grid::new(first, cfg.inlier);
    let mut best: HashMap<usize, (usize, f64)> = HashMap::new();
    for (j, t) in other.iter().enumerate() {
        if let Some((i, d)) = grid.nearest(first, moved(o, t), t.dbh, cfg.inlier, cfg) {
            let e = best.entry(i).or_insert((j, d));
            if d < e.1 {
                *e = (j, d);
            }
        }
    }
    let mut v: Vec<(usize, usize)> = best.into_iter().map(|(i, (j, _))| (i, j)).collect();
    v.sort();
    v
}

/// `o` fitted again on the trees that land under it, until they no longer change.
pub fn refine(first: &[Tree], other: &[Tree], o: Offset, cfg: &MatchConfig) -> TreeMatch {
    let mut o = o;
    let mut pairs = pairs_under(first, other, &o, cfg);
    for _ in 0..20 {
        if pairs.len() < 2 {
            break;
        }
        let from: Vec<V3> = pairs
            .iter()
            .map(|&(_, j)| [other[j].x, other[j].y, other[j].z])
            .collect();
        let to: Vec<V3> = pairs
            .iter()
            .map(|&(i, _)| [first[i].x, first[i].y, first[i].z])
            .collect();
        o = fit_level(&from, &to);
        let next = pairs_under(first, other, &o, cfg);
        if next == pairs {
            break;
        }
        pairs = next;
    }
    let mut d2 = 0.0;
    let mut dz = Vec::with_capacity(pairs.len());
    for &(i, j) in &pairs {
        let p = o.apply([other[j].x, other[j].y, other[j].z]);
        d2 += (p[0] - first[i].x).powi(2) + (p[1] - first[i].y).powi(2);
        dz.push(p[2] - first[i].z);
    }
    let rms = (d2 / pairs.len().max(1) as f64).sqrt();
    let m = median(&mut dz.clone());
    let mut dev: Vec<f64> = dz.iter().map(|v| (v - m).abs()).collect();
    TreeMatch {
        offset: o,
        best: pairs.len(),
        runner_up: 0,
        tried: 0,
        rms,
        z_spread: median(&mut dev),
        pairs,
    }
}

fn distinct(a: &Offset, b: &Offset, at: V3, cfg: &MatchConfig) -> bool {
    let turn = (a.yaw - b.yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    // Compared where the trees are, not at the origin: a turn of a degree moves a table 100 m
    // from its origin by nearly 2 m there.
    let (p, q) = (a.apply(at), b.apply(at));
    (p[0] - q[0]).hypot(p[1] - q[1]) > cfg.distinct_shift || turn.abs() > cfg.distinct_turn
}

/// The offset that puts `other`'s trees on `first`'s (see the module's notes), or why there is
/// none.
pub fn match_trees(first: &[Tree], other: &[Tree], cfg: &MatchConfig) -> Result<TreeMatch, String> {
    if first.len() < cfg.min_trees || other.len() < cfg.min_trees {
        return Err(format!(
            "too few trees to match ({} and {}, at least {})",
            first.len(),
            other.len(),
            cfg.min_trees
        ));
    }
    let grid = Grid::new(first, cfg.inlier);
    let sep = |a: &Tree, b: &Tree| (a.x - b.x).hypot(a.y - b.y);
    let mut pa: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..first.len() {
        for j in i + 1..first.len() {
            let s = sep(&first[i], &first[j]);
            if s >= cfg.min_sep - cfg.sep_tol && s <= cfg.max_sep + cfg.sep_tol {
                pa.push((s, i, j));
            }
        }
    }
    pa.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut order: Vec<usize> = (0..other.len()).collect();
    order.sort_by(|&a, &b| other[b].dbh.total_cmp(&other[a].dbh).then(a.cmp(&b)));
    order.truncate(cfg.base);
    let n = other.len() as f64;
    let mid: V3 = [
        other.iter().map(|t| t.x).sum::<f64>() / n,
        other.iter().map(|t| t.y).sum::<f64>() / n,
        0.0,
    ];
    // The best offset of each distinct region: (offset, trees landing).
    let mut found: Vec<(Offset, usize)> = Vec::new();
    let mut tried = 0usize;
    for x in 0..order.len() {
        for y in x + 1..order.len() {
            let (p, q) = (&other[order[x]], &other[order[y]]);
            let s = sep(p, q);
            if s < cfg.min_sep || s > cfg.max_sep {
                continue;
            }
            let lo = pa.partition_point(|e| e.0 < s - cfg.sep_tol);
            for &(sa, i, j) in &pa[lo..] {
                if sa > s + cfg.sep_tol {
                    break;
                }
                for (u, v) in [(i, j), (j, i)] {
                    let (a, b) = (&first[u], &first[v]);
                    if !dbh_agrees(a.dbh, p.dbh, cfg) || !dbh_agrees(b.dbh, q.dbh, cfg) {
                        continue;
                    }
                    let yaw = (b.y - a.y).atan2(b.x - a.x) - (q.y - p.y).atan2(q.x - p.x);
                    let (sn, cs) = yaw.sin_cos();
                    let (mx, my) = ((p.x + q.x) / 2.0, (p.y + q.y) / 2.0);
                    let o = Offset {
                        yaw,
                        t: [
                            (a.x + b.x) / 2.0 - (cs * mx - sn * my),
                            (a.y + b.y) / 2.0 - (sn * mx + cs * my),
                            ((a.z - p.z) + (b.z - q.z)) / 2.0,
                        ],
                    };
                    tried += 1;
                    let n = landed(first, &grid, other, &o, cfg);
                    if n < cfg.min_trees {
                        continue;
                    }
                    match found.iter_mut().find(|(f, _)| !distinct(f, &o, mid, cfg)) {
                        Some(f) if n > f.1 => *f = (o, n),
                        Some(_) => {}
                        None => found.push((o, n)),
                    }
                    if found.len() > 256 {
                        found.sort_by_key(|a| std::cmp::Reverse(a.1));
                        found.truncate(64);
                    }
                }
            }
        }
    }
    found.sort_by_key(|a| std::cmp::Reverse(a.1));
    let Some(&(start, best)) = found.first() else {
        return Err(format!(
            "no offset puts {} trees on each other ({tried} tried)",
            cfg.min_trees
        ));
    };
    let mut m = refine(first, other, start, cfg);
    m.runner_up = found
        .iter()
        .filter(|(o, _)| distinct(o, &m.offset, mid, cfg) && distinct(o, &start, mid, cfg))
        .map(|f| f.1)
        .max()
        .unwrap_or(0);
    m.best = best;
    m.tried = tried;
    if (best as f64) < cfg.ratio * m.runner_up as f64 {
        return Err(format!(
            "ambiguous: {best} trees land under the best offset ({}), {} under another",
            m.offset, m.runner_up
        ));
    }
    Ok(m)
}

/// One extra recording as given on the command line: its dump (keyframes.bin, frames.tum, and
/// trunks.bin and ground.bin from `rescan keyframes --trees`), its tree table (by default
/// `trees.csv` in the dump) and a starting offset (where it is known, as from GNSS: then the
/// trees refine it).
#[derive(Clone, Debug)]
pub struct SessionArgs {
    pub dump: PathBuf,
    pub trees: Option<PathBuf>,
    pub offset: Option<Offset>,
}

/// The recordings in one set of keyframes and frames.
#[derive(Clone, Debug)]
pub struct Merged {
    /// Each session's first keyframe and first frame in the merged lists (session 0 is the
    /// first recording), and one past the last.
    pub kf_start: Vec<usize>,
    pub frame_start: Vec<usize>,
    /// Each session's offset into the first's world (session 0: none) and how it was found.
    pub offsets: Vec<Offset>,
    pub how: Vec<String>,
    /// Each session's own odometry pose of each keyframe, in its own world.
    pub own: Vec<Pose>,
    /// Each frame's own time (the merged frames are moved apart in time).
    pub times: Vec<f64>,
    /// The merged tree table, trunk returns and ground returns, written to OUT.
    pub trees: Option<PathBuf>,
    pub trunk: Option<PathBuf>,
    pub ground: Option<PathBuf>,
    /// Trees in the merged table, and of them seen by more than one session.
    pub tree_count: usize,
    pub shared: usize,
}

impl Merged {
    pub fn sessions(&self) -> usize {
        self.kf_start.len() - 1
    }

    pub fn session_of(&self, k: usize) -> usize {
        self.kf_start.partition_point(|&s| s <= k) - 1
    }
}

fn exists(p: PathBuf) -> Option<PathBuf> {
    p.exists().then_some(p)
}

/// Renumbers a session's trunk (or ground) returns to the merged frames and trees. Each
/// return keeps its laser, strength and time: the time is counted from its own frame's, so
/// moving the session's clock does not change it.
fn renumber(
    frames: Vec<TrunkFrame>,
    frame0: u32,
    ids: &HashMap<u32, u32>,
    out: &mut Vec<TrunkFrame>,
) {
    for (f, pts) in frames {
        let pts: Vec<TrunkReturn> = pts
            .into_iter()
            .filter_map(|r| ids.get(&r.tree).map(|&tree| TrunkReturn { tree, ..r }))
            .collect();
        if !pts.is_empty() {
            out.push((f + frame0, pts));
        }
    }
}

fn write_returns(path: &Path, frames: &[TrunkFrame]) -> io::Result<()> {
    let mut w = anchor::create_trunk_points(path)?;
    for (f, pts) in frames {
        w.returns(*f, pts)?;
    }
    w.finish()
}

fn write_trees(path: &Path, trees: &[Tree]) -> io::Result<()> {
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "treeID,X_bh,Y_bh,Z_bh,DBH,note")?;
    for t in trees {
        writeln!(w, "{},{:.6},{:.6},{:.6},{:.6},", t.id, t.x, t.y, t.z, t.dbh)?;
    }
    w.flush()
}

/// What the first recording brings to [`merge`]: its tree table, trunk and ground returns.
pub struct First<'a> {
    pub trees: Option<&'a Path>,
    pub trunk: Option<&'a Path>,
    pub ground: Option<&'a Path>,
    pub min_dbh: f64,
    pub merge: f64,
}

/// Appends each session to the first recording's keyframes and frames (see the module's
/// notes) and writes the merged tree table and returns to `out`. Returns the merged layout and
/// one report line a session.
pub fn merge(
    kfs: &mut Vec<Keyframe>,
    frames: &mut Vec<(f64, Pose)>,
    first: &First,
    sessions: &[SessionArgs],
    cfg: &MatchConfig,
    out: &Path,
) -> Result<(Merged, Vec<String>), String> {
    let io = |e: io::Error| e.to_string();
    let mut trees: Vec<Tree> = match first.trees {
        Some(p) => anchor::read_trees(p, first.min_dbh, first.merge).map_err(io)?,
        None => Vec::new(),
    };
    let base_trees = trees.clone();
    let mut trunk = match first.trunk {
        Some(p) => Some(anchor::read_trunk_points(p).map_err(io)?),
        None => None,
    };
    let mut ground = match first.ground {
        Some(p) => Some(anchor::read_trunk_points(p).map_err(io)?),
        None => None,
    };
    let mut m = Merged {
        kf_start: vec![0],
        frame_start: vec![0],
        offsets: vec![Offset::NONE],
        how: vec!["the first recording".into()],
        own: kfs.iter().map(|k| k.pose).collect(),
        times: frames.iter().map(|f| f.0).collect(),
        trees: None,
        trunk: None,
        ground: None,
        tree_count: 0,
        shared: 0,
    };
    let mut lines = Vec::new();
    let mut shared: HashMap<u32, usize> = HashMap::new();
    for (n, s) in sessions.iter().enumerate() {
        let n = n + 1;
        let name = s.dump.display();
        let mut skf = read_keyframes(&s.dump.join("keyframes.bin"))
            .map_err(|e| format!("session {n} ({name}): {e}"))?;
        let sfr = read_tum(&s.dump.join("frames.tum"))
            .map_err(|e| format!("session {n} ({name}): {e}"))?;
        if skf.len() < 2 || sfr.is_empty() {
            return Err(format!("session {n} ({name}): too few keyframes or frames"));
        }
        let table = match s.trees.clone().or_else(|| exists(s.dump.join("trees.csv"))) {
            Some(p) => Some(anchor::read_trees(&p, first.min_dbh, first.merge).map_err(io)?),
            None => None,
        };
        // The offset: from the trees, from a given start refined by the trees, or as given.
        let (offset, pairs, how) = match (&table, s.offset) {
            (Some(t), None) if !base_trees.is_empty() => {
                let tm = match_trees(&base_trees, t, cfg)
                    .map_err(|e| format!("session {n} ({name}): trees: {e}"))?;
                let how = format!(
                    "trees: {} of {} land ({} under the best pairing, {} under any other; {} pairings tried), {:.3} m RMS across, heights {:.3} m apart (median deviation)",
                    tm.pairs.len(),
                    t.len(),
                    tm.best,
                    tm.runner_up,
                    tm.tried,
                    tm.rms,
                    tm.z_spread
                );
                (tm.offset, tm.pairs, how)
            }
            (Some(t), Some(o)) if !base_trees.is_empty() => {
                let tm = refine(&base_trees, t, o, cfg);
                if tm.pairs.len() < cfg.min_trees {
                    return Err(format!(
                        "session {n} ({name}): only {} trees land under the given offset",
                        tm.pairs.len()
                    ));
                }
                let how = format!(
                    "given ({o}), refined by trees: {} of {} land, {:.3} m RMS across",
                    tm.pairs.len(),
                    t.len(),
                    tm.rms
                );
                (tm.offset, tm.pairs, how)
            }
            (_, Some(o)) => (o, Vec::new(), "given".to_string()),
            _ => {
                return Err(format!(
                    "session {n} ({name}): no tree tables to align it by (--trees and the session's trees.csv or --session-trees); give --session-offset"
                ));
            }
        };
        // The session's tree ids in the merged table.
        let mut ids: HashMap<u32, u32> = HashMap::new();
        if let Some(t) = &table {
            for &(i, j) in &pairs {
                ids.insert(t[j].id, base_trees[i].id);
                *shared.entry(base_trees[i].id).or_default() += 1;
            }
            for tr in t {
                if ids.contains_key(&tr.id) {
                    continue;
                }
                let id = tr.id + ID_BASE * n as u32;
                let p = offset.apply([tr.x, tr.y, tr.z]);
                trees.push(Tree {
                    id,
                    x: p[0],
                    y: p[1],
                    z: p[2],
                    dbh: tr.dbh,
                });
                ids.insert(tr.id, id);
            }
        }
        // Keyframes and frames in the first's world, moved apart in time and travel.
        let lift = offset.pose();
        let (last_t, last_travel, last_id) = kfs.last().map_or((0.0, 0.0, 0), |k| {
            (frames.last().map_or(k.t, |f| f.0.max(k.t)), k.travel, k.id)
        });
        let shift = last_t + 1000.0 - sfr[0].0.min(skf[0].t);
        let frame0 = frames.len() as u32;
        m.kf_start.push(kfs.len());
        m.frame_start.push(frames.len());
        m.own.extend(skf.iter().map(|k| k.pose));
        m.times.extend(sfr.iter().map(|f| f.0));
        for k in &mut skf {
            k.pose = lift.mul(&k.pose);
            k.t += shift;
            k.travel += last_travel + 1000.0;
            k.id += last_id + 1;
        }
        let nk = skf.len();
        kfs.extend(skf);
        frames.extend(sfr.iter().map(|(t, p)| (t + shift, lift.mul(p))));
        m.offsets.push(offset);
        // The session's trunk and ground returns, renumbered.
        let mut count = [0usize; 2];
        for (c, (want, file)) in [(&mut trunk, "trunks.bin"), (&mut ground, "ground.bin")]
            .into_iter()
            .enumerate()
        {
            if let Some(all) = want {
                if let Some(p) = exists(s.dump.join(file)) {
                    let before = all.len();
                    renumber(
                        anchor::read_trunk_points(&p).map_err(io)?,
                        frame0,
                        &ids,
                        all,
                    );
                    count[c] = all[before..].iter().map(|f| f.1.len()).sum();
                }
            }
        }
        lines.push(format!(
            "session {n} ({name}): {nk} keyframes, {} frames; offset {offset} by {how}; {} trunk and {} ground returns",
            sfr.len(),
            count[0],
            count[1]
        ));
        m.how.push(how);
    }
    m.kf_start.push(kfs.len());
    m.frame_start.push(frames.len());
    if first.trees.is_some() {
        let p = out.join("merged-trees.csv");
        write_trees(&p, &trees).map_err(io)?;
        m.trees = Some(p);
    }
    if let Some(t) = &trunk {
        let p = out.join("merged-trunks.bin");
        write_returns(&p, t).map_err(io)?;
        m.trunk = Some(p);
    }
    if let Some(g) = &ground {
        let p = out.join("merged-ground.bin");
        write_returns(&p, g).map_err(io)?;
        m.ground = Some(p);
    }
    m.tree_count = trees.len();
    m.shared = shared.len();
    Ok((m, lines))
}

/// The odometry of each session over its own keyframes, and each later session's first
/// keyframe held loosely to its coarse place against keyframe 0.
pub fn chain(kfs: &[Keyframe], kf_start: &[usize], cfg: &graph::GraphConfig) -> Vec<Edge> {
    let mut edges = Vec::new();
    for w in kf_start.windows(2) {
        let odo: Vec<Pose> = kfs[w[0]..w[1]].iter().map(|k| k.pose).collect();
        edges.extend(graph::odometry_edges(&odo, cfg).into_iter().map(|e| Edge {
            a: e.a + w[0],
            b: e.b + w[0],
            ..e
        }));
        if w[0] > 0 {
            edges.push(Edge {
                a: 0,
                b: w[0],
                z: kfs[0].pose.inv().mul(&kfs[w[0]].pose),
                info: graph::diagonal(PRIOR_TURN, PRIOR_SHIFT),
                odo: false,
            });
        }
    }
    edges
}

/// The searches worth running: within each session as [`crate::candidates`], and from each
/// keyframe to the earlier sessions' keyframes the coarse offset puts within reach, in the
/// window `cross` (the offset's doubt).
pub fn candidates(
    kfs: &[Keyframe],
    kf_start: &[usize],
    cfg: &LoopConfig,
    cross: Window,
) -> Vec<Job> {
    let mut jobs = Vec::new();
    for w in kf_start.windows(2) {
        jobs.extend(
            crate::candidates(&kfs[w[0]..w[1]], cfg)
                .into_iter()
                .map(|j| Job {
                    i: j.i + w[0],
                    j: j.j + w[0],
                    ..j
                }),
        );
    }
    let stride = cfg.target_stride.max(1);
    for s in 1..kf_start.len() - 1 {
        for i in kf_start[s]..kf_start[s + 1] {
            let k = &kfs[i];
            let mut passes: Vec<(f64, usize)> = Vec::new();
            let mut last_j = usize::MAX;
            for j in (0..kf_start[s]).step_by(stride) {
                let d = sub(k.pose.t, kfs[j].pose.t);
                let flat = d[0].hypot(d[1]);
                if flat > cfg.reach + cross.xy || d[2].abs() > cfg.height0 + cross.z {
                    continue;
                }
                if last_j != usize::MAX && j - last_j <= 2 * stride {
                    let p = passes.last_mut().unwrap();
                    if flat < p.0 {
                        *p = (flat, j);
                    }
                } else {
                    passes.push((flat, j));
                }
                last_j = j;
            }
            passes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (_, j) in passes.into_iter().take(cfg.passes) {
                jobs.push(Job {
                    i,
                    j,
                    window: cross,
                });
            }
        }
    }
    jobs.sort_by_key(|j| (j.i, j.j));
    jobs
}

/// The graph's edges: `chain` and the kept redetections.
pub fn kept_edges(
    kfs: &[Keyframe],
    matches: &[Match],
    verdicts: &[Verdict],
    cfg: &LoopConfig,
    chain: &[Edge],
) -> Vec<Edge> {
    let mut edges = chain.to_vec();
    for (v, m) in verdicts.iter().zip(matches) {
        if *v == Verdict::Kept {
            edges.push(loop_edge(kfs, m, cfg));
        }
    }
    edges
}

/// As [`crate::solve`], over `chain` in place of one odometry chain.
pub fn solve(
    kfs: &[Keyframe],
    matches: &[Match],
    withheld: &dyn Fn(&Match) -> bool,
    cfg: &LoopConfig,
    chain: &[Edge],
) -> Solution {
    let mut verdicts = accept(kfs, matches, cfg);
    for (v, m) in verdicts.iter_mut().zip(matches) {
        if *v == Verdict::Kept && withheld(m) {
            *v = Verdict::Withheld;
        }
    }
    let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let run = |verdicts: &[Verdict]| {
        graph::solve(
            &odo,
            &kept_edges(kfs, matches, verdicts, cfg, chain),
            &cfg.graph,
        )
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

/// Where the solve put a session against its own odometry: at its first keyframe, and fitted
/// level over all its keyframes.
pub fn found_offset(m: &Merged, s: usize, poses: &[Pose]) -> (Offset, Offset) {
    let (a, b) = (m.kf_start[s], m.kf_start[s + 1]);
    let start = Offset::of(&poses[a].mul(&m.own[a].inv()));
    let own: Vec<V3> = m.own[a..b].iter().map(|p| p.t).collect();
    let now: Vec<V3> = poses[a..b].iter().map(|p| p.t).collect();
    (start, fit_level(&own, &now))
}

/// The largest distance between two offsets' placings of the points `at`, and their turn apart (rad).
pub fn offset_gap(a: &Offset, b: &Offset, at: &[V3]) -> (f64, f64) {
    let d = at
        .iter()
        .map(|p| norm(sub(a.apply(*p), b.apply(*p))))
        .fold(0.0f64, f64::max);
    let turn = (a.yaw - b.yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    (d, turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let (u, v) = (self.next().max(1e-12), self.next());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    fn forest(rng: &mut Lcg, n: usize, size: f64) -> Vec<Tree> {
        (0..n)
            .map(|i| Tree {
                id: i as u32 + 1,
                x: rng.next() * size,
                y: rng.next() * size,
                z: rng.next() * 0.5,
                dbh: 0.08 + 0.4 * rng.next().powi(2),
            })
            .collect()
    }

    /// A session's table: the trees of one part of the site, in a world turned and shifted by
    /// `truth` (first = truth(session)), each centre off by a few cm, some trees missed and some
    /// false ones found.
    fn session_table(rng: &mut Lcg, site: &[Tree], keep_x: f64, truth: &Offset) -> Vec<Tree> {
        let back = truth.inv();
        let mut out: Vec<Tree> = site
            .iter()
            .filter(|t| t.x >= keep_x)
            .collect::<Vec<_>>()
            .into_iter()
            .filter(|_| rng.next() > 0.15)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| {
                let p = back.apply([
                    t.x + 0.03 * rng.normal(),
                    t.y + 0.03 * rng.normal(),
                    t.z + 0.02 * rng.normal(),
                ]);
                Tree {
                    id: t.id + 500,
                    x: p[0],
                    y: p[1],
                    z: p[2],
                    dbh: t.dbh * (1.0 + 0.05 * rng.normal()),
                }
            })
            .collect();
        for k in 0..15 {
            out.push(Tree {
                id: 9000 + k,
                x: rng.next() * 60.0 - 30.0,
                y: rng.next() * 60.0 - 30.0,
                z: 0.0,
                dbh: 0.08 + 0.2 * rng.next(),
            });
        }
        out
    }

    #[test]
    fn offsets_compose_and_invert() {
        let o = Offset {
            yaw: 0.7,
            t: [25.0, -3.0, 1.0],
        };
        let p = [3.0, 4.0, 5.0];
        let q = o.inv().apply(o.apply(p));
        assert!(norm(sub(p, q)) < 1e-12);
        let f = Offset::of(&o.pose());
        assert!((f.yaw - 0.7).abs() < 1e-12 && norm(sub(f.t, o.t)) < 1e-12);
        assert_eq!(Offset::parse("25,-3,1,40").unwrap().t, [25.0, -3.0, 1.0]);
        assert!((Offset::parse("25,-3,1,40").unwrap().yaw - 40f64.to_radians()).abs() < 1e-12);
    }

    #[test]
    fn level_fit_finds_a_known_offset() {
        let o = Offset {
            yaw: -2.0,
            t: [10.0, 20.0, -1.5],
        };
        let from: Vec<V3> = (0..20)
            .map(|k| [k as f64, (k * k) as f64 * 0.1, 0.3 * k as f64])
            .collect();
        let to: Vec<V3> = from.iter().map(|p| o.apply(*p)).collect();
        let f = fit_level(&from, &to);
        assert!((f.yaw - o.yaw).abs() < 1e-9, "{f}");
        assert!(norm(sub(f.t, o.t)) < 1e-9, "{f}");
    }

    /// Two sessions overlapping over part of a site, the second turned 140° and shifted 60 m in
    /// its own world: the trees give the offset to centimetres, and pair the trees seen twice.
    #[test]
    fn trees_find_the_offset() {
        let mut rng = Lcg(7);
        let site = forest(&mut rng, 150, 60.0);
        let first: Vec<Tree> = site.iter().filter(|t| t.x < 40.0).cloned().collect();
        let truth = Offset {
            yaw: 140f64.to_radians(),
            t: [60.0, -25.0, 1.0],
        };
        let other = session_table(&mut rng, &site, 20.0, &truth);
        let m = match_trees(&first, &other, &MatchConfig::default()).unwrap();
        let at: Vec<V3> = other.iter().map(|t| [t.x, t.y, t.z]).collect();
        let (gap, turn) = offset_gap(&m.offset, &truth, &at);
        assert!(gap < 0.08, "{} against {truth}: {gap}", m.offset);
        assert!(turn.abs() < 0.2f64.to_radians(), "{}", turn.to_degrees());
        // The pairs are the same trees (a false tree may land by chance).
        let wrong = m
            .pairs
            .iter()
            .filter(|&&(i, j)| first[i].id + 500 != other[j].id)
            .count();
        assert!(
            m.pairs.len() >= 20 && wrong <= 2,
            "{} {wrong}",
            m.pairs.len()
        );
        assert!(m.runner_up * 3 < m.best, "{} {}", m.best, m.runner_up);
    }

    /// The same with the session's world far from its trees (its origin 150 m away) and its
    /// table bent as a drifting path bends it (a degree of turn across the site): the match is
    /// not split into near-copies of itself, and still lands the trees.
    #[test]
    fn far_and_bent_tables_still_match() {
        let mut rng = Lcg(23);
        let site = forest(&mut rng, 150, 60.0);
        let first: Vec<Tree> = site.iter().filter(|t| t.x < 40.0).cloned().collect();
        let truth = Offset {
            yaw: -100f64.to_radians(),
            t: [-120.0, 90.0, -3.0],
        };
        let mut other = session_table(&mut rng, &site, 20.0, &truth);
        let (cx, cy) = (other[0].x, other[0].y);
        for t in &mut other {
            // A bend: each tree turned about the table's first tree by 0.02 deg a metre from it.
            let (dx, dy) = (t.x - cx, t.y - cy);
            let a = (0.02 * dx.hypot(dy)).to_radians();
            let (s, c) = a.sin_cos();
            t.x = cx + c * dx - s * dy;
            t.y = cy + s * dx + c * dy;
        }
        let m = match_trees(&first, &other, &MatchConfig::default()).unwrap();
        assert!(m.pairs.len() >= 20, "{}", m.pairs.len());
        assert!(m.runner_up * 2 < m.best, "{} {}", m.best, m.runner_up);
        // Bent, the table has no one true offset: what counts is that the right trees pair.
        let wrong = m
            .pairs
            .iter()
            .filter(|&&(i, j)| first[i].id + 500 != other[j].id)
            .count();
        assert!(wrong <= 2, "{wrong} of {}", m.pairs.len());
    }

    /// Tables with nothing in common are refused, not matched.
    #[test]
    fn unrelated_tables_are_refused() {
        let mut rng = Lcg(11);
        let a = forest(&mut rng, 60, 50.0);
        let b = forest(&mut rng, 60, 50.0);
        let cfg = MatchConfig {
            min_trees: 12,
            ..MatchConfig::default()
        };
        assert!(match_trees(&a, &b, &cfg).is_err());
    }

    fn kf(id: u32, t: f64, travel: f64, pose: Pose) -> Keyframe {
        Keyframe {
            id,
            t,
            travel,
            pose,
            points: Vec::new(),
        }
    }

    /// No odometry edge joins two sessions; the second's start is held only loosely.
    #[test]
    fn the_chain_stops_between_sessions() {
        let step = |k: usize| Pose {
            r: crate::math::I3,
            t: [k as f64, 0.0, 0.0],
        };
        let kfs: Vec<Keyframe> = (0..10)
            .map(|k| kf(k as u32, k as f64, k as f64, step(k)))
            .collect();
        let e = chain(&kfs, &[0, 6, 10], &graph::GraphConfig::default());
        assert_eq!(e.len(), 5 + 3 + 1);
        assert!(!e.iter().any(|e| e.a == 5 && e.b == 6));
        let prior = e.iter().find(|e| e.a == 0 && e.b == 6).unwrap();
        assert!(prior.info[3][3] < 1e-3);
    }

    /// Two sessions down one lane of trees, the second's start a metre and 3° off after its
    /// coarse offset and no odometry between them: the trunks they share put it back.
    #[test]
    fn shared_trunks_pull_a_session_onto_the_first() {
        let step = Pose {
            r: crate::math::I3,
            t: [1.0, 0.0, 0.0],
        };
        let mut truth = vec![Pose::IDENTITY];
        for k in 0..30 {
            truth.push(truth[k].mul(&step));
        }
        // Session 2 walks the same lane 2 m to the side.
        let side = Pose {
            r: crate::math::I3,
            t: [0.0, 2.0, 0.0],
        };
        let lane: Vec<Pose> = truth.iter().map(|p| side.mul(p)).collect();
        truth.extend(lane);
        let wrong = Offset {
            yaw: 3f64.to_radians(),
            t: [0.8, -0.6, 0.0],
        }
        .pose();
        let odo: Vec<Pose> = truth
            .iter()
            .enumerate()
            .map(|(k, p)| if k >= 31 { wrong.mul(p) } else { *p })
            .collect();
        let kfs: Vec<Keyframe> = odo
            .iter()
            .enumerate()
            .map(|(k, p)| kf(k as u32, k as f64, k as f64, *p))
            .collect();
        let edges = chain(&kfs, &[0, 31, 62], &graph::GraphConfig::default());
        let mut landmarks = Vec::new();
        for i in 0..15 {
            let tree = [2.0 * i as f64, if i % 2 == 0 { 4.0 } else { -3.0 }, 1.0];
            let obs: Vec<graph::PointObs> = truth
                .iter()
                .enumerate()
                .filter(|(_, p)| norm(sub(p.t, tree)) < 8.0)
                .map(|(k, p)| graph::PointObs {
                    k,
                    q: p.inv().apply(tree),
                    w: [[1e4, 0.0], [0.0, 1e4]],
                    cal: None,
                })
                .collect();
            landmarks.push(graph::Landmark { obs, prior: None });
        }
        let x = graph::solve_from(
            &odo,
            &odo,
            &edges,
            &landmarks,
            &graph::GraphConfig::default(),
        );
        assert!(graph::apart(&odo[45], &truth[45]) > 0.5);
        for k in [31, 45, 61] {
            assert!(
                graph::apart(&x[k], &truth[k]) < 0.01,
                "{k}: {}",
                graph::apart(&x[k], &truth[k])
            );
        }
    }
}
