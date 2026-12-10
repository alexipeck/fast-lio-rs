//! Terrain patches: the ground in large patches on a fixed grid of the world, found in each
//! keyframe's own points, as height landmarks shared between passes (`--terrain`).
//!
//! Trunks hold a keyframe across and in heading, not in height. The ground does: a patch of it
//! seen on two passes must stand at one height. Each keyframe's returns in a grid cell (within
//! reach of the sensor) are reduced to the ground's lower envelope, a plane fitted to it, and
//! the plane read at the cell's centre. That point, in the keyframe's frame, is the keyframe's
//! sighting of the patch ([`GroundFit`], with the cell's key in place of a tree), and the
//! sightings of a cell seen on two passes or more are one [`graph::HeightMark`]. No trees are
//! needed.
//!
//! The point is fixed in the keyframe's frame, so where the solve moves a keyframe sideways it
//! no longer sits over the cell's centre, and on a slope that is height: the patches are fitted
//! again at the solved poses and solved again (`--terrain-rounds`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::anchor::{AnchorConfig, GroundFit, in_parallel, median, solve3};
use crate::graph;
use crate::keyframe::Keyframe;
use crate::math::{Pose, V3};

#[derive(Clone, Copy, Debug)]
pub struct TerrainConfig {
    /// The grid's cell side (m).
    pub cell: f64,
    /// Only returns within this horizontal distance of the sensor (m): beyond it the ground is
    /// seen at a grazing angle and mostly hidden.
    pub range: f64,
    /// The lowest return of each square of this side (m) starts the ground's envelope,
    pub sub: f64,
    /// and the envelope keeps returns at most this far above its plane (m),
    pub lift: f64,
    /// and this far below it (m).
    pub sink: f64,
    /// A patch needs this many returns on its ground,
    pub min_points: usize,
    /// on at least this share of its squares,
    pub min_cover: f64,
    /// with their middle at most this share of the cell's side from its centre;
    pub off_centre: f64,
    /// its ground at most this steep (rise over run),
    pub max_slope: f64,
    /// and at least this far below the sensor (m).
    pub clearance: f64,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            cell: 6.0,
            range: 20.0,
            sub: 1.0,
            lift: 0.05,
            sink: 0.3,
            min_points: 60,
            min_cover: 0.4,
            off_centre: 0.2,
            max_slope: 0.5,
            clearance: 0.5,
        }
    }
}

/// A cell's key: its column and row on the grid.
fn key(ix: i64, iy: i64) -> usize {
    (((ix + (1 << 20)) as usize) << 21) | ((iy + (1 << 20)) as usize & 0x1f_ffff)
}

/// A plane z = a + b x + c y through the points flagged in `keep`, by least squares.
fn plane(p: &[V3], keep: &[bool]) -> Option<[f64; 3]> {
    let mut h = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for (v, _) in p.iter().zip(keep).filter(|(_, k)| **k) {
        let row = [1.0, v[0], v[1]];
        for i in 0..3 {
            b[i] += row[i] * v[2];
            for j in 0..3 {
                h[i][j] += row[i] * row[j];
            }
        }
    }
    solve3(&h, &b)
}

fn height(pl: &[f64; 3], v: &V3) -> f64 {
    v[2] - (pl[0] + pl[1] * v[0] + pl[2] * v[1])
}

/// The lower envelope of `p`: from `pl`, the points between `sink` below and `lift` above the
/// plane are kept and the plane fitted again, until the kept points do not change.
fn envelope(
    p: &[V3],
    mut pl: [f64; 3],
    lift: f64,
    sink: f64,
    least: usize,
) -> Option<([f64; 3], Vec<bool>)> {
    let mut keep: Vec<bool> = Vec::new();
    for _ in 0..12 {
        let next: Vec<bool> = p
            .iter()
            .map(|v| (-sink..=lift).contains(&height(&pl, v)))
            .collect();
        if next.iter().filter(|k| **k).count() < least {
            return None;
        }
        if next == keep {
            break;
        }
        keep = next;
        pl = plane(p, &keep)?;
    }
    Some((pl, keep))
}

/// One keyframe's ground in one cell: `p` the returns about the cell's centre (x, y from the
/// centre, z in the world), `sensor_z` the sensor's height. Returns the plane, the returns on it
/// and their RMS about it.
fn patch(p: &[V3], sensor_z: f64, cfg: &TerrainConfig) -> Option<([f64; 3], usize, f64)> {
    if p.len() < cfg.min_points {
        return None;
    }
    let n = (cfg.cell / cfg.sub).ceil() as usize;
    let square = |v: &V3| {
        let i = ((v[0] + 0.5 * cfg.cell) / cfg.sub)
            .floor()
            .clamp(0.0, (n - 1) as f64) as usize;
        let j = ((v[1] + 0.5 * cfg.cell) / cfg.sub)
            .floor()
            .clamp(0.0, (n - 1) as f64) as usize;
        i * n + j
    };
    // The lowest return of each square; squares where the ground is hidden hold a trunk's or
    // a branch's lowest return instead, which the envelope drops.
    let mut low: Vec<Option<V3>> = vec![None; n * n];
    for v in p {
        let s = &mut low[square(v)];
        if s.is_none_or(|l| v[2] < l[2]) {
            *s = Some(*v);
        }
    }
    let low: Vec<V3> = low.into_iter().flatten().collect();
    let least_squares = ((cfg.min_cover * (n * n) as f64).ceil() as usize).max(4);
    if low.len() < least_squares {
        return None;
    }
    // Start flat at the lowest quarter of the squares, then the envelope of the squares' lows
    // (as far above as a square's side on the steepest slope allowed), then of every return.
    let mut z: Vec<f64> = low.iter().map(|v| v[2]).collect();
    z.sort_by(f64::total_cmp);
    let start = [z[z.len() / 4], 0.0, 0.0];
    let (pl, _) = envelope(
        &low,
        start,
        0.1 + cfg.max_slope * cfg.sub,
        cfg.sink,
        least_squares,
    )?;
    let (pl, keep) = envelope(&low, pl, 0.1, cfg.sink, least_squares)?;
    let _ = keep;
    let (pl, keep) = envelope(p, pl, cfg.lift, cfg.sink, cfg.min_points)?;
    // The ground must lie round the centre, not in one corner of the cell.
    let mut covered = vec![false; n * n];
    let (mut mx, mut my, mut ss, mut count) = (0.0, 0.0, 0.0, 0usize);
    for (v, _) in p.iter().zip(&keep).filter(|(_, k)| **k) {
        covered[square(v)] = true;
        mx += v[0];
        my += v[1];
        ss += height(&pl, v).powi(2);
        count += 1;
    }
    let c = count as f64;
    if (covered.iter().filter(|c| **c).count() as f64) < cfg.min_cover * (n * n) as f64
        || (mx / c).hypot(my / c) > cfg.off_centre * cfg.cell
        || pl[1].hypot(pl[2]) > cfg.max_slope
        || sensor_z - pl[0] < cfg.clearance
    {
        return None;
    }
    Some((pl, count, (ss / c).sqrt()))
}

/// Every keyframe's sightings of the ground patches, with the keyframes at `poses`. The
/// sighting's `tree` is the cell's key; its `q` the ground at the cell's centre, in the
/// keyframe's frame.
pub fn terrain_fits(kfs: &[Keyframe], poses: &[Pose], cfg: &TerrainConfig) -> Vec<GroundFit> {
    let ks: Vec<usize> = (0..kfs.len()).collect();
    let one = |&k: &usize| -> Vec<GroundFit> {
        let pose = &poses[k];
        let s = pose.t;
        let mut cells: HashMap<(i64, i64), Vec<V3>> = HashMap::new();
        for q in &kfs[k].points {
            let w = pose.apply([f64::from(q[0]), f64::from(q[1]), f64::from(q[2])]);
            if (w[0] - s[0]).hypot(w[1] - s[1]) > cfg.range {
                continue;
            }
            let (ix, iy) = (
                (w[0] / cfg.cell).floor() as i64,
                (w[1] / cfg.cell).floor() as i64,
            );
            let c = [(ix as f64 + 0.5) * cfg.cell, (iy as f64 + 0.5) * cfg.cell];
            cells
                .entry((ix, iy))
                .or_default()
                .push([w[0] - c[0], w[1] - c[1], w[2]]);
        }
        let mut out = Vec::new();
        for ((ix, iy), p) in cells {
            let Some((pl, points, rms)) = patch(&p, s[2], cfg) else {
                continue;
            };
            let c = [(ix as f64 + 0.5) * cfg.cell, (iy as f64 + 0.5) * cfg.cell];
            out.push(GroundFit {
                k,
                tree: key(ix, iy),
                q: pose.inv().apply([c[0], c[1], pl[0]]),
                points,
                rms,
                slope: pl[1].hypot(pl[2]),
            });
        }
        out
    };
    let mut out: Vec<GroundFit> = in_parallel(&ks, one).into_iter().flatten().collect();
    out.sort_by_key(|g| (g.tree, g.k));
    out
}

/// The cells whose sightings span more than `pass_gap` in time: seen on two passes or more
/// (passes split where `pass_gap` passes without a sighting), or over one long pass, which
/// ties keyframes as far apart in time. Returns those cells and how many of them were seen on
/// two passes or more.
pub fn shared_cells(
    tf: &[GroundFit],
    kfs: &[Keyframe],
    cfg: &AnchorConfig,
) -> (HashSet<usize>, usize) {
    let mut by: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for g in tf {
        by.entry(g.tree).or_default().push(kfs[g.k].t);
    }
    let mut passes = 0;
    let cells = by
        .into_iter()
        .filter_map(|(cell, mut t)| {
            t.sort_by(f64::total_cmp);
            if t.windows(2).any(|w| w[1] - w[0] > cfg.pass_gap) {
                passes += 1;
            }
            (t[t.len() - 1] - t[0] > cfg.pass_gap).then_some(cell)
        })
        .collect();
    (cells, passes)
}

/// The height landmarks of the patches seen over more than `pass_gap` ([`shared_cells`]), each sighting trusted to
/// `sigma` (m), a keyframe's sightings counting as at most `keyframe_cap`, each held to where
/// `poses` put it by `hold`.
pub fn terrain_marks(
    tf: &[GroundFit],
    kfs: &[Keyframe],
    poses: &[Pose],
    sigma: f64,
    cfg: &AnchorConfig,
) -> Vec<graph::HeightMark> {
    let (shared, _) = shared_cells(tf, kfs, cfg);
    crate::anchor::height_marks(tf, poses, &|c| shared.contains(&c), sigma, cfg)
}

/// The patches' slopes, median and at 90 % (rise over run).
pub fn slopes(tf: &[GroundFit]) -> (f64, f64) {
    let mut v: Vec<f64> = tf.iter().map(|g| g.slope).collect();
    let m = median(&mut v.clone()).unwrap_or(0.0);
    v.sort_by(f64::total_cmp);
    let p90 = v
        .get(((v.len().max(1) - 1) as f64 * 0.9).round() as usize)
        .copied()
        .unwrap_or(0.0);
    (m, p90)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{GraphConfig, odometry_edges, solve_with};
    use crate::math::{I3, exp};

    /// The ground of a gentle slope under trees, scanned out along a line and back with an
    /// odometry that climbs: the patches seen on both legs bring the way back down to the way
    /// out's height, and leave the way across alone.
    #[test]
    fn terrain_patches_pull_the_height() {
        let ground = |x: f64, y: f64| 0.02 * x - 0.03 * y + 0.04 * (0.7 * x).sin();
        let step = Pose {
            r: I3,
            t: [1.0, 0.0, 0.0],
        };
        let turn = Pose {
            r: exp([0.0, 0.0, std::f64::consts::PI]),
            t: [0.0, 3.0, 0.0],
        };
        let climb = Pose {
            r: I3,
            t: [0.0, 0.0, 0.01],
        };
        let mut truth = vec![Pose {
            r: I3,
            t: [0.0, 0.0, 2.0],
        }];
        let mut odo = truth.clone();
        for k in 0..60 {
            let s = if k == 29 { turn } else { step };
            truth.push(truth[k].mul(&s));
            odo.push(odo[k].mul(&s).mul(&climb));
        }
        // Returns on the ground every 0.3 m within 12 m, and trunks every 4 m, 0.15 m across.
        let mut world: Vec<V3> = Vec::new();
        let mut x = -12.0;
        while x < 42.0 {
            let mut y = -12.0;
            while y < 15.0 {
                world.push([x, y, ground(x, y)]);
                y += 0.3;
            }
            x += 0.3;
        }
        for i in 0..14 {
            for j in 0..7 {
                let (tx, ty) = (-10.0 + 4.0 * i as f64, -10.0 + 4.0 * j as f64);
                for h in 0..20 {
                    for a in 0..8 {
                        let a = a as f64 * std::f64::consts::FRAC_PI_4;
                        let z = ground(tx, ty) + 0.2 * h as f64;
                        world.push([tx + 0.15 * a.cos(), ty + 0.15 * a.sin(), z]);
                    }
                }
            }
        }
        let kfs: Vec<Keyframe> = (0..truth.len())
            .map(|k| Keyframe {
                id: k as u32,
                t: k as f64 * 2.0,
                travel: k as f64,
                pose: odo[k],
                points: world
                    .iter()
                    .filter(|w| (w[0] - truth[k].t[0]).hypot(w[1] - truth[k].t[1]) < 12.0)
                    .map(|w| {
                        let q = truth[k].inv().apply(*w);
                        [q[0] as f32, q[1] as f32, q[2] as f32]
                    })
                    .collect(),
            })
            .collect();
        let tcfg = TerrainConfig {
            range: 10.0,
            ..TerrainConfig::default()
        };
        let acfg = AnchorConfig::default();
        let tf = terrain_fits(&kfs, &odo, &tcfg);
        assert!(!tf.is_empty());
        let (slope, _) = slopes(&tf);
        assert!((slope - 0.036).abs() < 0.03, "{slope}");
        let marks = terrain_marks(&tf, &kfs, &odo, 0.01, &acfg);
        assert!(marks.len() >= 4, "{}", marks.len());
        let gcfg = GraphConfig {
            gravity: 0.05f64.to_radians(),
            ..GraphConfig::default()
        };
        let edges = odometry_edges(&odo, &gcfg);
        let mut x = solve_with(&odo, &odo, &edges, &[], &marks, &gcfg);
        // Fitted again at the solved poses, and solved again.
        let tf = terrain_fits(&kfs, &x, &tcfg);
        let marks = terrain_marks(&tf, &kfs, &x, 0.01, &acfg);
        x = solve_with(&odo, &x, &edges, &[], &marks, &gcfg);
        let dz = |p: &[Pose], k: usize| (p[k].t[2] - truth[k].t[2]).abs();
        assert!(dz(&odo, 58) > 0.5, "{}", dz(&odo, 58));
        assert!(dz(&x, 58) < 0.03, "{}", dz(&x, 58));
        let side = |p: &[Pose], k: usize| (p[k].t[1] - truth[k].t[1]).abs();
        assert!(side(&x, 58) < 0.01, "{}", side(&x, 58));
    }
}
