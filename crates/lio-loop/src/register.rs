//! Redetection of a place: a keyframe's cloud is searched for in the older map near where the
//! odometry says it is, then fitted.
//!
//! The odometry holds roll and pitch against gravity, so the search runs over the shift (x, y
//! and a little z) and the heading only: every pose in the window is scored by how many of the
//! keyframe's points land in a cell the old map occupies. The best few go to a point-to-plane
//! fit, which also says how well each direction is held.

use std::collections::HashMap;

use crate::keyframe::{Keyframe, cell_key};
use crate::math::{M6, Pose, V3, add, apply, cross, dot, exp, norm, scale, solve6, sub, sym_eig3};

#[derive(Clone, Copy, Debug)]
pub struct RegisterConfig {
    /// Keyframes either side of the old one that make up the old map there.
    pub target_span: usize,
    /// One old-map point kept a cube of this side (m).
    pub target_voxel: f32,
    /// Points further than this from the sensor are left out of the new keyframe's cloud (m).
    pub max_range: f32,
    /// Side of the search's cells and its step (m).
    pub coarse_cell: f32,
    /// Heading step of the search (rad).
    pub yaw_step: f64,
    /// Points of the new keyframe used in the search and in the fit.
    pub coarse_points: usize,
    pub fit_points: usize,
    /// Search results passed to the fit.
    pub hypotheses: usize,
    /// A fitted point counts as agreeing within this distance of the old surface (m).
    pub inlier: f64,
    /// Off (None): a point is matched to the nearest old surface whichever side of it was seen.
    /// On: the outer side of a surface is the one turned to the sensor that saw it, and a point
    /// is matched only to old surface whose outer side is turned within this angle (rad) of its
    /// own. A point that lies on no surface of its own cloud is then not matched.
    pub same_side: Option<f64>,
    /// The fit turns the cloud about the vertical and shifts it, but does not tip it: roll and
    /// pitch stay the odometry's, as in the search. Off: all six are fitted.
    pub level_fit: bool,
    /// Work out how far a range error that both passes share would move the fit ([`Match::slide`]).
    pub slide: bool,
}

impl Default for RegisterConfig {
    fn default() -> Self {
        Self {
            target_span: 2,
            target_voxel: 0.2,
            max_range: 30.0,
            coarse_cell: 0.4,
            yaw_step: 1f64.to_radians(),
            coarse_points: 3000,
            fit_points: 15000,
            hypotheses: 3,
            inlier: 0.08,
            same_side: None,
            level_fit: false,
            slide: false,
        }
    }
}

/// The search window about the odometry's pose.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub xy: f64,
    pub z: f64,
    pub yaw: f64,
}

/// An old stretch of map, ready to be searched and fitted against.
pub struct Target {
    pts: Vec<[f32; 3]>,
    /// Unit normal a point, or zero where the neighbourhood is no surface.
    normals: Vec<[f32; 3]>,
    /// The sensor each point was seen from; empty unless asked for.
    eyes: Vec<V3>,
    cell: f32,
    cells: HashMap<u64, (u32, u32)>,
    order: Vec<u32>,
}

const NEIGHBOUR_CELL: f32 = 0.6;

impl Target {
    /// The clouds of keyframes `j - span ..= j + span`, placed by the odometry.
    pub fn build(kfs: &[Keyframe], j: usize, cfg: &RegisterConfig) -> Target {
        let lo = j.saturating_sub(cfg.target_span);
        let hi = (j + cfg.target_span).min(kfs.len() - 1);
        let mut seen = std::collections::HashSet::new();
        let mut pts = Vec::new();
        // The sensor each point was seen from, for the outer side of its surface.
        let mut eyes: Vec<V3> = Vec::new();
        // The middle keyframe first, then outwards, so its points win a shared cell.
        let mut ids: Vec<usize> = (lo..=hi).collect();
        ids.sort_by_key(|&k| (k.abs_diff(j), k));
        for k in ids {
            let pose = &kfs[k].pose;
            for p in &kfs[k].points {
                let w = pose.apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                let w = [w[0] as f32, w[1] as f32, w[2] as f32];
                if seen.insert(cell_key(w, cfg.target_voxel)) {
                    pts.push(w);
                    if cfg.same_side.is_some() || cfg.slide {
                        eyes.push(pose.t);
                    }
                }
            }
        }
        let mut t = Target::indexed(pts);
        t.normals = (0..t.pts.len()).map(|i| t.normal(i)).collect();
        if cfg.same_side.is_some() {
            for (i, eye) in eyes.iter().enumerate() {
                t.normals[i] = outward(t.normals[i], t.pts[i], eye);
            }
        }
        t.eyes = eyes;
        t
    }

    /// The points sorted into cells, without normals.
    fn indexed(pts: Vec<[f32; 3]>) -> Target {
        let cell = NEIGHBOUR_CELL;
        let mut keyed: Vec<(u64, u32)> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| (cell_key(*p, cell), i as u32))
            .collect();
        keyed.sort_unstable();
        let order: Vec<u32> = keyed.iter().map(|k| k.1).collect();
        let mut cells = HashMap::new();
        let mut start = 0;
        while start < keyed.len() {
            let mut end = start;
            while end < keyed.len() && keyed[end].0 == keyed[start].0 {
                end += 1;
            }
            cells.insert(keyed[start].0, (start as u32, (end - start) as u32));
            start = end;
        }
        Target {
            pts,
            normals: Vec::new(),
            eyes: Vec::new(),
            cell,
            cells,
            order,
        }
    }

    pub fn len(&self) -> usize {
        self.pts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    fn neighbours(&self, p: [f32; 3], mut f: impl FnMut(u32, f32)) {
        let c = self.cell;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let q = [
                        p[0] + dx as f32 * c,
                        p[1] + dy as f32 * c,
                        p[2] + dz as f32 * c,
                    ];
                    if let Some(&(s, n)) = self.cells.get(&cell_key(q, c)) {
                        for &i in &self.order[s as usize..(s + n) as usize] {
                            let t = self.pts[i as usize];
                            let d2 = (t[0] - p[0]).powi(2)
                                + (t[1] - p[1]).powi(2)
                                + (t[2] - p[2]).powi(2);
                            f(i, d2);
                        }
                    }
                }
            }
        }
    }

    /// The surface normal at point `i` from its neighbours within 0.5 m, or zero.
    fn normal(&self, i: usize) -> [f32; 3] {
        let p = self.pts[i];
        let (mut n, mut mean) = (0usize, [0.0f64; 3]);
        let mut near = Vec::new();
        self.neighbours(p, |k, d2| {
            if d2 <= 0.25 {
                let q = self.pts[k as usize];
                near.push(q);
                n += 1;
                for a in 0..3 {
                    mean[a] += f64::from(q[a]);
                }
            }
        });
        if n < 6 {
            return [0.0; 3];
        }
        let mean = scale(mean, 1.0 / n as f64);
        let mut c = [[0.0; 3]; 3];
        for q in &near {
            let d = [0, 1, 2].map(|a| f64::from(q[a]) - mean[a]);
            for a in 0..3 {
                for b in 0..3 {
                    c[a][b] += d[a] * d[b];
                }
            }
        }
        let (vals, vecs) = sym_eig3(&c);
        // A surface: thin one way against the other two.
        if vals[0] > 0.1 * vals[1] {
            return [0.0; 3];
        }
        [vecs[0][0] as f32, vecs[1][0] as f32, vecs[2][0] as f32]
    }

    /// The nearest point with a normal within `dmax` of `p`; with `side` (a direction and the
    /// least cosine to it), of those whose normal lies that near the direction.
    fn nearest(&self, p: V3, dmax: f64, side: Option<(V3, f64)>) -> Option<usize> {
        let q = [p[0] as f32, p[1] as f32, p[2] as f32];
        let mut best = (f32::MAX, u32::MAX);
        let lim = (dmax * dmax) as f32;
        self.neighbours(q, |k, d2| {
            if d2 <= lim && (d2, k) < best {
                let n = self.normals[k as usize];
                if n != [0.0; 3] && side.is_none_or(|(s, least)| dot(s, n.map(f64::from)) >= least)
                {
                    best = (d2, k);
                }
            }
        });
        (best.1 != u32::MAX).then_some(best.1 as usize)
    }
}

/// The normal `n` at `p` turned to the sensor at `eye`.
fn outward(n: [f32; 3], p: [f32; 3], eye: &V3) -> [f32; 3] {
    if dot(n.map(f64::from), sub(*eye, p.map(f64::from))) < 0.0 {
        n.map(|v| -v)
    } else {
        n
    }
}

/// The outer sides of the new keyframe's points (one a point of the fit, zero where it lies on
/// no surface of its own cloud) and the least cosine to the old surface's.
struct Sides {
    normals: Vec<V3>,
    least: f64,
}

impl Sides {
    /// Every `step`-th point of `near` (world), seen from `eye`.
    fn of(near: Vec<[f32; 3]>, step: usize, eye: &V3, angle: f64) -> Sides {
        let cloud = Target::indexed(near);
        Sides {
            normals: (0..cloud.pts.len())
                .step_by(step)
                .map(|i| outward(cloud.normal(i), cloud.pts[i], eye).map(f64::from))
                .collect(),
            least: angle.cos(),
        }
    }
}

/// What the match of point `i`, its cloud turned by `fix`, asks of the old surface's side: None
/// when the point has no side of its own and is not to be matched.
#[allow(clippy::option_option)]
fn side_of(sides: Option<&Sides>, i: usize, fix: &Pose) -> Option<Option<(V3, f64)>> {
    match sides {
        None => Some(None),
        Some(s) if s.normals[i] == [0.0; 3] => None,
        Some(s) => Some(Some((apply(&fix.r, s.normals[i]), s.least))),
    }
}

/// The result of one attempt to find keyframe `i` in the old map at keyframe `j`.
#[derive(Clone, Debug)]
pub struct Match {
    pub i: usize,
    pub j: usize,
    /// The world motion that puts the new keyframe's cloud on the old map.
    pub fix: Pose,
    /// Share of the search's points on occupied cells at the search's best pose.
    pub coarse: f64,
    /// Share of the fit's points within `inlier` of the old surface.
    pub share: f64,
    /// Points of the fit with an old surface within 0.3 m, and those of them within `inlier`.
    pub matched: usize,
    pub inliers: usize,
    /// RMS distance of those points from the surface (m).
    pub rms: f64,
    /// How firmly the weakest direction of shift is held: the least eigenvalue of the mean of
    /// n nᵀ over the agreeing points (0 none, 1/3 evenly).
    pub hold: f64,
    /// Information of the fitted pose in the new keyframe's own frame (rotation, then shift),
    /// a point: the mean of JᵀJ over the agreeing points.
    pub info: M6,
    /// How the fitted pose moves (rotation, then shift, in the new keyframe's own frame) for each
    /// metre by which every return of both passes is read too long; zero unless
    /// [`RegisterConfig::slide`]. Two passes that look at a place from the same side move
    /// together and this is near zero; where they see nothing but opposite faces it is 2 along the
    /// line of sight, and the fit cannot tell such an error from a slide of the path. Passes in
    /// opposite directions on recordings came to 0.2 to 0.35: most of what they share lies beside
    /// the path, and both see it from there.
    pub slide: [f64; 6],
}

/// Every n-th point so that about `want` are left.
fn thin(points: &[[f32; 3]], want: usize) -> impl Iterator<Item = &[f32; 3]> {
    points.iter().step_by(thin_step(points.len(), want))
}

fn thin_step(len: usize, want: usize) -> usize {
    (len / want.max(1)).max(1)
}

struct Occupancy {
    min: [f32; 3],
    dims: [usize; 3],
    cell: f32,
    data: Vec<u8>,
}

impl Occupancy {
    fn build(t: &Target, cell: f32, pad: [usize; 3]) -> Occupancy {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in &t.pts {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let min = [0, 1, 2].map(|a| lo[a] - (pad[a] as f32 + 1.0) * cell);
        let dims = [0, 1, 2].map(|a| ((hi[a] - min[a]) / cell) as usize + pad[a] + 2);
        let mut data = vec![0u8; dims[0] * dims[1] * dims[2]];
        for p in &t.pts {
            let c = [0, 1, 2].map(|a| ((p[a] - min[a]) / cell) as usize);
            data[(c[2] * dims[1] + c[1]) * dims[0] + c[0]] = 1;
        }
        Occupancy {
            min,
            dims,
            cell,
            data,
        }
    }
}

/// The search: (score, yaw, shift) of the best few poses in the window, best first.
fn search(
    src: &[V3],
    pivot: V3,
    target: &Target,
    win: &Window,
    cfg: &RegisterConfig,
) -> Vec<(f64, f64, V3)> {
    let cell = cfg.coarse_cell;
    let wxy = (win.xy / f64::from(cell)).ceil() as usize;
    let wz = (win.z / f64::from(cell)).ceil() as usize;
    let occ = Occupancy::build(target, cell, [wxy, wxy, wz]);
    let (nx, nz) = (2 * wxy + 1, 2 * wz + 1);
    let ny = nx;
    let nyaw = (win.yaw / cfg.yaw_step).ceil() as i64;
    let mut found: Vec<(u32, i64, usize)> = Vec::new();
    let mut scores = vec![0u32; nx * ny * nz];
    for k in -nyaw..=nyaw {
        let yaw = k as f64 * cfg.yaw_step;
        let (s, c) = yaw.sin_cos();
        scores.fill(0);
        for p in src {
            let d = sub(*p, pivot);
            let q = [
                pivot[0] + c * d[0] - s * d[1],
                pivot[1] + s * d[0] + c * d[1],
                p[2],
            ];
            let f = [0, 1, 2].map(|a| ((q[a] as f32 - occ.min[a]) / occ.cell).floor() as i64);
            let inside = f[0] >= wxy as i64
                && f[1] >= wxy as i64
                && f[2] >= wz as i64
                && f[0] + (wxy as i64) < occ.dims[0] as i64
                && f[1] + (wxy as i64) < occ.dims[1] as i64
                && f[2] + (wz as i64) < occ.dims[2] as i64;
            if !inside {
                continue;
            }
            let (x0, y0, z0) = (f[0] as usize - wxy, f[1] as usize - wxy, f[2] as usize - wz);
            for oz in 0..nz {
                for oy in 0..ny {
                    let row = ((z0 + oz) * occ.dims[1] + y0 + oy) * occ.dims[0] + x0;
                    let out = &mut scores[(oz * ny + oy) * nx..(oz * ny + oy + 1) * nx];
                    for (o, v) in out.iter_mut().zip(&occ.data[row..row + nx]) {
                        *o += u32::from(*v);
                    }
                }
            }
        }
        let best = scores.iter().copied().max().unwrap_or(0);
        for (idx, &sc) in scores.iter().enumerate() {
            if sc > 0 && sc * 10 >= best * 8 {
                found.push((sc, k, idx));
            }
        }
    }
    // Best first; equal scores by the smaller correction, then by position in the window.
    let offset = |idx: usize| -> [i64; 3] {
        [
            (idx % nx) as i64 - wxy as i64,
            (idx / nx % ny) as i64 - wxy as i64,
            (idx / (nx * ny)) as i64 - wz as i64,
        ]
    };
    let size = |k: i64, idx: usize| {
        let o = offset(idx);
        o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + k * k
    };
    found.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(size(a.1, a.2).cmp(&size(b.1, b.2)))
            .then((a.1, a.2).cmp(&(b.1, b.2)))
    });
    let mut picked: Vec<(u32, i64, usize)> = Vec::new();
    for f in found {
        let o = offset(f.2);
        let apart = picked.iter().all(|p| {
            let q = offset(p.2);
            let d2 = (o[0] - q[0]).pow(2) + (o[1] - q[1]).pow(2);
            d2 as f64 * f64::from(cell * cell) >= 1.44
                || (f.1 - p.1).abs() as f64 * cfg.yaw_step >= 0.05
        });
        if apart {
            picked.push(f);
            if picked.len() == cfg.hypotheses {
                break;
            }
        }
    }
    picked
        .into_iter()
        .map(|(sc, k, idx)| {
            let o = offset(idx);
            (
                f64::from(sc) / src.len().max(1) as f64,
                k as f64 * cfg.yaw_step,
                // The cloud shifted by o cells is what was scored.
                [0, 1, 2].map(|a| o[a] as f64 * f64::from(cell)),
            )
        })
        .collect()
}

struct Fit {
    fix: Pose,
    share: f64,
    matched: usize,
    inliers: usize,
    rms: f64,
    hold: f64,
    info: M6,
    slide: [f64; 6],
}

/// The unit vector from `eye` to `p`.
fn sight(p: V3, eye: V3) -> V3 {
    let d = sub(p, eye);
    scale(d, 1.0 / norm(d).max(1e-6))
}

/// Point-to-plane fit of `src` (world, at the odometry's pose) to the target from `start`.
fn fit(
    src: &[V3],
    sides: Option<&Sides>,
    target: &Target,
    start: Pose,
    sensor: &Pose,
    cfg: &RegisterConfig,
) -> Fit {
    let mut fix = start;
    let n = src.len().max(1) as f64;
    let centre = scale(src.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / n);
    for it in 0..40 {
        let dmax = match it {
            0..=4 => 0.6,
            5..=11 => 0.4,
            _ => 0.3,
        };
        let c = fix.apply(centre);
        let mut h = [[0.0; 6]; 6];
        let mut g = [0.0; 6];
        let mut used = 0;
        for (i, p) in src.iter().enumerate() {
            let Some(side) = side_of(sides, i, &fix) else {
                continue;
            };
            let q = fix.apply(*p);
            let Some(k) = target.nearest(q, dmax, side) else {
                continue;
            };
            let t = target.pts[k];
            let nrm = target.normals[k];
            let nrm = [f64::from(nrm[0]), f64::from(nrm[1]), f64::from(nrm[2])];
            let r = dot(
                nrm,
                sub(q, [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])]),
            );
            let w = if r.abs() < 0.05 { 1.0 } else { 0.05 / r.abs() };
            let a = cross(sub(q, c), nrm);
            let j = [a[0], a[1], a[2], nrm[0], nrm[1], nrm[2]];
            for x in 0..6 {
                g[x] += w * j[x] * r;
                for y in 0..6 {
                    h[x][y] += w * j[x] * j[y];
                }
            }
            used += 1;
        }
        if used < 50 {
            break;
        }
        if cfg.level_fit {
            for x in 0..2 {
                g[x] = 0.0;
                for y in 0..6 {
                    h[x][y] = 0.0;
                    h[y][x] = 0.0;
                }
                h[x][x] = used as f64;
            }
        }
        for (x, row) in h.iter_mut().enumerate() {
            row[x] += 1e-6 * used as f64;
        }
        let Some(d) = solve6(&h, &g) else { break };
        let (w, v) = ([-d[0], -d[1], -d[2]], [-d[3], -d[4], -d[5]]);
        // x -> R (x - c) + c + v, after the motion so far.
        let r = exp(w);
        let step = Pose {
            r,
            t: add(sub(c, apply(&r, c)), v),
        };
        fix = step.mul(&fix);
        if norm(w) < 2e-5 && norm(v) < 2e-4 && it >= 12 {
            break;
        }
    }
    // The score, and how well the pose is held, in the new keyframe's own frame.
    let body = fix.mul(sensor);
    let to_body = body.inv();
    let (mut inliers, mut matched, mut sq) = (0usize, 0usize, 0.0);
    let mut info = [[0.0; 6]; 6];
    let mut nn = [[0.0; 3]; 3];
    let mut pull = [0.0; 6];
    for (i, p) in src.iter().enumerate() {
        let Some(side) = side_of(sides, i, &fix) else {
            continue;
        };
        let q = fix.apply(*p);
        let Some(k) = target.nearest(q, 0.3, side) else {
            continue;
        };
        let t = target.pts[k];
        let nrm = target.normals[k];
        let nrm = [f64::from(nrm[0]), f64::from(nrm[1]), f64::from(nrm[2])];
        let r = dot(
            nrm,
            sub(q, [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])]),
        );
        matched += 1;
        if r.abs() > cfg.inlier {
            continue;
        }
        inliers += 1;
        sq += r * r;
        let pb = to_body.apply(q);
        let nb = apply(&to_body.r, nrm);
        let a = cross(pb, nb);
        let j = [a[0], a[1], a[2], nb[0], nb[1], nb[2]];
        for x in 0..6 {
            for y in 0..6 {
                info[x][y] += j[x] * j[y];
            }
        }
        if cfg.slide {
            let e = dot(
                nrm,
                sub(sight(q, body.t), sight(t.map(f64::from), target.eyes[k])),
            );
            for x in 0..6 {
                pull[x] += j[x] * e;
            }
        }
        for x in 0..3 {
            for y in 0..3 {
                nn[x][y] += nrm[x] * nrm[y];
            }
        }
    }
    let m = inliers.max(1) as f64;
    for row in &mut info {
        for v in row {
            *v /= m;
        }
    }
    for row in &mut nn {
        for v in row {
            *v /= m;
        }
    }
    Fit {
        fix,
        share: inliers as f64 / n,
        matched,
        inliers,
        rms: (sq / m).sqrt(),
        hold: sym_eig3(&nn).0[0],
        slide: slide(&info, &pull.map(|v| v / m)),
        info,
    }
}

/// The pose change that `pull`, the mean of Jᵀe for one metre of range error, asks of a fit of
/// information `info`.
fn slide(info: &M6, pull: &[f64; 6]) -> [f64; 6] {
    if *pull == [0.0; 6] {
        return *pull;
    }
    let mut h = *info;
    for (x, row) in h.iter_mut().enumerate() {
        row[x] += 1e-6;
    }
    solve6(&h, pull).map_or([0.0; 6], |d| d.map(|v| -v))
}

/// Looks for keyframe `i` in the old map `target` (built at keyframe `j`).
pub fn register(
    kfs: &[Keyframe],
    i: usize,
    j: usize,
    target: &Target,
    win: &Window,
    cfg: &RegisterConfig,
) -> Match {
    let kf = &kfs[i];
    let r2 = cfg.max_range * cfg.max_range;
    let near: Vec<[f32; 3]> = kf
        .points
        .iter()
        .filter(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= r2)
        .copied()
        .collect();
    let world = |p: &[f32; 3]| {
        kf.pose
            .apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
    };
    let coarse: Vec<V3> = thin(&near, cfg.coarse_points).map(world).collect();
    let fine: Vec<V3> = thin(&near, cfg.fit_points).map(world).collect();
    let sides = cfg.same_side.map(|angle| {
        let all = near.iter().map(|p| world(p).map(|v| v as f32)).collect();
        Sides::of(
            all,
            thin_step(near.len(), cfg.fit_points),
            &kf.pose.t,
            angle,
        )
    });
    let pivot = kf.pose.t;
    let mut best: Option<(f64, Fit)> = None;
    for (score, yaw, shift) in search(&coarse, pivot, target, win, cfg) {
        // Turn about the sensor's place, then shift.
        let r = exp([0.0, 0.0, yaw]);
        let start = Pose {
            r,
            t: add(sub(pivot, apply(&r, pivot)), shift),
        };
        let f = fit(&fine, sides.as_ref(), target, start, &kf.pose, cfg);
        if best.as_ref().is_none_or(|(_, b)| f.inliers > b.inliers) {
            best = Some((score, f));
        }
    }
    match best {
        Some((coarse, f)) => Match {
            i,
            j,
            fix: f.fix,
            coarse,
            share: f.share,
            matched: f.matched,
            inliers: f.inliers,
            rms: f.rms,
            hold: f.hold,
            info: f.info,
            slide: f.slide,
        },
        None => Match {
            i,
            j,
            fix: Pose::IDENTITY,
            coarse: 0.0,
            share: 0.0,
            matched: 0,
            inliers: 0,
            rms: 0.0,
            hold: 0.0,
            info: [[0.0; 6]; 6],
            slide: [0.0; 6],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trunks 0.12 m in radius on a floor, as seen from `eye`: only the side turned to it.
    fn seen(id: u32, eye: V3) -> Keyframe {
        let mut points = Vec::new();
        let mut put = |p: V3| points.push(sub(p, eye).map(|v| v as f32));
        for i in -40..40 {
            for j in -40..40 {
                put([0.15 * f64::from(i), 0.15 * f64::from(j), 0.0]);
            }
        }
        for (x, y) in [
            (-3.0, 0.5),
            (3.0, -0.6),
            (-4.0, -2.0),
            (4.2, 1.5),
            (2.0, 2.2),
        ] {
            for a in 0..36 {
                let (s, c) = (f64::from(a) * 10f64.to_radians()).sin_cos();
                let p = [x + 0.12 * c, y + 0.12 * s];
                if (eye[0] - p[0]) * c + (eye[1] - p[1]) * s > 0.0 {
                    (1..30).for_each(|k| put([p[0], p[1], 0.1 * f64::from(k)]));
                }
            }
        }
        Keyframe {
            id,
            t: f64::from(id),
            travel: f64::from(id),
            pose: Pose {
                t: eye,
                ..Pose::IDENTITY
            },
            points,
        }
    }

    /// How far along y the fit moves a keyframe seen from the north that already lies right
    /// on the map seen from the south.
    fn moved(same_side: Option<f64>) -> f64 {
        let kfs = [seen(0, [0.0, -5.0, 1.5]), seen(1, [0.0, 5.0, 1.5])];
        let cfg = RegisterConfig {
            target_span: 0,
            target_voxel: 0.08,
            same_side,
            ..RegisterConfig::default()
        };
        let win = Window {
            xy: 0.4,
            z: 0.4,
            yaw: 1f64.to_radians(),
        };
        let m = register(&kfs, 1, 0, &Target::build(&kfs, 0, &cfg), &win, &cfg);
        m.fix.apply(kfs[1].pose.t)[1] - kfs[1].pose.t[1]
    }

    /// Keyframe 1 (seen from `eye`, its cloud tipped by `tip` about x) matched to keyframe 0.
    fn matched(eye: V3, tip: f64, level_fit: bool) -> Match {
        let mut kfs = [seen(0, [0.0, -5.0, 1.5]), seen(1, eye)];
        kfs[1].pose.r = exp([tip, 0.0, 0.0]);
        let cfg = RegisterConfig {
            target_span: 0,
            target_voxel: 0.08,
            level_fit,
            slide: true,
            ..RegisterConfig::default()
        };
        let win = Window {
            xy: 0.4,
            z: 0.4,
            yaw: 1f64.to_radians(),
        };
        register(&kfs, 1, 0, &Target::build(&kfs, 0, &cfg), &win, &cfg)
    }

    #[test]
    fn a_range_error_slides_only_passes_that_face_each_other() {
        let facing = matched([0.0, 5.0, 1.5], 0.0, false).slide;
        assert!(facing[4].abs() > 1.0, "{facing:?}");
        assert!(facing[4].abs() > 5.0 * facing[3].abs(), "{facing:?}");
        let alike = matched([0.0, -4.5, 1.5], 0.0, false).slide;
        assert!(
            norm([alike[3], alike[4], alike[5]]) < 0.25,
            "{alike:?} against {facing:?}"
        );
    }

    #[test]
    fn a_level_fit_does_not_tip_the_cloud() {
        let tip = 0.6f64.to_radians();
        let free = matched([0.0, -4.5, 1.5], tip, false);
        assert!(
            (crate::tilt(&free.fix.r) - tip).abs() < 0.1 * tip,
            "{}",
            crate::tilt(&free.fix.r).to_degrees()
        );
        let level = matched([0.0, -4.5, 1.5], tip, true);
        assert!(crate::tilt(&level.fix.r) < 1e-9);
        assert!(level.inliers > 1000, "{}", level.inliers);
    }

    #[test]
    fn faces_seen_from_opposite_sides_are_matched_only_without_the_same_side_rule() {
        // The far faces are pulled onto the near ones: south, by most of a trunk's width.
        let off = moved(None);
        assert!(off < -0.05, "{off}");
        let on = moved(Some(45f64.to_radians()));
        assert!(on.abs() < 0.03, "{on}");
    }
}
