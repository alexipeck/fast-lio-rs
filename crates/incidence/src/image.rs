//! Normals and edge flags from the sensor's range image.
//!
//! A spinning LiDAR's sweep is an image: one row per laser (its ring, the lasers ranked by elevation),
//! one column per firing along the azimuth. A return's neighbours on the same surface are the returns
//! next to it in that image, so they are found by ring and azimuth (a sort per ring and a binary search
//! in the next rings), not by a search through the sweep's points in space. Lasers whose azimuth
//! offsets differ (the JT128's alternate between about −0.3° and −9°) are matched by the azimuth of the
//! return itself, so the neighbour in the next ring is the one beside it, not the one fired at the same
//! moment.
//!
//! The window reaches about [`ImageConfig::span`] along the surface each way: more columns and rings
//! near the sensor, where neighbouring returns are millimetres apart and range noise of a few
//! millimetres would tilt a normal from the nearest neighbours alone. Neighbours across a depth jump
//! (a step steeper than [`ImageConfig::jump_deg`] between the two rays) are another surface: they stay
//! out of the normal and mark the return's edge flags. The normal is the window's least-spread
//! direction (principal components); a window whose points lie on a line gives none.
//!
//! Noise still tilts a normal a little, and a tilt always raises the incidence near 0° (its cosine
//! cannot exceed 1), so small incidences read a few degrees high where the window is short against the
//! noise. Where a model of the surface exists ([`crate::model`]) its normal is better.

use crate::{EDGE_FAR, EDGE_MIXED, EDGE_NEAR, Geom, Source};

/// One return: its place in the sensor's frame (the ray from the origin) and its ring (the laser's
/// rank by elevation, 0 the lowest; any monotone order of elevation works).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Return {
    pub p: [f32; 3],
    pub ring: u16,
}

#[derive(Clone, Debug)]
pub struct ImageConfig {
    /// The sensor's azimuth step between firings (degrees): 0.4° for the JT128 at 10 Hz.
    pub az_step_deg: f32,
    /// Its typical elevation step between rings (degrees): about 0.7° for the JT128, 2° for an XT16.
    pub el_step_deg: f32,
    /// The window reaches about this far along the surface each way (m).
    pub span: f32,
    /// At most this many columns each way along a ring, and at least one,
    pub max_cols: usize,
    /// and at most this many rings each way, at least one.
    pub max_rings: usize,
    /// A neighbour is across a depth jump when the step between the two returns is steeper than this
    /// against their rays (degrees: a surface seen past this incidence reads as a jump),
    pub jump_deg: f32,
    /// and their ranges differ by more than this (m).
    pub jump_min: f32,
    /// A normal needs this many returns on the surface (the return itself included).
    pub min_points: usize,
    /// and its window's second spread at least this share of its first (not a line).
    pub min_planarity: f32,
}

impl ImageConfig {
    /// The JT128 at 10 Hz (0.4° firings; 128 lasers from −4.9° to +89.1°, median step 0.68°).
    pub fn jt128() -> Self {
        Self {
            az_step_deg: 0.4,
            el_step_deg: 0.7,
            ..Self::default()
        }
    }

    /// A PandarXT-16 at 20 Hz (the R100's LiDAR and the sim's): 0.36° firings, 2° between rings.
    pub fn xt16() -> Self {
        Self {
            az_step_deg: 0.36,
            el_step_deg: 2.0,
            ..Self::default()
        }
    }
}

impl Default for ImageConfig {
    fn default() -> Self {
        Self {
            az_step_deg: 0.4,
            el_step_deg: 0.7,
            span: 0.08,
            max_cols: 6,
            max_rings: 3,
            jump_deg: 85.0,
            jump_min: 0.05,
            min_points: 5,
            min_planarity: 0.02,
        }
    }
}

/// The rank by elevation of each laser (index: the laser's channel), for [`Return::ring`].
pub fn ring_ranks(elevation_deg: &[f32]) -> Vec<u16> {
    let mut order: Vec<usize> = (0..elevation_deg.len()).collect();
    order.sort_by(|a, b| {
        elevation_deg[*a]
            .total_cmp(&elevation_deg[*b])
            .then(a.cmp(b))
    });
    let mut rank = vec![0u16; elevation_deg.len()];
    for (r, &ch) in order.iter().enumerate() {
        rank[ch] = r as u16;
    }
    rank
}

/// Reusable buffers: per ring, (azimuth in radians, index) sorted by azimuth.
#[derive(Default)]
pub struct RangeImage {
    rings: Vec<Vec<(f32, u32)>>,
    window: Vec<[f64; 3]>,
}

fn norm(p: &[f32; 3]) -> f32 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

/// The smallest absolute difference between two azimuths (radians).
fn az_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs();
    if d > std::f32::consts::PI {
        std::f32::consts::TAU - d
    } else {
        d
    }
}

impl RangeImage {
    pub fn new() -> Self {
        Self::default()
    }

    /// The geometry of every return of one sweep, in the order given.
    pub fn compute(&mut self, points: &[Return], cfg: &ImageConfig, out: &mut Vec<Geom>) {
        let threads = if points.len() >= PARALLEL_FROM {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS))
        } else {
            1
        };
        self.compute_on(points, cfg, out, threads);
    }

    /// As [`RangeImage::compute`], on `threads` threads.
    pub fn compute_on(
        &mut self,
        points: &[Return],
        cfg: &ImageConfig,
        out: &mut Vec<Geom>,
        threads: usize,
    ) {
        out.clear();
        out.resize(points.len(), Geom::default());
        let n_rings = points
            .iter()
            .map(|p| usize::from(p.ring) + 1)
            .max()
            .unwrap_or(0);
        for r in &mut self.rings {
            r.clear();
        }
        if self.rings.len() < n_rings {
            self.rings.resize_with(n_rings, Vec::new);
        }
        let mut range = vec![0f32; points.len()];
        for (i, p) in points.iter().enumerate() {
            range[i] = norm(&p.p);
            out[i].range = range[i];
            out[i].incidence = f32::NAN;
            if range[i] > 0.0 {
                self.rings[usize::from(p.ring)].push((p.p[0].atan2(p.p[1]), i as u32));
            }
        }
        for r in &mut self.rings[..n_rings] {
            // Mostly in order already (firing order): the sort is cheap.
            r.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        let az_step = cfg.az_step_deg.to_radians();
        let el_step = cfg.el_step_deg.to_radians();
        let tan_jump = cfg.jump_deg.to_radians().tan();
        // Where each return sits in its ring's list.
        let mut slot = vec![0u32; points.len()];
        for r in &self.rings[..n_rings] {
            for (j, &(_, i)) in r.iter().enumerate() {
                slot[i as usize] = j as u32;
            }
        }
        let ctx = Ctx {
            points,
            cfg,
            rings: &self.rings[..n_rings],
            slot: &slot,
            range: &range,
            az_step,
            el_step,
            tan_jump,
        };
        // Each return on its own: the same result on any number of threads.
        if threads <= 1 {
            for (i, g) in out.iter_mut().enumerate() {
                ctx.point(i, g, &mut self.window);
            }
        } else {
            let chunk = points.len().div_ceil(threads);
            std::thread::scope(|sc| {
                for (c, part) in out.chunks_mut(chunk).enumerate() {
                    let ctx = &ctx;
                    sc.spawn(move || {
                        let mut window = Vec::new();
                        for (k, g) in part.iter_mut().enumerate() {
                            ctx.point(c * chunk + k, g, &mut window);
                        }
                    });
                }
            });
        }
    }
}

/// Sweeps of at least this many returns are worked on several threads, at most this many.
const PARALLEL_FROM: usize = 8192;
const MAX_THREADS: usize = 8;

/// What every return's geometry is worked out from.
struct Ctx<'a> {
    points: &'a [Return],
    cfg: &'a ImageConfig,
    rings: &'a [Vec<(f32, u32)>],
    slot: &'a [u32],
    range: &'a [f32],
    az_step: f32,
    el_step: f32,
    tan_jump: f32,
}

impl Ctx<'_> {
    /// Some(true): b is farther across a depth jump from a; Some(false): nearer; None: the same surface.
    fn jump(&self, a: usize, b: usize) -> Option<bool> {
        let (ra, rb) = (self.range[a], self.range[b]);
        let (pa, pb) = (&self.points[a].p, &self.points[b].p);
        let dot = (pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2]) / (ra * rb);
        let beta = dot.clamp(-1.0, 1.0).acos();
        let lim = (ra.min(rb) * beta * self.tan_jump).max(self.cfg.jump_min);
        ((rb - ra).abs() > lim).then_some(rb > ra)
    }

    /// The geometry of return `i` (its range and NaN incidence already in `g`).
    fn point(&self, i: usize, g: &mut Geom, window: &mut Vec<[f64; 3]>) {
        let (points, cfg, range) = (self.points, self.cfg, self.range);
        let (az_step, el_step) = (self.az_step, self.el_step);
        let n_rings = self.rings.len();
        let ri = range[i];
        if ri <= 0.0 {
            return;
        }
        let ring = usize::from(points[i].ring);
        let list = &self.rings[ring];
        let j = self.slot[i] as usize;
        let az = list[j].0;
        let cols = ((cfg.span / (ri * az_step)).ceil() as usize).clamp(1, cfg.max_cols);
        let rings = ((cfg.span / (ri * el_step)).ceil() as usize).clamp(1, cfg.max_rings);
        // A column further than this from the return's azimuth is not beside it.
        let reach = (cols as f32 + 1.5) * az_step;
        window.clear();
        let pi = &points[i].p;
        window.push([f64::from(pi[0]), f64::from(pi[1]), f64::from(pi[2])]);
        let (mut ring_lo, mut ring_hi) = (ring, ring);
        // Edge flags from the nearest neighbour each way: along the ring (left, right) and across
        // it (down, up). Each is Some(farther?) at a jump.
        let mut sides: [Option<Option<bool>>; 4] = [None; 4];
        let lo = ring.saturating_sub(rings);
        let hi = (ring + rings).min(n_rings - 1);
        for rr in lo..=hi {
            let l = &self.rings[rr];
            if l.is_empty() {
                continue;
            }
            let n = l.len();
            // The column nearest in azimuth: the return itself in its own ring.
            let k0 = if rr == ring {
                j
            } else {
                let k = l.partition_point(|v| v.0 < az);
                let (a, b) = ((k + n - 1) % n, k % n);
                if az_diff(l[a].0, az) <= az_diff(l[b].0, az) {
                    a
                } else {
                    b
                }
            };
            for step in -(cols as isize)..=(cols as isize) {
                if rr == ring && step == 0 {
                    continue;
                }
                if step.unsigned_abs() >= n {
                    continue;
                }
                let k = (k0 as isize + step).rem_euclid(n as isize) as usize;
                let q = l[k].1 as usize;
                if az_diff(l[k].0, az) > reach {
                    continue;
                }
                let jumped = self.jump(i, q);
                // The nearest neighbours each way set the edge flags.
                let side = match (rr as isize - ring as isize, step) {
                    (0, -1) => Some(0),
                    (0, 1) => Some(1),
                    (-1, 0) => Some(2),
                    (1, 0) => Some(3),
                    _ => None,
                };
                if let Some(s) = side {
                    sides[s] = Some(jumped);
                }
                if jumped.is_none() {
                    let pq = &points[q].p;
                    window.push([f64::from(pq[0]), f64::from(pq[1]), f64::from(pq[2])]);
                    ring_lo = ring_lo.min(rr);
                    ring_hi = ring_hi.max(rr);
                }
            }
        }
        let mut edge = 0u8;
        for s in sides.iter().flatten().flatten() {
            edge |= if *s { EDGE_NEAR } else { EDGE_FAR };
        }
        for (a, b) in [(0, 1), (2, 3)] {
            if let (Some(Some(x)), Some(Some(y))) = (sides[a], sides[b])
                && x != y
            {
                edge |= EDGE_MIXED;
            }
        }
        g.edge = edge;
        if window.len() < cfg.min_points || ring_lo == ring_hi {
            return;
        }
        let Some(nrm) = plane_normal(window, cfg.min_planarity) else {
            return;
        };
        // Towards the sensor.
        let d = nrm[0] * f64::from(pi[0]) + nrm[1] * f64::from(pi[1]) + nrm[2] * f64::from(pi[2]);
        let s = if d > 0.0 { -1.0 } else { 1.0 };
        let nrm = nrm.map(|v| v * s);
        let c = (-d * s / f64::from(ri)).clamp(0.0, 1.0);
        g.normal = nrm.map(|v| v as f32);
        g.incidence = c.acos().to_degrees() as f32;
        g.source = Source::RangeImage;
    }
}

/// The least-spread direction of `pts` (unit), if their second spread is at least `min_planarity`
/// of their first.
pub fn plane_normal(pts: &[[f64; 3]], min_planarity: f32) -> Option<[f64; 3]> {
    let n = pts.len() as f64;
    let mut m = [0.0; 3];
    for p in pts {
        for k in 0..3 {
            m[k] += p[k];
        }
    }
    let m = m.map(|v| v / n);
    let mut c = [[0.0; 3]; 3];
    for p in pts {
        let d = [p[0] - m[0], p[1] - m[1], p[2] - m[2]];
        for a in 0..3 {
            for b in a..3 {
                c[a][b] += d[a] * d[b];
            }
        }
    }
    c[1][0] = c[0][1];
    c[2][0] = c[0][2];
    c[2][1] = c[1][2];
    let (vals, vecs) = eigen3(c);
    // vals ascending.
    if vals[2].is_nan() || vals[2] <= 0.0 || vals[1] < f64::from(min_planarity) * vals[2] {
        return None;
    }
    let v = vecs[0];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 0.0).then(|| v.map(|x| x / l))
}

/// Eigenvalues (ascending) and unit eigenvectors of a symmetric 3×3 matrix (cyclic Jacobi).
pub fn eigen3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= 1e-15 * scale.max(1e-300) {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|x, y| a[*x][*x].total_cmp(&a[*y][*y]));
    let vals = idx.map(|k| a[k][k]);
    let vecs = idx.map(|k| [v[0][k], v[1][k], v[2][k]]);
    (vals, vecs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sweep of `rings` lasers `el_step` apart from `el0` and `cols` firings `az_step` apart
    /// over the azimuths in [az_lo, az_hi], hitting what `hit` gives for a unit ray (its range).
    fn sweep(
        rings: usize,
        el0: f32,
        el_step: f32,
        az_step: f32,
        az: (f32, f32),
        hit: impl Fn([f32; 3]) -> Option<f32>,
    ) -> Vec<Return> {
        let mut out = Vec::new();
        let mut a = az.0;
        while a <= az.1 {
            for r in 0..rings {
                let el = (el0 + el_step * r as f32).to_radians();
                let ar = a.to_radians();
                // Sensor axes: +y at azimuth 0, +x at 90°.
                let d = [el.cos() * ar.sin(), el.cos() * ar.cos(), el.sin()];
                if let Some(t) = hit(d) {
                    out.push(Return {
                        p: d.map(|v| v * t),
                        ring: r as u16,
                    });
                }
            }
            a += az_step;
        }
        out
    }

    #[test]
    fn plane_incidence_is_recovered() {
        // A wall 4 m away along +y, turned 50° about z: its normal (−sin 50°, −cos 50°, 0).
        let th = 50f32.to_radians();
        let n = [-th.sin(), -th.cos(), 0.0];
        let pts = sweep(16, -10.0, 1.0, 0.4, (-20.0, 20.0), |d| {
            let dn = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
            (dn < -1e-3).then(|| -4.0 / dn)
        });
        let mut img = RangeImage::new();
        let mut g = Vec::new();
        img.compute(&pts, &ImageConfig::jt128(), &mut g);
        let mut checked = 0;
        for (p, g) in pts.iter().zip(&g) {
            if p.ring == 0 || p.ring == 15 || g.source == Source::None {
                continue;
            }
            let d = [p.p[0], p.p[1], p.p[2]].map(f64::from);
            let want = crate::incidence_deg(d, n.map(f64::from));
            assert!(
                (f64::from(g.incidence) - want).abs() < 0.05,
                "{} vs {want}",
                g.incidence
            );
            assert_eq!(g.edge, 0);
            checked += 1;
        }
        assert!(checked > 1000, "{checked}");
    }

    #[test]
    fn trunk_edges_are_flagged_and_normals_radial() {
        // A trunk of radius 0.2 m at 5 m along +y, a wall at 12 m behind it.
        let (cy, r) = (5.0f32, 0.2f32);
        let pts = sweep(16, -8.0, 1.0, 0.4, (-8.0, 8.0), |d| {
            // Ray against the vertical cylinder about (0, cy).
            let a = d[0] * d[0] + d[1] * d[1];
            let b = -2.0 * d[1] * cy;
            let c = cy * cy - r * r;
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 {
                return Some((-b - disc.sqrt()) / (2.0 * a));
            }
            Some(12.0 / d[1])
        });
        let mut img = RangeImage::new();
        let mut g = Vec::new();
        img.compute(&pts, &ImageConfig::jt128(), &mut g);
        let (mut near, mut far) = (0, 0);
        let mut err = Vec::new();
        for (p, g) in pts.iter().zip(&g) {
            let on_trunk = p.p[1] < 6.0;
            if g.edge & EDGE_NEAR != 0 {
                assert!(on_trunk);
                near += 1;
            }
            if g.edge & EDGE_FAR != 0 {
                assert!(!on_trunk);
                far += 1;
            }
            if on_trunk
                && g.edge == 0
                && g.source == Source::RangeImage
                && p.ring > 0
                && p.ring < 15
            {
                // Radial normal: incidence from the true normal.
                let n = [f64::from(p.p[0]), f64::from(p.p[1] - cy), 0.0];
                let want = crate::incidence_deg(p.p.map(f64::from), n);
                err.push(f64::from(g.incidence) - want);
            }
        }
        // Two silhouette edges on each of 16 rings.
        assert!(near >= 28 && far >= 28, "{near} {far}");
        // A window on a 0.2 m stem is curved, and one-sided near the silhouette: there the normal
        // leans towards the middle and the incidence reads low (the trunk model is better there).
        err.sort_by(f64::total_cmp);
        let med = err[err.len() / 2];
        assert!(err.len() > 50, "{}", err.len());
        assert!(med.abs() < 1.0, "median {med}");
        assert!(
            err[0] > -12.0 && err[err.len() - 1] < 6.0,
            "{:?}",
            (err[0], err[err.len() - 1])
        );
    }

    #[test]
    fn mixed_pixel_is_flagged() {
        // One ring of a wall at 5 m with a step to 10 m, and one return halfway between them.
        let mut pts = Vec::new();
        for r in 0..3u16 {
            for k in -10i32..=10 {
                let a = (k as f32 * 0.4).to_radians();
                let el = (f32::from(r) * 0.7).to_radians();
                let d = [el.cos() * a.sin(), el.cos() * a.cos(), el.sin()];
                let t = if k < 0 {
                    5.0
                } else if k == 0 {
                    7.5
                } else {
                    10.0
                };
                pts.push(Return {
                    p: d.map(|v| v * t / d[1]),
                    ring: r,
                });
            }
        }
        let mut g = Vec::new();
        RangeImage::new().compute(&pts, &ImageConfig::jt128(), &mut g);
        let mid = pts
            .iter()
            .position(|p| p.ring == 1 && p.p[0].abs() < 1e-6)
            .unwrap();
        assert_ne!(g[mid].edge & EDGE_MIXED, 0, "{:?}", g[mid]);
    }

    #[test]
    fn threads_give_the_same_result() {
        let cfg = ImageConfig::jt128();
        let (az, el) = (cfg.az_step_deg, cfg.el_step_deg);
        let mut pts = Vec::new();
        for r in 0..40u16 {
            let e = (f32::from(r) * el - 10.0).to_radians();
            for k in 0..900 {
                let a = (k as f32 * az).to_radians();
                // A wall at 6 m with a post in front of it.
                let d = [a.sin() * e.cos(), a.cos() * e.cos(), e.sin()];
                let t = if (k / 30) % 7 == 3 { 3.0 } else { 6.0 } / d[1].abs().max(0.2);
                pts.push(Return {
                    p: d.map(|v| v * t),
                    ring: r,
                });
            }
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        RangeImage::new().compute_on(&pts, &cfg, &mut a, 1);
        RangeImage::new().compute_on(&pts, &cfg, &mut b, 5);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.incidence.to_bits(), y.incidence.to_bits());
            assert_eq!((x.edge, x.source as u8), (y.edge, y.source as u8));
        }
    }

    #[test]
    fn ranks_follow_elevation() {
        assert_eq!(ring_ranks(&[3.0, -1.0, 2.0, 0.5]), vec![3, 0, 2, 1]);
    }

    #[test]
    fn eigen_of_a_diagonal_and_a_turned_matrix() {
        let (v, e) = eigen3([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]);
        assert_eq!(v, [1.0, 2.0, 3.0]);
        assert!((e[0][1].abs() - 1.0).abs() < 1e-12);
        let (v, e) = eigen3([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]]);
        assert!((v[0] - 1.0).abs() < 1e-12 && (v[1] - 3.0).abs() < 1e-12);
        assert!((e[0][0].abs() - 0.5f64.sqrt()).abs() < 1e-9);
    }
}
