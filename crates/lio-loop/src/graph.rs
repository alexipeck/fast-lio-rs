//! The pose graph over keyframes: the odometry between neighbours, the redetections, and each
//! keyframe's roll and pitch held to the odometry's (which the accelerometer keeps level).
//! Solved by Gauss-Newton on a skyline Cholesky factor.

use crate::math::{M3, M6, Pose, V3, apply, exp, hat, log, mul, sub, transpose};

/// "Keyframe `b` sits at `z` in keyframe `a`'s frame", with the information of the residual
/// (rotation, then shift, in `b`'s frame).
#[derive(Clone, Debug)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub z: Pose,
    pub info: M6,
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
    pub iterations: usize,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            odo_t0: 0.005,
            odo_t1: 0.02,
            odo_r0: 0.02f64.to_radians(),
            odo_r1: 0.1f64.to_radians(),
            level: 0.2f64.to_radians(),
            iterations: 30,
        }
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
    odo.windows(2)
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
                    if !(s > 0.0) {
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

/// The keyframes' poses that best satisfy the edges, from the odometry's. Keyframe 0 stays put.
pub fn solve(odo: &[Pose], edges: &[Edge], cfg: &GraphConfig) -> Vec<Pose> {
    let n = odo.len();
    let mut x = odo.to_vec();
    let mut least: Vec<usize> = (0..n).collect();
    for e in edges {
        let (lo, hi) = (e.a.min(e.b), e.a.max(e.b));
        least[hi] = least[hi].min(lo);
    }
    let first: Vec<usize> = (0..6 * n).map(|v| 6 * least[v / 6]).collect();
    let level = 1.0 / (cfg.level * cfg.level);
    for _ in 0..cfg.iterations {
        let mut h = Skyline::new(first.clone());
        let mut g = vec![0.0; 6 * n];
        let add = |h: &mut Skyline, p: usize, q: usize, m: &M6| {
            for a in 0..6 {
                for b in 0..6 {
                    let (i, j) = (6 * p + a, 6 * q + b);
                    if j <= i {
                        *h.at(i, j) += m[a][b];
                    }
                }
            }
        };
        for e in edges {
            let (r, ja, jb) = linearise(e, &x);
            let (wa, wb) = (jt_info(&ja, &e.info), jt_info(&jb, &e.info));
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
                g[6 * e.a + a] += (0..6).map(|k| wa[a][k] * r[k]).sum::<f64>();
                g[6 * e.b + a] += (0..6).map(|k| wb[a][k] * r[k]).sum::<f64>();
            }
        }
        // Roll and pitch against the odometry's: the x and y of log(R R_odoᵀ).
        for k in 1..n {
            let d: V3 = log(&mul(&x[k].r, &transpose(&odo[k].r)));
            let rk: &M3 = &x[k].r;
            for row in 0..2 {
                for a in 0..3 {
                    g[6 * k + a] += level * rk[row][a] * d[row];
                    for b in 0..=a {
                        *h.at(6 * k + a, 6 * k + b) += level * rk[row][a] * rk[row][b];
                    }
                }
            }
        }
        for a in 0..6 {
            *h.at(a, a) += 1e12;
        }
        for i in 0..6 * n {
            *h.at(i, i) += 1e-9;
        }
        if !h.factor() {
            break;
        }
        h.solve(&mut g);
        let mut biggest = 0.0f64;
        for k in 0..n {
            let d = &g[6 * k..6 * k + 6];
            let w = [-d[0], -d[1], -d[2]];
            let v = [-d[3], -d[4], -d[5]];
            x[k].t = crate::math::add(x[k].t, apply(&x[k].r, v));
            x[k].r = mul(&x[k].r, &exp(w));
            biggest = d.iter().fold(biggest, |m, v| m.max(v.abs()));
        }
        if biggest < 1e-7 {
            break;
        }
    }
    x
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
}
