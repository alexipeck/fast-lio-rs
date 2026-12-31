//! Small fixed-size maths for poses: plain arrays, no dependency.

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];
pub type V6 = [f64; 6];
pub type M6 = [[f64; 6]; 6];

pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn mul(a: &M3, b: &M3) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    m
}

pub fn transpose(a: &M3) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[j][i];
        }
    }
    m
}

pub fn apply(m: &M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// The matrix of `v ×`.
pub fn hat(v: V3) -> M3 {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// The rotation of a rotation vector (rad).
pub fn exp(w: V3) -> M3 {
    let th = norm(w);
    let k = hat(w);
    let k2 = mul(&k, &k);
    let (a, b) = if th < 1e-6 {
        (1.0 - th * th / 6.0, 0.5 - th * th / 24.0)
    } else {
        (th.sin() / th, (1.0 - th.cos()) / (th * th))
    };
    let mut m = I3;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] += a * k[i][j] + b * k2[i][j];
        }
    }
    m
}

/// The rotation vector of a rotation (away from half a turn).
pub fn log(r: &M3) -> V3 {
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let th = c.acos();
    let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let f = if th < 1e-6 {
        0.5 + th * th / 12.0
    } else {
        th / (2.0 * th.sin())
    };
    scale(v, f)
}

/// A rigid pose: `x_world = r x_body + t`.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub r: M3,
    pub t: V3,
}

impl Pose {
    pub const IDENTITY: Pose = Pose { r: I3, t: [0.0; 3] };

    pub fn mul(&self, o: &Pose) -> Pose {
        Pose {
            r: mul(&self.r, &o.r),
            t: add(apply(&self.r, o.t), self.t),
        }
    }

    pub fn inv(&self) -> Pose {
        let rt = transpose(&self.r);
        Pose {
            r: rt,
            t: scale(apply(&rt, self.t), -1.0),
        }
    }

    pub fn apply(&self, p: V3) -> V3 {
        add(apply(&self.r, p), self.t)
    }

    /// From a position and a quaternion (x, y, z, w).
    pub fn from_quat(t: V3, [x, y, z, w]: [f64; 4]) -> Pose {
        let n = (x * x + y * y + z * z + w * w).sqrt();
        let (x, y, z, w) = (x / n, y / n, z / n, w / n);
        Pose {
            r: [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            t,
        }
    }

    /// The rotation as a quaternion (x, y, z, w).
    pub fn quat(&self) -> [f64; 4] {
        let m = &self.r;
        let tr = m[0][0] + m[1][1] + m[2][2];
        let (w, x, y, z);
        if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            (w, x, y, z) = (
                0.25 * s,
                (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s,
            );
        } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
            let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
            (w, x, y, z) = (
                (m[2][1] - m[1][2]) / s,
                0.25 * s,
                (m[0][1] + m[1][0]) / s,
                (m[0][2] + m[2][0]) / s,
            );
        } else if m[1][1] > m[2][2] {
            let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
            (w, x, y, z) = (
                (m[0][2] - m[2][0]) / s,
                (m[0][1] + m[1][0]) / s,
                0.25 * s,
                (m[1][2] + m[2][1]) / s,
            );
        } else {
            let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
            (w, x, y, z) = (
                (m[1][0] - m[0][1]) / s,
                (m[0][2] + m[2][0]) / s,
                (m[1][2] + m[2][1]) / s,
                0.25 * s,
            );
        }
        [x, y, z, w]
    }

    /// Part of the way from `self` (u = 0) to `o` (u = 1).
    pub fn blend(&self, o: &Pose, u: f64) -> Pose {
        let d = log(&mul(&transpose(&self.r), &o.r));
        Pose {
            r: mul(&self.r, &exp(scale(d, u))),
            t: add(scale(self.t, 1.0 - u), scale(o.t, u)),
        }
    }

    /// The angle of the rotation (rad).
    pub fn angle(&self) -> f64 {
        norm(log(&self.r))
    }
}

/// Eigenvalues (ascending) and eigenvectors (as columns) of a symmetric 3×3 matrix, by Jacobi
/// rotations.
pub fn sym_eig3(m: &M3) -> ([f64; 3], M3) {
    let mut a = *m;
    let mut v = I3;
    for _ in 0..24 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-18 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let t = if th == 0.0 { 1.0 } else { t };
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
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vals = order.map(|i| a[i][i]);
    let mut vecs = [[0.0; 3]; 3];
    for (c, &o) in order.iter().enumerate() {
        for r in 0..3 {
            vecs[r][c] = v[r][o];
        }
    }
    (vals, vecs)
}

/// Solves `h x = g` for a symmetric positive-definite 6×6 `h` (Cholesky).
pub fn solve6(h: &M6, g: &V6) -> Option<V6> {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut s = h[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s.is_nan() || s <= 0.0 {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0; 6];
    for i in 0..6 {
        let mut s = g[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0; 6];
    for i in (0..6).rev() {
        let mut s = y[i];
        for k in i + 1..6 {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_log_round_trip() {
        let w = [0.3, -0.2, 0.5];
        let back = log(&exp(w));
        for i in 0..3 {
            assert!((w[i] - back[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn eigen_of_a_known_matrix() {
        let r = exp([0.4, 0.1, -0.7]);
        let d = [[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 9.0]];
        let m = mul(&mul(&r, &d), &transpose(&r));
        let (vals, vecs) = sym_eig3(&m);
        assert!((vals[0] - 1.0).abs() < 1e-9 && (vals[2] - 9.0).abs() < 1e-9);
        // The first eigenvector is r's first column, up to sign.
        let c = (0..3).map(|k| vecs[k][0] * r[k][0]).sum::<f64>().abs();
        assert!((c - 1.0).abs() < 1e-9);
    }

    #[test]
    fn quaternion_round_trip() {
        let p = Pose {
            r: exp([0.9, -1.4, 0.3]),
            t: [1.0, 2.0, 3.0],
        };
        let q = Pose::from_quat(p.t, p.quat());
        for i in 0..3 {
            for j in 0..3 {
                assert!((p.r[i][j] - q.r[i][j]).abs() < 1e-12);
            }
        }
    }
}
