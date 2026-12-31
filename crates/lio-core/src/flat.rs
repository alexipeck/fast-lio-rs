//! Not FAST-LIO: how flat and how wide the five neighbours of a match are, and what to do about it.
//!
//! FAST-LIO fits a plane through the five nearest map points of every scan point and accepts it
//! when none of the five lies more than 0.1 m off it ([`crate::plane::esti_plane`]). That test is
//! an absolute distance. It says nothing about the shape of the five: a set 0.15 m across passes
//! whatever it looks like, five points along a stem pass with a plane whose tilt about the stem is
//! arbitrary, and a clump in leaves passes when it is small.
//!
//! This module measures the shape from the scatter of the five about their centre. With the
//! eigenvalues of that scatter `l1 >= l2 >= l3`, the standard deviations along the three principal
//! directions are
//!
//! * `length = sqrt(l1)`, the longest extent,
//! * `width = sqrt(l2)`, the extent across it: what pins the plane's tilt about the long direction,
//! * `thickness = sqrt(l3)`, the extent off the best plane.
//!
//! Three things can be switched on, all off by default ([`PlaneOptions::default`]), and with all
//! off nothing here runs:
//!
//! * a **gate** ([`PlaneGate`]): the match is left out when `width < min_width` (too narrow to be a
//!   plane) or when `thickness > max_thickness_ratio * width` (not flat for its size);
//! * a **spread weight**: the match's row is weighted by `planarity^k`, with
//!   `planarity = (width - thickness) / length`, 1 for a flat round patch, 0 for a line or a ball
//!   (the "2D" dimensionality feature of Demantke et al. 2011, on standard deviations);
//! * a **random drop**, a control for tests of the two above: a given share of the matches that
//!   would be kept is left out by a hash of the frame's time and the point's index.

use crate::plane::NUM_MATCH_POINTS;
use crate::point::Point;

/// The flatness gate's two limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneGate {
    /// A match is left out when `thickness > max_thickness_ratio * width`.
    pub max_thickness_ratio: f64,
    /// A match is left out when `width < min_width` (m). 0 leaves this test out.
    pub min_width: f64,
}

/// The switches of this module. The default is FAST-LIO: nothing on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneOptions {
    pub gate: Option<PlaneGate>,
    /// The power `k` of the spread weight; 0 is off.
    pub spread_weight: f64,
    /// Share of the matches otherwise kept that is left out at random (a control); 0 is off.
    pub random_drop: f64,
    /// Seed of the random drop.
    pub random_seed: u64,
}

impl Default for PlaneOptions {
    fn default() -> Self {
        Self {
            gate: None,
            spread_weight: 0.0,
            random_drop: 0.0,
            random_seed: 0,
        }
    }
}

impl PlaneOptions {
    /// Whether any switch is on.
    pub fn active(&self) -> bool {
        self.gate.is_some() || self.spread_weight != 0.0 || self.random_drop != 0.0
    }
}

/// The shape of five neighbours: standard deviations along the principal directions, m.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    pub length: f64,
    pub width: f64,
    pub thickness: f64,
    /// The centre of the five.
    pub centre: [f64; 3],
}

impl Spread {
    /// Of the first [`NUM_MATCH_POINTS`] points.
    pub fn of(points: &[Point]) -> Self {
        let n = NUM_MATCH_POINTS as f64;
        let mut c = [0.0f64; 3];
        for p in &points[..NUM_MATCH_POINTS] {
            c[0] += f64::from(p.x);
            c[1] += f64::from(p.y);
            c[2] += f64::from(p.z);
        }
        let c = c.map(|v| v / n);
        // Upper triangle of the scatter: xx, xy, xz, yy, yz, zz.
        let mut s = [0.0f64; 6];
        for p in &points[..NUM_MATCH_POINTS] {
            let d = [
                f64::from(p.x) - c[0],
                f64::from(p.y) - c[1],
                f64::from(p.z) - c[2],
            ];
            s[0] += d[0] * d[0];
            s[1] += d[0] * d[1];
            s[2] += d[0] * d[2];
            s[3] += d[1] * d[1];
            s[4] += d[1] * d[2];
            s[5] += d[2] * d[2];
        }
        let l = eigenvalues(s.map(|v| v / n));
        Self {
            length: l[0].max(0.0).sqrt(),
            width: l[1].max(0.0).sqrt(),
            thickness: l[2].max(0.0).sqrt(),
            centre: c,
        }
    }

    /// `(width - thickness) / length`, 0 when the five coincide.
    pub fn planarity(&self) -> f64 {
        if self.length > 0.0 {
            ((self.width - self.thickness) / self.length).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Eigenvalues of a symmetric 3×3 matrix given as xx, xy, xz, yy, yz, zz, largest first
/// (the trigonometric closed form).
fn eigenvalues(m: [f64; 6]) -> [f64; 3] {
    let [a, b, c, d, e, f] = m;
    let off = b * b + c * c + e * e;
    let mut l = if off == 0.0 {
        [a, d, f]
    } else {
        let q = (a + d + f) / 3.0;
        let p2 = (a - q) * (a - q) + (d - q) * (d - q) + (f - q) * (f - q) + 2.0 * off;
        let p = (p2 / 6.0).sqrt();
        let (ba, bd, bf) = ((a - q) / p, (d - q) / p, (f - q) / p);
        let (bb, bc, be) = (b / p, c / p, e / p);
        let det = ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc);
        let r = (det / 2.0).clamp(-1.0, 1.0);
        let phi = r.acos() / 3.0;
        let l1 = q + 2.0 * p * phi.cos();
        let l3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
        [l1, 3.0 * q - l1 - l3, l3]
    };
    l.sort_by(|x, y| y.total_cmp(x));
    l
}

/// What became of a match that FAST-LIO's own tests kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Kept,
    /// Left out by the gate: narrower than `min_width`.
    Narrow,
    /// Left out by the gate: thicker than `max_thickness_ratio * width`.
    Thick,
    /// Left out by the random drop.
    Dropped,
    /// Left out because its spread weight is zero.
    Weightless,
}

/// The verdict and the weight (1 unless the spread weight is on) for one neighbourhood.
/// `frame` and `index` only feed the random drop.
pub fn judge(o: &PlaneOptions, s: &Spread, frame: u64, index: usize) -> (Verdict, f64) {
    if let Some(g) = o.gate {
        if s.width < g.min_width {
            return (Verdict::Narrow, 0.0);
        }
        if s.thickness > g.max_thickness_ratio * s.width {
            return (Verdict::Thick, 0.0);
        }
    }
    let mut w = 1.0;
    if o.spread_weight != 0.0 {
        w = s.planarity().powf(o.spread_weight);
        if w.is_nan() || w <= 0.0 {
            return (Verdict::Weightless, 0.0);
        }
    }
    if o.random_drop != 0.0 && unit_hash(o.random_seed, frame, index as u64) < o.random_drop {
        return (Verdict::Dropped, 0.0);
    }
    (Verdict::Kept, w)
}

/// A number in [0, 1) from three integers (SplitMix64's finaliser, chained).
pub(crate) fn unit_hash(seed: u64, a: u64, b: u64) -> f64 {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let h = mix(mix(mix(seed) ^ a) ^ b);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Counts over the matches of a frame's last iteration that FAST-LIO's own tests kept.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaneStats {
    /// Kept by FAST-LIO's own tests, before anything of this module.
    pub candidates: usize,
    pub narrow: usize,
    pub thick: usize,
    pub dropped: usize,
    pub weightless: usize,
    /// Sum of the weights of the matches kept (their number when the spread weight is off).
    pub weight_sum: f64,
}

impl PlaneStats {
    pub fn kept(&self) -> usize {
        self.candidates - self.narrow - self.thick - self.dropped - self.weightless
    }
}

/// One scan point's match, for the match log ([`crate::lio::Lio::match_log`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchRecord {
    /// The scan point in the world.
    pub point: [f32; 3],
    pub spread: Spread,
    /// Signed distance from the scan point to the fitted plane, m (NaN when no plane was fitted).
    pub residual: f32,
    pub outcome: Outcome,
    pub weight: f64,
    /// The fitted plane's unit normal in the world (NaN when no plane was fitted).
    pub normal: [f32; 3],
}

/// What became of a scan point that had five neighbours in reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// FAST-LIO: one of the five lies more than 0.1 m off the fitted plane.
    OffPlane,
    /// FAST-LIO: the scan point lies too far from the plane for its range.
    FarFromPlane,
    /// Kept by FAST-LIO's tests; then as [`Verdict`] says.
    Judged(Verdict),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(v: &[[f32; 3]]) -> Vec<Point> {
        v.iter().map(|p| Point::new(p[0], p[1], p[2])).collect()
    }

    #[test]
    fn eigenvalues_of_a_known_matrix() {
        // diag(3, 2, 1) turned about z by 30 degrees.
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let m = [
            3.0 * c * c + 2.0 * s * s,
            (3.0 - 2.0) * c * s,
            0.0,
            3.0 * s * s + 2.0 * c * c,
            0.0,
            1.0,
        ];
        let l = eigenvalues(m);
        for (got, want) in l.iter().zip([3.0, 2.0, 1.0]) {
            assert!((got - want).abs() < 1e-12, "{l:?}");
        }
        assert_eq!(eigenvalues([5.0, 0.0, 0.0, 7.0, 0.0, 6.0]), [7.0, 6.0, 5.0]);
    }

    #[test]
    fn a_grid_patch_is_flat_and_wide() {
        // A plus of 0.25 m arms, far from the origin, tilted.
        let p = pts(&[
            [10.0, 5.0, 2.0],
            [10.25, 5.0, 2.05],
            [9.75, 5.0, 1.95],
            [10.0, 5.25, 2.0],
            [10.0, 4.75, 2.0],
        ]);
        let s = Spread::of(&p);
        assert!(s.thickness < 1e-5, "{s:?}");
        assert!(
            (s.width - (2.0f64 * 0.0625 / 5.0).sqrt()).abs() < 1e-5,
            "{s:?}"
        );
        assert!(s.planarity() > 0.95);
        let gate = PlaneOptions {
            gate: Some(PlaneGate {
                max_thickness_ratio: 0.125,
                min_width: 0.1,
            }),
            ..PlaneOptions::default()
        };
        assert_eq!(judge(&gate, &s, 0, 0), (Verdict::Kept, 1.0));
    }

    #[test]
    fn a_stem_is_narrow_and_a_clump_is_thick() {
        // Five points up a thin stem: FAST-LIO's 0.1 m test passes any plane through them.
        let stem = pts(&[
            [3.0, 4.0, 0.0],
            [3.01, 4.0, 0.25],
            [3.0, 4.01, 0.5],
            [2.99, 4.0, 0.75],
            [3.0, 3.99, 1.0],
        ]);
        assert!(crate::plane::esti_plane(&stem, 0.1).is_some());
        let s = Spread::of(&stem);
        assert!(s.width < 0.01 && s.length > 0.3, "{s:?}");
        assert!(s.planarity() < 0.02);
        // A clump 0.12 m across with no flat direction: also passes FAST-LIO's test.
        let clump = pts(&[
            [3.0, 4.0, 1.0],
            [3.12, 4.0, 1.0],
            [3.0, 4.12, 1.0],
            [3.0, 4.0, 1.12],
            [3.08, 4.08, 1.08],
        ]);
        assert!(crate::plane::esti_plane(&clump, 0.1).is_some());
        let c = Spread::of(&clump);
        assert!(c.thickness > 0.5 * c.width, "{c:?}");
        let gate = PlaneOptions {
            gate: Some(PlaneGate {
                max_thickness_ratio: 0.25,
                min_width: 0.05,
            }),
            ..PlaneOptions::default()
        };
        assert_eq!(judge(&gate, &s, 0, 0).0, Verdict::Narrow);
        assert_eq!(judge(&gate, &c, 0, 0).0, Verdict::Thick);
    }

    #[test]
    fn the_random_drop_takes_its_share_and_repeats() {
        let o = PlaneOptions {
            random_drop: 0.3,
            random_seed: 7,
            ..PlaneOptions::default()
        };
        let s = Spread {
            length: 0.2,
            width: 0.2,
            thickness: 0.0,
            centre: [0.0; 3],
        };
        let run = || {
            (0..20_000usize)
                .filter(|&i| {
                    judge(&o, &s, 0x4059_0000_0000_0000 + (i as u64 / 100), i % 100).0
                        == Verdict::Dropped
                })
                .count()
        };
        let n = run();
        assert_eq!(n, run());
        assert!((5_700..6_300).contains(&n), "{n}");
    }

    #[test]
    fn the_weight_is_planarity_to_the_power() {
        let s = Spread {
            length: 0.4,
            width: 0.2,
            thickness: 0.04,
            centre: [0.0; 3],
        };
        let o = PlaneOptions {
            spread_weight: 2.0,
            ..PlaneOptions::default()
        };
        let (v, w) = judge(&o, &s, 0, 0);
        assert_eq!(v, Verdict::Kept);
        assert!((w - 0.16).abs() < 1e-12);
        let line = Spread {
            length: 0.4,
            width: 0.0,
            thickness: 0.0,
            centre: [0.0; 3],
        };
        assert_eq!(judge(&o, &line, 0, 0).0, Verdict::Weightless);
    }
}
