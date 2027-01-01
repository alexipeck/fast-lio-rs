//! Not FAST-LIO: a weight on each match that falls away with its distance from the matched plane.
//!
//! FAST-LIO takes a match whose point lies within `sqrt(r) / 9` metres of its plane (r the return's
//! range: 0.16 m at 2 m, 0.61 m at 30 m) and gives every match it takes the same weight, so the few
//! worst-fitting matches push hardest. With [`crate::lio::LioConfig::residual_weight`] each
//! point-to-plane row is weighted by a function of that distance `d`, smooth and falling towards
//! nothing:
//!
//! * [`Falloff::GemanMcClure`], scale `c`: `1 / (1 + (d / c)^2)^2`, never quite nothing;
//! * [`Falloff::Tukey`], scale `c`: `(1 - (d / c)^2)^2` inside `c`, nothing beyond.
//!
//! The weights are taken anew at every pass of the iterated update, from the distances at that
//! pass, and each frame's are scaled to sum to the number of its matches: the scan as a whole keeps
//! its say against the motion sensor, and only its share among the matches moves. Any other weight
//! that is on (incidence, neighbours' spread, [`crate::lio::LioConfig::match_weight`]) multiplies
//! with this one and does not enter that sum.
//!
//! A caution for reading replays: one weighted solve at a fixed pose hides part of a real offset as
//! well as the outliers' pull, because the weight falls for every match the offset moves away from
//! its plane. Only the repeated solve shows what the weight does to the answer.

/// How the weight falls with the distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Falloff {
    GemanMcClure,
    Tukey,
}

/// A weight by distance from the plane: its shape and its scale (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualWeight {
    pub falloff: Falloff,
    pub scale: f64,
}

impl ResidualWeight {
    /// The weight of a match `distance` metres from its plane (either sign).
    pub fn weight(&self, distance: f64) -> f64 {
        let q = (distance / self.scale).powi(2);
        match self.falloff {
            Falloff::GemanMcClure => 1.0 / (1.0 + q).powi(2),
            Falloff::Tukey if q < 1.0 => (1.0 - q).powi(2),
            Falloff::Tukey => 0.0,
        }
    }

    /// The weights of a frame's matches from their distances, scaled to sum to their number. A
    /// frame in which every weight is nothing keeps every match alike.
    pub fn weights(&self, distances: &[f64]) -> Vec<f64> {
        let mut w: Vec<f64> = distances.iter().map(|&d| self.weight(d)).collect();
        let sum: f64 = w.iter().sum();
        if sum > 0.0 {
            let k = w.len() as f64 / sum;
            for v in &mut w {
                *v *= k;
            }
        } else {
            w.fill(1.0);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GM: ResidualWeight = ResidualWeight {
        falloff: Falloff::GemanMcClure,
        scale: 0.04,
    };
    const TUKEY: ResidualWeight = ResidualWeight {
        falloff: Falloff::Tukey,
        scale: 0.06,
    };

    #[test]
    fn the_shapes() {
        for w in [GM, TUKEY] {
            assert_eq!(w.weight(0.0), 1.0);
            assert_eq!(w.weight(0.02), w.weight(-0.02));
            assert!(w.weight(0.01) > w.weight(0.02));
        }
        assert!((GM.weight(0.04) - 0.25).abs() < 1e-12);
        assert!((GM.weight(0.08) - 0.04).abs() < 1e-12);
        assert!((TUKEY.weight(0.03) - 0.5625).abs() < 1e-12);
        assert_eq!(TUKEY.weight(0.06), 0.0);
        assert_eq!(TUKEY.weight(0.5), 0.0);
    }

    #[test]
    fn a_frame_keeps_its_total() {
        let d = [0.0, 0.01, -0.03, 0.05, 0.2];
        for f in [GM, TUKEY] {
            let w = f.weights(&d);
            assert!((w.iter().sum::<f64>() - 5.0).abs() < 1e-12);
            assert!(w[0] > 1.0 && w[4] < 0.02);
        }
    }

    #[test]
    fn a_frame_of_outliers_is_left_alone() {
        assert_eq!(TUKEY.weights(&[0.1, -0.2]), [1.0, 1.0]);
        assert!(TUKEY.weights(&[]).is_empty());
    }
}
