//! Not FAST-LIO: which matches the incidence weight acts on, and controls for tests of it.
//!
//! [`crate::lio::LioConfig::incidence_weight`] multiplies each point-to-plane row by `cos^k θ`, θ
//! the incidence of the point's ray on its matched map plane. Applied to every match it gives the
//! returns that meet their surface at a low angle less say, wherever they are. A [`WeightScope`]
//! narrows that: a match outside the scope keeps weight 1.
//!
//! * **Level surfaces only** ([`WeightScope::level_within_deg`]): the plane's normal lies within
//!   the given angle of the filter's up (minus its gravity). Ground, floors, ceilings.
//! * **Steep surfaces only** ([`WeightScope::steep_beyond_deg`]): the normal lies further than the
//!   given angle from up. The complement of the first, for tests.
//! * **Far returns only** ([`WeightScope::beyond_range`]) and **near returns only**
//!   ([`WeightScope::within_range`]): by the return's range from the scanner.
//!
//! Limits that are given together must all hold for the weight to act.
//!
//! Two more things, both for tests of what the weight does:
//!
//! * **The same total** ([`WeightScope::same_total`]): a frame's weights are scaled so that they
//!   sum to the number of its matches. The weight then moves say between matches without taking
//!   any from the scan as a whole against the motion sensor.
//! * **Dealt at random** ([`WeightScope::deal`]): a frame's weights are handed to its matches in a
//!   random order, by a hash of the seed, the frame's time and the point's index. A control: what
//!   it shares with the weight comes from the weights being unequal, not from which match gets
//!   which.
//!
//! The default, nothing set, is the weight as it was before this module, and with it nothing here
//! runs.

use crate::flat::unit_hash;

/// Where [`crate::lio::LioConfig::incidence_weight`] acts. The default: on every match.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeightScope {
    /// Only where the plane's normal lies within this angle (degrees) of up.
    pub level_within_deg: Option<f64>,
    /// Only where the plane's normal lies more than this angle (degrees) from up.
    pub steep_beyond_deg: Option<f64>,
    /// Only on returns further than this from the scanner (m).
    pub beyond_range: Option<f64>,
    /// Only on returns at most this far from the scanner (m).
    pub within_range: Option<f64>,
    /// Each frame's weights scaled to sum to the number of its matches.
    pub same_total: bool,
    /// A control: each frame's weights dealt to its matches in a random order, by this seed.
    pub deal: Option<u64>,
}

impl WeightScope {
    /// Whether anything is set.
    pub fn active(&self) -> bool {
        *self != Self::default()
    }

    /// Whether the weight acts on a match whose plane's normal makes `cos_up` (|cos|) with up and
    /// whose return has range `range` (m).
    pub fn holds(&self, cos_up: f64, range: f64) -> bool {
        if let Some(a) = self.level_within_deg
            && cos_up < a.to_radians().cos()
        {
            return false;
        }
        if let Some(a) = self.steep_beyond_deg
            && cos_up >= a.to_radians().cos()
        {
            return false;
        }
        if let Some(r) = self.beyond_range
            && range <= r
        {
            return false;
        }
        if let Some(r) = self.within_range
            && range > r
        {
            return false;
        }
        true
    }

    /// The frame's weights as its rows take them: dealt at random if asked for, scaled to the
    /// same total if asked for, and every one multiplied by `all`. `w[j]` is the weight of the
    /// row of scan point `index[j]`; `frame` feeds the hash of the deal.
    pub fn settle(&self, w: &mut [f64], index: &[usize], frame: u64, all: f64) {
        if let Some(seed) = self.deal {
            // Row j takes the weight of the row that stands j-th in the order of the hashes.
            let mut order: Vec<usize> = (0..w.len()).collect();
            order.sort_by(|&a, &b| {
                unit_hash(seed, frame, index[a] as u64)
                    .total_cmp(&unit_hash(seed, frame, index[b] as u64))
                    .then(a.cmp(&b))
            });
            let dealt: Vec<f64> = order.iter().map(|&j| w[j]).collect();
            w.copy_from_slice(&dealt);
        }
        if self.same_total {
            let sum: f64 = w.iter().sum();
            if sum > 0.0 {
                let k = w.len() as f64 / sum;
                for v in w.iter_mut() {
                    *v *= k;
                }
            }
        }
        if all != 1.0 {
            for v in w.iter_mut() {
                *v *= all;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_everywhere() {
        let s = WeightScope::default();
        assert!(!s.active());
        assert!(s.holds(0.0, 0.1) && s.holds(1.0, 100.0));
    }

    #[test]
    fn level_and_steep_split_the_matches_between_them() {
        let level = WeightScope {
            level_within_deg: Some(30.0),
            ..Default::default()
        };
        let steep = WeightScope {
            steep_beyond_deg: Some(30.0),
            ..Default::default()
        };
        for deg in [0.0f64, 10.0, 29.9, 30.1, 60.0, 90.0] {
            let c = deg.to_radians().cos();
            assert_eq!(level.holds(c, 5.0), deg < 30.0, "{deg}");
            assert_ne!(level.holds(c, 5.0), steep.holds(c, 5.0), "{deg}");
        }
    }

    #[test]
    fn beyond_and_within_split_the_matches_between_them() {
        let far = WeightScope {
            beyond_range: Some(3.0),
            ..Default::default()
        };
        let near = WeightScope {
            within_range: Some(3.0),
            ..Default::default()
        };
        for r in [0.5, 2.9, 3.0, 3.1, 40.0] {
            assert_eq!(far.holds(0.5, r), r > 3.0, "{r}");
            assert_ne!(far.holds(0.5, r), near.holds(0.5, r), "{r}");
        }
    }

    #[test]
    fn limits_given_together_must_all_hold() {
        let s = WeightScope {
            level_within_deg: Some(20.0),
            beyond_range: Some(4.0),
            ..Default::default()
        };
        assert!(s.holds(1.0, 5.0));
        assert!(!s.holds(1.0, 3.0));
        assert!(!s.holds(0.5, 5.0));
    }

    #[test]
    fn the_same_total_keeps_the_ratios_and_sums_to_the_count() {
        let s = WeightScope {
            same_total: true,
            ..Default::default()
        };
        let mut w = [1.0, 0.5, 0.25, 0.25];
        s.settle(&mut w, &[0, 1, 2, 3], 7, 1.0);
        assert!((w.iter().sum::<f64>() - 4.0).abs() < 1e-12);
        assert!((w[0] / w[1] - 2.0).abs() < 1e-12 && (w[2] - w[3]).abs() < 1e-12);
    }

    #[test]
    fn the_deal_keeps_the_weights_and_changes_who_has_them() {
        let s = WeightScope {
            deal: Some(1),
            ..Default::default()
        };
        let w0: Vec<f64> = (0..200).map(|i| f64::from(i) / 200.0).collect();
        let index: Vec<usize> = (0..200).map(|i| 3 * i).collect();
        let mut w = w0.clone();
        s.settle(&mut w, &index, 42, 1.0);
        let mut sorted = w.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, w0);
        assert!(w.iter().zip(&w0).filter(|(a, b)| a != b).count() > 150);
        // The same frame and points: the same deal. Another frame: another.
        let mut again = w0.clone();
        s.settle(&mut again, &index, 42, 1.0);
        assert_eq!(again, w);
        let mut other = w0.clone();
        s.settle(&mut other, &index, 43, 1.0);
        assert_ne!(other, w);
    }

    #[test]
    fn one_weight_for_all() {
        let mut w = [1.0, 0.5];
        WeightScope::default().settle(&mut w, &[0, 1], 0, 0.5);
        assert_eq!(w, [0.5, 0.25]);
    }
}
