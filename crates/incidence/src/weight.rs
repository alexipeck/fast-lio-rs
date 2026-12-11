//! Weights for fits from the incidence. No return is dropped for its incidence: a weight is never
//! zero, only smaller at grazing.
//!
//! A return's range error grows towards grazing (on the bench past 1.5 m: −1.5 cm square on to
//! +2–4 cm at 80°), and its footprint stretches by 1 / cos θ along the surface. The weight is
//! cos^k θ with cos θ held at or above `floor_cos` (cos 85° by default), times `edge` for a return
//! flagged at a depth jump. k = 2 is the variance growing as 1 / cos² θ.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    /// The power k of cos θ (0: no weighting by incidence).
    pub power: f64,
    /// cos θ is held at or above this.
    pub floor_cos: f64,
    /// Factor for a return with an edge flag (1: none).
    pub edge: f64,
}

impl Default for Weight {
    fn default() -> Self {
        Self {
            power: 2.0,
            floor_cos: 85f64.to_radians().cos(),
            edge: 1.0,
        }
    }
}

impl Weight {
    /// Weighting by incidence with power `power` and the default floor.
    pub fn power(power: f64) -> Self {
        Self {
            power,
            ..Self::default()
        }
    }

    /// The weight of a return with `cos θ` (None: no normal, weight 1 for the incidence part) and
    /// `edge` flags.
    pub fn of(&self, cos_inc: Option<f64>, edge: u8) -> f64 {
        let w = match cos_inc {
            Some(c) if self.power != 0.0 => c.abs().min(1.0).max(self.floor_cos).powf(self.power),
            _ => 1.0,
        };
        if edge != 0 { w * self.edge } else { w }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_zero() {
        let w = Weight::default();
        assert_eq!(w.of(Some(1.0), 0), 1.0);
        assert!((w.of(Some(0.5), 0) - 0.25).abs() < 1e-12);
        let g = w.of(Some(0.0), 0);
        assert!(g > 0.0 && (g - w.floor_cos * w.floor_cos).abs() < 1e-12);
        assert_eq!(w.of(None, 0), 1.0);
        let e = Weight { edge: 0.5, ..w };
        assert_eq!(e.of(None, 1), 0.5);
    }
}
