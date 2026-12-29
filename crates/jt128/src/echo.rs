//! Which of a shot's returns a point is.
//!
//! With two returns a shot, both blocks of a packet hold the same firing, at the same head angle
//! (JT128 manual §3.1.2): the first block the return the mode names first, the second the other.
//!
//! | Mode byte | First block | Second block |
//! |---|---|---|
//! | `0x39` | last | strongest |
//! | `0x3B` | last | first |
//! | `0x3C` | first | strongest |
//!
//! A shot with one return is sent as two equal blocks, or with one of them empty. The decoder
//! gives it once. Where a shot's two returns differ, the first block's name always holds. The
//! second block's "strongest" may not: when the first block's return is itself the strongest, the
//! second holds the second strongest, and the packet does not say so.

/// The scanner's name for a return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReturnName {
    /// A mode this decoder has no name for.
    #[default]
    Unnamed = 0,
    First = 1,
    /// Or the second strongest: see the module's comment.
    Strongest = 2,
    Last = 3,
}

impl ReturnName {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "first" => Self::First,
            "strongest" => Self::Strongest,
            "last" => Self::Last,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unnamed => "unnamed",
            Self::First => "first",
            Self::Strongest => "strongest",
            Self::Last => "last",
        }
    }
}

/// A point's place among the returns of its shot. The default is a shot's only return, unnamed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Echo {
    /// The scanner's name for the block it came in.
    pub name: ReturnName,
    /// It came in the second block of a two-return packet. Never set on a shot's only return
    /// when the two blocks are equal.
    pub second_block: bool,
    /// Of a shot with two different returns, this is the farther one.
    pub farther: bool,
    /// The shot had two different returns.
    pub split: bool,
}

impl Echo {
    /// Order along the beam, 1 the nearest, as LAS numbers returns.
    pub fn number(self) -> u8 {
        1 + u8::from(self.farther)
    }

    /// How many different returns the shot had: 1 or 2.
    pub fn of(self) -> u8 {
        1 + u8::from(self.split)
    }

    /// Whether this is the shot's return called `pick`; with `None`, the one the mode names
    /// first, whose name always holds. A shot's only return is its first, its strongest and its
    /// last at once, so it always is. For every shot at most one return is picked.
    pub fn is(self, pick: Option<ReturnName>) -> bool {
        !self.split
            || match pick {
                None => !self.second_block,
                Some(name) => self.name == name,
            }
    }

    /// One byte, to carry with a ray: the name in bits 0 and 1, then the three marks. 0 is the
    /// default.
    pub fn to_byte(self) -> u8 {
        self.name as u8
            | u8::from(self.second_block) << 2
            | u8::from(self.farther) << 3
            | u8::from(self.split) << 4
    }

    pub fn from_byte(b: u8) -> Self {
        Self {
            name: match b & 3 {
                1 => ReturnName::First,
                2 => ReturnName::Strongest,
                3 => ReturnName::Last,
                _ => ReturnName::Unnamed,
            },
            second_block: b & 4 != 0,
            farther: b & 8 != 0,
            split: b & 16 != 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_holds_an_echo() {
        for b in 0..32 {
            assert_eq!(Echo::from_byte(b).to_byte(), b);
        }
        assert_eq!(Echo::default().to_byte(), 0);
    }
}
