//! The settings of the layers along a ridge (theory: layers 5.1, input 5).

use serde::{Deserialize, Serialize};

use crate::Error;

/// The layers on one side of a ridge: `h_1`, `r` and `n` of the theory
/// manual "layers", 1.2 and 5.1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerSetting {
    /// The height of the first layer, `h_1`.
    pub first_height: f64,
    /// The height of a layer divided by the height of the one below, `r`.
    pub growth: f64,
    /// The number of layers, `n`: fewer are made only where they do not
    /// fit (layers 6.4).
    pub layers: u32,
}

impl LayerSetting {
    /// Whether the numbers make layers: a positive first height and
    /// growth, and at least one layer.
    pub fn check(&self) -> Result<(), Error> {
        if !(self.first_height.is_finite() && self.first_height > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the first height of the layers must be positive, not {}",
                self.first_height
            )));
        }
        if !(self.growth.is_finite() && self.growth > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the growth of the layers must be positive, not {}",
                self.growth
            )));
        }
        if self.layers == 0 {
            return Err(Error::InvalidInput(
                "there must be at least one layer".into(),
            ));
        }
        Ok(())
    }

    /// The height `h_k` of layer `k`, counted from 1 (layers 1.2).
    pub fn height(&self, k: usize) -> f64 {
        self.first_height * self.growth.powi(k as i32 - 1)
    }

    /// The distances `s_0 = 0, s_1, …, s_n` of the layer points from the
    /// ridge (layers 1.2), each the sum of the heights below it, as the
    /// points are made one layer after another.
    pub fn distances(&self) -> Vec<f64> {
        let mut s = Vec::with_capacity(self.layers as usize + 1);
        s.push(0.0);
        for k in 1..=self.layers as usize {
            s.push(s[k - 1] + self.height(k));
        }
        s
    }

    /// The total thickness `T` of all `n` layers.
    pub fn total(&self) -> f64 {
        *self.distances().last().expect("at least the ridge")
    }
}

/// A side of a ridge, as seen walking along it from its start to its end
/// on the outside of the surface: the patch on the left has the ridge's
/// edges in the order of its triangles' corners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RidgeSide {
    Left,
    Right,
}

impl RidgeSide {
    pub const BOTH: [RidgeSide; 2] = [RidgeSide::Left, RidgeSide::Right];

    /// The word for the side on the command line and in logs.
    pub fn word(self) -> &'static str {
        match self {
            RidgeSide::Left => "left",
            RidgeSide::Right => "right",
        }
    }

    pub fn other(self) -> RidgeSide {
        match self {
            RidgeSide::Left => RidgeSide::Right,
            RidgeSide::Right => RidgeSide::Left,
        }
    }

    /// 0 for the left, 1 for the right.
    pub fn index(self) -> usize {
        match self {
            RidgeSide::Left => 0,
            RidgeSide::Right => 1,
        }
    }
}

impl std::fmt::Display for RidgeSide {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.pad(self.word())
    }
}

impl std::str::FromStr for RidgeSide {
    type Err = Error;

    fn from_str(word: &str) -> Result<Self, Error> {
        RidgeSide::BOTH
            .into_iter()
            .find(|side| side.word() == word)
            .ok_or_else(|| {
                Error::InvalidInput(format!("'{word}' is not a side of a ridge (left or right)"))
            })
    }
}

/// The layers on the two sides of a ridge; a side without a setting has
/// no layers (layers 5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RidgeLayers {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<LayerSetting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<LayerSetting>,
}

impl RidgeLayers {
    pub fn is_empty(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    pub fn side(&self, side: RidgeSide) -> Option<LayerSetting> {
        match side {
            RidgeSide::Left => self.left,
            RidgeSide::Right => self.right,
        }
    }

    pub fn set(&mut self, side: RidgeSide, setting: Option<LayerSetting>) {
        match side {
            RidgeSide::Left => self.left = setting,
            RidgeSide::Right => self.right = setting,
        }
    }

    /// The same layers for the ridge walked the other way, or seen in a
    /// mirror: the two sides change places.
    pub fn swapped(self) -> RidgeLayers {
        RidgeLayers {
            left: self.right,
            right: self.left,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_grow_and_add_up() {
        let setting = LayerSetting {
            first_height: 0.1,
            growth: 2.0,
            layers: 3,
        };
        assert_eq!(
            setting.distances(),
            [0.0, 0.1, 0.30000000000000004, 0.7000000000000001]
        );
        assert_eq!(setting.height(3), 0.4);
        assert!((setting.total() - 0.7).abs() < 1e-15);
        assert!(setting.check().is_ok());
        for bad in [
            LayerSetting {
                layers: 0,
                ..setting
            },
            LayerSetting {
                growth: 0.0,
                ..setting
            },
            LayerSetting {
                first_height: f64::NAN,
                ..setting
            },
        ] {
            assert!(bad.check().is_err());
        }
    }

    #[test]
    fn sides_are_stored_only_when_set() {
        let layers = RidgeLayers {
            left: Some(LayerSetting {
                first_height: 0.01,
                growth: 1.2,
                layers: 5,
            }),
            right: None,
        };
        let json = serde_json::to_string(&layers).unwrap();
        assert_eq!(
            json,
            r#"{"left":{"first_height":0.01,"growth":1.2,"layers":5}}"#
        );
        assert_eq!(serde_json::from_str::<RidgeLayers>(&json).unwrap(), layers);
        assert_eq!(layers.swapped().right, layers.left);
    }
}
