//! Sums and products of floating point numbers without rounding errors,
//! for signs that the orientation tests of `robust` do not give.
//!
//! A number is kept as an expansion (Shewchuk 1997): a list of floating
//! point numbers whose exact sum it is, each smaller than the last bit of
//! the next, the smallest first. The sign of an expansion is the sign of
//! its largest part. Results are exact unless a product falls below the
//! smallest normal number or above the largest, as with the tests of
//! `robust`.

use std::cmp::Ordering;

/// A number as the exact sum of its parts, the smallest first, none zero.
#[derive(Debug, Clone, Default)]
pub(crate) struct Expansion(Vec<f64>);

/// `a + b` as the rounded sum and what the rounding lost.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virtual = x - a;
    let a_virtual = x - b_virtual;
    (x, (a - a_virtual) + (b - b_virtual))
}

/// `a * b` as the rounded product and what the rounding lost.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    (x, a.mul_add(b, -x))
}

impl Expansion {
    /// `a - b`.
    pub(crate) fn difference(a: f64, b: f64) -> Self {
        let (x, y) = two_sum(a, -b);
        let mut parts = Vec::with_capacity(2);
        if y != 0.0 {
            parts.push(y);
        }
        if x != 0.0 {
            parts.push(x);
        }
        Expansion(parts)
    }

    /// `self + b` (Shewchuk's Grow-Expansion, without the zeros).
    fn grow(&mut self, b: f64) {
        let mut carry = b;
        let mut kept = 0;
        for i in 0..self.0.len() {
            let (sum, lost) = two_sum(carry, self.0[i]);
            carry = sum;
            if lost != 0.0 {
                self.0[kept] = lost;
                kept += 1;
            }
        }
        self.0.truncate(kept);
        if carry != 0.0 {
            self.0.push(carry);
        }
    }

    pub(crate) fn add(mut self, other: &Expansion) -> Self {
        for &part in &other.0 {
            self.grow(part);
        }
        self
    }

    pub(crate) fn negate(mut self) -> Self {
        for part in &mut self.0 {
            *part = -*part;
        }
        self
    }

    /// `self * b` (Shewchuk's Scale-Expansion, without the zeros).
    fn scale(&self, b: f64) -> Self {
        let mut parts = Vec::with_capacity(2 * self.0.len());
        let Some((&first, rest)) = self.0.split_first() else {
            return Expansion(parts);
        };
        let (mut carry, lost) = two_product(first, b);
        if lost != 0.0 {
            parts.push(lost);
        }
        for &part in rest {
            let (high, low) = two_product(part, b);
            let (sum, lost) = two_sum(carry, low);
            if lost != 0.0 {
                parts.push(lost);
            }
            // |high| is at least |sum|, so the plain sum loses what
            // two_sum finds.
            let (next, lost) = two_sum(high, sum);
            if lost != 0.0 {
                parts.push(lost);
            }
            carry = next;
        }
        if carry != 0.0 {
            parts.push(carry);
        }
        Expansion(parts)
    }

    pub(crate) fn multiply(&self, other: &Expansion) -> Self {
        let mut product = Expansion::default();
        for &part in &other.0 {
            product = product.add(&self.scale(part));
        }
        product
    }

    pub(crate) fn sign(&self) -> Ordering {
        match self.0.last() {
            Some(&largest) if largest > 0.0 => Ordering::Greater,
            Some(_) => Ordering::Less,
            None => Ordering::Equal,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_and_products_lose_nothing() {
        // (1 + 2^-60)(1 - 2^-60) - 1 = -2^-120, which rounding loses.
        let tiny = 2f64.powi(-60);
        let a = Expansion::difference(1.0, -tiny);
        let b = Expansion::difference(1.0, tiny);
        let product = a.multiply(&b);
        let rest = product.add(&Expansion::difference(0.0, 1.0));
        assert_eq!(rest.0, [-tiny * tiny]);
        assert_eq!(rest.sign(), Ordering::Less);
        assert_eq!(rest.clone().negate().sign(), Ordering::Greater);
        assert_eq!(rest.clone().add(&rest.negate()).sign(), Ordering::Equal);
        // 0.1 * 3 - 0.3 is not zero in floating point numbers; here it is
        // the exact product less the number 0.3.
        let three = Expansion::difference(3.0, 0.0);
        let tenth = Expansion::difference(0.1, 0.0);
        let exact = three.multiply(&tenth).add(&Expansion::difference(0.0, 0.3));
        let (x, y) = two_product(3.0, 0.1);
        assert_eq!(exact.0.iter().sum::<f64>(), (x - 0.3) + y);
    }
}
