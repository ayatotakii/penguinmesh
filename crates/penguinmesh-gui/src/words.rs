//! How numbers and counts are written in the window: every number with
//! the same number of significant digits, and a count with the noun in
//! the singular when there is one (as on the command line).

pub use penguinmesh_core::words::{count, noun, numbered};

/// How many significant digits a number shown in the window has.
pub const DIGITS: usize = 4;

/// A number with [`DIGITS`] significant digits, without the zeros at the
/// end that tell nothing: 0.09, 0.08962, 1.2, 1234, 0.0001235. Very small
/// and very large numbers are written with a power of ten (1.235e-5).
pub fn number(x: f64) -> String {
    if !x.is_finite() {
        return x.to_string();
    }
    if x == 0.0 {
        return "0".into();
    }
    let magnitude = x.abs().log10().floor() as i32;
    if !(-4..6).contains(&magnitude) {
        let text = format!("{:.*e}", DIGITS - 1, x);
        // 1.200e-5 → 1.2e-5
        return match text.split_once('e') {
            Some((mantissa, power)) => format!("{}e{power}", trimmed(mantissa)),
            None => text,
        };
    }
    let decimals = (DIGITS as i32 - 1 - magnitude).max(0) as usize;
    // Where rounding carries into one more digit (9.99996 → 10.000), the
    // digit added is followed by zeros only, which go.
    let text = trimmed(&format!("{x:.decimals$}"));
    if text == "-0" { "0".into() } else { text }
}

/// A number written with a decimal point, without the zeros at its end.
fn trimmed(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

/// A position as three numbers: (0.1235, 2, -1.5).
pub fn position(p: [f64; 3]) -> String {
    format!("({}, {}, {})", number(p[0]), number(p[1]), number(p[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_four_significant_digits() {
        assert_eq!(number(0.09), "0.09");
        assert_eq!(number(0.0900), "0.09");
        assert_eq!(number(0.089616), "0.08962");
        assert_eq!(number(1.0), "1");
        assert_eq!(number(1.2), "1.2");
        assert_eq!(number(0.25), "0.25");
        assert_eq!(number(1234.5678), "1235");
        assert_eq!(number(-2.5), "-2.5");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(9.99996), "10");
        assert_eq!(number(0.0001234567), "0.0001235");
        assert_eq!(number(0.00001234567), "1.235e-5");
        assert_eq!(number(1.2e7), "1.2e7");
        assert_eq!(number(-0.00001), "-1e-5");
        assert_eq!(position([0.123456789, -2.0, 1e-9]), "(0.1235, -2, 1e-9)");
    }
}
