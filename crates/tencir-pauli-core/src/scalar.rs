use std::hash::{Hash, Hasher};

pub use num_complex::Complex64;

/// Return exp(2πi exponent / dimension) for a nonzero Weyl dimension.
/// Keep the four axis roots exact so opposite transitions cancel exactly.
pub fn weyl_phase(exponent: u128, dimension: u128) -> Complex64 {
    let power = exponent % dimension;
    if power == 0 {
        return Complex64::new(1.0, 0.0);
    }
    if dimension % 2 == 0 && power == dimension / 2 {
        return Complex64::new(-1.0, 0.0);
    }
    if dimension % 4 == 0 {
        if power == dimension / 4 {
            return Complex64::new(0.0, 1.0);
        }
        if power == dimension - dimension / 4 {
            return Complex64::new(0.0, -1.0);
        }
    }
    Complex64::from_polar(1.0, std::f64::consts::TAU * power as f64 / dimension as f64)
}

/// Sum a multiset of coefficients in a reproducible order.
pub(crate) fn deterministic_sum(mut values: Vec<Complex64>) -> Complex64 {
    values.sort_by_key(|value| (value.re.to_bits(), value.im.to_bits()));
    values
        .into_iter()
        .fold(Complex64::default(), |sum, value| sum + value)
}

pub(crate) fn is_exact_zero(value: Complex64) -> bool {
    value.re == 0.0 && value.im == 0.0
}

/// Hash one binary64 value with both signed zeros represented identically.
pub fn hash_f64<H: Hasher>(value: f64, state: &mut H) {
    let bits = if value == 0.0 { 0 } else { value.to_bits() };
    bits.hash(state);
}

/// Hash a complex coefficient using the canonical binary64 zero rule.
pub fn hash_complex<H: Hasher>(value: Complex64, state: &mut H) {
    hash_f64(value.re, state);
    hash_f64(value.im, state);
}
