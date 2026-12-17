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

/// Recognize a complete Fourier sum with a common shift and phase vector k*b.
/// Its amplitude is d*c on inputs with b·m = r (mod d), zero everywhere else.
/// The caller supplies only terms with identical non-Weyl factors.
pub(crate) fn weyl_projector<'a>(
    dimension: usize,
    term: impl Fn(usize) -> Option<(&'a [(u32, u32, u32)], Complex64)>,
) -> Option<u32> {
    let (base, coefficient) = term(0)?;
    if base.is_empty() || base.iter().any(|&(_, _, phase)| phase != 0) {
        return None;
    }
    let (direction, next) = term(1)?;
    if direction.first()?.2 != 1 || direction.len() != base.len() {
        return None;
    }
    let d = dimension as u128;
    // Match the stored coefficients exactly. A perturbed phase series must
    // go through general aggregation and the usual leakage checks.
    let phase = (0..d).find(|&p| coefficient * weyl_phase(p, d) == next)?;
    for k in 1..dimension {
        let (word, value) = term(k)?;
        if word.len() != base.len() || value != coefficient * weyl_phase(phase * k as u128, d) {
            return None;
        }
        for ((&(site, shift, _), &(_, _, b)), &triple) in base.iter().zip(direction).zip(word) {
            if triple != (site, shift, (u128::from(b) * k as u128 % d) as u32) {
                return None;
            }
        }
    }
    Some(((d - phase) % d) as u32)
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
