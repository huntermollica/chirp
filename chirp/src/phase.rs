//! Fixed-point phase accumulator (NCO-style).
//!
//! The phase lives in a `u64` where the full range [0, 2^64) maps to one cycle
//! [0, 1). Wraparound is exact and free via `wrapping_add`, and resolution is a
//! uniform 2^-64 cycle everywhere in the cycle.
//!
//! Float inputs are converted to the integer domain once per call. For a
//! fixed-frequency oscillator, use `Nco`, which converts the frequency to an
//! integer increment once and then only does exact integer adds per sample.

use std::f64::consts::TAU;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};


use thiserror::Error;
use num_complex::{Complex64, Complex};
use num_traits::{Float, NumCast};

/// 2^64 as an f64 (exactly representable).
const SCALE: f64 = 18_446_744_073_709_551_616.0;
/// 2^-53, used for the u64 -> f64 conversion back to cycles.
const INV_2_53: f64 = 1.0 / 9_007_199_254_740_992.0;

#[derive(Error, Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PhaseError {
    #[error("phase must be finite, got {0}")]
    NonFinitePhase(f64)

}

/// Convert any number of cycles (positive, negative, or > 1) to a raw phase
/// delta, modulo one cycle, rounded to the nearest 2^-64 cycle.
fn cycles_to_raw(cycles: f64) -> Result<u64, PhaseError> {
    if !cycles.is_finite() {
        return Err(PhaseError::NonFinitePhase(cycles));
    }
    // Work on the magnitude so small negative values keep full precision
    // (c - c.floor() would round -1e-30 to exactly 1.0).
    let frac = cycles.abs().fract(); // exact
    let scaled = (frac * SCALE).round(); // multiply by 2^64 is exact; round once
    let raw = if scaled >= SCALE { 0 } else { scaled as u64 };
    if cycles.is_sign_negative() {
        Ok(raw.wrapping_neg())
    } else {
        Ok(raw)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Phase {
    phase: u64,
}

impl Add for Phase {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self { phase: self.phase.wrapping_add(rhs.phase) }
    }
}

impl Sub for Phase {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self { phase: self.phase.wrapping_sub(rhs.phase)}
    }
}

impl Neg for Phase {
    type Output = Self;
    fn neg(self) -> Self {
        Self { phase: self.phase.wrapping_neg() }
    }
}

impl AddAssign for Phase {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Phase {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Phase {
    // ---- creating
    pub const fn new() -> Self {
        Self { phase: 0 }
    }

    pub const fn from_raw(raw: u64) -> Self {
        Self { phase: raw }
    }

    pub fn try_from_cycles(cycles: impl Into<f64>) -> Result<Self, PhaseError> {
        let raw = cycles_to_raw(cycles.into())?;
        Ok(Self { phase: raw })
    }

    pub fn from_cycles(cycles: impl Into<f64>) -> Self {
        Self::try_from_cycles(cycles).expect("phase must be finite")
    }

    pub fn try_from_radians(radians: impl Into<f64>) -> Result<Self, PhaseError> {
        let cycles = radians.into() / TAU;
        Self::try_from_cycles(cycles)
    }

    pub fn from_radians(radians: impl Into<f64>) -> Self {
        Self::try_from_radians(radians).expect("phase must be finite")
    }

    pub fn try_from_degrees(degrees: impl Into<f64>) -> Result<Self, PhaseError> {
        let cycles = degrees.into() / 360.0;
        Self::try_from_cycles(cycles)
    }

    pub fn from_degrees(degrees: impl Into<f64>) -> Self {
        Self::try_from_degrees(degrees).expect("phase must be finite")
    }

    // ---- reading -----------------------------------------------------------

    pub const fn raw(self) -> u64 {
        self.phase
    }

    /// Phase in cycles, guaranteed in [0, 1).
    /// Takes the top 53 bits so the result can never round up to 1.0.
    pub fn cycles(self) -> f64 {
        (self.phase >> 11) as f64 * INV_2_53
    }

    pub fn radians(self) -> f64 {
        self.cycles() * TAU
    }

    pub fn degrees(self) -> f64 {
        self.cycles() * 360.0
    }

    pub fn expj(self) -> Complex64 {
        Complex64::cis(self.radians())
    }

    /// Top `bits` bits of the phase, e.g. as an index into a 2^bits sine table.
    pub fn table_index(self, bits: u32) -> usize {
        assert!((1..=usize::BITS.min(64)).contains(&bits));
        (self.phase >> (64 - bits)) as usize
    }

    pub fn sin_cos(self) -> (f64, f64) {
        self.radians().sin_cos()
    }

    pub fn sin_as<T: Float>(self) -> T {
        <T as NumCast>::from(self.radians().sin())
            .expect("cannot convert sine to requested float type")
    }

    pub fn cos_as<T: Float>(self) -> T {
        <T as NumCast>::from(self.radians().cos())
            .expect("cannot convert cosine to requested float type")
    }

    pub fn cycles_as<T: Float>(self) -> T {
        let cycles = <T as NumCast>::from(self.cycles())
            .expect("cannot convert phase cycles to requested float type");
        let one = T::one();

        let cycles = if cycles >= one {
            T::zero()
        } else {
            cycles
        };

        debug_assert!(cycles >= T::zero() && cycles < one);
        cycles
    }

    pub fn radians_as<T: Float>(self) -> T {
        let radians = <T as NumCast>::from(self.radians())
            .expect("cannot convert phase radians to requested float type");
        let tau = <T as NumCast>::from(TAU)
            .expect("cannot convert TAU to requested float type");

        if radians >= tau { T::zero() } else { radians }
    }

    pub fn degrees_as<T: Float>(self) -> T {
        let degrees = <T as NumCast>::from(self.degrees())
            .expect("cannot convert phase degrees to requested float type");
        let full_rotation = <T as NumCast>::from(360.0_f64)
            .expect("cannot convert 360 degrees to requested float type");

        if degrees >= full_rotation {
            T::zero()
        } else {
            degrees
        }
    }

    pub fn expj_as<T: Float>(self) -> Complex<T> {
        let value = self.expj();

        Complex::new(
            <T as NumCast>::from(value.re).expect("cannot convert real component"),
            <T as NumCast>::from(value.im).expect("cannot convert imaginary component"),
        )
    }

    // ---- modifying ---------------------------------------------------------

    /// Exact integer add with wraparound. Everything else funnels into this.
    pub fn add_raw(&mut self, delta: u64) {
        self.phase = self.phase.wrapping_add(delta);
    }

    pub fn try_add_cycles(&mut self, cycles: impl Into<f64>) -> Result<(), PhaseError> {
        let raw = cycles_to_raw(cycles.into())?;
        self.add_raw(raw);
        Ok(())
    }

    pub fn add_cycles(&mut self, cycles: impl Into<f64>) {
        self.try_add_cycles(cycles).expect("could not add cycles");
    }

    pub fn try_add_radians(&mut self, radians: impl Into<f64>) -> Result<(), PhaseError> {
        let cycles = radians.into() / TAU;
        self.try_add_cycles(cycles)?;
        Ok(())
    }

    pub fn add_radians(&mut self, radians: impl Into<f64>) {
        self.try_add_radians(radians).expect("could not add radians");
    }

    pub fn try_add_degrees(&mut self, degrees: impl Into<f64>) -> Result<(), PhaseError> {
        let cycles = degrees.into() / 360.0;
        self.try_add_cycles(cycles)?;
        Ok(())
    }

    pub fn add_degrees(&mut self, degrees: impl Into<f64>) {
        self.try_add_degrees(degrees).expect("could not add degrees");
    }

    pub fn try_set_cycles(&mut self, cycles: impl Into<f64>) -> Result<(), PhaseError> {
        let raw = cycles_to_raw(cycles.into())?;
        self.phase = raw;
        Ok(())
    }

    pub fn set_cycles(&mut self, cycles: impl Into<f64>) {
        self.try_set_cycles(cycles).expect("could not set cycles");
    }

    pub fn reset(&mut self) {
        self.phase = 0;
    }

    // ---- comparing
    pub fn diff_cycles(self, other: Self) -> f64 {
        let d = (self - other).phase as i64;
        d as f64 / SCALE
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn quarter_turns_wrap_exactly() {
        let mut p = Phase::new();
        for _ in 0..4 {
            p.add_cycles(0.25);
        }
        assert_eq!(p.raw(), 0);
    }

    #[test]
    fn set_raw_works() {
        let raw_phase = 123456_u64;
        let p = Phase::from_raw(raw_phase);
        assert_eq!(p.raw(), raw_phase);
    }

    #[test]
    fn negative_wraps_into_range() {
        let mut p = Phase::new();
        p.add_cycles(-0.25);
        assert_eq!(p.cycles(), 0.75);
        p.add_degrees(-450); // i32 works via Into<f64>
        assert_eq!(p.cycles(), 0.5);
    }

    #[test]
    fn units_agree() {
        let mut p = Phase::new();
        p.add_radians(PI);
        assert_eq!(p.cycles(), 0.5);
        p.add_degrees(90.0f32);
        assert_eq!(p.cycles(), 0.75);
        p.add_cycles(2.25); // whole cycles drop out
        assert_eq!(p.raw(), 0);
    }

    #[test]
    fn tiny_negative_keeps_precision() {
        let p = Phase::from_cycles(-1e-18);
        // ~ -1e-18 * 2^64 = -18.4 -> -18 counts
        assert_eq!(p.raw(), 0u64.wrapping_sub(18));
    }

    #[test]
    fn cycles_never_reaches_one() {
        let p = Phase::from_raw(u64::MAX);
        assert!(p.cycles() < 1.0);
    }

    #[test]
    fn table_index_top_bits() {
        let p = Phase::from_cycles(0.5);
        assert_eq!(p.table_index(10), 512);
    }

    #[test]
    fn constructors_respect_units() {
        assert_eq!(Phase::from_degrees(90.0).cycles(), 0.25);
        assert_eq!(Phase::from_radians(PI).cycles(), 0.5);
    }

    #[test]
    fn non_finite_is_rejected() {
        assert!(Phase::try_from_cycles(f64::NAN).is_err());
        assert!(Phase::try_from_degrees(f64::INFINITY).is_err());
        let mut p = Phase::new();
        assert!(p.try_add_radians(f64::NEG_INFINITY).is_err());
        assert_eq!(p.raw(), 0); // unchanged on error
    }

    #[test]
    fn ops_and_diff() {
        // Dyadic values are exact in both f64 and the 2^-64 grid, so == is fair.
        let a = Phase::from_cycles(0.875);
        let b = Phase::from_cycles(0.25);
        assert_eq!(a + b, Phase::from_cycles(0.125)); // wraps past 1.0
        assert_eq!(b - a, Phase::from_cycles(0.375)); // wraps below 0.0
        assert_eq!(b.diff_cycles(a), 0.375); // short way round, not -0.625
        assert_eq!(a.diff_cycles(b), -0.375);
        assert_eq!(-Phase::from_cycles(0.25), Phase::from_cycles(0.75));
    }
}