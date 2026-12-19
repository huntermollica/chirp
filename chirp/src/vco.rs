use std::{fmt, error::Error};

use num_complex::Complex;
use num_traits::Float;

use crate::phase_accumulator::PhaseAccumulator;

#[derive(Debug)]
pub enum VcoError {
    InvalidSampleRate(f64),
    NonFiniteCenterFreq(f64),
    NonFiniteSensitivity(f64),
    InvalidDutyCycle(f64),
    LengthMismatch { control: usize, output: usize },
    NonFiniteControl { index: usize },
}

impl fmt::Display for VcoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VcoError::InvalidSampleRate(v) => 
                write!(f, "sample_rate_hz must be finite and > 0, got {v}"),
            VcoError::NonFiniteCenterFreq(v) => 
                write!(f, "center_freq must be finite, got {v}"),
            VcoError::NonFiniteSensitivity(v) => 
                write!(f, "sensitivity must be finite, got {v}"),
            VcoError::InvalidDutyCycle(v) => 
                write!(f, "duty_cycle must be between 0 and 1, inclusive, got {v}"),
            VcoError::LengthMismatch {control, output} => 
                write!(f, "control has {control} samples, but output has {output}"),
            VcoError::NonFiniteControl {index} => 
                write!(f, "control value at index {index} produced a non-finite frequency"),
        }
    }
}

impl Error for VcoError {}

#[derive(Debug, Clone, Copy)]
pub struct VcoConfig {
    pub center_freq: f64,
    pub sensitivity: f64,
    pub sample_rate_hz: f64
}

impl Default for VcoConfig {
    fn default() -> Self {
        Self {
            center_freq: 0.0,
            sensitivity: 0.0,
            sample_rate_hz: 1.0
        }
    }
}

impl VcoConfig {
    pub fn validate(&self) -> Result<(), VcoError> {
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(VcoError::InvalidSampleRate(self.sample_rate_hz));
        }
        if !self.center_freq.is_finite() {
            return Err(VcoError::NonFiniteCenterFreq(self.center_freq));
        }
        if !self.sensitivity.is_finite() {
            return Err(VcoError::NonFiniteSensitivity(self.sensitivity));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Vco {
    config: VcoConfig,
    phase: PhaseAccumulator
}

impl Vco {
    pub const fn new() -> Self {
        Self {
            config: VcoConfig {
                center_freq: 0.0,
                sensitivity: 0.0,
                sample_rate_hz: 1.0
            },
            phase: PhaseAccumulator::new()
        }
    }

    pub const fn with_config(config: VcoConfig) -> Self {
        Self {
            config,
            phase: PhaseAccumulator::new()
        }
    }

    pub fn phase(&self) -> &PhaseAccumulator {
        &self.phase
    }

    pub fn set_phase(&mut self, phase: PhaseAccumulator) {
        self.phase = phase;
    }

    pub fn config(&self) -> &VcoConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: VcoConfig) {
        self.config = config
    }

    pub fn sin<T: Float>(
        &mut self,
        control: &[T]
    ) -> Result<Vec<T>, VcoError> {
        sin(control, &mut self.phase, &self.config)
    }

    pub fn cos<T: Float>(
        &mut self,
        control: &[T]
    ) -> Result<Vec<T>, VcoError> {
        cos(control, &mut self.phase, &self.config)
    }

    pub fn cexp<T: Float>(
        &mut self,
        control: &[T]
    ) -> Result<Vec<Complex<T>>, VcoError> {
        cexp(control, &mut self.phase, &self.config)
    }

    pub fn square<T: Float>(
        &mut self,
        control: &[T],
        duty_cycle: f64
    ) -> Result<Vec<T>, VcoError> {
        square(control, &mut self.phase, &self.config, duty_cycle)
    }
}

impl Default for Vco {
    fn default() -> Self {
        Self::new()
    }
}

fn vco_impl_into<I: Float, O>(
    control: &[I],
    output: &mut [O],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    waveform: impl Fn(&PhaseAccumulator) -> O
) -> Result<(), VcoError> {
    if control.len() != output.len() {
        return Err(VcoError::LengthMismatch { control: control.len(), output: output.len() });
    }
    config.validate()?;

    for (index, (&c, sample)) in control.iter().zip(output.iter_mut()).enumerate() {
        let c = c.to_f64().ok_or(VcoError::NonFiniteControl { index })?;
        let step_cycles = (config.center_freq + config.sensitivity * c) / config.sample_rate_hz;
        if !step_cycles.is_finite() {
            return Err(VcoError::NonFiniteControl { index });
        }
        *sample = waveform(phase);
        phase.add_cycles(step_cycles);
    }
    Ok(())
}

pub fn cexp_into<T: Float>(
    control: &[T],
    output: &mut [Complex<T>],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<(), VcoError> {
    let waveform = |p: &PhaseAccumulator| p.expj_as::<T>();
    vco_impl_into(control, output, phase, config, waveform)
}

pub fn cexp<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<Vec<Complex<T>>, VcoError> {
    let mut output = vec![Complex::new(T::zero(), T::zero()); control.len()];
    cexp_into(control, &mut output, phase, config)?;
    Ok(output)
}

pub fn sin_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<(), VcoError> {
    let waveform = |p: &PhaseAccumulator| p.sin_as::<T>();
    vco_impl_into(control, output, phase, config, waveform)
}

pub fn sin<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<Vec<T>, VcoError> {
    let mut output = vec![T::zero(); control.len()];
    sin_into(control, &mut output, phase, config)?;
    Ok(output)
}

pub fn cos_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<(), VcoError> {
    let waveform = |p: &PhaseAccumulator| p.cos_as::<T>();
    vco_impl_into(control, output, phase, config, waveform)
}

pub fn cos<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Result<Vec<T>, VcoError> {
    let mut output = vec![T::zero(); control.len()];
    cos_into(control, &mut output, phase, config)?;
    Ok(output)
}

pub fn square_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    duty_cycle: f64
) -> Result<(), VcoError> {
    assert!(
        duty_cycle.is_finite()
        && (0.0..=1.0).contains(&duty_cycle),
        "duty_cycle must be between 0 and 1"
    );

    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
    let threshold =  (duty_cycle * TWO_POW_64).ceil() as u64;

    let waveform = |p: &PhaseAccumulator| {
        if duty_cycle == 1.0 || p.raw() < threshold {
            T::one()
        } else {
            -T::one()
        }
    };

    vco_impl_into(control, output, phase, config, waveform)
}

pub fn square<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    duty_cycle: f64
) -> Result<Vec<T>, VcoError> {
    let mut output = vec![T::zero(); control.len()];
    square_into(control, &mut output, phase, config, duty_cycle)?;
    Ok(output)
}

// pub enum VcoSamples<T>{
//     Real(Vec<T>),
//     Complex(Vec<Complex<T>>)
// }
//
// pub enum VcoOutput {
//     Sine,
//     Cosine,
//     ComplexExponential,
//     // Square(f64)
// }
//
// pub fn vco<Tin: Float, Tout: Float>(
//     control: &[Tin],
//     phase: &mut PhaseAccumulator,
//     config: &VcoConfig,
//     mode: &VcoOutput
// ) -> VcoSamples<Tout> {
//     match mode {
//         VcoOutput::Sine =>
//             VcoSamples::Real(sin(control, phase, config)),
//         VcoOutput::Cosine =>
//             VcoSamples::Real(cos(control, phase, config)),
//         VcoOutput::ComplexExponential =>
//             VcoSamples::Complex(cexp(control, phase, config))
//     }
// }
