use num_complex::Complex;
use num_traits::Float;

use crate::phase_accumulator::PhaseAccumulator;


#[derive(Debug)]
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
    ) -> Vec<T> {
        sin(control, &mut self.phase, &self.config)
    }

    pub fn cos<T: Float>(
        &mut self,
        control: &[T]
    ) -> Vec<T> {
        cos(control, &mut self.phase, &self.config)
    }

    pub fn cexp<T: Float>(
        &mut self,
        control: &[T]
    ) -> Vec<Complex<T>> {
        cexp(control, &mut self.phase, &self.config)
    }

    pub fn square<T: Float>(
        &mut self,
        control: &[T],
        duty_cycle: f64
    ) -> Vec<T> {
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
) {
    // implementation details
    assert_eq!(control.len(), output.len());
    assert!(config.sample_rate_hz.is_finite() && config.sample_rate_hz > 0.0);
    assert!(config.center_freq.is_finite());
    assert!(config.sensitivity.is_finite());

    for (&control_value, sample) in control.iter().zip(output.iter_mut()) {
        let control_value = control_value.to_f64().expect("cannot convert control value to f64");
        let frequency_hz =
            config.center_freq + config.sensitivity * control_value;
        let step_cycles = frequency_hz / config.sample_rate_hz;

        assert!(step_cycles.is_finite());

        // Output at the current phase, then advance to the next sample.
        *sample = waveform(phase);
        phase.add_cycles(step_cycles);
    }
}

pub fn cexp_into<T: Float>(
    control: &[T],
    output: &mut [Complex<T>],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.expj_as::<T>();
    vco_impl_into(control, output, phase, config, waveform);
}

pub fn cexp<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<Complex<T>> {
    let mut output
        = vec![Complex::new(T::zero(), T::zero()); control.len()];
    cexp_into(control, &mut output, phase, config);
    output
}

pub fn sin_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.sin_as::<T>();
    vco_impl_into(control, output, phase, config, waveform);
}

pub fn sin<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<T> {
    let mut output = vec![T::zero(); control.len()];
    sin_into(control, &mut output, phase, config);
    output
}

pub fn cos_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.cos_as::<T>();
    vco_impl_into(control, output, phase, config, waveform);
}

pub fn cos<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<T> {
    let mut output = vec![T::zero(); control.len()];
    cos_into(control, &mut output, phase, config);
    output
}

pub fn square_into<T: Float>(
    control: &[T],
    output: &mut [T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    duty_cycle: f64
) {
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

    vco_impl_into(control, output, phase, config, waveform);
}

pub fn square<T: Float>(
    control: &[T],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    duty_cycle: f64
) -> Vec<T> {
    let mut output = vec![T::zero(); control.len()];
    square_into(control, &mut output, phase, config, duty_cycle);
    output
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
