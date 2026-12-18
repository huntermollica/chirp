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

    pub fn sin<Tin: Float, Tout: Float>(
        &mut self,
        control: &[Tin]
    ) -> Vec<Tout> {
        sin(control, &mut self.phase, &self.config)
    }

    pub fn cos<Tin: Float, Tout: Float>(
        &mut self,
        control: &[Tin]
    ) -> Vec<Tout> {
        cos(control, &mut self.phase, &self.config)
    }

    pub fn cexp<Tin: Float, Tout: Float>(
        &mut self,
        control: &[Tin]
    ) -> Vec<Complex<Tout>> {
        cexp(control, &mut self.phase, &self.config)
    }

    pub fn square<Tin: Float, Tout: Float>(
        &mut self,
        control: &[Tin],
        duty_cycle: f64
    ) -> Vec<Tout> {
        square(control, &mut self.phase, &self.config, duty_cycle)
    }
}

impl Default for Vco {
    fn default() -> Self {
        Self::new()
    }
}

fn vco_impl_inplace<Tin: Float, Sample>(
    control: &[Tin],
    output: &mut [Sample],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    waveform: impl Fn(&PhaseAccumulator) -> Sample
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

pub fn cexp_inplace<Tin: Float, Tout: Float>(
    control: &[Tin],
    output: &mut [Complex<Tout>],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.expj_as::<Tout>();
    vco_impl_inplace(control, output, phase, config, waveform);
}

pub fn cexp<Tin: Float, Tout: Float>(
    control: &[Tin],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<Complex<Tout>> {
    let mut output
        = vec![Complex::new(Tout::zero(), Tout::zero()); control.len()];
    cexp_inplace(control, &mut output, phase, config);
    output
}

pub fn sin_inplace<Tin: Float, Tout: Float>(
    control: &[Tin],
    output: &mut [Tout],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.sin_as::<Tout>();
    vco_impl_inplace(control, output, phase, config, waveform);
}

pub fn sin<Tin: Float, Tout: Float>(
    control: &[Tin],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<Tout> {
    let mut output = vec![Tout::zero(); control.len()];
    sin_inplace(control, &mut output, phase, config);
    output
}

pub fn cos_inplace<Tin: Float, Tout: Float>(
    control: &[Tin],
    output: &mut [Tout],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) {
    let waveform = |p: &PhaseAccumulator| p.cos_as::<Tout>();
    vco_impl_inplace(control, output, phase, config, waveform);
}

pub fn cos<Tin: Float, Tout: Float>(
    control: &[Tin],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
) -> Vec<Tout> {
    let mut output = vec![Tout::zero(); control.len()];
    cos_inplace(control, &mut output, phase, config);
    output
}

pub fn square_inplace<Tin: Float, Tout: Float>(
    control: &[Tin],
    output: &mut [Tout],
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
            Tout::one()
        } else {
            -Tout::one()
        }
    };

    vco_impl_inplace(control, output, phase, config, waveform);
}

pub fn square<Tin: Float, Tout: Float>(
    control: &[Tin],
    phase: &mut PhaseAccumulator,
    config: &VcoConfig,
    duty_cycle: f64
) -> Vec<Tout> {
    let mut output = vec![Tout::zero(); control.len()];
    square_inplace(control, &mut output, phase, config, duty_cycle);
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
