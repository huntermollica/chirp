use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use chirp::Phase;

#[pyclass(name = "Phase", module = "chirp", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PyPhase(Phase);

fn check_finite(x: f64, what: &str) -> PyResult<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(PyValueError::new_err(format!("{what} must be finite, got {x}")))
    }
}

#[pymethods]
impl PyPhase {
    #[new]
    #[pyo3(signature = (cycles = 0.0))]
    fn new(cycles: f64) -> PyResult<Self> {
        Ok(Self(Phase::from_cycles(check_finite(cycles, "cycles")?)))
    }

    #[staticmethod]
    fn from_radians(radians: f64) -> PyResult<Self> {
        Ok(Self(Phase::from_radians(check_finite(radians, "radians")?)))
    }

    #[staticmethod]
    fn from_degrees(degrees: f64) -> PyResult<Self> {
        Ok(Self(Phase::from_degrees(check_finite(degrees, "degrees")?)))
    }

    #[staticmethod]
    fn from_raw(raw: u64) -> Self {
        Self(Phase::from_raw(raw))
    }

    #[getter]
    fn cycles(&self) -> f64 { self.0.cycles() }
    #[getter]
    fn radians(&self) -> f64 { self.0.radians() }
    #[getter]
    fn degrees(&self) -> f64 { self.0.degrees() }
    #[getter]
    fn raw(&self) -> u64 { self.0.raw() }

    fn __add__(&self, other: PyRef<'_, Self>) -> Self { Self(self.0 + other.0) }
    fn __sub__(&self, other: PyRef<'_, Self>) -> Self { Self(self.0 - other.0) }
    fn __neg__(&self) -> Self { Self(-self.0) }

    fn __repr__(&self) -> String {
        format!("Phase(cycles={})", self.0.cycles())
    }
}

#[pymodule(name = "_chirp")]
mod chirp_python {
    #[pymodule_export]
    use super::PyPhase;
}