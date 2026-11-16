// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use relay_bp::bp::sgam_experiment::{
    SgamExperimentConfig, SgamExperimentDecoder, SgamExperimentVariant,
};
use relay_bp::decoder::Bit;

use crate::decoder::{get_sprs_bit_matrix_from_python, DecodeResult, DynDecoder};

#[pyclass(extends=DynDecoder, subclass, module = "bp")]
pub struct SgamExperimentDecoderF64 {}

#[pymethods]
impl SgamExperimentDecoderF64 {
    #[new]
    #[pyo3(signature = (check_matrix, error_priors, variant, max_iter=3000, pre_iter=0, alpha=1.0, seed=0))]
    #[allow(clippy::missing_transmute_annotations, clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        check_matrix: &Bound<'_, PyAny>,
        error_priors: &Bound<'_, PyArray1<f64>>,
        variant: String,
        max_iter: usize,
        pre_iter: usize,
        alpha: f64,
        seed: u64,
    ) -> PyResult<(Self, DynDecoder)> {
        let parsed_variant = SgamExperimentVariant::parse(&variant).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown SGAM experiment variant {variant:?}; expected one of: {}",
                SgamExperimentVariant::NAMES.join(", ")
            ))
        })?;
        let experiment = Arc::new(SgamExperimentConfig {
            variant: parsed_variant,
            max_iter,
            pre_iter,
            alpha,
            seed,
        });
        let inner_decoder = SgamExperimentDecoder::<f64>::new(
            Arc::new(get_sprs_bit_matrix_from_python(py, check_matrix)?),
            unsafe { error_priors.as_array() }.to_owned(),
            experiment,
        );
        Ok((Self {}, DynDecoder(Box::new(inner_decoder))))
    }

    pub fn decode_detailed(
        mut self_: PyRefMut<'_, Self>,
        detectors: PyReadonlyArray1<'_, Bit>,
    ) -> DecodeResult {
        DecodeResult::new(
            self_
                .as_super()
                .inner()
                .decode_detailed(detectors.as_array()),
        )
    }
}

use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::types::{PyDict, PyList};
use relay_bp::bp::min_sum::AdaptiveGammaConfig;
use relay_bp::bp::sgam_experiment::{
    StandaloneExperimentConfig, StandaloneExperimentDecoder, StandaloneExperimentResult,
    StandaloneFamily,
};

/// Independent single-trajectory experiment, with candidate-time posteriors.
#[pyclass(module = "bp")]
pub struct SgamStandaloneExperimentDecoderF64 {
    inner: StandaloneExperimentDecoder,
    rows: usize,
}

fn standalone_dict<'py>(
    py: Python<'py>,
    captured: StandaloneExperimentResult,
    shot: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let result = captured.result;
    let n = result.decoding.len();
    let count = usize::from(result.success);
    let mut corrections = ndarray::Array2::<Bit>::zeros((count, n));
    let mut posteriors = ndarray::Array2::<f64>::zeros((count, n));
    if count == 1 {
        corrections.row_mut(0).assign(&result.decoding);
        posteriors.row_mut(0).assign(&result.posterior_ratios);
    }
    out.set_item("fixed_mask", captured.fixed_mask)?;
    out.set_item(
        "fixed_values",
        ndarray::Array1::from_vec(captured.fixed_values).into_pyarray(py),
    )?;
    out.set_item("global_shot_id", shot)?;
    out.set_item("candidate_decodings", corrections.into_pyarray(py))?;
    out.set_item("candidate_posteriors", posteriors.into_pyarray(py))?;
    out.set_item(
        "candidate_stage_ids",
        captured.candidate_stage.into_iter().collect::<Vec<_>>(),
    )?;
    out.set_item("candidate_count", count)?;
    out.set_item("decoding", result.decoding.into_pyarray(py))?;
    out.set_item("posterior_ratios", result.posterior_ratios.into_pyarray(py))?;
    out.set_item(
        "decoded_detectors",
        result.decoded_detectors.into_pyarray(py),
    )?;
    out.set_item("success", result.success)?;
    out.set_item("decoding_quality", result.decoding_quality)?;
    out.set_item("iterations", result.iterations)?;
    out.set_item("max_iter", result.max_iter)?;
    out.set_item("gamma_updates", captured.gamma_updates)?;
    out.set_item("prepass_iterations", captured.prepass_iterations)?;
    out.set_item("main_iterations", captured.main_iterations)?;
    Ok(out)
}

#[pymethods]
impl SgamStandaloneExperimentDecoderF64 {
    #[new]
    #[pyo3(signature = (check_matrix, error_priors, family="sgam".to_string(), total_iter=3080, pre_iter=80, alpha=1.0, gamma0=0.15, seed=0, adaptive_gamma_gamma_min=-0.296368677642675, adaptive_gamma_gamma_max=1.0723607199103, adaptive_gamma_initial_gamma_min=-0.22628432386414646, adaptive_gamma_initial_gamma_max=0.6216020925981884, adaptive_gamma_kappa0=0.3889158850651435, adaptive_gamma_confidence_temperature=4.336413650468335, adaptive_gamma_beta=1.0, adaptive_gamma_zeta=0.02, adaptive_gamma_target_temperature=2.7000129617108777, adaptive_gamma_denominator_delta=1e-4, adaptive_gamma_update_interval=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        check_matrix: &Bound<'_, PyAny>,
        error_priors: &Bound<'_, PyArray1<f64>>,
        family: String,
        total_iter: usize,
        pre_iter: usize,
        alpha: f64,
        gamma0: f64,
        seed: u64,
        adaptive_gamma_gamma_min: f64,
        adaptive_gamma_gamma_max: f64,
        adaptive_gamma_initial_gamma_min: f64,
        adaptive_gamma_initial_gamma_max: f64,
        adaptive_gamma_kappa0: f64,
        adaptive_gamma_confidence_temperature: f64,
        adaptive_gamma_beta: f64,
        adaptive_gamma_zeta: f64,
        adaptive_gamma_target_temperature: f64,
        adaptive_gamma_denominator_delta: f64,
        adaptive_gamma_update_interval: usize,
    ) -> PyResult<Self> {
        let family = StandaloneFamily::parse(&family)
            .ok_or_else(|| PyValueError::new_err("family must be bp, mem, dmem, or sgam"))?;
        let config = StandaloneExperimentConfig {
            family,
            total_iter,
            pre_iter,
            alpha,
            gamma0,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 0,
                seed,
                gamma_min: adaptive_gamma_gamma_min,
                gamma_max: adaptive_gamma_gamma_max,
                initial_gamma_min: adaptive_gamma_initial_gamma_min,
                initial_gamma_max: adaptive_gamma_initial_gamma_max,
                kappa0: adaptive_gamma_kappa0,
                confidence_temperature: adaptive_gamma_confidence_temperature,
                beta: adaptive_gamma_beta,
                zeta: adaptive_gamma_zeta,
                target_temperature: adaptive_gamma_target_temperature,
                denominator_delta: adaptive_gamma_denominator_delta,
                update_interval: adaptive_gamma_update_interval,
            },
        };
        config.validate().map_err(PyValueError::new_err)?;
        // Validate the controller at the Python boundary, avoiding a Rust panic.
        let a = &config.adaptive_gamma;
        if !(a.gamma_min.is_finite()
            && a.gamma_max.is_finite()
            && a.gamma_min <= a.gamma_max
            && a.initial_gamma_min.is_finite()
            && a.initial_gamma_max.is_finite()
            && a.gamma_min <= a.initial_gamma_min
            && a.initial_gamma_min < a.initial_gamma_max
            && a.initial_gamma_max <= a.gamma_max
            && a.kappa0.is_finite()
            && (0.0..=1.0).contains(&a.kappa0)
            && a.beta.is_finite()
            && (0.0..=1.0).contains(&a.beta)
            && a.confidence_temperature.is_finite()
            && a.confidence_temperature > 0.0
            && a.target_temperature.is_finite()
            && a.target_temperature > 0.0
            && a.zeta.is_finite()
            && a.zeta >= 0.0
            && a.denominator_delta.is_finite()
            && a.denominator_delta > 0.0
            && a.update_interval > 0)
        {
            return Err(PyValueError::new_err("invalid adaptive gamma parameters"));
        }
        let matrix = get_sprs_bit_matrix_from_python(py, check_matrix)?;
        let priors = unsafe { error_priors.as_array() }.to_owned();
        if priors.len() != matrix.cols()
            || priors.iter().any(|p| {
                !p.is_finite() || *p <= 0.0 || *p >= 1.0 || !((1.0 - *p) / *p).ln().is_finite()
            })
        {
            return Err(PyValueError::new_err(
                "priors must match columns, lie in (0,1), and yield finite prior LLRs",
            ));
        }
        let rows = matrix.rows();
        Ok(Self {
            inner: StandaloneExperimentDecoder::new(Arc::new(matrix), priors, config),
            rows,
        })
    }

    #[pyo3(signature = (detectors, global_shot_id=0))]
    fn decode_candidates<'py>(
        &mut self,
        py: Python<'py>,
        detectors: PyReadonlyArray1<'_, Bit>,
        global_shot_id: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let view = detectors.as_array();
        if view.len() != self.rows || view.iter().any(|x| *x > 1) {
            return Err(PyValueError::new_err(
                "detectors must be a binary vector matching matrix rows",
            ));
        }
        standalone_dict(py, self.inner.decode(view, global_shot_id), global_shot_id)
    }

    #[pyo3(signature = (detectors, shot_offset=0))]
    fn decode_candidates_batch<'py>(
        &mut self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'_, Bit>,
        shot_offset: u64,
    ) -> PyResult<Bound<'py, PyList>> {
        let view = detectors.as_array();
        crate::decoder::validate_batch_shot_range(shot_offset, view.nrows())?;
        if view.ncols() != self.rows || view.iter().any(|x| *x > 1) {
            return Err(PyValueError::new_err(
                "detectors must be a binary matrix matching check rows",
            ));
        }
        let out = PyList::empty(py);
        for (i, row) in view.outer_iter().enumerate() {
            let shot = shot_offset + i as u64;
            out.append(standalone_dict(py, self.inner.decode(row, shot), shot)?)?;
        }
        Ok(out)
    }
}
