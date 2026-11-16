// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use numpy::PyArrayMethods;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use relay_bp::bp::min_sum::{AdaptiveGammaConfig, MinSumDecoderConfig};
use relay_bp::bp::relay::StoppingCriterion;
use relay_bp::bp::sgam_relay::{SgamRelayDecoder, SgamRelayDecoderConfig};
use relay_bp::decoder::Bit;

use crate::decoder::{
    get_sprs_bit_matrix_from_python, validate_batch_shot_range, DecodeResult, DynDecoder,
};

// VERIFIED_MODULE: F64 Python binding for the frozen SGAM-in-Relay constructor.

#[pyclass(extends=DynDecoder, subclass, module = "bp")]
pub struct SgamRelayDecoderF64 {}

#[pymethods]
impl SgamRelayDecoderF64 {
    #[new]
    #[pyo3(signature = (check_matrix, error_priors, alpha=1.0, pre_iter=80, num_sets=300, set_max_iter=60, stop_nconv=5, stopping_criterion="nconv".to_string(), adaptive_gamma_gamma_min=-0.296368677642675, adaptive_gamma_gamma_max=1.0723607199103, adaptive_gamma_initial_gamma_min=-0.22628432386414646, adaptive_gamma_initial_gamma_max=0.6216020925981884, adaptive_gamma_seed=0, adaptive_gamma_kappa0=0.3889158850651435, adaptive_gamma_confidence_temperature=4.336413650468335, adaptive_gamma_beta=1.0, adaptive_gamma_zeta=0.02, adaptive_gamma_target_temperature=2.7000129617108777, adaptive_gamma_denominator_delta=1e-4, adaptive_gamma_update_interval=1))]
    #[allow(clippy::missing_transmute_annotations, clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        check_matrix: &Bound<'_, PyAny>,
        error_priors: &Bound<'_, PyArray1<f64>>,
        alpha: f64,
        pre_iter: usize,
        num_sets: usize,
        set_max_iter: usize,
        stop_nconv: usize,
        stopping_criterion: String,
        adaptive_gamma_gamma_min: f64,
        adaptive_gamma_gamma_max: f64,
        adaptive_gamma_initial_gamma_min: f64,
        adaptive_gamma_initial_gamma_max: f64,
        adaptive_gamma_seed: u64,
        adaptive_gamma_kappa0: f64,
        adaptive_gamma_confidence_temperature: f64,
        adaptive_gamma_beta: f64,
        adaptive_gamma_zeta: f64,
        adaptive_gamma_target_temperature: f64,
        adaptive_gamma_denominator_delta: f64,
        adaptive_gamma_update_interval: usize,
    ) -> PyResult<(Self, DynDecoder)> {
        let stopping_criterion = match stopping_criterion.as_str() {
            "pre_iter" => StoppingCriterion::PreIter,
            "nconv" => StoppingCriterion::NConv {
                stop_after: stop_nconv,
            },
            "all" => StoppingCriterion::All,
            unknown => {
                return Err(PyValueError::new_err(format!(
                    "unknown stopping_criterion {unknown:?}; expected one of: pre_iter, nconv, all"
                )))
            }
        };

        let adaptive_gamma = AdaptiveGammaConfig {
            enabled: true,
            pre_iter: 0,
            update_interval: adaptive_gamma_update_interval,
            gamma_min: adaptive_gamma_gamma_min,
            gamma_max: adaptive_gamma_gamma_max,
            initial_gamma_min: adaptive_gamma_initial_gamma_min,
            initial_gamma_max: adaptive_gamma_initial_gamma_max,
            seed: adaptive_gamma_seed,
            kappa0: adaptive_gamma_kappa0,
            confidence_temperature: adaptive_gamma_confidence_temperature,
            beta: adaptive_gamma_beta,
            zeta: adaptive_gamma_zeta,
            target_temperature: adaptive_gamma_target_temperature,
            denominator_delta: adaptive_gamma_denominator_delta,
        };
        let min_sum_config = MinSumDecoderConfig {
            error_priors: unsafe { error_priors.as_array() }.to_owned(),
            max_iter: set_max_iter,
            alpha: Some(alpha),
            adaptive_gamma,
            ..Default::default()
        };
        let relay_config = SgamRelayDecoderConfig {
            pre_iter,
            num_sets,
            set_max_iter,
            stopping_criterion,
        };
        let inner_decoder = SgamRelayDecoder::<f64>::new(
            Arc::new(get_sprs_bit_matrix_from_python(py, check_matrix)?),
            Arc::new(min_sum_config),
            Arc::new(relay_config),
        );

        Ok((Self {}, DynDecoder(Box::new(inner_decoder))))
    }

    pub fn decode<'py>(
        mut self_: PyRefMut<'_, Self>,
        py: Python<'py>,
        detectors: PyReadonlyArray1<'_, Bit>,
    ) -> Bound<'py, PyArray1<Bit>> {
        self_
            .as_super()
            .inner()
            .decode(detectors.as_array())
            .into_pyarray(py)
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

    #[pyo3(signature = (detectors, shot_offset=0))]
    pub fn decode_batch<'py>(
        mut self_: PyRefMut<'_, Self>,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'_, Bit>,
        shot_offset: u64,
    ) -> PyResult<Bound<'py, PyArray2<Bit>>> {
        validate_batch_shot_range(shot_offset, detectors.as_array().nrows())?;
        Ok(self_
            .as_super()
            .inner()
            .decode_batch_indexed(detectors.as_array(), shot_offset)
            .into_pyarray(py))
    }

    #[pyo3(signature = (detectors, shot_offset=0))]
    pub fn decode_detailed_batch(
        mut self_: PyRefMut<'_, Self>,
        detectors: PyReadonlyArray2<'_, Bit>,
        shot_offset: u64,
    ) -> PyResult<Vec<DecodeResult>> {
        validate_batch_shot_range(shot_offset, detectors.as_array().nrows())?;
        Ok(self_
            .as_super()
            .inner()
            .decode_detailed_batch_indexed(detectors.as_array(), shot_offset)
            .into_iter()
            .map(DecodeResult::new)
            .collect())
    }
}
