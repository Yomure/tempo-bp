// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use ndarray::Array2;
use numpy::PyArrayMethods;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use relay_bp::bp::min_sum::{AdaptiveGammaConfig, MinSumDecoderConfig};
use relay_bp::bp::sgam_relay_diversity::{
    FailedLegPosteriorAction, SgamRelayDiversityDecoder, SgamRelayDiversityDecoderConfig,
    SgamRelayDiversityStoppingCriterion,
};
use relay_bp::decoder::{Bit, DecodeResult as DecodeResultInner, Decoder, SparseBitMatrix};

use crate::decoder::{get_sprs_bit_matrix_from_python, validate_batch_shot_range, DynDecoder};

// VERIFIED_MODULE: F64 binding with immutable trace reconstruction inputs.

#[pyclass(module = "bp")]
pub struct SgamRelayDiversityDecodeResult {
    inner: DecodeResultInner,
    unique_candidate_count: Option<usize>,
    executed_leg_count: Option<usize>,
}

impl SgamRelayDiversityDecodeResult {
    fn new(
        inner: DecodeResultInner,
        unique_candidate_count: Option<usize>,
        executed_leg_count: Option<usize>,
    ) -> Self {
        Self {
            inner,
            unique_candidate_count,
            executed_leg_count,
        }
    }
}

#[pymethods]
impl SgamRelayDiversityDecodeResult {
    #[getter]
    pub fn decoding<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Bit>> {
        PyArray1::from_array(py, &self.inner.decoding)
    }

    #[getter]
    pub fn decoded_detectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Bit>> {
        PyArray1::from_array(py, &self.inner.decoded_detectors)
    }

    #[getter]
    pub fn posterior_ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_array(py, &self.inner.posterior_ratios)
    }

    #[getter]
    pub fn success(&self) -> bool {
        self.inner.success
    }

    #[getter]
    pub fn decoding_quality(&self) -> f64 {
        self.inner.decoding_quality
    }

    #[getter]
    pub fn candidate_count(&self) -> usize {
        self.inner.candidate_count
    }

    #[getter]
    pub fn unique_candidate_count(&self) -> Option<usize> {
        self.unique_candidate_count
    }

    #[getter]
    pub fn executed_leg_count(&self) -> Option<usize> {
        self.executed_leg_count
    }

    #[getter]
    pub fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.max_iter
    }
}

#[pyclass(extends=DynDecoder, subclass, module = "bp")]
pub struct SgamRelayDiversityExperimentDecoderF64 {
    check_matrix: Arc<SparseBitMatrix>,
    min_sum_config: Arc<MinSumDecoderConfig>,
    relay_config: Arc<SgamRelayDiversityDecoderConfig>,
}

#[pymethods]
impl SgamRelayDiversityExperimentDecoderF64 {
    #[new]
    #[pyo3(signature = (check_matrix, error_priors, alpha=1.0, pre_iter=80, num_sets=300, set_max_iter=60, stop_nconv=5, stopping_criterion="nconv".to_string(), adaptive_gamma_gamma_min=-0.296368677642675, adaptive_gamma_gamma_max=1.0723607199103, adaptive_gamma_initial_gamma_min=-0.22628432386414646, adaptive_gamma_initial_gamma_max=0.6216020925981884, adaptive_gamma_seed=0, adaptive_gamma_kappa0=0.3889158850651435, adaptive_gamma_confidence_temperature=4.336413650468335, adaptive_gamma_beta=1.0, adaptive_gamma_zeta=0.02, adaptive_gamma_target_temperature=2.7000129617108777, adaptive_gamma_denominator_delta=1e-4, adaptive_gamma_update_interval=1, posterior_restart_interval=0, gamma_anchor_radius_fraction=None, deduplicate_candidates=false, failed_leg_posterior_action="retain".to_string()))]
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
        posterior_restart_interval: usize,
        gamma_anchor_radius_fraction: Option<f64>,
        deduplicate_candidates: bool,
        failed_leg_posterior_action: String,
    ) -> PyResult<(Self, DynDecoder)> {
        if !matches!(posterior_restart_interval, 0 | 1 | 4) {
            return Err(PyValueError::new_err(
                "posterior_restart_interval must be one of: 0, 1, 4",
            ));
        }
        if !gamma_anchor_radius_fraction.is_none_or(|fraction| fraction == 0.25) {
            return Err(PyValueError::new_err(
                "gamma_anchor_radius_fraction must be None or 0.25",
            ));
        }
        let failed_leg_posterior_action = match failed_leg_posterior_action.as_str() {
            "retain" => FailedLegPosteriorAction::Retain,
            "reset" => FailedLegPosteriorAction::Reset,
            "reflect" => FailedLegPosteriorAction::Reflect,
            unknown => {
                return Err(PyValueError::new_err(format!(
                    "unknown failed_leg_posterior_action {unknown:?}; expected one of: retain, reset, reflect"
                )))
            }
        };
        if failed_leg_posterior_action != FailedLegPosteriorAction::Retain
            && posterior_restart_interval != 0
        {
            return Err(PyValueError::new_err(
                "failed_leg_posterior_action must be retain when posterior_restart_interval is nonzero",
            ));
        }

        let stopping_criterion = match stopping_criterion.as_str() {
            "pre_iter" => SgamRelayDiversityStoppingCriterion::PreIter,
            "nconv" => SgamRelayDiversityStoppingCriterion::NConv {
                stop_after: stop_nconv,
            },
            "nunique" => SgamRelayDiversityStoppingCriterion::NUnique {
                stop_after: stop_nconv,
            },
            "all" => SgamRelayDiversityStoppingCriterion::All,
            unknown => {
                return Err(PyValueError::new_err(format!(
                    "unknown stopping_criterion {unknown:?}; expected one of: pre_iter, nconv, nunique, all"
                )))
            }
        };
        if matches!(
            stopping_criterion,
            SgamRelayDiversityStoppingCriterion::NUnique { .. }
        ) && !deduplicate_candidates
        {
            return Err(PyValueError::new_err(
                "nunique stopping requires deduplicate_candidates=true",
            ));
        }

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
        let relay_config = SgamRelayDiversityDecoderConfig {
            pre_iter,
            num_sets,
            set_max_iter,
            stopping_criterion,
            posterior_restart_interval,
            gamma_anchor_radius_fraction,
            deduplicate_candidates,
            failed_leg_posterior_action,
        };
        let check_matrix = Arc::new(get_sprs_bit_matrix_from_python(py, check_matrix)?);
        let min_sum_config = Arc::new(min_sum_config);
        let relay_config = Arc::new(relay_config);
        let inner_decoder = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix.clone(),
            min_sum_config.clone(),
            relay_config.clone(),
        );

        Ok((
            Self {
                check_matrix,
                min_sum_config,
                relay_config,
            },
            DynDecoder(Box::new(inner_decoder)),
        ))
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
    ) -> SgamRelayDiversityDecodeResult {
        let dyn_decoder = self_.as_super();
        let decoder = dyn_decoder.inner();
        let result = decoder.decode_detailed(detectors.as_array());
        let unique_candidate_count = decoder.unique_candidate_count();
        let executed_leg_count = decoder.executed_leg_count();
        SgamRelayDiversityDecodeResult::new(result, unique_candidate_count, executed_leg_count)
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
    ) -> PyResult<Vec<SgamRelayDiversityDecodeResult>> {
        validate_batch_shot_range(shot_offset, detectors.as_array().nrows())?;
        let mut owned_decoder = self_.as_super().0.clone();
        let decoder = owned_decoder.as_mut();
        let detectors = detectors.as_array();
        let mut results = Vec::with_capacity(detectors.nrows());
        for (index, row) in detectors.outer_iter().enumerate() {
            decoder.prepare_for_shot(shot_offset + index as u64);
            let result = decoder.decode_detailed(row);
            results.push(SgamRelayDiversityDecodeResult::new(
                result,
                decoder.unique_candidate_count(),
                decoder.executed_leg_count(),
            ));
        }
        Ok(results)
    }

    /// Decode an indexed shot and return every syndrome-valid physical candidate.
    /// Candidate rows include duplicate corrections in stage-arrival order.
    /// Reconstruction follows the trace API and leaves this decoder's RNG unchanged.
    #[pyo3(signature = (detectors, global_shot_id=0))]
    pub fn decode_candidates<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray1<'_, Bit>,
        global_shot_id: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut candidate_decoder = SgamRelayDiversityDecoder::<f64>::new(
            self.check_matrix.clone(),
            self.min_sum_config.clone(),
            self.relay_config.clone(),
        );
        let (result, candidates) =
            candidate_decoder.decode_with_candidates(detectors.as_array(), global_shot_id);
        let mut candidate_decodings =
            Array2::<Bit>::zeros((candidates.len(), self.min_sum_config.error_priors.len()));
        for (mut row, candidate) in candidate_decodings.outer_iter_mut().zip(&candidates) {
            row.assign(candidate);
        }

        let captured = PyDict::new(py);
        captured.set_item("global_shot_id", global_shot_id)?;
        captured.set_item("decoding", PyArray1::from_array(py, &result.decoding))?;
        captured.set_item(
            "decoded_detectors",
            PyArray1::from_array(py, &result.decoded_detectors),
        )?;
        captured.set_item(
            "posterior_ratios",
            PyArray1::from_array(py, &result.posterior_ratios),
        )?;
        captured.set_item("success", result.success)?;
        captured.set_item("decoding_quality", result.decoding_quality)?;
        captured.set_item("candidate_count", result.candidate_count)?;
        captured.set_item("iterations", result.iterations)?;
        captured.set_item("max_iter", result.max_iter)?;
        captured.set_item(
            "unique_candidate_count",
            candidate_decoder.unique_candidate_count(),
        )?;
        captured.set_item("executed_leg_count", candidate_decoder.executed_leg_count())?;
        captured.set_item(
            "boundary_action_count",
            candidate_decoder.failed_leg_posterior_action_count(),
        )?;
        captured.set_item("candidate_decodings", candidate_decodings.into_pyarray(py))?;
        Ok(captured)
    }

    #[pyo3(signature = (detectors, global_shot_id))]
    pub fn decode_detailed_with_gamma_trace<'py>(
        &mut self,
        py: Python<'py>,
        detectors: PyReadonlyArray1<'_, Bit>,
        global_shot_id: u64,
    ) -> PyResult<(SgamRelayDiversityDecodeResult, Bound<'py, PyDict>)> {
        let mut trace_decoder = SgamRelayDiversityDecoder::<f64>::new(
            self.check_matrix.clone(),
            self.min_sum_config.clone(),
            self.relay_config.clone(),
        );
        let (result, trace) =
            trace_decoder.decode_detailed_with_gamma_trace(detectors.as_array(), global_shot_id);
        let unique_candidate_count = trace_decoder.unique_candidate_count();
        let executed_leg_count = trace_decoder.executed_leg_count();
        let trace_dict = PyDict::new(py);
        trace_dict.set_item("global_shot_id", trace.global_shot_id)?;
        trace_dict.set_item("initial_gamma_width", trace.initial_gamma_width)?;
        match trace.first_leg_start_anchor.as_ref() {
            Some(anchor) => {
                trace_dict.set_item("first_leg_start_anchor", PyArray1::from_array(py, anchor))?
            }
            None => trace_dict.set_item("first_leg_start_anchor", py.None())?,
        }
        let updates: Vec<_> = trace
            .updates
            .iter()
            .map(|update| {
                (
                    update.leg,
                    update.completed_round,
                    update.normalized_rms_from_anchor,
                    update.pearson_correlation_with_anchor,
                    update.gamma_min,
                    update.gamma_max,
                )
            })
            .collect();
        trace_dict.set_item("updates", updates)?;
        trace_dict.set_item(
            "leg_start_pairwise_normalized_rms",
            trace.leg_start_pairwise_normalized_rms(),
        )?;
        trace_dict.set_item("leg_terminal_rounds", trace.leg_terminal_rounds)?;

        Ok((
            SgamRelayDiversityDecodeResult::new(result, unique_candidate_count, executed_leg_count),
            trace_dict,
        ))
    }
}
