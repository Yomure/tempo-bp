//! Python boundary for the controlled multi-leg ablation generator.
use crate::decoder::{get_sprs_bit_matrix_from_python, validate_batch_shot_range};
use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList},
};
use relay_bp::{
    bp::{
        ablation_multileg::{
            validate_theta, MultilegConfig, MultilegDecoder, MultilegNumericalError,
            MultilegResult, OuterStop, Prepass,
        },
        min_sum::AdaptiveGammaConfig,
    },
    decoder::Bit,
};
use std::sync::Arc;

#[pyclass(module = "bp")]
pub struct SgamMultilegExperimentDecoderF64 {
    inner: MultilegDecoder,
    rows: usize,
}

fn capture<'py>(py: Python<'py>, r: MultilegResult, shot: u64) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let n = r.selected.decoding.len();
    let mut corrections = Array2::<Bit>::zeros((r.candidates.len(), n));
    let mut posteriors = Array2::<f64>::zeros((r.candidates.len(), n));
    let mut costs = Vec::new();
    let mut stages = Vec::new();
    let mut iterations = Vec::new();
    let mut cumulative = Vec::new();
    let mut updates = Vec::new();
    for (i, c) in r.candidates.iter().enumerate() {
        corrections.row_mut(i).assign(&c.result.decoding);
        posteriors.row_mut(i).assign(&c.result.posterior_ratios);
        costs.push(c.result.decoding_quality);
        stages.push(c.stage_id);
        iterations.push(c.result.iterations);
        cumulative.push(c.cumulative_iterations);
        updates.push(c.gamma_updates);
    }
    out.set_item("global_shot_id", shot)?;
    out.set_item("decoding", r.selected.decoding.into_pyarray(py))?;
    out.set_item(
        "posterior_ratios",
        r.selected.posterior_ratios.into_pyarray(py),
    )?;
    out.set_item(
        "decoded_detectors",
        r.selected.decoded_detectors.into_pyarray(py),
    )?;
    out.set_item("success", r.selected.success)?;
    out.set_item("decoding_quality", r.selected.decoding_quality)?;
    out.set_item("iterations", r.selected.iterations)?;
    out.set_item("max_iter", r.selected.max_iter)?;
    out.set_item("selected_stage_id", r.selected_stage_id)?;
    out.set_item("candidate_count", r.candidates.len())?;
    out.set_item("successful_stage_count", r.candidates.len())?;
    out.set_item("unique_count", r.unique_count)?;
    out.set_item("executed_leg_count", r.leg_iterations.len())?;
    out.set_item("prepass_iterations", r.prepass_iterations)?;
    out.set_item("main_iterations", r.main_iterations)?;
    out.set_item("gamma_updates", r.gamma_updates)?;
    out.set_item("fixed_mask", r.fixed_mask)?;
    out.set_item(
        "fixed_values",
        Array1::from_vec(r.fixed_values).into_pyarray(py),
    )?;
    out.set_item("candidate_decodings", corrections.into_pyarray(py))?;
    out.set_item("candidate_posteriors", posteriors.into_pyarray(py))?;
    out.set_item("candidate_costs", costs)?;
    out.set_item("candidate_stage_ids", stages)?;
    out.set_item("candidate_iterations", iterations)?;
    out.set_item("candidate_cumulative_iterations", cumulative)?;
    out.set_item("candidate_gamma_updates", updates)?;
    out.set_item("leg_theta_indices", r.leg_theta_indices)?;
    out.set_item("leg_iterations", r.leg_iterations)?;
    out.set_item("leg_gamma_updates", r.leg_gamma_updates)?;
    out.set_item("invalid_fallback", "prepass_terminal")?;
    Ok(out)
}

fn numerical_error(py: Python<'_>, e: MultilegNumericalError) -> PyResult<PyErr> {
    let detail = PyDict::new(py);
    detail.set_item("global_shot_id", e.shot)?;
    detail.set_item("stage_id", e.stage_id)?;
    detail.set_item("variable", e.variable)?;
    detail.set_item("value", e.value)?;
    detail.set_item(
        "posterior_ratios",
        e.terminal.posterior_ratios.into_pyarray(py),
    )?;
    detail.set_item("decoding", e.terminal.decoding.into_pyarray(py))?;
    detail.set_item(
        "decoded_detectors",
        e.terminal.decoded_detectors.into_pyarray(py),
    )?;
    detail.set_item("stage_iterations", e.terminal.iterations)?;
    detail.set_item("success", e.terminal.success)?;
    detail.set_item("fixed_mask", e.fixed_mask)?;
    detail.set_item(
        "fixed_values",
        Array1::from_vec(e.fixed_values).into_pyarray(py),
    )?;
    Ok(PyRuntimeError::new_err((
        format!(
            "nonfinite free terminal posterior at shot {} stage {} variable {}: {}",
            e.shot, e.stage_id, e.variable, e.value
        ),
        detail.unbind(),
    )))
}

fn override_theta(
    base: &AdaptiveGammaConfig,
    changes: &Bound<'_, PyDict>,
) -> PyResult<AdaptiveGammaConfig> {
    let mut a = base.clone();
    for (key, value) in changes.iter() {
        let key = key.extract::<String>()?;
        match key.as_str() {
            "adaptive_gamma_gamma_min" => a.gamma_min = value.extract()?,
            "adaptive_gamma_gamma_max" => a.gamma_max = value.extract()?,
            "adaptive_gamma_initial_gamma_min" => a.initial_gamma_min = value.extract()?,
            "adaptive_gamma_initial_gamma_max" => a.initial_gamma_max = value.extract()?,
            "adaptive_gamma_kappa0" => a.kappa0 = value.extract()?,
            "adaptive_gamma_confidence_temperature" => {
                a.confidence_temperature = value.extract()?
            }
            "adaptive_gamma_beta" => a.beta = value.extract()?,
            "adaptive_gamma_zeta" => a.zeta = value.extract()?,
            "adaptive_gamma_target_temperature" => a.target_temperature = value.extract()?,
            "adaptive_gamma_denominator_delta" => a.denominator_delta = value.extract()?,
            "adaptive_gamma_update_interval" => a.update_interval = value.extract()?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported leg theta key: {key}"
                )))
            }
        }
    }
    validate_theta(&a).map_err(PyValueError::new_err)?;
    Ok(a)
}

#[pymethods]
impl SgamMultilegExperimentDecoderF64 {
    #[new]
    #[pyo3(signature=(check_matrix,error_priors,pre_iter=80,num_sets=150,set_max_iter=120,prepass_type="bp".to_string(),controller="sgam".to_string(),posterior_source="previous".to_string(),stopping_criterion="all".to_string(),stop_nconv=5,alpha=1.0,gamma0=0.15,seed=0,theta_seed=0,leg_theta_pool=None,prepass_theta=None,adaptive_gamma_gamma_min=-0.296368677642675,adaptive_gamma_gamma_max=1.0723607199103,adaptive_gamma_initial_gamma_min=-0.22628432386414646,adaptive_gamma_initial_gamma_max=0.6216020925981884,adaptive_gamma_kappa0=0.3889158850651435,adaptive_gamma_confidence_temperature=4.336413650468335,adaptive_gamma_beta=1.0,adaptive_gamma_zeta=0.02,adaptive_gamma_target_temperature=2.7000129617108777,adaptive_gamma_denominator_delta=1e-4,adaptive_gamma_update_interval=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        check_matrix: &Bound<'_, PyAny>,
        error_priors: &Bound<'_, PyArray1<f64>>,
        pre_iter: usize,
        num_sets: usize,
        set_max_iter: usize,
        prepass_type: String,
        controller: String,
        posterior_source: String,
        stopping_criterion: String,
        stop_nconv: usize,
        alpha: f64,
        gamma0: f64,
        seed: u64,
        theta_seed: u64,
        leg_theta_pool: Option<&Bound<'_, PyList>>,
        prepass_theta: Option<&Bound<'_, PyDict>>,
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
        let prepass = match prepass_type.as_str() {
            "bp" => Prepass::Bp,
            "mem" => Prepass::Mem,
            "sgam" => Prepass::Sgam,
            _ => {
                return Err(PyValueError::new_err(
                    "prepass_type must be bp, mem, or sgam",
                ))
            }
        };
        let adaptive = match controller.as_str() {
            "sgam" => true,
            "fixed" => false,
            _ => return Err(PyValueError::new_err("controller must be fixed or sgam")),
        };
        let root_restart = match posterior_source.as_str() {
            "root" => true,
            "previous" => false,
            _ => {
                return Err(PyValueError::new_err(
                    "posterior_source must be root or previous",
                ))
            }
        };
        let stopping = match stopping_criterion.as_str() {
            "all" => OuterStop::All,
            "nconv" => OuterStop::Nconv,
            "nunique" => OuterStop::Nunique,
            _ => {
                return Err(PyValueError::new_err(
                    "stopping_criterion must be all, nconv, or nunique",
                ))
            }
        };
        let theta = AdaptiveGammaConfig {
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
        };
        let prepass_theta = match prepass_theta {
            Some(overrides) => override_theta(&theta, overrides)?,
            None => theta.clone(),
        };
        let mut pool = Vec::new();
        if let Some(items) = leg_theta_pool {
            if items.is_empty() {
                return Err(PyValueError::new_err(
                    "leg_theta_pool must be nonempty when supplied",
                ));
            }
            for item in items.iter() {
                pool.push(override_theta(&theta, item.cast::<PyDict>()?)?);
            }
        }
        let config = MultilegConfig {
            pre_iter,
            num_sets,
            set_max_iter,
            prepass,
            adaptive,
            root_restart,
            stopping,
            stop_count: stop_nconv,
            alpha,
            gamma0,
            seed,
            theta_seed,
            theta,
            prepass_theta,
            leg_theta_pool: pool,
        };
        config.validate().map_err(PyValueError::new_err)?;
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
            inner: MultilegDecoder::new(Arc::new(matrix), priors, config),
            rows,
        })
    }
    #[pyo3(signature=(detectors,global_shot_id=0))]
    fn decode_candidates<'py>(
        &mut self,
        py: Python<'py>,
        detectors: PyReadonlyArray1<'_, Bit>,
        global_shot_id: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let view = detectors.as_array();
        if view.len() != self.rows || view.iter().any(|x| *x > 1) {
            return Err(PyValueError::new_err(
                "detectors must be a binary vector matching check rows",
            ));
        }
        let result = match self.inner.decode(view, global_shot_id) {
            Ok(r) => r,
            Err(e) => return Err(numerical_error(py, e)?),
        };
        capture(py, result, global_shot_id)
    }
    #[pyo3(signature=(detectors,shot_offset=0))]
    fn decode_candidates_batch<'py>(
        &mut self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'_, Bit>,
        shot_offset: u64,
    ) -> PyResult<Bound<'py, PyList>> {
        let view = detectors.as_array();
        validate_batch_shot_range(shot_offset, view.nrows())?;
        if view.ncols() != self.rows || view.iter().any(|x| *x > 1) {
            return Err(PyValueError::new_err(
                "detectors must be a binary matrix matching check rows",
            ));
        }
        let out = PyList::empty(py);
        for (i, row) in view.outer_iter().enumerate() {
            let shot = shot_offset + i as u64;
            let result = match self.inner.decode(row, shot) {
                Ok(r) => r,
                Err(e) => return Err(numerical_error(py, e)?),
            };
            out.append(capture(py, result, shot)?)?;
        }
        Ok(out)
    }
}
