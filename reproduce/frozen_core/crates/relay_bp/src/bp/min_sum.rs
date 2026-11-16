// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use super::conditioning::Conditioning;
use crate::bipartite_graph::SparseBipartiteGraph;
use crate::decoder::{Bit, DecodeResult, Decoder, DecoderRunner, SparseBitMatrix};
use itertools::izip;
use log::debug;
use ndarray::{Array1, ArrayView1};
use num_traits::FromPrimitive;
use num_traits::{Bounded, Signed, ToPrimitive};
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use sprs::CsMatView;
use std::fmt::Debug;
use std::sync::Arc;

/// This file has been altered from the original Relay-BP implementation.
/// VERIFIED_MODULE: standalone lookahead SGAM controller and Relay-style random initialization.
/// Lookahead SGAM memory-strength update parameters.
#[derive(Clone, Debug)]
pub struct AdaptiveGammaConfig {
    pub enabled: bool,
    pub pre_iter: usize,
    pub update_interval: usize,
    pub gamma_min: f64,
    pub gamma_max: f64,
    pub initial_gamma_min: f64,
    pub initial_gamma_max: f64,
    pub seed: u64,
    pub kappa0: f64,
    pub confidence_temperature: f64,
    pub beta: f64,
    pub zeta: f64,
    pub target_temperature: f64,
    pub denominator_delta: f64,
}

impl Default for AdaptiveGammaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_iter: 0,
            update_interval: 1,
            gamma_min: -0.296368677642675,
            gamma_max: 1.0723607199103,
            initial_gamma_min: -0.22628432386414646,
            initial_gamma_max: 0.6216020925981884,
            seed: 0,
            kappa0: 0.3889158850651435,
            confidence_temperature: 4.336413650468335,
            beta: 1.0,
            zeta: 0.02,
            target_temperature: 2.7000129617108777,
            denominator_delta: 1e-4,
        }
    }
}

impl AdaptiveGammaConfig {
    pub fn validate(&self) {
        assert!(
            self.enabled || self.pre_iter == 0,
            "SGAM pre-iterations require adaptive gamma"
        );
        assert!(
            self.update_interval > 0,
            "SGAM gamma update interval must be positive"
        );
        if !self.enabled {
            return;
        }
        assert!(
            self.gamma_min.is_finite() && self.gamma_max.is_finite(),
            "adaptive gamma bounds must be finite"
        );
        assert!(
            self.gamma_min <= self.gamma_max,
            "adaptive gamma_min must be <= gamma_max"
        );
        assert!(
            self.initial_gamma_min.is_finite() && self.initial_gamma_max.is_finite(),
            "SGAM initial gamma bounds must be finite"
        );
        assert!(
            self.initial_gamma_min < self.initial_gamma_max,
            "SGAM initial_gamma_min must be < initial_gamma_max"
        );
        assert!(
            self.initial_gamma_min >= self.gamma_min && self.initial_gamma_max <= self.gamma_max,
            "SGAM initial gamma interval must lie within [gamma_min, gamma_max]"
        );
        assert!(
            self.kappa0.is_finite() && self.kappa0 >= 0.0 && self.kappa0 <= 1.0,
            "adaptive kappa0 must be in [0, 1]"
        );
        assert!(
            self.confidence_temperature.is_finite() && self.confidence_temperature > 0.0,
            "adaptive confidence_temperature must be positive"
        );
        assert!(
            self.beta.is_finite() && self.beta >= 0.0 && self.beta <= 1.0,
            "adaptive beta must be in [0, 1]"
        );
        assert!(
            self.zeta.is_finite() && self.zeta >= 0.0,
            "adaptive zeta must be finite and non-negative"
        );
        assert!(
            self.target_temperature.is_finite() && self.target_temperature > 0.0,
            "adaptive target_temperature must be positive"
        );
        assert!(
            self.denominator_delta.is_finite() && self.denominator_delta > 0.0,
            "adaptive denominator_delta must be positive"
        );
    }
}

#[derive(Clone, Debug)]
pub struct MinSumDecoderConfig {
    pub error_priors: Array1<f64>,
    pub max_iter: usize,
    pub alpha: Option<f64>,
    pub gamma0: Option<f64>,
    pub data_scale_value: Option<f64>,
    pub max_data_value: Option<f64>,
    pub int_bits: Option<isize>,
    pub frac_bits: Option<isize>,
    pub adaptive_gamma: AdaptiveGammaConfig,
}

impl Default for MinSumDecoderConfig {
    fn default() -> Self {
        Self {
            error_priors: Default::default(),
            max_iter: 200,
            alpha: None,
            gamma0: None,
            data_scale_value: None,
            max_data_value: None,
            int_bits: None,
            frac_bits: None,
            adaptive_gamma: AdaptiveGammaConfig::default(),
        }
    }
}

impl MinSumDecoderConfig {
    pub fn prior_ratios(&self) -> Array1<f64> {
        // A funky way of making (1-p)/p handle left to right type inference for arithmetic
        (1.0 - &self.error_priors) / &self.error_priors
    }

    pub fn log_prior_ratios(&self) -> Array1<f64> {
        self.prior_ratios().ln()
    }

    pub fn set_max_iter(&mut self, iterations: usize) {
        self.max_iter = iterations;
    }

    pub fn set_fixed(&mut self, int_bits: isize, frac_bits: isize) {
        self.int_bits = Some(int_bits);
        self.frac_bits = Some(frac_bits);
        self.max_data_value = Some((1 << (int_bits - 1)) as f64);
    }
}

/// A fast min-sum implementation of BP implemented internally
/// using a sparse bipartite graph.
#[derive(Clone)]
pub struct MinSumBPDecoder<N: PartialEq + Default + Clone + Copy> {
    check_matrix: Arc<SparseBitMatrix>,
    conditioning: Option<Conditioning>,
    pub config: Arc<MinSumDecoderConfig>,
    log_prior_ratios: Array1<N>,
    quality_log_prior_ratios: Array1<f64>,
    check_to_variable: SparseBipartiteGraph<N>,
    variable_to_check: SparseBipartiteGraph<N>,
    check_to_variable_ready: bool,
    #[cfg(test)]
    check_to_variable_pass_count: usize,
    #[cfg(test)]
    adaptive_gamma_update_count: usize,
    // A cache of check to variable data mappings.
    check_to_variable_nnz_map: Vec<usize>,
    // A cache of variable to check data mappings.
    variable_to_check_nnz_map: Vec<usize>,
    posterior_ratios: Array1<N>,
    memory_strengths: Array1<N>,
    adaptive_gamma_rng: rand::rngs::StdRng,
    adaptive_gamma_uniform: Uniform<f64>,
    adaptive_gamma_active: bool,
    decoding: Array1<Bit>,
    max_data_value: Option<N>,
    data_scale_value: Option<N>,
    pub current_iteration: usize,
}

impl<N> MinSumBPDecoder<N>
where
    N: PartialEq
        + Debug
        + Default
        + Clone
        + Copy
        + Signed
        + Bounded
        + FromPrimitive
        + ToPrimitive
        + std::cmp::PartialOrd
        + std::ops::Add
        + std::ops::AddAssign
        + std::ops::DivAssign
        + std::ops::Mul<N>
        + std::ops::MulAssign
        + Send
        + Sync
        + std::fmt::Display
        + 'static,
{
    pub fn new(
        check_matrix: Arc<SparseBitMatrix>,
        config: Arc<MinSumDecoderConfig>,
    ) -> MinSumBPDecoder<N> {
        Self::new_with_message_bound(check_matrix, config, None)
    }

    /// Fixed-point dispatch supplies its exact representable bound without a
    /// round trip through f64. The user may request a smaller message bound.
    pub(crate) fn new_with_message_bound(
        check_matrix: Arc<SparseBitMatrix>,
        config: Arc<MinSumDecoderConfig>,
        format_bound: Option<N>,
    ) -> MinSumBPDecoder<N> {
        config.adaptive_gamma.validate();
        if config.adaptive_gamma.enabled {
            config
                .adaptive_gamma
                .pre_iter
                .checked_add(config.max_iter)
                .expect("SGAM total iteration budget overflow");
        }
        if let Some(alpha) = config.alpha {
            assert!(
                alpha.is_finite() && alpha != 0.0,
                "alpha must be finite and non-zero; annealed alpha was removed"
            );
        }
        assert!(
            !(config.adaptive_gamma.enabled && config.gamma0.is_some()),
            "SGAM and fixed-memory gamma0 are mutually exclusive"
        );
        assert_eq!(
            check_matrix.cols(),
            config.error_priors.len(),
            "error_priors length must match the number of variables"
        );

        let conditioning = Conditioning::new(&check_matrix);
        let message_matrix = match &conditioning {
            Some(plan) => Arc::new(plan.message_matrix(&check_matrix)),
            None => check_matrix.clone(),
        };
        let check_to_variable = MinSumBPDecoder::build_check_to_variable(message_matrix.clone());
        let variable_to_check = MinSumBPDecoder::build_variable_to_check(message_matrix);
        let (check_to_variable_nnz_map, variable_to_check_nnz_map) =
            MinSumBPDecoder::build_nnz_maps(check_to_variable.view(), variable_to_check.view());

        let requested_bound = config.max_data_value.and_then(N::from_f64);
        let max_data_value = match (requested_bound, format_bound) {
            (Some(requested), Some(format)) => Some(if requested < format {
                requested
            } else {
                format
            }),
            (requested, format) => requested.or(format),
        };

        let data_scale_value = match config.data_scale_value {
            Some(val) => N::from_f64(val),
            None => None,
        };

        let quality_log_prior_ratios = config.log_prior_ratios();
        let log_prior_ratios = quality_log_prior_ratios.clone().mapv_into_any(|val| {
            let updated_val = match val {
                f64::INFINITY => N::max_value(),
                _ => {
                    // Apply optional data scaling
                    let prior = match config.data_scale_value {
                        Some(scale_value) => scale_value * val,
                        None => val,
                    };
                    N::from_f64(prior).unwrap()
                }
            };

            // Bound prior values if necessary
            match max_data_value {
                Some(max_val) => Self::bound_value_magnitude(updated_val, max_val),
                None => updated_val,
            }
        });

        let memory_strengths = Array1::from_elem(check_matrix.cols(), N::zero());
        let adaptive_gamma_rng = rand::rngs::StdRng::seed_from_u64(config.adaptive_gamma.seed);
        let adaptive_gamma_uniform = if config.adaptive_gamma.enabled {
            Uniform::new(
                config.adaptive_gamma.initial_gamma_min,
                config.adaptive_gamma.initial_gamma_max,
            )
        } else {
            Uniform::new(0.0, 1.0)
        };
        let posterior_ratios = if config.gamma0.is_some() || config.adaptive_gamma.enabled {
            log_prior_ratios.clone()
        } else {
            Array1::zeros(check_matrix.cols())
        };

        let decoding = Array1::zeros(check_matrix.cols());
        let adaptive_gamma_active =
            config.adaptive_gamma.enabled && config.adaptive_gamma.pre_iter == 0;

        MinSumBPDecoder::<N> {
            check_matrix,
            conditioning,
            config,
            log_prior_ratios,
            quality_log_prior_ratios,
            check_to_variable,
            variable_to_check,
            check_to_variable_ready: false,
            #[cfg(test)]
            check_to_variable_pass_count: 0,
            #[cfg(test)]
            adaptive_gamma_update_count: 0,
            check_to_variable_nnz_map,
            variable_to_check_nnz_map,
            posterior_ratios,
            memory_strengths,
            adaptive_gamma_rng,
            adaptive_gamma_uniform,
            adaptive_gamma_active,
            decoding,
            max_data_value,
            data_scale_value,
            current_iteration: 0,
        }
    }

    pub fn set_log_prior_ratio(&mut self, mut log_prior_ratios: Array1<N>) {
        assert_eq!(
            log_prior_ratios.len(),
            self.check_matrix.cols(),
            "prior length must match variables"
        );
        let quality = log_prior_ratios.mapv(|value| value.to_f64().unwrap());
        assert!(
            quality.iter().all(|v| v.is_finite()),
            "updated log priors must be finite"
        );
        if let Some(scale_val) = self.data_scale_value {
            log_prior_ratios.iter_mut().for_each(|v| *v *= scale_val);
        }
        if let Some(max_val) = self.max_data_value {
            log_prior_ratios.mapv_inplace(|v| Self::bound_value_magnitude(v, max_val));
        }
        self.log_prior_ratios = log_prior_ratios;
        self.quality_log_prior_ratios = quality;
    }

    pub fn set_log_prior_ratio_f64(&mut self, log_prior_ratios: Array1<f64>) {
        assert_eq!(
            log_prior_ratios.len(),
            self.check_matrix.cols(),
            "prior length must match variables"
        );
        assert!(
            log_prior_ratios.iter().all(|v| v.is_finite()),
            "updated log priors must be finite"
        );
        let internal = log_prior_ratios.mapv(|v| self.internal_from_external(v));
        self.log_prior_ratios = internal;
        self.quality_log_prior_ratios = log_prior_ratios;
    }

    pub fn set_posterior_ratios_to_priors(&mut self) {
        self.posterior_ratios = self.log_prior_ratios.clone();
    }

    /// Set external memory strengths from f64. Applies scaling if needed.
    pub fn set_memory_strengths_f64(&mut self, memory_strengths: Array1<f64>) {
        self.memory_strengths = match self.config.data_scale_value {
            Some(scale_val) => {
                memory_strengths.mapv_into_any(|v| N::from_f64(scale_val * v).unwrap())
            }
            None => memory_strengths.mapv_into_any(|v| N::from_f64(v).unwrap()),
        };
    }

    /// Set external memory strengths from N. Applies scaling if needed.
    pub fn set_memory_strengths(&mut self, mut memory_strengths: Array1<N>) {
        self.memory_strengths = match self.data_scale_value {
            Some(scale_val) => {
                memory_strengths.iter_mut().for_each(|v| *v *= scale_val);
                memory_strengths
            }
            None => memory_strengths,
        };
    }

    #[cfg(test)]
    pub(crate) fn memory_strengths(&self) -> &Array1<N> {
        &self.memory_strengths
    }

    #[cfg(test)]
    pub(crate) fn experiment_adaptive_gamma_update_count(&self) -> usize {
        self.adaptive_gamma_update_count
    }

    #[cfg(test)]
    pub(crate) fn set_experiment_test_state(
        &mut self,
        posterior_ratios: Array1<N>,
        decoding: Array1<Bit>,
    ) {
        self.posterior_ratios = posterior_ratios;
        self.decoding = decoding;
    }

    #[cfg(test)]
    pub(crate) fn experiment_check_field_f64(&self, variable: usize) -> f64 {
        self.check_to_variable
            .outer_view(variable)
            .expect("experiment test variable must exist")
            .iter()
            .map(|(_, message)| self.external_from_internal(*message))
            .sum()
    }

    // Construct a new check message graph
    fn build_check_to_variable(check_matrix: Arc<SparseBitMatrix>) -> SparseBipartiteGraph<N> {
        let check_matrix_csc = check_matrix.to_csc();

        let default_messages: Vec<_> = vec![N::default(); check_matrix_csc.nnz()];

        SparseBipartiteGraph::new_csc(
            check_matrix_csc.shape(),
            check_matrix_csc.indptr().raw_storage().to_vec(),
            check_matrix_csc.indices().to_vec(),
            default_messages,
        )
    }

    // Construct a new variable message graph
    fn build_variable_to_check(check_matrix: Arc<SparseBitMatrix>) -> SparseBipartiteGraph<N> {
        let check_matrix_csr = check_matrix.to_csr();

        let default_messages: Vec<_> = vec![N::default(); check_matrix_csr.nnz()];

        SparseBipartiteGraph::new(
            check_matrix_csr.shape(),
            check_matrix_csr.indptr().raw_storage().to_vec(),
            check_matrix_csr.indices().to_vec(),
            default_messages,
        )
    }

    fn build_nnz_maps(
        check_to_variable: CsMatView<N>,
        variable_to_check: CsMatView<N>,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut check_to_variable_nnz_map: Vec<usize> = Vec::with_capacity(check_to_variable.nnz());
        for (_, (row, col)) in check_to_variable.view().iter() {
            check_to_variable_nnz_map.push(variable_to_check.nnz_index(row, col).unwrap().0);
        }
        let mut variable_to_check_nnz_map: Vec<usize> = Vec::with_capacity(variable_to_check.nnz());
        for (_, (row, col)) in variable_to_check.view().iter() {
            variable_to_check_nnz_map.push(check_to_variable.nnz_index(row, col).unwrap().0);
        }
        (check_to_variable_nnz_map, variable_to_check_nnz_map)
    }

    /// Initialize variable message state to the prior
    pub fn initialize_variable_to_check(&mut self) {
        for mut row_vec in self.variable_to_check.outer_iterator_mut() {
            row_vec
                .iter_mut()
                .for_each(|(col_ind, val)| *val = self.log_prior_ratios[col_ind]);
        }
    }

    pub fn initialize_check_to_variable(&mut self) {
        for mut col_vec in self.check_to_variable.outer_iterator_mut() {
            col_vec
                .iter_mut()
                .for_each(|(_row_ind, val)| *val = N::zero());
        }
        self.check_to_variable_ready = false;
    }

    pub fn initialize_memory_strengths(&mut self) {
        // Initialize Mem-BP and posteriors
        if self.adaptive_gamma_active {
            for variable in 0..self.memory_strengths.len() {
                let gamma = self
                    .adaptive_gamma_uniform
                    .sample(&mut self.adaptive_gamma_rng);
                self.memory_strengths[variable] = self.internal_from_external(gamma);
            }
            return;
        }

        let ewa_factor_float = self.config.gamma0.unwrap_or(0.);
        let ewa_factor = N::from_f64(match self.config.data_scale_value {
            Some(scale_value) => scale_value * ewa_factor_float,
            None => ewa_factor_float,
        })
        .unwrap();
        self.memory_strengths.fill(ewa_factor);
    }

    pub fn initialize_decoder(&mut self) {
        self.current_iteration = 0;
        #[cfg(test)]
        {
            self.adaptive_gamma_update_count = 0;
        }
        self.adaptive_gamma_active =
            self.config.adaptive_gamma.enabled && self.config.adaptive_gamma.pre_iter == 0;
        self.initialize_memory_strengths();
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
        self.reset_shot_decision();
    }

    fn reset_shot_decision(&mut self) {
        self.set_posterior_ratios_to_priors();
        if let Some(plan) = &mut self.conditioning {
            plan.ready = false;
        }
        self.compute_hard_decision();
    }

    fn prepare_conditioning(&mut self, detectors: ArrayView1<Bit>) {
        if let Some(plan) = &mut self.conditioning {
            if !plan.ready {
                plan.prepare(&self.check_matrix, detectors);
            }
        }
    }

    /// Exact, original-coordinate constraints for the currently prepared shot.
    /// Free variables have an arbitrary zero value and must be identified by mask.
    pub(crate) fn exact_conditioning_metadata(&self) -> (Vec<bool>, Vec<Bit>) {
        match &self.conditioning {
            Some(plan) => {
                assert!(plan.ready, "conditioning metadata requires a prepared shot");
                (plan.fixed.clone(), plan.values.to_vec())
            }
            None => (
                vec![false; self.check_matrix.cols()],
                vec![0; self.check_matrix.cols()],
            ),
        }
    }

    fn initialize_sgam_phase(&mut self) {
        assert!(
            self.config.adaptive_gamma.enabled && !self.adaptive_gamma_active,
            "SGAM phase transition requires an inactive adaptive-gamma decoder"
        );
        self.current_iteration = 0;
        self.adaptive_gamma_active = true;
        self.initialize_memory_strengths();
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
    }

    /// Initialize the sole memory-free BP stage for a new shot.
    ///
    /// This interface keeps the maintained decoder state machine unchanged while
    /// allowing the controlled SGAM comparison to spell out each historical
    /// stage transition explicitly.
    pub(crate) fn initialize_experiment_bp_stage(&mut self) {
        assert!(
            self.config.adaptive_gamma.enabled,
            "SGAM experiment stages require adaptive gamma parameters"
        );
        self.current_iteration = 0;
        self.adaptive_gamma_active = false;
        self.memory_strengths.fill(N::zero());
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
        self.reset_shot_decision();
    }

    /// Experiment-only SGAM stage transition with deterministic period-4 memory.
    pub(crate) fn initialize_experiment_periodic_sgam_stage(
        &mut self,
        gamma_init: f64,
        perturbation_delta: f64,
        period: usize,
        reset_posterior: bool,
    ) {
        assert!(
            self.config.adaptive_gamma.enabled,
            "SGAM experiment stages require adaptive gamma parameters"
        );
        assert!(
            period > 1 && period.is_multiple_of(2),
            "period must be positive and even"
        );
        assert!(
            gamma_init.is_finite() && perturbation_delta.is_finite(),
            "periodic SGAM initialization parameters must be finite"
        );
        let half_period = period / 2;
        self.current_iteration = 0;
        self.adaptive_gamma_active = true;
        for variable in 0..self.memory_strengths.len() {
            let sign = if variable % period < half_period {
                1.0
            } else {
                -1.0
            };
            let gamma = (gamma_init + sign * perturbation_delta).clamp(
                self.config.adaptive_gamma.gamma_min,
                self.config.adaptive_gamma.gamma_max,
            );
            self.memory_strengths[variable] = self.internal_from_external(gamma);
        }
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
        if reset_posterior {
            self.reset_shot_decision();
        }
    }

    /// SGAM stage transition with shot-indexed Relay random memory.
    pub(crate) fn initialize_experiment_random_sgam_stage(&mut self, reset_posterior: bool) {
        assert!(
            self.config.adaptive_gamma.enabled,
            "SGAM experiment stages require adaptive gamma parameters"
        );
        self.current_iteration = 0;
        self.adaptive_gamma_active = true;
        self.initialize_memory_strengths();
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
        if reset_posterior {
            self.reset_shot_decision();
        }
    }

    /// Start an explicitly configured experiment stage without consuming gamma RNG.
    /// The caller supplies the shot/leg-indexed field and owns parameter sampling.
    pub(crate) fn initialize_experiment_configured_stage(
        &mut self,
        config: AdaptiveGammaConfig,
        gammas: Array1<f64>,
        reset_posterior: bool,
    ) {
        config.validate();
        assert!(
            config.enabled && config.pre_iter == 0,
            "configured experiment stage requires enabled controller without nested prepass"
        );
        assert_eq!(
            gammas.len(),
            self.check_matrix.cols(),
            "gamma field dimension mismatch"
        );
        assert!(
            gammas.iter().all(|x| x.is_finite()),
            "gamma field must be finite"
        );
        self.adaptive_gamma_uniform =
            Uniform::new(config.initial_gamma_min, config.initial_gamma_max);
        Arc::make_mut(&mut self.config).adaptive_gamma = config;
        self.current_iteration = 0;
        self.adaptive_gamma_active = true;
        self.set_memory_strengths_f64(gammas);
        self.initialize_check_to_variable();
        self.initialize_variable_to_check();
        if reset_posterior {
            self.reset_shot_decision();
        }
    }

    /// Snapshot external memory strengths for an experiment-only controller.
    pub(crate) fn experiment_memory_strengths_f64(&self) -> Array1<f64> {
        self.memory_strengths
            .mapv(|gamma| self.external_from_internal(gamma))
    }

    /// Snapshot the exact internal posterior for an experiment-only controller.
    pub(crate) fn experiment_posterior_ratios(&self) -> Array1<N> {
        self.posterior_ratios.clone()
    }

    /// Restore an exact internal posterior without changing messages or RNG state.
    pub(crate) fn restore_experiment_posterior_ratios(&mut self, posterior_ratios: ArrayView1<N>) {
        assert_eq!(
            posterior_ratios.len(),
            self.posterior_ratios.len(),
            "SGAM posterior snapshot length must match the number of variables"
        );
        self.posterior_ratios.assign(&posterior_ratios);
    }

    /// Reset free posterior values to the prior, or reflect them about it.
    /// Exact conditioned variables and all message/RNG state are untouched.
    pub(crate) fn transform_experiment_failed_posterior(&mut self, reflect: bool) {
        let mut transformed = self.posterior_ratios.clone();
        for (variable, value) in transformed.iter_mut().enumerate() {
            if self
                .conditioning
                .as_ref()
                .is_some_and(|plan| plan.fixed[variable])
            {
                continue;
            }
            let prior = self.external_from_internal(self.log_prior_ratios[variable]);
            let posterior = self.external_from_internal(self.posterior_ratios[variable]);
            assert!(
                prior.is_finite() && posterior.is_finite(),
                "failed-leg posterior action requires finite free-variable state"
            );
            *value = if reflect {
                let reflected = prior.mul_add(2.0, -posterior);
                assert!(
                    reflected.is_finite(),
                    "failed-leg posterior reflection must remain finite"
                );
                self.internal_from_external(reflected)
            } else {
                self.log_prior_ratios[variable]
            };
            assert!(
                self.external_from_internal(*value).is_finite(),
                "failed-leg posterior action must remain representable and finite"
            );
        }
        self.posterior_ratios = transformed;
    }

    /// Project the completed standard SGAM state update into an anchor neighborhood.
    pub(crate) fn project_experiment_memory_strengths_around(
        &mut self,
        anchors: ArrayView1<f64>,
        radius: f64,
    ) {
        assert_eq!(
            anchors.len(),
            self.memory_strengths.len(),
            "SGAM anchor length must match the number of variables"
        );
        assert!(
            radius.is_finite() && radius >= 0.0,
            "SGAM anchor radius must be finite and non-negative"
        );
        let gamma_min = self.config.adaptive_gamma.gamma_min;
        let gamma_max = self.config.adaptive_gamma.gamma_max;
        for variable in 0..self.memory_strengths.len() {
            let anchor = anchors[variable];
            assert!(anchor.is_finite(), "SGAM gamma anchors must be finite");
            let lower = (anchor - radius).max(gamma_min);
            let upper = (anchor + radius).min(gamma_max);
            let gamma = self
                .external_from_internal(self.memory_strengths[variable])
                .clamp(lower, upper);
            self.memory_strengths[variable] = self.internal_from_external(gamma);
        }
    }

    // Match Relay's shot-indexed RNG stream exactly: shot zero preserves the
    // legacy seed and every other shot receives a bijectively mixed key.
    fn shot_rng_key(mut global_shot_id: u64) -> u64 {
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xff51_afd7_ed55_8ccd);
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        global_shot_id ^ (global_shot_id >> 33)
    }

    fn reseed_for_shot(&mut self, global_shot_id: u64) {
        let shot_key = Self::shot_rng_key(global_shot_id);
        self.adaptive_gamma_rng =
            rand::rngs::StdRng::seed_from_u64(self.config.adaptive_gamma.seed ^ shot_key);
    }

    fn alpha(&self) -> N {
        let mut alpha = self.config.alpha.unwrap_or(1.0);

        // Handle case of alpha < 0 defaulting to 1.
        // This aligns with integer case of ldpc-simulation
        if alpha < 0. {
            alpha = 1.
        }
        // Scale if needed
        alpha = match self.config.data_scale_value {
            Some(scale_val) => scale_val * alpha,
            None => alpha,
        };

        N::from_f64(alpha).unwrap()
    }

    fn memory_active(&self) -> bool {
        self.config.gamma0.is_some() || self.adaptive_gamma_active
    }

    fn external_from_internal(&self, value: N) -> f64 {
        let value = N::to_f64(&value).unwrap();
        match self.config.data_scale_value {
            Some(scale_val) => value / scale_val,
            None => value,
        }
    }

    fn internal_from_external(&self, value: f64) -> N {
        let scaled_value = match self.config.data_scale_value {
            Some(scale_val) => scale_val * value,
            None => value,
        };
        let converted = N::from_f64(scaled_value).unwrap();
        match self.max_data_value {
            Some(max_val) => Self::bound_value_magnitude(converted, max_val),
            None => converted,
        }
    }

    // VERIFIED_MODULE: closed-form residual-local lookahead SGAM update.
    fn update_adaptive_gamma_with_prepared_field(
        &mut self,
        detectors: ArrayView1<Bit>,
        decoded_detectors: ArrayView1<Bit>,
    ) {
        if !self.adaptive_gamma_active {
            return;
        }
        assert!(
            self.check_to_variable_ready,
            "SGAM update requires the prepared next-iteration check field"
        );
        #[cfg(test)]
        {
            self.adaptive_gamma_update_count += 1;
        }

        let config = self.config.adaptive_gamma.clone();
        let residual: Array1<Bit> =
            Array1::from_iter(izip!(detectors, decoded_detectors).map(|(a, b)| (a + b) % 2));
        let mut next_memory_strengths = self.memory_strengths.clone();

        for (variable, checks) in self.check_to_variable.outer_iterator().enumerate() {
            if self
                .conditioning
                .as_ref()
                .is_some_and(|plan| plan.fixed[variable])
            {
                continue;
            }
            let prior = self.external_from_internal(self.log_prior_ratios[variable]);
            let posterior = self.external_from_internal(self.posterior_ratios[variable]);
            let current_gamma = self.external_from_internal(self.memory_strengths[variable]);

            assert!(
                prior.is_finite() && posterior.is_finite() && current_gamma.is_finite(),
                "SGAM state must remain finite"
            );

            let mut check_field = 0.0;
            let mut unsatisfied = 0usize;
            for (check, message) in checks.iter() {
                check_field += self.external_from_internal(*message);
                unsatisfied += residual[check] as usize;
            }
            assert!(
                check_field.is_finite(),
                "SGAM lookahead field must be finite"
            );

            let confidence_gate = (posterior.abs() / config.confidence_temperature).tanh();
            let degree = checks.nnz();
            let residual_density = if degree == 0 {
                0.0
            } else {
                unsatisfied as f64 / degree as f64
            };
            let residual_gate = (1.0 - config.beta) + config.beta * residual_density;
            let kappa = (config.kappa0 * confidence_gate * residual_gate).clamp(0.0, 1.0);
            if kappa == 0.0 {
                continue;
            }

            let denominator = posterior - prior;
            let target_marginal = -config.zeta * (posterior / config.target_temperature).tanh();
            let target_gamma = if denominator.abs() < config.denominator_delta {
                current_gamma
            } else {
                (target_marginal - prior - check_field) / denominator
            };
            assert!(target_gamma.is_finite(), "SGAM target gamma must be finite");
            let clipped_target = target_gamma.clamp(config.gamma_min, config.gamma_max);
            let updated_gamma = ((1.0 - kappa) * current_gamma + kappa * clipped_target)
                .clamp(config.gamma_min, config.gamma_max);
            next_memory_strengths[variable] = self.internal_from_external(updated_gamma);
        }

        self.memory_strengths = next_memory_strengths;
    }

    pub(crate) fn update_adaptive_gamma_current_field(
        &mut self,
        detectors: ArrayView1<Bit>,
        decoded_detectors: ArrayView1<Bit>,
    ) {
        assert!(
            !self.check_to_variable_ready,
            "legacy SGAM update must use the current, not cached lookahead, check field"
        );
        self.check_to_variable_ready = true;
        self.update_adaptive_gamma_with_prepared_field(detectors, decoded_detectors);
        self.check_to_variable_ready = false;
    }

    pub(crate) fn update_adaptive_gamma_lookahead_field(
        &mut self,
        detectors: ArrayView1<Bit>,
        decoded_detectors: ArrayView1<Bit>,
    ) {
        self.update_adaptive_gamma_with_prepared_field(detectors, decoded_detectors);
    }

    /// Compute check to bit message iteration
    fn compute_check_to_variable(
        &mut self,
        detectors: ArrayView1<Bit>,
    ) -> &mut SparseBipartiteGraph<N> {
        #[cfg(test)]
        {
            self.check_to_variable_pass_count += 1;
        }
        let alpha = self.alpha();
        let detectors = match &self.conditioning {
            Some(plan) => plan.syndrome.view(),
            None => detectors.view(),
        };

        for (var_check_row_ind, var_check_row_vec) in
            self.variable_to_check.outer_iterator().enumerate()
        {
            let row_sign = if detectors[var_check_row_ind] == 1 {
                N::one().neg()
            } else {
                N::one()
            };
            let mut accumulated_sign = row_sign.is_negative();
            let mut min_ind: usize = 0;
            // True min message
            let mut min_message = N::max_value();
            // Next lowest min message to be used for self-exlusive min value
            let mut second_min_message = N::max_value();

            for (var_check_col_ind, var_check_col_val) in var_check_row_vec.iter() {
                accumulated_sign ^= var_check_col_val.is_negative();
                let abs_msg = var_check_col_val.abs();
                if abs_msg <= min_message {
                    second_min_message = min_message;
                    min_message = abs_msg;
                    min_ind = var_check_col_ind;
                } else if abs_msg <= second_min_message {
                    second_min_message = abs_msg
                }
            }

            debug!("Variable messages for row {var_check_row_ind:?}: {var_check_row_vec:?}");

            // Iterate over the row's storage indices
            let data_range = self
                .variable_to_check
                .indptr()
                .outer_inds(var_check_row_ind);

            for (ind, var_check_col_ind, var_check_col_val) in izip!(
                data_range.clone(),
                &self.variable_to_check.indices()[data_range.clone()],
                &self.variable_to_check.data()[data_range.clone()]
            ) {
                // Extract the sign from the accumulated sign.
                let check_to_variable_sign = accumulated_sign ^ var_check_col_val.is_negative();
                let check_to_variable_min: N = if *var_check_col_ind != min_ind {
                    min_message
                } else {
                    second_min_message
                };
                // Copy the sign to the variable. check_to_variable_min is guranteed to be positive.
                let mut check_to_variable = alpha * check_to_variable_min;
                if check_to_variable_sign {
                    check_to_variable = check_to_variable.neg();
                }

                // We directly manipulate the indicies of the check_to_variable_matrix using
                // the cached value map to avoid the need for a logarithmic insert
                self.check_to_variable.data_mut()[self.variable_to_check_nnz_map[ind]] =
                    check_to_variable;
            }
        }

        if let Some(scale_val) = self.data_scale_value {
            self.check_to_variable /= scale_val
        }

        &mut self.check_to_variable
    }

    fn compute_variable_prior(&self, variable: usize) -> N {
        // Apply membp
        if self.memory_active() {
            if self.log_prior_ratios[variable] == N::max_value() {
                return self.log_prior_ratios[variable];
            }
            let scaled_one = self.data_scale_value.unwrap_or(N::one());
            // First divide through denominator before numerator to avoid overflow
            let prior_component = (self.log_prior_ratios[variable] / scaled_one)
                * (scaled_one - self.memory_strengths[variable]);
            let posterior_component =
                (self.posterior_ratios[variable] / scaled_one) * self.memory_strengths[variable];
            return prior_component + posterior_component;
        }
        self.log_prior_ratios[variable]
    }

    /// Compute bit to check message iteration
    fn compute_variable_to_check(&mut self) -> &mut SparseBipartiteGraph<N> {
        for (check_var_col_ind, check_var_col_vec) in
            self.check_to_variable.outer_iterator().enumerate()
        {
            if self
                .conditioning
                .as_ref()
                .is_some_and(|plan| plan.fixed[check_var_col_ind])
            {
                // Fixed variables are represented symbolically, never by huge messages.
                self.posterior_ratios[check_var_col_ind] = N::zero();
                continue;
            }
            // Accumulate messages
            let mut check_to_var_row_sum = self.compute_variable_prior(check_var_col_ind);

            debug!("Check messages for col {check_var_col_ind:?}: {check_var_col_vec:?}");

            let data_range = self
                .check_to_variable
                .indptr()
                .outer_inds(check_var_col_ind);

            // Perform iteration in the forward direction to accumulate left to right
            for (ind, check_var_row_val) in izip!(
                data_range.clone(),
                &self.check_to_variable.data()[data_range.clone()]
            ) {
                self.variable_to_check.data_mut()[self.check_to_variable_nnz_map[ind]] =
                    check_to_var_row_sum;
                check_to_var_row_sum += *check_var_row_val;
            }

            self.posterior_ratios[check_var_col_ind] = check_to_var_row_sum;

            // Now perform iteration in the reverse direction to accumulate right to left
            check_to_var_row_sum = N::zero();
            // Remove each messages contribution
            for (ind, check_var_row_val) in izip!(
                data_range.clone(),
                &self.check_to_variable.data()[data_range.clone()]
            )
            .rev()
            {
                let map_ind = self.check_to_variable_nnz_map[ind];
                self.variable_to_check.data_mut()[map_ind] += check_to_var_row_sum;
                check_to_var_row_sum += *check_var_row_val;

                // We directly manipulate the indicies of the variable_to_check matrix using
                // the cached value map to avoid the need for a logarithmic insert
                debug!(
                    "location ({:?}, {:?}), variable_to_check: {:.32}",
                    self.check_to_variable.indices()[ind],
                    check_var_col_ind,
                    self.variable_to_check.data_mut()[self.check_to_variable_nnz_map[ind]]
                );
            }
        }

        self.bound_magnitudes();

        &mut self.variable_to_check
    }

    pub fn run_iteration(&mut self, detectors: ArrayView1<Bit>) {
        self.prepare_conditioning(detectors);
        debug!("Iteration {:?} start", self.current_iteration);
        if self.check_to_variable_ready {
            self.check_to_variable_ready = false;
        } else {
            self.compute_check_to_variable(detectors);
        }
        // Now compute variable to check messages
        self.compute_variable_to_check();

        self.compute_hard_decision();
        debug!("Iteration {:?} end", self.current_iteration);
    }

    // VERIFIED_MODULE: exact next-check-field reuse with one check pass per iteration.
    pub(crate) fn prepare_adaptive_gamma_lookahead(&mut self, detectors: ArrayView1<Bit>) {
        if !self.adaptive_gamma_active {
            return;
        }
        assert!(
            !self.check_to_variable_ready,
            "adaptive gamma lookahead check field is already prepared"
        );
        self.compute_check_to_variable(detectors);
        self.check_to_variable_ready = true;
    }

    pub(crate) fn build_result(
        &mut self,
        detectors: ArrayView1<Bit>,
        max_iter: usize,
    ) -> DecodeResult {
        self.prepare_conditioning(detectors);
        self.compute_hard_decision();
        let decoded_detectors = self.compute_decoded_detectors();
        let success = self.check_convergence(detectors, decoded_detectors.view());
        let mut posterior_ratios = self
            .posterior_ratios
            .mapv(|val| self.external_from_internal(val));
        if let Some(plan) = &self.conditioning {
            for (variable, &fixed) in plan.fixed.iter().enumerate() {
                if fixed {
                    // Exact parity conditioning gives a delta distribution. These
                    // infinities are output metadata and never enter BP arithmetic.
                    posterior_ratios[variable] = if plan.values[variable] == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    };
                }
            }
        }
        DecodeResult {
            decoding: self.decoding.clone(),
            decoded_detectors,
            posterior_ratios,
            success,
            decoding_quality: if success {
                self.get_decoding_quality(self.decoding.clone().view())
            } else {
                f64::MAX
            },
            candidate_count: usize::from(success),
            iterations: self.current_iteration,
            max_iter,
        }
    }
    fn bound_magnitudes(&mut self) {
        // Bound magnitudes
        if let Some(max_val) = self.max_data_value {
            self.variable_to_check
                .data_mut()
                .iter_mut()
                .for_each(|v| *v = Self::bound_value_magnitude(*v, max_val));
            self.posterior_ratios
                .iter_mut()
                .for_each(|v| *v = Self::bound_value_magnitude(*v, max_val));
        }
    }

    fn bound_value_magnitude(value: N, max_val: N) -> N
    where
        N: std::ops::Add,
    {
        if value < max_val.neg() {
            max_val.neg()
        } else if value > max_val {
            max_val
        } else {
            value
        }
    }

    fn compute_hard_decision(&mut self) {
        for (idx, posterior) in self.posterior_ratios.iter().enumerate() {
            self.decoding[idx] = Bit::from((*posterior) <= N::zero());
        }
        if let Some(plan) = &self.conditioning {
            if plan.ready {
                for (variable, &fixed) in plan.fixed.iter().enumerate() {
                    if fixed {
                        self.decoding[variable] = plan.values[variable];
                    }
                }
            }
        }
        debug!("Posteriors: {:?}", self.posterior_ratios);
        debug!("Hard decision: {:?}", self.decoding);
    }

    pub fn compute_decoded_detectors(&self) -> Array1<Bit> {
        self.get_detectors(self.decoding.view())
    }

    // Check the convergence of the problem instance
    pub fn check_convergence(
        &self,
        detectors: ArrayView1<Bit>,
        decoded_detectors: ArrayView1<Bit>,
    ) -> bool {
        detectors == decoded_detectors
    }
}

impl<N> Decoder for MinSumBPDecoder<N>
where
    N: PartialEq
        + Debug
        + Default
        + Clone
        + Copy
        + FromPrimitive
        + ToPrimitive
        + Signed
        + Bounded
        + std::cmp::PartialOrd
        + std::ops::Add
        + std::ops::AddAssign
        + std::ops::Mul<N>
        + std::ops::MulAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + std::fmt::Display
        + 'static,
{
    fn prepare_for_shot(&mut self, global_shot_id: u64) {
        if self.config.adaptive_gamma.enabled {
            self.reseed_for_shot(global_shot_id);
        }
    }

    fn check_matrix(&self) -> Arc<SparseBitMatrix> {
        self.check_matrix.clone()
    }

    fn log_prior_ratios(&mut self) -> Array1<f64> {
        self.quality_log_prior_ratios.clone()
    }

    fn decode_detailed(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult {
        // Initialize probability ratios
        self.initialize_decoder();
        let sgam_pre_iter = self.config.adaptive_gamma.pre_iter;
        let gamma_update_interval = self.config.adaptive_gamma.update_interval;
        let mut prepass_iterations = 0usize;
        let total_max_iter = if self.config.adaptive_gamma.enabled {
            sgam_pre_iter
                .checked_add(self.config.max_iter)
                .expect("SGAM total iteration budget overflow")
        } else {
            self.config.max_iter
        };

        if self.config.adaptive_gamma.enabled && sgam_pre_iter > 0 {
            for _ in 0..sgam_pre_iter {
                self.run_iteration(detectors);
                self.current_iteration += 1;
                prepass_iterations += 1;
                let decoded_detectors = self.compute_decoded_detectors();
                let success = self.check_convergence(detectors, decoded_detectors.view());
                if success {
                    debug!(
                        "Succeeded during SGAM BP pre-pass on iteration {:?}",
                        self.current_iteration
                    );
                    return self.build_result(detectors, total_max_iter);
                }
            }
            self.initialize_sgam_phase();
        }

        for iteration in 0..self.config.max_iter {
            self.run_iteration(detectors);
            self.current_iteration += 1;
            let decoded_detectors = self.compute_decoded_detectors();
            let success = self.check_convergence(detectors, decoded_detectors.view());
            let completed_sgam_iterations = iteration + 1;
            let has_next_iteration = completed_sgam_iterations < self.config.max_iter;
            let gamma_update_boundary =
                completed_sgam_iterations.is_multiple_of(gamma_update_interval);
            if !success && has_next_iteration && gamma_update_boundary {
                self.prepare_adaptive_gamma_lookahead(detectors);
                self.update_adaptive_gamma_lookahead_field(detectors, decoded_detectors.view());
            }

            // If we have converged may now exit
            if success {
                debug!("Succeeded on iteration {:?}", self.current_iteration);
                break;
            }
        }

        let mut result = self.build_result(detectors, total_max_iter);
        result.iterations += prepass_iterations;
        result
    }
}

impl<N> DecoderRunner for MinSumBPDecoder<N> where
    N: PartialEq
        + Debug
        + Default
        + Clone
        + Copy
        + FromPrimitive
        + ToPrimitive
        + Signed
        + Bounded
        + std::cmp::PartialOrd
        + std::ops::Add
        + std::ops::AddAssign
        + std::ops::Mul<N>
        + std::ops::MulAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + std::fmt::Display
        + 'static
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bipartite_graph::BipartiteGraph;
    use crate::dem::DetectorErrorModel;
    use crate::utilities::test::get_test_data_path;
    use env_logger;
    use ndarray::prelude::*;
    use ndarray::Array2;
    use ndarray_npy::read_npy;

    fn init() {
        let _ = env_logger::builder().is_test(true).try_init();
    }

    fn sparse_matrix(matrix: Array2<Bit>) -> Arc<SparseBitMatrix> {
        Arc::new(SparseBipartiteGraph::from_dense(matrix))
    }

    #[test]
    fn failed_posterior_actions_transform_only_free_state_about_physical_prior() {
        let mut decoder = MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1, 0, 0], [0, 1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2, 0.3],
                gamma0: Some(0.1),
                ..Default::default()
            }),
        );
        decoder.set_log_prior_ratio_f64(array![2.0, 3.0, 4.0]);
        let checks = decoder.check_to_variable.data().to_vec();
        let variables = decoder.variable_to_check.data().to_vec();
        for (reflect, expected) in [
            (false, array![77.0, 3.0, 4.0]),
            (true, array![77.0, 1.0, 10.0]),
        ] {
            decoder.posterior_ratios = array![77.0, 5.0, -2.0];
            decoder.transform_experiment_failed_posterior(reflect);
            assert_eq!(decoder.posterior_ratios, expected);
            assert_eq!(decoder.check_to_variable.data(), checks);
            assert_eq!(decoder.variable_to_check.data(), variables);
            assert_eq!(decoder.log_prior_ratios, array![2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn failed_posterior_action_rejects_nonfinite_state_without_partial_mutation() {
        let mut decoder = MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2],
                gamma0: Some(0.1),
                ..Default::default()
            }),
        );
        for reflect in [false, true] {
            decoder.posterior_ratios = array![7.0, f64::INFINITY];
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decoder.transform_experiment_failed_posterior(reflect);
            }));
            assert!(outcome.is_err());
            assert_eq!(decoder.posterior_ratios, array![7.0, f64::INFINITY]);
        }
    }

    #[test]
    fn adaptive_gamma_defaults_are_frozen_sgam_parameters() {
        let config = AdaptiveGammaConfig::default();

        assert!(!config.enabled);
        assert_eq!(config.pre_iter, 0);
        assert_eq!(config.update_interval, 1);
        assert_eq!(config.gamma_min, -0.296368677642675);
        assert_eq!(config.gamma_max, 1.0723607199103);
        assert_eq!(config.initial_gamma_min, -0.22628432386414646);
        assert_eq!(config.initial_gamma_max, 0.6216020925981884);
        assert_eq!(config.seed, 0);
        assert_eq!(config.kappa0, 0.3889158850651435);
        assert_eq!(config.confidence_temperature, 4.336413650468335);
        assert_eq!(config.beta, 1.0);
        assert_eq!(config.zeta, 0.02);
        assert_eq!(config.target_temperature, 2.7000129617108777);
        assert_eq!(config.denominator_delta, 1e-4);
    }

    #[test]
    fn degree_one_conditioning_matches_explicit_substitution() {
        let matrix = sparse_matrix(array![[1, 0, 0, 0], [1, 1, 1, 0], [0, 1, 0, 1]]);
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.2, 0.3, 0.15],
            max_iter: 8,
            alpha: Some(1.0),
            gamma0: Some(0.1),
            ..Default::default()
        };
        let mut decoder = MinSumBPDecoder::<f64>::new(matrix, Arc::new(config));
        for bits in 0..8 {
            let syndrome = array![bits & 1, (bits >> 1) & 1, (bits >> 2) & 1];
            let mut reduced = MinSumBPDecoder::<f64>::new(
                sparse_matrix(array![[1, 1, 0], [1, 0, 1]]),
                Arc::new(MinSumDecoderConfig {
                    error_priors: array![0.2, 0.3, 0.15],
                    max_iter: 8,
                    alpha: Some(1.0),
                    gamma0: Some(0.1),
                    ..Default::default()
                }),
            );
            let expected =
                reduced.decode_detailed(array![syndrome[1] ^ syndrome[0], syndrome[2]].view());
            let actual = decoder.decode_detailed(syndrome.view());
            assert_eq!(actual.success, expected.success);
            assert_eq!(actual.iterations, expected.iterations);
            assert_eq!(actual.decoding[0], syndrome[0]);
            assert_eq!(actual.decoding.slice(s![1..]), expected.decoding);
            assert_eq!(
                actual.posterior_ratios.slice(s![1..]),
                expected.posterior_ratios
            );
            assert!(decoder
                .posterior_ratios
                .iter()
                .all(|value| value.is_finite()));
            assert_eq!(
                actual.decoded_detectors,
                decoder.get_detectors(actual.decoding.view())
            );
        }
    }

    #[test]
    fn zero_budget_peeling_is_exact_and_resets_between_shots() {
        let mut decoder = MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1, 0, 0], [1, 1, 0], [0, 1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.8, 0.2, 0.3],
                max_iter: 0,
                ..Default::default()
            }),
        );
        for bits in (0..8).rev() {
            let syndrome = array![bits & 1, (bits >> 1) & 1, (bits >> 2) & 1];
            let actual = decoder.decode_detailed(syndrome.view());
            assert!(actual.success);
            assert_eq!(actual.iterations, 0);
            assert_eq!(
                actual.decoding,
                array![
                    syndrome[0],
                    syndrome[0] ^ syndrome[1],
                    syndrome[0] ^ syndrome[1] ^ syndrome[2]
                ]
            );
            assert_eq!(actual.decoded_detectors, syndrome);
        }
    }

    #[test]
    fn contradictory_peeled_checks_never_report_success() {
        let mut decoder = MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1], [1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1],
                max_iter: 3,
                adaptive_gamma: AdaptiveGammaConfig {
                    enabled: true,
                    ..Default::default()
                },
                ..Default::default()
            }),
        );
        let result = decoder.decode_detailed(array![0, 1].view());
        assert!(!result.success);
        assert_eq!(result.candidate_count, 0);
        assert!(decoder
            .posterior_ratios
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn fixed_message_bound_retains_bits_beyond_f64_precision() {
        type Fixed = fixed::FixedI64<fixed::types::extra::U31>;
        let bound_bits = (1_i64 << 62) - 1;
        let bound = Fixed::from_bits(bound_bits);
        // The f64 image rounds up by one fixed quantum. The typed cap must
        // survive construction and prior initialization without that round trip.
        assert_eq!(bound.to_num::<f64>(), 2f64.powi(31));
        let decoder = MinSumBPDecoder::<Fixed>::new_with_message_bound(
            sparse_matrix(array![[1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.1],
                data_scale_value: Some(2f64.powi(31) / 9f64.ln()),
                max_data_value: Some(2f64.powi(31)),
                ..Default::default()
            }),
            Some(bound),
        );
        assert_eq!(decoder.max_data_value.unwrap().to_bits(), bound_bits);
        assert!(decoder
            .log_prior_ratios
            .iter()
            .all(|value| value.to_bits() == bound_bits));
    }

    #[test]
    fn prior_setters_clip_messages_without_clipping_quality() {
        let mut decoder = MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2],
                max_iter: 0,
                max_data_value: Some(1.0),
                ..Default::default()
            }),
        );
        for use_f64 in [false, true] {
            if use_f64 {
                decoder.set_log_prior_ratio_f64(array![100.0, -100.0]);
            } else {
                decoder.set_log_prior_ratio(array![100.0, -100.0]);
            }
            let result = decoder.decode_detailed(array![1].view());
            assert_eq!(result.posterior_ratios, array![1.0, -1.0]);
            assert!(result.success);
            assert_eq!(result.decoding_quality, -100.0);
            assert_eq!(decoder.log_prior_ratios(), array![100.0, -100.0]);
        }
    }

    #[test]
    fn failed_prior_conversion_preserves_messages_and_quality() {
        let mut decoder = MinSumBPDecoder::<i8>::new(
            sparse_matrix(array![[1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2],
                max_iter: 0,
                ..Default::default()
            }),
        );
        let previous_quality = decoder.log_prior_ratios();
        let previous_result = decoder.decode_detailed(array![0].view());
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decoder.set_log_prior_ratio_f64(array![-10.0, 128.0]);
        }));
        assert!(failure.is_err());
        assert_eq!(decoder.log_prior_ratios(), previous_quality);
        let result = decoder.decode_detailed(array![0].view());
        assert_eq!(result.posterior_ratios, previous_result.posterior_ratios);
        assert_eq!(result.decoding, previous_result.decoding);
        assert_eq!(result.decoding_quality, previous_result.decoding_quality);
    }

    #[test]
    fn updated_priors_control_both_messages_and_quality() {
        let mut decoder = MinSumBPDecoder::<f32>::new(
            sparse_matrix(array![[1, 1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2],
                max_iter: 5,
                ..Default::default()
            }),
        );
        decoder.set_log_prior_ratio_f64(array![0.1, 10.0]);
        let result = decoder.decode_detailed(array![1].view());
        assert_eq!(result.decoding, array![1, 0]);
        assert_eq!(result.decoding_quality, 0.1);
        assert_eq!(decoder.log_prior_ratios(), array![0.1, 10.0]);
        decoder.set_log_prior_ratio(array![10.0, 0.25]);
        let result = decoder.decode_detailed(array![1].view());
        assert_eq!(result.decoding, array![0, 1]);
        assert_eq!(result.decoding_quality, 0.25);
    }

    #[test]
    fn sgam_random_initialization_matches_relay_stream_and_seed() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1, 0.1, 0.1],
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut first: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1, 1, 1]]), Arc::new(config));
        first.prepare_for_shot(0);
        first.initialize_decoder();

        let uniform = Uniform::new(-0.22628432386414646, 0.6216020925981884);
        let mut relay_rng = rand::rngs::StdRng::seed_from_u64(0);
        let expected = Array1::from_iter((0..4).map(|_| uniform.sample(&mut relay_rng)));
        assert_eq!(first.memory_strengths(), &expected);

        let replay_config = (*first.config).clone();
        let mut replay: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1, 1, 1]]), Arc::new(replay_config));
        replay.prepare_for_shot(0);
        replay.initialize_decoder();
        assert_eq!(replay.memory_strengths(), first.memory_strengths());

        replay.prepare_for_shot(7);
        replay.initialize_decoder();
        assert_ne!(replay.memory_strengths(), first.memory_strengths());
        let shot_seven = replay.memory_strengths().clone();
        replay.prepare_for_shot(7);
        replay.initialize_decoder();
        assert_eq!(replay.memory_strengths(), &shot_seven);
    }

    #[test]
    fn sgam_bp_prepass_is_memory_free_then_preserves_only_the_posterior() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.2, 0.1, 0.15, 0.25],
            max_iter: 3,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> = MinSumBPDecoder::new(
            sparse_matrix(array![[1, 1, 0, 0], [0, 1, 1, 1]]),
            Arc::new(config),
        );
        let detectors: Array1<Bit> = array![1, 1];

        decoder.initialize_decoder();
        assert!(!decoder.adaptive_gamma_active);
        assert_eq!(decoder.memory_strengths(), &array![0.0, 0.0, 0.0, 0.0]);
        decoder.run_iteration(detectors.view());
        decoder.current_iteration += 1;
        let prepass_posterior = decoder.posterior_ratios.clone();

        decoder.initialize_sgam_phase();

        assert!(decoder.adaptive_gamma_active);
        assert_eq!(decoder.current_iteration, 0);
        assert_eq!(decoder.posterior_ratios, prepass_posterior);
        assert!(decoder
            .memory_strengths()
            .iter()
            .all(|gamma| { *gamma >= -0.22628432386414646 && *gamma < 0.6216020925981884 }));
        assert!(!decoder.check_to_variable_ready);
        for row in decoder.variable_to_check.outer_iterator() {
            for (variable, message) in row.iter() {
                assert_eq!(*message, decoder.log_prior_ratios[variable]);
            }
        }
    }

    #[test]
    fn sgam_bp_prepass_early_success_skips_sgam_phase() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.003, 0.003, 0.003],
            max_iter: 10,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 80,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> = MinSumBPDecoder::new(
            sparse_matrix(array![[1, 1, 0], [0, 1, 1]]),
            Arc::new(config),
        );

        let result = decoder.decode_detailed(array![1, 1].view());

        assert!(result.success);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.max_iter, 90);
        assert!(!decoder.adaptive_gamma_active);
        assert_eq!(decoder.memory_strengths(), &array![0.0, 0.0, 0.0]);
        assert_eq!(decoder.check_to_variable_pass_count, result.iterations);
    }

    #[test]
    fn sgam_max_iter_is_independent_of_prepass_and_iterations_are_totaled() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            max_iter: 3,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 2,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1], [1, 1]]), Arc::new(config));

        let result = decoder.decode_detailed(array![0, 1].view());

        assert!(!result.success);
        assert_eq!(result.iterations, 5);
        assert_eq!(result.max_iter, 5);
        assert!(decoder.adaptive_gamma_active);
        assert_eq!(decoder.check_to_variable_pass_count, result.iterations);
        assert!(!decoder.check_to_variable_ready);
    }

    #[test]
    #[should_panic(expected = "SGAM pre-iterations require adaptive gamma")]
    fn min_sum_rejects_sgam_prepass_without_adaptive_gamma() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            adaptive_gamma: AdaptiveGammaConfig {
                pre_iter: 1,
                ..Default::default()
            },
            ..Default::default()
        };

        let _: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1]]), Arc::new(config));
    }

    #[test]
    #[should_panic(expected = "SGAM initial_gamma_min must be < initial_gamma_max")]
    fn sgam_rejects_empty_initial_gamma_interval() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                initial_gamma_min: 0.1,
                initial_gamma_max: 0.1,
                ..Default::default()
            },
            ..Default::default()
        };

        let _: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1]]), Arc::new(config));
    }

    #[test]
    #[should_panic(expected = "SGAM initial gamma interval must lie within")]
    fn sgam_rejects_initial_gamma_interval_outside_controller_bounds() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                gamma_min: 0.0,
                gamma_max: 0.2,
                initial_gamma_min: -0.1,
                initial_gamma_max: 0.3,
                ..Default::default()
            },
            ..Default::default()
        };

        let _: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1]]), Arc::new(config));
    }

    #[test]
    #[should_panic(expected = "SGAM and fixed-memory gamma0 are mutually exclusive")]
    fn sgam_rejects_fixed_memory_gamma() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            gamma0: Some(0.15),
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };

        let _: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1]]), Arc::new(config));
    }

    #[test]
    #[should_panic(expected = "annealed alpha was removed")]
    fn min_sum_rejects_removed_annealed_alpha_mode() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1],
            alpha: Some(0.0),
            ..Default::default()
        };

        let _: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1]]), Arc::new(config));
    }

    #[test]
    fn sgam_closed_form_uses_prepared_lookahead_and_residual_density() {
        init();
        let config = MinSumDecoderConfig {
            error_priors: array![0.2, 0.1, 0.15],
            max_iter: 2,
            alpha: Some(1.0),
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 0,
                update_interval: 1,
                gamma_min: -2.0,
                gamma_max: 2.0,
                initial_gamma_min: -0.1,
                initial_gamma_max: 0.1,
                seed: 7,
                kappa0: 0.75,
                confidence_temperature: 1.7,
                beta: 0.4,
                zeta: 0.2,
                target_temperature: 2.3,
                denominator_delta: 1e-12,
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> = MinSumBPDecoder::new(
            sparse_matrix(array![[1, 1, 0], [0, 1, 1]]),
            Arc::new(config),
        );
        let detectors: Array1<Bit> = array![1, 0];
        let decoded_detectors: Array1<Bit> = array![0, 0];

        decoder.initialize_decoder();
        decoder.run_iteration(detectors.view());
        decoder.current_iteration += 1;
        decoder.posterior_ratios = array![0.5, -0.5, 0.75];
        let current_gamma = decoder.memory_strengths.clone();
        decoder.prepare_adaptive_gamma_lookahead(detectors.view());
        assert_eq!(decoder.check_to_variable_pass_count, 2);

        let config = decoder.config.adaptive_gamma.clone();
        let residual = array![1, 0];
        let expected =
            Array1::from_iter(decoder.check_to_variable.outer_iterator().enumerate().map(
                |(variable, checks)| {
                    let prior = decoder.external_from_internal(decoder.log_prior_ratios[variable]);
                    let posterior =
                        decoder.external_from_internal(decoder.posterior_ratios[variable]);
                    let check_field = checks
                        .iter()
                        .map(|(_, message)| decoder.external_from_internal(*message))
                        .sum::<f64>();
                    let unsatisfied = checks
                        .iter()
                        .map(|(check, _)| residual[check] as usize)
                        .sum::<usize>();
                    let density = unsatisfied as f64 / checks.nnz() as f64;
                    let confidence = (posterior.abs() / config.confidence_temperature).tanh();
                    let residual_gate = (1.0 - config.beta) + config.beta * density;
                    let kappa = config.kappa0 * confidence * residual_gate;
                    let denominator = posterior - prior;
                    let target_marginal =
                        -config.zeta * (posterior / config.target_temperature).tanh();
                    let target_gamma = (target_marginal - prior - check_field) / denominator;
                    let clipped_target = target_gamma.clamp(config.gamma_min, config.gamma_max);
                    ((1.0 - kappa) * current_gamma[variable] + kappa * clipped_target)
                        .clamp(config.gamma_min, config.gamma_max)
                },
            ));

        decoder.update_adaptive_gamma_lookahead_field(detectors.view(), decoded_detectors.view());
        for variable in 0..expected.len() {
            assert!((decoder.memory_strengths()[variable] - expected[variable]).abs() < 1e-12);
        }

        decoder.run_iteration(detectors.view());
        assert!(!decoder.check_to_variable_ready);
        assert_eq!(decoder.check_to_variable_pass_count, 2);
    }

    #[test]
    fn sgam_small_denominator_keeps_current_gamma() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 0,
                update_interval: 1,
                gamma_min: -1.0,
                gamma_max: 1.0,
                initial_gamma_min: -0.1,
                initial_gamma_max: 0.1,
                seed: 11,
                kappa0: 1.0,
                confidence_temperature: 1.0,
                beta: 0.0,
                zeta: 0.0,
                target_temperature: 1.0,
                denominator_delta: 1e-3,
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1]]), Arc::new(config));
        let detectors: Array1<Bit> = array![1];
        let decoded_detectors: Array1<Bit> = array![0];

        decoder.initialize_decoder();
        let prior = decoder.log_prior_ratios.clone();
        decoder.posterior_ratios = &prior + 5e-4;
        let before = decoder.memory_strengths.clone();
        decoder.prepare_adaptive_gamma_lookahead(detectors.view());
        decoder.update_adaptive_gamma_lookahead_field(detectors.view(), decoded_detectors.view());

        for variable in 0..before.len() {
            assert!((decoder.memory_strengths()[variable] - before[variable]).abs() < 1e-12);
        }
    }

    #[test]
    fn sgam_lookahead_runs_one_check_pass_per_failed_iteration() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            max_iter: 3,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1, 1], [1, 1]]), Arc::new(config));

        let result = decoder.decode_detailed(array![0, 1].view());

        assert!(!result.success);
        assert_eq!(result.iterations, 3);
        assert_eq!(decoder.check_to_variable_pass_count, result.iterations);
        assert!(!decoder.check_to_variable_ready);
    }

    #[test]
    fn sgam_blockwise_cadence_updates_only_at_completed_block_boundaries() {
        for (max_iter, expected_updates) in [(80, 0), (81, 1), (161, 2)] {
            let config = MinSumDecoderConfig {
                error_priors: array![0.1, 0.1],
                max_iter,
                adaptive_gamma: AdaptiveGammaConfig {
                    enabled: true,
                    update_interval: 80,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut decoder: MinSumBPDecoder<f64> =
                MinSumBPDecoder::new(sparse_matrix(array![[1, 1], [1, 1]]), Arc::new(config));

            let result = decoder.decode_detailed(array![0, 1].view());

            assert!(!result.success);
            assert_eq!(result.iterations, max_iter);
            assert_eq!(decoder.adaptive_gamma_update_count, expected_updates);
            assert_eq!(decoder.check_to_variable_pass_count, result.iterations);
            assert!(!decoder.check_to_variable_ready);
        }
    }

    #[test]
    fn sgam_prepass_does_not_advance_the_gamma_cadence() {
        let config = MinSumDecoderConfig {
            error_priors: array![0.1],
            max_iter: 81,
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 80,
                update_interval: 80,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut decoder: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(sparse_matrix(array![[1], [1]]), Arc::new(config));

        let result = decoder.decode_detailed(array![0, 1].view());

        assert!(!result.success);
        assert_eq!(result.iterations, 161);
        assert_eq!(decoder.adaptive_gamma_update_count, 1);
        assert_eq!(decoder.check_to_variable_pass_count, result.iterations);
        assert!(!decoder.check_to_variable_ready);
    }

    #[test]
    #[should_panic(expected = "SGAM gamma update interval must be positive")]
    fn min_sum_rejects_zero_sgam_gamma_update_interval() {
        MinSumBPDecoder::<f64>::new(
            sparse_matrix(array![[1]]),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1],
                adaptive_gamma: AdaptiveGammaConfig {
                    enabled: true,
                    update_interval: 0,
                    ..Default::default()
                },
                ..Default::default()
            }),
        );
    }

    #[test]
    fn decode_detailed_repetition_code() {
        init();
        let check_matrix = sparse_matrix(array![[1, 1, 0], [0, 1, 1]]);
        let iterations = 10;
        let config = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.003, 0.003, 0.003],
            max_iter: iterations,
            ..Default::default()
        });
        let mut decoder: MinSumBPDecoder<f64> = MinSumBPDecoder::new(check_matrix, config);

        for (detectors, expected) in [
            (array![0, 0], array![0, 0, 0]),
            (array![1, 0], array![1, 0, 0]),
            (array![1, 1], array![0, 1, 0]),
            (array![0, 1], array![0, 0, 1]),
        ] {
            let result = decoder.decode_detailed(detectors.view());
            assert_eq!(result.decoding, expected);
            assert_eq!(result.decoded_detectors, detectors);
            assert_eq!(result.max_iter, iterations);
            assert!(result.success);
        }
    }

    #[test]
    fn decode_detailed_repetition_code_int() {
        init();
        let check_matrix = sparse_matrix(array![[1, 1, 0], [0, 1, 1]]);
        let config = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.003, 0.003, 0.003],
            max_iter: 10,
            max_data_value: Some(127.0),
            data_scale_value: Some(4.0),
            ..Default::default()
        });
        let mut decoder: MinSumBPDecoder<isize> = MinSumBPDecoder::new(check_matrix, config);

        let result = decoder.decode_detailed(array![1, 1].view());

        assert_eq!(result.decoding, array![0, 1, 0]);
        assert!(result.success);
    }

    #[test]
    fn decode_detailed_144_12_12_membp() {
        let resources = get_test_data_path();
        let code =
            DetectorErrorModel::load(resources.join("144_12_12")).expect("Unable to load the code");
        let detectors: Array2<Bit> =
            read_npy(resources.join("144_12_12_detectors.npy")).expect("Unable to open file");
        let config = Arc::new(MinSumDecoderConfig {
            error_priors: code.error_priors,
            alpha: Some(1.0),
            gamma0: Some(0.15),
            ..Default::default()
        });
        let mut decoder: MinSumBPDecoder<f64> =
            MinSumBPDecoder::new(Arc::new(code.detector_error_matrix), config);
        let detector_slice = detectors.slice(s![..100, ..]);

        let results = decoder.par_decode_detailed_batch(detector_slice);

        let success_count = results
            .iter()
            .map(|result| result.success as usize)
            .sum::<usize>();
        assert_eq!(success_count, 97);
        assert_eq!(results[0].decoding.len(), 8785);
    }
}
