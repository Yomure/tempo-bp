// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Isolated diversity experiments for fixed-lookahead SGAM in Relay.

// VERIFIED_MODULE: isolated SGAM Relay diversity controls and non-perturbing gamma trace.

use super::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
use crate::decoder::{Bit, DecodeResult, Decoder, DecoderRunner, SparseBitMatrix};
use log::debug;
use ndarray::{Array1, ArrayView1};
use num_traits::{Bounded, FromPrimitive, Signed, ToPrimitive};
use std::collections::HashSet;
use std::fmt::Debug;
use std::sync::Arc;

#[derive(Clone, PartialEq, Debug)]
pub enum SgamRelayDiversityStoppingCriterion {
    PreIter,
    NConv { stop_after: usize },
    NUnique { stop_after: usize },
    All,
}

/// Posterior action before a new leg, only when the previous SGAM leg failed.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum FailedLegPosteriorAction {
    #[default]
    Retain,
    Reset,
    Reflect,
}

#[derive(Clone, Debug)]
pub struct SgamRelayGammaUpdateTrace {
    pub leg: usize,
    pub completed_round: usize,
    pub normalized_rms_from_anchor: f64,
    pub pearson_correlation_with_anchor: Option<f64>,
    pub gamma_min: f64,
    pub gamma_max: f64,
}

#[derive(Clone, Debug)]
pub struct SgamRelayGammaTrace {
    pub global_shot_id: u64,
    pub initial_gamma_width: f64,
    pub first_leg_start_anchor: Option<Array1<f64>>,
    pub updates: Vec<SgamRelayGammaUpdateTrace>,
    pub leg_terminal_rounds: Vec<(usize, usize)>,
    leg_start_anchors: Vec<(usize, Array1<f64>)>,
}

impl SgamRelayGammaTrace {
    fn new(global_shot_id: u64, initial_gamma_width: f64) -> Self {
        assert!(
            initial_gamma_width.is_finite() && initial_gamma_width > 0.0,
            "SGAM trace requires a positive finite initial gamma width"
        );
        Self {
            global_shot_id,
            initial_gamma_width,
            first_leg_start_anchor: None,
            updates: Vec::new(),
            leg_terminal_rounds: Vec::new(),
            leg_start_anchors: Vec::new(),
        }
    }

    fn normalized_rms(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
        assert_eq!(
            left.len(),
            right.len(),
            "SGAM trace gamma vectors must have equal length"
        );
        assert!(
            !left.is_empty(),
            "SGAM trace gamma vectors must be non-empty"
        );
        let squared_sum: f64 = left.iter().zip(right).map(|(a, b)| (a - b).powi(2)).sum();
        (squared_sum / left.len() as f64).sqrt() / self.initial_gamma_width
    }

    fn pearson_correlation(left: ArrayView1<f64>, right: ArrayView1<f64>) -> Option<f64> {
        assert_eq!(
            left.len(),
            right.len(),
            "SGAM trace gamma vectors must have equal length"
        );
        assert!(
            !left.is_empty(),
            "SGAM trace gamma vectors must be non-empty"
        );
        let left_mean = left.sum() / left.len() as f64;
        let right_mean = right.sum() / right.len() as f64;
        let mut covariance = 0.0;
        let mut left_variance = 0.0;
        let mut right_variance = 0.0;
        for (left_value, right_value) in left.iter().zip(right) {
            let left_centered = left_value - left_mean;
            let right_centered = right_value - right_mean;
            covariance += left_centered * right_centered;
            left_variance += left_centered.powi(2);
            right_variance += right_centered.powi(2);
        }
        let denominator = (left_variance * right_variance).sqrt();
        if denominator > 0.0 {
            Some(covariance / denominator)
        } else {
            None
        }
    }

    fn record_leg_start(&mut self, one_based_leg: usize, anchor: Array1<f64>) {
        assert!(one_based_leg > 0, "Relay leg indices are one-based");
        if one_based_leg == 1 {
            self.first_leg_start_anchor = Some(anchor.clone());
        }
        if one_based_leg <= 4 {
            self.leg_start_anchors.push((one_based_leg, anchor));
        }
    }

    fn record_first_leg_update(&mut self, completed_round: usize, gamma: ArrayView1<f64>) {
        let anchor = self
            .first_leg_start_anchor
            .as_ref()
            .expect("first-leg gamma update requires a leg-start anchor");
        assert!(
            !gamma.is_empty(),
            "SGAM trace gamma vectors must be non-empty"
        );
        let gamma_min = gamma.iter().copied().fold(f64::INFINITY, f64::min);
        let gamma_max = gamma.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        self.updates.push(SgamRelayGammaUpdateTrace {
            leg: 1,
            completed_round,
            normalized_rms_from_anchor: self.normalized_rms(gamma, anchor.view()),
            pearson_correlation_with_anchor: Self::pearson_correlation(gamma, anchor.view()),
            gamma_min,
            gamma_max,
        });
    }

    fn record_leg_terminal_round(&mut self, one_based_leg: usize, terminal_round: usize) {
        if one_based_leg <= 4 {
            self.leg_terminal_rounds
                .push((one_based_leg, terminal_round));
        }
    }

    pub fn leg_start_pairwise_normalized_rms(&self) -> Vec<(usize, usize, f64)> {
        let mut pairwise = Vec::new();
        for left_index in 0..self.leg_start_anchors.len() {
            let (left_leg, left_anchor) = &self.leg_start_anchors[left_index];
            for (right_leg, right_anchor) in &self.leg_start_anchors[(left_index + 1)..] {
                pairwise.push((
                    *left_leg,
                    *right_leg,
                    self.normalized_rms(left_anchor.view(), right_anchor.view()),
                ));
            }
        }
        pairwise
    }
}

#[derive(Clone, Debug)]
pub struct SgamRelayDiversityDecoderConfig {
    pub pre_iter: usize,
    pub num_sets: usize,
    pub set_max_iter: usize,
    pub stopping_criterion: SgamRelayDiversityStoppingCriterion,
    /// Zero chains every leg; q restarts legs 1, 1+q, 1+2q from the BP root posterior.
    pub posterior_restart_interval: usize,
    pub failed_leg_posterior_action: FailedLegPosteriorAction,
    /// After the standard SGAM target clip, damping, and global clip, project
    /// the resulting state into anchor +/- initial-width times this fraction.
    pub gamma_anchor_radius_fraction: Option<f64>,
    /// Track exact physical-correction uniqueness for NUnique stopping.
    pub deduplicate_candidates: bool,
}

impl Default for SgamRelayDiversityDecoderConfig {
    fn default() -> Self {
        Self {
            pre_iter: 80,
            num_sets: 300,
            set_max_iter: 60,
            stopping_criterion: SgamRelayDiversityStoppingCriterion::NConv { stop_after: 5 },
            posterior_restart_interval: 0,
            failed_leg_posterior_action: FailedLegPosteriorAction::Retain,
            gamma_anchor_radius_fraction: None,
            deduplicate_candidates: false,
        }
    }
}

impl SgamRelayDiversityDecoderConfig {
    pub fn validate(&self) {
        self.total_iteration_cap();
        assert!(
            matches!(self.posterior_restart_interval, 0 | 1 | 4),
            "posterior_restart_interval must be one of: 0, 1, 4"
        );
        assert!(
            self.posterior_restart_interval == 0
                || self.failed_leg_posterior_action == FailedLegPosteriorAction::Retain,
            "failed_leg_posterior_action must be retain when posterior_restart_interval is nonzero"
        );
        assert!(
            self.gamma_anchor_radius_fraction
                .is_none_or(|fraction| fraction == 0.25),
            "gamma_anchor_radius_fraction must be None or 0.25"
        );
        assert!(
            !matches!(
                self.stopping_criterion,
                SgamRelayDiversityStoppingCriterion::NUnique { .. }
            ) || self.deduplicate_candidates,
            "nunique stopping requires deduplicate_candidates=true"
        );
    }

    pub fn total_iteration_cap(&self) -> usize {
        let relay_cap = self
            .num_sets
            .checked_mul(self.set_max_iter)
            .expect("SGAM diversity Relay leg iteration budget overflow");
        self.pre_iter
            .checked_add(relay_cap)
            .expect("SGAM diversity Relay total iteration budget overflow")
    }
}

/// A separate SGAM-in-Relay decoder for controlled diversity experiments.
#[derive(Clone)]
pub struct SgamRelayDiversityDecoder<N: PartialEq + Default + Clone + Copy> {
    bp_decoder: MinSumBPDecoder<N>,
    relay_config: Arc<SgamRelayDiversityDecoderConfig>,
    gamma_anchor: Option<Array1<f64>>,
    root_posterior: Option<Array1<N>>,
    unique_candidate_count: Option<usize>,
    executed_leg_count: Option<usize>,
    failed_leg_posterior_action_count: usize,
}

impl<N> SgamRelayDiversityDecoder<N>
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
        min_sum_config: Arc<MinSumDecoderConfig>,
        relay_config: Arc<SgamRelayDiversityDecoderConfig>,
    ) -> Self {
        assert!(
            min_sum_config.adaptive_gamma.enabled,
            "SGAM diversity Relay requires adaptive gamma"
        );
        assert_eq!(
            min_sum_config.adaptive_gamma.pre_iter, 0,
            "SGAM diversity Relay owns the sole BP pre-pass; adaptive_gamma.pre_iter must be zero"
        );
        relay_config.validate();
        let bp_decoder = MinSumBPDecoder::new(check_matrix, min_sum_config);
        Self {
            bp_decoder,
            relay_config,
            gamma_anchor: None,
            root_posterior: None,
            unique_candidate_count: None,
            executed_leg_count: None,
            failed_leg_posterior_action_count: 0,
        }
    }

    fn run_bp_stage(
        &mut self,
        detectors: ArrayView1<Bit>,
        max_iter: usize,
        total_cap: usize,
    ) -> DecodeResult {
        for _ in 0..max_iter {
            self.bp_decoder.run_iteration(detectors);
            self.bp_decoder.current_iteration += 1;
            let decoded_detectors = self.bp_decoder.compute_decoded_detectors();
            let success = self
                .bp_decoder
                .check_convergence(detectors, decoded_detectors.view());
            if success {
                debug!(
                    "SGAM diversity Relay BP stage succeeded on iteration {:?}",
                    self.bp_decoder.current_iteration
                );
                break;
            }
        }

        self.bp_decoder.build_result(detectors, total_cap)
    }

    fn run_sgam_leg(
        &mut self,
        detectors: ArrayView1<Bit>,
        max_iter: usize,
        total_cap: usize,
        one_based_leg: usize,
        mut gamma_trace: Option<&mut SgamRelayGammaTrace>,
    ) -> DecodeResult {
        let gamma_update_interval = self.bp_decoder.config.adaptive_gamma.update_interval;

        for iteration in 0..max_iter {
            self.bp_decoder.run_iteration(detectors);
            self.bp_decoder.current_iteration += 1;
            let decoded_detectors = self.bp_decoder.compute_decoded_detectors();
            let success = self
                .bp_decoder
                .check_convergence(detectors, decoded_detectors.view());

            let completed_iterations = iteration + 1;
            let has_next_iteration = completed_iterations < max_iter;
            let gamma_update_boundary = completed_iterations.is_multiple_of(gamma_update_interval);
            if !success && has_next_iteration && gamma_update_boundary {
                self.bp_decoder.prepare_adaptive_gamma_lookahead(detectors);
                self.bp_decoder
                    .update_adaptive_gamma_lookahead_field(detectors, decoded_detectors.view());
                if let (Some(anchor), Some(fraction)) = (
                    self.gamma_anchor.as_ref(),
                    self.relay_config.gamma_anchor_radius_fraction,
                ) {
                    let initial_width = self.bp_decoder.config.adaptive_gamma.initial_gamma_max
                        - self.bp_decoder.config.adaptive_gamma.initial_gamma_min;
                    self.bp_decoder.project_experiment_memory_strengths_around(
                        anchor.view(),
                        initial_width * fraction,
                    );
                }
                if one_based_leg == 1 {
                    if let Some(trace) = gamma_trace.as_deref_mut() {
                        let gamma = self.bp_decoder.experiment_memory_strengths_f64();
                        trace.record_first_leg_update(completed_iterations, gamma.view());
                    }
                }
            }

            if success {
                debug!(
                    "SGAM diversity Relay leg succeeded on iteration {:?}",
                    self.bp_decoder.current_iteration
                );
                break;
            }
        }

        self.bp_decoder.build_result(detectors, total_cap)
    }

    fn resets_posterior_on_leg(&self, one_based_leg: usize) -> bool {
        assert!(one_based_leg > 0, "Relay leg indices are one-based");
        let interval = self.relay_config.posterior_restart_interval;
        interval != 0 && (one_based_leg - 1).is_multiple_of(interval)
    }

    fn initialize_next_leg(&mut self, one_based_leg: usize) {
        let reset_posterior = self.resets_posterior_on_leg(one_based_leg);
        if reset_posterior {
            let root_posterior = self
                .root_posterior
                .as_ref()
                .expect("SGAM diversity Relay requires a BP root posterior");
            self.bp_decoder
                .restore_experiment_posterior_ratios(root_posterior.view());
        }
        self.bp_decoder
            .initialize_experiment_random_sgam_stage(false);
        self.gamma_anchor = self
            .relay_config
            .gamma_anchor_radius_fraction
            .map(|_| self.bp_decoder.experiment_memory_strengths_f64());
    }

    fn apply_failed_leg_posterior_action(&mut self, previous_leg_failed: bool) {
        if previous_leg_failed
            && self.relay_config.failed_leg_posterior_action != FailedLegPosteriorAction::Retain
        {
            self.bp_decoder.transform_experiment_failed_posterior(
                self.relay_config.failed_leg_posterior_action == FailedLegPosteriorAction::Reflect,
            );
            self.failed_leg_posterior_action_count += 1;
        }
    }

    fn candidate_is_better(selected: &DecodeResult, candidate: &DecodeResult) -> bool {
        candidate.success
            && (!selected.success || candidate.decoding_quality < selected.decoding_quality)
    }

    fn record_successful_candidate(
        seen_corrections: &mut Option<HashSet<Vec<Bit>>>,
        candidate: &DecodeResult,
        converged_count: &mut usize,
        unique_count: &mut usize,
    ) -> bool {
        assert!(
            candidate.success,
            "only successful candidates can be recorded"
        );
        *converged_count = converged_count
            .checked_add(1)
            .expect("SGAM diversity Relay candidate count overflow");
        let is_unique = seen_corrections
            .as_mut()
            .is_none_or(|seen| seen.insert(candidate.decoding.to_vec()));
        if is_unique {
            *unique_count = unique_count
                .checked_add(1)
                .expect("SGAM diversity Relay unique candidate count overflow");
        }
        is_unique
    }

    fn update_selected_candidate(selected: &mut DecodeResult, candidate: DecodeResult) {
        if Self::candidate_is_better(selected, &candidate) {
            *selected = candidate;
        }
    }

    fn prepass_stops(&self, converged_count: usize, unique_count: usize) -> bool {
        match self.relay_config.stopping_criterion {
            SgamRelayDiversityStoppingCriterion::PreIter => true,
            SgamRelayDiversityStoppingCriterion::NConv { stop_after } => {
                converged_count >= stop_after
            }
            SgamRelayDiversityStoppingCriterion::NUnique { stop_after } => {
                unique_count >= stop_after
            }
            SgamRelayDiversityStoppingCriterion::All => false,
        }
    }

    fn successful_leg_stops(&self, converged_count: usize, unique_count: usize) -> bool {
        match self.relay_config.stopping_criterion {
            SgamRelayDiversityStoppingCriterion::NConv { stop_after } => {
                converged_count >= stop_after
            }
            SgamRelayDiversityStoppingCriterion::NUnique { stop_after } => {
                unique_count >= stop_after
            }
            SgamRelayDiversityStoppingCriterion::PreIter
            | SgamRelayDiversityStoppingCriterion::All => false,
        }
    }

    fn decode_detailed_internal(
        &mut self,
        detectors: ArrayView1<Bit>,
        mut gamma_trace: Option<&mut SgamRelayGammaTrace>,
        mut candidates: Option<&mut Vec<Array1<Bit>>>,
    ) -> DecodeResult {
        let total_cap = self.relay_config.total_iteration_cap();
        let deduplicate_candidates = self.relay_config.deduplicate_candidates;
        let mut seen_corrections = deduplicate_candidates.then(HashSet::<Vec<Bit>>::new);
        self.unique_candidate_count = None;
        self.executed_leg_count = None;
        self.failed_leg_posterior_action_count = 0;

        self.bp_decoder.initialize_experiment_bp_stage();
        self.gamma_anchor = None;
        self.root_posterior = None;
        let mut selected = self.run_bp_stage(detectors, self.relay_config.pre_iter, total_cap);
        self.root_posterior = Some(self.bp_decoder.experiment_posterior_ratios());
        let mut total_iterations = selected.iterations;
        let mut converged_count = 0usize;
        let mut unique_count = 0usize;
        let mut executed_legs = 0usize;
        if selected.success {
            if let Some(bank) = candidates.as_deref_mut() {
                bank.push(selected.decoding.clone());
            }
            Self::record_successful_candidate(
                &mut seen_corrections,
                &selected,
                &mut converged_count,
                &mut unique_count,
            );
        }

        if selected.success && self.prepass_stops(converged_count, unique_count) {
            selected.candidate_count = converged_count;
            selected.max_iter = total_cap;
            self.unique_candidate_count = deduplicate_candidates.then_some(unique_count);
            self.executed_leg_count = Some(0);
            return selected;
        }

        let mut previous_leg_failed = false;
        for one_based_leg in 1..=self.relay_config.num_sets {
            self.apply_failed_leg_posterior_action(previous_leg_failed);
            self.initialize_next_leg(one_based_leg);
            if let Some(trace) = gamma_trace.as_deref_mut() {
                trace.record_leg_start(
                    one_based_leg,
                    self.bp_decoder.experiment_memory_strengths_f64(),
                );
            }
            let candidate = self.run_sgam_leg(
                detectors,
                self.relay_config.set_max_iter,
                total_cap,
                one_based_leg,
                gamma_trace.as_deref_mut(),
            );
            executed_legs += 1;
            if let Some(trace) = gamma_trace.as_deref_mut() {
                trace.record_leg_terminal_round(one_based_leg, candidate.iterations);
            }
            total_iterations = total_iterations
                .checked_add(candidate.iterations)
                .expect("SGAM diversity Relay executed iteration count overflow");
            let candidate_success = candidate.success;
            previous_leg_failed = !candidate_success;

            if candidate_success {
                if let Some(bank) = candidates.as_deref_mut() {
                    bank.push(candidate.decoding.clone());
                }
                Self::record_successful_candidate(
                    &mut seen_corrections,
                    &candidate,
                    &mut converged_count,
                    &mut unique_count,
                );
                Self::update_selected_candidate(&mut selected, candidate);
            }

            if candidate_success && self.successful_leg_stops(converged_count, unique_count) {
                break;
            }
        }

        selected.iterations = total_iterations;
        selected.candidate_count = converged_count;
        selected.max_iter = total_cap;
        self.unique_candidate_count = deduplicate_candidates.then_some(unique_count);
        self.executed_leg_count = Some(executed_legs);
        selected
    }

    pub fn decode_detailed_with_gamma_trace(
        &mut self,
        detectors: ArrayView1<Bit>,
        global_shot_id: u64,
    ) -> (DecodeResult, SgamRelayGammaTrace) {
        self.prepare_for_shot(global_shot_id);
        let initial_gamma_width = self.bp_decoder.config.adaptive_gamma.initial_gamma_max
            - self.bp_decoder.config.adaptive_gamma.initial_gamma_min;
        let mut gamma_trace = SgamRelayGammaTrace::new(global_shot_id, initial_gamma_width);
        let result = self.decode_detailed_internal(detectors, Some(&mut gamma_trace), None);
        (result, gamma_trace)
    }

    /// Collect every successful physical correction, including duplicates,
    /// without altering candidate selection, stopping or the indexed RNG stream.
    pub fn decode_with_candidates(
        &mut self,
        detectors: ArrayView1<Bit>,
        global_shot_id: u64,
    ) -> (DecodeResult, Vec<Array1<Bit>>) {
        self.prepare_for_shot(global_shot_id);
        let mut candidates = Vec::new();
        let result = self.decode_detailed_internal(detectors, None, Some(&mut candidates));
        (result, candidates)
    }

    /// Number of non-retain actions actually applied in the most recent shot.
    pub fn failed_leg_posterior_action_count(&self) -> usize {
        self.failed_leg_posterior_action_count
    }
}

impl<N> Decoder for SgamRelayDiversityDecoder<N>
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
    fn prepare_for_shot(&mut self, global_shot_id: u64) {
        self.bp_decoder.prepare_for_shot(global_shot_id);
    }

    fn check_matrix(&self) -> Arc<SparseBitMatrix> {
        self.bp_decoder.check_matrix()
    }

    fn log_prior_ratios(&mut self) -> Array1<f64> {
        self.bp_decoder.log_prior_ratios()
    }

    fn decode_detailed(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult {
        self.decode_detailed_internal(detectors, None, None)
    }

    fn unique_candidate_count(&self) -> Option<usize> {
        self.unique_candidate_count
    }

    fn executed_leg_count(&self) -> Option<usize> {
        self.executed_leg_count
    }

    fn get_decoding_quality(&mut self, errors: ArrayView1<u8>) -> f64 {
        self.bp_decoder.get_decoding_quality(errors)
    }
}

impl<N> DecoderRunner for SgamRelayDiversityDecoder<N> where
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
        + 'static
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bipartite_graph::BipartiteGraph;
    use crate::bp::min_sum::AdaptiveGammaConfig;
    use crate::bp::relay::StoppingCriterion;
    use crate::bp::sgam_relay::{SgamRelayDecoder, SgamRelayDecoderConfig};
    use ndarray::array;

    fn min_sum_config(
        error_priors: Array1<f64>,
        seed: u64,
        update_interval: usize,
    ) -> Arc<MinSumDecoderConfig> {
        Arc::new(MinSumDecoderConfig {
            error_priors,
            alpha: Some(1.0),
            adaptive_gamma: AdaptiveGammaConfig {
                enabled: true,
                pre_iter: 0,
                update_interval,
                seed,
                ..Default::default()
            },
            ..Default::default()
        })
    }

    fn impossible_check_matrix() -> Arc<SparseBitMatrix> {
        Arc::new(SparseBitMatrix::from_dense(array![
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 1]
        ]))
    }

    fn short_diversity_config() -> SgamRelayDiversityDecoderConfig {
        SgamRelayDiversityDecoderConfig {
            pre_iter: 2,
            num_sets: 3,
            set_max_iter: 3,
            stopping_criterion: SgamRelayDiversityStoppingCriterion::All,
            posterior_restart_interval: 0,
            gamma_anchor_radius_fraction: None,
            deduplicate_candidates: false,
            ..Default::default()
        }
    }

    fn assert_results_bit_exact(actual: &DecodeResult, expected: &DecodeResult) {
        assert_eq!(actual.decoding, expected.decoding);
        assert_eq!(actual.decoded_detectors, expected.decoded_detectors);
        assert_eq!(
            actual.posterior_ratios.mapv(f64::to_bits),
            expected.posterior_ratios.mapv(f64::to_bits)
        );
        assert_eq!(
            actual.decoding_quality.to_bits(),
            expected.decoding_quality.to_bits()
        );
        assert_eq!(actual.success, expected.success);
        assert_eq!(actual.candidate_count, expected.candidate_count);
        assert_eq!(actual.iterations, expected.iterations);
        assert_eq!(actual.max_iter, expected.max_iter);
    }

    #[test]
    fn disabled_diversity_controls_are_bit_exact_with_verified_sgam_relay() {
        let check_matrix = impossible_check_matrix();
        let min_sum = min_sum_config(array![0.1, 0.2, 0.3], 29, 1);
        let diversity_config = short_diversity_config();
        let legacy_config = SgamRelayDecoderConfig {
            pre_iter: diversity_config.pre_iter,
            num_sets: diversity_config.num_sets,
            set_max_iter: diversity_config.set_max_iter,
            stopping_criterion: StoppingCriterion::All,
        };
        let mut actual = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix.clone(),
            min_sum.clone(),
            Arc::new(diversity_config),
        );
        let mut expected =
            SgamRelayDecoder::<f64>::new(check_matrix, min_sum, Arc::new(legacy_config));

        for shot in [0, 7, 8] {
            actual.prepare_for_shot(shot);
            expected.prepare_for_shot(shot);
            let detectors = array![1, 0, 0];
            assert_results_bit_exact(
                &actual.decode_detailed(detectors.view()),
                &expected.decode_detailed(detectors.view()),
            );
            assert_eq!(actual.unique_candidate_count(), None);
            assert_eq!(actual.executed_leg_count(), Some(3));
        }
    }

    #[test]
    fn executed_leg_count_excludes_prepass_and_includes_terminal_leg() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]));

        let mut prepass_config = short_diversity_config();
        prepass_config.pre_iter = 1;
        prepass_config.stopping_criterion = SgamRelayDiversityStoppingCriterion::PreIter;
        let mut prepass = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix.clone(),
            min_sum_config(array![0.1, 0.1, 0.1], 0, 1),
            Arc::new(prepass_config),
        );
        assert!(prepass.decode_detailed(array![0, 0].view()).success);
        assert_eq!(prepass.executed_leg_count(), Some(0));

        for stopping_criterion in [
            SgamRelayDiversityStoppingCriterion::NConv { stop_after: 1 },
            SgamRelayDiversityStoppingCriterion::NUnique { stop_after: 1 },
        ] {
            let mut terminal_config = short_diversity_config();
            terminal_config.pre_iter = 0;
            terminal_config.deduplicate_candidates = matches!(
                stopping_criterion,
                SgamRelayDiversityStoppingCriterion::NUnique { .. }
            );
            terminal_config.stopping_criterion = stopping_criterion;
            let mut terminal = SgamRelayDiversityDecoder::<f64>::new(
                check_matrix.clone(),
                min_sum_config(array![0.1, 0.2, 0.1], 0, 1),
                Arc::new(terminal_config),
            );
            // A nonzero syndrome requires the terminal leg even though a
            // zero-budget prepass now correctly accepts an already-valid prior.
            assert!(terminal.decode_detailed(array![1, 1].view()).success);
            assert_eq!(terminal.executed_leg_count(), Some(1));
        }
    }

    #[test]
    fn defaults_match_verified_sgam_relay_and_disable_diversity() {
        let config = SgamRelayDiversityDecoderConfig::default();
        assert_eq!(config.pre_iter, 80);
        assert_eq!(config.num_sets, 300);
        assert_eq!(config.set_max_iter, 60);
        assert_eq!(
            config.stopping_criterion,
            SgamRelayDiversityStoppingCriterion::NConv { stop_after: 5 }
        );
        assert_eq!(config.posterior_restart_interval, 0);
        assert_eq!(
            config.failed_leg_posterior_action,
            FailedLegPosteriorAction::Retain
        );
        assert_eq!(config.gamma_anchor_radius_fraction, None);
        assert!(!config.deduplicate_candidates);
        assert_eq!(config.total_iteration_cap(), 18_080);
    }

    #[test]
    fn failed_leg_actions_require_a_failed_sgam_predecessor_and_reset_each_shot() {
        for action in [
            FailedLegPosteriorAction::Reset,
            FailedLegPosteriorAction::Reflect,
        ] {
            let mut config = short_diversity_config();
            config.failed_leg_posterior_action = action;
            let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
                impossible_check_matrix(),
                min_sum_config(array![0.1, 0.2, 0.3], 5, 1),
                Arc::new(config),
            );
            let changed = array![4.0, 3.0, -2.0];
            decoder
                .bp_decoder
                .set_experiment_test_state(changed.clone(), Array1::zeros(3));
            decoder.apply_failed_leg_posterior_action(false);
            assert_eq!(decoder.bp_decoder.experiment_posterior_ratios(), changed);
            assert_eq!(decoder.failed_leg_posterior_action_count(), 0);

            // All three SGAM legs fail. The BP failure and the terminal leg
            // cause no action: only boundaries before legs two and three do.
            let failed = decoder.decode_detailed(array![1, 0, 0].view());
            assert!(!failed.success);
            assert_eq!(decoder.failed_leg_posterior_action_count(), 2);
            assert_eq!(decoder.executed_leg_count(), Some(3));
            // Every stage succeeds on the next shot; neither prior failures nor
            // a successful preceding leg should trigger a posterior action.
            let successful = decoder.decode_detailed(array![0, 0, 0].view());
            assert!(successful.success);
            assert_eq!(successful.candidate_count, 4);
            assert_eq!(decoder.failed_leg_posterior_action_count(), 0);
        }
    }

    #[test]
    fn failed_leg_actions_preserve_gamma_draws_and_first_leg() {
        let mut baseline = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 29, 1),
            Arc::new(short_diversity_config()),
        );
        let (_, expected) = baseline.decode_detailed_with_gamma_trace(array![1, 0, 0].view(), 7);
        for action in [
            FailedLegPosteriorAction::Reset,
            FailedLegPosteriorAction::Reflect,
        ] {
            let mut config = short_diversity_config();
            config.failed_leg_posterior_action = action;
            let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
                impossible_check_matrix(),
                min_sum_config(array![0.1, 0.2, 0.3], 29, 1),
                Arc::new(config),
            );
            let (_, actual) = decoder.decode_detailed_with_gamma_trace(array![1, 0, 0].view(), 7);
            assert_eq!(actual.leg_start_anchors, expected.leg_start_anchors);
            assert_eq!(actual.updates.len(), expected.updates.len());
            for (left, right) in actual.updates.iter().zip(&expected.updates) {
                assert_eq!(
                    left.normalized_rms_from_anchor.to_bits(),
                    right.normalized_rms_from_anchor.to_bits()
                );
                assert_eq!(left.gamma_min.to_bits(), right.gamma_min.to_bits());
                assert_eq!(left.gamma_max.to_bits(), right.gamma_max.to_bits());
            }
        }
    }

    #[test]
    fn candidate_collection_keeps_duplicates_without_changing_stopping_or_results() {
        for (stopping, expected_count) in [
            (SgamRelayDiversityStoppingCriterion::All, 4),
            (
                SgamRelayDiversityStoppingCriterion::NConv { stop_after: 2 },
                2,
            ),
            (
                SgamRelayDiversityStoppingCriterion::NUnique { stop_after: 2 },
                4,
            ),
            (SgamRelayDiversityStoppingCriterion::PreIter, 1),
        ] {
            let config = SgamRelayDiversityDecoderConfig {
                stopping_criterion: stopping,
                deduplicate_candidates: true,
                ..short_diversity_config()
            };
            let mut plain = SgamRelayDiversityDecoder::<f64>::new(
                impossible_check_matrix(),
                min_sum_config(array![0.1, 0.2, 0.3], 9, 1),
                Arc::new(config),
            );
            let mut collecting = plain.clone();
            plain.prepare_for_shot(17);
            let expected = plain.decode_detailed(array![0, 0, 0].view());
            let (actual, candidates) =
                collecting.decode_with_candidates(array![0, 0, 0].view(), 17);
            assert_results_bit_exact(&actual, &expected);
            assert_eq!(candidates.len(), expected_count);
            assert_eq!(candidates.len(), actual.candidate_count);
            assert!(candidates
                .iter()
                .all(|candidate| *candidate == array![0, 0, 0]));
            assert_eq!(collecting.unique_candidate_count(), Some(1));
            assert_eq!(collecting.executed_leg_count(), plain.executed_leg_count());
        }
        for action in [
            FailedLegPosteriorAction::Retain,
            FailedLegPosteriorAction::Reset,
            FailedLegPosteriorAction::Reflect,
        ] {
            let mut plain = SgamRelayDiversityDecoder::<f64>::new(
                impossible_check_matrix(),
                min_sum_config(array![0.1, 0.2, 0.3], 29, 1),
                Arc::new(SgamRelayDiversityDecoderConfig {
                    failed_leg_posterior_action: action,
                    ..short_diversity_config()
                }),
            );
            let mut collecting = plain.clone();
            plain.prepare_for_shot(18);
            let expected = plain.decode_detailed(array![1, 0, 0].view());
            let (actual, candidates) =
                collecting.decode_with_candidates(array![1, 0, 0].view(), 18);
            assert_results_bit_exact(&actual, &expected);
            assert!(candidates.is_empty());
            assert_eq!(
                collecting.failed_leg_posterior_action_count(),
                plain.failed_leg_posterior_action_count()
            );
        }
    }

    #[test]
    #[should_panic(expected = "failed_leg_posterior_action must be retain")]
    fn rejects_failed_posterior_action_combined_with_root_restart() {
        SgamRelayDiversityDecoderConfig {
            posterior_restart_interval: 1,
            failed_leg_posterior_action: FailedLegPosteriorAction::Reflect,
            ..Default::default()
        }
        .validate();
    }

    #[test]
    fn q4_restarts_legs_one_five_nine_from_exact_root_posterior() {
        let mut config = short_diversity_config();
        config.posterior_restart_interval = 4;
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 3, 1),
            Arc::new(config),
        );
        let root = array![2.75, -1.25, 0.5];
        let changed = array![-4.0, 3.0, 2.0];
        decoder.root_posterior = Some(root.clone());

        for leg in 1..=9 {
            decoder
                .bp_decoder
                .set_experiment_test_state(changed.clone(), Array1::zeros(3));
            decoder.initialize_next_leg(leg);
            let actual = decoder.bp_decoder.experiment_posterior_ratios();
            if matches!(leg, 1 | 5 | 9) {
                assert_eq!(actual, root, "leg {leg} must restart from root");
            } else {
                assert_eq!(actual, changed, "leg {leg} must chain");
            }
        }
    }

    #[test]
    fn q1_restarts_every_leg_from_exact_root_posterior() {
        let mut config = short_diversity_config();
        config.posterior_restart_interval = 1;
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 5, 1),
            Arc::new(config),
        );
        let root = array![2.75, -1.25, 0.5];
        let changed = array![-4.0, 3.0, 2.0];
        decoder.root_posterior = Some(root.clone());

        for leg in 1..=4 {
            decoder
                .bp_decoder
                .set_experiment_test_state(changed.clone(), Array1::zeros(3));
            decoder.initialize_next_leg(leg);
            assert_eq!(
                decoder.bp_decoder.experiment_posterior_ratios(),
                root,
                "leg {leg} must restart from root"
            );
        }
    }

    #[test]
    fn posterior_restart_does_not_restart_gamma_rng_stream() {
        let mut restart_config = short_diversity_config();
        restart_config.posterior_restart_interval = 4;
        let mut chain = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 41, 1),
            Arc::new(short_diversity_config()),
        );
        let mut restart = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 41, 1),
            Arc::new(restart_config),
        );
        restart.root_posterior = Some(array![1.0, 2.0, 3.0]);
        chain.prepare_for_shot(13);
        restart.prepare_for_shot(13);

        for leg in 1..=6 {
            chain.initialize_next_leg(leg);
            restart.initialize_next_leg(leg);
            assert_eq!(
                chain.bp_decoder.memory_strengths().mapv(f64::to_bits),
                restart.bp_decoder.memory_strengths().mapv(f64::to_bits),
                "leg {leg} gamma draw order"
            );
        }
    }

    #[test]
    fn nunique_uses_exact_corrections_but_candidate_count_remains_raw() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]));
        let config = SgamRelayDiversityDecoderConfig {
            pre_iter: 1,
            num_sets: 3,
            set_max_iter: 1,
            stopping_criterion: SgamRelayDiversityStoppingCriterion::NUnique { stop_after: 2 },
            posterior_restart_interval: 0,
            gamma_anchor_radius_fraction: None,
            deduplicate_candidates: true,
            ..Default::default()
        };
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix,
            min_sum_config(array![0.1, 0.1, 0.1], 0, 1),
            Arc::new(config),
        );

        let result = decoder.decode_detailed(array![0, 0].view());

        assert!(result.success);
        assert_eq!(result.iterations, 4);
        assert_eq!(result.candidate_count, 4);
        assert_eq!(decoder.unique_candidate_count(), Some(1));
        assert_eq!(decoder.executed_leg_count(), Some(3));
    }

    fn synthetic_success(decoding: Array1<Bit>, quality: f64) -> DecodeResult {
        DecodeResult {
            decoded_detectors: array![0],
            posterior_ratios: Array1::zeros(decoding.len()),
            decoding,
            success: true,
            decoding_quality: quality,
            candidate_count: 1,
            iterations: 1,
            max_iter: 1,
        }
    }

    #[test]
    fn exact_unique_state_stops_on_distinct_vector_without_gating_selector() {
        let config = SgamRelayDiversityDecoderConfig {
            stopping_criterion: SgamRelayDiversityStoppingCriterion::NUnique { stop_after: 2 },
            deduplicate_candidates: true,
            ..Default::default()
        };
        let decoder = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 0, 1),
            Arc::new(config),
        );
        let mut seen = Some(HashSet::new());
        let mut raw = 0;
        let mut unique = 0;
        let first = synthetic_success(array![0, 0, 0], 3.0);
        let duplicate = synthetic_success(array![0, 0, 0], 2.0);
        let distinct = synthetic_success(array![1, 0, 0], 1.0);
        let mut selected = first.clone();

        assert!(
            SgamRelayDiversityDecoder::<f64>::record_successful_candidate(
                &mut seen,
                &first,
                &mut raw,
                &mut unique,
            )
        );
        assert!(
            !SgamRelayDiversityDecoder::<f64>::record_successful_candidate(
                &mut seen,
                &duplicate,
                &mut raw,
                &mut unique,
            )
        );
        SgamRelayDiversityDecoder::<f64>::update_selected_candidate(&mut selected, duplicate);
        assert_eq!(selected.decoding_quality, 2.0);
        assert!(!decoder.successful_leg_stops(raw, unique));

        assert!(
            SgamRelayDiversityDecoder::<f64>::record_successful_candidate(
                &mut seen,
                &distinct,
                &mut raw,
                &mut unique,
            )
        );
        SgamRelayDiversityDecoder::<f64>::update_selected_candidate(&mut selected, distinct);
        assert_eq!((raw, unique), (3, 2));
        assert_eq!(selected.decoding_quality, 1.0);
        assert!(decoder.successful_leg_stops(raw, unique));
    }

    fn failed_leg_update_count(update_interval: usize, leg_iterations: usize) -> usize {
        let mut config = short_diversity_config();
        config.pre_iter = 0;
        config.num_sets = 1;
        config.set_max_iter = leg_iterations;
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 17, update_interval),
            Arc::new(config.clone()),
        );
        decoder.prepare_for_shot(2);
        decoder.initialize_next_leg(1);
        let result = decoder.run_sgam_leg(
            array![1, 0, 0].view(),
            leg_iterations,
            config.total_iteration_cap(),
            1,
            None,
        );
        assert!(!result.success);
        decoder.bp_decoder.experiment_adaptive_gamma_update_count()
    }

    #[test]
    fn cadence_counts_only_updates_consumed_by_a_later_iteration() {
        assert_eq!(failed_leg_update_count(30, 60), 1);
        assert_eq!(failed_leg_update_count(60, 60), 0);
        assert_eq!(failed_leg_update_count(30, 30), 0);
        assert_eq!(failed_leg_update_count(30, 31), 1);
    }

    #[test]
    fn traced_decode_is_bit_exact_with_untraced_decode() {
        let config = short_diversity_config();
        let check_matrix = impossible_check_matrix();
        let min_sum = min_sum_config(array![0.1, 0.2, 0.3], 29, 1);
        let mut untraced = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix.clone(),
            min_sum.clone(),
            Arc::new(config.clone()),
        );
        let mut traced =
            SgamRelayDiversityDecoder::<f64>::new(check_matrix, min_sum, Arc::new(config));
        let detectors = array![1, 0, 0];
        untraced.prepare_for_shot(17);
        let expected = untraced.decode_detailed(detectors.view());
        let (actual, trace) = traced.decode_detailed_with_gamma_trace(detectors.view(), 17);

        assert_results_bit_exact(&actual, &expected);
        assert_eq!(trace.global_shot_id, 17);
        assert_eq!(
            trace
                .updates
                .iter()
                .map(|update| update.completed_round)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(trace.leg_terminal_rounds, vec![(1, 3), (2, 3), (3, 3)]);
        assert_eq!(trace.leg_start_pairwise_normalized_rms().len(), 3);
        assert_eq!(traced.executed_leg_count(), Some(3));
    }

    fn failed_leg_trace(
        update_interval: usize,
        leg_iterations: usize,
        anchor_fraction: Option<f64>,
    ) -> (
        SgamRelayDiversityDecoder<f64>,
        DecodeResult,
        SgamRelayGammaTrace,
    ) {
        let config = SgamRelayDiversityDecoderConfig {
            pre_iter: 0,
            num_sets: 1,
            set_max_iter: leg_iterations,
            stopping_criterion: SgamRelayDiversityStoppingCriterion::All,
            posterior_restart_interval: 0,
            gamma_anchor_radius_fraction: anchor_fraction,
            deduplicate_candidates: false,
            ..Default::default()
        };
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            impossible_check_matrix(),
            min_sum_config(array![0.1, 0.2, 0.3], 17, update_interval),
            Arc::new(config),
        );
        let (result, trace) = decoder.decode_detailed_with_gamma_trace(array![1, 0, 0].view(), 2);
        (decoder, result, trace)
    }

    #[test]
    fn gamma_trace_records_only_real_k30_and_k60_update_points() {
        let (_, k30_result, k30) = failed_leg_trace(30, 60, None);
        let (_, k60_result, k60) = failed_leg_trace(60, 60, None);

        assert!(!k30_result.success);
        assert!(!k60_result.success);
        assert_eq!(
            k30.updates
                .iter()
                .map(|update| (update.leg, update.completed_round))
                .collect::<Vec<_>>(),
            vec![(1, 30)]
        );
        assert!(k60.updates.is_empty());
        assert_eq!(k30.leg_terminal_rounds, vec![(1, 60)]);
        assert_eq!(k60.leg_terminal_rounds, vec![(1, 60)]);
    }

    #[test]
    fn anchor_trace_obeys_per_variable_post_update_bounds() {
        let (decoder, result, trace) = failed_leg_trace(30, 31, Some(0.25));
        assert!(!result.success);
        assert_eq!(trace.updates.len(), 1);
        assert_eq!(trace.updates[0].completed_round, 30);
        let anchor = trace.first_leg_start_anchor.as_ref().unwrap();
        let gamma = decoder.bp_decoder.experiment_memory_strengths_f64();
        let radius = trace.initial_gamma_width * 0.25;
        let gamma_min = decoder.bp_decoder.config.adaptive_gamma.gamma_min;
        let gamma_max = decoder.bp_decoder.config.adaptive_gamma.gamma_max;
        for (actual, anchor) in gamma.iter().zip(anchor) {
            let lower = (anchor - radius).max(gamma_min);
            let upper = (anchor + radius).min(gamma_max);
            assert!(*actual >= lower && *actual <= upper);
        }
        assert!(trace.updates[0].normalized_rms_from_anchor <= 0.25 + 1e-15);
        assert_eq!(
            trace.updates[0].gamma_min.to_bits(),
            gamma
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .to_bits()
        );
        assert_eq!(
            trace.updates[0].gamma_max.to_bits(),
            gamma
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .to_bits()
        );
    }

    #[test]
    fn trace_uses_actual_early_terminal_rounds_for_first_four_legs() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]));
        let config = SgamRelayDiversityDecoderConfig {
            pre_iter: 1,
            num_sets: 4,
            set_max_iter: 5,
            stopping_criterion: SgamRelayDiversityStoppingCriterion::All,
            posterior_restart_interval: 0,
            gamma_anchor_radius_fraction: None,
            deduplicate_candidates: false,
            ..Default::default()
        };
        let mut decoder = SgamRelayDiversityDecoder::<f64>::new(
            check_matrix,
            min_sum_config(array![0.1, 0.1, 0.1], 0, 1),
            Arc::new(config),
        );
        let (result, trace) = decoder.decode_detailed_with_gamma_trace(array![0, 0].view(), 9);

        assert!(result.success);
        assert_eq!(
            trace.leg_terminal_rounds,
            vec![(1, 1), (2, 1), (3, 1), (4, 1)]
        );
        assert_eq!(trace.leg_start_pairwise_normalized_rms().len(), 6);
        assert!(trace.updates.is_empty());
        assert_eq!(decoder.executed_leg_count(), Some(4));
    }

    #[test]
    fn anchor_is_a_post_standard_update_state_projection() {
        let adaptive_gamma = AdaptiveGammaConfig {
            enabled: true,
            pre_iter: 0,
            gamma_min: -1.0,
            gamma_max: 1.0,
            initial_gamma_min: -0.2,
            initial_gamma_max: 0.2,
            ..Default::default()
        };
        let mut decoder = MinSumBPDecoder::<f64>::new(
            impossible_check_matrix(),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.2, 0.3],
                adaptive_gamma,
                ..Default::default()
            }),
        );
        decoder.set_memory_strengths_f64(array![0.5, -0.5, 0.0]);
        let anchors = array![0.0, 0.0, 0.0];
        let radius = (0.2 - (-0.2)) * 0.25;

        decoder.project_experiment_memory_strengths_around(anchors.view(), radius);

        let projected = decoder.experiment_memory_strengths_f64();
        assert!((projected[0] - 0.1).abs() < 1e-15);
        assert!((projected[1] + 0.1).abs() < 1e-15);
        // If the same bound were applied to a target before kappa=0.5
        // damping from zero, this distinguishing example would yield 0.05.
        assert!((projected[0] - 0.05).abs() > 1e-3);
    }

    #[test]
    #[should_panic(expected = "posterior_restart_interval must be one of: 0, 1, 4")]
    fn rejects_unknown_posterior_restart_interval() {
        SgamRelayDiversityDecoderConfig {
            posterior_restart_interval: 2,
            ..Default::default()
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "nunique stopping requires deduplicate_candidates=true")]
    fn nunique_requires_exact_deduplication() {
        SgamRelayDiversityDecoderConfig {
            stopping_criterion: SgamRelayDiversityStoppingCriterion::NUnique { stop_after: 2 },
            ..Default::default()
        }
        .validate();
    }
}
