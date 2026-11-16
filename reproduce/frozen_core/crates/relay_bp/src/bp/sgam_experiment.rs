// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Frozen state machines for the p=0.004 six-way SGAM experiment.
//!
//! This module is intentionally separate from the maintained decoder.  It
//! expresses historical and current algorithms without adding modes to the
//! production SGAM constructor.

// VERIFIED_MODULE: frozen six-way SGAM experiment state machines and budgets.

use super::min_sum::{AdaptiveGammaConfig, MinSumBPDecoder, MinSumDecoderConfig};
use crate::decoder::{Bit, DecodeResult, Decoder, DecoderRunner, SparseBitMatrix};
use ndarray::{Array1, ArrayView1};
use num_traits::{Bounded, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;
use std::sync::Arc;

pub const PERIODIC_GAMMA_INIT: f64 = 0.07924326371955448;
pub const PERIODIC_GAMMA_DELTA: f64 = 0.25;
pub const PERIODIC_GAMMA_PERIOD: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SgamExperimentVariant {
    LegacyNoLookahead,
    LegacyLookahead,
    NewNoBpPeriod4,
    NewBp80Period4,
    NewBp80RelayRandom,
    NewLegacyWarmRelayRandom,
}

impl SgamExperimentVariant {
    pub const NAMES: [&'static str; 6] = [
        "legacy_no_lookahead",
        "legacy_lookahead",
        "new_no_bp_period4",
        "new_bp80_period4",
        "new_bp80_relay_random",
        "new_legacy_warm_relay_random",
    ];

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "legacy_no_lookahead" => Some(Self::LegacyNoLookahead),
            "legacy_lookahead" => Some(Self::LegacyLookahead),
            "new_no_bp_period4" => Some(Self::NewNoBpPeriod4),
            "new_bp80_period4" => Some(Self::NewBp80Period4),
            "new_bp80_relay_random" => Some(Self::NewBp80RelayRandom),
            "new_legacy_warm_relay_random" => Some(Self::NewLegacyWarmRelayRandom),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    fn has_warm_stage(self) -> bool {
        matches!(
            self,
            Self::LegacyLookahead
                | Self::NewBp80Period4
                | Self::NewBp80RelayRandom
                | Self::NewLegacyWarmRelayRandom
        )
    }
}

#[derive(Clone, Debug)]
pub struct SgamExperimentConfig {
    pub variant: SgamExperimentVariant,
    /// Iteration cap for the main SGAM or Relay-random leg.
    pub max_iter: usize,
    /// Warm-stage cap. It is additional to `max_iter`.
    pub pre_iter: usize,
    pub alpha: f64,
    pub seed: u64,
}

impl SgamExperimentConfig {
    pub fn validate(&self) {
        assert!(
            self.max_iter > 0,
            "SGAM experiment max_iter must be positive"
        );
        assert!(
            self.alpha.is_finite() && self.alpha != 0.0,
            "SGAM experiment alpha must be finite and non-zero"
        );
        if self.variant.has_warm_stage() {
            assert!(
                self.pre_iter > 0,
                "warm-stage SGAM experiment variants require pre_iter > 0"
            );
            self.pre_iter
                .checked_add(self.max_iter)
                .expect("SGAM experiment total iteration budget overflow");
        } else {
            assert_eq!(
                self.pre_iter, 0,
                "single-stage SGAM experiment variants require pre_iter = 0"
            );
        }
    }

    pub fn total_iteration_cap(&self) -> usize {
        self.pre_iter + self.max_iter
    }

    fn main_iteration_cap(&self) -> usize {
        self.max_iter
    }
}

/// Six-way SGAM comparison decoder.  The production SGAM API is not affected.
#[derive(Clone)]
pub struct SgamExperimentDecoder<N: PartialEq + Default + Clone + Copy> {
    bp_decoder: MinSumBPDecoder<N>,
    experiment: Arc<SgamExperimentConfig>,
}

impl<N> SgamExperimentDecoder<N>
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
        error_priors: Array1<f64>,
        experiment: Arc<SgamExperimentConfig>,
    ) -> Self {
        experiment.validate();
        let adaptive_gamma = AdaptiveGammaConfig {
            enabled: true,
            pre_iter: 0,
            seed: experiment.seed,
            ..Default::default()
        };
        let min_sum_config = MinSumDecoderConfig {
            error_priors,
            max_iter: experiment.main_iteration_cap(),
            alpha: Some(experiment.alpha),
            adaptive_gamma,
            ..Default::default()
        };
        let bp_decoder = MinSumBPDecoder::new(check_matrix, Arc::new(min_sum_config));
        Self {
            bp_decoder,
            experiment,
        }
    }

    fn initialize_period4(&mut self, reset_posterior: bool) {
        self.bp_decoder.initialize_experiment_periodic_sgam_stage(
            PERIODIC_GAMMA_INIT,
            PERIODIC_GAMMA_DELTA,
            PERIODIC_GAMMA_PERIOD,
            reset_posterior,
        );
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
                break;
            }
        }
        self.bp_decoder.build_result(detectors, total_cap)
    }

    fn run_sgam_stage(
        &mut self,
        detectors: ArrayView1<Bit>,
        max_iter: usize,
        lookahead: bool,
        total_cap: usize,
    ) -> DecodeResult {
        for iteration in 0..max_iter {
            self.bp_decoder.run_iteration(detectors);
            self.bp_decoder.current_iteration += 1;
            let decoded_detectors = self.bp_decoder.compute_decoded_detectors();
            let success = self
                .bp_decoder
                .check_convergence(detectors, decoded_detectors.view());
            let has_next_iteration = iteration + 1 < max_iter;
            if !success && has_next_iteration {
                if lookahead {
                    self.bp_decoder.prepare_adaptive_gamma_lookahead(detectors);
                    self.bp_decoder
                        .update_adaptive_gamma_lookahead_field(detectors, decoded_detectors.view());
                } else {
                    self.bp_decoder
                        .update_adaptive_gamma_current_field(detectors, decoded_detectors.view());
                }
            }
            if success {
                break;
            }
        }
        self.bp_decoder.build_result(detectors, total_cap)
    }

    fn decode_legacy_relay_lookahead(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult {
        let total_cap = self.experiment.total_iteration_cap();
        self.initialize_period4(true);
        let pre_iter = self.experiment.pre_iter;
        let mut selected = self.run_sgam_stage(detectors, pre_iter, true, total_cap);
        let prepass_iterations = selected.iterations;
        let mut candidate_count = usize::from(selected.success);

        // Historical one-leg Relay semantics: a valid warm-stage candidate is
        // retained, but the random leg still runs and the lower-prior-cost valid
        // candidate wins.  The RNG is indexed by shot for partition invariance.
        self.bp_decoder
            .initialize_experiment_random_sgam_stage(false);
        let max_iter = self.experiment.main_iteration_cap();
        let leg = self.run_sgam_stage(detectors, max_iter, true, total_cap);
        candidate_count += usize::from(leg.success);
        if leg.success && (!selected.success || leg.decoding_quality < selected.decoding_quality) {
            selected = leg;
        }
        selected.iterations = prepass_iterations + self.bp_decoder.current_iteration;
        selected.candidate_count = candidate_count;
        selected.max_iter = total_cap;
        selected
    }

    fn decode_two_stage(
        &mut self,
        detectors: ArrayView1<Bit>,
        adaptive_warm: bool,
        random_main: bool,
    ) -> DecodeResult {
        let total_cap = self.experiment.total_iteration_cap();
        let pre_iter = self.experiment.pre_iter;
        if adaptive_warm {
            self.initialize_period4(true);
        } else {
            self.bp_decoder.initialize_experiment_bp_stage();
        }
        let warm = if adaptive_warm {
            self.run_sgam_stage(detectors, pre_iter, true, total_cap)
        } else {
            self.run_bp_stage(detectors, pre_iter, total_cap)
        };
        if warm.success {
            return warm;
        }
        let warm_iterations = warm.iterations;
        if random_main {
            self.bp_decoder
                .initialize_experiment_random_sgam_stage(false);
        } else {
            self.initialize_period4(false);
        }
        let max_iter = self.experiment.main_iteration_cap();
        let mut result = self.run_sgam_stage(detectors, max_iter, true, total_cap);
        result.iterations += warm_iterations;
        result
    }
}

impl<N> Decoder for SgamExperimentDecoder<N>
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
        let total_cap = self.experiment.total_iteration_cap();
        match self.experiment.variant {
            SgamExperimentVariant::LegacyNoLookahead => {
                self.initialize_period4(true);
                let max_iter = self.experiment.main_iteration_cap();
                self.run_sgam_stage(detectors, max_iter, false, total_cap)
            }
            SgamExperimentVariant::LegacyLookahead => self.decode_legacy_relay_lookahead(detectors),
            SgamExperimentVariant::NewNoBpPeriod4 => {
                self.initialize_period4(true);
                let max_iter = self.experiment.main_iteration_cap();
                self.run_sgam_stage(detectors, max_iter, true, total_cap)
            }
            SgamExperimentVariant::NewBp80Period4 => self.decode_two_stage(detectors, false, false),
            SgamExperimentVariant::NewBp80RelayRandom => {
                self.decode_two_stage(detectors, false, true)
            }
            SgamExperimentVariant::NewLegacyWarmRelayRandom => {
                self.decode_two_stage(detectors, true, true)
            }
        }
    }
}

impl<N> DecoderRunner for SgamExperimentDecoder<N> where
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
    use ndarray::array;

    fn decoder(variant: SgamExperimentVariant, pre_iter: usize) -> SgamExperimentDecoder<f64> {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1], [0, 1]]));
        SgamExperimentDecoder::new(
            check_matrix,
            array![0.1, 0.1],
            Arc::new(SgamExperimentConfig {
                variant,
                max_iter: 3,
                pre_iter,
                alpha: 1.0,
                seed: 0,
            }),
        )
    }

    #[test]
    fn variant_names_parse_strictly() {
        for name in SgamExperimentVariant::NAMES {
            assert_eq!(SgamExperimentVariant::parse(name).unwrap().name(), name);
        }
        assert!(SgamExperimentVariant::parse("legacy-lookahead").is_none());
    }

    #[test]
    fn iteration_caps_include_the_additional_warm_stage() {
        let single = decoder(SgamExperimentVariant::NewNoBpPeriod4, 0);
        assert_eq!(single.experiment.total_iteration_cap(), 3);
        let warm = decoder(SgamExperimentVariant::NewBp80Period4, 2);
        assert_eq!(warm.experiment.total_iteration_cap(), 5);
        assert_eq!(warm.experiment.main_iteration_cap(), 3);
    }

    #[test]
    #[should_panic(expected = "single-stage SGAM experiment variants require pre_iter = 0")]
    fn single_stage_rejects_a_warm_budget() {
        let _ = decoder(SgamExperimentVariant::LegacyNoLookahead, 1);
    }

    #[test]
    fn all_six_variants_return_results_with_the_frozen_cap() {
        for variant in [
            SgamExperimentVariant::LegacyNoLookahead,
            SgamExperimentVariant::LegacyLookahead,
            SgamExperimentVariant::NewNoBpPeriod4,
            SgamExperimentVariant::NewBp80Period4,
            SgamExperimentVariant::NewBp80RelayRandom,
            SgamExperimentVariant::NewLegacyWarmRelayRandom,
        ] {
            let pre_iter = usize::from(variant.has_warm_stage()) * 2;
            let mut decoder = decoder(variant, pre_iter);
            decoder.prepare_for_shot(7);
            let result = decoder.decode_detailed(array![1, 0].view());
            assert_eq!(result.max_iter, if pre_iter == 0 { 3 } else { 5 });
            assert!(result.iterations <= result.max_iter);
        }
    }

    #[test]
    fn indexed_random_variants_are_replayable() {
        let mut first = decoder(SgamExperimentVariant::NewBp80RelayRandom, 2);
        let mut second = first.clone();
        first.prepare_for_shot(91);
        second.prepare_for_shot(91);
        let first_result = first.decode_detailed(array![1, 0].view());
        let second_result = second.decode_detailed(array![1, 0].view());
        assert_eq!(first_result.decoding, second_result.decoding);
        assert_eq!(first_result.iterations, second_result.iterations);
        assert_eq!(first_result.success, second_result.success);
    }

    #[test]
    fn legacy_and_fixed_lookahead_updates_use_different_check_fields() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]));
        let mut legacy = SgamExperimentDecoder::<f64>::new(
            check_matrix,
            array![0.1, 0.1, 0.1],
            Arc::new(SgamExperimentConfig {
                variant: SgamExperimentVariant::LegacyNoLookahead,
                max_iter: 3,
                pre_iter: 0,
                alpha: 1.0,
                seed: 0,
            }),
        );
        let mut lookahead = legacy.clone();
        legacy.initialize_period4(true);
        lookahead.initialize_period4(true);
        let detectors = array![1, 0];
        legacy.bp_decoder.run_iteration(detectors.view());
        lookahead.bp_decoder.run_iteration(detectors.view());
        let current_field = legacy.bp_decoder.experiment_check_field_f64(0);

        // Freeze an asymmetric posterior/decision so the next V2C and next
        // check field are observably different from the current field.
        let posterior = array![2.75, -1.25, 0.5];
        let decoding = array![0, 1, 0];
        legacy
            .bp_decoder
            .set_experiment_test_state(posterior.clone(), decoding.clone());
        lookahead
            .bp_decoder
            .set_experiment_test_state(posterior, decoding);
        lookahead
            .bp_decoder
            .prepare_adaptive_gamma_lookahead(detectors.view());
        let next_field = lookahead.bp_decoder.experiment_check_field_f64(0);
        assert_ne!(current_field.to_bits(), next_field.to_bits());

        legacy
            .bp_decoder
            .update_adaptive_gamma_current_field(detectors.view(), array![0, 0].view());
        lookahead
            .bp_decoder
            .update_adaptive_gamma_lookahead_field(detectors.view(), array![0, 0].view());
        assert_ne!(
            legacy.bp_decoder.memory_strengths()[0].to_bits(),
            lookahead.bp_decoder.memory_strengths()[0].to_bits()
        );
    }
}

/// A standalone experimental family. Unlike Relay, invalid outputs always come
/// from the final main iteration; a valid BP warm start returns immediately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandaloneFamily {
    Bp,
    Mem,
    Dmem,
    Sgam,
}

impl StandaloneFamily {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "bp" => Some(Self::Bp),
            "mem" => Some(Self::Mem),
            "dmem" => Some(Self::Dmem),
            "sgam" => Some(Self::Sgam),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StandaloneExperimentConfig {
    pub family: StandaloneFamily,
    pub total_iter: usize,
    pub pre_iter: usize,
    pub alpha: f64,
    pub gamma0: f64,
    pub adaptive_gamma: AdaptiveGammaConfig,
}

impl StandaloneExperimentConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.total_iter == 0 || self.pre_iter >= self.total_iter {
            return Err("require total_iter > pre_iter >= 0".into());
        }
        if self.family == StandaloneFamily::Bp && self.pre_iter != 0 {
            return Err("ordinary BP requires pre_iter=0".into());
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || !self.gamma0.is_finite() {
            return Err("alpha must be finite and positive; gamma0 must be finite".into());
        }
        if !self.adaptive_gamma.enabled || self.adaptive_gamma.pre_iter != 0 {
            return Err("standalone experiment owns its sole BP warm stage".into());
        }
        Ok(())
    }
}

/// The sole successful candidate, when present, is exactly `result`, including
/// its terminal posterior. Stage 0 is the BP warm stage and stage 1 the main.
pub struct StandaloneExperimentResult {
    pub fixed_mask: Vec<bool>,
    pub fixed_values: Vec<Bit>,
    pub result: DecodeResult,
    pub prepass_iterations: usize,
    pub main_iterations: usize,
    pub gamma_updates: usize,
    pub candidate_stage: Option<usize>,
}

pub struct StandaloneExperimentDecoder {
    bp: MinSumBPDecoder<f64>,
    config: StandaloneExperimentConfig,
}

impl StandaloneExperimentDecoder {
    pub fn new(
        matrix: Arc<SparseBitMatrix>,
        priors: Array1<f64>,
        config: StandaloneExperimentConfig,
    ) -> Self {
        config
            .validate()
            .expect("invalid standalone experiment config");
        config.adaptive_gamma.validate();
        let bp = MinSumBPDecoder::new(
            matrix,
            Arc::new(MinSumDecoderConfig {
                error_priors: priors,
                max_iter: config.total_iter,
                alpha: Some(config.alpha),
                adaptive_gamma: config.adaptive_gamma.clone(),
                ..Default::default()
            }),
        );
        Self { bp, config }
    }

    fn stage(
        &mut self,
        detectors: ArrayView1<Bit>,
        cap: usize,
        adaptive: bool,
    ) -> (DecodeResult, usize) {
        let mut updates = 0;
        for local in 0..cap {
            self.bp.run_iteration(detectors);
            self.bp.current_iteration += 1;
            let decoded = self.bp.compute_decoded_detectors();
            if self.bp.check_convergence(detectors, decoded.view()) {
                break;
            }
            if adaptive
                && local + 1 < cap
                && (local + 1).is_multiple_of(self.config.adaptive_gamma.update_interval)
            {
                self.bp.prepare_adaptive_gamma_lookahead(detectors);
                self.bp
                    .update_adaptive_gamma_lookahead_field(detectors, decoded.view());
                updates += 1;
            }
        }
        (
            self.bp.build_result(detectors, self.config.total_iter),
            updates,
        )
    }

    pub fn decode(
        &mut self,
        detectors: ArrayView1<Bit>,
        global_shot_id: u64,
    ) -> StandaloneExperimentResult {
        self.bp.prepare_for_shot(global_shot_id);
        self.bp.initialize_experiment_bp_stage();
        let mut prepass_iterations = 0;
        if self.config.pre_iter > 0 {
            let (result, _) = self.stage(detectors, self.config.pre_iter, false);
            prepass_iterations = result.iterations;
            if result.success {
                let (fixed_mask, fixed_values) = self.bp.exact_conditioning_metadata();
                return StandaloneExperimentResult {
                    fixed_mask,
                    fixed_values,
                    result,
                    prepass_iterations,
                    main_iterations: 0,
                    gamma_updates: 0,
                    candidate_stage: Some(0),
                };
            }
        }
        if self.config.family != StandaloneFamily::Bp {
            // Reuse the tested transition: preserve a failed warm posterior,
            // reset both edge-message graphs/cache, and draw the indexed gamma.
            self.bp
                .initialize_experiment_random_sgam_stage(self.config.pre_iter == 0);
            if self.config.family == StandaloneFamily::Mem {
                self.bp.set_memory_strengths_f64(Array1::from_elem(
                    self.bp.check_matrix().cols(),
                    self.config.gamma0,
                ));
            }
        }
        let (mut result, gamma_updates) = self.stage(
            detectors,
            self.config.total_iter - self.config.pre_iter,
            self.config.family == StandaloneFamily::Sgam,
        );
        let main_iterations = result.iterations;
        result.iterations += prepass_iterations;
        let candidate_stage = result.success.then_some(1);
        let (fixed_mask, fixed_values) = self.bp.exact_conditioning_metadata();
        StandaloneExperimentResult {
            fixed_mask,
            fixed_values,
            result,
            prepass_iterations,
            main_iterations,
            gamma_updates,
            candidate_stage,
        }
    }
}

#[cfg(test)]
mod standalone_tests {
    use super::*;
    use ndarray::array;
    fn setup(family: StandaloneFamily, pre: usize) -> StandaloneExperimentDecoder {
        let matrix = Arc::new(sprs::CsMat::new(
            (2, 2),
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1u8; 4],
        ));
        StandaloneExperimentDecoder::new(
            matrix,
            array![0.1, 0.2],
            StandaloneExperimentConfig {
                family,
                total_iter: 9,
                pre_iter: pre,
                alpha: 1.0,
                gamma0: 0.15,
                adaptive_gamma: AdaptiveGammaConfig {
                    enabled: true,
                    update_interval: 3,
                    ..Default::default()
                },
            },
        )
    }
    #[test]
    fn warm_success_has_no_main_or_controller_work() {
        for family in [
            StandaloneFamily::Mem,
            StandaloneFamily::Dmem,
            StandaloneFamily::Sgam,
        ] {
            let mut d = setup(family, 2);
            let r = d.decode(array![0, 0].view(), 7);
            assert!(r.result.success);
            assert_eq!(r.prepass_iterations, 1);
            assert_eq!(r.main_iterations, 0);
            assert_eq!(r.gamma_updates, 0);
            assert_eq!(r.candidate_stage, Some(0));
            assert_eq!(r.result.iterations, 1);
        }
    }
    #[test]
    fn failed_warm_returns_terminal_main_state_not_warm_fallback() {
        let mut d = setup(StandaloneFamily::Mem, 2);
        let mut manual = setup(StandaloneFamily::Mem, 2);
        let syndrome = array![0, 1]; // Contradictory but degree-two, no exact fixed variables.
        manual.bp.prepare_for_shot(12);
        manual.bp.initialize_experiment_bp_stage();
        let (warm, _) = manual.stage(syndrome.view(), 2, false);
        let warm_posterior = manual.bp.experiment_posterior_ratios();
        manual.bp.initialize_experiment_random_sgam_stage(false);
        assert_eq!(manual.bp.experiment_posterior_ratios(), warm_posterior);
        manual.bp.set_memory_strengths_f64(array![0.15, 0.15]);
        let (terminal, _) = manual.stage(syndrome.view(), 7, false);
        let r = d.decode(syndrome.view(), 12);
        assert!(!r.result.success);
        assert_eq!(r.candidate_stage, None);
        assert_eq!(r.result.iterations, 9);
        assert_eq!(r.prepass_iterations, 2);
        assert_eq!(r.main_iterations, 7);
        assert_eq!(r.result.posterior_ratios, terminal.posterior_ratios);
        assert_ne!(r.result.posterior_ratios, warm.posterior_ratios);
    }
    #[test]
    fn standalone_sgam_matches_maintained_cold_and_warm_and_counts_updates() {
        for pre in [0, 2] {
            let mut d = setup(StandaloneFamily::Sgam, pre);
            let c = &d.config;
            let mut adaptive = c.adaptive_gamma.clone();
            adaptive.pre_iter = pre;
            let mut reference = MinSumBPDecoder::<f64>::new(
                d.bp.check_matrix(),
                Arc::new(MinSumDecoderConfig {
                    error_priors: array![0.1, 0.2],
                    max_iter: c.total_iter - pre,
                    alpha: Some(c.alpha),
                    adaptive_gamma: adaptive,
                    ..Default::default()
                }),
            );
            reference.prepare_for_shot(41);
            let expected = reference.decode_detailed(array![0, 1].view());
            let actual = d.decode(array![0, 1].view(), 41);
            assert_eq!(actual.result.posterior_ratios, expected.posterior_ratios);
            assert_eq!(actual.result.decoding, expected.decoding);
            assert_eq!(actual.result.iterations, expected.iterations);
            assert_eq!(actual.gamma_updates, (9 - pre - 1) / 3);
        }
    }
    #[test]
    fn random_fixed_matches_sgam_without_updates_and_shot_order_is_irrelevant() {
        for pre in [0, 2] {
            let mut fixed = setup(StandaloneFamily::Dmem, pre);
            let mut adaptive = setup(StandaloneFamily::Sgam, pre);
            adaptive.config.adaptive_gamma.update_interval = 100;
            let a = fixed.decode(array![0, 1].view(), 15);
            let b = adaptive.decode(array![0, 1].view(), 15);
            assert_eq!(a.result.posterior_ratios, b.result.posterior_ratios);
            assert_eq!(b.gamma_updates, 0);
            fixed.decode(array![0, 1].view(), 900);
            let repeat = fixed.decode(array![0, 1].view(), 15);
            assert_eq!(a.result.posterior_ratios, repeat.result.posterior_ratios);
        }
    }
}
