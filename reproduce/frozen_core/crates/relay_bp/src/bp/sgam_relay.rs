// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Fixed-lookahead SGAM inside the official Relay outer state machine.
//!
//! The initial stage is one memory-free BP pass.  Each later Relay leg keeps
//! the previous posterior, resets both message graphs and the lookahead cache,
//! samples a fresh shot-indexed gamma field, and runs fixed-lookahead SGAM.

// VERIFIED_MODULE: clean SGAM inner decoder with the official Relay outer state machine.

use super::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
use super::relay::StoppingCriterion;
use crate::decoder::{Bit, DecodeResult, Decoder, DecoderRunner, SparseBitMatrix};
use log::debug;
use ndarray::{Array1, ArrayView1};
use num_traits::{Bounded, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct SgamRelayDecoderConfig {
    pub pre_iter: usize,
    pub num_sets: usize,
    pub set_max_iter: usize,
    pub stopping_criterion: StoppingCriterion,
}

impl Default for SgamRelayDecoderConfig {
    fn default() -> Self {
        Self {
            pre_iter: 80,
            num_sets: 300,
            set_max_iter: 60,
            stopping_criterion: StoppingCriterion::NConv { stop_after: 5 },
        }
    }
}

impl SgamRelayDecoderConfig {
    pub fn validate(&self) {
        self.total_iteration_cap();
    }

    pub fn total_iteration_cap(&self) -> usize {
        let relay_cap = self
            .num_sets
            .checked_mul(self.set_max_iter)
            .expect("SGAM-in-Relay leg iteration budget overflow");
        self.pre_iter
            .checked_add(relay_cap)
            .expect("SGAM-in-Relay total iteration budget overflow")
    }
}

/// A Relay decoder with one ordinary-BP stage followed by adaptive SGAM legs.
#[derive(Clone)]
pub struct SgamRelayDecoder<N: PartialEq + Default + Clone + Copy> {
    bp_decoder: MinSumBPDecoder<N>,
    relay_config: Arc<SgamRelayDecoderConfig>,
}

impl<N> SgamRelayDecoder<N>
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
        relay_config: Arc<SgamRelayDecoderConfig>,
    ) -> Self {
        assert!(
            min_sum_config.adaptive_gamma.enabled,
            "SGAM-in-Relay requires adaptive gamma"
        );
        assert_eq!(
            min_sum_config.adaptive_gamma.pre_iter, 0,
            "SGAM-in-Relay owns the sole BP pre-pass; adaptive_gamma.pre_iter must be zero"
        );
        relay_config.validate();
        let bp_decoder = MinSumBPDecoder::new(check_matrix, min_sum_config);
        Self {
            bp_decoder,
            relay_config,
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
                    "SGAM-in-Relay BP stage succeeded on iteration {:?}",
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
            }

            if success {
                debug!(
                    "SGAM-in-Relay leg succeeded on iteration {:?}",
                    self.bp_decoder.current_iteration
                );
                break;
            }
        }

        self.bp_decoder.build_result(detectors, total_cap)
    }

    fn initialize_next_leg(&mut self) {
        self.bp_decoder
            .initialize_experiment_random_sgam_stage(false);
    }

    fn candidate_is_better(selected: &DecodeResult, candidate: &DecodeResult) -> bool {
        candidate.success
            && (!selected.success || candidate.decoding_quality < selected.decoding_quality)
    }

    fn prepass_stops(&self, candidate_count: usize) -> bool {
        match self.relay_config.stopping_criterion {
            StoppingCriterion::PreIter => true,
            StoppingCriterion::NConv { stop_after } => candidate_count >= stop_after,
            StoppingCriterion::All => false,
        }
    }

    fn successful_leg_stops(&self, candidate_count: usize) -> bool {
        match self.relay_config.stopping_criterion {
            StoppingCriterion::NConv { stop_after } => candidate_count >= stop_after,
            StoppingCriterion::PreIter | StoppingCriterion::All => false,
        }
    }
}

impl<N> Decoder for SgamRelayDecoder<N>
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
        let total_cap = self.relay_config.total_iteration_cap();
        let stopping_criterion = self.relay_config.stopping_criterion.clone();

        // This is the only ordinary-BP initialization and stage in a shot.
        self.bp_decoder.initialize_experiment_bp_stage();
        let mut selected = self.run_bp_stage(detectors, self.relay_config.pre_iter, total_cap);
        let mut total_iterations = selected.iterations;
        let mut candidate_count = usize::from(selected.success);

        if selected.success && self.prepass_stops(candidate_count) {
            selected.candidate_count = candidate_count;
            selected.max_iter = total_cap;
            return selected;
        }

        for _ in 0..self.relay_config.num_sets {
            // The verified MinSum transition preserves the posterior while
            // resetting C2V, V2C and lookahead state and sampling new gamma.
            self.initialize_next_leg();
            let candidate = self.run_sgam_leg(detectors, self.relay_config.set_max_iter, total_cap);
            total_iterations = total_iterations
                .checked_add(candidate.iterations)
                .expect("SGAM-in-Relay executed iteration count overflow");
            let candidate_success = candidate.success;

            if candidate_success {
                candidate_count += 1;
                if Self::candidate_is_better(&selected, &candidate) {
                    selected = candidate;
                }
            }

            let done = match stopping_criterion {
                StoppingCriterion::NConv { .. } => {
                    candidate_success && self.successful_leg_stops(candidate_count)
                }
                StoppingCriterion::PreIter | StoppingCriterion::All => false,
            };
            if done {
                break;
            }
        }

        // If no stage succeeded, `selected` is still the initial BP fallback.
        selected.iterations = total_iterations;
        selected.candidate_count = candidate_count;
        selected.max_iter = total_cap;
        selected
    }

    fn get_decoding_quality(&mut self, errors: ArrayView1<u8>) -> f64 {
        self.bp_decoder.get_decoding_quality(errors)
    }
}

impl<N> DecoderRunner for SgamRelayDecoder<N> where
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
    use rand::distributions::{Distribution, Uniform};
    use rand::SeedableRng;

    const INITIAL_GAMMA_MIN: f64 = -0.22628432386414646;
    const INITIAL_GAMMA_MAX: f64 = 0.6216020925981884;

    fn min_sum_config(error_priors: Array1<f64>, seed: u64) -> Arc<MinSumDecoderConfig> {
        let mut adaptive_gamma = super::super::min_sum::AdaptiveGammaConfig {
            enabled: true,
            pre_iter: 0,
            initial_gamma_min: INITIAL_GAMMA_MIN,
            initial_gamma_max: INITIAL_GAMMA_MAX,
            seed,
            ..Default::default()
        };
        adaptive_gamma.update_interval = 1;
        Arc::new(MinSumDecoderConfig {
            error_priors,
            alpha: Some(1.0),
            adaptive_gamma,
            ..Default::default()
        })
    }

    fn repetition_decoder(relay_config: SgamRelayDecoderConfig) -> SgamRelayDecoder<f64> {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]));
        SgamRelayDecoder::new(
            check_matrix,
            min_sum_config(array![0.1, 0.1, 0.1], 0),
            Arc::new(relay_config),
        )
    }

    fn impossible_decoder(
        relay_config: SgamRelayDecoderConfig,
        seed: u64,
    ) -> SgamRelayDecoder<f64> {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1], [1, 1]]));
        SgamRelayDecoder::new(
            check_matrix,
            min_sum_config(array![0.1, 0.2], seed),
            Arc::new(relay_config),
        )
    }

    fn shot_rng_key(mut global_shot_id: u64) -> u64 {
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xff51_afd7_ed55_8ccd);
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        global_shot_id ^ (global_shot_id >> 33)
    }

    fn expected_official_relay_gammas(seed: u64, shot: u64, count: usize) -> Array1<f64> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ shot_rng_key(shot));
        let uniform = Uniform::new(INITIAL_GAMMA_MIN, INITIAL_GAMMA_MAX);
        Array1::from_iter((0..count).map(|_| uniform.sample(&mut rng)))
    }

    fn synthetic_result(success: bool, quality: f64, tag: Bit) -> DecodeResult {
        DecodeResult {
            decoding: array![tag],
            decoded_detectors: array![tag],
            posterior_ratios: array![quality],
            success,
            decoding_quality: quality,
            candidate_count: usize::from(success),
            iterations: 1,
            max_iter: 1,
        }
    }

    #[test]
    fn defaults_match_the_frozen_relay_comparison() {
        let config = SgamRelayDecoderConfig::default();
        assert_eq!(config.pre_iter, 80);
        assert_eq!(config.num_sets, 300);
        assert_eq!(config.set_max_iter, 60);
        assert_eq!(
            config.stopping_criterion,
            StoppingCriterion::NConv { stop_after: 5 }
        );
        assert_eq!(config.total_iteration_cap(), 18_080);
    }

    #[test]
    #[should_panic(expected = "SGAM-in-Relay leg iteration budget overflow")]
    fn leg_iteration_cap_overflow_is_rejected() {
        SgamRelayDecoderConfig {
            pre_iter: 0,
            num_sets: usize::MAX,
            set_max_iter: 2,
            stopping_criterion: StoppingCriterion::All,
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "SGAM-in-Relay total iteration budget overflow")]
    fn total_iteration_cap_overflow_is_rejected() {
        SgamRelayDecoderConfig {
            pre_iter: usize::MAX,
            num_sets: 1,
            set_max_iter: 1,
            stopping_criterion: StoppingCriterion::All,
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "SGAM-in-Relay requires adaptive gamma")]
    fn constructor_rejects_disabled_adaptive_gamma() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1]]));
        let _ = SgamRelayDecoder::<f64>::new(
            check_matrix,
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.1],
                ..Default::default()
            }),
            Arc::new(SgamRelayDecoderConfig::default()),
        );
    }

    #[test]
    #[should_panic(
        expected = "SGAM-in-Relay owns the sole BP pre-pass; adaptive_gamma.pre_iter must be zero"
    )]
    fn constructor_rejects_inner_prepass() {
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![[1, 1]]));
        let mut config = (*min_sum_config(array![0.1, 0.1], 0)).clone();
        config.adaptive_gamma.pre_iter = 1;
        let _ = SgamRelayDecoder::<f64>::new(
            check_matrix,
            Arc::new(config),
            Arc::new(SgamRelayDecoderConfig::default()),
        );
    }

    #[test]
    fn ordinary_bp_runs_once_then_all_relay_legs_run() {
        let mut decoder = repetition_decoder(SgamRelayDecoderConfig {
            pre_iter: 3,
            num_sets: 2,
            set_max_iter: 4,
            stopping_criterion: StoppingCriterion::All,
        });
        let result = decoder.decode_detailed(array![0, 0].view());

        // Every successful stage takes one iteration: one BP stage plus two legs.
        assert!(result.success);
        assert_eq!(result.iterations, 3);
        assert_eq!(result.candidate_count, 3);
        assert_eq!(result.max_iter, 11);
    }

    #[test]
    fn stopping_criteria_match_official_relay_semantics() {
        let mut pre_iter = repetition_decoder(SgamRelayDecoderConfig {
            pre_iter: 3,
            num_sets: 2,
            set_max_iter: 4,
            stopping_criterion: StoppingCriterion::PreIter,
        });
        let pre_iter_result = pre_iter.decode_detailed(array![0, 0].view());
        assert_eq!(pre_iter_result.iterations, 1);
        assert_eq!(pre_iter_result.candidate_count, 1);
        assert_eq!(pre_iter_result.max_iter, 11);

        let mut nconv = repetition_decoder(SgamRelayDecoderConfig {
            pre_iter: 3,
            num_sets: 5,
            set_max_iter: 4,
            stopping_criterion: StoppingCriterion::NConv { stop_after: 2 },
        });
        let nconv_result = nconv.decode_detailed(array![0, 0].view());
        assert_eq!(nconv_result.iterations, 2);
        assert_eq!(nconv_result.candidate_count, 2);
        assert_eq!(nconv_result.max_iter, 23);
    }

    #[test]
    fn lower_prior_cost_successful_candidate_wins() {
        let failed = synthetic_result(false, f64::MAX, 0);
        let expensive = synthetic_result(true, 3.0, 1);
        let cheap = synthetic_result(true, 2.0, 0);
        let tied = synthetic_result(true, 2.0, 1);

        assert!(SgamRelayDecoder::<f64>::candidate_is_better(
            &failed, &expensive
        ));
        assert!(SgamRelayDecoder::<f64>::candidate_is_better(
            &expensive, &cheap
        ));
        assert!(!SgamRelayDecoder::<f64>::candidate_is_better(&cheap, &tied));
    }

    #[test]
    fn no_success_returns_the_initial_bp_fallback_with_total_iterations() {
        let relay_config = SgamRelayDecoderConfig {
            pre_iter: 2,
            num_sets: 2,
            set_max_iter: 3,
            stopping_criterion: StoppingCriterion::All,
        };
        let detectors = array![1, 0];

        let mut expected = impossible_decoder(relay_config.clone(), 4);
        expected.bp_decoder.initialize_experiment_bp_stage();
        let bp_fallback = expected.run_bp_stage(
            detectors.view(),
            relay_config.pre_iter,
            relay_config.total_iteration_cap(),
        );
        assert!(!bp_fallback.success);

        let mut decoder = impossible_decoder(relay_config, 4);
        let result = decoder.decode_detailed(detectors.view());
        assert!(!result.success);
        assert_eq!(result.decoding, bp_fallback.decoding);
        assert_eq!(result.decoded_detectors, bp_fallback.decoded_detectors);
        assert_eq!(result.posterior_ratios, bp_fallback.posterior_ratios);
        assert_eq!(result.iterations, 8);
        assert_eq!(result.candidate_count, 0);
        assert_eq!(result.max_iter, 8);
    }

    #[test]
    fn leg_preserves_posterior_and_resets_check_messages() {
        let relay_config = SgamRelayDecoderConfig {
            pre_iter: 1,
            num_sets: 1,
            set_max_iter: 1,
            stopping_criterion: StoppingCriterion::All,
        };
        let detectors = array![1, 0];
        let mut decoder = impossible_decoder(relay_config.clone(), 8);
        decoder.bp_decoder.initialize_experiment_bp_stage();
        let bp = decoder.run_bp_stage(
            detectors.view(),
            relay_config.pre_iter,
            relay_config.total_iteration_cap(),
        );
        assert!(!bp.success);

        decoder.initialize_next_leg();
        let after_transition = decoder
            .bp_decoder
            .build_result(detectors.view(), relay_config.total_iteration_cap());
        assert_eq!(after_transition.posterior_ratios, bp.posterior_ratios);
        assert!(decoder
            .bp_decoder
            .memory_strengths()
            .iter()
            .any(|gamma| *gamma != 0.0));
        for variable in 0..2 {
            assert_eq!(decoder.bp_decoder.experiment_check_field_f64(variable), 0.0);
        }
    }

    #[test]
    fn gamma_stream_matches_official_relay_and_is_shot_replayable() {
        let seed = 29;
        let relay_config = SgamRelayDecoderConfig {
            pre_iter: 0,
            num_sets: 1,
            set_max_iter: 0,
            stopping_criterion: StoppingCriterion::All,
        };
        let mut decoder = impossible_decoder(relay_config, seed);

        for shot in [0, 7, 8] {
            decoder.prepare_for_shot(shot);
            decoder.initialize_next_leg();
            let actual = decoder.bp_decoder.memory_strengths().clone();
            let expected = expected_official_relay_gammas(seed, shot, 2);
            assert_eq!(
                actual.mapv(f64::to_bits),
                expected.mapv(f64::to_bits),
                "shot {shot} gamma stream"
            );
        }

        decoder.prepare_for_shot(7);
        decoder.initialize_next_leg();
        let first = decoder.bp_decoder.memory_strengths().clone();
        decoder.prepare_for_shot(7);
        decoder.initialize_next_leg();
        assert_eq!(decoder.bp_decoder.memory_strengths(), &first);

        decoder.prepare_for_shot(8);
        decoder.initialize_next_leg();
        assert_ne!(decoder.bp_decoder.memory_strengths(), &first);

        decoder.prepare_for_shot(7);
        let expected_three_legs = expected_official_relay_gammas(seed, 7, 6);
        for leg in 0..3 {
            decoder.initialize_next_leg();
            for variable in 0..2 {
                assert_eq!(
                    decoder.bp_decoder.memory_strengths()[variable].to_bits(),
                    expected_three_legs[2 * leg + variable].to_bits(),
                    "leg {leg}, variable {variable}"
                );
            }
        }
    }

    #[test]
    fn pre_iter_criterion_runs_every_leg_when_the_bp_stage_fails() {
        let relay_config = SgamRelayDecoderConfig {
            pre_iter: 2,
            num_sets: 2,
            set_max_iter: 3,
            stopping_criterion: StoppingCriterion::PreIter,
        };
        let mut decoder = impossible_decoder(relay_config, 17);

        let result = decoder.decode_detailed(array![1, 0].view());

        assert!(!result.success);
        assert_eq!(result.candidate_count, 0);
        assert_eq!(result.iterations, 8);
        assert_eq!(result.max_iter, 8);
    }

    #[test]
    fn sgam_leg_uses_lookahead_updates_but_skips_terminal_update() {
        let relay_config = SgamRelayDecoderConfig {
            pre_iter: 0,
            num_sets: 1,
            set_max_iter: 2,
            stopping_criterion: StoppingCriterion::All,
        };
        // The XOR of these three check rows is zero, so this odd syndrome is
        // impossible.  Unlike duplicated contradictory checks, its first
        // check fields do not cancel, which makes the gamma update observable.
        let check_matrix = Arc::new(SparseBitMatrix::from_dense(array![
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 1]
        ]));
        let build = || {
            SgamRelayDecoder::<f64>::new(
                check_matrix.clone(),
                min_sum_config(array![0.1, 0.2, 0.3], 13),
                Arc::new(relay_config.clone()),
            )
        };
        let detectors = array![1, 0, 0];
        let mut one_iteration = build();
        one_iteration.prepare_for_shot(2);
        one_iteration.initialize_next_leg();
        let initial = one_iteration.bp_decoder.memory_strengths().clone();
        let one =
            one_iteration.run_sgam_leg(detectors.view(), 1, relay_config.total_iteration_cap());
        assert!(!one.success);
        assert_eq!(one_iteration.bp_decoder.memory_strengths(), &initial);

        let mut two_iterations = build();
        two_iterations.prepare_for_shot(2);
        two_iterations.initialize_next_leg();
        assert_eq!(two_iterations.bp_decoder.memory_strengths(), &initial);
        let two =
            two_iterations.run_sgam_leg(detectors.view(), 2, relay_config.total_iteration_cap());
        assert!(!two.success);
        assert_ne!(two_iterations.bp_decoder.memory_strengths(), &initial);
    }

    fn cadence_decoder(
        relay_config: SgamRelayDecoderConfig,
        update_interval: usize,
    ) -> SgamRelayDecoder<f64> {
        let mut decoder = impossible_decoder(relay_config, 13);
        Arc::make_mut(&mut decoder.bp_decoder.config)
            .adaptive_gamma
            .update_interval = update_interval;
        decoder
    }

    #[test]
    fn cadence_boundary_fixed_gamma_for_each_screen_leg_cap() {
        for leg_cap in [20, 30, 60, 120, 240] {
            let config = SgamRelayDecoderConfig {
                pre_iter: 80,
                num_sets: 18_000 / leg_cap,
                set_max_iter: leg_cap,
                stopping_criterion: StoppingCriterion::NConv { stop_after: 5 },
            };
            let total_cap = config.total_iteration_cap();
            let mut decoder = cadence_decoder(config, leg_cap);
            decoder.prepare_for_shot(1024);
            decoder.initialize_next_leg();
            let initial_gamma = decoder.bp_decoder.memory_strengths().clone();

            let result = decoder.run_sgam_leg(array![1, 0].view(), leg_cap, total_cap);

            assert!(!result.success);
            assert_eq!(result.iterations, leg_cap);
            assert_eq!(
                decoder.bp_decoder.experiment_adaptive_gamma_update_count(),
                0
            );
            assert_eq!(decoder.bp_decoder.memory_strengths(), &initial_gamma);
        }
    }

    #[test]
    fn cadence_boundary_updates_at_30_45_and_60_only_before_another_iteration() {
        // A prefix ending at K must not update: no subsequent iteration can
        // consume the new gamma. Extending it by one step exposes the first
        // update. In particular K30 and K45 each update once in a 60-step leg,
        // but their first non-terminal update boundaries are different.
        for (interval, leg_cap, expected_updates) in [
            (30, 30, 0),
            (30, 31, 1),
            (30, 45, 1),
            (30, 60, 1),
            (45, 31, 0),
            (45, 45, 0),
            (45, 46, 1),
            (45, 60, 1),
            (60, 60, 0),
            (60, 61, 1),
            (60, 120, 1),
            (60, 121, 2),
            (60, 240, 3),
        ] {
            let config = SgamRelayDecoderConfig {
                pre_iter: 0,
                num_sets: 1,
                set_max_iter: leg_cap,
                stopping_criterion: StoppingCriterion::All,
            };
            let mut decoder = cadence_decoder(config, interval);
            decoder.initialize_next_leg();
            let result = decoder.run_sgam_leg(array![1, 0].view(), leg_cap, leg_cap);

            assert!(!result.success);
            assert_eq!(result.iterations, leg_cap);
            assert_eq!(
                decoder.bp_decoder.experiment_adaptive_gamma_update_count(),
                expected_updates,
                "K={interval}, L={leg_cap}"
            );
        }
    }

    #[test]
    fn cadence_boundary_success_skips_updates_even_on_a_scheduled_boundary() {
        // K=1 schedules an update after every failed non-terminal iteration.
        // Here each stage succeeds at iteration one, before its iteration cap.
        let mut decoder = repetition_decoder(SgamRelayDecoderConfig {
            pre_iter: 80,
            num_sets: 300,
            set_max_iter: 60,
            stopping_criterion: StoppingCriterion::NConv { stop_after: 5 },
        });
        let result = decoder.decode_detailed(array![0, 0].view());

        assert!(result.success);
        assert_eq!(result.iterations, 5);
        assert_eq!(result.candidate_count, 5);
        assert_eq!(result.max_iter, 18_080);
        assert_eq!(
            decoder.bp_decoder.experiment_adaptive_gamma_update_count(),
            0
        );
    }

    #[test]
    fn cadence_boundary_total_cap_includes_bp_and_clock_restarts_each_leg() {
        for (leg_cap, updates_per_leg) in [(20, 1), (30, 1), (60, 3), (120, 7), (240, 15)] {
            let num_sets = 18_000 / leg_cap;
            let config = SgamRelayDecoderConfig {
                pre_iter: 80,
                num_sets,
                set_max_iter: leg_cap,
                stopping_criterion: StoppingCriterion::NConv { stop_after: 5 },
            };
            // Zero LLRs stay exactly zero even on this inconsistent syndrome.
            // This isolates long-run scheduling from unbounded-message
            // divergence on an unsatisfiable synthetic graph.
            let mut bp_config = (*min_sum_config(array![0.5, 0.5], 13)).clone();
            bp_config.adaptive_gamma.update_interval = 15;
            let mut decoder = SgamRelayDecoder::<f64>::new(
                Arc::new(SparseBitMatrix::from_dense(array![[1, 1], [1, 1]])),
                Arc::new(bp_config),
                Arc::new(config),
            );
            let result = decoder.decode_detailed(array![1, 0].view());

            // The contradictory syndrome cannot converge, so every stage
            // exhausts its budget. K=15 does not divide the BP80 prefix or
            // L20; a global cadence would produce different update counts.
            assert!(!result.success);
            assert_eq!(result.candidate_count, 0);
            assert_eq!(result.iterations, 18_080);
            assert_eq!(result.max_iter, 18_080);
            assert_eq!(decoder.bp_decoder.current_iteration, leg_cap);
            assert_eq!(
                decoder.bp_decoder.experiment_adaptive_gamma_update_count(),
                num_sets * updates_per_leg,
                "L={leg_cap}, R={num_sets}"
            );
        }
    }
}
