// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use super::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
use crate::decoder::{Bit, SparseBitMatrix};
use crate::decoder::{DecodeResult, Decoder, DecoderRunner};
use log::debug;

use ndarray::{Array1, Array2, ArrayView1};
use num_traits::{Bounded, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;
//use std::string;
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use std::sync::Arc;

#[derive(Clone, PartialEq, Debug)]
pub enum StoppingCriterion {
    PreIter,
    NConv { stop_after: usize },
    All,
}

impl Default for StoppingCriterion {
    fn default() -> StoppingCriterion {
        StoppingCriterion::NConv { stop_after: 1 }
    }
}

#[derive(Clone, Debug)]
pub struct RelayDecoderConfig {
    pub pre_iter: usize,
    pub num_sets: usize,
    pub set_max_iter: usize,
    pub gamma_dist_interval: (f64, f64),
    pub explicit_gammas: Option<Array2<f64>>,
    pub stopping_criterion: StoppingCriterion,
    pub logging: bool,
    pub logging_path: String,
    pub seed: u64,
}

impl Default for RelayDecoderConfig {
    fn default() -> Self {
        Self {
            pre_iter: 80,
            num_sets: 300,
            set_max_iter: 60,
            gamma_dist_interval: (-0.24, 0.66),
            explicit_gammas: None,
            stopping_criterion: StoppingCriterion::default(),
            logging: false,
            logging_path: "tmp/relay_logging.out".to_string(),
            seed: 0,
        }
    }
}

impl RelayDecoderConfig {
    pub fn validate_explicit_gammas(&self, num_variables: usize) -> Result<(), String> {
        if let Some(gammas) = &self.explicit_gammas {
            if gammas.nrows() == 0 {
                return Err("explicit_gammas must contain at least one row".to_string());
            }
            if gammas.ncols() != num_variables {
                return Err(format!(
                    "explicit_gammas must have {num_variables} columns, got {}",
                    gammas.ncols()
                ));
            }
            if !gammas.iter().all(|gamma| gamma.is_finite()) {
                return Err("explicit_gammas must contain only finite values".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct PosteriorUpdateState {
    rng_std: rand::rngs::StdRng,
    uniform: rand::distributions::Uniform<f64>,
}

/// An ensemble decoder which controls an inner BP min-sum decoder.
#[derive(Clone)]
pub struct RelayDecoder<N: PartialEq + Default + Clone + Copy> {
    bp_decoder: MinSumBPDecoder<N>,
    relay_config: Arc<RelayDecoderConfig>,
    posterior_update_state: PosteriorUpdateState,
    sets_iter: Array1<usize>,
    sets_conv: Array1<bool>,
    sets_best: Array1<bool>,
    num_executed_sets: usize,
}

impl<N> RelayDecoder<N>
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
        mut min_sum_config: Arc<MinSumDecoderConfig>,
        relay_config: Arc<RelayDecoderConfig>,
    ) -> RelayDecoder<N> {
        assert!(
            !min_sum_config.adaptive_gamma.enabled,
            "adaptive gamma is supported only by the standalone SGAM decoder"
        );
        relay_config
            .validate_explicit_gammas(check_matrix.cols())
            .expect("invalid Relay gamma configuration");
        // None means a memory-free initial stage, not disabled memory in every leg.
        if min_sum_config.gamma0.is_none() {
            Arc::make_mut(&mut min_sum_config).gamma0 = Some(0.0);
        }
        if relay_config.logging {
            let log_line = format!(
                "# pre_iter: {}: sets: {} set_max_iter: {}\n\
                # gamma_distribution: {:?} # set_idx, num_iter, converged, unique_best_solution\n",
                relay_config.pre_iter,
                relay_config.num_sets,
                relay_config.set_max_iter,
                relay_config.gamma_dist_interval,
            );
            if let Some(parent) = Path::new(&relay_config.logging_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .expect("Unable to create Relay logging directory.");
                }
            }
            let mut file = File::create(&relay_config.logging_path)
                .expect("Unable to create file for logging.");
            file.write_all(log_line.as_bytes())
                .expect("Unable to write Relay logging data.");
        }

        // Create logging variables if applicable
        let (sets_iter, sets_conv, sets_best);
        if relay_config.logging {
            sets_iter = Array1::<usize>::zeros(relay_config.num_sets + 1);
            sets_conv = Array1::<bool>::from_elem(relay_config.num_sets + 1, false);
            sets_best = Array1::<bool>::from_elem(relay_config.num_sets + 1, false);
        } else {
            sets_iter = Array1::<usize>::zeros(1);
            sets_conv = Array1::<bool>::from_elem(1, false);
            sets_best = Array1::<bool>::from_elem(1, false);
        }

        // The actual number of sets Relay ran, depends on the stopping criterion
        let num_executed_sets = 0;

        let bp_decoder = MinSumBPDecoder::new(check_matrix, min_sum_config);

        let posterior_update_state = Self::init_dismem_state(&relay_config);

        RelayDecoder {
            bp_decoder,
            relay_config,
            posterior_update_state,
            sets_iter,
            sets_conv,
            sets_best,
            num_executed_sets,
        }
    }

    fn init_dismem_state(relay_config: &RelayDecoderConfig) -> PosteriorUpdateState {
        let rng_std: rand::prelude::StdRng = rand::rngs::StdRng::seed_from_u64(relay_config.seed);
        let low = relay_config.gamma_dist_interval.0;
        let high = relay_config.gamma_dist_interval.1;
        let uniform: rand::distributions::Uniform<f64> = Uniform::new(low, high);
        PosteriorUpdateState { rng_std, uniform }
    }

    // VERIFIED_MODULE: global-shot-indexed reseeding for the Relay gamma RNG stream.
    fn shot_rng_key(mut global_shot_id: u64) -> u64 {
        // MurmurHash3's bijective fmix64 finalizer keeps shot 0 on the legacy seed
        // while separating every other global shot id.
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xff51_afd7_ed55_8ccd);
        global_shot_id ^= global_shot_id >> 33;
        global_shot_id = global_shot_id.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        global_shot_id ^ (global_shot_id >> 33)
    }

    fn reseed_for_shot(&mut self, global_shot_id: u64) {
        let shot_key = Self::shot_rng_key(global_shot_id);
        let seed = self.relay_config.seed;
        self.posterior_update_state.rng_std = rand::rngs::StdRng::seed_from_u64(seed ^ shot_key);
    }

    fn init_next_set(&mut self, set_idx: usize) {
        let mut gammas = Array1::zeros(self.check_matrix().cols());
        if let Some(explicit_gammas) = self.relay_config.explicit_gammas.as_ref() {
            let gammas_num_sets = explicit_gammas.shape()[0];
            for (i, gamma_ref) in gammas.iter_mut().enumerate() {
                *gamma_ref = *explicit_gammas
                    .get(((set_idx - 1) % gammas_num_sets, i))
                    .expect("index within explicit_gammas bounds");
            }
            self.bp_decoder.set_memory_strengths_f64(gammas);
            return;
        }
        for gamma in gammas.iter_mut() {
            *gamma = self
                .posterior_update_state
                .uniform
                .sample(&mut self.posterior_update_state.rng_std);
        }
        self.bp_decoder.set_memory_strengths_f64(gammas);
    }

    /// Decode with the inner decoder
    fn decode_inner(&mut self, detectors: ArrayView1<Bit>, max_iter: usize) -> DecodeResult {
        for _ in 0..max_iter {
            self.bp_decoder.run_iteration(detectors);
            self.bp_decoder.current_iteration += 1;
            let decoded_detectors = self.bp_decoder.compute_decoded_detectors();
            let success = self
                .bp_decoder
                .check_convergence(detectors, decoded_detectors.view());

            // If we have converged may now exit
            if success {
                debug!(
                    "Succeeded on iteration {:?}",
                    self.bp_decoder.current_iteration
                );
                break;
            }
        }

        self.bp_decoder.build_result(detectors, max_iter)
    }

    fn write_log(&mut self, file: File) {
        let mut buf_writer = BufWriter::new(file);
        for set in 0..self.num_executed_sets {
            let log_line = format!(
                "{}, {}, {}, {}\n",
                set as i32 - 1,
                self.sets_iter[set],
                self.sets_conv[set] as u8,
                self.sets_best[set] as u8
            );
            buf_writer
                .write_all(log_line.as_bytes())
                .expect("Unable to write Relay logging data.");
        }
        buf_writer
            .flush()
            .expect("Unable to write Relay logging data.");
    }
}

impl<N> Decoder for RelayDecoder<N>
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
        self.reseed_for_shot(global_shot_id);
    }

    fn check_matrix(&self) -> Arc<SparseBitMatrix> {
        self.bp_decoder.check_matrix()
    }

    fn log_prior_ratios(&mut self) -> Array1<f64> {
        self.bp_decoder.log_prior_ratios()
    }

    fn decode_detailed(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult {
        // Initialization
        let mut num_conv = 0;
        let mut min_pm = f64::MAX;
        let mut num_sets_best = 0;
        let mut best_set_idx = 0;
        let mut total_iterations: usize = 0;
        self.num_executed_sets = 0;
        if self.relay_config.logging {
            self.sets_iter.fill(0);
            self.sets_conv.fill(false);
            self.sets_best.fill(false);
        }
        let stopping_criterion = self.relay_config.stopping_criterion.clone();

        // First Mem-BP
        self.bp_decoder.initialize_decoder();
        let mut result = self.decode_inner(detectors, self.relay_config.pre_iter);
        self.num_executed_sets = 1;

        // Create logging variables and log first set if applicable
        if self.relay_config.logging {
            self.sets_iter[0] = result.iterations;
            self.sets_conv[0] = result.success;
        }

        // Check early stopping criteria
        if result.success {
            num_conv += 1;
            min_pm = result.decoding_quality;
            num_sets_best += 1;

            let mut done = false;
            if stopping_criterion == StoppingCriterion::PreIter {
                done = true;
            } else if let StoppingCriterion::NConv { stop_after } = stopping_criterion {
                if num_conv >= stop_after {
                    done = true;
                }
            }
            // If stopping criterion has been met: Log (if applicable) and return
            if done {
                result.candidate_count = num_conv;
                if self.relay_config.logging {
                    self.sets_best[0] = true;
                    let file = OpenOptions::new()
                        .append(true)
                        .open(&self.relay_config.logging_path)
                        .unwrap();
                    self.write_log(file);
                }
                return result;
            }
        }

        // Init and loop over all Relay sets
        total_iterations += result.iterations;
        for set in 1..=self.relay_config.num_sets {
            // Do not completely initialize decoder as we wish to relay
            // posterior marginals with new memory strengths.
            self.init_next_set(set);
            self.bp_decoder.current_iteration = 0;
            self.bp_decoder.initialize_check_to_variable();
            self.bp_decoder.initialize_variable_to_check();
            let temp_result = self.decode_inner(detectors, self.relay_config.set_max_iter);
            let temp_success = temp_result.success;

            self.num_executed_sets += 1;
            total_iterations += temp_result.iterations;
            if self.relay_config.logging {
                self.sets_conv[set] = temp_success;
                self.sets_iter[set] = temp_result.iterations;
            }
            if temp_success {
                num_conv += 1;
                let pm = temp_result.decoding_quality;
                if pm == min_pm {
                    // Count how often we found the best solution
                    num_sets_best += 1;
                }
                if pm < min_pm {
                    // Found a new best solution
                    num_sets_best = 1;
                    best_set_idx = set;
                    min_pm = pm;
                    result = temp_result;
                }
            }
            let done = match &stopping_criterion {
                StoppingCriterion::NConv { stop_after } => temp_success && num_conv >= *stop_after,
                StoppingCriterion::PreIter | StoppingCriterion::All => false,
            };
            if done {
                break;
            }
        }
        result.iterations = total_iterations;
        result.candidate_count = num_conv;

        // Rest of the function is just logging
        if self.relay_config.logging {
            if num_sets_best == 1 {
                self.sets_best[best_set_idx] = true;
            }
            let file = OpenOptions::new()
                .append(true)
                .open(&self.relay_config.logging_path)
                .unwrap();
            self.write_log(file);
        }

        result
    }

    fn get_decoding_quality(&mut self, errors: ArrayView1<u8>) -> f64 {
        self.bp_decoder.get_decoding_quality(errors)
    }
}

impl<N> DecoderRunner for RelayDecoder<N> where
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

    use crate::bipartite_graph::{BipartiteGraph, SparseBipartiteGraph};
    use env_logger;
    use ndarray::prelude::*;

    use crate::dem::DetectorErrorModel;
    use crate::utilities::test::get_test_data_path;
    use ndarray::Array2;
    use ndarray_npy::read_npy;

    fn init() {
        let _ = env_logger::builder().is_test(true).try_init();
    }

    #[test]
    fn explicit_gammas_are_validated_before_constructing_a_decoder() {
        let check_matrix = Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1]]));
        for gammas in [
            Array2::zeros((0, 2)),
            Array2::zeros((1, 3)),
            array![[f64::NAN, 0.1]],
            array![[0.1, f64::INFINITY]],
        ] {
            let relay_config = Arc::new(RelayDecoderConfig {
                explicit_gammas: Some(gammas),
                ..Default::default()
            });
            let check_matrix = check_matrix.clone();
            let result = std::panic::catch_unwind(move || {
                RelayDecoder::<f64>::new(
                    check_matrix,
                    Arc::new(MinSumDecoderConfig {
                        error_priors: array![0.1, 0.2],
                        ..Default::default()
                    }),
                    relay_config,
                )
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn absent_initial_gamma_keeps_memory_active_in_relay_legs() {
        let check_matrix = Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1], [1, 1]]));
        let build = |gamma0, gamma| {
            RelayDecoder::<f64>::new(
                check_matrix.clone(),
                Arc::new(MinSumDecoderConfig {
                    error_priors: array![0.01, 0.2],
                    gamma0,
                    ..Default::default()
                }),
                Arc::new(RelayDecoderConfig {
                    pre_iter: 1,
                    num_sets: 2,
                    set_max_iter: 2,
                    explicit_gammas: Some(Array2::from_elem((1, 2), gamma)),
                    stopping_criterion: StoppingCriterion::All,
                    ..Default::default()
                }),
            )
        };
        let detectors = array![0, 1];
        let mut without_gamma = build(None, -0.2);
        let mut zero_gamma = build(Some(0.0), -0.2);
        let mut changed_gamma = build(None, 0.6);
        without_gamma.decode_detailed(detectors.view());
        zero_gamma.decode_detailed(detectors.view());
        changed_gamma.decode_detailed(detectors.view());
        assert_eq!(
            without_gamma.bp_decoder.experiment_posterior_ratios(),
            zero_gamma.bp_decoder.experiment_posterior_ratios()
        );
        assert_ne!(
            without_gamma.bp_decoder.experiment_posterior_ratios(),
            changed_gamma.bp_decoder.experiment_posterior_ratios()
        );
    }

    #[test]
    fn logging_records_current_shot_only_and_failed_stage_iterations() {
        for stopping_criterion in [StoppingCriterion::default(), StoppingCriterion::All] {
            let log_path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/decoder-fixes-20260910/relay")
                .join(format!("logging-{}.out", std::process::id()));
            let mut decoder = RelayDecoder::<f64>::new(
                Arc::new(SparseBipartiteGraph::from_dense(array![[1, 1], [1, 1]])),
                Arc::new(MinSumDecoderConfig {
                    error_priors: array![0.01, 0.2],
                    gamma0: Some(0.1),
                    ..Default::default()
                }),
                Arc::new(RelayDecoderConfig {
                    pre_iter: 1,
                    num_sets: 2,
                    set_max_iter: 3,
                    stopping_criterion: stopping_criterion.clone(),
                    logging: true,
                    logging_path: log_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }),
            );
            assert!(decoder.decode_detailed(array![1, 1].view()).success);
            let failed = decoder.decode_detailed(array![0, 1].view());
            assert!(!failed.success);
            assert_eq!(failed.iterations, 7);
            let contents = std::fs::read_to_string(log_path).unwrap();
            let rows: Vec<_> = contents
                .lines()
                .filter(|line| !line.starts_with('#'))
                .collect();
            if stopping_criterion == StoppingCriterion::All {
                assert_eq!(rows.len(), 6);
                assert!(rows[..3]
                    .iter()
                    .all(|row| row.split(", ").nth(2) == Some("1")));
            } else {
                assert_eq!(rows.len(), 4);
                assert_eq!(rows[0], "-1, 1, 1, 1");
            }
            assert_eq!(
                &rows[rows.len() - 3..],
                ["-1, 1, 0, 0", "0, 3, 0, 0", "1, 3, 0, 0"]
            );
        }
    }

    // Basic test where Relay is called but only runs 1 BP iteration
    #[test]
    fn min_sum_decode_repetition_code() {
        init();

        // Build 3, 2 qubit repetition code with weight 2 checks
        let check_matrix = array![[1, 1, 0], [0, 1, 1],];

        let check_matrix: SparseBipartiteGraph<_> = SparseBipartiteGraph::from_dense(check_matrix);
        let check_matrix_arc = Arc::new(check_matrix);

        let iterations = 10;
        let bp_config = MinSumDecoderConfig {
            error_priors: array![0.003, 0.003, 0.003],
            max_iter: iterations,
            alpha: Some(1.),
            gamma0: None,
            ..Default::default()
        };
        let bp_config_arc = Arc::new(bp_config);

        let relay_config = RelayDecoderConfig {
            pre_iter: iterations,
            num_sets: 0,
            set_max_iter: 150,
            stopping_criterion: StoppingCriterion::PreIter,
            explicit_gammas: None,
            ..Default::default()
        };
        let relay_config_arc = Arc::new(relay_config);

        let mut decoder: RelayDecoder<f32> =
            RelayDecoder::new(check_matrix_arc, bp_config_arc, relay_config_arc);

        let error = array![0, 0, 0];
        let detectors: Array1<Bit> = array![0, 0];

        let result = decoder.decode_detailed(detectors.view());

        assert_eq!(result.decoding, error);
        assert_eq!(result.decoded_detectors, detectors);
        assert_eq!(result.max_iter, iterations);
        assert!(result.success);

        let error = array![1, 0, 0];
        let detectors: Array1<Bit> = array![1, 0];

        let result = decoder.decode_detailed(detectors.view());

        assert_eq!(result.decoding, error);
        assert_eq!(result.decoded_detectors, detectors);
        assert_eq!(result.max_iter, iterations);
        assert!(result.success);

        let error = array![0, 1, 0];
        let detectors: Array1<Bit> = array![1, 1];

        let result = decoder.decode_detailed(detectors.view());

        assert_eq!(result.decoding, error);
        assert_eq!(result.decoded_detectors, detectors);
        assert_eq!(result.max_iter, iterations);
        assert!(result.success);

        let error = array![0, 0, 1];
        let detectors: Array1<Bit> = array![0, 1];

        let result = decoder.decode_detailed(detectors.view());

        assert_eq!(result.decoding, error);
        assert_eq!(result.decoded_detectors, detectors);
        assert_eq!(result.max_iter, iterations);
        assert!(result.success);
    }

    #[test]
    fn explicit_gammas_start_from_first_row() {
        init();

        let check_matrix = array![[1, 1, 0], [0, 1, 1],];
        let check_matrix: SparseBipartiteGraph<_> = SparseBipartiteGraph::from_dense(check_matrix);
        let check_matrix_arc = Arc::new(check_matrix);
        let bp_config = MinSumDecoderConfig {
            error_priors: array![0.003, 0.003, 0.003],
            gamma0: Some(0.1),
            ..Default::default()
        };
        let explicit_gammas = array![[0.11, 0.12, 0.13], [0.21, 0.22, 0.23],];
        let relay_config = RelayDecoderConfig {
            num_sets: 2,
            explicit_gammas: Some(explicit_gammas),
            ..Default::default()
        };
        let mut decoder: RelayDecoder<f64> = RelayDecoder::new(
            check_matrix_arc,
            Arc::new(bp_config),
            Arc::new(relay_config),
        );

        decoder.init_next_set(1);
        assert_eq!(
            decoder.bp_decoder.memory_strengths(),
            array![0.11, 0.12, 0.13]
        );

        decoder.init_next_set(2);
        assert_eq!(
            decoder.bp_decoder.memory_strengths(),
            array![0.21, 0.22, 0.23]
        );
    }

    #[test]
    fn shot_indexed_reseed_is_repeatable_and_preserves_shot_zero() {
        init();

        fn rng_snapshot(decoder: &mut RelayDecoder<f64>) -> u64 {
            decoder
                .posterior_update_state
                .uniform
                .sample(&mut decoder.posterior_update_state.rng_std)
                .to_bits()
        }

        let check_matrix = SparseBipartiteGraph::from_dense(array![[1, 1, 1, 1]]);
        let bp_config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1, 0.1, 0.1],
            gamma0: Some(0.15),
            ..Default::default()
        };
        let relay_config = RelayDecoderConfig {
            pre_iter: 0,
            num_sets: 1,
            set_max_iter: 0,
            stopping_criterion: StoppingCriterion::All,
            seed: 29,
            ..Default::default()
        };
        let build = || {
            RelayDecoder::<f64>::new(
                Arc::new(check_matrix.clone()),
                Arc::new(bp_config.clone()),
                Arc::new(relay_config.clone()),
            )
        };

        let mut legacy_streams = build();
        let legacy_snapshot = rng_snapshot(&mut legacy_streams);
        let mut indexed_streams = build();
        indexed_streams.prepare_for_shot(0);
        assert_eq!(rng_snapshot(&mut indexed_streams), legacy_snapshot);
        indexed_streams.prepare_for_shot(7);
        let shot_seven_snapshot = rng_snapshot(&mut indexed_streams);
        indexed_streams.prepare_for_shot(7);
        assert_eq!(rng_snapshot(&mut indexed_streams), shot_seven_snapshot);
        indexed_streams.prepare_for_shot(8);
        let shot_eight_snapshot = rng_snapshot(&mut indexed_streams);
        assert_ne!(shot_seven_snapshot, shot_eight_snapshot);

        let mut legacy = build();
        legacy.init_next_set(1);
        let legacy_gammas = legacy.bp_decoder.memory_strengths().clone();

        let mut indexed = build();
        indexed.prepare_for_shot(0);
        indexed.init_next_set(1);
        assert_eq!(indexed.bp_decoder.memory_strengths(), &legacy_gammas);

        indexed.prepare_for_shot(7);
        indexed.init_next_set(1);
        let shot_seven = indexed.bp_decoder.memory_strengths().clone();
        indexed.prepare_for_shot(7);
        indexed.init_next_set(1);
        assert_eq!(indexed.bp_decoder.memory_strengths(), &shot_seven);

        indexed.prepare_for_shot(8);
        indexed.init_next_set(1);
        assert_ne!(indexed.bp_decoder.memory_strengths(), &shot_seven);
    }

    #[test]
    fn relay_preserves_initial_invalid_fallback() {
        init();

        let check_matrix = array![[1], [1]];
        let check_matrix: SparseBipartiteGraph<_> = SparseBipartiteGraph::from_dense(check_matrix);
        let bp_config = MinSumDecoderConfig {
            error_priors: array![0.9],
            gamma0: Some(0.15),
            ..Default::default()
        };
        let relay_config = RelayDecoderConfig {
            pre_iter: 0,
            num_sets: 1,
            set_max_iter: 3,
            explicit_gammas: Some(array![[0.2]]),
            stopping_criterion: StoppingCriterion::All,
            ..Default::default()
        };
        let mut decoder: RelayDecoder<f64> = RelayDecoder::new(
            Arc::new(check_matrix),
            Arc::new(bp_config),
            Arc::new(relay_config),
        );

        let result = decoder.decode_detailed(array![1, 0].view());

        assert!(!result.success);
        assert_eq!(result.decoding, array![1]);
        assert_eq!(result.decoded_detectors, array![1, 1]);
        assert_eq!(result.iterations, 3);
        assert_eq!(result.max_iter, 0);
        assert_eq!(result.candidate_count, 0);
    }

    #[test]
    fn dmem_random_fields_advance_persistently_and_reproduce_from_seed() {
        init();

        let check_matrix = array![[1, 1, 0], [0, 1, 1]];
        let check_matrix: SparseBipartiteGraph<_> = SparseBipartiteGraph::from_dense(check_matrix);
        let bp_config = Arc::new(MinSumDecoderConfig {
            error_priors: array![0.1, 0.1, 0.1],
            ..Default::default()
        });
        let relay_config = Arc::new(RelayDecoderConfig {
            num_sets: 1,
            gamma_dist_interval: (-0.22628432386414646, 0.6216020925981884),
            seed: 0,
            ..Default::default()
        });
        let mut first: RelayDecoder<f64> = RelayDecoder::new(
            Arc::new(check_matrix.clone()),
            bp_config.clone(),
            relay_config.clone(),
        );
        first.init_next_set(1);
        let first_field = first.bp_decoder.memory_strengths().clone();
        first.init_next_set(1);
        let second_field = first.bp_decoder.memory_strengths().clone();

        let mut replay: RelayDecoder<f64> =
            RelayDecoder::new(Arc::new(check_matrix), bp_config, relay_config);
        replay.init_next_set(1);

        assert_ne!(first_field, second_field);
        assert_eq!(first_field, *replay.bp_decoder.memory_strengths());
    }

    // Basic test where Relay runs 40 sets
    #[test]
    fn decode_144_12_12() {
        let resources = get_test_data_path();
        let code_144_12_12 =
            DetectorErrorModel::load(resources.join("144_12_12")).expect("Unable to load the code");
        let detectors_144_12_12: Array2<Bit> =
            read_npy(resources.join("144_12_12_detectors.npy")).expect("Unable to open file");
        let bp_config_144_12_12 = MinSumDecoderConfig {
            error_priors: code_144_12_12.error_priors,
            max_iter: 200,
            alpha: None,
            gamma0: Some(0.9),
            ..Default::default()
        };
        let relay_config = RelayDecoderConfig::default();
        let check_matrix = Arc::new(code_144_12_12.detector_error_matrix);
        let bp_config = Arc::new(bp_config_144_12_12);
        let config = Arc::new(relay_config);
        let mut decoder_144_12_12: RelayDecoder<f64> =
            RelayDecoder::new(check_matrix, bp_config, config);
        let num_errors = 100;
        let detectors_slice = detectors_144_12_12.slice(s![..num_errors, ..]);
        let results = decoder_144_12_12.par_decode_detailed_batch(detectors_slice);

        // All should pass for Relay.
        assert!(
            results.iter().map(|x| x.success as usize).sum::<usize>()
                == (detectors_slice.shape()[0])
        );

        assert_eq!(results[0].decoding.len(), 8785);
    }

    // Basic test where Relay runs 40 sets
    #[test]
    fn decode_144_12_12_int() {
        let resources = get_test_data_path();
        let code_144_12_12 =
            DetectorErrorModel::load(resources.join("144_12_12")).expect("Unable to load the code");
        let detectors_144_12_12: Array2<Bit> =
            read_npy(resources.join("144_12_12_detectors.npy")).expect("Unable to open file");

        let bits = 16;
        let scale = 8.0;

        let bp_config_144_12_12 = MinSumDecoderConfig {
            error_priors: code_144_12_12.error_priors,
            max_iter: 200,
            alpha: None,
            gamma0: Some(0.9),
            max_data_value: Some(((1 << bits) - 1) as f64),
            data_scale_value: Some(scale),
            ..Default::default()
        };
        let relay_config = RelayDecoderConfig {
            ..Default::default()
        };
        let check_matrix = Arc::new(code_144_12_12.detector_error_matrix);
        let bp_config = Arc::new(bp_config_144_12_12);
        let config = Arc::new(relay_config);
        let mut decoder_144_12_12: RelayDecoder<isize> =
            RelayDecoder::new(check_matrix, bp_config, config);
        let num_errors = 100;
        let detectors_slice = detectors_144_12_12.slice(s![..num_errors, ..]);
        let results = decoder_144_12_12.par_decode_detailed_batch(detectors_slice);

        // All should pass for Relay.
        assert!(
            results.iter().map(|x| x.success as usize).sum::<usize>()
                == (detectors_slice.shape()[0])
        );

        assert_eq!(results[0].decoding.len(), 8785);
    }
}
