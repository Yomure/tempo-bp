// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use crate::decoder::{
    map_shots, stack_rows, Bit, DecodeResult, Decoder, DecoderRunner, Mod2Mul, SparseBitMatrix,
};
use serde::{Deserialize, Serialize};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use std::sync::Arc;

pub trait ObservableDecoder: Decoder {
    /// The logical action matrix of the underlying trait.
    fn observable_error_matrix(&self) -> Arc<SparseBitMatrix>;

    /// Compute the logical errors from the logical action matrix.
    fn compute_observables(&self, errors: ArrayView1<Bit>) -> Array1<Bit> {
        self.observable_error_matrix().mul_mod2(&errors.to_owned())
    }

    fn decode_observables(&mut self, detectors: ArrayView1<Bit>) -> Array1<Bit> {
        let errors = self.decode(detectors);
        self.compute_observables(errors.view())
    }
}

#[derive(Clone)]
pub struct ObservableDecoderRunner<'a> {
    decoder: Box<dyn Decoder + Send + 'a>,
    observable_error_matrix: Arc<SparseBitMatrix>,
    include_decode_result: bool,
}

impl<'a> ObservableDecoderRunner<'a> {
    pub fn new(
        decoder: Box<dyn Decoder + Send + 'a>,
        observable_error_matrix: Arc<SparseBitMatrix>,
        include_decode_result: bool,
    ) -> Self {
        ObservableDecoderRunner {
            decoder,
            observable_error_matrix,
            include_decode_result,
        }
    }

    pub fn get_decoder(&self) -> &dyn Decoder {
        self.decoder.as_ref()
    }

    pub fn get_decoder_mut(&mut self) -> &mut dyn Decoder {
        self.decoder.as_mut()
    }

    pub fn decode_observables(&mut self, detectors: ArrayView1<Bit>) -> Array1<Bit> {
        let decode_result = self.decode(detectors.view());
        self.compute_observables(decode_result.view())
    }

    pub fn decode_observables_detailed(
        &mut self,
        detectors: ArrayView1<Bit>,
    ) -> ObservableDecodeResult {
        let decode_result = self.decode_detailed(detectors.view());
        let unique_candidate_count = self.get_decoder().unique_candidate_count();
        let executed_leg_count = self.get_decoder().executed_leg_count();
        let observables = self.compute_observables(decode_result.decoding.view());

        ObservableDecodeResult {
            observables,
            converged: decode_result.success,
            iterations: decode_result.iterations,
            unique_candidate_count,
            executed_leg_count,
            true_decoding: None,
            physical_decode_result: if self.include_decode_result {
                Some(decode_result)
            } else {
                None
            },
        }
    }

    pub fn decode_observables_batch_with_options(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        let rows = map_shots(
            self,
            detectors,
            shot_offset,
            parallel,
            progress_bar,
            leave_progress_bar_on_finish,
            |decoder, row| decoder.decode_observables(row),
        );
        stack_rows(rows, self.observable_error_matrix.rows())
    }

    pub fn decode_observables_batch(&mut self, detectors: ArrayView2<Bit>) -> Array2<Bit> {
        self.decode_observables_batch_with_options(detectors, 0, false, false, false)
    }

    pub fn decode_observables_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.decode_observables_batch_with_options(
            detectors,
            0,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn par_decode_observables_batch(&mut self, detectors: ArrayView2<Bit>) -> Array2<Bit> {
        self.decode_observables_batch_with_options(detectors, 0, true, false, false)
    }

    pub fn par_decode_observables_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.decode_observables_batch_with_options(
            detectors,
            0,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn decode_observables_detailed_batch_with_options(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        map_shots(
            self,
            detectors,
            shot_offset,
            parallel,
            progress_bar,
            leave_progress_bar_on_finish,
            |decoder, row| decoder.decode_observables_detailed(row),
        )
    }

    pub fn decode_observables_detailed_batch(
        &mut self,
        detectors: ArrayView2<Bit>,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(detectors, 0, false, false, false)
    }

    pub fn decode_observables_detailed_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            0,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn par_decode_observables_detailed_batch(
        &mut self,
        detectors: ArrayView2<Bit>,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(detectors, 0, true, false, false)
    }

    pub fn par_decode_observables_detailed_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            0,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn decode_observables_detailed_batch_indexed(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            shot_offset,
            false,
            false,
            false,
        )
    }

    pub fn decode_observables_detailed_batch_indexed_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            shot_offset,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn par_decode_observables_detailed_batch_indexed(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            shot_offset,
            true,
            false,
            false,
        )
    }

    pub fn par_decode_observables_detailed_batch_indexed_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.decode_observables_detailed_batch_with_options(
            detectors,
            shot_offset,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn from_errors_decode_observables(&mut self, errors: ArrayView1<Bit>) -> Array1<Bit> {
        let detectors = self.get_detectors(errors);
        let decode_result = self.decode(detectors.view());
        self.compute_observables(decode_result.view())
    }

    pub fn from_errors_decode_observables_detailed(
        &mut self,
        errors: ArrayView1<Bit>,
    ) -> ObservableDecodeResult {
        let detectors = self.get_detectors(errors);
        let decode_result = self.decode_detailed(detectors.view());
        let unique_candidate_count = self.get_decoder().unique_candidate_count();
        let executed_leg_count = self.get_decoder().executed_leg_count();
        let true_observables = self.compute_observables(errors);
        let observables = self.compute_observables(decode_result.decoding.view());

        let error_detected: bool = true_observables != observables;
        let error_mismatch_detected: bool = errors != decode_result.decoding;
        let better_decoding_quality: bool =
            decode_result.decoding_quality < self.get_decoding_quality(errors.clone().view());

        let unconverged_no_error: bool = !error_detected && !decode_result.success;
        let better_decoding_quality_error: bool = error_detected && better_decoding_quality;
        let worse_decoding_quality_error: bool = error_detected && !better_decoding_quality;

        ObservableDecodeResult {
            observables,
            converged: decode_result.success,
            iterations: decode_result.iterations,
            unique_candidate_count,
            executed_leg_count,
            true_decoding: Some(TrueDecodingResults {
                error_detected,
                error_mismatch_detected,
                better_decoding_quality_error,
                worse_decoding_quality_error,
                unconverged_no_error,
            }),
            physical_decode_result: if self.include_decode_result {
                Some(decode_result)
            } else {
                None
            },
        }
    }

    pub fn from_errors_decode_observables_batch_with_options(
        &mut self,
        errors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        let rows = map_shots(
            self,
            errors,
            shot_offset,
            parallel,
            progress_bar,
            leave_progress_bar_on_finish,
            |decoder, row| decoder.from_errors_decode_observables(row),
        );
        stack_rows(rows, self.observable_error_matrix.rows())
    }

    pub fn from_errors_decode_observables_batch(&mut self, errors: ArrayView2<Bit>) -> Array2<Bit> {
        self.from_errors_decode_observables_batch_with_options(errors, 0, false, false, false)
    }

    pub fn from_errors_decode_observables_batch_progress_bar(
        &mut self,
        errors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.from_errors_decode_observables_batch_with_options(
            errors,
            0,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn par_from_errors_decode_observables_batch(
        &mut self,
        errors: ArrayView2<Bit>,
    ) -> Array2<Bit> {
        self.from_errors_decode_observables_batch_with_options(errors, 0, true, false, false)
    }

    pub fn par_from_errors_decode_observables_batch_progress_bar(
        &mut self,
        errors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.from_errors_decode_observables_batch_with_options(
            errors,
            0,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn from_errors_decode_observables_detailed_batch_with_options(
        &mut self,
        errors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        map_shots(
            self,
            errors,
            shot_offset,
            parallel,
            progress_bar,
            leave_progress_bar_on_finish,
            |decoder, row| decoder.from_errors_decode_observables_detailed(row),
        )
    }

    pub fn from_errors_decode_observables_detailed_batch(
        &mut self,
        errors: ArrayView2<Bit>,
    ) -> Vec<ObservableDecodeResult> {
        self.from_errors_decode_observables_detailed_batch_with_options(
            errors, 0, false, false, false,
        )
    }

    pub fn from_errors_decode_observables_detailed_batch_progress_bar(
        &mut self,
        errors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.from_errors_decode_observables_detailed_batch_with_options(
            errors,
            0,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    pub fn par_from_errors_decode_observables_detailed_batch(
        &mut self,
        errors: ArrayView2<Bit>,
    ) -> Vec<ObservableDecodeResult> {
        self.from_errors_decode_observables_detailed_batch_with_options(
            errors, 0, true, false, false,
        )
    }

    pub fn par_from_errors_decode_observables_detailed_batch_progress_bar(
        &mut self,
        errors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<ObservableDecodeResult> {
        self.from_errors_decode_observables_detailed_batch_with_options(
            errors,
            0,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }
}

impl DecoderRunner for ObservableDecoderRunner<'_> {}

impl Decoder for ObservableDecoderRunner<'_> {
    fn prepare_for_shot(&mut self, global_shot_id: u64) {
        self.get_decoder_mut().prepare_for_shot(global_shot_id);
    }

    fn check_matrix(&self) -> Arc<SparseBitMatrix> {
        self.get_decoder().check_matrix()
    }
    fn log_prior_ratios(&mut self) -> Array1<f64> {
        self.get_decoder_mut().log_prior_ratios()
    }
    fn decode_detailed(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult {
        self.get_decoder_mut().decode_detailed(detectors)
    }
    fn unique_candidate_count(&self) -> Option<usize> {
        self.get_decoder().unique_candidate_count()
    }
    fn executed_leg_count(&self) -> Option<usize> {
        self.get_decoder().executed_leg_count()
    }
    fn get_decoding_quality(&mut self, errors: ArrayView1<u8>) -> f64 {
        self.get_decoder_mut().get_decoding_quality(errors)
    }
}

impl ObservableDecoder for ObservableDecoderRunner<'_> {
    fn observable_error_matrix(&self) -> Arc<SparseBitMatrix> {
        self.observable_error_matrix.clone()
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ObservableDecodeResult {
    /// Logical observables predicted by the decoder.
    pub observables: Array1<Bit>,
    pub converged: bool,
    pub iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unique_candidate_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executed_leg_count: Option<usize>,
    pub true_decoding: Option<TrueDecodingResults>,
    pub physical_decode_result: Option<DecodeResult>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct TrueDecodingResults {
    pub error_detected: bool,
    pub error_mismatch_detected: bool,
    pub unconverged_no_error: bool,
    pub better_decoding_quality_error: bool,
    pub worse_decoding_quality_error: bool,
}

#[cfg(test)]
mod tests {

    use super::*;
    use ndarray::prelude::*;

    use crate::bipartite_graph::BipartiteGraph;
    use crate::bp::min_sum::{MinSumBPDecoder, MinSumDecoderConfig};
    use crate::bp::relay::{RelayDecoder, RelayDecoderConfig, StoppingCriterion};
    use crate::dem::DetectorErrorModel;
    use crate::utilities::test::get_test_data_path;
    use ndarray::Array2;
    use ndarray_npy::read_npy;

    fn indexed_relay_runner() -> ObservableDecoderRunner<'static> {
        let check_matrix = SparseBitMatrix::from_dense(array![[1, 1]]);
        let bp_config = MinSumDecoderConfig {
            error_priors: array![0.1, 0.1],
            gamma0: Some(0.15),
            ..Default::default()
        };
        let relay_config = RelayDecoderConfig {
            pre_iter: 1,
            num_sets: 1,
            set_max_iter: 2,
            stopping_criterion: StoppingCriterion::All,
            seed: 31,
            ..Default::default()
        };
        let decoder = RelayDecoder::<f64>::new(
            Arc::new(check_matrix),
            Arc::new(bp_config),
            Arc::new(relay_config),
        );
        let observables = SparseBitMatrix::from_dense(array![[1, 0]]);
        ObservableDecoderRunner::new(Box::new(decoder), Arc::new(observables), true)
    }

    #[test]
    fn non_experiment_serialization_omits_experiment_diagnostics() {
        let mut runner = indexed_relay_runner();
        let result = runner.decode_observables_detailed(array![0].view());

        assert_eq!(result.unique_candidate_count, None);
        assert_eq!(result.executed_leg_count, None);
        let serialized = serde_json::to_value(result).unwrap();
        assert!(serialized.get("unique_candidate_count").is_none());
        assert!(serialized.get("executed_leg_count").is_none());
    }

    #[test]
    fn detailed_detector_and_error_inputs_report_the_same_decoded_observables() {
        let check_matrix = SparseBitMatrix::from_dense(array![[1, 1, 0], [0, 1, 1]]);
        let decoder = MinSumBPDecoder::<f64>::new(
            Arc::new(check_matrix),
            Arc::new(MinSumDecoderConfig {
                error_priors: array![0.1, 0.1, 0.1],
                alpha: Some(1.0),
                ..Default::default()
            }),
        );
        let observable_matrix = SparseBitMatrix::from_dense(array![[1, 1, 1]]);
        let mut runner =
            ObservableDecoderRunner::new(Box::new(decoder), Arc::new(observable_matrix), true);

        let error_result = runner.from_errors_decode_observables_detailed(array![1, 1, 1].view());
        let detector_result = runner.decode_observables_detailed(array![0, 0].view());

        assert_eq!(error_result.observables, array![0u8]);
        assert_eq!(error_result.observables, detector_result.observables);
        assert!(error_result.true_decoding.unwrap().error_detected);
    }

    fn assert_observable_results_equal(
        actual: &[ObservableDecodeResult],
        expected: &[ObservableDecodeResult],
    ) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.observables, expected.observables);
            assert_eq!(actual.converged, expected.converged);
            assert_eq!(actual.iterations, expected.iterations);
            assert_eq!(
                actual.true_decoding.is_some(),
                expected.true_decoding.is_some()
            );
            let actual = actual.physical_decode_result.as_ref().unwrap();
            let expected = expected.physical_decode_result.as_ref().unwrap();
            assert_eq!(actual.decoding, expected.decoding);
            assert_eq!(actual.decoded_detectors, expected.decoded_detectors);
            assert_eq!(actual.success, expected.success);
            assert_eq!(actual.candidate_count, expected.candidate_count);
            assert_eq!(actual.iterations, expected.iterations);
            assert_eq!(actual.max_iter, expected.max_iter);
            assert_eq!(
                actual.decoding_quality.to_bits(),
                expected.decoding_quality.to_bits()
            );
            assert_eq!(
                actual.posterior_ratios.len(),
                expected.posterior_ratios.len()
            );
            for (actual, expected) in actual
                .posterior_ratios
                .iter()
                .zip(&expected.posterior_ratios)
            {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn indexed_relay_batch_is_serial_parallel_and_partition_invariant() {
        let detectors = array![[1], [0], [1], [1], [0], [1]];
        let shot_offset = 100;
        let mut serial_runner = indexed_relay_runner();
        let serial =
            serial_runner.decode_observables_detailed_batch_indexed(detectors.view(), shot_offset);
        let serial_followup = serial_runner.decode_observables_detailed(array![1].view());
        let fresh_followup = indexed_relay_runner().decode_observables_detailed(array![1].view());
        assert_observable_results_equal(&[serial_followup], &[fresh_followup]);

        for thread_count in [1, 2, 8] {
            let mut parallel_runner = indexed_relay_runner();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(thread_count)
                .build()
                .unwrap();
            let parallel = pool.install(|| {
                parallel_runner
                    .par_decode_observables_detailed_batch_indexed(detectors.view(), shot_offset)
            });
            assert_observable_results_equal(&parallel, &serial);
            let parallel_followup = parallel_runner.decode_observables_detailed(array![1].view());
            let fresh_followup =
                indexed_relay_runner().decode_observables_detailed(array![1].view());
            assert_observable_results_equal(&[parallel_followup], &[fresh_followup]);
        }

        let mut partitioned_runner = indexed_relay_runner();
        let mut partitioned = partitioned_runner
            .decode_observables_detailed_batch_indexed(detectors.slice(s![..3, ..]), shot_offset);
        partitioned.extend(
            partitioned_runner.decode_observables_detailed_batch_indexed(
                detectors.slice(s![3.., ..]),
                shot_offset + 3,
            ),
        );
        assert_observable_results_equal(&partitioned, &serial);
    }

    #[test]
    fn every_batch_route_preserves_shot_identity() {
        let detectors = array![[1], [1], [1], [1], [1], [1], [1], [1]];
        let errors = array![
            [1, 0],
            [1, 0],
            [1, 0],
            [1, 0],
            [1, 0],
            [1, 0],
            [1, 0],
            [1, 0]
        ];
        for offset in [0, 17] {
            let expected = indexed_relay_runner()
                .decode_observables_detailed_batch_indexed(detectors.view(), offset);
            let expected_physical: Vec<_> = expected
                .iter()
                .map(|result| result.physical_decode_result.as_ref().unwrap())
                .collect();
            // The repeated input must exercise different random fields.
            assert!(expected_physical
                .windows(2)
                .any(|pair| { pair[0].posterior_ratios != pair[1].posterior_ratios }));
            let expected_decodings = stack_rows(
                expected_physical
                    .iter()
                    .map(|result| result.decoding.clone())
                    .collect(),
                2,
            );
            let expected_observables = stack_rows(
                expected
                    .iter()
                    .map(|result| result.observables.clone())
                    .collect(),
                1,
            );
            for parallel in [false, true] {
                for progress in [false, true] {
                    let physical = indexed_relay_runner().decode_detailed_batch_with_options(
                        detectors.view(),
                        offset,
                        parallel,
                        progress,
                        false,
                    );
                    for (actual, expected) in physical.iter().zip(&expected_physical) {
                        assert_eq!(
                            serde_json::to_value(actual).unwrap(),
                            serde_json::to_value(expected).unwrap()
                        );
                    }
                    assert_eq!(
                        indexed_relay_runner().decode_batch_with_options(
                            detectors.view(),
                            offset,
                            parallel,
                            progress,
                            false,
                        ),
                        expected_decodings,
                    );
                    assert_eq!(
                        indexed_relay_runner().decode_observables_batch_with_options(
                            detectors.view(),
                            offset,
                            parallel,
                            progress,
                            false,
                        ),
                        expected_observables,
                    );
                    assert_eq!(
                        indexed_relay_runner().from_errors_decode_observables_batch_with_options(
                            errors.view(),
                            offset,
                            parallel,
                            progress,
                            false,
                        ),
                        expected_observables,
                    );
                    let from_errors = indexed_relay_runner()
                        .from_errors_decode_observables_detailed_batch_with_options(
                            errors.view(),
                            offset,
                            parallel,
                            progress,
                            false,
                        );
                    for (actual, expected) in from_errors.iter().zip(&expected) {
                        assert_eq!(actual.observables, expected.observables);
                        assert_eq!(
                            serde_json::to_value(actual.physical_decode_result.as_ref().unwrap())
                                .unwrap(),
                            serde_json::to_value(expected.physical_decode_result.as_ref().unwrap())
                                .unwrap(),
                        );
                    }
                }
            }
        }
        let expected = indexed_relay_runner().decode_detailed_batch_indexed(detectors.view(), 0);
        for results in [
            indexed_relay_runner().decode_detailed_batch(detectors.view()),
            indexed_relay_runner().par_decode_detailed_batch(detectors.view()),
        ] {
            assert_eq!(
                serde_json::to_value(results).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
        }
        let expected = indexed_relay_runner().decode_observables_batch(detectors.view());
        assert_eq!(
            indexed_relay_runner().par_decode_observables_batch(detectors.view()),
            expected
        );
        let empty = Array2::<Bit>::zeros((0, 1));
        assert_eq!(
            indexed_relay_runner().par_decode_batch(empty.view()).dim(),
            (0, 2)
        );
        assert_eq!(
            indexed_relay_runner()
                .par_decode_observables_batch(empty.view())
                .dim(),
            (0, 1)
        );
    }

    #[test]
    fn fixed_min_sum_decode_144_12_12() {
        let resources = get_test_data_path();
        let code_144_12_12 =
            DetectorErrorModel::load(resources.join("144_12_12")).expect("Unable to load the code");
        let errors_144_12_12: Array2<Bit> =
            read_npy(resources.join("144_12_12_errors.npy")).expect("Unable to open file");
        let bp_config_144_12_12 = MinSumDecoderConfig {
            error_priors: code_144_12_12.error_priors,
            alpha: Some(1.0),
            ..Default::default()
        };

        let check_matrix = Arc::new(code_144_12_12.detector_error_matrix);
        let bp_config = Arc::new(bp_config_144_12_12);
        let decoder_144_12_12: Box<MinSumBPDecoder<f64>> =
            Box::new(MinSumBPDecoder::new(check_matrix, bp_config));

        let obs_matrix = Arc::new(code_144_12_12.observable_error_matrix);
        let mut observable_decoder =
            ObservableDecoderRunner::new(decoder_144_12_12, obs_matrix, true);

        let num_errors = 100;
        let errors_slice = errors_144_12_12.slice(s![..num_errors, ..]);
        let results =
            observable_decoder.par_from_errors_decode_observables_detailed_batch(errors_slice);

        let success_count = results
            .iter()
            .map(|x| x.physical_decode_result.as_ref().unwrap().success as usize)
            .sum::<usize>();
        let mismatch_count = results
            .iter()
            .map(|x| x.true_decoding.as_ref().unwrap().error_mismatch_detected as usize)
            .sum::<usize>();
        let error_count = results
            .iter()
            .map(|x| x.true_decoding.as_ref().unwrap().error_detected as usize)
            .sum::<usize>();
        assert_eq!(success_count, 92);
        assert_eq!(mismatch_count, 97);
        assert_eq!(error_count, 8);

        assert_eq!(
            results[0].observables,
            array![1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1]
        );

        let direct_results = observable_decoder.decode_observables(
            observable_decoder
                .get_detectors(errors_144_12_12.row(0))
                .view(),
        );
        assert_eq!(results[0].observables, direct_results);

        let results2 = observable_decoder.par_decode_observables_batch(
            observable_decoder
                .get_detectors_batch(errors_144_12_12.view())
                .view(),
        );

        assert_eq!(results2.row(0), direct_results);
    }
}
