// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use crate::bipartite_graph::SparseBipartiteGraph;
use ndarray::{stack, Array1, Array2, ArrayView1, ArrayView2, Axis};

use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use serde::{Deserialize, Serialize};
use std::fmt::Debug;

pub type Bit = u8;
pub type SparseBitMatrix = SparseBipartiteGraph<Bit>;

use dyn_clone::DynClone;

use std::sync::Arc;

pub trait Mod2Mul<Rhs = Self> {
    type Output;

    // Required method
    fn mul_mod2(&self, rhs: Rhs) -> Self::Output;
}

impl Mod2Mul<&Array1<Bit>> for SparseBitMatrix {
    type Output = Array1<Bit>;

    fn mul_mod2(&self, rhs: &Array1<Bit>) -> Self::Output {
        let mut detectors_u8 = self * rhs;
        detectors_u8.map_inplace(|x| *x %= 2);
        detectors_u8
    }
}

pub trait Decoder: DynClone + Sync {
    fn check_matrix(&self) -> Arc<SparseBitMatrix>;
    fn log_prior_ratios(&mut self) -> Array1<f64>;
    fn prepare_for_shot(&mut self, _global_shot_id: u64) {}
    /// Decode a single input problem
    fn decode(&mut self, detectors: ArrayView1<Bit>) -> Array1<Bit> {
        self.decode_detailed(detectors).decoding
    }
    fn decode_detailed(&mut self, detectors: ArrayView1<Bit>) -> DecodeResult;
    /// Optional task-specific diagnostic from the most recent detailed decode.
    fn unique_candidate_count(&self) -> Option<usize> {
        None
    }
    /// Optional count of Relay legs actually executed by the most recent detailed decode.
    fn executed_leg_count(&self) -> Option<usize> {
        None
    }
    /// Decode a batch using shot ids starting at zero.
    /// Use the indexed variant when splitting a larger batch.
    fn decode_batch(&mut self, detectors: ArrayView2<Bit>) -> Array2<Bit> {
        self.decode_batch_indexed(detectors, 0)
    }

    fn decode_batch_indexed(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
    ) -> Array2<Bit> {
        validate_shot_range(shot_offset, detectors.nrows());
        let mut decoder = dyn_clone::clone_box(self);
        stack_rows(
            detectors
                .axis_iter(Axis(0))
                .enumerate()
                .map(|(index, row)| {
                    decoder.prepare_for_shot(shot_offset + index as u64);
                    decoder.decode(row)
                })
                .collect(),
            self.check_matrix().cols(),
        )
    }

    fn decode_detailed_batch(&mut self, detectors: ArrayView2<Bit>) -> Vec<DecodeResult> {
        self.decode_detailed_batch_indexed(detectors, 0)
    }

    fn decode_detailed_batch_indexed(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
    ) -> Vec<DecodeResult> {
        validate_shot_range(shot_offset, detectors.nrows());
        let mut decoder = dyn_clone::clone_box(self);
        detectors
            .axis_iter(Axis(0))
            .enumerate()
            .map(|(index, row)| {
                decoder.prepare_for_shot(shot_offset + index as u64);
                decoder.decode_detailed(row)
            })
            .collect()
    }
    // Compute detectors from errors
    fn get_detectors(&self, errors: ArrayView1<Bit>) -> Array1<Bit> {
        self.check_matrix().mul_mod2(&errors.to_owned())
    }

    fn get_detectors_batch(&self, errors: ArrayView2<Bit>) -> Array2<Bit> {
        let check_matrix = self.check_matrix();
        let detectors: Vec<Array1<Bit>> = errors
            .axis_iter(Axis(0))
            .map(|row| check_matrix.mul_mod2(&row.to_owned()))
            .collect();
        stack(
            Axis(0),
            &detectors.iter().map(|a| a.view()).collect::<Vec<_>>(),
        )
        .unwrap()
    }

    fn get_decoding_quality(&mut self, errors: ArrayView1<u8>) -> f64 {
        let log_prior_ratios = self.log_prior_ratios();
        let mut decoding_quality: f64 = 0.0;
        for i in 0..errors.len() {
            if errors[i] == 1 && f64::is_finite(log_prior_ratios[i]) {
                decoding_quality += log_prior_ratios[i];
            }
        }
        decoding_quality
    }
}

dyn_clone::clone_trait_object!(Decoder);

/// Check the complete range before decoding so overflow cannot leave a partial batch.
pub(crate) fn validate_shot_range(shot_offset: u64, rows: usize) {
    if rows > 0 {
        let last_row = u64::try_from(rows - 1).expect("batch row count exceeds u64");
        shot_offset
            .checked_add(last_row)
            .expect("shot_offset plus batch rows exceeds u64");
    }
}

pub(crate) fn stack_rows(rows: Vec<Array1<Bit>>, columns: usize) -> Array2<Bit> {
    if rows.is_empty() {
        return Array2::zeros((0, columns));
    }
    stack(
        Axis(0),
        &rows.iter().map(|row| row.view()).collect::<Vec<_>>(),
    )
    .unwrap()
}

/// Shared traversal for every physical and observable batch entry point.
/// The original decoder is unchanged; only shot-indexed clones execute work.
pub(crate) fn map_shots<D, R, F>(
    decoder: &D,
    inputs: ArrayView2<Bit>,
    shot_offset: u64,
    parallel: bool,
    progress_bar: bool,
    leave_progress_bar_on_finish: bool,
    decode: F,
) -> Vec<R>
where
    D: DecoderRunner,
    R: Send,
    F: Fn(&mut D, ArrayView1<Bit>) -> R + Sync,
{
    validate_shot_range(shot_offset, inputs.nrows());
    let progress = if progress_bar {
        let progress = ProgressBar::new(inputs.nrows() as u64);
        progress.set_style(decoder.get_progress_bar_style());
        progress
    } else {
        ProgressBar::hidden()
    };
    let decode_row = |decoder: &mut D, index: usize, row| {
        decoder.prepare_for_shot(shot_offset + index as u64);
        let result = decode(decoder, row);
        progress.inc(1);
        result
    };
    let results = if parallel {
        inputs
            .axis_iter(Axis(0))
            .into_par_iter()
            .enumerate()
            .map(|(index, row)| decode_row(&mut decoder.clone(), index, row))
            .collect()
    } else {
        let mut decoder = decoder.clone();
        inputs
            .axis_iter(Axis(0))
            .enumerate()
            .map(|(index, row)| decode_row(&mut decoder, index, row))
            .collect()
    };
    if leave_progress_bar_on_finish {
        progress.finish();
    } else {
        progress.finish_and_clear();
    }
    results
}

fn batch_progress_style() -> ProgressStyle {
    ProgressStyle::default_bar().template("{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} ({per_sec}, {eta})").unwrap()
}

pub trait DecoderRunner: Decoder + Clone + Sync {
    fn decode_detailed_batch_with_options(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<DecodeResult> {
        map_shots(
            self,
            detectors,
            shot_offset,
            parallel,
            progress_bar,
            leave_progress_bar_on_finish,
            |decoder, row| decoder.decode_detailed(row),
        )
    }

    fn decode_batch_with_options(
        &mut self,
        detectors: ArrayView2<Bit>,
        shot_offset: u64,
        parallel: bool,
        progress_bar: bool,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        stack_rows(
            map_shots(
                self,
                detectors,
                shot_offset,
                parallel,
                progress_bar,
                leave_progress_bar_on_finish,
                |decoder, row| decoder.decode(row),
            ),
            self.check_matrix().cols(),
        )
    }

    fn par_decode_batch(&mut self, detectors: ArrayView2<Bit>) -> Array2<Bit> {
        self.decode_batch_with_options(detectors, 0, true, false, false)
    }

    fn par_decode_detailed_batch(&mut self, detectors: ArrayView2<Bit>) -> Vec<DecodeResult> {
        self.decode_detailed_batch_with_options(detectors, 0, true, false, false)
    }

    fn decode_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.decode_batch_with_options(detectors, 0, false, true, leave_progress_bar_on_finish)
    }

    fn decode_detailed_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<DecodeResult> {
        self.decode_detailed_batch_with_options(
            detectors,
            0,
            false,
            true,
            leave_progress_bar_on_finish,
        )
    }

    fn par_decode_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Array2<Bit> {
        self.decode_batch_with_options(detectors, 0, true, true, leave_progress_bar_on_finish)
    }

    fn par_decode_detailed_batch_progress_bar(
        &mut self,
        detectors: ArrayView2<Bit>,
        leave_progress_bar_on_finish: bool,
    ) -> Vec<DecodeResult> {
        self.decode_detailed_batch_with_options(
            detectors,
            0,
            true,
            true,
            leave_progress_bar_on_finish,
        )
    }

    fn get_progress_bar_style(&self) -> ProgressStyle {
        batch_progress_style()
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DecodeResult {
    pub decoding: Array1<Bit>,
    pub decoded_detectors: Array1<Bit>,
    pub posterior_ratios: Array1<f64>,
    pub success: bool,
    pub decoding_quality: f64,
    pub candidate_count: usize,
    pub iterations: usize,
    pub max_iter: usize,
}
