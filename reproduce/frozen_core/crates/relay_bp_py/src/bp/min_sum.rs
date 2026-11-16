// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::sync::Arc;

use pyo3::prelude::*;

use crate::decoder::{
    get_sprs_bit_matrix_from_python, validate_batch_shot_range, DecodeResult, DynDecoder,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use relay_bp::bp::min_sum::{AdaptiveGammaConfig, MinSumBPDecoder, MinSumDecoderConfig};
use relay_bp::decoder::Bit;

macro_rules! create_bp_interface {
    ($name: ident, $type: ident) => {
        #[pyclass(extends=DynDecoder, subclass, module = "bp")]
        #[allow(dead_code)]
        pub struct $name {}

        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (check_matrix, error_priors, max_iter=200, alpha=None, gamma0=None, data_scale_value=None, max_data_value=None, int_bits=None, frac_bits=None, adaptive_gamma_enabled=false, adaptive_gamma_gamma_min=-0.296368677642675, adaptive_gamma_gamma_max=1.0723607199103, adaptive_gamma_initial_gamma_min=-0.22628432386414646, adaptive_gamma_initial_gamma_max=0.6216020925981884, adaptive_gamma_seed=0, adaptive_gamma_kappa0=0.3889158850651435, adaptive_gamma_confidence_temperature=4.336413650468335, adaptive_gamma_beta=1.0, adaptive_gamma_zeta=0.02, adaptive_gamma_target_temperature=2.7000129617108777, adaptive_gamma_denominator_delta=1e-4, sgam_pre_iter=0, adaptive_gamma_update_interval=1))]
            #[allow(clippy::missing_transmute_annotations, clippy::too_many_arguments)]
            pub fn new(
                py: Python<'_>,
                check_matrix: &Bound<'_, PyAny>,
                error_priors: &Bound<'_, PyArray1<f64>>,
                max_iter: usize,
                alpha: Option<f64>,
                gamma0: Option<f64>,
                data_scale_value: Option<f64>,
                max_data_value: Option<f64>,
                int_bits: Option<isize>,
                frac_bits: Option<isize>,
                adaptive_gamma_enabled: bool,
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
                sgam_pre_iter: usize,
                adaptive_gamma_update_interval: usize,
            ) -> PyResult<(Self, DynDecoder)> {
                let min_sum_decoder = Self {};
                // Keep the historical positional slots used by frozen protocols,
                // but reject values that this numeric implementation cannot apply.
                if int_bits.is_some() || frac_bits.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "int_bits and frac_bits require MinSumBPDecoderFixed",
                    ));
                }

                let adaptive_gamma = AdaptiveGammaConfig {
                    enabled: adaptive_gamma_enabled,
                    pre_iter: sgam_pre_iter,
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

                let config = MinSumDecoderConfig {
                    error_priors: unsafe { error_priors.as_array() }.to_owned(),
                    max_iter,
                    alpha,
                    gamma0,
                    data_scale_value,
                    max_data_value,
                    int_bits,
                    frac_bits,
                    adaptive_gamma,
                };


                let inner_decoder = MinSumBPDecoder::<$type>::new(
                    Arc::new(get_sprs_bit_matrix_from_python(py, check_matrix)?),
                    Arc::new(config),
                );

                let dyn_decoder = DynDecoder(Box::new(inner_decoder));
                Ok((min_sum_decoder, dyn_decoder))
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
                    .map(|result| DecodeResult::new(result))
                    .collect())
            }
        }
    };
}

create_bp_interface!(MinSumBPDecoderF32, f32);
create_bp_interface!(MinSumBPDecoderF64, f64);

create_bp_interface!(MinSumBPDecoderI8, i8);
create_bp_interface!(MinSumBPDecoderI16, i16);
create_bp_interface!(MinSumBPDecoderI32, i32);
create_bp_interface!(MinSumBPDecoderI64, i64);
