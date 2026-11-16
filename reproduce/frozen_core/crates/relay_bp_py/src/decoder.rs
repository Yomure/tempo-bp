// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

// Modified to validate and canonicalize binary matrix values at the Python boundary.

use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use pyo3::{Bound, PyResult};
use std::collections::BTreeMap;

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use relay_bp::bipartite_graph::BipartiteGraph;
use relay_bp::decoder::{
    Bit, DecodeResult as DecodeResultInner, Decoder as DecoderInner, SparseBitMatrix,
};

pub(crate) fn validate_batch_shot_range(shot_offset: u64, rows: usize) -> PyResult<()> {
    if rows > 0 {
        let last_row = u64::try_from(rows - 1).map_err(|_| {
            pyo3::exceptions::PyOverflowError::new_err("batch row count exceeds u64")
        })?;
        shot_offset.checked_add(last_row).ok_or_else(|| {
            pyo3::exceptions::PyOverflowError::new_err("shot_offset plus batch rows exceeds u64")
        })?;
    }
    Ok(())
}

pub fn get_sprs_bit_matrix_from_python(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
) -> PyResult<SparseBitMatrix> {
    let numpy = PyModule::import(py, "numpy")?;
    if matrix.is_instance(&numpy.getattr("ndarray")?)? {
        if matrix.getattr("ndim")?.extract::<usize>()? != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Binary matrices must be two-dimensional",
            ));
        }
        validate_real_matrix_dtype(matrix)?;
        let zero = numpy.getattr("equal")?.call1((matrix, 0))?;
        let one = numpy.getattr("equal")?.call1((matrix, 1))?;
        if !numpy
            .getattr("logical_or")?
            .call1((zero, one))?
            .call_method0("all")?
            .is_truthy()?
        {
            return Err(nonbinary_matrix_error());
        }
        let matrix = matrix.call_method1("astype", ("uint8",))?;
        let dense = matrix.cast::<PyArray2<Bit>>()?;
        let dense = dense.to_owned_array();
        Ok(SparseBitMatrix::from_dense(dense))
    } else {
        let scipy_sparse = PyModule::import(py, "scipy.sparse")?;
        if !scipy_sparse
            .getattr("issparse")?
            .call1((matrix,))?
            .is_truthy()?
        {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Input must be a numpy array or scipy sparse matrix (csr_matrix or csc_matrix)",
            ));
        }

        let format: String = matrix.getattr("format")?.extract()?;
        let is_csr = format == "csr";
        let is_csc = format == "csc";

        if !(is_csr || is_csc) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Unsupported sparse format '{format}'. Only CSR and CSC are supported."
            )));
        }

        // SciPy's format validation can normalize its arrays; never run it on
        // the caller's object. Numerical duplicate sums are checked before
        // converting to bits, rather than interpreted as structural edges.
        let matrix = matrix.call_method0("copy")?;
        if matrix.getattr("ndim")?.extract::<usize>()? != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Binary matrices must be two-dimensional",
            ));
        }
        let kind = validate_real_matrix_dtype(&matrix)?;
        matrix.call_method1("check_format", (true,))?;
        let shape = matrix.getattr("shape")?;
        let rows: usize = shape.get_item(0)?.extract()?;
        let cols: usize = shape.get_item(1)?.extract()?;

        let indices: Vec<usize> = matrix.getattr("indices")?.extract()?;
        let indptr: Vec<usize> = matrix.getattr("indptr")?.extract()?;
        let values = matrix.getattr("data")?.call_method0("tolist")?;
        let (indptr, indices, data) = if kind == "f" {
            // A wider floating dtype must not silently round a nonbinary
            // canonical entry to zero or one during conversion to f64.
            if matrix
                .getattr("dtype")?
                .getattr("itemsize")?
                .extract::<usize>()?
                > 8
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Sparse floating matrix values must use at most 64-bit precision",
                ));
            }
            let values: Vec<f64> = values.extract()?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(nonbinary_matrix_error());
            }
            canonical_binary_sparse_entries(&indices, &indptr, &values, 0.0, 1.0, |a, b| {
                let sum = a + b;
                sum.is_finite().then_some(sum)
            })?
        } else {
            // Exact integer accumulation prevents uint8/int64 duplicate sums
            // from wrapping into a seemingly valid binary entry. Bool entries
            // also use numerical addition, not Boolean OR.
            let values: Vec<i128> = values.extract()?;
            canonical_binary_sparse_entries(&indices, &indptr, &values, 0, 1, i128::checked_add)?
        };

        if is_csr {
            Ok(SparseBitMatrix::new((rows, cols), indptr, indices, data).to_csc())
        } else {
            Ok(SparseBitMatrix::new_csc(
                (rows, cols),
                indptr,
                indices,
                data,
            ))
        }
    }
}

fn nonbinary_matrix_error() -> PyErr {
    pyo3::exceptions::PyValueError::new_err(
        "Matrix entries must be finite binary values (0 or 1) after summing sparse duplicates",
    )
}

fn validate_real_matrix_dtype(matrix: &Bound<'_, PyAny>) -> PyResult<String> {
    let kind: String = matrix.getattr("dtype")?.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Binary matrices require a real numeric or Boolean dtype",
        ));
    }
    Ok(kind)
}

fn canonical_binary_sparse_entries<T: Copy + PartialEq>(
    indices: &[usize],
    indptr: &[usize],
    values: &[T],
    zero: T,
    one: T,
    checked_add: impl Fn(T, T) -> Option<T>,
) -> PyResult<(Vec<usize>, Vec<usize>, Vec<Bit>)> {
    let mut canonical_indptr = vec![0];
    let mut canonical_indices = Vec::new();
    let mut canonical_data = Vec::new();
    for range in indptr.windows(2) {
        let mut entries = BTreeMap::new();
        for offset in range[0]..range[1] {
            let value = entries.entry(indices[offset]).or_insert(zero);
            *value = checked_add(*value, values[offset]).ok_or_else(nonbinary_matrix_error)?;
        }
        for (index, value) in entries {
            if value == one {
                canonical_indices.push(index);
                canonical_data.push(1);
            } else if value != zero {
                return Err(nonbinary_matrix_error());
            }
        }
        canonical_indptr.push(canonical_indices.len());
    }
    Ok((canonical_indptr, canonical_indices, canonical_data))
}

#[pyclass(from_py_object, subclass, module = "decoder")]
#[derive(Clone)]
pub struct DynDecoder(pub Box<dyn DecoderInner + Send + 'static>);

impl DynDecoder {
    pub fn inner(&mut self) -> &mut dyn DecoderInner {
        self.0.as_mut()
    }
}

#[pyclass(module = "decoder")]
pub struct DecodeResult {
    inner: DecodeResultInner,
}

impl DecodeResult {
    pub fn new(inner: DecodeResultInner) -> Self {
        DecodeResult { inner }
    }
}
#[pymethods]
impl DecodeResult {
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
    pub fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.max_iter
    }
}

/// A Python module implemented in Rust.
#[pymodule]
pub fn _decoder<'py>(_py: Python<'py>, m: &Bound<'py, PyModule>) -> PyResult<()> {
    m.add_class::<DecodeResult>()?;
    m.add_class::<DynDecoder>()?;
    Ok(())
}

pub fn init_decoder<'py>(_py: Python<'py>, m: &Bound<'py, PyModule>) -> PyResult<()> {
    // Workaround for https://github.com/PyO3/pyo3/issues/759
    let decoder_module = PyModule::new(_py, "_relay_bp._decoder")?;

    _decoder(_py, &decoder_module)?;

    m.add("_decoder", &decoder_module)?;
    decoder_module.setattr("__name__", "_decoder")?;
    _py.import("sys")?
        .getattr("modules")?
        .set_item("_relay_bp._decoder", &decoder_module)?;
    Ok(())
}
