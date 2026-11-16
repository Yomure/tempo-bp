//! Python bindings. The user-facing API is `tempo_bp.TempoBP` (python/).

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tempo_bp::{decode_batch, CheckMatrix, Params, TempoDecoder, TraceConfig};

#[pyclass(module = "tempo_loop._core")]
struct TempoCore {
    inner: TempoDecoder,
}

fn to_usize(values: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    values
        .as_array()
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("negative index")))
        .collect()
}

#[pymethods]
impl TempoCore {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        rows, cols, indptr, indices, priors, *, total_iter, warmup_iter, update_interval,
        alpha, gamma_min, gamma_max, init_gamma_min, init_gamma_max, kappa0,
        confidence_temperature, beta, zeta, target_temperature, denominator_eps, seed, adapt,
        control_mode = 0
    ))]
    fn new(
        rows: usize,
        cols: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        priors: PyReadonlyArray1<'_, f64>,
        total_iter: usize,
        warmup_iter: usize,
        update_interval: usize,
        alpha: f64,
        gamma_min: f64,
        gamma_max: f64,
        init_gamma_min: f64,
        init_gamma_max: f64,
        kappa0: f64,
        confidence_temperature: f64,
        beta: f64,
        zeta: f64,
        target_temperature: f64,
        denominator_eps: f64,
        seed: u64,
        adapt: bool,
        control_mode: u8,
    ) -> PyResult<Self> {
        let h = CheckMatrix::from_csr(rows, cols, to_usize(indptr)?, to_usize(indices)?)
            .map_err(PyValueError::new_err)?;
        let params = Params {
            total_iter,
            warmup_iter,
            update_interval,
            alpha,
            gamma_min,
            gamma_max,
            init_gamma_min,
            init_gamma_max,
            kappa0,
            confidence_temperature,
            beta,
            zeta,
            target_temperature,
            denominator_eps,
            seed,
            adapt,
            control_mode,
        };
        let priors = priors.as_array().to_vec();
        let inner = TempoDecoder::new(h, &priors, params).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn num_checks(&self) -> usize {
        self.inner.num_checks()
    }

    #[getter]
    fn num_variables(&self) -> usize {
        self.inner.num_variables()
    }

    fn initial_memory<'py>(&self, py: Python<'py>, shot: u64) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.initial_memory(shot).into_pyarray(py)
    }

    fn decode<'py>(
        &mut self,
        py: Python<'py>,
        syndrome: PyReadonlyArray1<'_, u8>,
        shot: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = syndrome.as_array().to_vec();
        if s.len() != self.inner.num_checks() || s.iter().any(|&b| b > 1) {
            return Err(PyValueError::new_err(
                "syndrome must be binary with one entry per check",
            ));
        }
        let out = self.inner.decode(&s, shot);
        let d = PyDict::new(py);
        d.set_item("decoding", out.decoding.into_pyarray(py))?;
        d.set_item("valid", out.valid)?;
        d.set_item("iterations", out.iterations)?;
        d.set_item("warmup_iterations", out.warmup_iterations)?;
        d.set_item("main_iterations", out.main_iterations)?;
        d.set_item("gamma_updates", out.gamma_updates)?;
        d.set_item("prior_cost", out.prior_cost)?;
        d.set_item("posterior", out.posterior.into_pyarray(py))?;
        d.set_item("max_abs_posterior", out.max_abs_posterior)?;
        d.set_item("final_abs_posterior", out.final_abs_posterior)?;
        d.set_item("nonfinite", out.nonfinite)?;
        d.set_item("ctrl_events", out.ctrl_events.to_vec())?;
        d.set_item("ctrl_dgamma", out.ctrl_dgamma.to_vec())?;
        Ok(d)
    }

    #[pyo3(signature = (syndromes, shots, *, median_stride=50, tail=200, amplitude_limit=1e200))]
    fn decode_batch_trace<'py>(
        &self,
        py: Python<'py>,
        syndromes: PyReadonlyArray2<'_, u8>,
        shots: PyReadonlyArray1<'_, u64>,
        median_stride: usize,
        tail: usize,
        amplitude_limit: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        if median_stride == 0 || !amplitude_limit.is_finite() || amplitude_limit <= 0.0 {
            return Err(PyValueError::new_err(
                "median_stride > 0 and finite amplitude_limit > 0 required",
            ));
        }
        let view = syndromes.as_array();
        let (n, m) = view.dim();
        if m != self.inner.num_checks() || view.iter().any(|&b| b > 1) {
            return Err(PyValueError::new_err(
                "syndromes must be binary with one column per check",
            ));
        }
        let shots = shots.as_array().to_vec();
        if shots.len() != n {
            return Err(PyValueError::new_err(
                "one shot index per syndrome row is required",
            ));
        }
        let flat: Vec<u8> = view.iter().copied().collect();
        let mut decoder = self.inner.clone();
        decoder.enable_trace(TraceConfig {
            median_stride,
            tail,
            amplitude_limit,
        });
        let cap = self.inner.params().total_iter;
        let outs = py.detach(move || decode_batch(&decoder, &flat, &shots));
        let d = PyDict::new(py);
        let ints = |f: fn(&tempo_bp::DecodeOutput) -> usize| {
            outs.iter().map(|o| f(o) as i64).collect::<Vec<_>>()
        };
        d.set_item(
            "valid",
            outs.iter()
                .map(|o| o.valid)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item("iterations", ints(|o| o.iterations).into_pyarray(py))?;
        d.set_item(
            "warmup_iterations",
            ints(|o| o.warmup_iterations).into_pyarray(py),
        )?;
        d.set_item(
            "main_iterations",
            ints(|o| o.main_iterations).into_pyarray(py),
        )?;
        d.set_item("gamma_updates", ints(|o| o.gamma_updates).into_pyarray(py))?;
        d.set_item(
            "prior_cost",
            outs.iter()
                .map(|o| o.prior_cost)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "max_abs_posterior",
            outs.iter()
                .map(|o| o.max_abs_posterior)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "final_abs_posterior",
            outs.iter()
                .map(|o| o.final_abs_posterior)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "nonfinite",
            outs.iter()
                .map(|o| o.nonfinite)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        let mut max_trace = vec![f64::NAN; n * cap];
        let mut median_trace = vec![f64::NAN; n * cap];
        let mut stopped = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n * 3);
        let mut exact_counts = Vec::with_capacity(n * 3);
        let mut quantiles = Vec::with_capacity(n * 5);
        let mut n_free = Vec::with_capacity(n);
        for (i, o) in outs.iter().enumerate() {
            let t = o.trace.as_ref().expect("trace enabled");
            max_trace[i * cap..i * cap + t.max_abs.len()].copy_from_slice(&t.max_abs);
            median_trace[i * cap..i * cap + t.median_abs.len()].copy_from_slice(&t.median_abs);
            stopped.push(t.stopped);
            counts.extend(t.gamma_counts.iter().map(|&x| x as i64));
            exact_counts.extend(t.gamma_exact_counts.iter().map(|&x| x as i64));
            quantiles.extend_from_slice(&t.gamma_quantiles);
            n_free.push(t.n_free as i64);
        }
        d.set_item("trace_max", max_trace.into_pyarray(py).reshape([n, cap])?)?;
        d.set_item(
            "trace_median",
            median_trace.into_pyarray(py).reshape([n, cap])?,
        )?;
        d.set_item("diagnostic_stopped", stopped.into_pyarray(py))?;
        d.set_item("gamma_counts", counts.into_pyarray(py).reshape([n, 3])?)?;
        d.set_item(
            "gamma_exact_counts",
            exact_counts.into_pyarray(py).reshape([n, 3])?,
        )?;
        d.set_item(
            "gamma_quantiles",
            quantiles.into_pyarray(py).reshape([n, 5])?,
        )?;
        d.set_item("n_free", n_free.into_pyarray(py))?;
        Ok(d)
    }

    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        syndromes: PyReadonlyArray2<'_, u8>,
        shots: PyReadonlyArray1<'_, u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let view = syndromes.as_array();
        let (n, m) = view.dim();
        if m != self.inner.num_checks() || view.iter().any(|&b| b > 1) {
            return Err(PyValueError::new_err(
                "syndromes must be binary with one column per check",
            ));
        }
        let shots = shots.as_array().to_vec();
        if shots.len() != n {
            return Err(PyValueError::new_err(
                "one shot index per syndrome row is required",
            ));
        }
        let flat: Vec<u8> = view.iter().copied().collect();
        let decoder = self.inner.clone();
        let outs = py.detach(move || decode_batch(&decoder, &flat, &shots));

        let cols = self.inner.num_variables();
        let mut decoding = Vec::with_capacity(n * cols);
        for o in &outs {
            decoding.extend_from_slice(&o.decoding);
        }
        let d = PyDict::new(py);
        d.set_item("decoding", decoding.into_pyarray(py).reshape([n, cols])?)?;
        d.set_item(
            "valid",
            outs.iter()
                .map(|o| o.valid)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        let ints = |f: fn(&tempo_bp::DecodeOutput) -> usize| {
            outs.iter().map(|o| f(o) as i64).collect::<Vec<_>>()
        };
        d.set_item("iterations", ints(|o| o.iterations).into_pyarray(py))?;
        d.set_item(
            "warmup_iterations",
            ints(|o| o.warmup_iterations).into_pyarray(py),
        )?;
        d.set_item(
            "main_iterations",
            ints(|o| o.main_iterations).into_pyarray(py),
        )?;
        d.set_item("gamma_updates", ints(|o| o.gamma_updates).into_pyarray(py))?;
        d.set_item(
            "prior_cost",
            outs.iter()
                .map(|o| o.prior_cost)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "max_abs_posterior",
            outs.iter()
                .map(|o| o.max_abs_posterior)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "final_abs_posterior",
            outs.iter()
                .map(|o| o.final_abs_posterior)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        d.set_item(
            "nonfinite",
            outs.iter()
                .map(|o| o.nonfinite)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        let mut ev = Vec::with_capacity(n * 3);
        let mut dg = Vec::with_capacity(n * 3);
        for o in &outs {
            ev.extend(o.ctrl_events.iter().map(|&x| x as i64));
            dg.extend_from_slice(&o.ctrl_dgamma);
        }
        d.set_item("ctrl_events", ev.into_pyarray(py).reshape([n, 3])?)?;
        d.set_item("ctrl_dgamma", dg.into_pyarray(py).reshape([n, 3])?)?;
        Ok(d)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TempoCore>()?;
    Ok(())
}
