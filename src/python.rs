use crate::{BatchLaw, Config, Emeans as RustEmeans, Revival, TrainingResult};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};
use std::sync::Once;

static THREAD_POOL: Once = Once::new();

fn configure_threads(threads: Option<usize>) {
    if let Some(threads) = threads {
        THREAD_POOL.call_once(|| {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global();
        });
    }
}

fn copy_matrix(array: PyReadonlyArray2<'_, f32>) -> Vec<f32> {
    if let Ok(slice) = array.as_slice() {
        slice.to_vec()
    } else {
        array.as_array().iter().copied().collect()
    }
}

fn py_error(error: crate::EmeansError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(name = "Emeans", module = "rust_emeans")]
struct PyEmeans {
    model: RustEmeans,
    last_result: Option<TrainingResult>,
}

#[pymethods]
impl PyEmeans {
    #[new]
    #[pyo3(signature = (
        d,
        k,
        *,
        nepochs=5.0,
        batch_law="auto",
        batch_size=None,
        alpha0=None,
        seed=1234,
        capture_assignments=true,
        spherical=false,
        closing_handover=true,
        revival="auto",
        max_points_per_centroid=None,
        threads=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: usize,
        k: usize,
        nepochs: f64,
        batch_law: &str,
        batch_size: Option<usize>,
        alpha0: Option<f32>,
        seed: u64,
        capture_assignments: bool,
        spherical: bool,
        closing_handover: bool,
        revival: &str,
        max_points_per_centroid: Option<usize>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        configure_threads(threads);
        let batch_law = match batch_law {
            "auto" => BatchLaw::Auto,
            "quality" => BatchLaw::Quality,
            "throughput" => BatchLaw::Throughput,
            _ => {
                return Err(PyValueError::new_err(
                    "batch_law must be auto, quality, or throughput",
                ))
            }
        };
        let revival = match revival {
            "auto" => Revival::Auto,
            "off" | "none" => Revival::Disabled,
            value if value.starts_with("mass:") => Revival::Mass(
                value[5..]
                    .parse()
                    .map_err(|_| PyValueError::new_err("mass revival needs a fraction"))?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "revival must be auto, off, or mass:<fraction>",
                ))
            }
        };
        let config = Config {
            nepochs,
            batch_law,
            batch_size,
            alpha0,
            seed,
            capture_assignments,
            spherical,
            closing_handover,
            revival,
            max_points_per_centroid,
        };
        let model = RustEmeans::new(d, k, config).map_err(py_error)?;
        Ok(Self {
            model,
            last_result: None,
        })
    }

    /// Train on a NumPy float32 matrix. The GIL is released while Rust runs.
    #[pyo3(signature = (x, init_centroids=None))]
    fn train<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f32>,
        init_centroids: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray1<i32>>)> {
        let shape = x.shape();
        let d = self.model_d();
        if shape.len() != 2 || shape[1] != d {
            return Err(PyValueError::new_err(format!(
                "x must have shape (n, {d})"
            )));
        }
        let x_data = copy_matrix(x);
        let init_data = init_centroids.map(copy_matrix);
        if let Some(init) = init_data.as_ref() {
            let expected = self.model_k() * d;
            if init.len() != expected {
                return Err(PyValueError::new_err(format!(
                    "initial centroids must contain k*d={expected} values"
                )));
            }
        }
        let result = py
            .allow_threads(|| self.model.train_with_centroids(&x_data, init_data.as_deref()))
            .map_err(py_error)?;
        let centroids = Array2::from_shape_vec((self.model_k(), d), result.centroids.clone())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .into_pyarray_bound(py)
            .unbind();
        let labels = Array1::from_vec(result.labels.clone())
            .into_pyarray_bound(py)
            .unbind();
        self.last_result = Some(result);
        Ok((centroids, labels))
    }

    /// Assign float32 rows to the last trained centroids.
    fn assign<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(Py<PyArray1<f32>>, Py<PyArray1<i32>>)> {
        let shape = x.shape();
        let d = self.model_d();
        if shape.len() != 2 || shape[1] != d {
            return Err(PyValueError::new_err(format!(
                "x must have shape (n, {d})"
            )));
        }
        let x_data = copy_matrix(x);
        let (distances, labels) = py
            .allow_threads(|| self.model.assign(&x_data))
            .map_err(|error| {
                PyRuntimeError::new_err(format!("{error}; call train() first"))
            })?;
        Ok((
            Array1::from_vec(distances).into_pyarray_bound(py).unbind(),
            Array1::from_vec(labels).into_pyarray_bound(py).unbind(),
        ))
    }

    #[getter]
    fn centroids<'py>(&self, py: Python<'py>) -> PyResult<Py<PyArray2<f32>>> {
        let d = self.model_d();
        let values = self
            .model
            .centroids()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?
            .to_vec();
        Ok(Array2::from_shape_vec((self.model_k(), d), values)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .into_pyarray_bound(py)
            .unbind())
    }

    #[getter]
    fn assignments<'py>(&self, py: Python<'py>) -> Option<Py<PyArray1<i32>>> {
        let labels = self.last_result.as_ref()?.labels.clone();
        (!labels.is_empty()).then(|| {
            Array1::from_vec(labels)
                .into_pyarray_bound(py)
                .unbind()
        })
    }

    #[getter]
    fn obj<'py>(&self, py: Python<'py>) -> Option<Py<PyArray1<f64>>> {
        let objective = self.last_result.as_ref()?.objective_history.clone();
        Some(
            Array1::from_vec(objective)
                .into_pyarray_bound(py)
                .unbind(),
        )
    }

    #[getter]
    fn recipe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let recipe = self
            .last_result
            .as_ref()
            .map(|result| &result.recipe)
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?;
        let output = PyDict::new_bound(py);
        output.set_item("d", recipe.d)?;
        output.set_item("k", recipe.k)?;
        output.set_item("n", recipe.n)?;
        output.set_item("nepochs", recipe.nepochs)?;
        output.set_item("batch_law", recipe.batch_law)?;
        output.set_item("batch_size", recipe.batch_size)?;
        output.set_item("alpha0", recipe.alpha0)?;
        output.set_item("steps_per_pass", recipe.steps_per_pass)?;
        output.set_item("total_steps", recipe.total_steps)?;
        output.set_item("epoch_rows", recipe.epoch_rows.clone())?;
        output.set_item("epoch_steps", recipe.epoch_steps.clone())?;
        output.set_item("revival", format!("{:?}", recipe.revival).to_lowercase())?;
        output.set_item("unused_threshold", recipe.unused_threshold)?;
        output.set_item("seed", recipe.seed)?;
        output.set_item("spherical", recipe.spherical)?;
        Ok(output)
    }

    #[getter]
    fn iteration_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let result = self
            .last_result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?;
        let values = PyList::empty_bound(py);
        for stat in &result.iteration_stats {
            let item = PyDict::new_bound(py);
            item.set_item("objective", stat.objective)?;
            item.set_item("seconds", stat.elapsed.as_secs_f64())?;
            item.set_item("imbalance_factor", stat.imbalance_factor)?;
            item.set_item("splits", stat.splits)?;
            values.append(item)?;
        }
        Ok(values)
    }

    #[getter]
    fn n_splits(&self) -> PyResult<usize> {
        Ok(self
            .last_result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?
            .n_splits)
    }

    #[getter]
    fn handover_second_nearest(&self) -> PyResult<usize> {
        Ok(self
            .last_result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?
            .handover_second_nearest)
    }

    #[getter]
    fn handover_searched(&self) -> PyResult<usize> {
        Ok(self
            .last_result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?
            .handover_searched)
    }

    #[getter]
    fn elapsed_seconds(&self) -> PyResult<f64> {
        Ok(self
            .last_result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call train() first"))?
            .elapsed
            .as_secs_f64())
    }

    fn __repr__(&self) -> String {
        format!("Emeans(d={}, k={})", self.model_d(), self.model_k())
    }
}

impl PyEmeans {
    fn model_d(&self) -> usize {
        self.model.dimension()
    }

    fn model_k(&self) -> usize {
        self.model.cluster_count()
    }
}

#[pymodule]
fn _rust_emeans(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEmeans>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
