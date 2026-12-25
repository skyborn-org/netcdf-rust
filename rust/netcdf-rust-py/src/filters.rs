//! PyO3 bridge for `netcdf_reader::FilterRegistry` supporting custom Python decoders.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use netcdf_ops::writer::DeflateProfile;
use netcdf_reader::{
    registered_filter_name, FilterDescription, FilterRegistry as RsFilterRegistry,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

type CustomFilterList = Arc<Mutex<Vec<(u16, Arc<Py<PyAny>>)>>>;

/// Reusable HDF5 filter registry passed to `NcFileHandle.open` / `from_bytes`.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct FilterRegistry {
    legacy_fletcher32_fallback: bool,
    custom: CustomFilterList,
}

impl FilterRegistry {
    pub(crate) fn to_rust(&self) -> RsFilterRegistry {
        let mut reg = RsFilterRegistry::new()
            .with_legacy_fletcher32_fallback(self.legacy_fletcher32_fallback);
        let guard = self.custom.lock().unwrap_or_else(|e| e.into_inner());
        for (id, callback) in guard.iter() {
            let cb = Arc::clone(callback);
            reg.register(
                *id,
                Box::new(
                    move |desc: &FilterDescription, data: &[u8], elem_size: usize| {
                        Python::attach(|py| -> netcdf_reader::hdf5_error::Result<Vec<u8>> {
                            let map_py_err = |e: PyErr| {
                                netcdf_reader::hdf5_error::Error::Io(
                                    crate::exceptions::wrap_py_err_in_io(e),
                                )
                            };
                            let meta = PyDict::new(py);
                            meta.set_item("id", desc.id).map_err(map_py_err)?;
                            meta.set_item(
                                "name",
                                desc.name
                                    .as_deref()
                                    .or_else(|| registered_filter_name(desc.id)),
                            )
                            .map_err(map_py_err)?;
                            meta.set_item("client_data", &desc.client_data)
                                .map_err(map_py_err)?;
                            let input = PyBytes::new(py, data);
                            let res = cb
                                .bind(py)
                                .call1((meta, input, elem_size))
                                .map_err(map_py_err)?;
                            if let Ok(buf) = pyo3::buffer::PyBuffer::<u8>::get(&res) {
                                if let Ok(vec) = buf.to_vec(py) {
                                    return Ok(vec);
                                }
                            }
                            if let Ok(vec) = res.extract::<Vec<u8>>() {
                                return Ok(vec);
                            }
                            Err(netcdf_reader::hdf5_error::Error::InvalidData(format!(
                                "custom Python filter {} must return bytes-like output",
                                desc.id
                            )))
                        })
                    },
                ),
            );
        }
        reg
    }
}

#[pymethods]
impl FilterRegistry {
    #[new]
    #[pyo3(signature = (*, legacy_fletcher32_fallback=false))]
    fn new(legacy_fletcher32_fallback: bool) -> Self {
        Self {
            legacy_fletcher32_fallback,
            custom: Arc::new(Mutex::new(Vec::new())),
        }
    }

    #[getter]
    fn legacy_fletcher32_fallback(&self) -> bool {
        self.legacy_fletcher32_fallback
    }

    fn with_legacy_fletcher32_fallback(&self, enabled: bool) -> Self {
        Self {
            legacy_fletcher32_fallback: enabled,
            custom: Arc::clone(&self.custom),
        }
    }

    fn supported_filter_ids<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let mut ids = RsFilterRegistry::new().supported_filter_ids();
        let guard = self.custom.lock().unwrap_or_else(|e| e.into_inner());
        for (id, _) in guard.iter() {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        ids.sort_unstable();
        Ok(PyList::new(py, ids)?.unbind())
    }

    fn has_filter(&self, id: u16) -> bool {
        let guard = self.custom.lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|(fid, _)| *fid == id) {
            return true;
        }
        RsFilterRegistry::new().supported_filter_ids().contains(&id)
    }

    #[staticmethod]
    fn filter_name(id: u16) -> Option<&'static str> {
        RsFilterRegistry::filter_name(id)
    }

    fn register(&self, id: u16, callback: Py<PyAny>, py: Python<'_>) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err(
                "filter callback must be callable(filter_dict, data_bytes, element_size)",
            ));
        }
        if id == 0 {
            return Err(PyValueError::new_err("HDF5 filter id must be positive"));
        }
        let mut guard = self
            .custom
            .lock()
            .map_err(|_| PyRuntimeError::new_err("FilterRegistry lock poisoned"))?;
        if let Some((_, slot)) = guard.iter_mut().find(|(fid, _)| *fid == id) {
            *slot = Arc::new(callback);
        } else {
            guard.push((id, Arc::new(callback)));
        }
        Ok(())
    }
}

/// Deflate compression profile mapping user-requested `complevel` (`0..=9`)
/// to internal `zlib-rs` compression effort while preserving HDF5 metadata.
#[pyclass(
    frozen,
    eq,
    name = "DeflateProfile",
    module = "netcdfrust._netcdfrust_rs",
    from_py_object
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PyDeflateProfile(pub(crate) DeflateProfile);

#[pymethods]
impl PyDeflateProfile {
    #[staticmethod]
    fn balanced() -> Self {
        Self(DeflateProfile::Balanced)
    }

    #[staticmethod]
    fn fast() -> Self {
        Self(DeflateProfile::Fast)
    }

    #[staticmethod]
    fn compact() -> Self {
        Self(DeflateProfile::Compact)
    }

    #[new]
    #[pyo3(signature = (name="balanced"))]
    fn new(name: &str) -> PyResult<Self> {
        DeflateProfile::parse(name)
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.0.as_str()
    }

    fn level_map(&self) -> [u32; 10] {
        self.0.level_map().map(u32::from)
    }

    fn effective_level(&self, requested: u32) -> u32 {
        self.0.effective_level(requested)
    }

    fn __repr__(&self) -> String {
        format!("DeflateProfile({:?})", self.0.as_str())
    }

    fn __str__(&self) -> &'static str {
        self.0.as_str()
    }
}

pub(crate) fn parse_deflate_profile_opt(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<DeflateProfile>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(p) = val.extract::<PyRef<'_, PyDeflateProfile>>() {
        return Ok(Some(p.0));
    }
    if let Ok(s) = val.extract::<String>() {
        return DeflateProfile::parse(&s)
            .map(Some)
            .map_err(|e| PyValueError::new_err(e.to_string()));
    }
    Err(PyTypeError::new_err(
        "deflate_profile must be 'balanced', 'fast', 'compact', or DeflateProfile",
    ))
}

#[pyfunction]
fn deflate_profile_levels() -> BTreeMap<&'static str, Vec<u32>> {
    DeflateProfile::ALL
        .iter()
        .map(|p| {
            (
                p.as_str(),
                p.level_map().iter().map(|&v| u32::from(v)).collect(),
            )
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (complevel, deflate_profile=None))]
fn resolve_deflate_level(
    complevel: u32,
    deflate_profile: Option<&Bound<'_, PyAny>>,
) -> PyResult<u32> {
    let profile = parse_deflate_profile_opt(deflate_profile)?.unwrap_or_default();
    Ok(profile.effective_level(complevel))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FilterRegistry>()?;
    m.add_class::<PyDeflateProfile>()?;
    m.add_function(wrap_pyfunction!(deflate_profile_levels, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_deflate_level, m)?)?;
    Ok(())
}
