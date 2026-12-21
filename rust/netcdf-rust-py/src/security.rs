//! PyO3 wrapper and option-merging helpers for `netcdf_reader::SecurityLimits`.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use netcdf_reader::{NcOpenOptions, SecurityLimits};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyString};

/// Unified security and resource limits for reading untrusted NetCDF/HDF5 inputs.
#[pyclass(
    frozen,
    eq,
    name = "SecurityLimits",
    module = "netcdfrust._netcdfrust_rs",
    from_py_object
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PySecurityLimits {
    pub(crate) inner: SecurityLimits,
    pub(crate) max_object_header_bytes: Option<usize>,
    pub(crate) max_metadata_cache_bytes: Option<usize>,
}

fn parse_opt_int<T>(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<T>>
where
    T: TryFrom<u64>,
{
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not bool"
        )));
    }
    if !val.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, got {}",
            val.get_type().name()?
        )));
    }
    if let Ok(signed) = val.extract::<i128>() {
        if signed < 0 {
            return Err(PyValueError::new_err(format!(
                "{name} must be a non-negative integer, got {signed}"
            )));
        }
    } else if val.lt(0_i32)? {
        return Err(PyValueError::new_err(format!(
            "{name} must be a non-negative integer"
        )));
    } else {
        return Err(PyOverflowError::new_err(format!(
            "{name} exceeds maximum supported integer value"
        )));
    }
    let raw = val.extract::<u64>().map_err(|_| {
        PyOverflowError::new_err(format!("{name} exceeds maximum supported u64 value"))
    })?;
    T::try_from(raw)
        .map(Some)
        .map_err(|_| PyOverflowError::new_err(format!("{name} exceeds platform usize limit")))
}

macro_rules! set_usize_field {
    ($dst:expr, $arg:expr, $name:literal) => {
        if let Some(v) = parse_opt_int::<usize>($arg, $name)? {
            $dst = v;
        }
    };
}

macro_rules! set_u64_field {
    ($dst:expr, $arg:expr, $name:literal) => {
        if let Some(v) = parse_opt_int::<u64>($arg, $name)? {
            $dst = v;
        }
    };
}

macro_rules! set_opt_usize_field {
    ($dst:expr, $arg:expr, $name:literal) => {
        if let Some(v) = parse_opt_int::<usize>($arg, $name)? {
            $dst = Some(v);
        }
    };
}

impl PySecurityLimits {
    fn apply_overrides(
        mut self,
        max_groups: Option<&Bound<'_, PyAny>>,
        max_group_depth: Option<&Bound<'_, PyAny>>,
        max_visited_objects: Option<&Bound<'_, PyAny>>,
        max_attrs_per_object: Option<&Bound<'_, PyAny>>,
        max_string_bytes: Option<&Bound<'_, PyAny>>,
        max_vlen_elements: Option<&Bound<'_, PyAny>>,
        max_external_link_depth: Option<&Bound<'_, PyAny>>,
        max_external_file_opens: Option<&Bound<'_, PyAny>>,
        max_filter_expansion_ratio: Option<&Bound<'_, PyAny>>,
        max_total_alloc_bytes: Option<&Bound<'_, PyAny>>,
        max_chunk_bytes: Option<&Bound<'_, PyAny>>,
        max_object_header_bytes: Option<&Bound<'_, PyAny>>,
        max_metadata_cache_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        set_usize_field!(self.inner.max_groups, max_groups, "max_groups");
        set_usize_field!(
            self.inner.max_group_depth,
            max_group_depth,
            "max_group_depth"
        );
        set_usize_field!(
            self.inner.max_visited_objects,
            max_visited_objects,
            "max_visited_objects"
        );
        set_usize_field!(
            self.inner.max_attrs_per_object,
            max_attrs_per_object,
            "max_attrs_per_object"
        );
        set_usize_field!(
            self.inner.max_string_bytes,
            max_string_bytes,
            "max_string_bytes"
        );
        set_usize_field!(
            self.inner.max_vlen_elements,
            max_vlen_elements,
            "max_vlen_elements"
        );
        set_usize_field!(
            self.inner.max_external_link_depth,
            max_external_link_depth,
            "max_external_link_depth"
        );
        set_usize_field!(
            self.inner.max_external_file_opens,
            max_external_file_opens,
            "max_external_file_opens"
        );
        set_u64_field!(
            self.inner.max_filter_expansion_ratio,
            max_filter_expansion_ratio,
            "max_filter_expansion_ratio"
        );
        set_usize_field!(
            self.inner.max_total_alloc_bytes,
            max_total_alloc_bytes,
            "max_total_alloc_bytes"
        );
        set_u64_field!(
            self.inner.max_chunk_bytes,
            max_chunk_bytes,
            "max_chunk_bytes"
        );
        set_opt_usize_field!(
            self.max_object_header_bytes,
            max_object_header_bytes,
            "max_object_header_bytes"
        );
        set_opt_usize_field!(
            self.max_metadata_cache_bytes,
            max_metadata_cache_bytes,
            "max_metadata_cache_bytes"
        );
        Ok(self)
    }

    pub(crate) fn base_default() -> Self {
        Self {
            inner: SecurityLimits::default(),
            max_object_header_bytes: None,
            max_metadata_cache_bytes: None,
        }
    }

    pub(crate) fn base_untrusted() -> Self {
        Self {
            inner: SecurityLimits::untrusted(),
            max_object_header_bytes: None,
            max_metadata_cache_bytes: None,
        }
    }
}

#[pymethods]
impl PySecurityLimits {
    #[new]
    #[pyo3(signature = (
        *,
        max_groups=None,
        max_group_depth=None,
        max_visited_objects=None,
        max_attrs_per_object=None,
        max_string_bytes=None,
        max_vlen_elements=None,
        max_external_link_depth=None,
        max_external_file_opens=None,
        max_filter_expansion_ratio=None,
        max_total_alloc_bytes=None,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors all SecurityLimits fields plus header/metadata cache overrides"
    )]
    fn new(
        max_groups: Option<&Bound<'_, PyAny>>,
        max_group_depth: Option<&Bound<'_, PyAny>>,
        max_visited_objects: Option<&Bound<'_, PyAny>>,
        max_attrs_per_object: Option<&Bound<'_, PyAny>>,
        max_string_bytes: Option<&Bound<'_, PyAny>>,
        max_vlen_elements: Option<&Bound<'_, PyAny>>,
        max_external_link_depth: Option<&Bound<'_, PyAny>>,
        max_external_file_opens: Option<&Bound<'_, PyAny>>,
        max_filter_expansion_ratio: Option<&Bound<'_, PyAny>>,
        max_total_alloc_bytes: Option<&Bound<'_, PyAny>>,
        max_chunk_bytes: Option<&Bound<'_, PyAny>>,
        max_object_header_bytes: Option<&Bound<'_, PyAny>>,
        max_metadata_cache_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::base_default().apply_overrides(
            max_groups,
            max_group_depth,
            max_visited_objects,
            max_attrs_per_object,
            max_string_bytes,
            max_vlen_elements,
            max_external_link_depth,
            max_external_file_opens,
            max_filter_expansion_ratio,
            max_total_alloc_bytes,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
        )
    }

    #[staticmethod]
    #[pyo3(name = "default")]
    fn default_preset() -> Self {
        Self::base_default()
    }

    #[staticmethod]
    fn untrusted() -> Self {
        Self::base_untrusted()
    }

    #[pyo3(signature = (
        *,
        max_groups=None,
        max_group_depth=None,
        max_visited_objects=None,
        max_attrs_per_object=None,
        max_string_bytes=None,
        max_vlen_elements=None,
        max_external_link_depth=None,
        max_external_file_opens=None,
        max_filter_expansion_ratio=None,
        max_total_alloc_bytes=None,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors all SecurityLimits fields plus header/metadata cache overrides"
    )]
    fn replace(
        &self,
        max_groups: Option<&Bound<'_, PyAny>>,
        max_group_depth: Option<&Bound<'_, PyAny>>,
        max_visited_objects: Option<&Bound<'_, PyAny>>,
        max_attrs_per_object: Option<&Bound<'_, PyAny>>,
        max_string_bytes: Option<&Bound<'_, PyAny>>,
        max_vlen_elements: Option<&Bound<'_, PyAny>>,
        max_external_link_depth: Option<&Bound<'_, PyAny>>,
        max_external_file_opens: Option<&Bound<'_, PyAny>>,
        max_filter_expansion_ratio: Option<&Bound<'_, PyAny>>,
        max_total_alloc_bytes: Option<&Bound<'_, PyAny>>,
        max_chunk_bytes: Option<&Bound<'_, PyAny>>,
        max_object_header_bytes: Option<&Bound<'_, PyAny>>,
        max_metadata_cache_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        self.apply_overrides(
            max_groups,
            max_group_depth,
            max_visited_objects,
            max_attrs_per_object,
            max_string_bytes,
            max_vlen_elements,
            max_external_link_depth,
            max_external_file_opens,
            max_filter_expansion_ratio,
            max_total_alloc_bytes,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
        )
    }

    #[staticmethod]
    fn from_dict(mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut out = Self::base_default();
        for (k, v) in mapping.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "max_groups" => set_usize_field!(out.inner.max_groups, Some(&v), "max_groups"),
                "max_group_depth" => {
                    set_usize_field!(out.inner.max_group_depth, Some(&v), "max_group_depth")
                }
                "max_visited_objects" => {
                    set_usize_field!(
                        out.inner.max_visited_objects,
                        Some(&v),
                        "max_visited_objects"
                    )
                }
                "max_attrs_per_object" => {
                    set_usize_field!(
                        out.inner.max_attrs_per_object,
                        Some(&v),
                        "max_attrs_per_object"
                    )
                }
                "max_string_bytes" => {
                    set_usize_field!(out.inner.max_string_bytes, Some(&v), "max_string_bytes")
                }
                "max_vlen_elements" => {
                    set_usize_field!(out.inner.max_vlen_elements, Some(&v), "max_vlen_elements")
                }
                "max_external_link_depth" => {
                    set_usize_field!(
                        out.inner.max_external_link_depth,
                        Some(&v),
                        "max_external_link_depth"
                    )
                }
                "max_external_file_opens" => {
                    set_usize_field!(
                        out.inner.max_external_file_opens,
                        Some(&v),
                        "max_external_file_opens"
                    )
                }
                "max_filter_expansion_ratio" => {
                    set_u64_field!(
                        out.inner.max_filter_expansion_ratio,
                        Some(&v),
                        "max_filter_expansion_ratio"
                    )
                }
                "max_total_alloc_bytes" => {
                    set_usize_field!(
                        out.inner.max_total_alloc_bytes,
                        Some(&v),
                        "max_total_alloc_bytes"
                    )
                }
                "max_chunk_bytes" => {
                    set_u64_field!(out.inner.max_chunk_bytes, Some(&v), "max_chunk_bytes")
                }
                "max_object_header_bytes" => {
                    out.max_object_header_bytes =
                        parse_opt_int::<usize>(Some(&v), "max_object_header_bytes")?;
                }
                "max_metadata_cache_bytes" => {
                    out.max_metadata_cache_bytes =
                        parse_opt_int::<usize>(Some(&v), "max_metadata_cache_bytes")?;
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown SecurityLimits field '{other}'"
                    )));
                }
            }
        }
        Ok(out)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("max_groups", self.inner.max_groups)?;
        d.set_item("max_group_depth", self.inner.max_group_depth)?;
        d.set_item("max_visited_objects", self.inner.max_visited_objects)?;
        d.set_item("max_attrs_per_object", self.inner.max_attrs_per_object)?;
        d.set_item("max_string_bytes", self.inner.max_string_bytes)?;
        d.set_item("max_vlen_elements", self.inner.max_vlen_elements)?;
        d.set_item(
            "max_external_link_depth",
            self.inner.max_external_link_depth,
        )?;
        d.set_item(
            "max_external_file_opens",
            self.inner.max_external_file_opens,
        )?;
        d.set_item(
            "max_filter_expansion_ratio",
            self.inner.max_filter_expansion_ratio,
        )?;
        d.set_item("max_total_alloc_bytes", self.inner.max_total_alloc_bytes)?;
        d.set_item("max_chunk_bytes", self.inner.max_chunk_bytes)?;
        d.set_item("max_object_header_bytes", self.max_object_header_bytes)?;
        d.set_item("max_metadata_cache_bytes", self.max_metadata_cache_bytes)?;
        Ok(d.unbind())
    }

    fn __reduce__<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let from_dict = py.get_type::<Self>().getattr("from_dict")?;
        let data = slf.to_dict(py)?;
        Ok((from_dict, (data,)).into_pyobject(py)?.into_any().unbind())
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.inner.max_groups.hash(&mut h);
        self.inner.max_group_depth.hash(&mut h);
        self.inner.max_visited_objects.hash(&mut h);
        self.inner.max_attrs_per_object.hash(&mut h);
        self.inner.max_string_bytes.hash(&mut h);
        self.inner.max_vlen_elements.hash(&mut h);
        self.inner.max_external_link_depth.hash(&mut h);
        self.inner.max_external_file_opens.hash(&mut h);
        self.inner.max_filter_expansion_ratio.hash(&mut h);
        self.inner.max_total_alloc_bytes.hash(&mut h);
        self.inner.max_chunk_bytes.hash(&mut h);
        self.max_object_header_bytes.hash(&mut h);
        self.max_metadata_cache_bytes.hash(&mut h);
        h.finish()
    }

    #[getter]
    fn max_groups(&self) -> usize {
        self.inner.max_groups
    }
    #[getter]
    fn max_group_depth(&self) -> usize {
        self.inner.max_group_depth
    }
    #[getter]
    fn max_visited_objects(&self) -> usize {
        self.inner.max_visited_objects
    }
    #[getter]
    fn max_attrs_per_object(&self) -> usize {
        self.inner.max_attrs_per_object
    }
    #[getter]
    fn max_string_bytes(&self) -> usize {
        self.inner.max_string_bytes
    }
    #[getter]
    fn max_vlen_elements(&self) -> usize {
        self.inner.max_vlen_elements
    }
    #[getter]
    fn max_external_link_depth(&self) -> usize {
        self.inner.max_external_link_depth
    }
    #[getter]
    fn max_external_file_opens(&self) -> usize {
        self.inner.max_external_file_opens
    }
    #[getter]
    fn max_filter_expansion_ratio(&self) -> u64 {
        self.inner.max_filter_expansion_ratio
    }
    #[getter]
    fn max_total_alloc_bytes(&self) -> usize {
        self.inner.max_total_alloc_bytes
    }
    #[getter]
    fn max_chunk_bytes(&self) -> u64 {
        self.inner.max_chunk_bytes
    }
    #[getter]
    fn max_object_header_bytes(&self) -> Option<usize> {
        self.max_object_header_bytes
    }
    #[getter]
    fn max_metadata_cache_bytes(&self) -> Option<usize> {
        self.max_metadata_cache_bytes
    }

    fn __repr__(&self) -> String {
        format!(
            "SecurityLimits(max_groups={}, max_group_depth={}, max_visited_objects={}, max_attrs_per_object={}, max_string_bytes={}, max_vlen_elements={}, max_external_link_depth={}, max_external_file_opens={}, max_filter_expansion_ratio={}, max_total_alloc_bytes={}, max_chunk_bytes={}, max_object_header_bytes={:?}, max_metadata_cache_bytes={:?})",
            self.inner.max_groups,
            self.inner.max_group_depth,
            self.inner.max_visited_objects,
            self.inner.max_attrs_per_object,
            self.inner.max_string_bytes,
            self.inner.max_vlen_elements,
            self.inner.max_external_link_depth,
            self.inner.max_external_file_opens,
            self.inner.max_filter_expansion_ratio,
            self.inner.max_total_alloc_bytes,
            self.inner.max_chunk_bytes,
            self.max_object_header_bytes,
            self.max_metadata_cache_bytes,
        )
    }
}

/// Parse `security="default" | "untrusted" | SecurityLimits(...) | None`.
pub(crate) fn parse_security_arg(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<PySecurityLimits>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(sec) = val.extract::<PyRef<'_, PySecurityLimits>>() {
        return Ok(Some(*sec));
    }
    if let Ok(s) = val.cast::<PyString>() {
        let raw = s.to_str()?;
        return match raw {
            "default" => Ok(Some(PySecurityLimits::base_default())),
            "untrusted" => Ok(Some(PySecurityLimits::base_untrusted())),
            other => Err(PyValueError::new_err(format!(
                "invalid security preset '{other}'; expected 'default', 'untrusted', or SecurityLimits"
            ))),
        };
    }
    Err(PyTypeError::new_err(format!(
        "security must be None, 'default', 'untrusted', or SecurityLimits; got {}",
        val.get_type().name()?
    )))
}

fn tighten_opt_usize(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

fn tighten_opt_u64(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

/// Apply optional `PySecurityLimits` and explicit byte caps onto `NcOpenOptions`.
pub(crate) fn apply_security_opt(
    opts: &mut NcOpenOptions,
    sec: Option<PySecurityLimits>,
    max_chunk_bytes: Option<usize>,
    max_object_header_bytes: Option<usize>,
    max_metadata_cache_bytes: Option<usize>,
) {
    if let Some(lim) = sec {
        let eff_hdr = tighten_opt_usize(lim.max_object_header_bytes, max_object_header_bytes);
        let eff_meta = tighten_opt_usize(lim.max_metadata_cache_bytes, max_metadata_cache_bytes);
        opts.apply_security_and_caps(lim.inner, max_chunk_bytes, eff_hdr, eff_meta);
    } else {
        if let Some(cap) = max_chunk_bytes {
            opts.max_chunk_bytes = cap;
            opts.security_limits.max_chunk_bytes = opts
                .security_limits
                .max_chunk_bytes
                .min(u64::try_from(cap).unwrap_or(u64::MAX));
        }
        if let Some(cap) = max_object_header_bytes {
            opts.max_object_header_bytes = cap;
        }
        if max_metadata_cache_bytes.is_some() {
            opts.max_metadata_cache_bytes = max_metadata_cache_bytes;
        }
    }
}

/// Build `NcOpenOptions` with optional `PySecurityLimits` applied.
pub(crate) fn open_options_from_security(sec: Option<PySecurityLimits>) -> NcOpenOptions {
    let mut opts = NcOpenOptions::default();
    apply_security_opt(&mut opts, sec, None, None, None);
    opts
}

/// Build `netcdf_ops::OpenLimits` from optional `PySecurityLimits`.
pub(crate) fn ops_open_limits(sec: Option<PySecurityLimits>) -> netcdf_ops::OpenLimits {
    match sec {
        Some(lim) => netcdf_ops::OpenLimits {
            security_limits: lim.inner,
            max_chunk_bytes: None,
            max_object_header_bytes: lim.max_object_header_bytes,
            max_metadata_cache_bytes: lim.max_metadata_cache_bytes,
        },
        None => netcdf_ops::OpenLimits::default(),
    }
}

/// Merge `PySecurityLimits` into NCZarr `CodecLimits` option arguments.
pub(crate) fn merge_nczarr_limits(
    sec: Option<PySecurityLimits>,
    max_chunk_bytes: Option<usize>,
    max_metadata_bytes: Option<usize>,
    max_zip_entry_bytes: Option<usize>,
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let Some(lim) = sec else {
        return (max_chunk_bytes, max_metadata_bytes, max_zip_entry_bytes);
    };
    let sec_chunk = (lim.inner.max_chunk_bytes != u64::MAX)
        .then(|| usize::try_from(lim.inner.max_chunk_bytes).unwrap_or(usize::MAX));
    let sec_alloc =
        (lim.inner.max_total_alloc_bytes != usize::MAX).then_some(lim.inner.max_total_alloc_bytes);
    (
        tighten_opt_usize(max_chunk_bytes, sec_chunk),
        tighten_opt_usize(max_metadata_bytes, lim.max_metadata_cache_bytes),
        tighten_opt_usize(max_zip_entry_bytes, sec_alloc),
    )
}

/// Merge `PySecurityLimits` into DAP `DapLimits` byte option arguments.
pub(crate) fn merge_dap_limits(
    sec: Option<PySecurityLimits>,
    max_response_bytes: Option<u64>,
    max_read_bytes: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    let Some(lim) = sec else {
        return (max_response_bytes, max_read_bytes);
    };
    let sec_alloc = (lim.inner.max_total_alloc_bytes != usize::MAX)
        .then(|| u64::try_from(lim.inner.max_total_alloc_bytes).unwrap_or(u64::MAX));
    let sec_chunk = (lim.inner.max_chunk_bytes != u64::MAX).then_some(lim.inner.max_chunk_bytes);
    let eff_resp = tighten_opt_u64(max_response_bytes, sec_alloc);
    let eff_read = tighten_opt_u64(tighten_opt_u64(max_read_bytes, sec_alloc), sec_chunk);
    (eff_resp, eff_read)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySecurityLimits>()?;
    Ok(())
}
