//! Opt-in adapters for non-CF vendor and model NetCDF/HDF5 conventions.
//!
//! All helpers in this module are strictly opt-in and never alter the
//! strict CF discovery behavior in [`crate::cf::axes`], [`crate::cf::crs`],
//! [`crate::cf::grids`], or [`crate::cf::time`].
//!
//! - [`hdfeos5`]: Bounded iterative ODL parser for HDF-EOS5
//!   `StructMetadata.0..N` chunks and GCTP-to-[`CfCrs`] translation.
//! - [`wrf`]: WRF global-attribute `MAP_PROJ` CRS extraction and Arakawa-C
//!   staggered-dimension linkage.
//! - [`calibration`]: Satellite `radiance_scales`/`radiance_offsets` and
//!   `reflectance_scales`/`reflectance_offsets` (scalar or 1-D per-band).
//! - [`meshes`]: MPAS, ICON, and FVCOM/FESOM connectivity converters targeting
//!   [`crate::cf::grids::UgridConnectivity`] and [`crate::cf::grids::CsrConnectivity`].

pub mod calibration;
pub mod hdfeos5;
pub mod meshes;
pub mod wrf;

pub use calibration::{CalibrationKind, CalibrationParams};
pub use hdfeos5::{
    gctp_dms_to_degrees, gctp_to_cf_crs, parse_hdfeos5_from_file, parse_odl, parse_struct_metadata,
    parse_struct_metadata_chunks, GctpProjection, HdfEos5Dimension, HdfEos5Field, HdfEos5Grid,
    HdfEos5Metadata, HdfEos5Point, HdfEos5PointLevel, HdfEos5Swath, OdlDocument, OdlLimits,
    OdlNode, OdlValue,
};
pub use meshes::{
    fvcom_connectivity_from_file, fvcom_to_csr, fvcom_to_ugrid_connectivity,
    icon_cell_coords_to_degrees, icon_connectivity_from_file, icon_to_csr,
    icon_to_ugrid_connectivity, mpas_connectivity_from_file, mpas_to_csr,
    mpas_to_ugrid_connectivity, radians_to_degrees,
};
pub use wrf::{
    extract_wrf_crs, extract_wrf_crs_with_config, resolve_wrf_stagger, unstagger_dim_name,
    WrfCrsConfig, WrfStagger, WrfStaggerLink,
};

use crate::cf::crs::{parse_grid_mapping, validate_grid_mapping, CfCrs};
use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcAttribute, NcType, NcVariable};

pub(crate) fn str_attr(name: &str, value: impl Into<String>) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Chars(value.into()),
    }
}

pub(crate) fn f64_attr(name: &str, value: f64) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Doubles(vec![value]),
    }
}

pub(crate) fn f64_vec_attr(name: &str, values: Vec<f64>) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Doubles(values),
    }
}

pub(crate) fn build_crs_from_attrs(name: &str, attrs: Vec<NcAttribute>) -> Result<CfCrs> {
    let mapping_var = NcVariable {
        name: name.to_string(),
        dimensions: Vec::new(),
        dtype: NcType::Int,
        attributes: attrs,
        data_offset: 0,
        _data_size: 0,
        is_record_var: false,
        record_size: 0,
        chunk_shape: None,
    };
    let crs = parse_grid_mapping(&mapping_var);
    validate_grid_mapping(&crs)?;
    Ok(crs)
}

pub(crate) fn find_attr<'a>(attrs: &'a [NcAttribute], name: &str) -> Option<&'a NcAttribute> {
    attrs.iter().find(|attr| attr.name == name).or_else(|| {
        attrs
            .iter()
            .find(|attr| attr.name.eq_ignore_ascii_case(name))
    })
}

pub(crate) fn numeric_scalar_f64(attrs: &[NcAttribute], name: &str) -> Result<Option<f64>> {
    let Some(attr) = find_attr(attrs, name) else {
        return Ok(None);
    };
    let Some(values) = attr.value.as_f64_vec() else {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' must be numeric"
        )));
    };
    if values.len() != 1 {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' must be a scalar, got length {}",
            values.len()
        )));
    }
    let val = values[0];
    if !val.is_finite() {
        return Err(Error::InvalidData(format!(
            "attribute '{name}' must be finite, got {val}"
        )));
    }
    Ok(Some(val))
}

pub(crate) fn integer_scalar_i64(attrs: &[NcAttribute], name: &str) -> Result<Option<i64>> {
    let Some(attr) = find_attr(attrs, name) else {
        return Ok(None);
    };
    let raw = match &attr.value {
        NcAttrValue::Bytes(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::UBytes(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::Shorts(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::UShorts(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::Ints(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::UInts(v) if v.len() == 1 => i64::from(v[0]),
        NcAttrValue::Int64s(v) if v.len() == 1 => v[0],
        NcAttrValue::UInt64s(v) if v.len() == 1 => i64::try_from(v[0]).map_err(|_| {
            Error::InvalidData(format!("attribute '{name}' value {} exceeds i64", v[0]))
        })?,
        _ => {
            return Err(Error::InvalidData(format!(
                "attribute '{name}' must be an integer scalar"
            )));
        }
    };
    Ok(Some(raw))
}
