//! Unified zero-data-read chunk and byte-range manifests for Classic
//! (CDF-1/2/5) and NetCDF-4 (HDF5) variables.

use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcByteOrder, NcType, NcVariable};

#[cfg(feature = "netcdf4")]
use hdf5_reader::{
    map_filters_to_zarr, ChunkManifest as H5ChunkManifest, ManifestLayout as H5ManifestLayout,
    ZarrFilterMapping,
};

fn encode_classic_fill_value(var: &NcVariable) -> Option<Vec<u8>> {
    let attr = var.attribute("_FillValue")?;
    let mut out = Vec::new();
    match &attr.value {
        NcAttrValue::Bytes(v) if v.len() == 1 => out.push(v[0].to_be_bytes()[0]),
        NcAttrValue::UBytes(v) if v.len() == 1 => out.push(v[0]),
        NcAttrValue::Shorts(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::UShorts(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::Ints(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::UInts(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::Int64s(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::UInt64s(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::Floats(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        NcAttrValue::Doubles(v) if v.len() == 1 => out.extend_from_slice(&v[0].to_be_bytes()),
        _ => return None,
    }
    Some(out)
}

/// Physical storage layout reported by [`NcChunkManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcManifestLayout {
    Chunked,
    Contiguous,
    Compact,
    External,
    Virtual,
    ClassicContiguous,
    ClassicRecord,
}

impl NcManifestLayout {
    /// Lowercase stable label used in Python dictionaries and serialized manifests.
    pub fn as_str(self) -> &'static str {
        match self {
            NcManifestLayout::Chunked => "chunked",
            NcManifestLayout::Contiguous => "contiguous",
            NcManifestLayout::Compact => "compact",
            NcManifestLayout::External => "external",
            NcManifestLayout::Virtual => "virtual",
            NcManifestLayout::ClassicContiguous => "classic_contiguous",
            NcManifestLayout::ClassicRecord => "classic_record",
        }
    }
}

/// Byte range and filter mask for one logical chunk or Classic record slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcManifestChunk {
    pub chunk_coords: Vec<u64>,
    pub offsets: Vec<u64>,
    pub offset: u64,
    pub length: u64,
    pub filter_mask: u32,
}

/// One raw on-disk chunk entry returned by [`crate::NcFile::read_raw_chunks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcRawChunkItem {
    pub chunk_coords: Vec<u64>,
    pub element_offsets: Vec<u64>,
    pub file_offset: u64,
    pub byte_length: u64,
    pub filter_mask: u32,
    pub data: Option<Vec<u8>>,
}

/// Batched raw chunk metadata and optional compressed payloads returned by
/// [`crate::NcFile::read_raw_chunks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcRawChunkBatch {
    pub manifest: NcChunkManifest,
    pub chunks: Vec<NcRawChunkItem>,
}

/// Ordered filter description preserved from an HDF5 filter pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcManifestFilter {
    pub id: u16,
    pub name: Option<String>,
    pub client_data: Vec<u32>,
}

/// Metadata-only manifest describing where every chunk or record slab lives on
/// disk, without reading or decoding payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcChunkManifest {
    pub variable_name: String,
    pub dimensions: Vec<String>,
    pub dataset_shape: Vec<u64>,
    pub chunk_grid_shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    pub dtype: NcType,
    pub byte_order: Option<NcByteOrder>,
    pub element_size: usize,
    pub fill_value: Option<Vec<u8>>,
    pub layout: NcManifestLayout,
    pub filters: Vec<NcManifestFilter>,
    pub chunks: Vec<NcManifestChunk>,
    /// Inline payload bytes when `layout == NcManifestLayout::Compact`.
    pub inline_data: Option<Vec<u8>>,
    /// Classic CDF record stride in bytes (distance between consecutive records)
    /// when `layout == NcManifestLayout::ClassicRecord`.
    pub record_stride: Option<u64>,
}

impl NcChunkManifest {
    /// Compute the O(1) `(byte_offset, byte_length)` span for one Classic CDF
    /// record slab without scanning the file.
    pub fn classic_record_span(
        var: &NcVariable,
        record_idx: u64,
        record_stride: u64,
    ) -> Result<Option<(u64, u64)>> {
        if !var.is_record_var || var.record_size == 0 {
            return Ok(None);
        }
        let delta = record_idx
            .checked_mul(record_stride)
            .ok_or_else(|| Error::InvalidData("classic record byte offset overflows u64".into()))?;
        let offset = var
            .data_offset
            .checked_add(delta)
            .ok_or_else(|| Error::InvalidData("classic record byte offset overflows u64".into()))?;
        Ok(Some((offset, var.record_size)))
    }

    /// Build a manifest for a Classic CDF-1/2/5 variable strictly from header
    /// metadata (zero payload reads).
    pub fn from_classic(var: &NcVariable, numrecs: u64, record_stride: u64) -> Result<Self> {
        Self::from_classic_with_options(var, numrecs, record_stride, None)
    }

    /// Build a Classic CDF-1/2/5 manifest with optional outer-dimension virtual
    /// chunk slicing for large contiguous variables.
    pub fn from_classic_with_options(
        var: &NcVariable,
        numrecs: u64,
        record_stride: u64,
        virtual_chunk_bytes: Option<u64>,
    ) -> Result<Self> {
        let mut shape = var.shape();
        let element_size = var.dtype.size().unwrap_or(0);
        let ndim = shape.len();
        let fill_value = encode_classic_fill_value(var);

        if !var.is_record_var {
            if let Some(target_bytes) = virtual_chunk_bytes.filter(|&b| b > 0) {
                if ndim > 0
                    && element_size > 0
                    && var._data_size > target_bytes
                    && !shape.contains(&0)
                {
                    let inner_elems = shape[1..].iter().try_fold(1u64, |acc, &d| {
                        acc.checked_mul(d).ok_or_else(|| {
                            Error::InvalidData("classic inner slice size overflow".into())
                        })
                    })?;
                    let row_bytes =
                        inner_elems
                            .checked_mul(u64::try_from(element_size).map_err(|_| {
                                Error::InvalidData("element size exceeds u64".into())
                            })?)
                            .ok_or_else(|| {
                                Error::InvalidData("classic outer slice byte size overflow".into())
                            })?;
                    if let Some(raw_rows) = target_bytes.checked_div(row_bytes) {
                        let outer_len = shape[0];
                        let rows_per_chunk = raw_rows.max(1).min(outer_len);
                        if rows_per_chunk < outer_len {
                            let n_chunks = outer_len.div_ceil(rows_per_chunk);
                            let mut chunk_shape = shape.clone();
                            chunk_shape[0] = rows_per_chunk;
                            let mut chunk_grid_shape = vec![1u64; ndim];
                            chunk_grid_shape[0] = n_chunks;
                            let cap = usize::try_from(n_chunks).map_err(|_| {
                                Error::InvalidData("virtual chunk count exceeds usize".into())
                            })?;
                            let mut chunks = Vec::new();
                            chunks.try_reserve_exact(cap).map_err(|_| {
                                Error::InvalidData(
                                    "virtual chunk manifest allocation failed".into(),
                                )
                            })?;
                            for ci in 0..n_chunks {
                                let start_row =
                                    ci.checked_mul(rows_per_chunk).ok_or_else(|| {
                                        Error::InvalidData(
                                            "virtual chunk row offset overflow".into(),
                                        )
                                    })?;
                                let rows = (outer_len - start_row).min(rows_per_chunk);
                                let byte_off = var
                                    .data_offset
                                    .checked_add(start_row.checked_mul(row_bytes).ok_or_else(
                                        || {
                                            Error::InvalidData(
                                                "virtual chunk byte offset overflow".into(),
                                            )
                                        },
                                    )?)
                                    .ok_or_else(|| {
                                        Error::InvalidData("virtual chunk offset overflow".into())
                                    })?;
                                let byte_len = rows.checked_mul(row_bytes).ok_or_else(|| {
                                    Error::InvalidData("virtual chunk byte length overflow".into())
                                })?;
                                let mut coords = vec![0u64; ndim];
                                coords[0] = ci;
                                let mut offsets = vec![0u64; ndim];
                                offsets[0] = start_row;
                                chunks.push(NcManifestChunk {
                                    chunk_coords: coords,
                                    offsets,
                                    offset: byte_off,
                                    length: byte_len,
                                    filter_mask: 0,
                                });
                            }
                            return Ok(Self {
                                variable_name: var.name.clone(),
                                dimensions: var.dimensions.iter().map(|d| d.name.clone()).collect(),
                                dataset_shape: shape,
                                chunk_grid_shape,
                                chunk_shape,
                                dtype: var.dtype.clone(),
                                byte_order: Some(NcByteOrder::Big),
                                element_size,
                                fill_value,
                                layout: NcManifestLayout::ClassicContiguous,
                                filters: Vec::new(),
                                chunks,
                                inline_data: None,
                                record_stride: None,
                            });
                        }
                    }
                }
            }
            let chunk_grid_shape = if shape.contains(&0) {
                shape.iter().map(|&d| u64::from(d > 0)).collect()
            } else {
                vec![1u64; ndim]
            };
            let chunks = if var._data_size == 0 || shape.contains(&0) {
                Vec::new()
            } else {
                vec![NcManifestChunk {
                    chunk_coords: vec![0u64; ndim],
                    offsets: vec![0u64; ndim],
                    offset: var.data_offset,
                    length: var._data_size,
                    filter_mask: 0,
                }]
            };
            return Ok(Self {
                variable_name: var.name.clone(),
                dimensions: var.dimensions.iter().map(|d| d.name.clone()).collect(),
                chunk_shape: shape.clone(),
                dataset_shape: shape,
                chunk_grid_shape,
                dtype: var.dtype.clone(),
                byte_order: Some(NcByteOrder::Big),
                element_size,
                fill_value,
                layout: NcManifestLayout::ClassicContiguous,
                filters: Vec::new(),
                chunks,
                inline_data: None,
                record_stride: None,
            });
        }

        if let Some(first) = shape.first_mut() {
            *first = numrecs;
        }
        let mut chunk_shape = shape.clone();
        if let Some(first) = chunk_shape.first_mut() {
            *first = 1;
        }
        let mut chunk_grid_shape = vec![1u64; ndim];
        if let Some(first) = chunk_grid_shape.first_mut() {
            *first = numrecs;
        }
        let mut chunks = Vec::new();
        if var.record_size > 0 && numrecs > 0 && !shape.get(1..).unwrap_or(&[]).contains(&0) {
            let cap = usize::try_from(numrecs).map_err(|_| {
                Error::InvalidData("classic record count exceeds platform usize".into())
            })?;
            chunks.try_reserve_exact(cap).map_err(|_| {
                Error::InvalidData(format!(
                    "cannot allocate classic record manifest for {cap} records"
                ))
            })?;
            for rec in 0..numrecs {
                let (offset, length) = Self::classic_record_span(var, rec, record_stride)?
                    .ok_or_else(|| Error::InvalidData("classic record span unavailable".into()))?;
                let mut coords = vec![0u64; ndim];
                if let Some(first) = coords.first_mut() {
                    *first = rec;
                }
                chunks.push(NcManifestChunk {
                    offsets: coords.clone(),
                    chunk_coords: coords,
                    offset,
                    length,
                    filter_mask: 0,
                });
            }
        }
        Ok(Self {
            variable_name: var.name.clone(),
            dimensions: var.dimensions.iter().map(|d| d.name.clone()).collect(),
            dataset_shape: shape,
            chunk_grid_shape,
            chunk_shape,
            dtype: var.dtype.clone(),
            byte_order: Some(NcByteOrder::Big),
            element_size,
            fill_value,
            layout: NcManifestLayout::ClassicRecord,
            filters: Vec::new(),
            chunks,
            inline_data: None,
            record_stride: Some(record_stride),
        })
    }

    /// Convert an HDF5 [`H5ChunkManifest`] into the unified [`NcChunkManifest`].
    #[cfg(feature = "netcdf4")]
    pub fn from_hdf5(manifest: &H5ChunkManifest, dtype: NcType, dimensions: Vec<String>) -> Self {
        let layout = match manifest.layout {
            H5ManifestLayout::Chunked => NcManifestLayout::Chunked,
            H5ManifestLayout::Contiguous => NcManifestLayout::Contiguous,
            H5ManifestLayout::Compact => NcManifestLayout::Compact,
            H5ManifestLayout::External => NcManifestLayout::External,
            H5ManifestLayout::Virtual => NcManifestLayout::Virtual,
        };
        let byte_order = manifest.byte_order.map(|bo| match bo {
            hdf5_reader::ByteOrder::LittleEndian => NcByteOrder::Little,
            hdf5_reader::ByteOrder::BigEndian => NcByteOrder::Big,
        });
        let filters = manifest
            .filters
            .iter()
            .map(|f| NcManifestFilter {
                id: f.id,
                name: f.name.clone(),
                client_data: f.client_data.clone(),
            })
            .collect();
        let chunks = manifest
            .chunks
            .iter()
            .map(|c| NcManifestChunk {
                chunk_coords: c.chunk_coords.clone(),
                offsets: c.offsets.clone(),
                offset: c.offset,
                length: c.length,
                filter_mask: c.filter_mask,
            })
            .collect();
        Self {
            variable_name: manifest.dataset_name.clone(),
            dimensions,
            dataset_shape: manifest.dataset_shape.clone(),
            chunk_grid_shape: manifest.chunk_grid_shape.clone(),
            chunk_shape: manifest.chunk_shape.clone(),
            dtype,
            byte_order,
            element_size: manifest.element_size,
            fill_value: manifest.fill_value.clone(),
            layout,
            filters,
            chunks,
            inline_data: manifest.inline_data.clone(),
            record_stride: None,
        }
    }

    /// Map this manifest's filter pipeline to Zarr/numcodecs codecs.
    #[cfg(feature = "netcdf4")]
    pub fn zarr_codecs(&self) -> Result<ZarrFilterMapping> {
        if self.filters.is_empty() {
            return Ok(ZarrFilterMapping {
                filters: Vec::new(),
                compressor: None,
            });
        }
        let h5_filters: Vec<hdf5_reader::messages::filter_pipeline::FilterDescription> = self
            .filters
            .iter()
            .map(
                |f| hdf5_reader::messages::filter_pipeline::FilterDescription {
                    id: f.id,
                    name: f.name.clone(),
                    client_data: f.client_data.clone(),
                },
            )
            .collect();
        Ok(map_filters_to_zarr(&h5_filters, self.element_size)?)
    }

    /// Materialize a row-major dense table over `chunk_grid_shape` with `None`
    /// for unallocated/missing chunks.
    pub fn dense_locations(&self, max_entries: usize) -> Result<Vec<Option<(u64, u64, u32)>>> {
        let total_u64 = self.chunk_grid_shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| Error::InvalidData("chunk grid cell count overflows u64".into()))
        })?;
        let total = usize::try_from(total_u64).map_err(|_| {
            Error::InvalidData("chunk grid cell count exceeds platform usize".into())
        })?;
        if total > max_entries {
            return Err(Error::InvalidData(format!(
                "chunk grid has {total} entries, exceeding limit {max_entries}"
            )));
        }
        let mut table = vec![None; total];
        if total == 0 {
            return Ok(table);
        }
        for chunk in &self.chunks {
            if chunk.chunk_coords.len() != self.chunk_grid_shape.len() {
                return Err(Error::InvalidData(
                    "chunk coordinate rank does not match grid rank".into(),
                ));
            }
            let mut linear = 0usize;
            for (&coord, &extent) in chunk.chunk_coords.iter().zip(&self.chunk_grid_shape) {
                if coord >= extent {
                    return Err(Error::InvalidData(format!(
                        "chunk coordinate {coord} out of bounds for extent {extent}"
                    )));
                }
                let ext = usize::try_from(extent).map_err(|_| {
                    Error::InvalidData("chunk grid extent exceeds platform usize".into())
                })?;
                let c = usize::try_from(coord).map_err(|_| {
                    Error::InvalidData("chunk coordinate exceeds platform usize".into())
                })?;
                linear = linear
                    .checked_mul(ext)
                    .and_then(|v| v.checked_add(c))
                    .ok_or_else(|| Error::InvalidData("dense manifest index overflow".into()))?;
            }
            table[linear] = Some((chunk.offset, chunk.length, chunk.filter_mask));
        }
        Ok(table)
    }
}
