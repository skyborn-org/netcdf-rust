//! Zero-data-read chunk manifest extraction and Zarr/numcodecs filter mapping.
//!
//! Designed for virtual dataset builders (such as VirtualiZarr and Kerchunk)
//! that index chunk byte ranges across large archives without reading or
//! decoding chunk payloads.

use crate::error::{ByteOrder, Error, Result};
use crate::filters::{
    resolve_shuffle_width, FILTER_BLOSC, FILTER_BZIP2, FILTER_DEFLATE, FILTER_FLETCHER32,
    FILTER_LZ4, FILTER_SHUFFLE, FILTER_ZSTD,
};
use crate::messages::datatype::Datatype;
use crate::messages::filter_pipeline::FilterDescription;
use hdf5_core::blosc::BloscCname;

/// Storage layout category recorded in a [`ChunkManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestLayout {
    /// HDF5 chunked storage (any chunk index: v1/v2 B-tree, Fixed/Extensible
    /// Array, Single Chunk, or Implicit).
    Chunked,
    /// HDF5 contiguous storage exposed as a single logical chunk.
    Contiguous,
    /// HDF5 compact storage stored inline inside the object header.
    Compact,
    /// HDF5 external raw-data file storage.
    External,
    /// HDF5 virtual dataset (VDS) storage referencing external datasets.
    Virtual,
}

/// Byte span and filter mask for one allocated chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSpan {
    /// Absolute byte offset relative to the superblock base address.
    pub offset: u64,
    /// Stored byte length of the chunk payload on disk.
    pub length: u64,
    /// Per-chunk filter mask (bit `i` set means filter `i` was skipped).
    pub filter_mask: u32,
}

/// Allocated chunk entry inside a [`ChunkManifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestChunk {
    /// Grid coordinates of this chunk (`offsets[d] / chunk_shape[d]`).
    pub chunk_coords: Vec<u64>,
    /// Dataset element offsets of the chunk origin.
    pub offsets: Vec<u64>,
    /// Absolute byte offset relative to the superblock base address.
    pub offset: u64,
    /// Stored byte length of the chunk payload on disk.
    pub length: u64,
    /// Per-chunk filter mask (bit `i` set means filter `i` was skipped).
    pub filter_mask: u32,
}

impl ManifestChunk {
    /// Return the compact [`ChunkSpan`] for this entry.
    pub fn span(&self) -> ChunkSpan {
        ChunkSpan {
            offset: self.offset,
            length: self.length,
            filter_mask: self.filter_mask,
        }
    }
}

/// JSON-compatible codec parameter value emitted by [`ZarrCodec::params_typed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZarrCodecValue {
    Int(u64),
    Str(&'static str),
}

/// Zarr / numcodecs codec equivalent for an HDF5 filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZarrCodec {
    Zlib {
        level: u32,
    },
    Shuffle {
        elementsize: usize,
    },
    Fletcher32,
    Lz4 {
        acceleration: u32,
    },
    Zstd {
        level: u32,
    },
    Bz2 {
        level: u32,
    },
    Blosc {
        cname: &'static str,
        clevel: u32,
        shuffle: u32,
        blocksize: u32,
    },
}

impl ZarrCodec {
    /// Return the canonical numcodecs codec identifier.
    pub fn id(&self) -> &'static str {
        match self {
            ZarrCodec::Zlib { .. } => "zlib",
            ZarrCodec::Shuffle { .. } => "shuffle",
            ZarrCodec::Fletcher32 => "fletcher32",
            ZarrCodec::Lz4 { .. } => "lz4",
            ZarrCodec::Zstd { .. } => "zstd",
            ZarrCodec::Bz2 { .. } => "bz2",
            ZarrCodec::Blosc { .. } => "blosc",
        }
    }

    /// Return the numcodecs JSON-compatible `(key, integer_value)` parameter list.
    pub fn params(&self) -> Vec<(&'static str, u64)> {
        self.params_typed()
            .into_iter()
            .filter_map(|(k, v)| match v {
                ZarrCodecValue::Int(i) => Some((k, i)),
                ZarrCodecValue::Str(_) => None,
            })
            .collect()
    }

    /// Return the full typed numcodecs JSON-compatible parameter list.
    pub fn params_typed(&self) -> Vec<(&'static str, ZarrCodecValue)> {
        match self {
            ZarrCodec::Zlib { level } => vec![("level", ZarrCodecValue::Int(u64::from(*level)))],
            ZarrCodec::Shuffle { elementsize } => {
                vec![("elementsize", ZarrCodecValue::Int(*elementsize as u64))]
            }
            ZarrCodec::Fletcher32 => Vec::new(),
            ZarrCodec::Lz4 { acceleration } => {
                vec![(
                    "acceleration",
                    ZarrCodecValue::Int(u64::from(*acceleration)),
                )]
            }
            ZarrCodec::Zstd { level } => vec![("level", ZarrCodecValue::Int(u64::from(*level)))],
            ZarrCodec::Bz2 { level } => vec![("level", ZarrCodecValue::Int(u64::from(*level)))],
            ZarrCodec::Blosc {
                cname,
                clevel,
                shuffle,
                blocksize,
            } => vec![
                ("cname", ZarrCodecValue::Str(cname)),
                ("clevel", ZarrCodecValue::Int(u64::from(*clevel))),
                ("shuffle", ZarrCodecValue::Int(u64::from(*shuffle))),
                ("blocksize", ZarrCodecValue::Int(u64::from(*blocksize))),
            ],
        }
    }
}

/// Ordered Zarr / numcodecs filter and compressor mapping for an HDF5 pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZarrFilterMapping {
    pub filters: Vec<ZarrCodec>,
    pub compressor: Option<ZarrCodec>,
}

/// Map an ordered HDF5 filter pipeline to Zarr / numcodecs codecs.
///
/// Rejects unmappable filter IDs with [`Error::UnsupportedFilter`] and invalid
/// codec parameters (for example zero shuffle width, deflate level outside
/// `0..=9`, or multiple compressors) with [`Error::InvalidData`].
pub fn map_filters_to_zarr(
    filters: &[FilterDescription],
    element_size: usize,
) -> Result<ZarrFilterMapping> {
    let mut out_filters = Vec::new();
    let mut compressor: Option<ZarrCodec> = None;

    for filter in filters {
        match filter.id {
            FILTER_SHUFFLE => {
                let elementsize = resolve_shuffle_width(filter, element_size)?;
                out_filters.push(ZarrCodec::Shuffle { elementsize });
            }
            FILTER_FLETCHER32 => {
                out_filters.push(ZarrCodec::Fletcher32);
            }
            FILTER_DEFLATE => {
                let level = filter.client_data.first().copied().unwrap_or(6);
                if level > 9 {
                    return Err(Error::InvalidData(format!(
                        "deflate compression level {level} is outside 0..=9"
                    )));
                }
                if compressor.is_some() {
                    return Err(Error::InvalidData(
                        "multiple compressors cannot be mapped to a single Zarr compressor".into(),
                    ));
                }
                compressor = Some(ZarrCodec::Zlib { level });
            }
            FILTER_LZ4 => {
                let acceleration = filter.client_data.first().copied().unwrap_or(1);
                if compressor.is_some() {
                    return Err(Error::InvalidData(
                        "multiple compressors cannot be mapped to a single Zarr compressor".into(),
                    ));
                }
                compressor = Some(ZarrCodec::Lz4 { acceleration });
            }
            FILTER_ZSTD => {
                let level = filter.client_data.first().copied().unwrap_or(3);
                if compressor.is_some() {
                    return Err(Error::InvalidData(
                        "multiple compressors cannot be mapped to a single Zarr compressor".into(),
                    ));
                }
                compressor = Some(ZarrCodec::Zstd { level });
            }
            FILTER_BZIP2 => {
                let level = filter.client_data.first().copied().unwrap_or(5);
                if level > 9 {
                    return Err(Error::InvalidData(format!(
                        "bzip2 compression level {level} is outside 0..=9"
                    )));
                }
                if compressor.is_some() {
                    return Err(Error::InvalidData(
                        "multiple compressors cannot be mapped to a single Zarr compressor".into(),
                    ));
                }
                compressor = Some(ZarrCodec::Bz2 { level });
            }
            FILTER_BLOSC => {
                if compressor.is_some() {
                    return Err(Error::InvalidData(
                        "multiple compressors cannot be mapped to a single Zarr compressor".into(),
                    ));
                }
                let blocksize = filter.client_data.get(3).copied().unwrap_or(0);
                let clevel = filter.client_data.get(4).copied().unwrap_or(5);
                let shuffle = filter.client_data.get(5).copied().unwrap_or(1);
                let compcode = filter.client_data.get(6).copied().unwrap_or(0);
                let cname = BloscCname::from_hdf5_compcode(compcode)
                    .map_err(|e| Error::UnsupportedFilter(e.to_string()))?
                    .as_str();
                compressor = Some(ZarrCodec::Blosc {
                    cname,
                    clevel,
                    shuffle,
                    blocksize,
                });
            }
            other => {
                return Err(Error::UnsupportedFilter(format!(
                    "filter id {other} has no Zarr/numcodecs mapping"
                )));
            }
        }
    }

    Ok(ZarrFilterMapping {
        filters: out_filters,
        compressor,
    })
}

/// Metadata-only byte-range manifest for one HDF5 dataset.
#[derive(Debug, Clone)]
pub struct ChunkManifest {
    pub dataset_name: String,
    pub dataset_shape: Vec<u64>,
    pub chunk_grid_shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    pub datatype: Datatype,
    pub byte_order: Option<ByteOrder>,
    pub element_size: usize,
    pub fill_value: Option<Vec<u8>>,
    pub layout: ManifestLayout,
    pub filters: Vec<FilterDescription>,
    pub chunks: Vec<ManifestChunk>,
    /// Inline payload bytes when `layout == ManifestLayout::Compact`.
    pub inline_data: Option<Vec<u8>>,
}

impl ChunkManifest {
    /// Materialize a row-major dense table over `chunk_grid_shape` with `None`
    /// for missing/unallocated chunks.
    ///
    /// Fails with [`Error::ResourceLimit`] if the grid has more than
    /// `max_entries` cells.
    pub fn dense_locations(&self, max_entries: usize) -> Result<Vec<Option<ChunkSpan>>> {
        let total_u64 = self.chunk_grid_shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| Error::InvalidData("chunk grid cell count overflows u64".into()))
        })?;
        let total = usize::try_from(total_u64).map_err(|_| {
            Error::ResourceLimit("chunk grid cell count exceeds platform usize".into())
        })?;
        if total > max_entries {
            return Err(Error::ResourceLimit(format!(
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
                    "chunk manifest coordinate rank does not match grid rank".into(),
                ));
            }
            let mut linear = 0usize;
            for (&coord, &extent) in chunk.chunk_coords.iter().zip(&self.chunk_grid_shape) {
                if coord >= extent {
                    return Err(Error::InvalidData(format!(
                        "chunk coordinate {coord} out of bounds for grid extent {extent}"
                    )));
                }
                let extent_usize = usize::try_from(extent).map_err(|_| {
                    Error::InvalidData("chunk grid extent exceeds platform usize".into())
                })?;
                let coord_usize = usize::try_from(coord).map_err(|_| {
                    Error::InvalidData("chunk coordinate exceeds platform usize".into())
                })?;
                linear = linear
                    .checked_mul(extent_usize)
                    .and_then(|v| v.checked_add(coord_usize))
                    .ok_or_else(|| Error::InvalidData("dense manifest index overflow".into()))?;
            }
            table[linear] = Some(chunk.span());
        }

        Ok(table)
    }

    /// Map this dataset's HDF5 filter pipeline to Zarr / numcodecs codecs.
    pub fn zarr_codecs(&self) -> Result<ZarrFilterMapping> {
        map_filters_to_zarr(&self.filters, self.element_size)
    }

    /// Validate requested grid coordinates against `chunk_grid_shape` and filter
    /// `self.chunks` to matching allocated entries in request order.
    #[inline(never)]
    pub fn filter_chunks_by_coords(&mut self, requested: &[Vec<u64>]) -> Result<()> {
        let ndim = self.chunk_grid_shape.len();
        for coord in requested {
            if coord.len() != ndim {
                return Err(Error::InvalidData(format!(
                    "dataset '{}' expected {ndim} chunk coordinate(s), got {}",
                    self.dataset_name,
                    coord.len()
                )));
            }
            for (dim, (&c, &extent)) in coord.iter().zip(&self.chunk_grid_shape).enumerate() {
                if c >= extent {
                    return Err(Error::SliceOutOfBounds {
                        dim,
                        index: c,
                        size: extent,
                    });
                }
            }
        }
        let filtered: Vec<ManifestChunk> = requested
            .iter()
            .filter_map(|coord| {
                self.chunks
                    .binary_search_by(|mc| mc.chunk_coords.as_slice().cmp(coord.as_slice()))
                    .ok()
                    .map(|idx| self.chunks[idx].clone())
            })
            .collect();
        self.chunks = filtered;
        Ok(())
    }
}

/// Extract the primary numeric byte order of `datatype`, if applicable.
pub(crate) fn datatype_byte_order(datatype: &Datatype) -> Option<ByteOrder> {
    match datatype {
        Datatype::FixedPoint { byte_order, .. }
        | Datatype::FloatingPoint { byte_order, .. }
        | Datatype::BFloat16 { byte_order }
        | Datatype::Complex { byte_order, .. }
        | Datatype::Bitfield { byte_order, .. } => Some(*byte_order),
        Datatype::Enum { base, .. } | Datatype::Array { base, .. } => datatype_byte_order(base),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datatype_byte_order_reports_bfloat16_and_complex() {
        assert_eq!(
            datatype_byte_order(&Datatype::BFloat16 {
                byte_order: ByteOrder::BigEndian,
            }),
            Some(ByteOrder::BigEndian)
        );
        assert_eq!(
            datatype_byte_order(&Datatype::Complex {
                component_size: 4,
                byte_order: ByteOrder::LittleEndian,
            }),
            Some(ByteOrder::LittleEndian)
        );
    }
}
