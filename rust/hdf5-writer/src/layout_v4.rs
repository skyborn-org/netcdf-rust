//! HDF5 Data Layout v4 and v5 chunked indexing encoders:
//! `SingleChunk` (1), `Implicit` (2), `FixedArray` (3), `ExtensibleArray` (4),
//! and `BTreeV2` (5).

use hdf5_core::{jenkins_lookup3, max_value_for_width, UNLIMITED};

use crate::dense::{encode_btree_v2_tree, DEFAULT_BTREE_V2_NODE_SIZE};
use crate::{align_u64, write_uvar, Error, Result, OFFSET_SIZE, UNDEFINED_ADDRESS};

/// Resolved chunk entry consumed by v4/v5 chunk-index encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedChunk {
    pub address: u64,
    /// Stored chunk byte length (64-bit for HDF5 2.0 `>4 GiB` chunks).
    pub size: u64,
    pub filter_mask: u32,
    /// Chunk grid coordinates along each dataset dimension.
    pub scaled_offsets: Vec<u64>,
}

/// Validate that `size` fits inside an HDF5 variable-width chunk-size field (`1..=8` bytes).
pub fn validate_chunk_size_for_width(size: u64, chunk_size_len: u8) -> Result<()> {
    let max_val = max_value_for_width(chunk_size_len).map_err(Error::InvalidDefinition)?;
    if size > max_val {
        return Err(Error::InvalidDefinition(format!(
            "chunk size {size} exceeds {chunk_size_len}-byte field capacity ({max_val})"
        )));
    }
    Ok(())
}

/// Default chunk-index layout format selector matching HDF5 v3, v4, and v5 specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkIndexFormat {
    /// Legacy v3 chunked layout backed by a v1 B-tree (`BTRE`).
    #[default]
    V3BTree,
    /// Layout v4 SingleChunk index (inline address, no separate index structure).
    V4SingleChunk,
    /// Layout v4 Implicit index (contiguous unindexed chunks in row-major order).
    V4Implicit,
    /// Layout v4 Fixed Array index (`FAHD`/`FADB`, non-paged).
    V4FixedArray,
    /// Layout v4 Extensible Array index (`EAHD`/`EAIB`/`EADB`).
    V4ExtensibleArray,
    /// Layout v4 B-tree v2 chunk index (`BTHD`/`BTLF` type 10/11).
    V4BTreeV2,
    /// Layout v5 SingleChunk index (filtered size uses `offset_size`).
    V5SingleChunk,
    /// Layout v5 Implicit index.
    V5Implicit,
    /// Layout v5 Fixed Array index (`FAHD`/`FADB`, non-paged).
    V5FixedArray,
    /// Layout v5 Extensible Array index (`EAHD`/`EAIB`/`EADB`).
    V5ExtensibleArray,
    /// Layout v5 B-tree v2 chunk index (`BTHD`/`BTLF` type 10/11).
    V5BTreeV2,
}

impl ChunkIndexFormat {
    /// Layout message version (`3`, `4`, or `5`).
    pub fn layout_version(self) -> u8 {
        match self {
            Self::V3BTree => 3,
            Self::V4SingleChunk
            | Self::V4Implicit
            | Self::V4FixedArray
            | Self::V4ExtensibleArray
            | Self::V4BTreeV2 => 4,
            Self::V5SingleChunk
            | Self::V5Implicit
            | Self::V5FixedArray
            | Self::V5ExtensibleArray
            | Self::V5BTreeV2 => 5,
        }
    }

    /// True if this selector emits a v4 or v5 layout message.
    pub fn is_v4_or_v5(self) -> bool {
        self.layout_version() >= 4
    }

    /// Byte width of filtered chunk size fields in v4 (`length_size`) vs v5 (`offset_size`).
    pub fn chunk_size_len(self) -> u8 {
        match self {
            Self::V5SingleChunk
            | Self::V5Implicit
            | Self::V5FixedArray
            | Self::V5ExtensibleArray
            | Self::V5BTreeV2 => OFFSET_SIZE,
            _ => 8,
        }
    }
}

/// Configurable Extensible Array geometry parameters (`H5Pset_chunk_opts` / `EAHD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtArrayParams {
    pub max_nelmts_bits: u8,
    pub idx_blk_elmts: u8,
    pub data_blk_min_elmts: u8,
    pub sec_blk_min_data_ptrs: u8,
    pub max_dblk_page_nelmts_bits: u8,
}

impl Default for ExtArrayParams {
    fn default() -> Self {
        Self {
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            data_blk_min_elmts: 4,
            sec_blk_min_data_ptrs: 2,
            max_dblk_page_nelmts_bits: 10,
        }
    }
}

/// Compute effective Extensible Array geometry for `chunk_shape`, `shape`, and `max_shape`.
pub(crate) fn effective_ext_params(
    format: ChunkIndexFormat,
    chunk_shape: &[u64],
    shape: &[u64],
    max_shape: Option<&[u64]>,
    base: &ExtArrayParams,
) -> ExtArrayParams {
    if matches!(
        format,
        ChunkIndexFormat::V4ExtensibleArray | ChunkIndexFormat::V5ExtensibleArray
    ) {
        let grid_total = EaChunkNumbering::new(shape, chunk_shape, max_shape)
            .and_then(|numbering| numbering.num_entries())
            .and_then(|count| {
                usize::try_from(count)
                    .map_err(|_| Error::InvalidDefinition("chunk grid count overflow".into()))
            })
            .unwrap_or(usize::from(base.idx_blk_elmts));
        ExtArrayParams {
            idx_blk_elmts: u8::try_from(grid_total.max(usize::from(base.idx_blk_elmts)))
                .unwrap_or(base.idx_blk_elmts),
            ..*base
        }
    } else {
        *base
    }
}

/// Encode a v4 or v5 chunked Data Layout message (`0x0008`).
pub fn encode_chunked_layout_v4_v5(
    format: ChunkIndexFormat,
    chunk_shape: &[u64],
    index_address: u64,
    filtered_size: Option<u64>,
    filter_mask: u32,
    is_filtered: bool,
    ext_params: &ExtArrayParams,
) -> Result<Vec<u8>> {
    let version = format.layout_version();
    if version < 4 {
        return Err(Error::InvalidDefinition(
            "encode_chunked_layout_v4_v5 requires v4 or v5 format".into(),
        ));
    }
    let ndims = u8::try_from(chunk_shape.len())
        .map_err(|_| Error::InvalidDefinition("chunk rank exceeds u8 capacity".into()))?;
    let max_dim = chunk_shape.iter().copied().max().unwrap_or(1);
    let dim_bytes = if max_dim <= 0xff {
        1u8
    } else if max_dim <= 0xffff {
        2u8
    } else if max_dim <= 0xff_ffff {
        3u8
    } else if u32::try_from(max_dim).is_ok() {
        4u8
    } else {
        return Err(Error::InvalidDefinition(
            "chunk dimension exceeds u32 capacity".into(),
        ));
    };

    let (index_type, flags) = match format {
        ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk => {
            (1u8, if is_filtered { 0x02u8 } else { 0x00u8 })
        }
        ChunkIndexFormat::V4Implicit | ChunkIndexFormat::V5Implicit => (2u8, 0u8),
        ChunkIndexFormat::V4FixedArray | ChunkIndexFormat::V5FixedArray => (3u8, 0u8),
        ChunkIndexFormat::V4ExtensibleArray | ChunkIndexFormat::V5ExtensibleArray => (4u8, 0u8),
        ChunkIndexFormat::V4BTreeV2 | ChunkIndexFormat::V5BTreeV2 => (5u8, 0u8),
        ChunkIndexFormat::V3BTree => unreachable!(),
    };

    let mut out = Vec::with_capacity(48);
    out.push(version);
    out.push(2); // layout class = chunked
    out.push(flags);
    out.push(ndims);
    out.push(dim_bytes);
    for &dim in chunk_shape {
        write_uvar(dim, usize::from(dim_bytes), &mut out);
    }
    out.push(index_type);
    let chunk_size_len = format.chunk_size_len();
    match index_type {
        1 => {
            if is_filtered {
                let fs = filtered_size.unwrap_or(0);
                validate_chunk_size_for_width(fs, chunk_size_len)?;
                write_uvar(fs, usize::from(chunk_size_len), &mut out);
                out.extend_from_slice(&filter_mask.to_le_bytes());
            }
        }
        2 => {}
        3 => {
            out.push(0); // non-paged Fixed Array (page_bits = 0, matches FAHD)
        }
        4 => {
            out.push(ext_params.max_nelmts_bits);
            out.push(ext_params.idx_blk_elmts);
            out.push(ext_params.data_blk_min_elmts);
            out.push(ext_params.sec_blk_min_data_ptrs);
            out.push(ext_params.max_dblk_page_nelmts_bits);
        }
        5 => {
            out.extend_from_slice(&DEFAULT_BTREE_V2_NODE_SIZE.to_le_bytes());
            out.push(100); // split percent
            out.push(40); // merge percent
        }
        _ => unreachable!(),
    }
    out.extend_from_slice(&index_address.to_le_bytes());
    Ok(out)
}

/// Encode a non-paged Fixed Array chunk index (`FAHD` + `FADB`).
pub fn encode_fixed_array_index(
    chunks: &[IndexedChunk],
    dataset_shape: &[u64],
    max_shape: Option<&[u64]>,
    chunk_shape: &[u64],
    is_filtered: bool,
    chunk_size_len: u8,
    base_address: u64,
) -> Result<Vec<u8>> {
    let grid = fixed_array_grid_dims(dataset_shape, max_shape, chunk_shape)?;
    let num_entries = grid
        .iter()
        .try_fold(1u64, |acc, &g| acc.checked_mul(g))
        .ok_or_else(|| Error::InvalidDefinition("chunk grid count overflow".into()))?;
    let total_usize = usize::try_from(num_entries)
        .map_err(|_| Error::UnsupportedFeature("fixed array chunk count exceeds usize".into()))?;
    let client_id = if is_filtered { 1u8 } else { 0u8 };
    let entry_size = if is_filtered {
        OFFSET_SIZE
            .checked_add(chunk_size_len)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| Error::InvalidDefinition("fixed array entry size overflow".into()))?
    } else {
        OFFSET_SIZE
    };

    let mut slot_map: Vec<Option<&IndexedChunk>> = vec![None; total_usize];
    for chunk in chunks {
        if chunk
            .scaled_offsets
            .iter()
            .zip(&grid)
            .all(|(&coord, &g)| coord < g)
        {
            let lin = linear_chunk_index(&chunk.scaled_offsets, &grid)?;
            if lin < slot_map.len() {
                slot_map[lin] = Some(chunk);
            }
        }
    }

    // FAHD: sig(4)+ver(1)+client_id(1)+entry_size(1)+page_bits(1)+nelmts(8)+dblk_addr(8)+csum(4)=28
    const FAHD_LEN: usize = 28;
    let dblk_addr = if total_usize == 0 {
        UNDEFINED_ADDRESS
    } else {
        align_u64(base_address + FAHD_LEN as u64, 8)
    };
    let mut fahd = Vec::with_capacity(FAHD_LEN);
    fahd.extend_from_slice(b"FAHD");
    fahd.push(0); // version
    fahd.push(client_id);
    fahd.push(entry_size);
    fahd.push(0); // non-paged (page_bits = 0)
    fahd.extend_from_slice(&num_entries.to_le_bytes());
    fahd.extend_from_slice(&dblk_addr.to_le_bytes());
    let fahd_csum = jenkins_lookup3(&fahd);
    fahd.extend_from_slice(&fahd_csum.to_le_bytes());

    let mut out = fahd;
    if total_usize > 0 {
        out.resize((dblk_addr - base_address) as usize, 0);
        let mut fadb = Vec::with_capacity(14 + total_usize * usize::from(entry_size) + 4);
        fadb.extend_from_slice(b"FADB");
        fadb.push(0); // version
        fadb.push(client_id);
        fadb.extend_from_slice(&base_address.to_le_bytes());
        for slot in slot_map {
            match (slot, is_filtered) {
                (Some(c), false) => fadb.extend_from_slice(&c.address.to_le_bytes()),
                (None, false) => fadb.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes()),
                (Some(c), true) => {
                    validate_chunk_size_for_width(c.size, chunk_size_len)?;
                    fadb.extend_from_slice(&c.address.to_le_bytes());
                    write_uvar(c.size, usize::from(chunk_size_len), &mut fadb);
                    fadb.extend_from_slice(&c.filter_mask.to_le_bytes());
                }
                (None, true) => {
                    fadb.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
                    write_uvar(0, usize::from(chunk_size_len), &mut fadb);
                    fadb.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
        let fadb_csum = jenkins_lookup3(&fadb);
        fadb.extend_from_slice(&fadb_csum.to_le_bytes());
        out.extend_from_slice(&fadb);
    }
    Ok(out)
}

/// Encode an Extensible Array chunk index (`EAHD` + `EAIB` + optional `EADB`).
/// Currently emits inline entries when `num_entries <= idx_blk_elmts` and
/// auto-sizes `idx_blk_elmts` cleanly (capped at 255) for single-unlimited
/// chunk sets up to 255 chunks.
#[expect(
    clippy::too_many_arguments,
    reason = "public layout_v4 encoder taking dataset_shape, optional max_shape, chunk_shape, and EA params"
)]
pub fn encode_extensible_array_index(
    chunks: &[IndexedChunk],
    dataset_shape: &[u64],
    max_shape: Option<&[u64]>,
    chunk_shape: &[u64],
    is_filtered: bool,
    chunk_size_len: u8,
    params: &ExtArrayParams,
    base_address: u64,
) -> Result<(ExtArrayParams, Vec<u8>)> {
    let numbering = EaChunkNumbering::new(dataset_shape, chunk_shape, max_shape)?;
    let num_entries = numbering.num_entries()?;
    let total_usize = usize::try_from(num_entries).map_err(|_| {
        Error::UnsupportedFeature("extensible array chunk count exceeds usize".into())
    })?;
    let eff_inline = total_usize.max(usize::from(params.idx_blk_elmts));
    if eff_inline > usize::from(u8::MAX) {
        return Err(Error::UnsupportedFeature(
            "extensible array inline block exceeds 255 chunks; use V4BTreeV2 for larger grids"
                .into(),
        ));
    }
    let eff_params = ExtArrayParams {
        idx_blk_elmts: eff_inline as u8,
        ..*params
    };
    let client_id = if is_filtered { 1u8 } else { 0u8 };
    let element_size = if is_filtered {
        OFFSET_SIZE
            .checked_add(chunk_size_len)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| {
                Error::InvalidDefinition("extensible array entry size overflow".into())
            })?
    } else {
        OFFSET_SIZE
    };

    let mut slot_map: Vec<Option<&IndexedChunk>> = vec![None; eff_inline];
    for chunk in chunks {
        let lin = numbering.index(&chunk.scaled_offsets)?;
        if lin < slot_map.len() {
            slot_map[lin] = Some(chunk);
        }
    }

    // EAHD: sig(4)+ver(1)+client_id(1)+6x u8 + 6x u64 + iblk_addr(8) + csum(4) = 72 bytes.
    const EAHD_LEN: usize = 72;
    let iblk_addr = align_u64(base_address + EAHD_LEN as u64, 8);
    let mut eahd = Vec::with_capacity(EAHD_LEN);
    eahd.extend_from_slice(b"EAHD");
    eahd.push(0); // version
    eahd.push(client_id);
    eahd.push(element_size);
    eahd.push(eff_params.max_nelmts_bits);
    eahd.push(eff_params.idx_blk_elmts);
    eahd.push(eff_params.data_blk_min_elmts);
    eahd.push(eff_params.sec_blk_min_data_ptrs);
    eahd.push(eff_params.max_dblk_page_nelmts_bits);
    eahd.extend_from_slice(&0u64.to_le_bytes()); // nsuper_blks
    eahd.extend_from_slice(&0u64.to_le_bytes()); // super_blk_size
    eahd.extend_from_slice(&0u64.to_le_bytes()); // ndata_blks
    eahd.extend_from_slice(&0u64.to_le_bytes()); // data_blk_size
    eahd.extend_from_slice(&num_entries.to_le_bytes()); // max_idx_set
    eahd.extend_from_slice(&num_entries.to_le_bytes()); // nelmts
    eahd.extend_from_slice(&iblk_addr.to_le_bytes());
    let eahd_csum = jenkins_lookup3(&eahd);
    eahd.extend_from_slice(&eahd_csum.to_le_bytes());

    let mut out = eahd;
    out.resize((iblk_addr - base_address) as usize, 0);
    let mut eaib = Vec::new();
    eaib.extend_from_slice(b"EAIB");
    eaib.push(0); // version
    eaib.push(client_id);
    eaib.extend_from_slice(&base_address.to_le_bytes());
    for slot in slot_map {
        match (slot, is_filtered) {
            (Some(c), false) => eaib.extend_from_slice(&c.address.to_le_bytes()),
            (None, false) => eaib.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes()),
            (Some(c), true) => {
                validate_chunk_size_for_width(c.size, chunk_size_len)?;
                eaib.extend_from_slice(&c.address.to_le_bytes());
                write_uvar(c.size, usize::from(chunk_size_len), &mut eaib);
                eaib.extend_from_slice(&c.filter_mask.to_le_bytes());
            }
            (None, true) => {
                eaib.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
                write_uvar(0, usize::from(chunk_size_len), &mut eaib);
                eaib.extend_from_slice(&0u32.to_le_bytes());
            }
        }
    }
    let nsblks = u32::from(eff_params.max_nelmts_bits)
        .checked_sub(eff_params.data_blk_min_elmts.trailing_zeros())
        .and_then(|bits| bits.checked_add(1))
        .ok_or_else(|| Error::InvalidDefinition("invalid extensible array parameters".into()))?
        as usize;
    let min_ptrs = eff_params.sec_blk_min_data_ptrs;
    let direct_sblks = (min_ptrs.trailing_zeros() as usize)
        .saturating_mul(2)
        .min(nsblks);
    let direct_ptrs = usize::from(min_ptrs).saturating_sub(1).saturating_mul(2);
    let secondary_ptrs = nsblks.saturating_sub(direct_sblks);
    for _ in 0..(direct_ptrs + secondary_ptrs) {
        eaib.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
    }
    let eaib_csum = jenkins_lookup3(&eaib);
    eaib.extend_from_slice(&eaib_csum.to_le_bytes());
    out.extend_from_slice(&eaib);
    Ok((eff_params, out))
}

/// Encode a B-tree v2 chunk index (type 10 unfiltered / type 11 filtered).
pub fn encode_btree_v2_chunk_index(
    chunks: &[IndexedChunk],
    is_filtered: bool,
    chunk_size_len: u8,
    base_address: u64,
) -> Result<Vec<u8>> {
    if is_filtered {
        validate_chunk_size_for_width(0, chunk_size_len)?;
    }
    let mut sorted: Vec<&IndexedChunk> = chunks.iter().collect();
    sorted.sort_by_key(|c| &c.scaled_offsets);
    let btree_type = if is_filtered { 11u8 } else { 10u8 };
    let mut records = Vec::with_capacity(sorted.len());
    for c in sorted {
        let mut rec = Vec::new();
        rec.extend_from_slice(&c.address.to_le_bytes());
        if is_filtered {
            validate_chunk_size_for_width(c.size, chunk_size_len)?;
            write_uvar(c.size, usize::from(chunk_size_len), &mut rec);
            rec.extend_from_slice(&c.filter_mask.to_le_bytes());
        }
        for &scaled in &c.scaled_offsets {
            rec.extend_from_slice(&scaled.to_le_bytes());
        }
        records.push(rec);
    }
    let (_addr, bytes) = encode_btree_v2_tree(
        btree_type,
        &records,
        DEFAULT_BTREE_V2_NODE_SIZE,
        base_address,
    )?;
    Ok(bytes)
}

struct EaChunkNumbering {
    order: Vec<usize>,
    weights: Vec<u64>,
    counts: Vec<u64>,
}

impl EaChunkNumbering {
    fn new(dataset_shape: &[u64], chunk_shape: &[u64], max_shape: Option<&[u64]>) -> Result<Self> {
        let ndim = dataset_shape.len();
        let counts = chunk_grid_dims(dataset_shape, chunk_shape)?;
        if let Some(ms) = max_shape {
            if ms.len() != ndim {
                return Err(Error::InvalidDefinition(
                    "dataset max_shape rank must match shape rank".into(),
                ));
            }
        }
        let max_dims = max_shape.filter(|md| md.len() == ndim);
        let unlimited = max_dims
            .and_then(|md| md.iter().position(|&d| d == UNLIMITED))
            .unwrap_or(0);
        let order: Vec<usize> = std::iter::once(unlimited)
            .chain((0..ndim).filter(|&d| d != unlimited))
            .take(ndim)
            .collect();
        let max_counts: Vec<u64> = order
            .iter()
            .map(|&dim| {
                let count = counts[dim];
                match max_dims.and_then(|md| md.get(dim)) {
                    Some(&max) if max != UNLIMITED => max.div_ceil(chunk_shape[dim]).max(count),
                    _ => count,
                }
            })
            .collect();
        let mut weights = Vec::with_capacity(ndim);
        let mut weight = 1u64;
        for (rev_idx, &count) in max_counts.iter().rev().enumerate() {
            weights.push(weight);
            if rev_idx.saturating_add(1) < ndim {
                weight = weight
                    .checked_mul(count)
                    .ok_or_else(|| Error::InvalidDefinition("chunk grid count overflow".into()))?;
            }
        }
        weights.reverse();
        Ok(Self {
            order,
            weights,
            counts,
        })
    }

    fn index(&self, scaled_offsets: &[u64]) -> Result<usize> {
        if scaled_offsets.len() != self.order.len() {
            return Err(Error::InvalidDefinition(
                "chunk coordinate rank must match dataset rank".into(),
            ));
        }
        let lin = self
            .order
            .iter()
            .zip(&self.weights)
            .try_fold(0u64, |acc, (&dim, &weight)| {
                let term = scaled_offsets[dim].checked_mul(weight).ok_or_else(|| {
                    Error::InvalidDefinition("linear chunk index overflow".into())
                })?;
                acc.checked_add(term)
                    .ok_or_else(|| Error::InvalidDefinition("linear chunk index overflow".into()))
            })?;
        usize::try_from(lin)
            .map_err(|_| Error::UnsupportedFeature("linear chunk index exceeds usize".into()))
    }

    fn num_entries(&self) -> Result<u64> {
        if self.counts.contains(&0) {
            return Ok(0);
        }
        let last: Vec<u64> = self.counts.iter().map(|c| c.saturating_sub(1)).collect();
        let max_idx =
            self.order
                .iter()
                .zip(&self.weights)
                .try_fold(0u64, |acc, (&dim, &weight)| {
                    let term = last[dim].checked_mul(weight).ok_or_else(|| {
                        Error::InvalidDefinition("chunk grid count overflow".into())
                    })?;
                    acc.checked_add(term)
                        .ok_or_else(|| Error::InvalidDefinition("chunk grid count overflow".into()))
                })?;
        max_idx
            .checked_add(1)
            .ok_or_else(|| Error::InvalidDefinition("chunk grid count overflow".into()))
    }
}

fn fixed_array_grid_dims(
    dataset_shape: &[u64],
    max_shape: Option<&[u64]>,
    chunk_shape: &[u64],
) -> Result<Vec<u64>> {
    let cur_grid = chunk_grid_dims(dataset_shape, chunk_shape)?;
    let Some(max_shape) = max_shape else {
        return Ok(cur_grid);
    };
    if max_shape.len() != dataset_shape.len() {
        return Err(Error::InvalidDefinition(
            "dataset max_shape rank must match shape rank".into(),
        ));
    }
    if max_shape.contains(&UNLIMITED) {
        return Err(Error::UnsupportedFeature(
            "FixedArray chunk index does not support UNLIMITED dimensions".into(),
        ));
    }
    let max_grid = chunk_grid_dims(max_shape, chunk_shape)?;
    Ok(cur_grid
        .into_iter()
        .zip(max_grid)
        .map(|(c, m)| c.max(m))
        .collect())
}

fn chunk_grid_dims(dataset_shape: &[u64], chunk_shape: &[u64]) -> Result<Vec<u64>> {
    if dataset_shape.len() != chunk_shape.len() {
        return Err(Error::InvalidDefinition(
            "chunk_shape rank must match dataset_shape rank".into(),
        ));
    }
    let mut grid = Vec::with_capacity(dataset_shape.len());
    for (&d, &c) in dataset_shape.iter().zip(chunk_shape) {
        if c == 0 {
            return Err(Error::InvalidDefinition(
                "chunk dimension must be greater than zero".into(),
            ));
        }
        grid.push(d.div_ceil(c));
    }
    Ok(grid)
}

fn linear_chunk_index(scaled_offsets: &[u64], grid: &[u64]) -> Result<usize> {
    let mut lin = 0u64;
    for (&coord, &g) in scaled_offsets.iter().zip(grid) {
        lin = lin
            .checked_mul(g)
            .and_then(|v| v.checked_add(coord))
            .ok_or_else(|| Error::InvalidDefinition("linear chunk index overflow".into()))?;
    }
    usize::try_from(lin)
        .map_err(|_| Error::UnsupportedFeature("linear chunk index exceeds usize".into()))
}
