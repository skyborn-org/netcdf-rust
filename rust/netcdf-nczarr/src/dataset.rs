//! High-level NCZarr v2 and Zarr v2/v3 dataset reader and writer bridging to `netcdf-core`.

use crate::codec::{
    decode_pipeline, encode_pipeline, transpose_bytes, CodecLimits, CodecRegistry, CodecSpec,
};
use crate::dtype::{Endian, ZarrDType};
use crate::error::{Error, Result};
use crate::io_util::{
    checked_div_ceil_u64, checked_product_usize, ensure_decoded_len, row_major_strides,
    unravel_index,
};
use crate::key::{join_key, parse_nczarr_uri, validate_store_prefix, StoreKind};
use crate::metadata::v2::{self, ZARRAY_KEY, ZATTRS_KEY, ZGROUP_KEY, ZMETADATA_KEY};
use crate::metadata::v3::{self, ZARR_JSON_KEY};
use crate::metadata::{ArrayMetadata, ArrayOrder, ChunkKeyEncoding, GroupMetadata, ZarrFormat};
use crate::sharding::{ShardIndex, ShardingConfig, MIN_PARALLEL_INNER_ENCODES};
use crate::store::{
    ByteRange, DirectoryStore, ZarrStore, ZipStore, MIN_PARALLEL_STORE_KEYS,
    MIN_PARALLEL_STORE_RANGES,
};
use netcdf_core::{NcAttribute, NcDimension, NcGroup, NcSliceInfo, NcSliceInfoElem, NcVariable};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Minimum shard count before parallelizing shard-level fetches or outer shard decodes.
const MIN_PARALLEL_SHARD_FETCHES: usize = MIN_PARALLEL_STORE_RANGES;

/// Minimum inner chunk count before parallelizing inner chunk or shard-index decodes.
const MIN_PARALLEL_INNER_DECODES: usize = 4;

/// Minimum chunk count before parallelizing unsharded chunk fetches and decodes.
const MIN_PARALLEL_UNSHARDED_CHUNKS: usize = MIN_PARALLEL_STORE_KEYS;

/// Options controlling how an NCZarr/Zarr store is opened and decoded.
#[derive(Clone)]
pub struct OpenOptions {
    /// Attempt a single-request `.zmetadata` open before probing individual metadata keys.
    pub try_consolidated: bool,
    /// Resource limits enforced against untrusted metadata, chunks, and ZIP archives.
    pub limits: CodecLimits,
    /// Custom codec registry for non-built-in filters/compressors.
    pub registry: CodecRegistry,
    /// Optional thread cap forwarded to `netcdf-planner` (requires `rayon` feature).
    pub num_threads: Option<usize>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            try_consolidated: true,
            limits: CodecLimits::default(),
            registry: CodecRegistry::new(),
            num_threads: None,
        }
    }
}

/// Opened NCZarr v2 or Zarr v2/v3 dataset backed by any [`ZarrStore`].
pub struct NczarrDataset {
    store: Arc<dyn ZarrStore>,
    format: ZarrFormat,
    groups: BTreeMap<String, GroupMetadata>,
    arrays: BTreeMap<String, ArrayMetadata>,
    root_nc_group: NcGroup,
    options: OpenOptions,
}

impl NczarrDataset {
    /// Open an NCZarr/Zarr dataset from a URI (`file:///...#mode=nczarr,file|zip` or bare path).
    pub fn open_uri(uri: &str, options: OpenOptions) -> Result<Self> {
        let parsed = parse_nczarr_uri(uri)?;
        match parsed.store_kind {
            StoreKind::File => {
                let store = DirectoryStore::open(&parsed.target)?;
                Self::open(Arc::new(store), options)
            }
            StoreKind::Zip => {
                let store = ZipStore::open_with_limits(&parsed.target, options.limits)?;
                Self::open(Arc::new(store), options)
            }
            other => Err(Error::InvalidUri(format!(
                "URI backend {other:?} requires passing a custom ObjectStoreAdapter or MemoryStore to NczarrDataset::open"
            ))),
        }
    }

    /// Open an NCZarr/Zarr dataset from any [`ZarrStore`].
    ///
    /// When `options.try_consolidated` is `true` and `.zmetadata` exists, metadata loading
    /// performs strictly one store `get(".zmetadata")` call.
    pub fn open(store: Arc<dyn ZarrStore>, options: OpenOptions) -> Result<Self> {
        if options.try_consolidated {
            if let Some(raw_meta) = store.get(ZMETADATA_KEY)? {
                let hier =
                    v2::parse_consolidated_metadata(&raw_meta, &options.limits, &options.registry)?;
                let root_nc_group = build_nc_group_tree("", &hier.groups, &hier.arrays);
                return Ok(Self {
                    store,
                    format: hier.format,
                    groups: hier.groups,
                    arrays: hier.arrays,
                    root_nc_group,
                    options,
                });
            }
        }

        if let Some(raw_v3) = store.get(ZARR_JSON_KEY)? {
            let hier = v3::load_hierarchy_from_store(
                store.as_ref(),
                &raw_v3,
                &options.limits,
                &options.registry,
            )?;
            let root_nc_group = build_nc_group_tree("", &hier.groups, &hier.arrays);
            return Ok(Self {
                store,
                format: ZarrFormat::ZarrV3,
                groups: hier.groups,
                arrays: hier.arrays,
                root_nc_group,
                options,
            });
        }

        let hier =
            v2::load_hierarchy_from_store(store.as_ref(), &options.limits, &options.registry)?;
        let root_nc_group = build_nc_group_tree("", &hier.groups, &hier.arrays);
        Ok(Self {
            store,
            format: hier.format,
            groups: hier.groups,
            arrays: hier.arrays,
            root_nc_group,
            options,
        })
    }

    /// Detected store format flavor.
    pub fn format(&self) -> ZarrFormat {
        self.format
    }

    /// Access the unified `netcdf-core` root group tree.
    pub fn root_group(&self) -> &NcGroup {
        &self.root_nc_group
    }

    /// Look up raw parsed group metadata by normalized path (`""` for root).
    pub fn group_metadata(&self, path: &str) -> Option<&GroupMetadata> {
        let norm = path.trim_matches('/');
        self.groups.get(norm)
    }

    /// Look up raw parsed array metadata by normalized path (e.g. `"temp"` or `"sub/v"`).
    pub fn array_metadata(&self, path: &str) -> Option<&ArrayMetadata> {
        let norm = path.trim_matches('/');
        self.arrays.get(norm)
    }

    /// Read a single unsharded chunk or a single inner chunk of a sharded Zarr v3 array.
    ///
    /// For `sharding_indexed` arrays, this issues only the shard index range fetch and
    /// the target inner chunk byte range fetch.
    pub fn read_chunk_bytes(&self, var_path: &str, chunk_coords: &[u64]) -> Result<Vec<u8>> {
        let meta = self.require_array(var_path)?;
        let elem_size = require_fixed_elem_size(&meta.dtype)?;
        if let Some(shard) = &meta.sharding {
            let (array_codecs, bytes_codecs) = split_outer_codecs(&meta.codecs);
            let apply_raw_f_order = needs_raw_f_order(meta);
            let has_array_transform = !array_codecs.is_empty() || apply_raw_f_order;
            if !has_array_transform {
                let inners_per_shard = shard.chunks_per_shard(&meta.chunk_shape)?;
                let (shard_coords, local_coords) =
                    split_shard_coords(chunk_coords, &inners_per_shard)?;
                let shard_key = meta.key_encoding.chunk_key(&meta.path, &shard_coords);
                let inner_elems =
                    checked_product_usize(&shard.chunk_shape, "inner chunk elements")?;
                let maybe = if bytes_codecs.is_empty() {
                    shard.fetch_inner_chunk(
                        self.store.as_ref(),
                        &shard_key,
                        &meta.chunk_shape,
                        &local_coords,
                        elem_size,
                        &self.options.limits,
                        &self.options.registry,
                    )?
                } else if let Some(raw_shard) = self.store.get(&shard_key)? {
                    let decoded_shard =
                        decode_outer_bytes_codecs(raw_shard, &bytes_codecs, &self.options)?;
                    let index = shard.decode_index_from_shard_bytes(
                        &decoded_shard,
                        &meta.chunk_shape,
                        &self.options.limits,
                        &self.options.registry,
                    )?;
                    shard.decode_inner_chunk_from_shard_bytes(
                        &decoded_shard,
                        &meta.chunk_shape,
                        &index,
                        &local_coords,
                        elem_size,
                        &self.options.limits,
                        &self.options.registry,
                    )?
                } else {
                    None
                };
                return match maybe {
                    Some(bytes) => Ok(bytes),
                    None => fill_buffer(&meta.fill_value, inner_elems),
                };
            }

            let logical_inner = logical_inner_chunk_shape(&shard.chunk_shape, &array_codecs)?;
            if chunk_coords.len() != logical_inner.len() {
                return Err(Error::InvalidShape(format!(
                    "chunk coords rank {} != array rank {}",
                    chunk_coords.len(),
                    logical_inner.len()
                )));
            }
            let mut shard_coords = Vec::with_capacity(chunk_coords.len());
            let mut local_coords = Vec::with_capacity(chunk_coords.len());
            for (&c, (&ss, &is)) in chunk_coords
                .iter()
                .zip(meta.chunk_shape.iter().zip(logical_inner.iter()))
            {
                let per_shard = checked_div_ceil_u64(ss, is, "logical inner chunks per shard")?;
                shard_coords.push(c / per_shard);
                local_coords.push(c % per_shard);
            }
            let shard_key = meta.key_encoding.chunk_key(&meta.path, &shard_coords);
            let physical_shape = forward_array_shape(&meta.chunk_shape, &array_codecs)?;
            let n_inner = count_grid_chunks(&shard.chunks_per_shard(&physical_shape)?)?;
            let shard_buf = with_configured_threads_if(
                self.options.num_threads,
                n_inner >= MIN_PARALLEL_INNER_DECODES,
                || {
                    decode_full_logical_shard(
                        self.store.as_ref(),
                        meta,
                        shard,
                        &shard_key,
                        &array_codecs,
                        &bytes_codecs,
                        elem_size,
                        &self.options,
                    )
                },
            )?;
            let shard_shape_usize = u64_dims_to_usize(&meta.chunk_shape, "shard dim")?;
            let shard_strides = row_major_strides(&shard_shape_usize)?;
            let origin: Vec<u64> = local_coords
                .iter()
                .zip(logical_inner.iter())
                .map(|(&lc, &is)| lc.checked_mul(is))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::InvalidShape("inner chunk origin overflow".into()))?;
            return extract_tile(
                &shard_buf,
                &meta.chunk_shape,
                &shard_strides,
                &origin,
                &logical_inner,
                &meta.fill_value,
                elem_size,
            );
        }

        let key = meta.key_encoding.chunk_key(&meta.path, chunk_coords);
        let chunk_elems = checked_product_usize(&meta.chunk_shape, "chunk elements")?;
        let Some(raw) = self.store.get(&key)? else {
            return fill_buffer(&meta.fill_value, chunk_elems);
        };
        decode_v2_or_v3_chunk(meta, raw, elem_size, &self.options)
    }

    /// Read a single unsharded chunk of a `VLenString` variable as UTF-8 strings.
    #[inline(never)]
    pub fn read_chunk_strings(&self, var_path: &str, chunk_coords: &[u64]) -> Result<Vec<String>> {
        let meta = self.require_array(var_path)?;
        require_unsharded_vlen_string(meta, var_path)?;
        if chunk_coords.len() != meta.shape.len() {
            return Err(Error::InvalidShape(format!(
                "chunk coords rank {} != array rank {}",
                chunk_coords.len(),
                meta.shape.len()
            )));
        }
        let key = meta.key_encoding.chunk_key(&meta.path, chunk_coords);
        let chunk_elems = checked_product_usize(&meta.chunk_shape, "chunk elements")?;
        let fill_str = vlen_fill_string(meta);
        let Some(raw) = self.store.get(&key)? else {
            return Ok(vec![fill_str; chunk_elems]);
        };
        decode_vlen_chunk_strings(meta, raw, chunk_elems, &self.options)
    }

    /// Read an entire `VLenString` variable in row-major order.
    pub fn read_variable_strings(&self, var_path: &str) -> Result<Vec<String>> {
        let meta = self.require_array(var_path)?;
        let logical_ndim = if meta.is_scalar { 0 } else { meta.shape.len() };
        let slice = NcSliceInfo::all(logical_ndim);
        self.read_variable_slice_strings(var_path, &slice)
    }

    /// Read a hyperslab slice of a `VLenString` variable in row-major order.
    #[inline(never)]
    pub fn read_variable_slice_strings(
        &self,
        var_path: &str,
        slice: &NcSliceInfo,
    ) -> Result<Vec<String>> {
        let meta = self.require_array(var_path)?;
        require_unsharded_vlen_string(meta, var_path)?;
        let (ranges, out_shape, total_out_elems) = resolve_slice_ranges(meta, slice)?;
        let fill_str = vlen_fill_string(meta);
        let mut output = vec![fill_str.clone(); total_out_elems];
        if total_out_elems == 0 {
            return Ok(output);
        }
        let tile_shape = meta.chunk_shape.as_slice();
        let tile_shape_usize = u64_dims_to_usize(tile_shape, "tile extent")?;
        let tile_coords_list = collect_overlapping_tiles(&ranges, tile_shape)?;
        let out_strides = row_major_strides(&out_shape)?;
        let tile_strides = row_major_strides(&tile_shape_usize)?;
        let chunk_elems = checked_product_usize(tile_shape, "chunk elements")?;

        let keys: Vec<String> = tile_coords_list
            .iter()
            .map(|c| meta.key_encoding.chunk_key(&meta.path, c))
            .collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let raw_items = with_configured_threads_if(
            self.options.num_threads,
            key_refs.len() >= MIN_PARALLEL_STORE_KEYS,
            || self.store.get_many(&key_refs),
        )?;
        for (coords, raw_opt) in tile_coords_list.iter().zip(raw_items) {
            let chunk_vals = match raw_opt {
                Some(raw) => decode_vlen_chunk_strings(meta, raw, chunk_elems, &self.options)?,
                None => vec![fill_str.clone(); chunk_elems],
            };
            copy_string_tile_into_slice(
                &chunk_vals,
                coords,
                tile_shape,
                &tile_strides,
                &ranges,
                &out_strides,
                &mut output,
            )?;
        }
        Ok(output)
    }

    /// Read an entire variable as native little-endian C-order bytes.
    pub fn read_variable_bytes(&self, var_path: &str) -> Result<Vec<u8>> {
        let meta = self.require_array(var_path)?;
        let logical_ndim = if meta.is_scalar { 0 } else { meta.shape.len() };
        let slice = NcSliceInfo::all(logical_ndim);
        self.read_variable_slice_bytes(var_path, &slice)
    }

    /// Read a hyperslab slice of a variable as native little-endian C-order bytes.
    pub fn read_variable_slice_bytes(
        &self,
        var_path: &str,
        slice: &NcSliceInfo,
    ) -> Result<Vec<u8>> {
        let meta = self.require_array(var_path)?;
        let elem_size = require_fixed_elem_size(&meta.dtype)?;
        let (ranges, out_shape, total_out_elems) = resolve_slice_ranges(meta, slice)?;
        let mut output = fill_buffer(&meta.fill_value, total_out_elems)?;
        if total_out_elems == 0 {
            return Ok(output);
        }

        let (array_codecs, bytes_codecs) = if meta.sharding.is_some() {
            split_outer_codecs(&meta.codecs)
        } else {
            (Vec::new(), Vec::new())
        };
        let has_shard_array_transform =
            meta.sharding.is_some() && (!array_codecs.is_empty() || needs_raw_f_order(meta));
        let tile_shape: &[u64] = match &meta.sharding {
            Some(s) if !has_shard_array_transform => s.chunk_shape.as_slice(),
            _ => &meta.chunk_shape,
        };
        let tile_shape_usize = u64_dims_to_usize(tile_shape, "tile extent")?;
        let tile_coords_list = collect_overlapping_tiles(&ranges, tile_shape)?;
        let n_tiles = tile_coords_list.len();
        let out_strides = row_major_strides(&out_shape)?;
        let tile_strides = row_major_strides(&tile_shape_usize)?;

        // Fetch tiles (batched/parallel for both sharded and unsharded arrays).
        let tile_buffers = if let Some(shard) = &meta.sharding {
            if has_shard_array_transform {
                let shard_keys: Vec<String> = tile_coords_list
                    .iter()
                    .map(|coords| meta.key_encoding.chunk_key(&meta.path, coords))
                    .collect();
                let shard_key_refs: Vec<&str> = shard_keys.iter().map(String::as_str).collect();
                let physical_shape = forward_array_shape(&meta.chunk_shape, &array_codecs)?;
                let n_inner_per_shard =
                    count_grid_chunks(&shard.chunks_per_shard(&physical_shape)?)?;
                let may_parallelize = shard_key_refs.len() >= MIN_PARALLEL_SHARD_FETCHES
                    || n_inner_per_shard >= MIN_PARALLEL_INNER_DECODES;
                with_configured_threads_if(self.options.num_threads, may_parallelize, || {
                    let raw_shards = self.store.get_many(&shard_key_refs)?;
                    map_maybe_parallel(raw_shards, MIN_PARALLEL_SHARD_FETCHES, |raw_opt| {
                        decode_full_logical_shard_bytes(
                            raw_opt,
                            meta,
                            shard,
                            &array_codecs,
                            &bytes_codecs,
                            elem_size,
                            &self.options,
                        )
                    })
                })?
            } else if bytes_codecs.is_empty() {
                let inners_per_shard = shard.chunks_per_shard(&meta.chunk_shape)?;
                let inner_elems =
                    checked_product_usize(&shard.chunk_shape, "inner chunk elements")?;
                let idx_len = shard.encoded_index_len(&meta.chunk_shape)?;
                let idx_range = shard.index_byte_range(&meta.chunk_shape)?;
                let (unique_shard_keys, tile_plans) =
                    group_tiles_by_shard(meta, &tile_coords_list, &inners_per_shard)?;
                let may_parallelize = unique_shard_keys.len() >= MIN_PARALLEL_SHARD_FETCHES
                    || n_tiles >= MIN_PARALLEL_SHARD_FETCHES;
                with_configured_threads_if(self.options.num_threads, may_parallelize, || {
                    let index_requests: Vec<(&str, ByteRange)> = unique_shard_keys
                        .iter()
                        .map(|k| (k.as_str(), idx_range))
                        .collect();
                    let raw_indices = self.store.get_ranges(&index_requests)?;
                    let indexed_raw: Vec<(&str, Option<Vec<u8>>)> = unique_shard_keys
                        .iter()
                        .map(String::as_str)
                        .zip(raw_indices)
                        .collect();
                    let decoded_indices: Vec<Option<ShardIndex>> = map_maybe_parallel(
                        indexed_raw,
                        MIN_PARALLEL_INNER_DECODES,
                        |(shard_key, raw_opt)| {
                            let Some(raw_index) = raw_opt else {
                                return Ok(None);
                            };
                            if u64::try_from(raw_index.len()).ok() != Some(idx_len) {
                                return Err(Error::InvalidMetadata(format!(
                                    "truncated shard index for '{shard_key}': got {} bytes, expected {idx_len}",
                                    raw_index.len()
                                )));
                            }
                            shard
                                .decode_index(
                                    &raw_index,
                                    &meta.chunk_shape,
                                    &self.options.limits,
                                    &self.options.registry,
                                )
                                .map(Some)
                        },
                    )?;

                    let mut chunk_tile_indices: Vec<usize> = Vec::with_capacity(n_tiles);
                    let mut chunk_requests: Vec<(&str, ByteRange)> = Vec::with_capacity(n_tiles);
                    for (tile_idx, (shard_idx, local_coords)) in tile_plans.iter().enumerate() {
                        if let Some(Some(idx)) = decoded_indices.get(*shard_idx) {
                            if let Some(range) = shard.inner_chunk_byte_range(
                                &meta.chunk_shape,
                                idx,
                                local_coords,
                                &self.options.limits,
                            )? {
                                if let Some(shard_key) = unique_shard_keys.get(*shard_idx) {
                                    chunk_tile_indices.push(tile_idx);
                                    chunk_requests.push((shard_key.as_str(), range));
                                }
                            }
                        }
                    }

                    let mut tile_slots: Vec<Option<Vec<u8>>> = vec![None; n_tiles];
                    if !chunk_requests.is_empty() {
                        let raw_chunks = self.store.get_ranges(&chunk_requests)?;
                        let decoded_chunks = map_maybe_parallel(
                            raw_chunks,
                            MIN_PARALLEL_INNER_DECODES,
                            |raw_opt| match raw_opt {
                                Some(raw) => shard
                                    .decode_inner_chunk_bytes(
                                        raw,
                                        elem_size,
                                        &self.options.limits,
                                        &self.options.registry,
                                    )
                                    .map(Some),
                                None => Ok(None),
                            },
                        )?;
                        for (tile_idx, buf_opt) in
                            chunk_tile_indices.into_iter().zip(decoded_chunks)
                        {
                            if let Some(slot) = tile_slots.get_mut(tile_idx) {
                                *slot = buf_opt;
                            }
                        }
                    }

                    tile_slots
                        .into_iter()
                        .map(|slot| match slot {
                            Some(b) => Ok(b),
                            None => fill_buffer(&meta.fill_value, inner_elems),
                        })
                        .collect::<Result<Vec<_>>>()
                })?
            } else {
                let inners_per_shard = shard.chunks_per_shard(&meta.chunk_shape)?;
                let inner_elems =
                    checked_product_usize(&shard.chunk_shape, "inner chunk elements")?;
                let (unique_shard_keys, tile_plans) =
                    group_tiles_by_shard(meta, &tile_coords_list, &inners_per_shard)?;
                let shard_key_refs: Vec<&str> =
                    unique_shard_keys.iter().map(String::as_str).collect();
                let may_parallelize = unique_shard_keys.len() >= MIN_PARALLEL_SHARD_FETCHES
                    || tile_plans.len() >= MIN_PARALLEL_INNER_DECODES;
                with_configured_threads_if(self.options.num_threads, may_parallelize, || {
                    let raw_shards = self.store.get_many(&shard_key_refs)?;
                    let decoded_shards: Vec<Option<(Vec<u8>, ShardIndex)>> =
                        map_maybe_parallel(raw_shards, MIN_PARALLEL_SHARD_FETCHES, |raw_opt| {
                            match raw_opt {
                                Some(raw_shard) => {
                                    let decoded = decode_outer_bytes_codecs(
                                        raw_shard,
                                        &bytes_codecs,
                                        &self.options,
                                    )?;
                                    let idx = shard.decode_index_from_shard_bytes(
                                        &decoded,
                                        &meta.chunk_shape,
                                        &self.options.limits,
                                        &self.options.registry,
                                    )?;
                                    Ok(Some((decoded, idx)))
                                }
                                None => Ok(None),
                            }
                        })?;
                    map_maybe_parallel(
                        tile_plans,
                        MIN_PARALLEL_INNER_DECODES,
                        |(shard_idx, local_coords)| {
                            let maybe = match decoded_shards.get(shard_idx).and_then(Option::as_ref)
                            {
                                Some((decoded, idx)) => shard.decode_inner_chunk_from_shard_bytes(
                                    decoded,
                                    &meta.chunk_shape,
                                    idx,
                                    &local_coords,
                                    elem_size,
                                    &self.options.limits,
                                    &self.options.registry,
                                )?,
                                None => None,
                            };
                            match maybe {
                                Some(b) => Ok(b),
                                None => fill_buffer(&meta.fill_value, inner_elems),
                            }
                        },
                    )
                })?
            }
        } else {
            let keys: Vec<String> = tile_coords_list
                .iter()
                .map(|c| meta.key_encoding.chunk_key(&meta.path, c))
                .collect();
            let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            let chunk_elems = checked_product_usize(tile_shape, "chunk elements")?;
            let decode_one = |raw_opt: Option<Vec<u8>>| -> Result<Vec<u8>> {
                match raw_opt {
                    Some(raw) => decode_v2_or_v3_chunk(meta, raw, elem_size, &self.options),
                    None => fill_buffer(&meta.fill_value, chunk_elems),
                }
            };
            let may_parallelize = key_refs.len() >= MIN_PARALLEL_UNSHARDED_CHUNKS;
            with_configured_threads_if(self.options.num_threads, may_parallelize, || {
                let raw_items = self.store.get_many(&key_refs)?;
                map_maybe_parallel(raw_items, MIN_PARALLEL_UNSHARDED_CHUNKS, decode_one)
            })?
        };

        // Scatter overlapping elements from each tile into `output`.
        for (coords, buf) in tile_coords_list.iter().zip(tile_buffers.iter()) {
            copy_tile_into_slice(
                buf,
                coords,
                tile_shape,
                &tile_strides,
                &ranges,
                &out_strides,
                elem_size,
                &mut output,
            )?;
        }

        Ok(output)
    }

    fn require_array(&self, var_path: &str) -> Result<&ArrayMetadata> {
        let norm = var_path.trim_matches('/');
        self.arrays
            .get(norm)
            .ok_or_else(|| Error::NotFound(format!("variable '{norm}' not found")))
    }
}

fn u64_dims_to_usize(dims: &[u64], label: &str) -> Result<Vec<usize>> {
    dims.iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| Error::InvalidShape(format!("{label} exceeds usize")))
        })
        .collect()
}

fn count_grid_chunks(grid: &[usize]) -> Result<usize> {
    grid.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("inner chunk count overflow".into()))
}

fn with_configured_threads_if<R: Send>(
    num_threads: Option<usize>,
    may_parallelize: bool,
    f: impl FnOnce() -> R + Send,
) -> R {
    #[cfg(feature = "rayon")]
    {
        if may_parallelize {
            return netcdf_planner::run_with_threads(num_threads, f);
        }
    }
    #[cfg(not(feature = "rayon"))]
    let _ = (num_threads, may_parallelize);
    f()
}

pub(crate) fn should_parallelize_count(count: usize, min_items: usize) -> bool {
    #[cfg(feature = "rayon")]
    {
        count >= min_items && netcdf_planner::should_parallelize(count, min_items)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (count, min_items);
        false
    }
}

pub(crate) fn for_each_index_maybe_parallel(
    len: usize,
    min_items: usize,
    f: &(dyn Fn(usize) -> Result<()> + Sync),
) -> Result<()> {
    #[cfg(feature = "rayon")]
    {
        if should_parallelize_count(len, min_items) {
            return netcdf_parallel::par_try_for_each_index(len, f);
        }
    }
    #[cfg(not(feature = "rayon"))]
    let _ = min_items;
    for idx in 0..len {
        f(idx)?;
    }
    Ok(())
}

pub(crate) fn map_index_maybe_parallel<T, F>(len: usize, min_items: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    #[cfg(feature = "rayon")]
    {
        if should_parallelize_count(len, min_items) {
            return netcdf_parallel::par_try_map_indexed_safe(len, &f);
        }
    }
    #[cfg(not(feature = "rayon"))]
    let _ = min_items;
    (0..len).map(f).collect()
}

pub(crate) fn map_maybe_parallel<T, U, F>(items: Vec<T>, min_items: usize, f: F) -> Result<Vec<U>>
where
    T: Send,
    U: Send,
    F: Fn(T) -> Result<U> + Sync + Send,
{
    #[cfg(feature = "rayon")]
    {
        if should_parallelize_count(items.len(), min_items) {
            return netcdf_parallel::par_try_map_vec(items, &f, &|| {
                Error::InvalidShape("parallel work slot already consumed".into())
            });
        }
    }
    #[cfg(not(feature = "rayon"))]
    let _ = min_items;
    items.into_iter().map(f).collect()
}

type GroupedShardTiles = (Vec<String>, Vec<(usize, Vec<usize>)>);

fn group_tiles_by_shard(
    meta: &ArrayMetadata,
    tile_coords_list: &[Vec<u64>],
    inners_per_shard: &[usize],
) -> Result<GroupedShardTiles> {
    if let [coords] = tile_coords_list {
        let (shard_coords, local_coords) = split_shard_coords(coords, inners_per_shard)?;
        let shard_key = meta.key_encoding.chunk_key(&meta.path, &shard_coords);
        return Ok((vec![shard_key], vec![(0, local_coords)]));
    }
    let mut unique_shard_keys: Vec<String> = Vec::new();
    let mut shard_key_to_idx: HashMap<String, usize> = HashMap::new();
    let mut tile_plans: Vec<(usize, Vec<usize>)> = Vec::with_capacity(tile_coords_list.len());
    for coords in tile_coords_list {
        let (shard_coords, local_coords) = split_shard_coords(coords, inners_per_shard)?;
        let shard_key = meta.key_encoding.chunk_key(&meta.path, &shard_coords);
        let shard_idx = match shard_key_to_idx.get(&shard_key) {
            Some(&idx) => idx,
            None => {
                let idx = unique_shard_keys.len();
                unique_shard_keys.push(shard_key.clone());
                shard_key_to_idx.insert(shard_key, idx);
                idx
            }
        };
        tile_plans.push((shard_idx, local_coords));
    }
    Ok((unique_shard_keys, tile_plans))
}

fn split_shard_coords(
    coords: &[u64],
    inners_per_shard: &[usize],
) -> Result<(Vec<u64>, Vec<usize>)> {
    if coords.len() != inners_per_shard.len() {
        return Err(Error::InvalidShape(format!(
            "chunk coords rank {} != array rank {}",
            coords.len(),
            inners_per_shard.len()
        )));
    }
    let mut shard_coords = Vec::with_capacity(coords.len());
    let mut local_coords = Vec::with_capacity(coords.len());
    for (&c, &per_shard) in coords.iter().zip(inners_per_shard.iter()) {
        let ps = per_shard as u64;
        shard_coords.push(c / ps);
        local_coords.push((c % ps) as usize);
    }
    Ok((shard_coords, local_coords))
}

fn split_outer_codecs(codecs: &[CodecSpec]) -> (Vec<CodecSpec>, Vec<CodecSpec>) {
    let mut array_codecs = Vec::new();
    let mut bytes_codecs = Vec::new();
    for c in codecs {
        if matches!(c, CodecSpec::Transpose { .. }) {
            array_codecs.push(c.clone());
        } else {
            bytes_codecs.push(c.clone());
        }
    }
    (array_codecs, bytes_codecs)
}

fn decode_outer_bytes_codecs(
    raw: Vec<u8>,
    bytes_codecs: &[CodecSpec],
    options: &OpenOptions,
) -> Result<Vec<u8>> {
    if bytes_codecs.is_empty() {
        return Ok(raw);
    }
    decode_pipeline(
        raw,
        bytes_codecs,
        &[],
        1,
        None,
        &options.limits,
        &options.registry,
    )
}

fn apply_outer_array_encode(
    mut data: Vec<u8>,
    logical_shape: &[u64],
    array_codecs: &[CodecSpec],
    apply_raw_f_order: bool,
    elem_size: usize,
    registry: &CodecRegistry,
) -> Result<(Vec<u8>, Vec<u64>)> {
    let mut cur_shape = logical_shape.to_vec();
    for codec in array_codecs {
        let cur_usize = u64_dims_to_usize(&cur_shape, "shard dim")?;
        data = encode_pipeline(
            data,
            std::slice::from_ref(codec),
            &cur_usize,
            elem_size,
            registry,
        )?;
        if let CodecSpec::Transpose { order: perm } = codec {
            cur_shape = perm.iter().map(|&ax| cur_shape[ax]).collect();
        }
    }
    if apply_raw_f_order && cur_shape.len() > 1 {
        let cur_usize = u64_dims_to_usize(&cur_shape, "shard dim")?;
        let rev_perm: Vec<usize> = (0..cur_shape.len()).rev().collect();
        data = transpose_bytes(&data, &cur_usize, elem_size, &rev_perm)?;
    }
    Ok((data, cur_shape))
}

fn forward_array_shape(logical_shape: &[u64], array_codecs: &[CodecSpec]) -> Result<Vec<u64>> {
    let mut cur = logical_shape.to_vec();
    for codec in array_codecs {
        if let CodecSpec::Transpose { order: perm } = codec {
            if perm.len() != cur.len() || perm.iter().any(|&ax| ax >= cur.len()) {
                return Err(Error::InvalidMetadata(format!(
                    "invalid transpose permutation {perm:?} for rank {}",
                    cur.len()
                )));
            }
            cur = perm.iter().map(|&ax| cur[ax]).collect();
        }
    }
    Ok(cur)
}

fn logical_inner_chunk_shape(
    physical_inner: &[u64],
    array_codecs: &[CodecSpec],
) -> Result<Vec<u64>> {
    let mut cur = physical_inner.to_vec();
    for codec in array_codecs.iter().rev() {
        if let CodecSpec::Transpose { order: perm } = codec {
            if perm.len() != cur.len() {
                return Err(Error::InvalidMetadata(format!(
                    "transpose order length {} != rank {}",
                    perm.len(),
                    cur.len()
                )));
            }
            let mut next = vec![0u64; cur.len()];
            for (dst_ax, &src_ax) in perm.iter().enumerate() {
                if src_ax >= cur.len() {
                    return Err(Error::InvalidMetadata(format!(
                        "invalid transpose axis {src_ax} for rank {}",
                        cur.len()
                    )));
                }
                next[src_ax] = cur[dst_ax];
            }
            cur = next;
        }
    }
    Ok(cur)
}

#[expect(clippy::too_many_arguments, reason = "internal Zarr shard decoder")]
fn decode_full_logical_shard(
    store: &dyn ZarrStore,
    meta: &ArrayMetadata,
    shard: &ShardingConfig,
    shard_key: &str,
    array_codecs: &[CodecSpec],
    bytes_codecs: &[CodecSpec],
    elem_size: usize,
    options: &OpenOptions,
) -> Result<Vec<u8>> {
    let raw_shard = store.get(shard_key)?;
    decode_full_logical_shard_bytes(
        raw_shard,
        meta,
        shard,
        array_codecs,
        bytes_codecs,
        elem_size,
        options,
    )
}

fn decode_full_logical_shard_bytes(
    raw_shard: Option<Vec<u8>>,
    meta: &ArrayMetadata,
    shard: &ShardingConfig,
    array_codecs: &[CodecSpec],
    bytes_codecs: &[CodecSpec],
    elem_size: usize,
    options: &OpenOptions,
) -> Result<Vec<u8>> {
    let logical_elems = checked_product_usize(&meta.chunk_shape, "shard elements")?;
    let mut physical_shape = forward_array_shape(&meta.chunk_shape, array_codecs)?;
    let Some(raw_shard) = raw_shard else {
        return fill_buffer(&meta.fill_value, logical_elems);
    };
    let decoded_shard_bytes = decode_outer_bytes_codecs(raw_shard, bytes_codecs, options)?;
    let index = shard.decode_index_from_shard_bytes(
        &decoded_shard_bytes,
        &physical_shape,
        &options.limits,
        &options.registry,
    )?;
    let grid = shard.chunks_per_shard(&physical_shape)?;
    let n_inner = count_grid_chunks(&grid)?;
    let physical_elems = checked_product_usize(&physical_shape, "physical shard elements")?;
    let mut physical_buf = fill_buffer(&meta.fill_value, physical_elems)?;
    let phys_usize = u64_dims_to_usize(&physical_shape, "shard dim")?;
    let inner_usize = u64_dims_to_usize(&shard.chunk_shape, "inner chunk dim")?;
    let out_strides = row_major_strides(&phys_usize)?;
    let tile_strides = row_major_strides(&inner_usize)?;
    let full_ranges: Vec<(u64, u64, u64)> = physical_shape.iter().map(|&d| (0, d, 1)).collect();

    let decode_inner = |iflat: usize| -> Result<Option<(Vec<u64>, Vec<u8>)>> {
        let icoords = unravel_index(iflat, &grid);
        match shard.decode_inner_chunk_from_shard_bytes(
            &decoded_shard_bytes,
            &physical_shape,
            &index,
            &icoords,
            elem_size,
            &options.limits,
            &options.registry,
        )? {
            Some(inner_buf) => {
                let coords_u64: Vec<u64> = icoords.iter().map(|&c| c as u64).collect();
                Ok(Some((coords_u64, inner_buf)))
            }
            None => Ok(None),
        }
    };
    let scatter_inner = |coords_u64: &[u64], inner_buf: &[u8], dst: &mut [u8]| -> Result<()> {
        copy_tile_into_slice(
            inner_buf,
            coords_u64,
            &shard.chunk_shape,
            &tile_strides,
            &full_ranges,
            &out_strides,
            elem_size,
            dst,
        )
    };
    let decode_all_serial = |dst: &mut [u8]| -> Result<()> {
        for iflat in 0..n_inner {
            if let Some((coords_u64, inner_buf)) = decode_inner(iflat)? {
                scatter_inner(&coords_u64, &inner_buf, dst)?;
            }
        }
        Ok(())
    };
    #[cfg(feature = "rayon")]
    if n_inner >= MIN_PARALLEL_INNER_DECODES
        && netcdf_planner::should_parallelize(n_inner, MIN_PARALLEL_INNER_DECODES)
    {
        let decoded_inners: Vec<Option<(Vec<u64>, Vec<u8>)>> =
            netcdf_parallel::par_try_map_indexed_safe(n_inner, &decode_inner)?;
        for (coords_u64, inner_buf) in decoded_inners.into_iter().flatten() {
            scatter_inner(&coords_u64, &inner_buf, &mut physical_buf)?;
        }
    } else {
        decode_all_serial(&mut physical_buf)?;
    }
    #[cfg(not(feature = "rayon"))]
    decode_all_serial(&mut physical_buf)?;

    if needs_raw_f_order(meta) && physical_shape.len() > 1 {
        let rev_shape: Vec<usize> = u64_dims_to_usize(&physical_shape, "shard dim")?
            .into_iter()
            .rev()
            .collect();
        let rev_perm: Vec<usize> = (0..physical_shape.len()).rev().collect();
        physical_buf = transpose_bytes(&physical_buf, &rev_shape, elem_size, &rev_perm)?;
    }

    let expected_logical_bytes = logical_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidShape("shard byte size overflow".into()))?;
    for codec in array_codecs.iter().rev() {
        let prev_shape = logical_inner_chunk_shape(&physical_shape, std::slice::from_ref(codec))?;
        let prev_usize = u64_dims_to_usize(&prev_shape, "shard dim")?;
        physical_buf = decode_pipeline(
            physical_buf,
            std::slice::from_ref(codec),
            &prev_usize,
            elem_size,
            Some(expected_logical_bytes),
            &options.limits,
            &options.registry,
        )?;
        physical_shape = prev_shape;
    }
    ensure_decoded_len("shard", physical_buf.len(), expected_logical_bytes)?;
    Ok(physical_buf)
}

fn decode_v2_or_v3_chunk(
    meta: &ArrayMetadata,
    raw: Vec<u8>,
    elem_size: usize,
    options: &OpenOptions,
) -> Result<Vec<u8>> {
    let chunk_shape_usize: Vec<usize> = meta
        .chunk_shape
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| Error::InvalidShape("chunk extent exceeds usize".into()))
        })
        .collect::<Result<_>>()?;
    let chunk_elems = checked_product_usize(&meta.chunk_shape, "chunk elements")?;
    let expected_bytes = chunk_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidShape("chunk byte size overflow".into()))?;
    let mut decoded = decode_pipeline(
        raw,
        &meta.codecs,
        &chunk_shape_usize,
        elem_size,
        Some(expected_bytes),
        &options.limits,
        &options.registry,
    )?;
    ensure_decoded_len("chunk", decoded.len(), expected_bytes)?;
    if needs_raw_f_order(meta) && chunk_shape_usize.len() > 1 {
        let rev_shape: Vec<usize> = chunk_shape_usize.iter().copied().rev().collect();
        let rev_perm: Vec<usize> = (0..chunk_shape_usize.len()).rev().collect();
        decoded = transpose_bytes(&decoded, &rev_shape, elem_size, &rev_perm)?;
    }
    Ok(decoded)
}

#[inline(never)]
#[expect(
    clippy::type_complexity,
    reason = "internal axis span and overlap count tuple"
)]
fn compute_tile_axis_spans(
    tile_coords: &[u64],
    tile_shape: &[u64],
    ranges: &[(u64, u64, u64)],
) -> Result<Option<(Vec<(u64, u64, u64, u64, u64)>, Vec<usize>)>> {
    let ndim = ranges.len();
    let mut axis_spans = Vec::with_capacity(ndim);
    let mut overlap_counts = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let (start, count, step) = ranges[d];
        let tile_lo = tile_coords[d]
            .checked_mul(tile_shape[d])
            .ok_or_else(|| Error::InvalidShape("tile lower bound overflow".into()))?;
        let tile_hi = tile_lo
            .checked_add(tile_shape[d])
            .ok_or_else(|| Error::InvalidShape("tile upper bound overflow".into()))?;
        let first_k = if start >= tile_lo {
            0
        } else {
            (tile_lo - start).div_ceil(step)
        };
        let end_val = tile_hi.saturating_sub(1);
        let last_k = if end_val < start {
            return Ok(None);
        } else {
            ((end_val - start) / step + 1).min(count)
        };
        if first_k >= last_k {
            return Ok(None);
        }
        axis_spans.push((first_k, last_k, tile_lo, start, step));
        overlap_counts.push((last_k - first_k) as usize);
    }
    Ok(Some((axis_spans, overlap_counts)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal tile-to-slice copy helper"
)]
fn copy_tile_into_slice(
    tile_buf: &[u8],
    tile_coords: &[u64],
    tile_shape: &[u64],
    tile_strides: &[usize],
    ranges: &[(u64, u64, u64)],
    out_strides: &[usize],
    elem_size: usize,
    output: &mut [u8],
) -> Result<()> {
    let ndim = ranges.len();
    if ndim == 0 {
        output[..elem_size].copy_from_slice(&tile_buf[..elem_size]);
        return Ok(());
    }

    let Some((axis_spans, overlap_counts)) =
        compute_tile_axis_spans(tile_coords, tile_shape, ranges)?
    else {
        return Ok(());
    };

    // Fast path for contiguous innermost axis copies.
    let total_rows = overlap_counts[..ndim - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("copy row count overflow".into()))?;
    let last_ax = ndim - 1;
    let (lk0, lk1, l_tile_lo, l_start, l_step) = axis_spans[last_ax];
    let last_len = (lk1 - lk0) as usize;
    let is_last_contig = l_step == 1;

    let mut row_stack = [0usize; 32];
    let mut row_heap;
    let row_rel: &mut [usize] = if last_ax <= row_stack.len() {
        &mut row_stack[..last_ax]
    } else {
        row_heap = vec![0usize; last_ax];
        &mut row_heap
    };
    for row_flat in 0..total_rows {
        let mut base_src = 0usize;
        let mut base_dst = 0usize;
        for d in 0..last_ax {
            let (fk, _, t_lo, s, st) = axis_spans[d];
            let k = fk + (row_rel[d] as u64);
            let global_idx = s + k * st;
            let local_idx = (global_idx - t_lo) as usize;
            base_src += local_idx * tile_strides[d];
            base_dst += (k as usize) * out_strides[d];
        }
        if is_last_contig {
            let g0 = l_start + lk0;
            let src_off = (base_src + ((g0 - l_tile_lo) as usize)) * elem_size;
            let dst_off = (base_dst + (lk0 as usize)) * elem_size;
            let span = last_len * elem_size;
            output[dst_off..dst_off + span].copy_from_slice(&tile_buf[src_off..src_off + span]);
        } else {
            for j in 0..last_len {
                let k = lk0 + (j as u64);
                let g = l_start + k * l_step;
                let src_off = (base_src + ((g - l_tile_lo) as usize)) * elem_size;
                let dst_off = (base_dst + (k as usize)) * elem_size;
                output[dst_off..dst_off + elem_size]
                    .copy_from_slice(&tile_buf[src_off..src_off + elem_size]);
            }
        }
        if row_flat + 1 < total_rows {
            for d in (0..last_ax).rev() {
                row_rel[d] += 1;
                if row_rel[d] < overlap_counts[d] {
                    break;
                }
                row_rel[d] = 0;
            }
        }
    }
    Ok(())
}

fn needs_raw_f_order(meta: &ArrayMetadata) -> bool {
    meta.order == ArrayOrder::F && meta.format != ZarrFormat::ZarrV3
}

fn require_fixed_elem_size(dtype: &ZarrDType) -> Result<usize> {
    let sz = dtype.byte_size();
    if sz == 0 {
        return Err(Error::UnsupportedType(
            "variable-length string arrays must be read/written via read_variable_strings/write_variable_strings".into(),
        ));
    }
    Ok(sz)
}

#[expect(
    clippy::type_complexity,
    reason = "internal resolved slice ranges, shape, and element count"
)]
fn resolve_slice_ranges(
    meta: &ArrayMetadata,
    slice: &NcSliceInfo,
) -> Result<(Vec<(u64, u64, u64)>, Vec<usize>, usize)> {
    let logical_ndim = if meta.is_scalar { 0 } else { meta.shape.len() };
    if slice.selections.len() != logical_ndim {
        return Err(Error::InvalidShape(format!(
            "slice rank {} != variable rank {logical_ndim}",
            slice.selections.len()
        )));
    }
    let ndim = meta.shape.len();
    let disk_selections: std::borrow::Cow<'_, [NcSliceInfoElem]> = if meta.is_scalar && ndim > 0 {
        std::borrow::Cow::Owned(vec![NcSliceInfoElem::Index(0); ndim])
    } else {
        std::borrow::Cow::Borrowed(&slice.selections)
    };
    let mut ranges = Vec::with_capacity(ndim);
    let mut out_shape = Vec::with_capacity(ndim);
    for (&dim_len, sel) in meta.shape.iter().zip(disk_selections.iter()) {
        match *sel {
            NcSliceInfoElem::Index(idx) => {
                if idx >= dim_len {
                    return Err(Error::InvalidShape(format!(
                        "slice index {idx} out of bounds for dim length {dim_len}"
                    )));
                }
                ranges.push((idx, 1u64, 1u64));
                out_shape.push(1usize);
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if step == 0 {
                    return Err(Error::InvalidArgument("slice step must be positive".into()));
                }
                let clamped_end = end.min(dim_len);
                let count = if start >= clamped_end {
                    0u64
                } else {
                    (clamped_end - start - 1) / step + 1
                };
                ranges.push((start, count, step));
                out_shape.push(usize::try_from(count).map_err(|_| {
                    Error::InvalidShape("output slice extent exceeds usize".into())
                })?);
            }
        }
    }
    let total_out_elems = out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("output slice element count overflow".into()))?;
    Ok((ranges, out_shape, total_out_elems))
}

fn collect_overlapping_tiles(
    ranges: &[(u64, u64, u64)],
    tile_shape: &[u64],
) -> Result<Vec<Vec<u64>>> {
    let ndim = ranges.len();
    let mut tile_ranges = Vec::with_capacity(ndim);
    for (&(start, count, step), &tlen) in ranges.iter().zip(tile_shape.iter()) {
        let last = (count - 1)
            .checked_mul(step)
            .and_then(|d| start.checked_add(d))
            .ok_or_else(|| Error::InvalidShape("slice upper bound overflow".into()))?;
        tile_ranges.push((start / tlen, last / tlen));
    }
    let tile_counts: Vec<usize> = tile_ranges
        .iter()
        .map(|&(t0, t1)| (t1 - t0 + 1) as usize)
        .collect();
    let n_tiles = tile_counts
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("overlapping tile count overflow".into()))?;
    let mut tile_coords_list = Vec::with_capacity(n_tiles);
    for flat in 0..n_tiles {
        let rel = unravel_index(flat, &tile_counts);
        let coords: Vec<u64> = rel
            .iter()
            .zip(tile_ranges.iter())
            .map(|(&r, &(t0, _))| t0 + (r as u64))
            .collect();
        tile_coords_list.push(coords);
    }
    Ok(tile_coords_list)
}

#[inline(never)]
fn require_unsharded_vlen_string(meta: &ArrayMetadata, var_path: &str) -> Result<()> {
    if meta.dtype != ZarrDType::VLenString {
        return Err(Error::UnsupportedType(format!(
            "variable '{var_path}' is {:?}, not VLenString",
            meta.dtype
        )));
    }
    if meta.sharding.is_some() {
        return Err(Error::UnsupportedType(
            "sharded variable-length string arrays are not supported".into(),
        ));
    }
    Ok(())
}

fn vlen_fill_string(meta: &ArrayMetadata) -> String {
    String::from_utf8_lossy(&meta.fill_value).into_owned()
}

/// Encode UTF-8 strings into the Zarr v2/v3 `vlen-utf8` wire format
/// (`u32_le count`, then `count` length-prefixed UTF-8 items).
#[inline(never)]
pub fn encode_vlen_utf8_chunk(strings: &[String]) -> Result<Vec<u8>> {
    let count = u32::try_from(strings.len())
        .map_err(|_| Error::Codec("vlen-utf8 chunk string count exceeds u32".into()))?;
    let total_bytes = strings
        .iter()
        .try_fold(4usize, |acc, s| acc.checked_add(4)?.checked_add(s.len()))
        .ok_or_else(|| Error::Codec("vlen-utf8 encoded chunk size overflows usize".into()))?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&count.to_le_bytes());
    for s in strings {
        let slen = u32::try_from(s.len())
            .map_err(|_| Error::Codec("vlen-utf8 string length exceeds u32".into()))?;
        out.extend_from_slice(&slen.to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    Ok(out)
}

/// Decode a Zarr v2/v3 `vlen-utf8` wire buffer into `expected_elems` UTF-8 strings.
#[inline(never)]
pub fn decode_vlen_utf8_chunk(
    raw: &[u8],
    expected_elems: usize,
    max_chunk_bytes: usize,
) -> Result<Vec<String>> {
    if raw.len() > max_chunk_bytes {
        return Err(Error::Codec(format!(
            "vlen-utf8 chunk ({} bytes) exceeds max_chunk_bytes ({max_chunk_bytes})",
            raw.len()
        )));
    }
    if raw.len() < 4 {
        return Err(Error::Codec("truncated vlen-utf8 chunk header".into()));
    }
    let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if count != expected_elems {
        return Err(Error::Codec(format!(
            "vlen-utf8 chunk element count {count} != expected {expected_elems}"
        )));
    }
    let min_wire_bytes = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| Error::Codec("vlen-utf8 header length overflow".into()))?;
    if min_wire_bytes > raw.len() {
        return Err(Error::Codec(format!(
            "truncated vlen-utf8 chunk: need at least {min_wire_bytes} bytes for {count} strings, got {}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    let mut pos = 4usize;
    for _ in 0..count {
        let len_end = pos
            .checked_add(4)
            .ok_or_else(|| Error::Codec("vlen-utf8 offset overflow".into()))?;
        if len_end > raw.len() {
            return Err(Error::Codec("truncated vlen-utf8 string length".into()));
        }
        let slen =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos = len_end;
        let str_end = pos
            .checked_add(slen)
            .ok_or_else(|| Error::Codec("vlen-utf8 string end overflow".into()))?;
        if str_end > raw.len() {
            return Err(Error::Codec("truncated vlen-utf8 string payload".into()));
        }
        let s = std::str::from_utf8(&raw[pos..str_end])
            .map_err(|e| Error::Codec(format!("invalid UTF-8 in vlen-utf8 chunk: {e}")))?;
        out.push(s.to_string());
        pos = str_end;
    }
    if pos != raw.len() {
        return Err(Error::Codec(format!(
            "vlen-utf8 chunk has {} trailing byte(s)",
            raw.len() - pos
        )));
    }
    Ok(out)
}

#[inline(never)]
fn transpose_string_items(
    items: &[String],
    shape: &[usize],
    perm: &[usize],
) -> Result<Vec<String>> {
    let ndim = shape.len();
    crate::codec::validate_permutation(perm, ndim)?;
    if ndim <= 1 || perm.iter().enumerate().all(|(i, &ax)| i == ax) {
        return Ok(items.to_vec());
    }
    let src_strides = row_major_strides(shape)?;
    let dst_shape: Vec<usize> = perm.iter().map(|&ax| shape[ax]).collect();
    let dst_strides = row_major_strides(&dst_shape)?;
    let mut out = vec![String::new(); items.len()];
    let mut coords = vec![0usize; ndim];
    for (src_flat, item) in items.iter().enumerate() {
        let mut rem = src_flat;
        for d in 0..ndim {
            coords[d] = rem / src_strides[d];
            rem %= src_strides[d];
        }
        let mut dst_flat = 0usize;
        for d in 0..ndim {
            dst_flat += coords[perm[d]] * dst_strides[d];
        }
        out[dst_flat] = item.clone();
    }
    Ok(out)
}

#[inline(never)]
fn decode_vlen_chunk_strings(
    meta: &ArrayMetadata,
    raw: Vec<u8>,
    chunk_elems: usize,
    options: &OpenOptions,
) -> Result<Vec<String>> {
    let (array_codecs, bytes_codecs) = split_outer_codecs(&meta.codecs);
    let decompressed = if bytes_codecs.is_empty() {
        raw
    } else {
        decode_pipeline(
            raw,
            &bytes_codecs,
            &[],
            1,
            None,
            &options.limits,
            &options.registry,
        )?
    };
    let mut items =
        decode_vlen_utf8_chunk(&decompressed, chunk_elems, options.limits.max_chunk_bytes)?;
    let mut cur_shape = u64_dims_to_usize(&meta.chunk_shape, "chunk extent")?;
    for codec in &array_codecs {
        if let CodecSpec::Transpose { order } = codec {
            crate::codec::validate_permutation(order, cur_shape.len())?;
            cur_shape = order.iter().map(|&ax| cur_shape[ax]).collect();
        }
    }
    if needs_raw_f_order(meta) && cur_shape.len() > 1 {
        let rev_shape: Vec<usize> = cur_shape.iter().copied().rev().collect();
        let rev_perm: Vec<usize> = (0..cur_shape.len()).rev().collect();
        items = transpose_string_items(&items, &rev_shape, &rev_perm)?;
    }
    for codec in array_codecs.iter().rev() {
        if let CodecSpec::Transpose { order } = codec {
            let inv = crate::codec::invert_permutation(order, cur_shape.len())?;
            items = transpose_string_items(&items, &cur_shape, &inv)?;
            let mut prev = vec![0usize; cur_shape.len()];
            for (dst_ax, &src_ax) in order.iter().enumerate() {
                prev[src_ax] = cur_shape[dst_ax];
            }
            cur_shape = prev;
        }
    }
    Ok(items)
}

#[inline(never)]
fn copy_string_tile_into_slice(
    tile_vals: &[String],
    tile_coords: &[u64],
    tile_shape: &[u64],
    tile_strides: &[usize],
    ranges: &[(u64, u64, u64)],
    out_strides: &[usize],
    output: &mut [String],
) -> Result<()> {
    let ndim = ranges.len();
    if ndim == 0 {
        output[0] = tile_vals[0].clone();
        return Ok(());
    }
    let Some((axis_spans, overlap_counts)) =
        compute_tile_axis_spans(tile_coords, tile_shape, ranges)?
    else {
        return Ok(());
    };
    let total = overlap_counts
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("string copy element count overflow".into()))?;
    let mut rel = vec![0usize; ndim];
    for flat in 0..total {
        let mut src_idx = 0usize;
        let mut dst_idx = 0usize;
        for d in 0..ndim {
            let (fk, _, t_lo, s, st) = axis_spans[d];
            let k = fk + (rel[d] as u64);
            let g = s + k * st;
            src_idx += ((g - t_lo) as usize) * tile_strides[d];
            dst_idx += (k as usize) * out_strides[d];
        }
        output[dst_idx] = tile_vals[src_idx].clone();
        if flat + 1 < total {
            for d in (0..ndim).rev() {
                rel[d] += 1;
                if rel[d] < overlap_counts[d] {
                    break;
                }
                rel[d] = 0;
            }
        }
    }
    Ok(())
}

fn fill_buffer(fill_elem: &[u8], count: usize) -> Result<Vec<u8>> {
    if fill_elem.is_empty() || count == 0 {
        return Ok(Vec::new());
    }
    let total = fill_elem
        .len()
        .checked_mul(count)
        .ok_or_else(|| Error::InvalidShape("fill buffer byte size overflow".into()))?;
    if fill_elem.len() == 1 {
        return Ok(vec![fill_elem[0]; total]);
    }
    let mut out = vec![0u8; total];
    let first = fill_elem.len().min(total);
    out[..first].copy_from_slice(&fill_elem[..first]);
    let mut filled = first;
    while filled < total {
        let step = filled.min(total - filled);
        out.copy_within(..step, filled);
        filled += step;
    }
    Ok(out)
}

fn build_nc_group_tree(
    path: &str,
    groups: &BTreeMap<String, GroupMetadata>,
    arrays: &BTreeMap<String, ArrayMetadata>,
) -> NcGroup {
    let Some(gmeta) = groups.get(path) else {
        return NcGroup {
            name: "/".to_string(),
            dimensions: Vec::new(),
            variables: Vec::new(),
            attributes: Vec::new(),
            groups: Vec::new(),
        };
    };

    let name = if path.is_empty() {
        "/".to_string()
    } else {
        path.rsplit('/').next().unwrap_or(path).to_string()
    };

    let mut variables = Vec::with_capacity(gmeta.array_names.len());
    for arr_name in &gmeta.array_names {
        let ap = if path.is_empty() {
            arr_name.clone()
        } else {
            format!("{path}/{arr_name}")
        };
        let Some(ameta) = arrays.get(&ap) else {
            continue;
        };
        let dims: Vec<NcDimension> = if ameta.is_scalar {
            Vec::new()
        } else {
            ameta
                .shape
                .iter()
                .enumerate()
                .map(|(i, &sz)| {
                    let dname = ameta
                        .dim_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("dim_{i}"));
                    let is_unlim =
                        find_dim_in_ancestors(groups, path, &dname).is_some_and(|d| d.is_unlimited);
                    NcDimension {
                        name: dname,
                        size: sz,
                        is_unlimited: is_unlim,
                    }
                })
                .collect()
        };
        variables.push(NcVariable {
            name: arr_name.clone(),
            dimensions: dims,
            dtype: ameta.dtype.to_nc_type(),
            attributes: ameta.attributes.clone(),
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: if ameta.is_scalar {
                None
            } else {
                Some(ameta.chunk_shape.clone())
            },
        });
    }

    let mut children = Vec::with_capacity(gmeta.child_group_names.len());
    for child_name in &gmeta.child_group_names {
        let cp = if path.is_empty() {
            child_name.clone()
        } else {
            format!("{path}/{child_name}")
        };
        if groups.contains_key(&cp) {
            children.push(build_nc_group_tree(&cp, groups, arrays));
        }
    }

    NcGroup {
        name,
        dimensions: gmeta.dimensions.clone(),
        variables,
        attributes: gmeta.attributes.clone(),
        groups: children,
    }
}

fn find_dim_with_owner<'a>(
    groups: &'a BTreeMap<String, GroupMetadata>,
    mut group_path: &'a str,
    dim_name: &str,
) -> Option<(&'a str, &'a NcDimension)> {
    loop {
        if let Some(g) = groups.get(group_path) {
            if let Some(d) = g.dimensions.iter().find(|d| d.name == dim_name) {
                return Some((group_path, d));
            }
        }
        if group_path.is_empty() {
            return None;
        }
        group_path = group_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
    }
}

fn find_dim_in_ancestors<'a>(
    groups: &'a BTreeMap<String, GroupMetadata>,
    group_path: &'a str,
    dim_name: &str,
) -> Option<&'a NcDimension> {
    find_dim_with_owner(groups, group_path, dim_name).map(|(_, d)| d)
}

/// Options controlling how [`NczarrWriter`] emits metadata and chunks.
#[derive(Clone)]
pub struct WriteOptions {
    /// Emit consolidated `.zmetadata` for Zarr v2 / NCZarr v2 stores on `finish()`.
    pub consolidate: bool,
    /// Dimension separator for Zarr v2 / NCZarr v2 (`'.'` or `'/'`) and Zarr v3 (`'/'` or `'.'`).
    pub separator: char,
    /// Custom codec registry for non-built-in encoders.
    pub registry: CodecRegistry,
    /// Optional thread cap forwarded to `netcdf-planner` (requires `rayon` feature).
    pub num_threads: Option<usize>,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            consolidate: true,
            separator: '.',
            registry: CodecRegistry::new(),
            num_threads: None,
        }
    }
}

/// Variable creation specification for [`NczarrWriter::define_variable`].
#[derive(Debug, Clone)]
pub struct VariableSpec {
    pub name: String,
    pub dtype: ZarrDType,
    pub endian: Endian,
    pub dim_names: Vec<String>,
    pub chunk_shape: Vec<u64>,
    pub fill_value: Option<Vec<u8>>,
    pub order: ArrayOrder,
    pub codecs: Vec<CodecSpec>,
    /// Optional Zarr v3 sharding configuration (`chunk_shape` becomes the shard shape).
    pub sharding: Option<ShardingConfig>,
    pub is_scalar: bool,
    pub attributes: Vec<NcAttribute>,
}

impl VariableSpec {
    /// Construct a standard C-order little-endian variable specification.
    pub fn new(
        name: impl Into<String>,
        dtype: ZarrDType,
        dim_names: Vec<String>,
        chunk_shape: Vec<u64>,
    ) -> Self {
        let fill_value = Some(dtype.default_nc_fill_bytes());
        Self {
            name: name.into(),
            dtype,
            endian: Endian::Little,
            dim_names,
            chunk_shape,
            fill_value,
            order: ArrayOrder::C,
            codecs: Vec::new(),
            sharding: None,
            is_scalar: false,
            attributes: Vec::new(),
        }
    }
}

/// Writer producing NCZarr v2, Zarr v2, or Zarr v3 stores (including `sharding_indexed`).
pub struct NczarrWriter {
    store: Arc<dyn ZarrStore>,
    format: ZarrFormat,
    options: WriteOptions,
    groups: BTreeMap<String, GroupMetadata>,
    arrays: BTreeMap<String, ArrayMetadata>,
    dim_registry: BTreeMap<String, String>,
}

impl NczarrWriter {
    /// Initialize a new NCZarr/Zarr writer over any writable [`ZarrStore`].
    pub fn new(
        store: Arc<dyn ZarrStore>,
        format: ZarrFormat,
        options: WriteOptions,
    ) -> Result<Self> {
        if !store.supports_write() {
            return Err(Error::ReadOnlyStore("target store is read-only".into()));
        }
        let mut groups = BTreeMap::new();
        groups.insert(
            String::new(),
            GroupMetadata {
                path: String::new(),
                format,
                dimensions: Vec::new(),
                attributes: Vec::new(),
                array_names: Vec::new(),
                child_group_names: Vec::new(),
                superblock_version: if format == ZarrFormat::NczarrV2 {
                    Some(v2::NCZARR_VERSION.to_string())
                } else {
                    None
                },
            },
        );
        Ok(Self {
            store,
            format,
            options,
            groups,
            arrays: BTreeMap::new(),
            dim_registry: BTreeMap::new(),
        })
    }

    /// Create a nested group (and any missing parent groups).
    pub fn create_group(&mut self, path: &str) -> Result<()> {
        let norm = validate_store_prefix(path)?;
        if norm.is_empty() {
            return Ok(());
        }
        let mut cur = String::new();
        for seg in norm.split('/') {
            let parent = cur.clone();
            cur = if cur.is_empty() {
                seg.to_string()
            } else {
                format!("{cur}/{seg}")
            };
            if !self.groups.contains_key(&cur) {
                self.groups.insert(
                    cur.clone(),
                    GroupMetadata {
                        path: cur.clone(),
                        format: self.format,
                        dimensions: Vec::new(),
                        attributes: Vec::new(),
                        array_names: Vec::new(),
                        child_group_names: Vec::new(),
                        superblock_version: None,
                    },
                );
                if let Some(pg) = self.groups.get_mut(&parent) {
                    if !pg.child_group_names.iter().any(|n| n == seg) {
                        pg.child_group_names.push(seg.to_string());
                    }
                }
            }
        }
        Ok(())
    }

    /// Define a dimension in `group_path` (`""` for root).
    pub fn define_dimension(
        &mut self,
        group_path: &str,
        name: impl Into<String>,
        size: u64,
        is_unlimited: bool,
    ) -> Result<()> {
        let norm = validate_store_prefix(group_path)?;
        if !self.groups.contains_key(&norm) {
            return Err(Error::NotFound(format!("group '{norm}' not found")));
        }
        let dim_name = name.into();
        let full_ref = if norm.is_empty() {
            format!("/{dim_name}")
        } else {
            format!("/{norm}/{dim_name}")
        };
        if let Some(g) = self.groups.get_mut(&norm) {
            if let Some(existing) = g.dimensions.iter_mut().find(|d| d.name == dim_name) {
                existing.size = size;
                existing.is_unlimited = is_unlimited;
            } else {
                g.dimensions.push(NcDimension {
                    name: dim_name.clone(),
                    size,
                    is_unlimited,
                });
            }
        }
        self.dim_registry
            .insert(format!("{norm}:{dim_name}"), full_ref);
        Ok(())
    }

    /// Attach or replace a group attribute.
    pub fn set_group_attribute(&mut self, group_path: &str, attr: NcAttribute) -> Result<()> {
        let norm = validate_store_prefix(group_path)?;
        let g = self
            .groups
            .get_mut(&norm)
            .ok_or_else(|| Error::NotFound(format!("group '{norm}' not found")))?;
        if let Some(existing) = g.attributes.iter_mut().find(|a| a.name == attr.name) {
            existing.value = attr.value;
        } else {
            g.attributes.push(attr);
        }
        Ok(())
    }

    /// Define a variable inside `group_path`.
    pub fn define_variable(&mut self, group_path: &str, spec: VariableSpec) -> Result<String> {
        let norm = validate_store_prefix(group_path)?;
        if !self.groups.contains_key(&norm) {
            return Err(Error::NotFound(format!("group '{norm}' not found")));
        }
        let full_path = if norm.is_empty() {
            spec.name.clone()
        } else {
            format!("{norm}/{}", spec.name)
        };
        let is_scalar = spec.is_scalar || spec.dim_names.is_empty();
        let shape: Vec<u64> = if is_scalar {
            match self.format {
                ZarrFormat::NczarrV2 => vec![1],
                ZarrFormat::ZarrV2 | ZarrFormat::ZarrV3 => Vec::new(),
            }
        } else {
            let mut dims = Vec::with_capacity(spec.dim_names.len());
            for dn in &spec.dim_names {
                let d = find_dim_in_ancestors(&self.groups, &norm, dn).ok_or_else(|| {
                    Error::InvalidMetadata(format!(
                        "dimension '{dn}' referenced by '{full_path}' is not defined in scope"
                    ))
                })?;
                dims.push(d.size);
            }
            dims
        };
        let chunk_shape = if is_scalar {
            match self.format {
                ZarrFormat::NczarrV2 => vec![1],
                ZarrFormat::ZarrV2 | ZarrFormat::ZarrV3 => Vec::new(),
            }
        } else if spec.chunk_shape.is_empty() {
            shape.iter().map(|&d| d.max(1)).collect()
        } else {
            spec.chunk_shape.clone()
        };
        if chunk_shape.len() != shape.len() || chunk_shape.contains(&0) {
            return Err(Error::InvalidShape(format!(
                "invalid chunk_shape {chunk_shape:?} for variable '{full_path}' shape {shape:?}"
            )));
        }
        let key_encoding = match self.format {
            ZarrFormat::ZarrV2 | ZarrFormat::NczarrV2 => ChunkKeyEncoding::V2 {
                separator: self.options.separator,
            },
            ZarrFormat::ZarrV3 => ChunkKeyEncoding::V3Default {
                separator: if self.options.separator == '.' {
                    '/'
                } else {
                    self.options.separator
                },
            },
        };
        let fill_value = spec
            .fill_value
            .unwrap_or_else(|| spec.dtype.default_nc_fill_bytes());
        let mut codecs = spec.codecs;
        if self.format == ZarrFormat::ZarrV3 && spec.order == ArrayOrder::F && shape.len() > 1 {
            let ndim = shape.len();
            if let Some(existing_idx) = codecs
                .iter()
                .position(|c| matches!(c, CodecSpec::Transpose { .. }))
            {
                if let CodecSpec::Transpose { order } = &mut codecs[existing_idx] {
                    if order.len() != ndim {
                        return Err(Error::InvalidMetadata(format!(
                            "transpose order length {} does not match ndim {ndim}",
                            order.len()
                        )));
                    }
                    // Leave an explicit F-order reversal `(0..ndim).rev()` untouched;
                    // otherwise compose F-order reversal after the existing transpose.
                    if !order.iter().copied().eq((0..ndim).rev()) {
                        order.reverse();
                    }
                }
            } else {
                codecs.insert(
                    0,
                    CodecSpec::Transpose {
                        order: (0..ndim).rev().collect(),
                    },
                );
            }
        }
        if spec.sharding.is_none()
            && spec.dtype == ZarrDType::VLenString
            && !codecs.iter().any(|c| matches!(c, CodecSpec::VLenUtf8))
        {
            let insert_at = codecs
                .iter()
                .position(|c| !matches!(c, CodecSpec::Transpose { .. }))
                .unwrap_or(codecs.len());
            codecs.insert(insert_at, CodecSpec::VLenUtf8);
        } else if spec.sharding.is_none()
            && crate::metadata::needs_endian_codec(&spec.dtype, spec.endian)
            && !codecs.iter().any(|c| matches!(c, CodecSpec::Bytes { .. }))
        {
            // Keep array->array codecs (Transpose) ahead of array->bytes (Bytes).
            let insert_at = codecs
                .iter()
                .position(|c| !matches!(c, CodecSpec::Transpose { .. }))
                .unwrap_or(codecs.len());
            codecs.insert(
                insert_at,
                CodecSpec::Bytes {
                    endian: spec.endian,
                },
            );
        }
        let meta = ArrayMetadata {
            path: full_path.clone(),
            format: self.format,
            shape,
            chunk_shape,
            dtype: spec.dtype,
            endian: spec.endian,
            order: spec.order,
            fill_value,
            key_encoding,
            codecs,
            sharding: spec.sharding,
            dim_names: if is_scalar {
                Vec::new()
            } else {
                spec.dim_names
            },
            is_scalar,
            attributes: spec.attributes,
            raw_attributes: BTreeMap::new(),
        };
        self.arrays.insert(full_path.clone(), meta);
        if let Some(g) = self.groups.get_mut(&norm) {
            if !g.array_names.iter().any(|n| n == &spec.name) {
                g.array_names.push(spec.name);
            }
        }
        Ok(full_path)
    }

    /// Resize an unlimited dimension and update every variable referencing it.
    pub fn resize_dimension(
        &mut self,
        group_path: &str,
        dim_name: &str,
        new_size: u64,
    ) -> Result<()> {
        let norm = validate_store_prefix(group_path)?;
        let g = self
            .groups
            .get_mut(&norm)
            .ok_or_else(|| Error::NotFound(format!("group '{norm}' not found")))?;
        let dim = g
            .dimensions
            .iter_mut()
            .find(|d| d.name == dim_name)
            .ok_or_else(|| Error::NotFound(format!("dimension '{dim_name}' not found")))?;
        if !dim.is_unlimited {
            return Err(Error::InvalidArgument(format!(
                "dimension '{dim_name}' is not unlimited"
            )));
        }
        dim.size = new_size;
        let scope_prefix = if norm.is_empty() {
            String::new()
        } else {
            format!("{norm}/")
        };
        for (ap, ameta) in &mut self.arrays {
            if norm.is_empty() || ap.starts_with(&scope_prefix) {
                let parent = ap.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
                let owned_here = find_dim_with_owner(&self.groups, parent, dim_name)
                    .is_some_and(|(owner, _)| owner == norm);
                if !owned_here {
                    continue;
                }
                for (i, dn) in ameta.dim_names.iter().enumerate() {
                    if dn == dim_name {
                        ameta.shape[i] = new_size;
                    }
                }
            }
        }
        Ok(())
    }

    /// Write a full `VLenString` variable buffer in row-major order.
    #[inline(never)]
    pub fn write_variable_strings(&mut self, var_path: &str, data: &[String]) -> Result<()> {
        let meta = self
            .arrays
            .get(var_path.trim_matches('/'))
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("variable '{var_path}' not found")))?;
        require_unsharded_vlen_string(&meta, var_path)?;
        let total_elems = checked_product_usize(&meta.shape, "variable elements")?;
        if data.len() != total_elems {
            return Err(Error::InvalidShape(format!(
                "variable '{var_path}' expects {total_elems} strings, got {}",
                data.len()
            )));
        }
        let ndim = meta.shape.len();
        let shape_usize = u64_dims_to_usize(&meta.shape, "variable dim")?;
        let data_strides = row_major_strides(&shape_usize)?;
        let outer_counts: Vec<usize> = meta
            .shape
            .iter()
            .zip(meta.chunk_shape.iter())
            .map(|(&s, &c)| checked_div_ceil_u64(s, c, "outer chunk grid").map(|v| v as usize))
            .collect::<Result<_>>()?;
        let n_outer = outer_counts
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidShape("outer chunk count overflow".into()))?;
        let chunk_usize = u64_dims_to_usize(&meta.chunk_shape, "chunk dim")?;
        let chunk_elems = checked_product_usize(&meta.chunk_shape, "chunk elements")?;
        let chunk_strides = row_major_strides(&chunk_usize)?;
        let fill_str = vlen_fill_string(&meta);
        let (array_codecs, bytes_codecs) = split_outer_codecs(&meta.codecs);
        let apply_raw_f_order = needs_raw_f_order(&meta);
        let store = &self.store;
        let registry = &self.options.registry;
        let may_parallelize = n_outer >= MIN_PARALLEL_UNSHARDED_CHUNKS;

        with_configured_threads_if(self.options.num_threads, may_parallelize, || {
            for_each_index_maybe_parallel(n_outer, MIN_PARALLEL_UNSHARDED_CHUNKS, &|flat| {
                let coords_usize = unravel_index(flat, &outer_counts);
                let coords: Vec<u64> = coords_usize.iter().map(|&c| c as u64).collect();
                let key = meta.key_encoding.chunk_key(&meta.path, &coords);
                let mut tile = vec![fill_str.clone(); chunk_elems];
                if ndim == 0 {
                    tile[0] = data[0].clone();
                } else {
                    let origin: Vec<usize> = (0..ndim)
                        .map(|d| coords_usize[d] * chunk_usize[d])
                        .collect();
                    let valid: Vec<usize> = (0..ndim)
                        .map(|d| shape_usize[d].saturating_sub(origin[d]).min(chunk_usize[d]))
                        .collect();
                    if !valid.contains(&0) {
                        let valid_total = valid
                            .iter()
                            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                            .ok_or_else(|| {
                                Error::InvalidShape("tile valid count overflow".into())
                            })?;
                        let mut rel = vec![0usize; ndim];
                        for vflat in 0..valid_total {
                            let mut src_idx = 0usize;
                            let mut dst_idx = 0usize;
                            for d in 0..ndim {
                                src_idx += (origin[d] + rel[d]) * data_strides[d];
                                dst_idx += rel[d] * chunk_strides[d];
                            }
                            tile[dst_idx] = data[src_idx].clone();
                            if vflat + 1 < valid_total {
                                for d in (0..ndim).rev() {
                                    rel[d] += 1;
                                    if rel[d] < valid[d] {
                                        break;
                                    }
                                    rel[d] = 0;
                                }
                            }
                        }
                    }
                }
                let mut cur_shape = chunk_usize.clone();
                for codec in &array_codecs {
                    if let CodecSpec::Transpose { order } = codec {
                        tile = transpose_string_items(&tile, &cur_shape, order)?;
                        cur_shape = order.iter().map(|&ax| cur_shape[ax]).collect();
                    }
                }
                if apply_raw_f_order && cur_shape.len() > 1 {
                    let rev_perm: Vec<usize> = (0..cur_shape.len()).rev().collect();
                    tile = transpose_string_items(&tile, &cur_shape, &rev_perm)?;
                }
                let raw_vlen = encode_vlen_utf8_chunk(&tile)?;
                let encoded = if bytes_codecs.is_empty() {
                    raw_vlen
                } else {
                    encode_pipeline(raw_vlen, &bytes_codecs, &[], 1, registry)?
                };
                store.put(&key, &encoded)
            })
        })
    }

    /// Write a full variable buffer (native little-endian C-order bytes), chunking or sharding automatically.
    pub fn write_variable_bytes(&mut self, var_path: &str, data: &[u8]) -> Result<()> {
        let meta = self
            .arrays
            .get(var_path.trim_matches('/'))
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("variable '{var_path}' not found")))?;
        let elem_size = require_fixed_elem_size(&meta.dtype)?;
        let total_elems = checked_product_usize(&meta.shape, "variable elements")?;
        let expected_bytes = total_elems
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidShape("variable byte size overflow".into()))?;
        if data.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "variable '{var_path}' expects {expected_bytes} bytes, got {}",
                data.len()
            )));
        }

        let ndim = meta.shape.len();
        let shape_usize = u64_dims_to_usize(&meta.shape, "variable dim")?;
        let chunk_usize = u64_dims_to_usize(&meta.chunk_shape, "chunk dim")?;
        let data_strides = row_major_strides(&shape_usize)?;
        let outer_counts: Vec<usize> = meta
            .shape
            .iter()
            .zip(meta.chunk_shape.iter())
            .map(|(&s, &c)| checked_div_ceil_u64(s, c, "outer chunk grid").map(|v| v as usize))
            .collect::<Result<_>>()?;
        let n_outer = outer_counts
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidShape("outer chunk count overflow".into()))?;

        let (array_codecs, bytes_codecs) = split_outer_codecs(&meta.codecs);
        let apply_raw_f_order = needs_raw_f_order(&meta);
        let has_outer_array = !array_codecs.is_empty() || apply_raw_f_order;
        let (outer_min, may_parallelize) = if let Some(shard) = &meta.sharding {
            let physical_shape_est = forward_array_shape(&meta.chunk_shape, &array_codecs)?;
            let n_inner_per_shard =
                count_grid_chunks(&shard.chunks_per_shard(&physical_shape_est)?)?;
            let may = n_outer > 0
                && (n_outer >= MIN_PARALLEL_SHARD_FETCHES
                    || n_inner_per_shard >= MIN_PARALLEL_INNER_ENCODES);
            (MIN_PARALLEL_SHARD_FETCHES, may)
        } else {
            (
                MIN_PARALLEL_UNSHARDED_CHUNKS,
                n_outer >= MIN_PARALLEL_UNSHARDED_CHUNKS,
            )
        };

        let store = &self.store;
        let registry = &self.options.registry;

        with_configured_threads_if(self.options.num_threads, may_parallelize, || {
            let parallelize_outer = should_parallelize_count(n_outer, outer_min);
            let encode_and_put = |flat: usize, allow_inner_parallel: bool| -> Result<()> {
                let coords_usize = unravel_index(flat, &outer_counts);
                let coords: Vec<u64> = coords_usize.iter().map(|&c| c as u64).collect();
                let key = meta.key_encoding.chunk_key(&meta.path, &coords);
                let encoded = if let Some(shard) = &meta.sharding {
                    let (shard_data, physical_shape, physical_strides) = if has_outer_array {
                        let logical_origin: Vec<u64> = (0..ndim)
                            .map(|d| coords[d].checked_mul(meta.chunk_shape[d]))
                            .collect::<Option<Vec<_>>>()
                            .ok_or_else(|| Error::InvalidShape("shard origin overflow".into()))?;
                        let logical_tile = extract_tile(
                            data,
                            &meta.shape,
                            &data_strides,
                            &logical_origin,
                            &meta.chunk_shape,
                            &meta.fill_value,
                            elem_size,
                        )?;
                        let (transformed, phys_shape) = apply_outer_array_encode(
                            logical_tile,
                            &meta.chunk_shape,
                            &array_codecs,
                            apply_raw_f_order,
                            elem_size,
                            registry,
                        )?;
                        let phys_usize = u64_dims_to_usize(&phys_shape, "shard dim")?;
                        let phys_strides = row_major_strides(&phys_usize)?;
                        (Some((transformed, phys_strides)), phys_shape, None)
                    } else {
                        (None, meta.chunk_shape.clone(), Some(&data_strides))
                    };
                    let grid = shard.chunks_per_shard(&physical_shape)?;
                    let n_inner = count_grid_chunks(&grid)?;
                    let extract_inner = |iflat: usize| -> Result<Option<Vec<u8>>> {
                        let icoords = unravel_index(iflat, &grid);
                        if let Some((ref transformed, ref phys_strides)) = shard_data {
                            let local_origin: Vec<u64> = (0..ndim)
                                .map(|d| (icoords[d] as u64).checked_mul(shard.chunk_shape[d]))
                                .collect::<Option<Vec<_>>>()
                                .ok_or_else(|| {
                                    Error::InvalidShape("inner chunk origin overflow".into())
                                })?;
                            let tile = extract_tile(
                                transformed,
                                &physical_shape,
                                phys_strides,
                                &local_origin,
                                &shard.chunk_shape,
                                &meta.fill_value,
                                elem_size,
                            )?;
                            Ok(Some(tile))
                        } else {
                            let global_origin: Vec<u64> = (0..ndim)
                                .map(|d| {
                                    let base = coords[d].checked_mul(meta.chunk_shape[d])?;
                                    let off =
                                        (icoords[d] as u64).checked_mul(shard.chunk_shape[d])?;
                                    base.checked_add(off)
                                })
                                .collect::<Option<Vec<_>>>()
                                .ok_or_else(|| {
                                    Error::InvalidShape("inner chunk global origin overflow".into())
                                })?;
                            let overlaps = (0..ndim).all(|d| global_origin[d] < meta.shape[d]);
                            if !overlaps {
                                Ok(None)
                            } else {
                                let strides = physical_strides.unwrap_or(&data_strides);
                                let tile = extract_tile(
                                    data,
                                    &meta.shape,
                                    strides,
                                    &global_origin,
                                    &shard.chunk_shape,
                                    &meta.fill_value,
                                    elem_size,
                                )?;
                                Ok(Some(tile))
                            }
                        }
                    };
                    let inner_bufs = if allow_inner_parallel {
                        map_index_maybe_parallel(
                            n_inner,
                            MIN_PARALLEL_INNER_ENCODES,
                            extract_inner,
                        )?
                    } else {
                        (0..n_inner)
                            .map(extract_inner)
                            .collect::<Result<Vec<_>>>()?
                    };
                    let raw_shard = shard.encode_shard_owned_with_parallelism(
                        &physical_shape,
                        inner_bufs,
                        elem_size,
                        registry,
                        allow_inner_parallel,
                    )?;
                    if bytes_codecs.is_empty() {
                        raw_shard
                    } else {
                        encode_pipeline(raw_shard, &bytes_codecs, &[], 1, registry)?
                    }
                } else {
                    let global_origin: Vec<u64> = (0..ndim)
                        .map(|d| coords[d].checked_mul(meta.chunk_shape[d]))
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| Error::InvalidShape("chunk origin overflow".into()))?;
                    let mut tile = extract_tile(
                        data,
                        &meta.shape,
                        &data_strides,
                        &global_origin,
                        &meta.chunk_shape,
                        &meta.fill_value,
                        elem_size,
                    )?;
                    if apply_raw_f_order && ndim > 1 {
                        let rev_perm: Vec<usize> = (0..ndim).rev().collect();
                        tile = transpose_bytes(&tile, &chunk_usize, elem_size, &rev_perm)?;
                    }
                    encode_pipeline(tile, &meta.codecs, &chunk_usize, elem_size, registry)?
                };
                store.put(&key, &encoded)
            };

            if parallelize_outer {
                for_each_index_maybe_parallel(n_outer, outer_min, &|flat| {
                    encode_and_put(flat, false)
                })
            } else {
                for flat in 0..n_outer {
                    encode_and_put(flat, true)?;
                }
                Ok(())
            }
        })
    }

    /// Flush all metadata files (`.zgroup`/`.zarray`/`.zattrs`/`.zmetadata` or `zarr.json`).
    pub fn finish(&self) -> Result<()> {
        match self.format {
            ZarrFormat::ZarrV2 | ZarrFormat::NczarrV2 => {
                let is_nczarr = self.format == ZarrFormat::NczarrV2;
                let mut consolidated = BTreeMap::<String, Value>::new();
                for (path, gmeta) in &self.groups {
                    let zg_key = if path.is_empty() {
                        ZGROUP_KEY.to_string()
                    } else {
                        join_key(path, ZGROUP_KEY)?
                    };
                    let zg_val = v2::encode_zgroup();
                    self.store.put(&zg_key, &serde_json::to_vec(&zg_val)?)?;
                    consolidated.insert(zg_key, zg_val);

                    let za_key = if path.is_empty() {
                        ZATTRS_KEY.to_string()
                    } else {
                        join_key(path, ZATTRS_KEY)?
                    };
                    let za_val = v2::encode_group_zattrs(gmeta, path.is_empty(), is_nczarr);
                    self.store.put(&za_key, &serde_json::to_vec(&za_val)?)?;
                    consolidated.insert(za_key, za_val);
                }
                for (path, ameta) in &self.arrays {
                    let zarr_key = if path.is_empty() {
                        ZARRAY_KEY.to_string()
                    } else {
                        join_key(path, ZARRAY_KEY)?
                    };
                    let zarr_val = v2::encode_zarray(ameta)?;
                    self.store.put(&zarr_key, &serde_json::to_vec(&zarr_val)?)?;
                    consolidated.insert(zarr_key, zarr_val);

                    let parent = path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
                    let dim_refs: Vec<String> = if ameta.is_scalar {
                        Vec::new()
                    } else {
                        ameta
                            .dim_names
                            .iter()
                            .map(|dn| self.resolve_dim_ref(parent, dn))
                            .collect()
                    };
                    let za_key = if path.is_empty() {
                        ZATTRS_KEY.to_string()
                    } else {
                        join_key(path, ZATTRS_KEY)?
                    };
                    let za_val = v2::encode_array_zattrs(ameta, &dim_refs, is_nczarr);
                    self.store.put(&za_key, &serde_json::to_vec(&za_val)?)?;
                    consolidated.insert(za_key, za_val);
                }
                if self.options.consolidate {
                    let cm = v2::encode_consolidated_metadata(&consolidated);
                    self.store.put(ZMETADATA_KEY, &serde_json::to_vec(&cm)?)?;
                }
                Ok(())
            }
            ZarrFormat::ZarrV3 => {
                let mut consolidated = serde_json::Map::new();
                for (path, gmeta) in &self.groups {
                    if path.is_empty() {
                        continue;
                    }
                    let key = join_key(path, ZARR_JSON_KEY)?;
                    let doc = v3::encode_group_json(gmeta);
                    self.store.put(&key, &serde_json::to_vec(&doc)?)?;
                    if self.options.consolidate {
                        consolidated.insert(path.clone(), doc);
                    }
                }
                for (path, ameta) in &self.arrays {
                    let key = if path.is_empty() {
                        ZARR_JSON_KEY.to_string()
                    } else {
                        join_key(path, ZARR_JSON_KEY)?
                    };
                    let doc = v3::encode_array_json(ameta)?;
                    self.store.put(&key, &serde_json::to_vec(&doc)?)?;
                    if self.options.consolidate && !path.is_empty() {
                        consolidated.insert(path.clone(), doc);
                    }
                }
                if let Some(root_meta) = self.groups.get("") {
                    let mut root_doc = v3::encode_group_json(root_meta);
                    if self.options.consolidate {
                        if let Some(obj) = root_doc.as_object_mut() {
                            obj.insert(
                                "consolidated_metadata".to_string(),
                                serde_json::json!({
                                    "kind": "inline",
                                    "must_understand": false,
                                    "metadata": consolidated,
                                }),
                            );
                        }
                    }
                    self.store
                        .put(ZARR_JSON_KEY, &serde_json::to_vec(&root_doc)?)?;
                }
                Ok(())
            }
        }
    }

    fn resolve_dim_ref(&self, mut group_path: &str, dim_name: &str) -> String {
        loop {
            let k = format!("{group_path}:{dim_name}");
            if let Some(r) = self.dim_registry.get(&k) {
                return r.clone();
            }
            if group_path.is_empty() {
                return format!("/{dim_name}");
            }
            group_path = group_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
        }
    }
}

fn extract_tile(
    data: &[u8],
    array_shape: &[u64],
    data_strides: &[usize],
    origin: &[u64],
    tile_shape: &[u64],
    fill_elem: &[u8],
    elem_size: usize,
) -> Result<Vec<u8>> {
    let ndim = array_shape.len();
    let tile_elems = checked_product_usize(tile_shape, "tile elements")?;
    let mut tile = fill_buffer(fill_elem, tile_elems)?;
    if ndim == 0 {
        tile[..elem_size].copy_from_slice(&data[..elem_size]);
        return Ok(tile);
    }
    let tile_usize: Vec<usize> = tile_shape.iter().map(|&d| d as usize).collect();
    let tile_strides = row_major_strides(&tile_usize)?;
    let valid_extents: Vec<usize> = (0..ndim)
        .map(|d| array_shape[d].saturating_sub(origin[d]).min(tile_shape[d]) as usize)
        .collect();
    if valid_extents.contains(&0) {
        return Ok(tile);
    }
    let last_ax = ndim - 1;
    let total_rows = valid_extents[..last_ax]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("extract row count overflow".into()))?;
    let last_len = valid_extents[last_ax];
    let span = last_len * elem_size;
    let mut row_stack = [0usize; 32];
    let mut row_heap;
    let row_rel: &mut [usize] = if last_ax <= row_stack.len() {
        &mut row_stack[..last_ax]
    } else {
        row_heap = vec![0usize; last_ax];
        &mut row_heap
    };
    for row_flat in 0..total_rows {
        let mut src_off = 0usize;
        let mut dst_off = 0usize;
        for d in 0..last_ax {
            let g = (origin[d] as usize) + row_rel[d];
            src_off += g * data_strides[d];
            dst_off += row_rel[d] * tile_strides[d];
        }
        src_off = (src_off + (origin[last_ax] as usize)) * elem_size;
        dst_off *= elem_size;
        tile[dst_off..dst_off + span].copy_from_slice(&data[src_off..src_off + span]);
        if row_flat + 1 < total_rows {
            for d in (0..last_ax).rev() {
                row_rel[d] += 1;
                if row_rel[d] < valid_extents[d] {
                    break;
                }
                row_rel[d] = 0;
            }
        }
    }
    Ok(tile)
}
