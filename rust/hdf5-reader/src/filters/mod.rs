pub mod bitshuffle;
pub mod blosc;
pub mod bzip2;
pub mod deflate;
pub mod fcidecomp;
pub mod fletcher32;
#[cfg(feature = "lz4")]
pub mod lz4;
pub mod lzf;
pub mod nbit;
pub mod scaleoffset;
pub mod shuffle;
pub mod sz3;
pub mod szip;
pub mod zfp;
pub mod zstd;

use std::cell::RefCell;
use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::messages::filter_pipeline::FilterDescription;
use crate::SecurityLimits;
pub use hdf5_core::{
    format_filter_id, registered_filter_name, FilterCapability, FILTER_BITSHUFFLE, FILTER_BLOSC,
    FILTER_BLOSC2, FILTER_BZIP2, FILTER_DEFLATE, FILTER_FCIDECOMP, FILTER_FCIDECOMP_JPEGLS,
    FILTER_FLETCHER32, FILTER_LZ4, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
    FILTER_SZ, FILTER_SZ3, FILTER_SZIP, FILTER_ZFP, FILTER_ZSTD,
};

thread_local! {
    static FILTER_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A user-supplied filter function.
///
/// Takes the filter description, input data, and element size, then returns
/// the decoded output.
pub type FilterFn = Box<dyn Fn(&FilterDescription, &[u8], usize) -> Result<Vec<u8>> + Send + Sync>;

enum FilterImplementation {
    Builtin,
    Custom(FilterFn),
}

/// A registry of filter implementations.
///
/// Comes pre-loaded with deflate, shuffle, fletcher32, szip, nbit, scaleoffset,
/// zstd, zfp, sz3, bzip2, blosc, blosc2, bitshuffle, and (with `lz4` feature) lz4. Users
/// can register additional filters (e.g., SZ v2) before reading datasets.
pub struct FilterRegistry {
    filters: HashMap<u16, FilterImplementation>,
    legacy_fletcher32_fallback: bool,
}

impl FilterRegistry {
    /// Create a new registry with the built-in filters pre-registered.
    pub fn new() -> Self {
        let mut registry = FilterRegistry {
            filters: HashMap::new(),
            legacy_fletcher32_fallback: false,
        };
        registry.register_builtin(FILTER_DEFLATE);
        registry.register_builtin(FILTER_SHUFFLE);
        registry.register_builtin(FILTER_FLETCHER32);
        registry.register_builtin(FILTER_SZIP);
        registry.register_builtin(FILTER_NBIT);
        registry.register_builtin(FILTER_SCALEOFFSET);
        registry.register_builtin(FILTER_BZIP2);
        registry.register_builtin(FILTER_BLOSC);
        registry.register_builtin(FILTER_BLOSC2);
        registry.register_builtin(FILTER_BITSHUFFLE);
        registry.register_builtin(FILTER_ZSTD);
        registry.register_builtin(FILTER_LZF);
        registry.register_builtin(FILTER_FCIDECOMP);
        registry.register_builtin(FILTER_FCIDECOMP_JPEGLS);
        registry.register_builtin(FILTER_ZFP);
        registry.register_builtin(FILTER_SZ3);
        #[cfg(feature = "lz4")]
        registry.register_builtin(FILTER_LZ4);
        registry
    }

    /// Enable or disable the opt-in HDF5 `< 1.6.3` Fletcher-32 checksum fallback.
    pub fn with_legacy_fletcher32_fallback(mut self, enabled: bool) -> Self {
        self.legacy_fletcher32_fallback = enabled;
        self
    }

    /// Returns whether legacy HDF5 `< 1.6.3` Fletcher-32 fallback is enabled.
    pub fn legacy_fletcher32_fallback(&self) -> bool {
        self.legacy_fletcher32_fallback
    }

    /// Returns whether any custom (non-builtin) filter callback is registered.
    pub fn has_custom_filters(&self) -> bool {
        self.filters
            .values()
            .any(|v| matches!(v, FilterImplementation::Custom(_)))
    }

    /// Sorted list of all filter IDs currently registered in this registry.
    pub fn supported_filter_ids(&self) -> Vec<u16> {
        let mut ids: Vec<u16> = self.filters.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Look up the HDF Group registered name for a filter ID.
    pub fn filter_name(id: u16) -> Option<&'static str> {
        registered_filter_name(id)
    }

    fn register_builtin(&mut self, id: u16) {
        self.filters.insert(id, FilterImplementation::Builtin);
    }

    /// Register a custom filter implementation for the given filter ID.
    ///
    /// Overwrites any previously registered filter with the same ID.
    pub fn register(&mut self, id: u16, f: FilterFn) {
        self.filters.insert(id, FilterImplementation::Custom(f));
    }

    /// Apply a single filter by ID.
    pub fn apply(
        &self,
        filter: &FilterDescription,
        data: &[u8],
        element_size: usize,
    ) -> Result<Vec<u8>> {
        self.apply_with_limit(filter, data, element_size, None)
    }

    /// Apply a single filter by ID, passing a maximum decoded output length to
    /// built-in filters that can enforce it while decoding.
    pub fn apply_with_limit(
        &self,
        filter: &FilterDescription,
        data: &[u8],
        element_size: usize,
        max_output_len: Option<usize>,
    ) -> Result<Vec<u8>> {
        match self.filters.get(&filter.id) {
            Some(FilterImplementation::Builtin) => apply_builtin_filter_with_options(
                filter,
                data,
                element_size,
                max_output_len,
                self.legacy_fletcher32_fallback,
            ),
            Some(FilterImplementation::Custom(f)) => f(filter, data, element_size),
            None => Err(Error::UnsupportedFilter(format_filter_id(filter.id))),
        }
    }
}

impl Default for FilterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether filter `index` is skipped by `filter_mask`. Only 32 mask bits exist,
/// so filters at index 32 or beyond are never skipped.
fn filter_skipped(filter_mask: u32, index: usize) -> bool {
    u32::try_from(index)
        .ok()
        .and_then(|i| filter_mask.checked_shr(i))
        .is_some_and(|m| m & 1 != 0)
}

/// Apply the filter pipeline in reverse (decompression direction) to a chunk.
///
/// HDF5 stores filters in the order they were applied during writing.
/// On read, we apply them in reverse order.
///
/// If `registry` is `None`, the built-in filter set is used.
///
/// `filter_mask` is a bitmask where bit N being set means filter N should be skipped.
pub fn apply_pipeline(
    data: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    registry: Option<&FilterRegistry>,
) -> Result<Vec<u8>> {
    apply_pipeline_with_limit(data, filters, filter_mask, element_size, registry, None)
}

fn is_builtin_filter_active(
    filter: &FilterDescription,
    filter_mask: u32,
    index: usize,
    expected_id: u16,
    registry: Option<&FilterRegistry>,
) -> bool {
    !filter_skipped(filter_mask, index)
        && filter.id == expected_id
        && registry.is_none_or(|reg| {
            matches!(
                reg.filters.get(&expected_id),
                Some(FilterImplementation::Builtin)
            )
        })
}

/// Resolve the effective byte width for HDF5 shuffle (`H5Z_filter_shuffle`).
///
/// Per the HDF5 specification, `client_data[0]` records the shuffle byte width
/// used when the chunk was encoded. When `client_data` is empty, falls back to
/// `element_size`. Rejects an explicit width of `0`.
pub(crate) fn resolve_shuffle_width(
    filter: &FilterDescription,
    element_size: usize,
) -> Result<usize> {
    match filter.client_data.first().copied() {
        None => Ok(element_size),
        Some(0) => Err(Error::InvalidData(
            "shuffle filter byte width must be non-zero".into(),
        )),
        Some(width) => usize::try_from(width).map_err(|_| {
            Error::InvalidData("shuffle filter byte width exceeds platform usize".into())
        }),
    }
}

fn is_builtin_shuffle_deflate(
    filters: &[FilterDescription],
    filter_mask: u32,
    registry: Option<&FilterRegistry>,
) -> bool {
    filters.len() == 2
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_SHUFFLE, registry)
        && is_builtin_filter_active(&filters[1], filter_mask, 1, FILTER_DEFLATE, registry)
}

fn is_builtin_fletcher32_shuffle_deflate(
    filters: &[FilterDescription],
    filter_mask: u32,
    registry: Option<&FilterRegistry>,
) -> bool {
    filters.len() == 3
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_FLETCHER32, registry)
        && is_builtin_filter_active(&filters[1], filter_mask, 1, FILTER_SHUFFLE, registry)
        && is_builtin_filter_active(&filters[2], filter_mask, 2, FILTER_DEFLATE, registry)
}

fn is_builtin_shuffle_deflate_fletcher32(
    filters: &[FilterDescription],
    filter_mask: u32,
    registry: Option<&FilterRegistry>,
) -> bool {
    filters.len() == 3
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_SHUFFLE, registry)
        && is_builtin_filter_active(&filters[1], filter_mask, 1, FILTER_DEFLATE, registry)
        && is_builtin_filter_active(&filters[2], filter_mask, 2, FILTER_FLETCHER32, registry)
}

/// Apply the filter pipeline in reverse (decompression direction) into a
/// caller-owned reusable buffer.
///
/// For the common built-in `[fletcher32, shuffle, deflate]`,
/// `[shuffle, deflate, fletcher32]`, `[shuffle, deflate]`, `[deflate]`,
/// `[shuffle]`, and `[fletcher32]` pipelines, intermediate stages reuse
/// thread-local scratch buffers and inflate state, yielding zero per-chunk
/// heap allocations after warmup.
pub fn apply_pipeline_into(
    data: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    registry: Option<&FilterRegistry>,
    max_output_len: Option<usize>,
    output: &mut Vec<u8>,
) -> Result<()> {
    apply_pipeline_into_with_security(
        data,
        filters,
        filter_mask,
        element_size,
        registry,
        max_output_len,
        None,
        output,
    )
}

fn check_expansion(
    security: Option<&SecurityLimits>,
    input_len: usize,
    output_len: usize,
    context: &str,
) -> Result<()> {
    if let Some(limits) = security {
        limits
            .check_filter_expansion(input_len, output_len, context)
            .map_err(Error::ResourceLimit)?;
    }
    Ok(())
}

fn cap_stage_limit(
    base_limit: Option<usize>,
    security: Option<&SecurityLimits>,
    input_len: usize,
) -> Option<usize> {
    // Allow one byte past the ratio ceiling so decoders that stop silently at
    // `max_output_len` trigger `check_expansion` -> `Error::ResourceLimit`.
    let ratio_cap = security
        .and_then(|s| s.filter_stage_byte_cap(input_len))
        .map(|cap| cap.saturating_add(1));
    match (base_limit, ratio_cap) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Apply the filter pipeline in reverse into `output`, enforcing optional
/// `max_output_len` and [`SecurityLimits::max_filter_expansion_ratio`] at
/// every stage so chained zip bombs fail before large allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "matches apply_pipeline_into plus optional SecurityLimits guard"
)]
pub fn apply_pipeline_into_with_security(
    data: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    registry: Option<&FilterRegistry>,
    max_output_len: Option<usize>,
    security: Option<&SecurityLimits>,
    output: &mut Vec<u8>,
) -> Result<()> {
    let legacy_fletcher32 = registry.is_some_and(FilterRegistry::legacy_fletcher32_fallback);

    // Fast path: all-builtin `[fletcher32, shuffle, deflate]` with none skipped.
    if is_builtin_fletcher32_shuffle_deflate(filters, filter_mask, registry) {
        let width = resolve_shuffle_width(&filters[1], element_size)?;
        let deflate_limit = cap_stage_limit(
            max_output_len.map(|n| {
                encoded_size_bound(FILTER_FLETCHER32, n)
                    .unwrap_or(MAX_FILTER_OUTPUT)
                    .min(MAX_FILTER_OUTPUT)
            }),
            security,
            data.len(),
        )
        .unwrap_or(MAX_FILTER_OUTPUT);
        FILTER_SCRATCH.with(|inflated_cell| {
            let mut inflated = inflated_cell.borrow_mut();
            deflate::decompress_into(data, deflate_limit, &mut inflated)?;
            check_expansion(security, data.len(), inflated.len(), "deflate stage")?;
            shuffle::unshuffle_into(&inflated, width, output);
            let payload_len =
                match fletcher32::verify_and_strip_slice_with_fallback(output, legacy_fletcher32) {
                    Ok(payload) => payload.len(),
                    Err(err) => {
                        output.clear();
                        return Err(err);
                    }
                };
            if let Err(err) = validate_output_limit("filter pipeline", payload_len, max_output_len)
            {
                output.clear();
                return Err(err);
            }
            output.truncate(payload_len);
            Result::Ok(())
        })?;
        check_expansion(security, data.len(), output.len(), "filter pipeline")?;
        return Ok(());
    }

    // Fast path: all-builtin `[shuffle, deflate, fletcher32]` with none skipped.
    if is_builtin_shuffle_deflate_fletcher32(filters, filter_mask, registry) {
        let width = resolve_shuffle_width(&filters[0], element_size)?;
        let verified = fletcher32::verify_and_strip_slice_with_fallback(data, legacy_fletcher32)?;
        let limit = cap_stage_limit(max_output_len, security, verified.len())
            .unwrap_or(MAX_FILTER_OUTPUT)
            .min(MAX_FILTER_OUTPUT);
        FILTER_SCRATCH.with(|scratch| {
            let mut inflated = scratch.borrow_mut();
            deflate::decompress_into(verified, limit, &mut inflated)?;
            check_expansion(security, verified.len(), inflated.len(), "deflate stage")?;
            validate_output_limit("filter pipeline", inflated.len(), max_output_len)?;
            shuffle::unshuffle_into(&inflated, width, output);
            Result::Ok(())
        })?;
        validate_output_limit("filter pipeline", output.len(), max_output_len)?;
        check_expansion(security, data.len(), output.len(), "filter pipeline")?;
        return Ok(());
    }

    // Fast path: all-builtin `[shuffle, deflate]` with neither skipped.
    if is_builtin_shuffle_deflate(filters, filter_mask, registry) {
        let width = resolve_shuffle_width(&filters[0], element_size)?;
        let limit = cap_stage_limit(max_output_len, security, data.len())
            .unwrap_or(MAX_FILTER_OUTPUT)
            .min(MAX_FILTER_OUTPUT);
        FILTER_SCRATCH.with(|scratch| {
            let mut inflated = scratch.borrow_mut();
            deflate::decompress_into(data, limit, &mut inflated)?;
            check_expansion(security, data.len(), inflated.len(), "deflate stage")?;
            validate_output_limit("filter pipeline", inflated.len(), max_output_len)?;
            shuffle::unshuffle_into(&inflated, width, output);
            Result::Ok(())
        })?;
        validate_output_limit("filter pipeline", output.len(), max_output_len)?;
        check_expansion(security, data.len(), output.len(), "filter pipeline")?;
        return Ok(());
    }

    // Fast path: single built-in deflate filter.
    if filters.len() == 1
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_DEFLATE, registry)
    {
        let limit = cap_stage_limit(max_output_len, security, data.len())
            .unwrap_or(MAX_FILTER_OUTPUT)
            .min(MAX_FILTER_OUTPUT);
        deflate::decompress_into(data, limit, output)?;
        check_expansion(security, data.len(), output.len(), "deflate stage")?;
        validate_output_limit("filter pipeline", output.len(), max_output_len)?;
        return Ok(());
    }

    // Fast path: single built-in shuffle filter.
    if filters.len() == 1
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_SHUFFLE, registry)
    {
        let width = resolve_shuffle_width(&filters[0], element_size)?;
        validate_output_limit("filter pipeline", data.len(), max_output_len)?;
        shuffle::unshuffle_into(data, width, output);
        return Ok(());
    }

    // Fast path: single built-in fletcher32 filter.
    if filters.len() == 1
        && is_builtin_filter_active(&filters[0], filter_mask, 0, FILTER_FLETCHER32, registry)
    {
        let payload = fletcher32::verify_and_strip_slice_with_fallback(data, legacy_fletcher32)?;
        validate_output_limit("filter pipeline", payload.len(), max_output_len)?;
        output.clear();
        output.reserve(payload.len());
        output.extend_from_slice(payload);
        return Ok(());
    }

    let decoded = apply_pipeline_general(
        data,
        filters,
        filter_mask,
        element_size,
        registry,
        max_output_len,
        security,
    )?;
    output.clear();
    output.extend_from_slice(&decoded);
    Ok(())
}

/// Apply the filter pipeline in reverse (decompression direction) to a chunk,
/// passing a maximum decoded output length to built-in filters that support
/// bounded decompression.
pub fn apply_pipeline_with_limit(
    data: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    registry: Option<&FilterRegistry>,
    max_output_len: Option<usize>,
) -> Result<Vec<u8>> {
    // Fast path: avoid allocating intermediate buffers for common multi-stage pipelines.
    if is_builtin_shuffle_deflate(filters, filter_mask, registry)
        || is_builtin_fletcher32_shuffle_deflate(filters, filter_mask, registry)
        || is_builtin_shuffle_deflate_fletcher32(filters, filter_mask, registry)
    {
        let mut output = Vec::new();
        apply_pipeline_into(
            data,
            filters,
            filter_mask,
            element_size,
            registry,
            max_output_len,
            &mut output,
        )?;
        return Ok(output);
    }

    apply_pipeline_general(
        data,
        filters,
        filter_mask,
        element_size,
        registry,
        max_output_len,
        None,
    )
}

fn apply_pipeline_general(
    data: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    registry: Option<&FilterRegistry>,
    max_output_len: Option<usize>,
    security: Option<&SecurityLimits>,
) -> Result<Vec<u8>> {
    // Count active filters so an all-skipped pipeline can avoid the loop.
    let active_count = filters
        .iter()
        .enumerate()
        .rev()
        .filter(|(i, _)| !filter_skipped(filter_mask, *i))
        .count();

    if active_count == 0 {
        validate_output_limit("filter pipeline", data.len(), max_output_len)?;
        return Ok(data.to_vec());
    }

    // For a single active filter, avoid the double-buffer loop overhead.
    if active_count == 1 {
        for (i, filter) in filters.iter().enumerate().rev() {
            if filter_skipped(filter_mask, i) {
                continue;
            }
            let stage_limit = cap_stage_limit(max_output_len, security, data.len());
            let output = if let Some(reg) = registry {
                reg.apply_with_limit(filter, data, element_size, stage_limit)?
            } else {
                apply_builtin_filter_with_limit(filter, data, element_size, stage_limit)?
            };
            check_expansion(security, data.len(), output.len(), "filter stage")?;
            validate_output_limit("filter pipeline", output.len(), max_output_len)?;
            return Ok(output);
        }
    }

    // Multi-filter pipeline: the first stage reads from the borrowed input
    // slice (avoiding a copy), subsequent stages consume the previous output.
    // Each filter stage necessarily allocates (output sizes are unpredictable),
    // but we avoid the initial data.to_vec() copy.
    let mut owned: Option<Vec<u8>> = None;

    for (i, filter) in filters.iter().enumerate().rev() {
        if filter_skipped(filter_mask, i) {
            continue;
        }

        let input: &[u8] = match &owned {
            Some(buf) => buf,
            None => data,
        };

        // A decoded intermediate may still be compressed by an earlier filter.
        // Its bound is the forward encoded-size bound of that prefix, not the
        // final chunk size (e.g. two DEFLATE filters on an eight-byte chunk).
        // A prefix with no known bound leaves the stage unbounded; the final
        // output is still checked against the limit.
        let stage_limit = max_output_len.and_then(|n| {
            filters
                .iter()
                .take(i)
                .enumerate()
                .filter(|(j, _)| !filter_skipped(filter_mask, *j))
                .try_fold(n, |n, (_, earlier)| {
                    let custom = registry.is_some_and(|reg| {
                        matches!(
                            reg.filters.get(&earlier.id),
                            Some(FilterImplementation::Custom(_))
                        )
                    });
                    if custom {
                        None
                    } else {
                        encoded_size_bound(earlier.id, n)
                    }
                })
        });
        let effective_limit = cap_stage_limit(stage_limit, security, input.len());
        let stage_out = if let Some(reg) = registry {
            reg.apply_with_limit(filter, input, element_size, effective_limit)?
        } else {
            apply_builtin_filter_with_limit(filter, input, element_size, effective_limit)?
        };
        check_expansion(security, input.len(), stage_out.len(), "filter stage")?;
        owned = Some(stage_out);
    }

    let output = owned.unwrap_or_else(|| data.to_vec());
    check_expansion(security, data.len(), output.len(), "filter pipeline")?;
    validate_output_limit("filter pipeline", output.len(), max_output_len)?;
    Ok(output)
}

/// Absolute ceiling on one built-in filter's decoded output: one byte past
/// the largest chunk HDF5 permits, so the usual `expected + 1` limit still
/// detects over-long streams at the format maximum.
const MAX_FILTER_OUTPUT: usize = crate::HDF5_MAX_CHUNK_BYTES.saturating_add(1);

fn apply_builtin_filter_with_limit(
    filter: &FilterDescription,
    data: &[u8],
    element_size: usize,
    max_output_len: Option<usize>,
) -> Result<Vec<u8>> {
    apply_builtin_filter_with_options(filter, data, element_size, max_output_len, false)
}

fn apply_builtin_filter_with_options(
    filter: &FilterDescription,
    data: &[u8],
    element_size: usize,
    max_output_len: Option<usize>,
    legacy_fletcher32_fallback: bool,
) -> Result<Vec<u8>> {
    // Built-in decoders size their output from file content, so every call is
    // bounded, including callers that pass no limit.
    let limit = max_output_len.map_or(MAX_FILTER_OUTPUT, |n| n.min(MAX_FILTER_OUTPUT));
    match filter.id {
        FILTER_DEFLATE => deflate::decompress_with_limit(data, limit),
        FILTER_SHUFFLE => {
            let width = resolve_shuffle_width(filter, element_size)?;
            Ok(shuffle::unshuffle(data, width))
        }
        FILTER_FLETCHER32 => {
            fletcher32::verify_and_strip_with_fallback(data, legacy_fletcher32_fallback)
        }
        FILTER_SZIP => szip::decompress_with_limit(data, &filter.client_data, limit),
        FILTER_NBIT => nbit::decompress_with_limit(data, &filter.client_data, limit),
        FILTER_SCALEOFFSET => scaleoffset::decompress_with_limit(data, &filter.client_data, limit),
        FILTER_BZIP2 => bzip2::decompress_with_limit(data, limit),
        FILTER_BLOSC | FILTER_BLOSC2 => blosc::decompress_with_limit(data, limit),
        FILTER_BITSHUFFLE => {
            bitshuffle::decompress_with_limit(data, &filter.client_data, element_size, limit)
        }
        FILTER_ZSTD => zstd::decompress_with_limit(data, limit),
        FILTER_LZF => lzf::decompress_with_limit(data, &filter.client_data, limit),
        FILTER_FCIDECOMP | FILTER_FCIDECOMP_JPEGLS => {
            fcidecomp::decompress_with_limit(data, &filter.client_data, element_size, limit)
        }
        FILTER_ZFP => zfp::decompress_with_limit(data, &filter.client_data, element_size, limit),
        FILTER_SZ3 => sz3::decompress_with_limit(data, &filter.client_data, element_size, limit),
        #[cfg(feature = "lz4")]
        FILTER_LZ4 => lz4::decompress_with_limit(data, limit),
        id => Err(Error::UnsupportedFilter(format_filter_id(id))),
    }
}

/// A zero-filled filter output buffer, or an error when it cannot be allocated: a corrupted
/// chunk shape or size field must fail the read, not abort the process.
pub(crate) fn zeroed_output(len: usize, context: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        Error::DecompressionError(format!("{context}: cannot allocate {len} output bytes"))
    })?;
    out.resize(len, 0);
    Ok(out)
}

fn validate_output_limit(context: &str, len: usize, max_output_len: Option<usize>) -> Result<()> {
    if let Some(max_output_len) = max_output_len {
        if len > max_output_len {
            return Err(Error::DecompressionError(format!(
                "{context} decoded to {len} bytes, limit {max_output_len}"
            )));
        }
    }
    Ok(())
}

/// Forward encoded-size bound of a built-in filter applied to `n` bytes, or
/// `None` when the codec has no bound known here (unknown filters, LZ4).
fn encoded_size_bound(id: u16, n: usize) -> Option<usize> {
    Some(match id {
        // zlib's compressBound.
        FILTER_DEFLATE => n
            .saturating_add(n >> 12)
            .saturating_add(n >> 14)
            .saturating_add(n >> 25)
            .saturating_add(13),
        FILTER_FLETCHER32 => n.saturating_add(4),
        // HDF5 scale-offset header plus at most one padding byte.
        FILTER_SCALEOFFSET => n.saturating_add(22),
        FILTER_SHUFFLE | FILTER_NBIT => n,
        _ => return None,
    })
}

/// Built-in reader filter capabilities exposed for diagnostics and tooling.
pub fn supported_filters() -> Vec<FilterCapability> {
    hdf5_core::codec::builtin_filter_capabilities(cfg!(feature = "lz4"))
}

#[cfg(test)]
pub(super) struct BitWriter {
    data: Vec<u8>,
    bits_left: u8,
}

#[cfg(test)]
impl BitWriter {
    pub(super) fn new() -> Self {
        Self {
            data: vec![0],
            bits_left: 8,
        }
    }

    pub(super) fn write_bits(&mut self, value: u8, count: usize) {
        if count == 0 {
            return;
        }

        let mut remaining = count;
        while remaining > 0 {
            let take = remaining.min(self.bits_left as usize);
            let shift = remaining - take;
            let mask = if take >= 8 {
                u8::MAX
            } else {
                (1u8 << take) - 1
            };
            let chunk = (value >> shift) & mask;
            let idx = self.data.len() - 1;
            self.data[idx] |= chunk << (self.bits_left as usize - take);
            self.bits_left -= take as u8;
            remaining -= take;
            if self.bits_left == 0 {
                self.data.push(0);
                self.bits_left = 8;
            }
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        if self.bits_left == 8 {
            self.data.pop();
        }
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn intermediate_stages_are_bounded_by_the_earlier_filters() {
        // DEFLATE twice on an eight-byte chunk: the inner stream is longer
        // than the chunk.
        let raw = (-3.0f64).to_le_bytes();
        let once = zlib(&raw);
        let twice = zlib(&once);
        assert!(once.len() > raw.len());
        let filters = vec![
            FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            };
            2
        ];
        for registry in [None, Some(FilterRegistry::new())] {
            let registry = registry.as_ref();
            assert_eq!(
                apply_pipeline_with_limit(&twice, &filters, 0, 8, registry, Some(8)).unwrap(),
                raw
            );
            // Second filter skipped (mask bit 1): one DEFLATE stream remains.
            assert_eq!(
                apply_pipeline_with_limit(&once, &filters, 0b10, 8, registry, Some(8)).unwrap(),
                raw
            );
        }

        assert_eq!(encoded_size_bound(FILTER_SCALEOFFSET, 256), Some(278));
        assert_eq!(
            encoded_size_bound(FILTER_DEFLATE, usize::MAX),
            Some(usize::MAX)
        );
        assert_eq!(encoded_size_bound(50000, 256), None);
    }

    #[test]
    fn filter_mask_bits_beyond_32_do_not_overflow() {
        assert!(filter_skipped(0b10, 1));
        assert!(!filter_skipped(0b10, 0));
        assert!(!filter_skipped(u32::MAX, 32));
        assert!(!filter_skipped(u32::MAX, 100));
        let filters = vec![
            FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: Vec::new(),
            };
            40
        ];
        let out = apply_pipeline(&[1, 2, 3, 4], &filters, u32::MAX, 1, None).unwrap();
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn filter_registry_default() {
        let registry = FilterRegistry::new();
        // Built-in filters should be registered
        assert!(registry.filters.contains_key(&FILTER_DEFLATE));
        assert!(registry.filters.contains_key(&FILTER_SHUFFLE));
        assert!(registry.filters.contains_key(&FILTER_FLETCHER32));
        assert!(registry.filters.contains_key(&FILTER_NBIT));
        assert!(registry.filters.contains_key(&FILTER_SCALEOFFSET));
        assert!(registry.filters.contains_key(&FILTER_ZFP));
        assert!(registry.filters.contains_key(&FILTER_SZ3));
    }

    #[test]
    fn filter_registry_custom() {
        let mut registry = FilterRegistry::new();
        // Register a no-op custom filter
        registry.register(32000, Box::new(|_, data, _| Ok(data.to_vec())));
        let filter = FilterDescription {
            id: 32000,
            name: None,
            client_data: Vec::new(),
        };
        let result = registry.apply(&filter, &[1, 2, 3], 1).unwrap();
        assert_eq!(result, vec![1, 2, 3]);
    }

    #[test]
    fn filter_registry_unknown() {
        let registry = FilterRegistry::new();
        let filter = FilterDescription {
            id: 9999,
            name: None,
            client_data: Vec::new(),
        };
        let err = registry.apply(&filter, &[1, 2, 3], 1).unwrap_err();
        assert!(matches!(err, Error::UnsupportedFilter(_)));
    }

    #[test]
    fn apply_pipeline_with_limit_caps_registry_deflate_output() {
        let original = vec![0u8; 4096];
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&original).unwrap();
        let compressed = encoder.finish().unwrap();
        let filter = FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![6],
        };
        let registry = FilterRegistry::new();

        let decoded =
            apply_pipeline_with_limit(&compressed, &[filter], 0, 1, Some(&registry), Some(65))
                .unwrap();

        assert_eq!(decoded.len(), 65);
        assert_eq!(decoded, original[..65]);
    }

    #[test]
    fn apply_pipeline_with_limit_rejects_oversized_final_output() {
        let filter = FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        };

        let err =
            apply_pipeline_with_limit(&[1, 2, 3, 4], &[filter], 0, 1, None, Some(3)).unwrap_err();

        assert!(err.to_string().contains("limit 3"));
    }

    #[test]
    fn fletcher32_shuffle_deflate_decodes_in_place_and_clears_on_error() {
        let payload: Vec<u8> = (0..64u32).flat_map(|v| (v * 17).to_le_bytes()).collect();
        let checksum = crate::checksum::fletcher32(&payload);
        let mut with_crc = payload.clone();
        with_crc.extend_from_slice(&checksum.to_le_bytes());

        // Forward shuffle with width 4.
        let n = with_crc.len() / 4;
        let mut shuffled = vec![0u8; with_crc.len()];
        for i in 0..n {
            for b in 0..4 {
                shuffled[b * n + i] = with_crc[i * 4 + b];
            }
        }
        let compressed = zlib(&shuffled);
        let filters = [
            FilterDescription {
                id: FILTER_FLETCHER32,
                name: None,
                client_data: Vec::new(),
            },
            FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: vec![4],
            },
            FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![6],
            },
        ];

        let mut out = vec![0u8; 512];
        apply_pipeline_into(
            &compressed,
            &filters,
            0,
            4,
            None,
            Some(payload.len()),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, payload);

        // Corrupt payload byte after unshuffle: checksum fails and output is cleared.
        let mut bad = with_crc.clone();
        bad[0] ^= 0xff;
        let mut bad_shuffled = vec![0u8; bad.len()];
        for i in 0..n {
            for b in 0..4 {
                bad_shuffled[b * n + i] = bad[i * 4 + b];
            }
        }
        let bad_z = zlib(&bad_shuffled);
        let err = apply_pipeline_into(&bad_z, &filters, 0, 4, None, Some(payload.len()), &mut out);
        assert!(err.is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn lzf_and_fcidecomp_decode_through_pipeline_and_enforce_security_limits() {
        let raw = vec![0x42u8; 256];
        let lzf_bytes = hdf5_core::lzf::compress(&raw);
        let lzf_filter = [FilterDescription {
            id: FILTER_LZF,
            name: Some("lzf".into()),
            client_data: vec![4, 261, 256],
        }];
        let reg = FilterRegistry::new();
        assert_eq!(
            apply_pipeline_with_limit(&lzf_bytes, &lzf_filter, 0, 1, Some(&reg), Some(256))
                .unwrap(),
            raw
        );
        let strict = SecurityLimits::default().with_max_filter_expansion_ratio(2);
        let mut out = Vec::new();
        let err = apply_pipeline_into_with_security(
            &lzf_bytes,
            &lzf_filter,
            0,
            1,
            Some(&reg),
            Some(256),
            Some(&strict),
            &mut out,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::ResourceLimit(_) | Error::DecompressionError(_)),
            "{err:?}"
        );

        // 4x4 8-bit constant-zero JPEG-LS bitstream through both 32011 and 32018.
        let jls_zero = [
            0xFF, 0xD8, 0xFF, 0xF7, 0x00, 0x0B, 8, 0x00, 0x04, 0x00, 0x04, 1, 1, 0x11, 0, 0xFF,
            0xDA, 0x00, 0x08, 1, 1, 0, 0, 0, 0, 0xFF, 0x40, 0xFF, 0xD9,
        ];
        let cd = vec![1, 1, 4, 4, 8, 1, 0, 0, 0, 0, 0, 0, 0];
        for fid in [FILTER_FCIDECOMP, FILTER_FCIDECOMP_JPEGLS] {
            let f = [FilterDescription {
                id: fid,
                name: Some("fcidecomp".into()),
                client_data: cd.clone(),
            }];
            assert_eq!(
                apply_pipeline_with_limit(&jls_zero, &f, 0, 1, Some(&reg), Some(16)).unwrap(),
                vec![0u8; 16]
            );
        }
    }
}
