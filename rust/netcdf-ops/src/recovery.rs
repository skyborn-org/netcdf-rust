//! Non-destructive corrupt/truncated NetCDF file scanner, checksum auditor,
//! and best-effort partial data recovery (`scan` / `recover`).
//!
//! Default library reads remain strict fail-fast ([`CorruptionPolicy::Strict`]).
//! Opting into [`scan_file`] / [`scan_storage`] walks superblocks, headers,
//! B-tree/array/heap indexes, Classic records, and chunk bounds/Fletcher-32
//! checksums without aborting on the first failure. [`recover_file`] salvages
//! every intact raw chunk or Classic record into a clean output file (atomic
//! replace, never mutating the damaged input) and fills only damaged regions
//! with `_FillValue`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_core::{
    fletcher32, jenkins_lookup3, ByteOrder, ChunkIndexing, DataLayout, DataspaceType, Datatype,
    FilterDescription, LinkTarget, StringSize, FILTER_FLETCHER32,
};
use hdf5_reader::btree_v1;
use hdf5_reader::btree_v2::{self, BTreeV2Header, BTreeV2Record};
use hdf5_reader::chunk_index;
use hdf5_reader::extensible_array::collect_extensible_array_chunk_entries_storage;
use hdf5_reader::fixed_array::collect_fixed_array_chunk_entries_storage;
use hdf5_reader::io::Cursor;
use hdf5_reader::local_heap::LocalHeap;
use hdf5_reader::messages::symbol_table_msg::SymbolTableMessage;
use hdf5_reader::messages::{parse_message, HdfMessage};
use hdf5_reader::storage::DynStorage;
use hdf5_reader::superblock::find_magic_in_storage;
use hdf5_reader::symbol_table::SymbolTableNode;
use hdf5_reader::{
    BytesStorage, FileStorage, FilterRegistry, Hdf5File, SecurityLimits, Storage, StorageBuffer,
};
use netcdf_core::byteswap::{be_to_native_in_place, swap_endian_in_place};
use netcdf_core::json::JsonWriter;
use netcdf_core::NcFormat;
use netcdf_reader::classic::{data::compute_record_stride, header::parse_header};
use netcdf_writer::{NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter};

use crate::common::{
    apply_classic_fill_attr, atomic_write_file, check_chunk_nonzero, checked_bytes_usize,
    checked_product_u64, classic_write_slab_bytes, collect_groups, for_each_manifest_chunk_batch,
    format_label, is_classic_format, is_hidden_dim_scale_attr, is_little_endian_datatype,
    join_path, make_filled_buffer, nc_format_to_write, nc_type_to_h5, normalize_rel_path,
    read_var_slab_bytes_le, recovery_fill_bytes_le, resolve_dim_path_in_ancestors,
    resolve_h5_dataset, schema_add_variable, slice_for_box,
};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::{OpsError, Result};

/// Storage adapter shifting every offset by `base` so `hdf5-reader` parsers work
/// identically on HDF5 files carrying a user block (`sb_off > 0`).
struct OffsetStorage<'a> {
    inner: &'a dyn Storage,
    base: u64,
}

impl Storage for OffsetStorage<'_> {
    fn len(&self) -> u64 {
        self.inner.len().saturating_sub(self.base)
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let abs = self.base.checked_add(offset).ok_or_else(|| {
            hdf5_reader::error::Error::InvalidData("offset past user block overflows u64".into())
        })?;
        self.inner.read_range(abs, len)
    }
}

/// File-corruption handling policy (`Strict` remains the default everywhere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CorruptionPolicy {
    /// Fail immediately on the first checksum, bounds, or EOF error.
    #[default]
    Strict,
    /// Audit every reachable structure and substitute `_FillValue` for damaged regions.
    ReportAndFill,
}

/// Classification of a detected corruption or truncation anomaly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageKind {
    InvalidMagic,
    SuperblockTruncated,
    SuperblockChecksumMismatch,
    EofAddressMismatch,
    DirtyConsistencyFlags,
    HeaderTruncated,
    HeaderChecksumMismatch,
    IndexSignatureInvalid,
    IndexChecksumMismatch,
    HeapChecksumMismatch,
    ChunkOutOfBounds,
    ChunkTruncated,
    ChunkChecksumMismatch,
    ChunkDecompressFailed,
    ClassicRecordTruncated,
    ClassicHeaderInconsistent,
    UnreadableStructure,
}

impl DamageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidMagic => "invalid_magic",
            Self::SuperblockTruncated => "superblock_truncated",
            Self::SuperblockChecksumMismatch => "superblock_checksum_mismatch",
            Self::EofAddressMismatch => "eof_address_mismatch",
            Self::DirtyConsistencyFlags => "dirty_consistency_flags",
            Self::HeaderTruncated => "header_truncated",
            Self::HeaderChecksumMismatch => "header_checksum_mismatch",
            Self::IndexSignatureInvalid => "index_signature_invalid",
            Self::IndexChecksumMismatch => "index_checksum_mismatch",
            Self::HeapChecksumMismatch => "heap_checksum_mismatch",
            Self::ChunkOutOfBounds => "chunk_out_of_bounds",
            Self::ChunkTruncated => "chunk_truncated",
            Self::ChunkChecksumMismatch => "chunk_checksum_mismatch",
            Self::ChunkDecompressFailed => "chunk_decompress_failed",
            Self::ClassicRecordTruncated => "classic_record_truncated",
            Self::ClassicHeaderInconsistent => "classic_header_inconsistent",
            Self::UnreadableStructure => "unreadable_structure",
        }
    }
}

/// Single localized anomaly emitted by [`scan_file`] / [`scan_storage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DamageEvent {
    pub variable: Option<String>,
    pub kind: DamageKind,
    pub offset: u64,
    pub length: u64,
    pub expected_checksum: Option<u32>,
    pub actual_checksum: Option<u32>,
    pub chunk_coords: Option<Vec<u64>>,
    pub record_index: Option<u64>,
    pub message: String,
}

/// Per-variable integrity counts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VariableHealth {
    pub name: String,
    pub total_units: u64,
    pub intact: u64,
    pub truncated: u64,
    pub checksum_failed: u64,
    pub out_of_bounds: u64,
    pub decompress_failed: u64,
    pub damaged_coords: Vec<Vec<u64>>,
}

/// Structured integrity audit produced by [`scan_file`] / [`scan_storage`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HealthReport {
    pub format: Option<NcFormat>,
    pub physical_size: u64,
    pub declared_eof: Option<u64>,
    pub consistency_flags: Option<u32>,
    /// `0` = clean, `1` = damaged/recoverable, `2` = unreadable header.
    pub exit_code: i32,
    pub recoverable: bool,
    pub variables: Vec<VariableHealth>,
    pub events: Vec<DamageEvent>,
}

impl HealthReport {
    /// Serialize this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(512);
        jw.ch('{');
        let mut first = true;
        jw.kv_opt_str(&mut first, "format", self.format.map(format_label));
        jw.kv_u64(&mut first, "physical_size", self.physical_size);
        jw.kv_opt_u64(&mut first, "declared_eof", self.declared_eof);
        jw.kv_opt_u32(&mut first, "consistency_flags", self.consistency_flags);
        jw.kv_i32(&mut first, "exit_code", self.exit_code);
        jw.kv_bool(&mut first, "recoverable", self.recoverable);

        jw.key(&mut first, "variables");
        jw.ch('[');
        for (i, vh) in self.variables.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut vf = true;
            jw.kv_str(&mut vf, "name", &vh.name);
            jw.kv_u64(&mut vf, "total_units", vh.total_units);
            jw.kv_u64(&mut vf, "intact", vh.intact);
            jw.kv_u64(&mut vf, "truncated", vh.truncated);
            jw.kv_u64(&mut vf, "checksum_failed", vh.checksum_failed);
            jw.kv_u64(&mut vf, "out_of_bounds", vh.out_of_bounds);
            jw.kv_u64(&mut vf, "decompress_failed", vh.decompress_failed);
            jw.key(&mut vf, "damaged_coords");
            jw.ch('[');
            for (ci, cc) in vh.damaged_coords.iter().enumerate() {
                if ci > 0 {
                    jw.ch(',');
                }
                jw.u64_slice(cc);
            }
            jw.raw("]}");
        }
        jw.ch(']');

        jw.key(&mut first, "events");
        jw.ch('[');
        for (i, ev) in self.events.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut ef = true;
            jw.kv_opt_str(&mut ef, "variable", ev.variable.as_deref());
            jw.kv_str(&mut ef, "kind", ev.kind.as_str());
            jw.kv_u64(&mut ef, "offset", ev.offset);
            jw.kv_u64(&mut ef, "length", ev.length);
            jw.kv_opt_u32(&mut ef, "expected_checksum", ev.expected_checksum);
            jw.kv_opt_u32(&mut ef, "actual_checksum", ev.actual_checksum);
            jw.kv_opt_u64_slice(&mut ef, "chunk_coords", ev.chunk_coords.as_deref());
            jw.kv_opt_u64(&mut ef, "record_index", ev.record_index);
            jw.kv_str(&mut ef, "message", &ev.message);
            jw.ch('}');
        }
        jw.raw("]}");
        jw.into_string()
    }

    /// Format a concise human-readable diagnostic summary.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let fmt = self.format.map_or("UNKNOWN", format_label);
        out.push_str(&format!(
            "format={fmt} physical_size={} exit_code={} recoverable={} events={}\n",
            self.physical_size,
            self.exit_code,
            self.recoverable,
            self.events.len()
        ));
        for vh in &self.variables {
            out.push_str(&format!(
                "  var {}: total={} intact={} truncated={} checksum_failed={} oob={} decompress_failed={}\n",
                vh.name,
                vh.total_units,
                vh.intact,
                vh.truncated,
                vh.checksum_failed,
                vh.out_of_bounds,
                vh.decompress_failed
            ));
        }
        for ev in &self.events {
            let var = ev.variable.as_deref().unwrap_or("<file>");
            out.push_str(&format!(
                "  [{}] {} @ offset={:#x}: {}\n",
                ev.kind.as_str(),
                var,
                ev.offset,
                ev.message
            ));
        }
        out
    }
}

/// Record of one damaged chunk or record replaced with `_FillValue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilledSlice {
    pub variable: String,
    pub chunk_coords: Option<Vec<u64>>,
    pub record_index: Option<u64>,
    pub reason: String,
}

/// Result produced by [`recover_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    pub health: HealthReport,
    pub output_path: PathBuf,
    pub intact_chunks_copied_raw: u64,
    pub intact_chunks_recoded: u64,
    pub filled_chunks: u64,
    pub recovered_records: u64,
    pub total_declared_records: u64,
    pub filled_slices: Vec<FilledSlice>,
}

impl RecoveryReport {
    /// Serialize the recovery manifest to RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(512);
        jw.ch('{');
        let mut first = true;
        jw.key(&mut first, "health");
        jw.raw(&self.health.to_json());
        jw.kv_u64(
            &mut first,
            "intact_chunks_copied_raw",
            self.intact_chunks_copied_raw,
        );
        jw.kv_u64(
            &mut first,
            "intact_chunks_recoded",
            self.intact_chunks_recoded,
        );
        jw.kv_u64(&mut first, "filled_chunks", self.filled_chunks);
        jw.kv_u64(&mut first, "recovered_records", self.recovered_records);
        jw.kv_u64(
            &mut first,
            "total_declared_records",
            self.total_declared_records,
        );
        jw.key(&mut first, "filled_slices");
        jw.ch('[');
        for (i, fs_item) in self.filled_slices.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut sf = true;
            jw.kv_str(&mut sf, "variable", &fs_item.variable);
            jw.kv_opt_u64_slice(&mut sf, "chunk_coords", fs_item.chunk_coords.as_deref());
            jw.kv_opt_u64(&mut sf, "record_index", fs_item.record_index);
            jw.kv_str(&mut sf, "reason", &fs_item.reason);
            jw.ch('}');
        }
        jw.raw("]}");
        jw.into_string()
    }
}

/// Configurable bounds for [`scan_file`] and [`scan_storage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanOptions {
    pub verify_decompress: bool,
    pub max_chunk_bytes: usize,
    pub max_header_bytes: usize,
    pub max_tree_depth: usize,
    pub max_events: usize,
    pub security_limits: SecurityLimits,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            verify_decompress: true,
            max_chunk_bytes: hdf5_reader::DEFAULT_MAX_CHUNK_BYTES,
            max_header_bytes: hdf5_reader::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            max_tree_depth: 64,
            max_events: 100_000,
            security_limits: SecurityLimits::default(),
        }
    }
}

/// Options for [`recover_file`].
#[derive(Debug, Clone, Default)]
pub struct RecoveryOptions {
    pub scan: ScanOptions,
    pub report_path: Option<PathBuf>,
    /// When `true` for truncated Classic files, shorten `numrecs` to complete on-disk records.
    pub truncate_to_complete_records: bool,
}

/// Non-destructively scan a NetCDF file on disk.
pub fn scan_file(path: impl AsRef<Path>, opts: &ScanOptions) -> HealthReport {
    let storage = match FileStorage::open(path.as_ref()) {
        Ok(s) => Arc::new(s) as DynStorage,
        Err(err) => {
            return HealthReport {
                exit_code: 2,
                recoverable: false,
                events: vec![DamageEvent {
                    variable: None,
                    kind: DamageKind::UnreadableStructure,
                    offset: 0,
                    length: 0,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("failed to open file: {err}"),
                }],
                ..HealthReport::default()
            };
        }
    };
    scan_storage(storage, opts)
}

/// Non-destructively scan a random-access NetCDF storage backend (never panics).
pub fn scan_storage(storage: DynStorage, opts: &ScanOptions) -> HealthReport {
    let phys = storage.len();
    let mut report = HealthReport {
        physical_size: phys,
        exit_code: 0,
        recoverable: true,
        ..HealthReport::default()
    };
    if phys < 4 {
        push_event(
            &mut report,
            opts,
            DamageEvent {
                variable: None,
                kind: DamageKind::InvalidMagic,
                offset: 0,
                length: phys,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "file is shorter than 4-byte NetCDF magic header".into(),
            },
        );
        report.exit_code = 2;
        report.recoverable = false;
        return report;
    }
    let magic_len = usize::try_from(phys.min(8)).unwrap_or(8);
    let Ok(magic) = storage.read_range(0, magic_len) else {
        report.exit_code = 2;
        report.recoverable = false;
        return report;
    };
    let mb = magic.as_ref();
    if mb.len() >= 4 && mb[0] == b'C' && mb[1] == b'D' && mb[2] == b'F' {
        let fmt = match mb[3] {
            1 => NcFormat::Classic,
            2 => NcFormat::Offset64,
            5 => NcFormat::Cdf5,
            v => {
                push_event(
                    &mut report,
                    opts,
                    DamageEvent {
                        variable: None,
                        kind: DamageKind::InvalidMagic,
                        offset: 3,
                        length: 1,
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: None,
                        message: format!("unsupported CDF version byte {v}"),
                    },
                );
                report.exit_code = 2;
                report.recoverable = false;
                return report;
            }
        };
        report.format = Some(fmt);
        scan_classic(storage.as_ref(), fmt, opts, &mut report);
        return report;
    }

    if mb.len() >= 4 && mb[..4] == netcdf_reader::HDF4_MAGIC {
        report.format = Some(NcFormat::Hdf4);
        scan_hdf4(storage, opts, &mut report);
        return report;
    }

    if let Ok(sb_off) = find_magic_in_storage(storage.as_ref()) {
        report.format = Some(NcFormat::Nc4);
        scan_hdf5(storage.as_ref(), sb_off, opts, &mut report);
        return report;
    }

    push_event(
        &mut report,
        opts,
        DamageEvent {
            variable: None,
            kind: DamageKind::InvalidMagic,
            offset: 0,
            length: phys.min(8),
            expected_checksum: None,
            actual_checksum: None,
            chunk_coords: None,
            record_index: None,
            message: "unrecognized NetCDF/HDF5 signature".into(),
        },
    );
    report.exit_code = 2;
    report.recoverable = false;
    report
}

/// Non-destructively scan an in-memory buffer (useful for fuzzing and property tests).
pub fn scan_bytes(bytes: &[u8], opts: &ScanOptions) -> HealthReport {
    scan_storage(Arc::new(BytesStorage::new(bytes.to_vec())), opts)
}

fn push_event(report: &mut HealthReport, opts: &ScanOptions, ev: DamageEvent) {
    if report.events.len() < opts.max_events {
        report.events.push(ev);
    }
    if report.exit_code == 0 {
        report.exit_code = 1;
    }
}

fn scan_hdf4(storage: Arc<dyn Storage>, opts: &ScanOptions, report: &mut HealthReport) {
    let phys = storage.len();
    match netcdf_reader::hdf4::scan_hdf4_dd_chain(storage.as_ref(), &opts.security_limits) {
        Ok(scan) => {
            for (tag, ref_id, off, len) in scan.out_of_bounds_dds {
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: None,
                        kind: DamageKind::ChunkTruncated,
                        offset: off,
                        length: len,
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: None,
                        message: format!(
                            "HDF4 descriptor (tag={tag}, ref={ref_id}) ends at {}, past physical size {phys}",
                            off.saturating_add(len)
                        ),
                    },
                );
            }
        }
        Err(err) => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::HeaderTruncated,
                    offset: 0,
                    length: phys,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("failed to parse HDF4 DDH/DD chain: {err}"),
                },
            );
            report.exit_code = 2;
            report.recoverable = false;
            return;
        }
    }

    let nc_opts =
        netcdf_reader::NcOpenOptions::default().with_security_limits(opts.security_limits);
    match netcdf_reader::hdf4::Hdf4File::from_storage_with_options(storage, nc_opts) {
        Ok(h4) => {
            for var in h4.variables() {
                let mut vh = VariableHealth {
                    name: var.name.clone(),
                    ..VariableHealth::default()
                };
                if let Ok(manifest) = h4.variable_manifest(&var.name) {
                    vh.total_units = u64::try_from(manifest.chunks.len()).unwrap_or(u64::MAX);
                    for ch in &manifest.chunks {
                        if ch.offset.saturating_add(ch.length) > phys {
                            vh.truncated = vh.truncated.saturating_add(1);
                            push_event(
                                report,
                                opts,
                                DamageEvent {
                                    variable: Some(var.name.clone()),
                                    kind: DamageKind::ChunkTruncated,
                                    offset: ch.offset,
                                    length: ch.length,
                                    expected_checksum: None,
                                    actual_checksum: None,
                                    chunk_coords: Some(ch.chunk_coords.clone()),
                                    record_index: None,
                                    message: format!(
                                        "HDF4 payload at {}..{} exceeds physical size {phys}",
                                        ch.offset,
                                        ch.offset.saturating_add(ch.length)
                                    ),
                                },
                            );
                        } else {
                            vh.intact = vh.intact.saturating_add(1);
                        }
                    }
                }
                report.variables.push(vh);
            }
        }
        Err(err) => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::UnreadableStructure,
                    offset: 0,
                    length: phys,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("failed to parse HDF4-SD metadata: {err}"),
                },
            );
            report.exit_code = 2;
            report.recoverable = false;
        }
    }
}

fn scan_classic(
    storage: &dyn Storage,
    fmt: NcFormat,
    opts: &ScanOptions,
    report: &mut HealthReport,
) {
    let phys = storage.len();
    let header_cap =
        usize::try_from(phys.min(u64::try_from(opts.max_header_bytes).unwrap_or(u64::MAX)))
            .unwrap_or(opts.max_header_bytes);
    let Ok(buf) = storage.read_range(0, header_cap) else {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: None,
                kind: DamageKind::HeaderTruncated,
                offset: 0,
                length: phys,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "failed to read classic header bytes".into(),
            },
        );
        report.exit_code = 2;
        report.recoverable = false;
        return;
    };
    let header = match parse_header(buf.as_ref(), fmt) {
        Ok(h) => h,
        Err(err) => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::ClassicHeaderInconsistent,
                    offset: 0,
                    length: phys,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("failed to parse classic header: {err}"),
                },
            );
            report.exit_code = 2;
            report.recoverable = false;
            return;
        }
    };

    // Audit fixed-size variables.
    for var in &header.variables {
        if var.is_record_var {
            continue;
        }
        let elem_sz = u64::try_from(var.dtype.size().unwrap_or(1)).unwrap_or(1);
        let logical = checked_product_u64(&var.shape())
            .unwrap_or(u64::MAX)
            .saturating_mul(elem_sz);
        let end = var.data_offset.saturating_add(logical);
        let mut vh = VariableHealth {
            name: var.name.clone(),
            total_units: 1,
            ..VariableHealth::default()
        };
        if end > phys {
            vh.truncated = 1;
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(var.name.clone()),
                    kind: DamageKind::ChunkTruncated,
                    offset: var.data_offset,
                    length: logical,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("fixed variable ends at {end}, past physical size {phys}"),
                },
            );
        } else {
            vh.intact = 1;
        }
        report.variables.push(vh);
    }

    // Audit record variables.
    let rec_start = header
        .variables
        .iter()
        .filter(|v| v.is_record_var)
        .map(|v| v.data_offset)
        .min();
    let Some(record_data_start) = rec_start else {
        return;
    };
    let stride = match compute_record_stride(&header.variables) {
        Ok(s) => s,
        Err(err) => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::ClassicHeaderInconsistent,
                    offset: record_data_start,
                    length: 0,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("invalid classic record stride: {err}"),
                },
            );
            report.exit_code = 2;
            report.recoverable = false;
            return;
        }
    };
    let declared = header.numrecs;
    let is_streaming = (fmt == NcFormat::Cdf5 && declared == u64::MAX)
        || (fmt != NcFormat::Cdf5 && declared == u64::from(u32::MAX));
    let complete = if stride == 0 || phys <= record_data_start {
        0
    } else {
        (phys - record_data_start) / stride
    };
    if !is_streaming {
        let declared_eof = declared
            .checked_mul(stride)
            .and_then(|b| b.checked_add(record_data_start));
        report.declared_eof = declared_eof;
        if let Some(eof) = declared_eof {
            if eof > phys {
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: None,
                        kind: DamageKind::EofAddressMismatch,
                        offset: phys,
                        length: eof.saturating_sub(phys),
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: None,
                        message: format!(
                            "classic header declares {declared} records ({eof} bytes), physical size is {phys} bytes ({complete} complete record(s))"
                        ),
                    },
                );
            }
        }
    }
    let total_recs = if is_streaming { complete } else { declared };
    let intact_recs = complete.min(total_recs);

    for var in header.variables.iter().filter(|v| v.is_record_var) {
        let mut vh = VariableHealth {
            name: var.name.clone(),
            total_units: total_recs,
            intact: intact_recs,
            truncated: total_recs.saturating_sub(intact_recs),
            ..VariableHealth::default()
        };
        if intact_recs < total_recs {
            let cap = total_recs.min(intact_recs.saturating_add(opts.max_events as u64));
            for r in intact_recs..cap {
                vh.damaged_coords.push(vec![r]);
                let rec_off = record_data_start.saturating_add(r.saturating_mul(stride));
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: Some(var.name.clone()),
                        kind: DamageKind::ClassicRecordTruncated,
                        offset: rec_off,
                        length: stride,
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: Some(r),
                        message: format!(
                            "record {r} truncated or missing (offset={rec_off}, stride={stride}, file_size={phys})"
                        ),
                    },
                );
            }
        }
        report.variables.push(vh);
    }
}

struct ParsedSb {
    offset_size: u8,
    length_size: u8,
    root_ohdr_addr: u64,
}

fn read_u_le(bytes: &[u8], off: usize, size: u8) -> Option<u64> {
    let slice = bytes.get(off..)?;
    Cursor::new(slice).read_uvar(usize::from(size)).ok()
}

fn is_undef(addr: u64, offset_size: u8) -> bool {
    Cursor::is_undefined_offset(addr, offset_size)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared superblock EOF and consistency-flags audit across v0/v1 and v2/v3"
)]
fn check_sb_eof_and_flags(
    report: &mut HealthReport,
    opts: &ScanOptions,
    sb_off: u64,
    phys: u64,
    eof_pos: usize,
    off_sz: u8,
    eof_addr: Option<u64>,
    flags_pos: u64,
    flags_len: u64,
    flags: u32,
) {
    report.consistency_flags = Some(flags);
    report.declared_eof = eof_addr;
    if let Some(eof) = eof_addr {
        if eof != phys.saturating_sub(sb_off) {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::EofAddressMismatch,
                    offset: sb_off.saturating_add(eof_pos as u64),
                    length: u64::from(off_sz),
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("superblock eof_address={eof} != physical_size={phys}"),
                },
            );
        }
    }
    if flags != 0 {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: None,
                kind: DamageKind::DirtyConsistencyFlags,
                offset: sb_off.saturating_add(flags_pos),
                length: flags_len,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: format!("dirty superblock consistency_flags={flags:#x}"),
            },
        );
    }
}

fn parse_sb_non_destructive(
    storage: &dyn Storage,
    sb_off: u64,
    opts: &ScanOptions,
    report: &mut HealthReport,
) -> Option<ParsedSb> {
    let phys = storage.len();
    let avail = phys.saturating_sub(sb_off);
    let read_len = usize::try_from(avail.min(128)).unwrap_or(128);
    let Ok(sb_buf) = storage.read_range(sb_off, read_len) else {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: None,
                kind: DamageKind::SuperblockTruncated,
                offset: sb_off,
                length: avail,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "failed to read HDF5 superblock".into(),
            },
        );
        report.exit_code = 2;
        report.recoverable = false;
        return None;
    };
    let sb = sb_buf.as_ref();
    let Some(&ver) = sb.get(8) else {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: None,
                kind: DamageKind::SuperblockTruncated,
                offset: sb_off,
                length: avail,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "truncated before superblock version byte".into(),
            },
        );
        report.exit_code = 2;
        report.recoverable = false;
        return None;
    };
    match ver {
        0 | 1 => {
            let off_sz = *sb.get(13)?;
            let len_sz = *sb.get(14)?;
            if !matches!(off_sz, 2 | 4 | 8) || !matches!(len_sz, 2 | 4 | 8) {
                report.exit_code = 2;
                report.recoverable = false;
                return None;
            }
            // HDF5 v0/v1 superblock layout:
            //   16..18 leaf K, 18..20 internal K, 20..24 file consistency flags,
            //   v1 adds 24..26 indexed internal K + 26..28 reserved.
            let base_pos = if ver == 1 { 28 } else { 24 };
            let eof_pos = base_pos + usize::from(off_sz) * 2;
            let eof_addr = read_u_le(sb, eof_pos, off_sz);
            let sym_start = base_pos + usize::from(off_sz) * 4;
            let root_addr = read_u_le(sb, sym_start + usize::from(off_sz), off_sz)?;
            let flags = u32::from_le_bytes(sb.get(20..24)?.try_into().ok()?);
            check_sb_eof_and_flags(
                report, opts, sb_off, phys, eof_pos, off_sz, eof_addr, 20, 4, flags,
            );
            Some(ParsedSb {
                offset_size: off_sz,
                length_size: len_sz,
                root_ohdr_addr: root_addr,
            })
        }
        2 | 3 => {
            let off_sz = *sb.get(9)?;
            let len_sz = *sb.get(10)?;
            let flags = *sb.get(11)?;
            if !matches!(off_sz, 2 | 4 | 8) || !matches!(len_sz, 2 | 4 | 8) {
                report.exit_code = 2;
                report.recoverable = false;
                return None;
            }
            let total_sz = 12 + usize::from(off_sz) * 4 + 4;
            if sb.len() < total_sz {
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: None,
                        kind: DamageKind::SuperblockTruncated,
                        offset: sb_off,
                        length: sb.len() as u64,
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: None,
                        message: format!(
                            "v{ver} superblock needs {total_sz} bytes, got {}",
                            sb.len()
                        ),
                    },
                );
                report.exit_code = 2;
                report.recoverable = false;
                return None;
            }
            let csum_pos = total_sz - 4;
            let stored = u32::from_le_bytes(sb[csum_pos..total_sz].try_into().ok()?);
            let actual = jenkins_lookup3(&sb[..csum_pos]);
            if stored != actual {
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: None,
                        kind: DamageKind::SuperblockChecksumMismatch,
                        offset: sb_off.saturating_add(csum_pos as u64),
                        length: 4,
                        expected_checksum: Some(stored),
                        actual_checksum: Some(actual),
                        chunk_coords: None,
                        record_index: None,
                        message: format!(
                            "superblock v{ver} checksum mismatch: expected {stored:#010x}, got {actual:#010x}"
                        ),
                    },
                );
            }
            let eof_pos = 12 + usize::from(off_sz) * 2;
            let eof_addr = read_u_le(sb, eof_pos, off_sz);
            let root_pos = 12 + usize::from(off_sz) * 3;
            let root_addr = read_u_le(sb, root_pos, off_sz)?;
            check_sb_eof_and_flags(
                report,
                opts,
                sb_off,
                phys,
                eof_pos,
                off_sz,
                eof_addr,
                11,
                1,
                u32::from(flags),
            );
            Some(ParsedSb {
                offset_size: off_sz,
                length_size: len_sz,
                root_ohdr_addr: root_addr,
            })
        }
        v => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: None,
                    kind: DamageKind::UnreadableStructure,
                    offset: sb_off.saturating_add(8),
                    length: 1,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: format!("unsupported HDF5 superblock version {v}"),
                },
            );
            report.exit_code = 2;
            report.recoverable = false;
            None
        }
    }
}

fn scan_hdf5(storage: &dyn Storage, sb_off: u64, opts: &ScanOptions, report: &mut HealthReport) {
    let Some(sb) = parse_sb_non_destructive(storage, sb_off, opts, report) else {
        return;
    };
    let registry = FilterRegistry::new();
    let mut visited_objs = HashSet::new();
    scan_object(
        storage,
        sb_off,
        sb.offset_size,
        sb.length_size,
        sb.root_ohdr_addr,
        "/",
        opts,
        &registry,
        &mut visited_objs,
        0,
        report,
    );
}

#[derive(Default)]
struct ParsedHeaderMessages {
    messages: Vec<HdfMessage>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "non-destructive OHDR walker passes explicit superblock geometry and bounds"
)]
fn parse_ohdr_non_destructive(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    addr: u64,
    label: &str,
    opts: &ScanOptions,
    report: &mut HealthReport,
) -> Option<ParsedHeaderMessages> {
    let file_addr = sb_off.checked_add(addr)?;
    let phys = storage.len();
    if file_addr >= phys {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::HeaderTruncated,
                offset: file_addr,
                length: 0,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: format!("object header address {addr:#x} past EOF ({phys})"),
            },
        );
        return None;
    }
    let avail = phys.saturating_sub(file_addr);
    let prefix_len = usize::try_from(avail.min(48)).unwrap_or(48);
    let prefix = storage.read_range(file_addr, prefix_len).ok()?;
    let pb = prefix.as_ref();
    let mut out = ParsedHeaderMessages::default();
    let mut visited_conts = HashSet::new();
    let mut total_bytes = 0usize;

    if pb.starts_with(b"OHDR") {
        let flags = *pb.get(5)?;
        let mut cursor_pos = 6usize;
        if (flags & 0x20) != 0 {
            cursor_pos += 16;
        }
        if (flags & 0x10) != 0 {
            cursor_pos += 4;
        }
        let chunk_len_sz = 1u8 << (flags & 0x03);
        let chunk0_size = read_u_le(pb, cursor_pos, chunk_len_sz)?;
        cursor_pos += usize::from(chunk_len_sz);
        let full_len = cursor_pos
            .checked_add(usize::try_from(chunk0_size).ok()?)?
            .checked_add(4)?;
        if full_len > opts.max_header_bytes {
            return None;
        }
        let block = match storage.read_range(file_addr, full_len) {
            Ok(b) => b,
            Err(_) => {
                push_event(
                    report,
                    opts,
                    DamageEvent {
                        variable: Some(label.to_string()),
                        kind: DamageKind::HeaderTruncated,
                        offset: file_addr,
                        length: full_len as u64,
                        expected_checksum: None,
                        actual_checksum: None,
                        chunk_coords: None,
                        record_index: None,
                        message: "truncated OHDR v2 block".into(),
                    },
                );
                return None;
            }
        };
        let bytes = block.as_ref();
        let csum_pos = full_len - 4;
        let stored = u32::from_le_bytes(bytes[csum_pos..full_len].try_into().ok()?);
        let actual = jenkins_lookup3(&bytes[..csum_pos]);
        if stored != actual {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::HeaderChecksumMismatch,
                    offset: file_addr.saturating_add(csum_pos as u64),
                    length: 4,
                    expected_checksum: Some(stored),
                    actual_checksum: Some(actual),
                    chunk_coords: None,
                    record_index: None,
                    message: format!(
                        "OHDR checksum mismatch: expected {stored:#010x}, got {actual:#010x}"
                    ),
                },
            );
        }
        total_bytes = total_bytes.saturating_add(full_len);
        let has_order = (flags & 0x04) != 0;
        let mut queue = vec![bytes[cursor_pos..csum_pos].to_vec()];
        while let Some(chunk_data) = queue.pop() {
            let mut pos = 0usize;
            while pos + 4 <= chunk_data.len() {
                let type_id = u16::from(chunk_data[pos]);
                let msg_sz = usize::from(u16::from_le_bytes([
                    chunk_data[pos + 1],
                    chunk_data[pos + 2],
                ]));
                let msg_flags = chunk_data[pos + 3];
                pos += 4;
                if has_order {
                    pos = pos.saturating_add(2);
                }
                let Some(payload) = chunk_data.get(pos..pos.saturating_add(msg_sz)) else {
                    break;
                };
                pos += msg_sz;
                if (msg_flags & 0x02) != 0 {
                    continue;
                }
                let mut cur = hdf5_reader::io::Cursor::new(payload);
                if let Ok(msg) = parse_message(type_id, msg_sz, &mut cur, off_sz, len_sz) {
                    if let HdfMessage::Continuation(cont) = msg {
                        if visited_conts.insert(cont.offset) && total_bytes < opts.max_header_bytes
                        {
                            let c_addr = sb_off.saturating_add(cont.offset);
                            let c_len = usize::try_from(cont.length).unwrap_or(0);
                            if c_len >= 8
                                && total_bytes.saturating_add(c_len) <= opts.max_header_bytes
                            {
                                if let Ok(cb) = storage.read_range(c_addr, c_len) {
                                    let raw_c = cb.as_ref();
                                    if raw_c.starts_with(b"OCHK") {
                                        let cc = c_len - 4;
                                        let st = u32::from_le_bytes(
                                            raw_c[cc..c_len].try_into().unwrap_or([0; 4]),
                                        );
                                        let ac = jenkins_lookup3(&raw_c[..cc]);
                                        if st != ac {
                                            push_event(
                                                report,
                                                opts,
                                                DamageEvent {
                                                    variable: Some(label.to_string()),
                                                    kind: DamageKind::HeaderChecksumMismatch,
                                                    offset: c_addr.saturating_add(cc as u64),
                                                    length: 4,
                                                    expected_checksum: Some(st),
                                                    actual_checksum: Some(ac),
                                                    chunk_coords: None,
                                                    record_index: None,
                                                    message: "OCHK continuation checksum mismatch"
                                                        .into(),
                                                },
                                            );
                                        }
                                        total_bytes = total_bytes.saturating_add(c_len);
                                        queue.push(raw_c[4..cc].to_vec());
                                    }
                                }
                            }
                        }
                    } else {
                        out.messages.push(msg);
                    }
                }
            }
        }
        return Some(out);
    }

    // Fallback to strict v1/v2 `ObjectHeader::parse_at_storage_with_limit` using
    // user-block-shifted storage so `sb_off > 0` resolves accurately.
    let view = OffsetStorage {
        inner: storage,
        base: sb_off,
    };
    if let Ok(oh) = hdf5_reader::object_header::ObjectHeader::parse_at_storage_with_limit(
        &view,
        addr,
        off_sz,
        len_sz,
        opts.max_header_bytes,
    ) {
        out.messages = oh.messages;
        return Some(out);
    }
    push_event(
        report,
        opts,
        DamageEvent {
            variable: Some(label.to_string()),
            kind: DamageKind::HeaderTruncated,
            offset: file_addr,
            length: 0,
            expected_checksum: None,
            actual_checksum: None,
            chunk_coords: None,
            record_index: None,
            message: "unable to parse object header".into(),
        },
    );
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive non-destructive HDF5 object walker sharing visited set and limits"
)]
fn scan_object(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    addr: u64,
    path: &str,
    opts: &ScanOptions,
    registry: &FilterRegistry,
    visited: &mut HashSet<u64>,
    depth: usize,
    report: &mut HealthReport,
) {
    if depth > opts.max_tree_depth || !visited.insert(addr) || is_undef(addr, off_sz) {
        return;
    }
    let Some(parsed) =
        parse_ohdr_non_destructive(storage, sb_off, off_sz, len_sz, addr, path, opts, report)
    else {
        return;
    };

    let mut dataspace = None;
    let mut datatype = None;
    let mut layout = None;
    let mut filters: Vec<FilterDescription> = Vec::new();
    let mut class_attr = None;
    let mut name_attr = None;
    let mut child_links: Vec<(String, u64)> = Vec::new();

    for msg in &parsed.messages {
        match msg {
            HdfMessage::Dataspace(ds) => dataspace = Some(ds),
            HdfMessage::Datatype(dt) => datatype = Some(dt),
            HdfMessage::DataLayout(dl) => layout = Some(&dl.layout),
            HdfMessage::FilterPipeline(fp) => filters = fp.filters.clone(),
            HdfMessage::Link(link) => {
                if let LinkTarget::Hard { address } = link.target {
                    child_links.push((link.name.clone(), address));
                }
            }
            HdfMessage::SymbolTable(st) => {
                collect_symtab_children(
                    storage,
                    sb_off,
                    off_sz,
                    len_sz,
                    st,
                    opts,
                    &mut child_links,
                );
            }
            HdfMessage::Attribute(attr) => {
                if attr.name == "CLASS" {
                    if let Ok(s) = std::str::from_utf8(&attr.raw_data) {
                        class_attr = Some(s.trim_end_matches('\0').to_string());
                    }
                } else if attr.name == "NAME" {
                    if let Ok(s) = std::str::from_utf8(&attr.raw_data) {
                        name_attr = Some(s.trim_end_matches('\0').to_string());
                    }
                }
            }
            HdfMessage::LinkInfo(info) => {
                if !is_undef(info.fractal_heap_address, off_sz) {
                    audit_frhp_checksum(
                        storage,
                        sb_off,
                        off_sz,
                        len_sz,
                        info.fractal_heap_address,
                        path,
                        opts,
                        report,
                    );
                }
                if !is_undef(info.btree_name_index_address, off_sz) {
                    audit_btree_v2_checksum(
                        storage,
                        sb_off,
                        off_sz,
                        len_sz,
                        info.btree_name_index_address,
                        path,
                        opts,
                        0,
                        report,
                    );
                }
            }
            _ => {}
        }
    }

    if let (Some(ds), Some(dt), Some(dl)) = (dataspace, datatype, layout) {
        if !is_hidden_dim_scale_attr(class_attr.as_deref(), name_attr.as_deref()) {
            let elem_sz = usize::try_from(dt.size).unwrap_or(1).max(1);
            let var_name = path.trim_matches('/').to_string();
            let vh = audit_dataset(
                storage,
                sb_off,
                off_sz,
                len_sz,
                &var_name,
                &ds.dims,
                ds.dataspace_type,
                dt.datatype.clone(),
                elem_sz,
                dl,
                &filters,
                opts,
                registry,
                report,
            );
            report.variables.push(vh);
        }
        return;
    }

    for (name, child_addr) in child_links {
        let child_path = if path == "/" {
            format!("/{name}")
        } else {
            format!("{}/{name}", path.trim_end_matches('/'))
        };
        scan_object(
            storage,
            sb_off,
            off_sz,
            len_sz,
            child_addr,
            &child_path,
            opts,
            registry,
            visited,
            depth + 1,
            report,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "non-destructive FRHP checksum audit passes explicit superblock geometry"
)]
fn audit_frhp_checksum(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    addr: u64,
    label: &str,
    opts: &ScanOptions,
    report: &mut HealthReport,
) {
    let base_hdr_len = 14 + 12 * usize::from(len_sz) + 3 * usize::from(off_sz) + 8 + 4;
    let file_addr = sb_off.saturating_add(addr);
    let prefix = match storage.read_range(file_addr, 9) {
        Ok(p) => p,
        Err(_) => {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::HeapChecksumMismatch,
                    offset: file_addr,
                    length: base_hdr_len as u64,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "truncated fractal heap header".into(),
                },
            );
            return;
        }
    };
    let pbytes = prefix.as_ref();
    if !pbytes.starts_with(b"FRHP") {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::HeapChecksumMismatch,
                offset: file_addr,
                length: 4,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "invalid FRHP signature".into(),
            },
        );
        return;
    }
    let io_filters_len = u16::from_le_bytes([pbytes[7], pbytes[8]]);
    let hdr_len = if io_filters_len > 0 {
        base_hdr_len
            .saturating_add(usize::from(len_sz))
            .saturating_add(4)
            .saturating_add(usize::from(io_filters_len))
    } else {
        base_hdr_len
    };
    let Ok(buf) = storage.read_range(file_addr, hdr_len) else {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::HeapChecksumMismatch,
                offset: file_addr,
                length: hdr_len as u64,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "truncated fractal heap header".into(),
            },
        );
        return;
    };
    let bytes = buf.as_ref();
    if !bytes.starts_with(b"FRHP") {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::HeapChecksumMismatch,
                offset: file_addr,
                length: 4,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "invalid FRHP signature".into(),
            },
        );
        return;
    }
    let csum_pos = bytes.len() - 4;
    if let Ok(arr) = bytes[csum_pos..].try_into() {
        let stored = u32::from_le_bytes(arr);
        let actual = jenkins_lookup3(&bytes[..csum_pos]);
        if stored != actual {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::HeapChecksumMismatch,
                    offset: file_addr.saturating_add(csum_pos as u64),
                    length: 4,
                    expected_checksum: Some(stored),
                    actual_checksum: Some(actual),
                    chunk_coords: None,
                    record_index: None,
                    message: format!(
                        "FRHP checksum mismatch: expected {stored:#010x}, got {actual:#010x}"
                    ),
                },
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "non-destructive B-tree v2 checksum audit passes explicit superblock geometry and depth"
)]
fn audit_btree_v2_checksum(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    addr: u64,
    label: &str,
    opts: &ScanOptions,
    depth: usize,
    report: &mut HealthReport,
) {
    if depth > opts.max_tree_depth || is_undef(addr, off_sz) {
        return;
    }
    let hdr_len = 16 + usize::from(off_sz) + 2 + usize::from(len_sz) + 4;
    let file_addr = sb_off.saturating_add(addr);
    let Ok(buf) = storage.read_range(file_addr, hdr_len) else {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::IndexChecksumMismatch,
                offset: file_addr,
                length: hdr_len as u64,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "truncated BTHD v2 header".into(),
            },
        );
        return;
    };
    let bytes = buf.as_ref();
    if !bytes.starts_with(b"BTHD") {
        push_event(
            report,
            opts,
            DamageEvent {
                variable: Some(label.to_string()),
                kind: DamageKind::IndexSignatureInvalid,
                offset: file_addr,
                length: 4,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: None,
                record_index: None,
                message: "invalid BTHD signature".into(),
            },
        );
        return;
    }
    let csum_pos = bytes.len() - 4;
    if let Ok(arr) = bytes[csum_pos..].try_into() {
        let stored = u32::from_le_bytes(arr);
        let actual = jenkins_lookup3(&bytes[..csum_pos]);
        if stored != actual {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::IndexChecksumMismatch,
                    offset: file_addr.saturating_add(csum_pos as u64),
                    length: 4,
                    expected_checksum: Some(stored),
                    actual_checksum: Some(actual),
                    chunk_coords: None,
                    record_index: None,
                    message: format!(
                        "BTHD checksum mismatch: expected {stored:#010x}, got {actual:#010x}"
                    ),
                },
            );
        }
    }
}

#[derive(Debug, Clone)]
struct ScannedChunk {
    coords: Vec<u64>,
    address: u64,
    size: u64,
    filter_mask: u32,
}

fn collect_symtab_children(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    st: &SymbolTableMessage,
    opts: &ScanOptions,
    out: &mut Vec<(String, u64)>,
) {
    let view = OffsetStorage {
        inner: storage,
        base: sb_off,
    };
    let Ok(heap) = LocalHeap::parse_at_storage(&view, st.heap_address, off_sz, len_sz) else {
        return;
    };
    let Ok(leaves) = btree_v1::collect_btree_v1_leaves_storage(
        &view,
        st.btree_address,
        off_sz,
        len_sz,
        None,
        &[],
        None,
    ) else {
        return;
    };
    let Ok(heap_len) = usize::try_from(heap.data_segment_size) else {
        return;
    };
    if heap_len > opts.max_header_bytes {
        return;
    }
    let Ok(heap_buf) = view.read_range(heap.data_segment_address, heap_len) else {
        return;
    };
    let entry_size = usize::from(off_sz) * 2 + 4 + 4 + 16;
    let hdr_len = 8 + usize::from(off_sz) * 2;
    let mut visited = HashSet::new();
    for (_key, snod_addr) in leaves {
        if !visited.insert(snod_addr) {
            continue;
        }
        let Ok(prefix) = view.read_range(snod_addr, hdr_len) else {
            continue;
        };
        let mut pcur = Cursor::new(prefix.as_ref());
        if pcur.read_bytes(4).ok() != Some(b"SNOD".as_slice()) || pcur.read_u8().ok() != Some(1) {
            continue;
        }
        if pcur.skip(1).is_err() {
            continue;
        }
        let Ok(num_symbols) = pcur.read_u16_le() else {
            continue;
        };
        let node_len = 8usize.saturating_add(usize::from(num_symbols).saturating_mul(entry_size));
        let Ok(node_bytes) = view.read_range(snod_addr, node_len) else {
            continue;
        };
        let mut ncur = Cursor::new(node_bytes.as_ref());
        let Ok(snod) = SymbolTableNode::parse(&mut ncur, off_sz, len_sz) else {
            continue;
        };
        for entry in snod.entries {
            if entry.cache_type == 2 || is_undef(entry.object_header_address, off_sz) {
                continue;
            }
            if let Ok(name) = heap.get_string_segment(entry.link_name_offset, heap_buf.as_ref()) {
                out.push((name, entry.object_header_address));
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal B-tree v1 walker retaining sibling recovery context"
)]
fn walk_btree_v1_chunks(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    start_addr: u64,
    ndims: usize,
    chunk_shape: &[u32],
    label: &str,
    opts: &ScanOptions,
    visited: &mut HashSet<u64>,
    depth: usize,
    out: &mut Vec<ScannedChunk>,
    report: &mut HealthReport,
) {
    let mut addr = start_addr;
    loop {
        if depth > opts.max_tree_depth || is_undef(addr, off_sz) || !visited.insert(addr) {
            return;
        }
        let file_addr = sb_off.saturating_add(addr);
        let phys = storage.len();
        if file_addr.saturating_add(8) > phys {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::IndexSignatureInvalid,
                    offset: file_addr,
                    length: 0,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "v1 B-tree node address past EOF".into(),
                },
            );
            return;
        }
        let Ok(hdr) = storage.read_range(file_addr, 8) else {
            return;
        };
        let hb = hdr.as_ref();
        if !hb.starts_with(b"TREE") || hb[4] != 1 {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::IndexSignatureInvalid,
                    offset: file_addr,
                    length: 8,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "invalid v1 chunk B-tree node signature or type".into(),
                },
            );
            return;
        }
        let level = hb[5];
        let entries_used = u16::from_le_bytes([hb[6], hb[7]]) as usize;
        let Some(key_bytes) = ndims
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(8))
        else {
            return;
        };
        let Some(node_len) = (entries_used.saturating_add(1))
            .checked_mul(key_bytes)
            .and_then(|k| k.checked_add(entries_used.saturating_mul(usize::from(off_sz))))
            .and_then(|k| {
                k.checked_add(8usize.saturating_add(2usize.saturating_mul(usize::from(off_sz))))
            })
        else {
            return;
        };
        if node_len > opts.max_header_bytes {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::IndexSignatureInvalid,
                    offset: file_addr,
                    length: node_len as u64,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "v1 B-tree node size exceeds safety cap".into(),
                },
            );
            return;
        }
        let Ok(node_buf) = storage.read_range(file_addr, node_len) else {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::HeaderTruncated,
                    offset: file_addr,
                    length: node_len as u64,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "truncated v1 B-tree node".into(),
                },
            );
            return;
        };
        let mut cur = Cursor::new(node_buf.as_ref());
        let Ok(node) = btree_v1::BTreeV1Node::parse(
            &mut cur,
            off_sz,
            len_sz,
            Some(u32::try_from(ndims).unwrap_or(0)),
        ) else {
            push_event(
                report,
                opts,
                DamageEvent {
                    variable: Some(label.to_string()),
                    kind: DamageKind::IndexSignatureInvalid,
                    offset: file_addr,
                    length: node_len as u64,
                    expected_checksum: None,
                    actual_checksum: None,
                    chunk_coords: None,
                    record_index: None,
                    message: "failed to parse v1 B-tree node entries".into(),
                },
            );
            return;
        };

        if level == 0 {
            for (i, &child_addr) in node.children.iter().enumerate() {
                if let Some(btree_v1::BTreeV1Key::RawData {
                    chunk_size,
                    filter_mask,
                    offsets,
                }) = node.keys.get(i)
                {
                    let coords: Vec<u64> = offsets
                        .iter()
                        .take(ndims)
                        .zip(chunk_shape)
                        .map(|(&off, &cs)| off / u64::from(cs.max(1)))
                        .collect();
                    out.push(ScannedChunk {
                        coords,
                        address: child_addr,
                        size: u64::from(*chunk_size),
                        filter_mask: *filter_mask,
                    });
                }
            }
        } else {
            for &child_addr in &node.children {
                walk_btree_v1_chunks(
                    storage,
                    sb_off,
                    off_sz,
                    len_sz,
                    child_addr,
                    ndims,
                    chunk_shape,
                    label,
                    opts,
                    visited,
                    depth + 1,
                    out,
                    report,
                );
            }
        }
        if is_undef(node.right_sibling, off_sz) {
            return;
        }
        addr = node.right_sibling;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal dataset audit passing resolved HDF5 metadata messages"
)]
fn audit_dataset(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    var_name: &str,
    dims: &[u64],
    _ds_type: DataspaceType,
    _datatype: Datatype,
    elem_sz: usize,
    layout: &DataLayout,
    filters: &[FilterDescription],
    opts: &ScanOptions,
    registry: &FilterRegistry,
    report: &mut HealthReport,
) -> VariableHealth {
    let phys = storage.len();
    let mut vh = VariableHealth {
        name: var_name.to_string(),
        ..VariableHealth::default()
    };
    match layout {
        DataLayout::Compact { .. } | DataLayout::Virtual { .. } => {
            vh.total_units = 1;
            vh.intact = 1;
        }
        DataLayout::Contiguous { address, size } => {
            vh.total_units = 1;
            if is_undef(*address, off_sz) || *size == 0 {
                vh.intact = 1;
            } else {
                let start = sb_off.saturating_add(*address);
                let end = start.saturating_add(*size);
                if end > phys {
                    vh.out_of_bounds = 1;
                    push_event(
                        report,
                        opts,
                        DamageEvent {
                            variable: Some(var_name.to_string()),
                            kind: DamageKind::ChunkOutOfBounds,
                            offset: start,
                            length: *size,
                            expected_checksum: None,
                            actual_checksum: None,
                            chunk_coords: None,
                            record_index: None,
                            message: format!("contiguous dataset spans {start}..{end}, EOF={phys}"),
                        },
                    );
                } else {
                    vh.intact = 1;
                }
            }
        }
        DataLayout::Chunked {
            address,
            dims: chunk_dims,
            chunk_indexing,
            ..
        } => {
            let mut chunks = Vec::new();
            let walk_implicit = !matches!(chunk_indexing.as_ref(), Some(ChunkIndexing::Implicit));
            collect_chunk_entries_for_layout(
                storage,
                sb_off,
                off_sz,
                len_sz,
                *address,
                dims,
                chunk_dims,
                chunk_indexing.as_ref(),
                elem_sz,
                var_name,
                opts,
                Some(report),
                walk_implicit,
                &mut chunks,
            );
            if matches!(chunk_indexing.as_ref(), Some(ChunkIndexing::Implicit)) {
                vh.total_units = 0;
            }
            let default_chunk_len = chunk_dims
                .iter()
                .fold(u64::try_from(elem_sz).unwrap_or(1), |acc, &d| {
                    acc.saturating_mul(u64::from(d))
                });
            for chunk in &chunks {
                vh.total_units = vh.total_units.saturating_add(1);
                let byte_len = if chunk.size > 0 {
                    chunk.size
                } else {
                    default_chunk_len
                };
                let file_addr = sb_off.saturating_add(chunk.address);
                if byte_len > opts.max_chunk_bytes as u64
                    || file_addr.checked_add(byte_len).is_none()
                {
                    vh.out_of_bounds = vh.out_of_bounds.saturating_add(1);
                    vh.damaged_coords.push(chunk.coords.clone());
                    push_event(
                        report,
                        opts,
                        DamageEvent {
                            variable: Some(var_name.to_string()),
                            kind: DamageKind::ChunkOutOfBounds,
                            offset: file_addr,
                            length: byte_len,
                            expected_checksum: None,
                            actual_checksum: None,
                            chunk_coords: Some(chunk.coords.clone()),
                            record_index: None,
                            message: format!(
                                "chunk size {byte_len} exceeds safety cap or overflows"
                            ),
                        },
                    );
                    continue;
                }
                let end = file_addr.saturating_add(byte_len);
                if end > phys {
                    if file_addr < phys {
                        vh.truncated = vh.truncated.saturating_add(1);
                    } else {
                        vh.out_of_bounds = vh.out_of_bounds.saturating_add(1);
                    }
                    vh.damaged_coords.push(chunk.coords.clone());
                    push_event(
                        report,
                        opts,
                        DamageEvent {
                            variable: Some(var_name.to_string()),
                            kind: if file_addr < phys {
                                DamageKind::ChunkTruncated
                            } else {
                                DamageKind::ChunkOutOfBounds
                            },
                            offset: file_addr,
                            length: byte_len,
                            expected_checksum: None,
                            actual_checksum: None,
                            chunk_coords: Some(chunk.coords.clone()),
                            record_index: None,
                            message: format!(
                                "chunk {:?} spans {file_addr}..{end}, EOF={phys}",
                                chunk.coords
                            ),
                        },
                    );
                    continue;
                }
                let read_len = usize::try_from(byte_len).unwrap_or(0);
                let Ok(buf) = storage.read_range(file_addr, read_len) else {
                    vh.truncated = vh.truncated.saturating_add(1);
                    vh.damaged_coords.push(chunk.coords.clone());
                    continue;
                };
                if let Err(ev) = verify_chunk_integrity(
                    buf.as_ref(),
                    filters,
                    chunk.filter_mask,
                    elem_sz,
                    var_name,
                    &chunk.coords,
                    file_addr,
                    opts,
                    registry,
                ) {
                    if ev.kind == DamageKind::ChunkChecksumMismatch {
                        vh.checksum_failed = vh.checksum_failed.saturating_add(1);
                    } else {
                        vh.decompress_failed = vh.decompress_failed.saturating_add(1);
                    }
                    vh.damaged_coords.push(chunk.coords.clone());
                    push_event(report, opts, *ev);
                    continue;
                }
                vh.intact = vh.intact.saturating_add(1);
            }
        }
    }
    vh
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal chunk checksum and decompression verifier"
)]
fn verify_chunk_integrity(
    raw: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    elem_sz: usize,
    var_name: &str,
    coords: &[u64],
    file_addr: u64,
    opts: &ScanOptions,
    registry: &FilterRegistry,
) -> std::result::Result<(), Box<DamageEvent>> {
    if filters.is_empty() {
        return Ok(());
    }
    // Check outermost Fletcher-32 fast-path directly without allocating when active.
    let outermost_idx = filters.len() - 1;
    let outermost_skipped = outermost_idx < 32 && (filter_mask & (1u32 << outermost_idx)) != 0;
    if filters[outermost_idx].id == FILTER_FLETCHER32 && !outermost_skipped {
        if raw.len() < 4 {
            return Err(Box::new(DamageEvent {
                variable: Some(var_name.to_string()),
                kind: DamageKind::ChunkChecksumMismatch,
                offset: file_addr,
                length: raw.len() as u64,
                expected_checksum: None,
                actual_checksum: None,
                chunk_coords: Some(coords.to_vec()),
                record_index: None,
                message: "chunk shorter than 4-byte Fletcher-32 checksum".into(),
            }));
        }
        let split = raw.len() - 4;
        let stored = u32::from_le_bytes(raw[split..].try_into().unwrap_or([0; 4]));
        let actual = fletcher32(&raw[..split]);
        if stored != actual {
            return Err(Box::new(DamageEvent {
                variable: Some(var_name.to_string()),
                kind: DamageKind::ChunkChecksumMismatch,
                offset: file_addr.saturating_add(split as u64),
                length: 4,
                expected_checksum: Some(stored),
                actual_checksum: Some(actual),
                chunk_coords: Some(coords.to_vec()),
                record_index: None,
                message: format!(
                    "Fletcher-32 checksum mismatch on chunk {coords:?}: expected {stored:#010x}, got {actual:#010x}"
                ),
            }));
        }
    }

    if !opts.verify_decompress {
        return Ok(());
    }
    let mut decoded = Vec::new();
    match hdf5_reader::filters::apply_pipeline_into_with_security(
        raw,
        filters,
        filter_mask,
        elem_sz,
        Some(registry),
        Some(opts.max_chunk_bytes),
        Some(&opts.security_limits),
        &mut decoded,
    ) {
        Ok(_) => Ok(()),
        Err(err) => {
            let kind = if matches!(err, hdf5_reader::error::Error::ChecksumMismatch { .. }) {
                DamageKind::ChunkChecksumMismatch
            } else {
                DamageKind::ChunkDecompressFailed
            };
            let (expected_checksum, actual_checksum) = match err {
                hdf5_reader::error::Error::ChecksumMismatch { expected, actual } => {
                    (Some(expected), Some(actual))
                }
                _ => (None, None),
            };
            Err(Box::new(DamageEvent {
                variable: Some(var_name.to_string()),
                kind,
                offset: file_addr,
                length: raw.len() as u64,
                expected_checksum,
                actual_checksum,
                chunk_coords: Some(coords.to_vec()),
                record_index: None,
                message: format!("chunk {coords:?} decode failed: {err}"),
            }))
        }
    }
}

/// Salvage all intact chunks or Classic records from `input` into a clean atomic `output` file.
///
/// Never mutates `input`. Damaged chunks/records are substituted with declared `_FillValue`
/// (or `NaN` for floating-point variables without an explicit `_FillValue`).
pub fn recover_file(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    opts: &RecoveryOptions,
) -> Result<RecoveryReport> {
    let in_path = input.as_ref();
    let out_path = output.as_ref();
    let health = scan_file(in_path, &opts.scan);
    if health.exit_code == 2 {
        return Err(OpsError::UnrecoverableHeader(
            health
                .events
                .first()
                .map(|e| e.message.clone())
                .unwrap_or_else(|| "unreadable file header".into()),
        ));
    }

    let report = match health.format {
        Some(fmt) if is_classic_format(fmt) => {
            recover_classic(in_path, out_path, fmt, health, opts)?
        }
        Some(NcFormat::Hdf4) => {
            return Err(OpsError::Unsupported(
                "HDF4-SD recovery is not supported; use convert/repack on intact HDF4-SD datasets"
                    .into(),
            ));
        }
        Some(_) => recover_hdf5(in_path, out_path, health, opts)?,
        None => return Err(OpsError::UnrecoverableHeader("unknown format".into())),
    };

    if let Some(report_path) = &opts.report_path {
        if let Some(parent) = report_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(report_path, report.to_json())?;
    }
    Ok(report)
}

fn recover_classic(
    input: &Path,
    output: &Path,
    fmt: NcFormat,
    health: HealthReport,
    opts: &RecoveryOptions,
) -> Result<RecoveryReport> {
    let raw = fs::read(input)?;
    let header = parse_header(&raw, fmt)?;
    let rec_start = header
        .variables
        .iter()
        .filter(|v| v.is_record_var)
        .map(|v| v.data_offset)
        .min();
    let stride = compute_record_stride(&header.variables).unwrap_or(0);
    let phys = u64::try_from(raw.len()).unwrap_or(0);
    let complete_recs = match rec_start {
        Some(start) if stride > 0 && phys > start => (phys - start) / stride,
        _ => 0,
    };
    let declared_recs = if (fmt == NcFormat::Cdf5 && header.numrecs == u64::MAX)
        || (fmt != NcFormat::Cdf5 && header.numrecs == u64::from(u32::MAX))
    {
        complete_recs
    } else {
        header.numrecs
    };
    let intact_recs = complete_recs.min(declared_recs);
    let out_recs = if opts.truncate_to_complete_records {
        intact_recs
    } else {
        declared_recs
    };

    let mut filled_slices = Vec::new();
    let mut recoded = 0u64;
    atomic_write_file(output, |writer| {
        let mut schema = StreamingNcSchema::new();
        let mut dim_ids = BTreeMap::new();
        for dim in &header.dimensions {
            let id = if dim.is_unlimited {
                schema.add_unlimited_dimension(&dim.name)?
            } else {
                schema.add_dimension(&dim.name, dim.size)?
            };
            dim_ids.insert(dim.name.clone(), id);
        }
        for attr in &header.global_attributes {
            let _ = schema.add_attribute(&attr.name, attr.value.clone());
        }
        let mut var_ids = Vec::with_capacity(header.variables.len());
        for var in &header.variables {
            let ids: Vec<_> = var.dimensions().iter().map(|d| dim_ids[&d.name]).collect();
            let vid = schema_add_variable(&mut schema, &var.name, &var.dtype, &ids)?;
            apply_classic_fill_attr(&mut schema, vid, &var.attributes, &var.dtype)?;
            for attr in &var.attributes {
                if attr.name != "_FillValue" {
                    let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                }
            }
            var_ids.push(vid);
        }
        let mut sw = StreamingNetcdfWriter::create(
            writer,
            schema,
            NcWriteOptions {
                format: nc_format_to_write(fmt),
            },
        )?;
        for (vidx, var) in header.variables.iter().enumerate() {
            let elem_sz = var.dtype.size().unwrap_or(1);
            if !var.is_record_var {
                let shape = var.shape();
                let byte_len = checked_bytes_usize(&shape, elem_sz)?;
                let fill_pat = recovery_fill_bytes_le(&var.attributes, &var.dtype, elem_sz);
                let salvaged = salvage_contiguous_prefix(
                    byte_len,
                    u64::try_from(byte_len).unwrap_or(u64::MAX),
                    var.data_offset,
                    phys,
                    elem_sz,
                    &fill_pat,
                    |prefix| {
                        be_to_native_in_place(prefix, elem_sz);
                        Ok(())
                    },
                    |off, len| {
                        let start = usize::try_from(off).ok()?;
                        let end = start.checked_add(len)?;
                        raw.get(start..end).map(|s| s.to_vec())
                    },
                )?;
                if salvaged.truncated {
                    filled_slices.push(FilledSlice {
                        variable: var.name.clone(),
                        chunk_coords: None,
                        record_index: None,
                        reason: "truncated classic fixed variable tail replaced with _FillValue"
                            .into(),
                    });
                } else {
                    recoded = recoded.saturating_add(1);
                }
                let origin = vec![0u64; shape.len()];
                if !shape.contains(&0) {
                    classic_write_slab_bytes(
                        &mut sw,
                        var_ids[vidx],
                        &var.dtype,
                        &origin,
                        &shape,
                        &salvaged.bytes,
                    )?;
                }
            } else {
                let mut rec_shape = var.shape();
                if let Some(first) = rec_shape.first_mut() {
                    *first = 1;
                }
                let rec_bytes = checked_bytes_usize(&rec_shape, elem_sz)?;
                let fill_pat = recovery_fill_bytes_le(&var.attributes, &var.dtype, elem_sz);
                let fill_buf = make_filled_buffer(rec_bytes, &fill_pat);
                let mut origin = vec![0u64; rec_shape.len()];
                for r in 0..out_recs {
                    origin[0] = r;
                    let off = var.data_offset.saturating_add(r.saturating_mul(stride));
                    let start = usize::try_from(off).unwrap_or(raw.len());
                    if r < intact_recs {
                        if let Some(be) = raw.get(start..start.saturating_add(rec_bytes)) {
                            let mut le = be.to_vec();
                            be_to_native_in_place(&mut le, elem_sz);
                            classic_write_slab_bytes(
                                &mut sw,
                                var_ids[vidx],
                                &var.dtype,
                                &origin,
                                &rec_shape,
                                &le,
                            )?;
                            recoded = recoded.saturating_add(1);
                            continue;
                        }
                    }
                    classic_write_slab_bytes(
                        &mut sw,
                        var_ids[vidx],
                        &var.dtype,
                        &origin,
                        &rec_shape,
                        &fill_buf,
                    )?;
                    filled_slices.push(FilledSlice {
                        variable: var.name.clone(),
                        chunk_coords: None,
                        record_index: Some(r),
                        reason: "truncated classic record".into(),
                    });
                }
            }
        }
        let _ = sw.finish()?;
        Ok(())
    })?;

    Ok(RecoveryReport {
        health,
        output_path: output.to_path_buf(),
        intact_chunks_copied_raw: 0,
        intact_chunks_recoded: recoded,
        filled_chunks: filled_slices.len() as u64,
        recovered_records: intact_recs,
        total_declared_records: declared_recs,
        filled_slices,
    })
}

fn recover_hdf5(
    input: &Path,
    output: &Path,
    health: HealthReport,
    opts: &RecoveryOptions,
) -> Result<RecoveryReport> {
    let storage: DynStorage = Arc::new(FileStorage::open(input)?);
    let sb_off = find_magic_in_storage(storage.as_ref())
        .map_err(|_| OpsError::UnrecoverableHeader("missing HDF5 superblock".into()))?;
    let mut dummy_report = HealthReport {
        physical_size: storage.len(),
        ..HealthReport::default()
    };
    let sb = parse_sb_non_destructive(storage.as_ref(), sb_off, &opts.scan, &mut dummy_report)
        .ok_or_else(|| OpsError::UnrecoverableHeader("corrupt HDF5 superblock".into()))?;
    let registry = FilterRegistry::new();

    let open_limits = crate::OpenLimits {
        security_limits: opts.scan.security_limits,
        max_chunk_bytes: Some(opts.scan.max_chunk_bytes),
        max_object_header_bytes: Some(opts.scan.max_header_bytes),
        max_metadata_cache_bytes: None,
    };
    // Open strict HDF5 file if reachable for full NetCDF-4 metadata; otherwise fall back to raw OHDR scan.
    let nc_opt = recover_opt_allow_corrupt(
        netcdf_reader::NcFile::open_with_options(input, open_limits.to_nc_open_options()),
        netcdf_reader::Error::is_resource_limit,
    )?;
    let owned_h5_opt;
    let h5_opt: Option<&Hdf5File> = if let Some(h5) = nc_opt.as_ref().and_then(|nc| nc.hdf5_file())
    {
        Some(h5)
    } else {
        owned_h5_opt = recover_opt_allow_corrupt(
            Hdf5File::open_with_options(input, open_limits.to_h5_open_options()),
            hdf5_reader::error::Error::is_resource_limit,
        )?;
        owned_h5_opt.as_ref()
    };

    let mut damaged_by_var: BTreeMap<String, BTreeSet<Vec<u64>>> = BTreeMap::new();
    for ev in &health.events {
        if let (Some(var), Some(coords)) = (&ev.variable, &ev.chunk_coords) {
            damaged_by_var
                .entry(normalize_rel_path(var))
                .or_default()
                .insert(coords.clone());
        }
    }

    let mut raw_copied = 0u64;
    let mut recoded = 0u64;
    let mut filled_slices = Vec::new();

    let root_opt = match nc_opt.as_ref() {
        Some(nc) => {
            recover_opt_allow_corrupt(nc.root_group(), netcdf_reader::Error::is_resource_limit)?
        }
        None => None,
    };
    if let (Some(nc), Some(h5), Some(root)) = (nc_opt.as_ref(), h5_opt.as_ref(), root_opt) {
        let mut groups = Vec::new();
        collect_groups(root, "", &mut groups);
        atomic_write_file(output, |writer| {
            let mut sb_builder = Nc4SinkBuilder::new(nc.format());
            sb_builder.root_attrs = root.attributes.clone();
            sb_builder.group_attrs = groups
                .iter()
                .filter(|(gp, _)| gp != "/")
                .map(|(gp, g)| (normalize_rel_path(gp), g.attributes.clone()))
                .collect();
            let mut dim_ids = BTreeMap::new();
            let mut dim_names = BTreeSet::new();
            for (gp, grp) in &groups {
                let norm_gp = normalize_rel_path(gp);
                for d in &grp.dimensions {
                    let p = join_path(&norm_gp, &d.name);
                    dim_names.insert(p.clone());
                    dim_ids.insert(p.clone(), sb_builder.add_dim(&p, d.size, d.is_unlimited));
                }
            }
            let mut vars_meta = Vec::new();
            for (gp, grp) in &groups {
                let norm_gp = normalize_rel_path(gp);
                for v in &grp.variables {
                    let rel_path = join_path(&norm_gp, &v.name);
                    let ds = resolve_h5_dataset(h5, &rel_path)?;
                    let ids: Vec<usize> = v
                        .dimensions()
                        .iter()
                        .map(|d| {
                            let resolved = resolve_dim_path_in_ancestors(&norm_gp, &d.name, &dim_names)
                                .ok_or_else(|| {
                                    OpsError::SchemaMismatch(format!(
                                        "dimension '{}' referenced by '{rel_path}' not found in group ancestry",
                                        d.name
                                    ))
                                })?;
                            dim_ids.get(&resolved).copied().ok_or_else(|| {
                                OpsError::SchemaMismatch(format!(
                                    "missing dimension id for '{resolved}'"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let elem_sz = v.dtype.size().unwrap_or(1);
                    let fill_val = recovery_fill_bytes_le(&v.attributes, &v.dtype, elem_sz);
                    let chunk_shape = ds.chunk_shape().map(|c| c.to_vec());
                    if let Some(ref cs) = chunk_shape {
                        check_chunk_nonzero(cs, &rel_path)?;
                    }
                    let le_ok = is_little_endian_datatype(ds.dtype());
                    let filters = ds.filters().to_vec();
                    sb_builder.add_var(SinkVar {
                        path: rel_path.clone(),
                        datatype: nc_type_to_h5(&v.dtype)?,
                        dims: ids,
                        shape: v.shape(),
                        chunk_shape: chunk_shape.clone(),
                        filters: filters.clone(),
                        fill_value: Some(fill_val.clone()),
                        fill_time: Some(ds.fill_time()),
                        attributes: v.attributes.clone(),
                    });
                    vars_meta.push((
                        rel_path,
                        v.dtype.clone(),
                        elem_sz,
                        chunk_shape,
                        filters,
                        fill_val,
                        le_ok,
                    ));
                }
            }

            let mut sink = sb_builder.create(writer)?;
            for (vidx, (rel_path, dtype, elem_sz, chunk_shape, filters, fill_pat, le_ok)) in
                vars_meta.iter().enumerate()
            {
                let ds = resolve_h5_dataset(h5, rel_path)?;
                if let Some(cs) = chunk_shape {
                    let manifest = ds.chunk_manifest()?;
                    let chunk_bytes = checked_bytes_usize(cs, *elem_sz)?;
                    let fill_buf = make_filled_buffer(chunk_bytes, fill_pat);
                    let bad_set = damaged_by_var.get(rel_path);
                    if *le_ok {
                        let mut idx = 0usize;
                        while idx < manifest.chunks.len() {
                            let entry = &manifest.chunks[idx];
                            if bad_set.is_some_and(|s| s.contains(&entry.chunk_coords)) {
                                sink.write_chunk(vidx, &entry.chunk_coords, &fill_buf)?;
                                filled_slices.push(FilledSlice {
                                    variable: rel_path.clone(),
                                    chunk_coords: Some(entry.chunk_coords.clone()),
                                    record_index: None,
                                    reason: "damaged or corrupt chunk replaced with _FillValue"
                                        .into(),
                                });
                                idx += 1;
                                continue;
                            }
                            let mut run_end = idx + 1;
                            while run_end < manifest.chunks.len()
                                && !bad_set.is_some_and(|s| {
                                    s.contains(&manifest.chunks[run_end].chunk_coords)
                                })
                            {
                                run_end += 1;
                            }
                            for_each_manifest_chunk_batch(
                                &manifest.chunks[idx..run_end],
                                None,
                                h5.max_read_bytes(),
                                |batch| {
                                    let mut handle_raw =
                                        |entry: &hdf5_reader::ManifestChunk,
                                         rc: Option<hdf5_reader::RawChunk>|
                                         -> Result<()> {
                                            if let Some(rc) = rc {
                                                let ok = verify_chunk_integrity(
                                                    &rc.data,
                                                    filters,
                                                    rc.filter_mask,
                                                    *elem_sz,
                                                    rel_path,
                                                    &entry.chunk_coords,
                                                    entry.offset,
                                                    &opts.scan,
                                                    &registry,
                                                )
                                                .is_ok();
                                                if ok {
                                                    sink.write_raw_chunk(
                                                        vidx,
                                                        &entry.chunk_coords,
                                                        rc.filter_mask,
                                                        &rc.data,
                                                    )?;
                                                    raw_copied = raw_copied.saturating_add(1);
                                                    return Ok(());
                                                }
                                            }
                                            sink.write_chunk(vidx, &entry.chunk_coords, &fill_buf)?;
                                            filled_slices.push(FilledSlice {
                                                variable: rel_path.clone(),
                                                chunk_coords: Some(entry.chunk_coords.clone()),
                                                record_index: None,
                                                reason: "damaged or corrupt chunk replaced with _FillValue".into(),
                                            });
                                            Ok(())
                                        };
                                    match ds.read_raw_chunks_from_manifest(batch) {
                                        Ok(raw_chunks) => {
                                            for (entry, rc) in batch.iter().zip(raw_chunks) {
                                                handle_raw(entry, Some(rc))?;
                                            }
                                        }
                                        Err(e) if e.is_resource_limit() => return Err(e.into()),
                                        Err(_) => {
                                            // Isolate the failing chunk(s) so healthy siblings in
                                            // the same batch are still copied raw.
                                            for entry in batch {
                                                let single = match ds.read_raw_chunks_from_manifest(
                                                    std::slice::from_ref(entry),
                                                ) {
                                                    Ok(mut v) => v.pop(),
                                                    Err(e) if e.is_resource_limit() => {
                                                        return Err(e.into());
                                                    }
                                                    Err(_) => None,
                                                };
                                                handle_raw(entry, single)?;
                                            }
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                            idx = run_end;
                        }
                    } else {
                        for entry in &manifest.chunks {
                            let flagged_bad =
                                bad_set.is_some_and(|s| s.contains(&entry.chunk_coords));
                            if !flagged_bad {
                                // Big-endian source: decode to native LE before writing into LE sink.
                                let origin: Vec<u64> = entry
                                    .chunk_coords
                                    .iter()
                                    .zip(cs)
                                    .map(|(&c, &s)| c.saturating_mul(s))
                                    .collect();
                                let vshape = sink.shape(vidx);
                                let box_shape: Vec<u64> = origin
                                    .iter()
                                    .zip(cs.iter().zip(vshape))
                                    .map(|(&o, (&c, &tot))| c.min(tot.saturating_sub(o)))
                                    .collect();
                                if let Ok(sel) = slice_for_box(&origin, &box_shape) {
                                    match read_var_slab_bytes_le(nc, rel_path, dtype, &sel) {
                                        Ok(decoded) => {
                                            sink.write_slab(vidx, &origin, &box_shape, &decoded)?;
                                            recoded = recoded.saturating_add(1);
                                            continue;
                                        }
                                        Err(e) if is_ops_resource_limit(&e) => return Err(e),
                                        Err(_) => {}
                                    }
                                }
                            }
                            sink.write_chunk(vidx, &entry.chunk_coords, &fill_buf)?;
                            filled_slices.push(FilledSlice {
                                variable: rel_path.clone(),
                                chunk_coords: Some(entry.chunk_coords.clone()),
                                record_index: None,
                                reason: "damaged or corrupt chunk replaced with _FillValue".into(),
                            });
                        }
                    }
                } else {
                    let bytes = match ds.read_native_bytes() {
                        Ok(b) => {
                            recoded = recoded.saturating_add(1);
                            b
                        }
                        Err(e) if e.is_resource_limit() => return Err(e.into()),
                        Err(_) => {
                            let sz = checked_bytes_usize(sink.shape(vidx), *elem_sz)?;
                            let ds_dt = ds.dtype().clone();
                            let salvaged = if let Some((addr, dsize)) = ds.contiguous_extent() {
                                salvage_contiguous_prefix(
                                    sz,
                                    dsize,
                                    sb_off.saturating_add(addr),
                                    storage.len(),
                                    *elem_sz,
                                    fill_pat,
                                    |prefix| {
                                        if !*le_ok {
                                            h5_datatype_to_native_le(&ds_dt, prefix);
                                        }
                                        Ok(())
                                    },
                                    |off, len| {
                                        storage.read_range(off, len).ok().map(|b| b.to_vec())
                                    },
                                )?
                            } else {
                                SalvagedContiguous {
                                    bytes: make_filled_buffer(sz, fill_pat),
                                    truncated: true,
                                }
                            };
                            if salvaged.truncated {
                                filled_slices.push(FilledSlice {
                                    variable: rel_path.clone(),
                                    chunk_coords: None,
                                    record_index: None,
                                    reason:
                                        "truncated or unreadable contiguous dataset tail filled with _FillValue"
                                            .into(),
                                });
                            } else {
                                recoded = recoded.saturating_add(1);
                            }
                            salvaged.bytes
                        }
                    };
                    sink.write_contiguous_at(vidx, 0, &bytes)?;
                }
            }
            let _ = sink.finish()?;
            Ok(())
        })?;
    } else {
        // Fallback when superblock/root header failed strict open: emit recovered datasets from raw walker.
        let mut recovered_vars = Vec::new();
        let mut recovered_groups = Vec::new();
        let mut visited = HashSet::new();
        collect_raw_datasets(
            storage.as_ref(),
            sb_off,
            sb.offset_size,
            sb.length_size,
            sb.root_ohdr_addr,
            "/",
            &opts.scan,
            &mut visited,
            0,
            &mut recovered_vars,
            &mut recovered_groups,
        )?;
        if recovered_vars.is_empty() && recovered_groups.is_empty() {
            return Err(OpsError::UnrecoverableHeader(
                "no salvageable HDF5 datasets discovered".into(),
            ));
        }
        atomic_write_file(output, |writer| {
            let mut sb_builder = Nc4SinkBuilder::new(NcFormat::Nc4);
            sb_builder.groups = recovered_groups.clone();
            let mut dim_ids = BTreeMap::new();
            for (vidx, rv) in recovered_vars.iter().enumerate() {
                let mut ids = Vec::with_capacity(rv.dims.len());
                for (ax, &sz) in rv.dims.iter().enumerate() {
                    let dname = format!("var{vidx}_dim{ax}");
                    ids.push(
                        *dim_ids
                            .entry(dname.clone())
                            .or_insert_with(|| sb_builder.add_dim(&dname, sz, false)),
                    );
                }
                let (sink_dt, chunk_shape) = match &rv.layout {
                    RawSalvageLayout::Chunked { chunk_dims, .. } => (
                        rv.datatype.clone(),
                        Some(chunk_dims.iter().map(|&d| u64::from(d)).collect()),
                    ),
                    RawSalvageLayout::Contiguous { .. } | RawSalvageLayout::Compact(_) => {
                        (datatype_to_native_le(&rv.datatype), None)
                    }
                };
                sb_builder.add_var(SinkVar {
                    path: rv.name.clone(),
                    datatype: sink_dt,
                    dims: ids,
                    shape: rv.dims.clone(),
                    chunk_shape,
                    filters: rv.filters.clone(),
                    fill_value: Some(rv.fill_pat.clone()),
                    fill_time: None,
                    attributes: Vec::new(),
                });
            }
            let mut sink = sb_builder.create(writer)?;
            for (vidx, rv) in recovered_vars.iter().enumerate() {
                match &rv.layout {
                    RawSalvageLayout::Chunked { chunk_dims, chunks } => {
                        let cs: Vec<u64> = chunk_dims.iter().map(|&d| u64::from(d)).collect();
                        let chunk_bytes = checked_bytes_usize(&cs, rv.elem_sz)?;
                        let fill_buf = make_filled_buffer(chunk_bytes, &rv.fill_pat);
                        for c in chunks {
                            let byte_len = if c.size > 0 {
                                c.size
                            } else {
                                chunk_bytes as u64
                            };
                            let faddr = sb_off.saturating_add(c.address);
                            let blen = usize::try_from(byte_len).unwrap_or(0);
                            let intact = if faddr.saturating_add(byte_len) <= storage.len()
                                && byte_len <= opts.scan.max_chunk_bytes as u64
                            {
                                storage.read_range(faddr, blen).ok().filter(|buf| {
                                    verify_chunk_integrity(
                                        buf.as_ref(),
                                        &rv.filters,
                                        c.filter_mask,
                                        rv.elem_sz,
                                        &rv.name,
                                        &c.coords,
                                        faddr,
                                        &opts.scan,
                                        &registry,
                                    )
                                    .is_ok()
                                })
                            } else {
                                None
                            };
                            if let Some(buf) = intact {
                                sink.write_raw_chunk(vidx, &c.coords, c.filter_mask, buf.as_ref())?;
                                raw_copied = raw_copied.saturating_add(1);
                            } else {
                                sink.write_chunk(vidx, &c.coords, &fill_buf)?;
                                filled_slices.push(FilledSlice {
                                    variable: rv.name.clone(),
                                    chunk_coords: Some(c.coords.clone()),
                                    record_index: None,
                                    reason: "unreadable chunk replaced with fill value".into(),
                                });
                            }
                        }
                    }
                    RawSalvageLayout::Contiguous { address, size } => {
                        let logical_bytes = checked_bytes_usize(&rv.dims, rv.elem_sz)?;
                        if is_undef(*address, sb.offset_size) || *size == 0 {
                            let filled = make_filled_buffer(logical_bytes, &rv.fill_pat);
                            sink.write_contiguous_at(vidx, 0, &filled)?;
                            recoded = recoded.saturating_add(1);
                        } else {
                            let salvaged = salvage_contiguous_prefix(
                                logical_bytes,
                                *size,
                                sb_off.saturating_add(*address),
                                storage.len(),
                                rv.elem_sz,
                                &rv.fill_pat,
                                |prefix| {
                                    h5_datatype_to_native_le(&rv.datatype, prefix);
                                    Ok(())
                                },
                                |off, len| storage.read_range(off, len).ok().map(|b| b.to_vec()),
                            )?;
                            if salvaged.truncated {
                                filled_slices.push(FilledSlice {
                                    variable: rv.name.clone(),
                                    chunk_coords: None,
                                    record_index: None,
                                    reason:
                                        "truncated contiguous dataset tail filled with _FillValue"
                                            .into(),
                                });
                            } else {
                                recoded = recoded.saturating_add(1);
                            }
                            sink.write_contiguous_at(vidx, 0, &salvaged.bytes)?;
                        }
                    }
                    RawSalvageLayout::Compact(data) => {
                        let logical_bytes = checked_bytes_usize(&rv.dims, rv.elem_sz)?;
                        let salvaged = salvage_contiguous_prefix(
                            logical_bytes,
                            u64::try_from(data.len()).unwrap_or(u64::MAX),
                            0,
                            u64::try_from(data.len()).unwrap_or(u64::MAX),
                            rv.elem_sz,
                            &rv.fill_pat,
                            |prefix| {
                                h5_datatype_to_native_le(&rv.datatype, prefix);
                                Ok(())
                            },
                            |_off, len| data.get(..len).map(|s| s.to_vec()),
                        )?;
                        if salvaged.truncated {
                            filled_slices.push(FilledSlice {
                                variable: rv.name.clone(),
                                chunk_coords: None,
                                record_index: None,
                                reason: "truncated compact dataset tail filled with _FillValue"
                                    .into(),
                            });
                        } else {
                            recoded = recoded.saturating_add(1);
                        }
                        sink.write_contiguous_at(vidx, 0, &salvaged.bytes)?;
                    }
                }
            }
            let _ = sink.finish()?;
            Ok(())
        })?;
    }

    Ok(RecoveryReport {
        health,
        output_path: output.to_path_buf(),
        intact_chunks_copied_raw: raw_copied,
        intact_chunks_recoded: recoded,
        filled_chunks: filled_slices.len() as u64,
        recovered_records: 0,
        total_declared_records: 0,
        filled_slices,
    })
}

fn is_ops_resource_limit(err: &OpsError) -> bool {
    match err {
        OpsError::Reader(e) => e.is_resource_limit(),
        OpsError::Hdf5Reader(e) => e.is_resource_limit(),
        _ => false,
    }
}

fn recover_opt_allow_corrupt<T, E>(
    res: std::result::Result<T, E>,
    is_limit: fn(&E) -> bool,
) -> Result<Option<T>>
where
    E: Into<OpsError>,
{
    match res {
        Ok(val) => Ok(Some(val)),
        Err(err) if is_limit(&err) => Err(err.into()),
        Err(_) => Ok(None),
    }
}

struct SalvagedContiguous {
    bytes: Vec<u8>,
    truncated: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared contiguous-prefix salvage helper across HDF5 and Classic recovery paths"
)]
fn salvage_contiguous_prefix<F>(
    logical_bytes: usize,
    declared_size: u64,
    file_offset: u64,
    file_len: u64,
    elem_sz: usize,
    fill_pat: &[u8],
    swap_prefix: impl FnOnce(&mut [u8]) -> Result<()>,
    read_bytes: F,
) -> Result<SalvagedContiguous>
where
    F: FnOnce(u64, usize) -> Option<Vec<u8>>,
{
    if logical_bytes == 0 {
        return Ok(SalvagedContiguous {
            bytes: Vec::new(),
            truncated: false,
        });
    }
    let unit = elem_sz.max(1);
    let max_on_disk =
        usize::try_from(declared_size.min(logical_bytes as u64)).unwrap_or(logical_bytes);
    let avail_raw = file_len.saturating_sub(file_offset).min(max_on_disk as u64);
    let usable = usize::try_from(avail_raw)
        .unwrap_or(max_on_disk)
        .checked_div(unit)
        .map_or(0, |n| n.saturating_mul(unit));

    let mut out = make_filled_buffer(logical_bytes, fill_pat);
    if usable > 0 {
        if let Some(mut prefix) = read_bytes(file_offset, usable) {
            if prefix.len() == usable {
                swap_prefix(&mut prefix)?;
                out[..usable].copy_from_slice(&prefix);
                return Ok(SalvagedContiguous {
                    bytes: out,
                    truncated: usable < logical_bytes,
                });
            }
        }
    }
    Ok(SalvagedContiguous {
        bytes: out,
        truncated: true,
    })
}

fn native_h5_byte_order() -> ByteOrder {
    if cfg!(target_endian = "big") {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    }
}

fn datatype_to_native_le(dt: &Datatype) -> Datatype {
    let target = native_h5_byte_order();
    match dt {
        Datatype::FixedPoint { size, signed, .. } => Datatype::FixedPoint {
            size: *size,
            signed: *signed,
            byte_order: target,
        },
        Datatype::FloatingPoint { size, .. } => Datatype::FloatingPoint {
            size: *size,
            byte_order: target,
        },
        Datatype::Bitfield { size, .. } => Datatype::Bitfield {
            size: *size,
            byte_order: target,
        },
        Datatype::BFloat16 { .. } => Datatype::BFloat16 { byte_order: target },
        Datatype::Complex { component_size, .. } => Datatype::Complex {
            component_size: *component_size,
            byte_order: target,
        },
        Datatype::Enum { base, members } => Datatype::Enum {
            base: Box::new(datatype_to_native_le(base)),
            members: members.clone(),
        },
        Datatype::Array { base, dims } => Datatype::Array {
            base: Box::new(datatype_to_native_le(base)),
            dims: dims.clone(),
        },
        Datatype::Compound { size, fields } => Datatype::Compound {
            size: *size,
            fields: fields
                .iter()
                .map(|f| hdf5_core::CompoundField {
                    name: f.name.clone(),
                    byte_offset: f.byte_offset,
                    datatype: datatype_to_native_le(&f.datatype),
                })
                .collect(),
        },
        other => other.clone(),
    }
}

fn h5_datatype_byte_size(dt: &Datatype) -> Option<usize> {
    match dt {
        Datatype::FixedPoint { size, .. }
        | Datatype::FloatingPoint { size, .. }
        | Datatype::Bitfield { size, .. } => Some(usize::from(*size)),
        Datatype::Opaque { size, .. } | Datatype::Compound { size, .. } => Some(*size as usize),
        Datatype::BFloat16 { .. } => Some(2),
        Datatype::Complex { component_size, .. } => Some(usize::from(*component_size) * 2),
        Datatype::String {
            size: StringSize::Fixed(n),
            ..
        } => Some(*n as usize),
        Datatype::Enum { base, .. } => h5_datatype_byte_size(base),
        Datatype::Array { base, dims } => {
            dims.iter().try_fold(h5_datatype_byte_size(base)?, |a, &d| {
                a.checked_mul(usize::try_from(d).ok()?)
            })
        }
        _ => None,
    }
}

fn h5_datatype_to_native_le(dt: &Datatype, bytes: &mut [u8]) {
    let target = native_h5_byte_order();
    match dt {
        Datatype::FixedPoint {
            size, byte_order, ..
        }
        | Datatype::FloatingPoint { size, byte_order }
        | Datatype::Bitfield { size, byte_order } => {
            if *byte_order != target && *size > 1 {
                swap_endian_in_place(bytes, *size as usize);
            }
        }
        Datatype::BFloat16 { byte_order } => {
            if *byte_order != target {
                swap_endian_in_place(bytes, 2);
            }
        }
        Datatype::Complex {
            component_size,
            byte_order,
        } => {
            if *byte_order != target && *component_size > 1 {
                swap_endian_in_place(bytes, usize::from(*component_size));
            }
        }
        Datatype::Enum { base, .. } | Datatype::Array { base, .. } => {
            h5_datatype_to_native_le(base, bytes);
        }
        Datatype::Compound { size, fields } => {
            let elem_sz = *size as usize;
            if elem_sz == 0 {
                return;
            }
            for elem in bytes.chunks_exact_mut(elem_sz) {
                for field in fields {
                    let off = field.byte_offset as usize;
                    if let Some(fsz) = h5_datatype_byte_size(&field.datatype) {
                        if let Some(slice) =
                            off.checked_add(fsz).and_then(|end| elem.get_mut(off..end))
                        {
                            h5_datatype_to_native_le(&field.datatype, slice);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

enum RawSalvageLayout {
    Chunked {
        chunk_dims: Vec<u32>,
        chunks: Vec<ScannedChunk>,
    },
    Contiguous {
        address: u64,
        size: u64,
    },
    Compact(Vec<u8>),
}

struct RawSalvageDataset {
    name: String,
    dims: Vec<u64>,
    datatype: Datatype,
    elem_sz: usize,
    filters: Vec<FilterDescription>,
    fill_pat: Vec<u8>,
    layout: RawSalvageLayout,
}

fn push_chunk_entries(
    chunks: &mut Vec<ScannedChunk>,
    chunk_dims: &[u32],
    entries: Vec<chunk_index::ChunkEntry>,
) {
    for entry in entries {
        let coords = entry
            .offsets
            .iter()
            .zip(chunk_dims)
            .map(|(&o, &cs)| o / u64::from(cs.max(1)))
            .collect();
        chunks.push(ScannedChunk {
            coords,
            address: entry.address,
            size: entry.size,
            filter_mask: entry.filter_mask,
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared non-destructive chunk-index walker across B-tree v1 and v1.10+ indexes"
)]
fn collect_chunk_entries_for_layout(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    address: u64,
    dims: &[u64],
    chunk_dims: &[u32],
    chunk_indexing: Option<&ChunkIndexing>,
    elem_sz: usize,
    var_name: &str,
    opts: &ScanOptions,
    mut report: Option<&mut HealthReport>,
    walk_implicit: bool,
    chunks: &mut Vec<ScannedChunk>,
) {
    let mut scratch = HealthReport::default();
    match chunk_indexing {
        None => {
            let mut visited = HashSet::new();
            let target_report = report.as_deref_mut().unwrap_or(&mut scratch);
            walk_btree_v1_chunks(
                storage,
                sb_off,
                off_sz,
                len_sz,
                address,
                dims.len(),
                chunk_dims,
                var_name,
                opts,
                &mut visited,
                0,
                chunks,
                target_report,
            );
        }
        Some(ChunkIndexing::BTreeV2) => {
            let view = OffsetStorage {
                inner: storage,
                base: sb_off,
            };
            match BTreeV2Header::parse_at_storage(&view, address, off_sz, len_sz) {
                Ok(bthd) => {
                    let nd = u32::try_from(dims.len()).ok();
                    match btree_v2::collect_btree_v2_records_storage(
                        &view, &bthd, off_sz, len_sz, nd, chunk_dims, None,
                    ) {
                        Ok(records) => {
                            for rec in records {
                                match rec {
                                    BTreeV2Record::ChunkedNonFiltered {
                                        address: caddr,
                                        offsets,
                                    } => {
                                        let coords = offsets
                                            .iter()
                                            .zip(chunk_dims)
                                            .map(|(&o, &cs)| o / u64::from(cs.max(1)))
                                            .collect();
                                        chunks.push(ScannedChunk {
                                            coords,
                                            address: caddr,
                                            size: 0,
                                            filter_mask: 0,
                                        });
                                    }
                                    BTreeV2Record::ChunkedFiltered {
                                        address: caddr,
                                        chunk_size,
                                        filter_mask,
                                        offsets,
                                    } => {
                                        let coords = offsets
                                            .iter()
                                            .zip(chunk_dims)
                                            .map(|(&o, &cs)| o / u64::from(cs.max(1)))
                                            .collect();
                                        chunks.push(ScannedChunk {
                                            coords,
                                            address: caddr,
                                            size: chunk_size,
                                            filter_mask,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                        Err(err) => {
                            if let Some(rep) = report {
                                push_event(
                                    rep,
                                    opts,
                                    DamageEvent {
                                        variable: Some(var_name.to_string()),
                                        kind: DamageKind::IndexChecksumMismatch,
                                        offset: sb_off.saturating_add(address),
                                        length: 0,
                                        expected_checksum: None,
                                        actual_checksum: None,
                                        chunk_coords: None,
                                        record_index: None,
                                        message: format!("B-tree v2 chunk walk failed: {err}"),
                                    },
                                );
                            }
                        }
                    }
                }
                Err(err) => {
                    if let Some(rep) = report {
                        push_event(
                            rep,
                            opts,
                            DamageEvent {
                                variable: Some(var_name.to_string()),
                                kind: DamageKind::IndexChecksumMismatch,
                                offset: sb_off.saturating_add(address),
                                length: 0,
                                expected_checksum: None,
                                actual_checksum: None,
                                chunk_coords: None,
                                record_index: None,
                                message: format!("B-tree v2 header invalid: {err}"),
                            },
                        );
                    }
                }
            }
        }
        Some(ChunkIndexing::FixedArray { .. }) | Some(ChunkIndexing::ExtensibleArray { .. }) => {
            let view = OffsetStorage {
                inner: storage,
                base: sb_off,
            };
            let (label, res) = if matches!(chunk_indexing, Some(ChunkIndexing::FixedArray { .. })) {
                (
                    "Fixed Array",
                    collect_fixed_array_chunk_entries_storage(
                        &view, address, off_sz, len_sz, dims, None, chunk_dims, None,
                    ),
                )
            } else {
                (
                    "Extensible Array",
                    collect_extensible_array_chunk_entries_storage(
                        &view, address, off_sz, len_sz, dims, None, chunk_dims, None,
                    ),
                )
            };
            match res {
                Ok(entries) => push_chunk_entries(chunks, chunk_dims, entries),
                Err(err) => {
                    if let Some(rep) = report {
                        push_event(
                            rep,
                            opts,
                            DamageEvent {
                                variable: Some(var_name.to_string()),
                                kind: DamageKind::IndexChecksumMismatch,
                                offset: sb_off.saturating_add(address),
                                length: 0,
                                expected_checksum: None,
                                actual_checksum: None,
                                chunk_coords: None,
                                record_index: None,
                                message: format!("{label} index audit failed: {err}"),
                            },
                        );
                    }
                }
            }
        }
        Some(ChunkIndexing::SingleChunk {
            filtered_size,
            filters: filter_mask,
        }) => {
            if !is_undef(address, off_sz) {
                let raw_bytes = if *filtered_size > 0 {
                    *filtered_size
                } else {
                    chunk_dims
                        .iter()
                        .fold(elem_sz as u64, |acc, &d| acc.saturating_mul(u64::from(d)))
                };
                chunks.push(ScannedChunk {
                    coords: vec![0; dims.len()],
                    address,
                    size: raw_bytes,
                    filter_mask: *filter_mask,
                });
            }
        }
        Some(ChunkIndexing::Implicit) => {
            if walk_implicit && !is_undef(address, off_sz) {
                let view_len = storage.len().saturating_sub(sb_off);
                if let Ok(entries) = chunk_index::collect_implicit_chunk_entries(
                    address, dims, chunk_dims, elem_sz, None, view_len,
                ) {
                    push_chunk_entries(chunks, chunk_dims, entries);
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fallback raw HDF5 dataset collector used when strict open fails"
)]
fn collect_raw_datasets(
    storage: &dyn Storage,
    sb_off: u64,
    off_sz: u8,
    len_sz: u8,
    addr: u64,
    path: &str,
    opts: &ScanOptions,
    visited: &mut HashSet<u64>,
    depth: usize,
    out: &mut Vec<RawSalvageDataset>,
    out_groups: &mut Vec<String>,
) -> Result<()> {
    if depth > opts.security_limits.max_group_depth {
        return Err(hdf5_reader::error::Error::ResourceLimit(format!(
            "HDF5 group nesting depth {depth} exceeds security limit {}",
            opts.security_limits.max_group_depth
        ))
        .into());
    }
    if depth > opts.max_tree_depth || is_undef(addr, off_sz) || visited.contains(&addr) {
        return Ok(());
    }
    if visited.len() >= opts.security_limits.max_visited_objects {
        return Err(hdf5_reader::error::Error::ResourceLimit(format!(
            "HDF5 visited objects exceed security limit {}",
            opts.security_limits.max_visited_objects
        ))
        .into());
    }
    visited.insert(addr);
    let mut scratch = HealthReport::default();
    let Some(parsed) = parse_ohdr_non_destructive(
        storage,
        sb_off,
        off_sz,
        len_sz,
        addr,
        path,
        opts,
        &mut scratch,
    ) else {
        return Ok(());
    };
    let mut ds = None;
    let mut dt = None;
    let mut dl = None;
    let mut filters = Vec::new();
    let mut class_attr = None;
    let mut name_attr = None;
    let mut links = Vec::new();
    for msg in &parsed.messages {
        match msg {
            HdfMessage::Dataspace(x) => ds = Some(x),
            HdfMessage::Datatype(x) => dt = Some(x),
            HdfMessage::DataLayout(x) => dl = Some(&x.layout),
            HdfMessage::FilterPipeline(x) => filters = x.filters.clone(),
            HdfMessage::Link(l) => {
                if let LinkTarget::Hard { address } = l.target {
                    links.push((l.name.clone(), address));
                }
            }
            HdfMessage::SymbolTable(st) => {
                collect_symtab_children(storage, sb_off, off_sz, len_sz, st, opts, &mut links);
            }
            HdfMessage::Attribute(attr) => {
                if attr.name == "CLASS" {
                    class_attr = std::str::from_utf8(&attr.raw_data)
                        .ok()
                        .map(|s| s.trim_end_matches('\0').to_string());
                } else if attr.name == "NAME" {
                    name_attr = std::str::from_utf8(&attr.raw_data)
                        .ok()
                        .map(|s| s.trim_end_matches('\0').to_string());
                }
            }
            _ => {}
        }
    }
    if let (Some(ds), Some(dt), Some(dl)) = (ds, dt, dl) {
        if !is_hidden_dim_scale_attr(class_attr.as_deref(), name_attr.as_deref()) {
            let elem_sz = usize::try_from(dt.size).unwrap_or(1).max(1);
            let fill_pat = match dt.datatype {
                Datatype::FloatingPoint { size: 4, .. } => f32::NAN.to_le_bytes().to_vec(),
                Datatype::FloatingPoint { size: 8, .. } => f64::NAN.to_le_bytes().to_vec(),
                _ => vec![0u8; elem_sz],
            };
            let layout = match dl {
                DataLayout::Chunked {
                    address,
                    dims: chunk_dims,
                    chunk_indexing,
                    ..
                } => {
                    let mut chunks = Vec::new();
                    collect_chunk_entries_for_layout(
                        storage,
                        sb_off,
                        off_sz,
                        len_sz,
                        *address,
                        &ds.dims,
                        chunk_dims,
                        chunk_indexing.as_ref(),
                        elem_sz,
                        path,
                        opts,
                        None,
                        true,
                        &mut chunks,
                    );
                    Some(RawSalvageLayout::Chunked {
                        chunk_dims: chunk_dims.clone(),
                        chunks,
                    })
                }
                DataLayout::Contiguous { address, size } => Some(RawSalvageLayout::Contiguous {
                    address: *address,
                    size: *size,
                }),
                DataLayout::Compact { data } => Some(RawSalvageLayout::Compact(data.clone())),
                DataLayout::Virtual { .. } => None,
            };
            if let Some(layout) = layout {
                out.push(RawSalvageDataset {
                    name: normalize_rel_path(path),
                    dims: ds.dims.clone(),
                    datatype: dt.datatype.clone(),
                    elem_sz,
                    filters,
                    fill_pat,
                    layout,
                });
            }
        }
        return Ok(());
    }
    if path != "/" {
        if out_groups.len() >= opts.security_limits.max_groups {
            return Err(hdf5_reader::error::Error::ResourceLimit(format!(
                "HDF5 group count exceeds security limit {}",
                opts.security_limits.max_groups
            ))
            .into());
        }
        out_groups.push(normalize_rel_path(path));
    }
    for (name, caddr) in links {
        let cp = if path == "/" {
            format!("/{name}")
        } else {
            format!("{}/{name}", path.trim_end_matches('/'))
        };
        collect_raw_datasets(
            storage,
            sb_off,
            off_sz,
            len_sz,
            caddr,
            &cp,
            opts,
            visited,
            depth + 1,
            out,
            out_groups,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use netcdf_writer::{NcFileBuilder, NcWriteFormat};
    use tempfile::TempDir;

    #[test]
    fn recover_hdf5_falls_back_per_chunk_when_unflagged_chunk_is_truncated() {
        let dir = TempDir::new().unwrap();
        let src_path = dir.path().join("clean.nc");
        let dmg_path = dir.path().join("dmg.nc");
        let rec_path = dir.path().join("rec.nc");

        let fill_val = -999.0_f32;
        let values: Vec<f32> = (0..48).map(|i| (i + 1) as f32).collect();
        let mut b = NcFileBuilder::new();
        let x = b.add_unlimited_dimension("x").unwrap();
        let v = b.add_variable::<f32>("signal", &[x]).unwrap();
        b.set_variable_chunking(v, &[8]).unwrap();
        b.set_variable_deflate(v, Some(1), false).unwrap();
        b.set_variable_fill_value(v, fill_val).unwrap();
        b.write_variable(v, &values).unwrap();
        b.write(
            fs::File::create(&src_path).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();

        let h5 = Hdf5File::open(&src_path).unwrap();
        let manifest = h5.dataset("/signal").unwrap().chunk_manifest().unwrap();
        assert_eq!(manifest.chunks.len(), 6);
        let target = manifest.chunks[2].clone();
        drop(h5);

        // Point chunk 2's B-tree v1 address past EOF while keeping the index
        // and all 5 sibling chunks completely intact.
        let mut bytes = fs::read(&src_path).unwrap();
        let needle = target.offset.to_le_bytes();
        let pos = bytes
            .windows(8)
            .rposition(|w| w == needle)
            .expect("chunk address in B-tree v1 node");
        let past_eof = (bytes.len() as u64) + 4096;
        bytes[pos..pos + 8].copy_from_slice(&past_eof.to_le_bytes());
        fs::write(&dmg_path, &bytes).unwrap();

        // Empty HealthReport ensures no chunk is pre-flagged in `damaged_by_var`,
        // forcing all 6 chunks into one manifest batch read that hits UnexpectedEof
        // and exercises the per-chunk fallback.
        let report = recover_hdf5(
            &dmg_path,
            &rec_path,
            HealthReport::default(),
            &RecoveryOptions::default(),
        )
        .unwrap();
        assert_eq!(report.intact_chunks_copied_raw, 5);
        assert_eq!(report.filled_chunks, 1);

        let rec_nc = netcdf_reader::NcFile::open(&rec_path).unwrap();
        let got = rec_nc.read_variable::<f32>("signal").unwrap();
        let got_slice = got.as_slice().unwrap();
        for cid in 0..6 {
            let s = cid * 8;
            if cid == 2 {
                assert_eq!(&got_slice[s..s + 8], &[fill_val; 8]);
            } else {
                assert_eq!(&got_slice[s..s + 8], &values[s..s + 8]);
            }
        }
    }

    #[test]
    fn collect_raw_datasets_walks_all_chunk_indexing_variants_and_recovers_v4_btree_v2() {
        use hdf5_writer::{
            ChunkIndexFormat, DatasetBuilder, Hdf5Builder, Hdf5Writer, WriteOptions,
        };
        use std::io::Cursor;

        let dir = TempDir::new().unwrap();
        let formats = [
            (ChunkIndexFormat::V3BTree, vec![16u64], 4usize),
            (ChunkIndexFormat::V4SingleChunk, vec![4u64], 1usize),
            (ChunkIndexFormat::V4Implicit, vec![16u64], 4usize),
            (ChunkIndexFormat::V4FixedArray, vec![16u64], 4usize),
            (ChunkIndexFormat::V4ExtensibleArray, vec![16u64], 4usize),
            (ChunkIndexFormat::V4BTreeV2, vec![16u64], 4usize),
        ];

        for (idx_fmt, shape, expected_chunks) in formats {
            let total = shape[0] as usize;
            let payload: Vec<f32> = (0..total).map(|i| (i + 1) as f32).collect();
            let ds = DatasetBuilder::typed_data("arr", shape.clone(), &payload)
                .unwrap()
                .chunked(vec![4])
                .chunk_index_format(idx_fmt);
            let plan = Hdf5Builder::new().dataset(ds).into_plan().unwrap();
            let bytes = Hdf5Writer::new(
                Cursor::new(Vec::new()),
                WriteOptions::default().with_chunk_index_format(idx_fmt),
            )
            .finish(plan)
            .unwrap()
            .into_inner();

            let storage = BytesStorage::new(bytes.clone());
            let opts = ScanOptions::default();
            let mut scratch = HealthReport::default();
            let sb = parse_sb_non_destructive(&storage, 0, &opts, &mut scratch).unwrap();
            let mut visited = HashSet::new();
            let mut raw_vars = Vec::new();
            let mut raw_groups = Vec::new();
            collect_raw_datasets(
                &storage,
                0,
                sb.offset_size,
                sb.length_size,
                sb.root_ohdr_addr,
                "/",
                &opts,
                &mut visited,
                0,
                &mut raw_vars,
                &mut raw_groups,
            )
            .unwrap();
            assert_eq!(raw_vars.len(), 1, "{idx_fmt:?}: expected 1 raw dataset");
            let RawSalvageLayout::Chunked { chunks, .. } = &raw_vars[0].layout else {
                panic!("{idx_fmt:?}: expected Chunked raw layout");
            };
            assert_eq!(
                chunks.len(),
                expected_chunks,
                "{idx_fmt:?}: expected {expected_chunks} chunks, got {}",
                chunks.len()
            );

            // Force strict Hdf5File::open failure via v2/v3 superblock checksum flip so
            // recover_hdf5 executes the collect_raw_datasets fallback end-to-end.
            if matches!(idx_fmt, ChunkIndexFormat::V4BTreeV2) {
                let mut dmg = bytes;
                dmg[44] ^= 0xff;
                let dmg_path = dir.path().join("v4_btree_v2_dmg.nc");
                let rec_path = dir.path().join("v4_btree_v2_rec.nc");
                fs::write(&dmg_path, &dmg).unwrap();

                let rep = recover_hdf5(
                    &dmg_path,
                    &rec_path,
                    HealthReport::default(),
                    &RecoveryOptions::default(),
                )
                .unwrap();
                assert_eq!(
                    rep.intact_chunks_copied_raw,
                    u64::try_from(expected_chunks).unwrap()
                );

                let rec_nc = netcdf_reader::NcFile::open(&rec_path).unwrap();
                assert_eq!(
                    rec_nc
                        .read_variable::<f32>("arr")
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    payload.as_slice()
                );
            }
        }
    }
}
