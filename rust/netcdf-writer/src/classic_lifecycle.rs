//! Classic (CDF-1/2/5) file lifecycle editor supporting `redef`/`enddef`
//! header slack updates, in-place rename and attribute deletion, record append
//! updating only `numrecs`, `sync`/`flush`, and diskless/persist mode.

use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use io_guard::{
    acquire_advisory_lock, display_clean_path, file_id_from_file, global_registry,
    open_options_for_path, open_writer_for_append, replace_file_with_retry, AccessMode,
    AtomicReplacePolicy, FileAccessLease, FileId, FileLockingMode, GuardError, WriterGuards,
};
use netcdf_core::{
    NcAttrValue, NcAttribute, NcFormat, NcType, NC_BYTE, NC_CHAR, NC_DOUBLE, NC_FLOAT, NC_INT,
    NC_INT64, NC_SHORT, NC_UBYTE, NC_UINT, NC_UINT64, NC_USHORT,
};

use crate::{
    checked_add, checked_mul_u64, checked_mul_usize, checked_shape_elements,
    default_classic_fill_bytes, encode_attr_value, encode_classic_var_entry_raw, pad4_u64,
    require_cdf1_offset, require_u32, require_usize, row_major_strides, write_classic_raw_attr,
    write_count, write_raw_name, write_zero_padding, Error, LayoutHints, NcFileBuilder,
    NcWriteOptions, RawAttrBytesEntry, Result, ABSENT, NC_ATTRIBUTE, NC_DIMENSION, NC_VARIABLE,
};

/// Default chunk size (4 MiB) used when a Classic metadata rewrite must stream
/// raw data bytes to a replacement file.
pub const DEFAULT_CLASSIC_COPY_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Streaming (indeterminate) record count sentinels in the Classic binary header.
const STREAMING_NUMRECS_32: u32 = u32::MAX;
const STREAMING_NUMRECS_64: u64 = u64::MAX;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Parameters mirroring `nc__enddef(h_minfree, v_align, v_minfree, r_align)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassicEnddefParams {
    /// Minimum free bytes reserved immediately after the header (`h_minfree`).
    pub h_minfree: u64,
    /// Fixed-variable `begin` offset alignment (`v_align`; ignored if `<= 4`).
    pub v_align: u64,
    /// Minimum free bytes reserved between fixed variables and records (`v_minfree`).
    pub v_minfree: u64,
    /// Record-section start alignment (`r_align`; ignored if `<= 4`).
    pub r_align: u64,
}

impl ClassicEnddefParams {
    /// Equivalent to `nc_enddef()` (zero extra padding, reuse existing slack).
    pub const fn minimal() -> Self {
        Self {
            h_minfree: 0,
            v_align: 0,
            v_minfree: 0,
            r_align: 0,
        }
    }

    pub fn to_layout_hints(self) -> LayoutHints {
        LayoutHints::default()
            .header_min_free(self.h_minfree)
            .nc_var_align_size(self.v_align)
            .var_min_free(self.v_minfree)
            .nc_record_align_size(self.r_align)
    }
}

/// Configuration knobs for [`ClassicFileEditor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicEditorConfig {
    /// Buffer size (in bytes) for streaming data during fallback rewrites.
    pub copy_buffer_bytes: usize,
    /// Flush and `sync_all` after every committed metadata or record mutation.
    pub sync_on_commit: bool,
}

impl Default for ClassicEditorConfig {
    fn default() -> Self {
        Self {
            copy_buffer_bytes: DEFAULT_CLASSIC_COPY_BUFFER_BYTES,
            sync_on_commit: false,
        }
    }
}

impl ClassicEditorConfig {
    fn validate(self) -> Result<()> {
        if self.copy_buffer_bytes == 0 {
            return Err(Error::InvalidDefinition(
                "copy_buffer_bytes must be greater than 0".into(),
            ));
        }
        Ok(())
    }
}

/// Parsed metadata for one variable in a Classic CDF-1/2/5 file.
#[derive(Debug, Clone)]
pub struct ClassicVarEntry {
    pub name: String,
    pub dim_ids: Vec<usize>,
    pub attributes: Vec<NcAttribute>,
    pub dtype: NcType,
    pub vsize: u64,
    pub begin: u64,
    pub is_record: bool,
    pub record_slab_len: u64,
    pub layout_vsize: u64,
    pub fixed_data_len: u64,
    raw_name: Vec<u8>,
    name_offset: u64,
    name_padded_len: usize,
}

/// Record slice payload supplied to [`ClassicFileEditor::append_records`].
pub struct ClassicRecordSlice<'a> {
    pub var_name: &'a str,
    pub dtype: NcType,
    pub big_endian_bytes: &'a [u8],
}

impl<'a> ClassicRecordSlice<'a> {
    /// Wrap pre-encoded big-endian Classic wire bytes for one record variable.
    pub fn from_be_bytes(var_name: &'a str, dtype: NcType, big_endian_bytes: &'a [u8]) -> Self {
        Self {
            var_name,
            dtype,
            big_endian_bytes,
        }
    }
}

/// Statistics summarizing the last committed header or rewrite operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicEditOutcome {
    /// True when the edit updated only header/slack bytes (zero data bytes moved).
    pub in_place: bool,
    /// True when only a fixed-width name field was patched in place.
    pub name_only_patch: bool,
    /// Bytes written by the operation.
    pub bytes_written: u64,
    /// Remaining slack bytes between header end and `data_start`.
    pub header_slack_bytes: u64,
}

#[derive(Debug, Clone)]
struct DimEntry {
    name: String,
    raw_name: Vec<u8>,
    size: u64,
    is_unlimited: bool,
    name_offset: u64,
    name_padded_len: usize,
}

#[derive(Debug, Clone)]
struct AttrEntry {
    attr: NcAttribute,
    raw_name: Vec<u8>,
    raw_char_bytes: Option<Vec<u8>>,
    name_offset: u64,
    name_padded_len: usize,
}

#[derive(Debug, Clone)]
struct ParsedClassicHeader {
    format: NcFormat,
    numrecs: u64,
    dims: Vec<DimEntry>,
    global_attrs: Vec<AttrEntry>,
    vars: Vec<ClassicVarEntry>,
    var_attr_spans: Vec<Vec<(u64, usize)>>,
    var_attr_raw: Vec<Vec<RawAttrBytesEntry>>,
    header_len: u64,
    data_start: u64,
    record_start: Option<u64>,
    record_size: u64,
}

enum ClassicReopen {
    /// Reopen the replaced target file, attaching the pre-acquired inode lease
    /// and re-acquiring any advisory lock on the reopened descriptor.
    AttachReplaced {
        lease: FileAccessLease,
        locking_mode: FileLockingMode,
    },
    /// Reopen and acquire fresh writer guards (restore after a failed replace,
    /// or path-fallback filesystems without device/inode identities).
    AcquireFresh(FileLockingMode),
    /// Reopen without writer guards.
    Unguarded,
}

type ClassicReopenFn<F> = fn(&Path, ClassicReopen) -> Result<(F, Option<WriterGuards>)>;

fn open_read_write_shared(path: &Path) -> Result<File> {
    let (normalized, mut opts) = open_options_for_path(path);
    opts.read(true)
        .write(true)
        .open(normalized)
        .map_err(Error::from)
}

fn reopen_classic_file(path: &Path, mode: ClassicReopen) -> Result<(File, Option<WriterGuards>)> {
    match mode {
        ClassicReopen::AttachReplaced {
            lease,
            locking_mode,
        } => {
            let file = open_read_write_shared(path)?;
            let reopened_id = file_id_from_file(&file, Some(path))?;
            if reopened_id != *lease.file_id() {
                return Err(GuardError::FileModifiedExternally {
                    path: display_clean_path(path),
                    reason: "replacement file identity changed before reopen".into(),
                }
                .into());
            }
            let lock_guard = if locking_mode != FileLockingMode::None {
                let cloned = Arc::new(file.try_clone()?);
                acquire_advisory_lock(cloned, locking_mode, true)?
            } else {
                None
            };
            Ok((
                file,
                Some(WriterGuards {
                    locking_mode,
                    _access_lease: lease,
                    _lock_guard: lock_guard,
                }),
            ))
        }
        ClassicReopen::AcquireFresh(locking_mode) => {
            let (file, guards) = open_writer_for_append(path, Some(locking_mode))?;
            Ok((file, Some(guards)))
        }
        ClassicReopen::Unguarded => Ok((open_read_write_shared(path)?, None)),
    }
}

/// Lifecycle editor over an existing Classic (CDF-1/2/5) file or in-memory
/// diskless buffer.
pub struct ClassicFileEditor<F: Read + Write + Seek> {
    sink: Option<F>,
    file_path: Option<PathBuf>,
    persist_path: Option<PathBuf>,
    guards: Option<WriterGuards>,
    config: ClassicEditorConfig,
    header: ParsedClassicHeader,
    define_mode: bool,
    dirty_header: bool,
    file_len: u64,
    sync_fn: Option<fn(&mut F) -> std::io::Result<()>>,
    reopen_fn: Option<ClassicReopenFn<F>>,
    truncate_fn: Option<fn(&mut F, u64) -> std::io::Result<()>>,
    persist_fn: Option<fn(&F, &Path) -> Result<()>>,
}

impl ClassicFileEditor<File> {
    /// Open an existing Classic CDF-1/2/5 file for read-write lifecycle edits.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path_with_config(path, ClassicEditorConfig::default())
    }

    /// Open an existing Classic file with custom editor configuration.
    pub fn open_path_with_config(
        path: impl AsRef<Path>,
        config: ClassicEditorConfig,
    ) -> Result<Self> {
        config.validate()?;
        let path_buf = path.as_ref().to_path_buf();
        let (file, guards) = io_guard::open_writer_for_append(&path_buf, None)?;
        Self::from_file(file, Some(path_buf), Some(guards), config)
    }

    /// Open an existing Classic file with explicit advisory file locking.
    pub fn open_path_with_locking(
        path: impl AsRef<Path>,
        locking: FileLockingMode,
        config: ClassicEditorConfig,
    ) -> Result<Self> {
        config.validate()?;
        let path_buf = path.as_ref().to_path_buf();
        let (file, guards) = io_guard::open_writer_for_append(&path_buf, Some(locking))?;
        Self::from_file(file, Some(path_buf), Some(guards), config)
    }

    /// Adopt an already-opened read-write Classic [`File`].
    pub fn open_file(file: File, config: ClassicEditorConfig) -> Result<Self> {
        config.validate()?;
        Self::from_file(file, None, None, config)
    }

    fn from_file(
        file: File,
        file_path: Option<PathBuf>,
        guards: Option<WriterGuards>,
        config: ClassicEditorConfig,
    ) -> Result<Self> {
        let mut editor = Self::open_with_config(file, config)?;
        editor.file_path = file_path;
        editor.guards = guards;
        editor.sync_fn = Some(|f| f.sync_all());
        editor.truncate_fn = Some(|f, len| f.set_len(len));
        editor.reopen_fn = Some(reopen_classic_file);
        Ok(editor)
    }

    /// Atomically flush and close, returning the underlying [`File`].
    pub fn finish(mut self) -> Result<File> {
        if self.dirty_header {
            self.enddef(ClassicEnddefParams::minimal())?;
        }
        self.sync()?;
        self.sink
            .take()
            .ok_or_else(|| Error::InvalidDefinition("classic editor handle already closed".into()))
    }
}

impl ClassicFileEditor<Cursor<Vec<u8>>> {
    /// Build a pure in-memory (`NC_DISKLESS`) Classic dataset with no disk I/O.
    pub fn create_diskless(
        builder: &NcFileBuilder,
        options: NcWriteOptions,
        config: ClassicEditorConfig,
    ) -> Result<Self> {
        config.validate()?;
        let (_fmt, bytes) = builder.to_vec(options)?;
        Self::open_bytes(bytes, config)
    }

    /// Build an in-memory (`NC_DISKLESS | NC_PERSIST`) Classic dataset that
    /// atomically persists to `path` on [`sync`](Self::sync) /
    /// [`finish_diskless`](Self::finish_diskless).
    pub fn create_diskless_persist(
        path: impl AsRef<Path>,
        builder: &NcFileBuilder,
        options: NcWriteOptions,
        config: ClassicEditorConfig,
    ) -> Result<Self> {
        let mut editor = Self::create_diskless(builder, options, config)?;
        editor.persist_path = Some(path.as_ref().to_path_buf());
        editor.persist_fn = Some(|c, p| atomic_write_bytes(p, c.get_ref().as_slice()));
        Ok(editor)
    }

    /// Open existing Classic bytes in memory (`NC_DISKLESS`).
    pub fn open_bytes(bytes: Vec<u8>, config: ClassicEditorConfig) -> Result<Self> {
        config.validate()?;
        let mut editor = Self::open_with_config(Cursor::new(bytes), config)?;
        editor.truncate_fn = Some(|c, len| {
            let new_len = usize::try_from(len).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "size overflow")
            })?;
            c.get_mut().truncate(new_len);
            Ok(())
        });
        Ok(editor)
    }

    /// Borrow the in-memory Classic file image.
    pub fn as_bytes(&self) -> &[u8] {
        self.sink.as_ref().map_or(&[], |c| c.get_ref().as_slice())
    }

    /// Atomically persist the in-memory buffer to `path` (temp file +
    /// write-handle `sync_all` + retry-safe rename).
    pub fn persist_to(&self, path: impl AsRef<Path>) -> Result<()> {
        atomic_write_bytes(path.as_ref(), self.as_bytes())
    }

    /// Flush pending metadata edits, persist if a persist path was configured,
    /// and return the final in-memory bytes.
    pub fn finish_diskless(mut self) -> Result<Vec<u8>> {
        if self.dirty_header {
            self.enddef(ClassicEnddefParams::minimal())?;
        }
        if let Some(ref target) = self.persist_path {
            atomic_write_bytes(target, self.as_bytes())?;
        }
        Ok(self.sink.take().map_or_else(Vec::new, Cursor::into_inner))
    }
}

impl<F: Read + Write + Seek> ClassicFileEditor<F> {
    /// Open any seekable read-write Classic CDF-1/2/5 stream without reading data bytes.
    pub fn open(sink: F) -> Result<Self> {
        Self::open_with_config(sink, ClassicEditorConfig::default())
    }

    /// Open any seekable read-write Classic stream with explicit configuration.
    pub fn open_with_config(mut sink: F, config: ClassicEditorConfig) -> Result<Self> {
        config.validate()?;
        let file_len = sink.seek(SeekFrom::End(0))?;
        let header = parse_classic_header_from_stream(&mut sink, file_len)?;
        Ok(Self {
            sink: Some(sink),
            file_path: None,
            persist_path: None,
            guards: None,
            config,
            header,
            define_mode: false,
            dirty_header: false,
            file_len,
            sync_fn: None,
            reopen_fn: None,
            truncate_fn: None,
            persist_fn: None,
        })
    }

    fn sink_mut(&mut self) -> Result<&mut F> {
        self.sink
            .as_mut()
            .ok_or_else(|| Error::InvalidDefinition("classic editor handle is closed".into()))
    }

    pub fn format(&self) -> NcFormat {
        self.header.format
    }

    pub fn header_len(&self) -> u64 {
        self.header.header_len
    }

    pub fn data_start(&self) -> u64 {
        self.header.data_start
    }

    pub fn header_slack(&self) -> u64 {
        self.header
            .data_start
            .saturating_sub(self.header.header_len)
    }

    pub fn num_records(&self) -> u64 {
        self.header.numrecs
    }

    pub fn record_size(&self) -> u64 {
        self.header.record_size
    }

    pub fn in_define_mode(&self) -> bool {
        self.define_mode
    }

    pub fn dimension_names(&self) -> Vec<&str> {
        self.header.dims.iter().map(|d| d.name.as_str()).collect()
    }

    /// Return `(name, current_size, is_unlimited)` for every dimension.
    pub fn dimensions(&self) -> Vec<(&str, u64, bool)> {
        let numrecs = self.header.numrecs;
        self.header
            .dims
            .iter()
            .map(|d| {
                (
                    d.name.as_str(),
                    if d.is_unlimited { numrecs } else { d.size },
                    d.is_unlimited,
                )
            })
            .collect()
    }

    pub fn global_attributes(&self) -> Vec<&NcAttribute> {
        self.header.global_attrs.iter().map(|a| &a.attr).collect()
    }

    pub fn variables(&self) -> &[ClassicVarEntry] {
        &self.header.vars
    }

    pub fn variable(&self, name: &str) -> Option<&ClassicVarEntry> {
        self.header.vars.iter().find(|v| v.name == name)
    }

    /// Enter define mode (`nc_redef`), deferring header flush until `enddef`.
    pub fn redef(&mut self) -> Result<()> {
        if self.define_mode {
            return Ok(());
        }
        self.define_mode = true;
        Ok(())
    }

    /// Leave define mode (`nc__enddef`), writing header updates inside existing
    /// slack when possible or safely rewriting data bytes when expansion is needed.
    pub fn enddef(&mut self, params: ClassicEnddefParams) -> Result<ClassicEditOutcome> {
        self.define_mode = false;
        let outcome = self.commit_header(params)?;
        self.dirty_header = false;
        if self.config.sync_on_commit {
            self.sync()?;
        }
        Ok(outcome)
    }

    /// Add or replace a global attribute (`var_name = None`) or variable
    /// attribute (`var_name = Some(name)`).
    pub fn set_attribute(
        &mut self,
        var_name: Option<&str>,
        attr: NcAttribute,
    ) -> Result<ClassicEditOutcome> {
        validate_classic_name(&attr.name, "attribute")?;
        let _ = encode_attr_value(&attr.value)?;
        if matches!(self.header.format, NcFormat::Classic | NcFormat::Offset64)
            && matches!(
                attr.value,
                NcAttrValue::UBytes(_)
                    | NcAttrValue::UShorts(_)
                    | NcAttrValue::UInts(_)
                    | NcAttrValue::Int64s(_)
                    | NcAttrValue::UInt64s(_)
            )
        {
            return Err(Error::RequiresNetcdf4 {
                reason: "CDF-5 extended attribute types are not valid in CDF-1/2".into(),
            });
        }
        let prev_header = self.header.clone();
        match var_name {
            None => {
                if let Some(slot) = self
                    .header
                    .global_attrs
                    .iter_mut()
                    .find(|a| a.attr.name == attr.name)
                {
                    slot.raw_name = attr.name.as_bytes().to_vec();
                    slot.raw_char_bytes = None;
                    slot.attr = attr;
                } else {
                    let raw_name = attr.name.as_bytes().to_vec();
                    self.header.global_attrs.push(AttrEntry {
                        attr,
                        raw_name,
                        raw_char_bytes: None,
                        name_offset: 0,
                        name_padded_len: 0,
                    });
                }
            }
            Some(vname) => {
                let vidx = self.find_var_index(vname)?;
                let raw_name = attr.name.as_bytes().to_vec();
                let attrs = &mut self.header.vars[vidx].attributes;
                if let Some((apos, slot)) = attrs
                    .iter_mut()
                    .enumerate()
                    .find(|(_, a)| a.name == attr.name)
                {
                    *slot = attr;
                    self.header.var_attr_raw[vidx][apos] = (raw_name, None);
                } else {
                    attrs.push(attr);
                    self.header.var_attr_spans[vidx].push((0, 0));
                    self.header.var_attr_raw[vidx].push((raw_name, None));
                }
            }
        }
        match self.finish_metadata_edit() {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.header = prev_header;
                Err(err)
            }
        }
    }

    /// Delete a global or variable attribute (`nc_del_att` / `delncattr`).
    /// Returns `true` if removed.
    pub fn delete_attribute(
        &mut self,
        var_name: Option<&str>,
        attr_name: &str,
    ) -> Result<(bool, Option<ClassicEditOutcome>)> {
        let prev_header = self.header.clone();
        let removed = match var_name {
            None => {
                let Some(pos) = self
                    .header
                    .global_attrs
                    .iter()
                    .position(|a| a.attr.name == attr_name)
                else {
                    return Ok((false, None));
                };
                self.header.global_attrs.remove(pos);
                true
            }
            Some(vname) => {
                let vidx = self.find_var_index(vname)?;
                let Some(pos) = self.header.vars[vidx]
                    .attributes
                    .iter()
                    .position(|a| a.name == attr_name)
                else {
                    return Ok((false, None));
                };
                self.header.vars[vidx].attributes.remove(pos);
                if pos < self.header.var_attr_spans[vidx].len() {
                    self.header.var_attr_spans[vidx].remove(pos);
                }
                if pos < self.header.var_attr_raw[vidx].len() {
                    self.header.var_attr_raw[vidx].remove(pos);
                }
                true
            }
        };
        if !removed {
            return Ok((false, None));
        }
        match self.finish_metadata_edit() {
            Ok(outcome) => Ok((true, Some(outcome))),
            Err(err) => {
                self.header = prev_header;
                Err(err)
            }
        }
    }

    /// Rename a dimension (`nc_rename_dim`). Patches only the name bytes when
    /// padded length is unchanged; otherwise updates inside slack or rewrites.
    pub fn rename_dimension(
        &mut self,
        old_name: &str,
        new_name: &str,
    ) -> Result<ClassicEditOutcome> {
        validate_classic_name(new_name, "dimension")?;
        if old_name == new_name {
            return Ok(self.noop_outcome());
        }
        if self.header.dims.iter().any(|d| d.name == new_name) {
            return Err(Error::InvalidDefinition(format!(
                "dimension '{new_name}' already exists"
            )));
        }
        let idx = self
            .header
            .dims
            .iter()
            .position(|d| d.name == old_name)
            .ok_or_else(|| Error::InvalidDefinition(format!("dimension '{old_name}' not found")))?;
        let offset = self.header.dims[idx].name_offset;
        let padded_len = self.header.dims[idx].name_padded_len;
        let prev_header = self.header.clone();
        self.header.dims[idx].name = new_name.to_string();
        self.header.dims[idx].raw_name = new_name.as_bytes().to_vec();
        match self.finish_rename_edit(offset, padded_len, new_name) {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.header = prev_header;
                Err(err)
            }
        }
    }

    /// Rename a variable (`nc_rename_var`). Patches only the name bytes when
    /// padded length is unchanged; otherwise updates inside slack or rewrites.
    pub fn rename_variable(
        &mut self,
        old_name: &str,
        new_name: &str,
    ) -> Result<ClassicEditOutcome> {
        validate_classic_name(new_name, "variable")?;
        if old_name == new_name {
            return Ok(self.noop_outcome());
        }
        if self.header.vars.iter().any(|v| v.name == new_name) {
            return Err(Error::InvalidDefinition(format!(
                "variable '{new_name}' already exists"
            )));
        }
        let idx = self.find_var_index(old_name)?;
        let offset = self.header.vars[idx].name_offset;
        let padded_len = self.header.vars[idx].name_padded_len;
        let prev_header = self.header.clone();
        self.header.vars[idx].name = new_name.to_string();
        self.header.vars[idx].raw_name = new_name.as_bytes().to_vec();
        match self.finish_rename_edit(offset, padded_len, new_name) {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.header = prev_header;
                Err(err)
            }
        }
    }

    /// Rename a global (`var_name = None`) or variable (`var_name = Some(name)`)
    /// attribute (`nc_rename_att`).
    pub fn rename_attribute(
        &mut self,
        var_name: Option<&str>,
        old_name: &str,
        new_name: &str,
    ) -> Result<ClassicEditOutcome> {
        validate_classic_name(new_name, "attribute")?;
        if old_name == new_name {
            return Ok(self.noop_outcome());
        }
        let prev_header = self.header.clone();
        let (offset, padded_len) = match var_name {
            None => {
                if self
                    .header
                    .global_attrs
                    .iter()
                    .any(|a| a.attr.name == new_name)
                {
                    return Err(Error::InvalidDefinition(format!(
                        "global attribute '{new_name}' already exists"
                    )));
                }
                let idx = self
                    .header
                    .global_attrs
                    .iter()
                    .position(|a| a.attr.name == old_name)
                    .ok_or_else(|| {
                        Error::InvalidDefinition(format!("global attribute '{old_name}' not found"))
                    })?;
                self.header.global_attrs[idx].attr.name = new_name.to_string();
                self.header.global_attrs[idx].raw_name = new_name.as_bytes().to_vec();
                (
                    self.header.global_attrs[idx].name_offset,
                    self.header.global_attrs[idx].name_padded_len,
                )
            }
            Some(vname) => {
                let vidx = self.find_var_index(vname)?;
                if self.header.vars[vidx]
                    .attributes
                    .iter()
                    .any(|a| a.name == new_name)
                {
                    return Err(Error::InvalidDefinition(format!(
                        "attribute '{new_name}' already exists on variable '{vname}'"
                    )));
                }
                let aidx = self.header.vars[vidx]
                    .attributes
                    .iter()
                    .position(|a| a.name == old_name)
                    .ok_or_else(|| {
                        Error::InvalidDefinition(format!(
                            "attribute '{old_name}' not found on variable '{vname}'"
                        ))
                    })?;
                self.header.vars[vidx].attributes[aidx].name = new_name.to_string();
                self.header.var_attr_raw[vidx][aidx].0 = new_name.as_bytes().to_vec();
                self.header.var_attr_spans[vidx][aidx]
            }
        };
        match self.finish_rename_edit(offset, padded_len, new_name) {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.header = prev_header;
                Err(err)
            }
        }
    }

    /// Append `count` new records along the Classic unlimited dimension,
    /// patching **only** the `numrecs` header field (offset 4) without
    /// rewriting the rest of the header.
    pub fn append_records(&mut self, count: u64, slices: &[ClassicRecordSlice<'_>]) -> Result<u64> {
        if self.define_mode {
            return Err(Error::InvalidDefinition(
                "cannot append records while in define mode; call enddef() first".into(),
            ));
        }
        let has_unlimited = self.header.dims.iter().any(|d| d.is_unlimited);
        if !has_unlimited {
            return Err(Error::InvalidDefinition(
                "classic file has no unlimited dimension".into(),
            ));
        }
        if count == 0 {
            return Ok(self.header.numrecs);
        }
        let record_start = self.header.record_start.ok_or_else(|| {
            Error::InvalidDefinition("classic file has no record variables".into())
        })?;
        let new_numrecs = checked_add(self.header.numrecs, count, "classic numrecs")?;
        if matches!(self.header.format, NcFormat::Classic | NcFormat::Offset64) {
            require_u32(new_numrecs, "classic numrecs")?;
        }

        // Validate every supplied slice before modifying disk bytes.
        let mut slice_map: Vec<Option<&[u8]>> = vec![None; self.header.vars.len()];
        for slice in slices {
            let vidx = self.find_var_index(slice.var_name)?;
            let var = &self.header.vars[vidx];
            if !var.is_record {
                return Err(Error::InvalidDefinition(format!(
                    "variable '{}' is not a record variable",
                    slice.var_name
                )));
            }
            if var.dtype != slice.dtype {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", var.dtype),
                    actual: format!("{:?}", slice.dtype),
                });
            }
            let expected = usize::try_from(checked_mul_u64(
                count,
                var.record_slab_len,
                "record append byte count",
            )?)
            .map_err(|_| Error::InvalidDefinition("record append exceeds usize".into()))?;
            if slice.big_endian_bytes.len() != expected {
                return Err(Error::DataLengthMismatch {
                    expected,
                    actual: slice.big_endian_bytes.len(),
                });
            }
            slice_map[vidx] = Some(slice.big_endian_bytes);
        }

        let start_offset = checked_add(
            record_start,
            checked_mul_u64(
                self.header.numrecs,
                self.header.record_size,
                "record offset",
            )?,
            "record append offset",
        )?;
        let vars_snapshot = self.header.vars.clone();
        let format = self.header.format;
        let record_size = self.header.record_size;
        let sink = self.sink_mut()?;
        sink.seek(SeekFrom::Start(start_offset))?;
        for rec in 0..count {
            for (vidx, var) in vars_snapshot.iter().enumerate() {
                if !var.is_record {
                    continue;
                }
                let slab_len = usize::try_from(var.record_slab_len)
                    .map_err(|_| Error::InvalidDefinition("record slab exceeds usize".into()))?;
                let pad_len = var.layout_vsize.saturating_sub(var.record_slab_len);
                let fill_pat = var_fill_pattern(var)?;
                if let Some(bytes) = slice_map[vidx] {
                    let s = usize::try_from(rec)
                        .map_err(|_| Error::InvalidDefinition("record index exceeds usize".into()))?
                        .checked_mul(slab_len)
                        .ok_or_else(|| Error::InvalidDefinition("record slice overflow".into()))?;
                    sink.write_all(&bytes[s..s + slab_len])?;
                } else {
                    write_repeated_pattern(sink, var.record_slab_len, &fill_pat)?;
                }
                if pad_len > 0 {
                    write_repeated_pattern(sink, pad_len, &fill_pat)?;
                }
            }
        }
        let appended_bytes = checked_mul_u64(count, record_size, "appended bytes")?;
        let end_offset = checked_add(start_offset, appended_bytes, "classic eof")?;

        // Patch ONLY the `numrecs` field at offset 4.
        sink.seek(SeekFrom::Start(4))?;
        let mut numrecs_buf = Vec::with_capacity(8);
        write_count(&mut numrecs_buf, format, new_numrecs)?;
        sink.write_all(&numrecs_buf)?;
        self.file_len = self.file_len.max(end_offset);
        self.header.numrecs = new_numrecs;
        if self.config.sync_on_commit {
            self.sync()?;
        }
        Ok(new_numrecs)
    }

    /// Read a contiguous slice `[origin, origin + shape)` of big-endian wire bytes
    /// for variable `var_name`.
    pub fn read_variable_be_bytes(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
    ) -> Result<Vec<u8>> {
        let prep = self.prepare_var_slice_io(var_name, origin, shape, false)?;
        if prep.total_bytes == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; prep.total_bytes];
        self.read_prepared_be_bytes(&prep, origin, shape, &mut out)?;
        Ok(out)
    }

    /// Read a contiguous slice `[origin, origin + shape)` of big-endian wire bytes
    /// for variable `var_name` directly into caller-provided `out`.
    pub fn read_variable_be_bytes_into(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        out: &mut [u8],
    ) -> Result<()> {
        let prep = self.prepare_var_slice_io(var_name, origin, shape, false)?;
        if out.len() != prep.total_bytes {
            return Err(Error::DataLengthMismatch {
                expected: prep.total_bytes,
                actual: out.len(),
            });
        }
        if prep.total_bytes == 0 {
            return Ok(());
        }
        self.read_prepared_be_bytes(&prep, origin, shape, out)
    }

    fn prepare_var_slice_io(
        &self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        allow_axis0_grow: bool,
    ) -> Result<PreparedClassicVarIo> {
        if self.define_mode {
            return Err(Error::InvalidDefinition(
                "cannot access variable bytes while in define mode; call enddef() first".into(),
            ));
        }
        let vidx = self.find_var_index(var_name)?;
        let var = &self.header.vars[vidx];
        let full_shape: Vec<u64> = var
            .dim_ids
            .iter()
            .map(|&id| {
                let d = &self.header.dims[id];
                if d.is_unlimited {
                    self.header.numrecs
                } else {
                    d.size
                }
            })
            .collect();
        validate_slice_bounds(
            var_name,
            &full_shape,
            origin,
            shape,
            allow_axis0_grow && var.is_record,
        )?;
        let total_elems = require_usize(
            checked_shape_elements(shape, "classic slice elems")?,
            "classic slice elems",
        )?;
        let elem_size = var.dtype.size().map_err(Error::Core)?;
        let total_bytes = checked_mul_usize(total_elems, elem_size, "classic slice bytes")?;
        Ok(PreparedClassicVarIo {
            begin: var.begin,
            is_record: var.is_record,
            is_scalar: var.dim_ids.is_empty(),
            full_shape,
            elem_size,
            total_bytes,
        })
    }

    fn read_prepared_be_bytes(
        &mut self,
        prep: &PreparedClassicVarIo,
        origin: &[u64],
        shape: &[u64],
        out: &mut [u8],
    ) -> Result<()> {
        let elem_u64 = prep.elem_size as u64;
        let record_stride = self.header.record_size;
        let sink = self.sink_mut()?;
        access_var_be_slabs(
            prep,
            record_stride,
            origin,
            shape,
            |addr, full_s, org, shp, range| {
                if prep.is_scalar {
                    sink.seek(SeekFrom::Start(addr))?;
                    sink.read_exact(&mut out[range])?;
                    Ok(())
                } else {
                    read_strided_rows_be(
                        sink,
                        addr,
                        full_s,
                        org,
                        shp,
                        elem_u64,
                        prep.elem_size,
                        &mut out[range],
                    )
                }
            },
        )
    }

    /// Write a contiguous slice `[origin, origin + shape)` of big-endian wire bytes
    /// into variable `var_name`, extending `numrecs` and fill-padding unwritten
    /// sibling record slots when writing beyond existing records.
    pub fn write_variable_be_bytes(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        big_endian_bytes: &[u8],
    ) -> Result<()> {
        let mut prep = self.prepare_var_slice_io(var_name, origin, shape, true)?;
        if big_endian_bytes.len() != prep.total_bytes {
            return Err(Error::DataLengthMismatch {
                expected: prep.total_bytes,
                actual: big_endian_bytes.len(),
            });
        }
        if prep.total_bytes == 0 {
            return Ok(());
        }
        if prep.is_record {
            let rec_end = checked_add(origin[0], shape[0], "classic write rec end")?;
            if rec_end > self.header.numrecs {
                let extra = rec_end - self.header.numrecs;
                self.append_records(extra, &[])?;
                prep.full_shape[0] = self.header.numrecs;
            }
        }
        let elem_u64 = prep.elem_size as u64;
        if prep.is_scalar {
            let sink = self.sink_mut()?;
            sink.seek(SeekFrom::Start(prep.begin))?;
            sink.write_all(big_endian_bytes)?;
            self.file_len = self.file_len.max(prep.begin + prep.total_bytes as u64);
            return Ok(());
        }
        let record_stride = self.header.record_size;
        let sink = self.sink_mut()?;
        access_var_be_slabs(
            &prep,
            record_stride,
            origin,
            shape,
            |addr, full_s, org, shp, range| {
                write_strided_rows_be(
                    sink,
                    addr,
                    full_s,
                    org,
                    shp,
                    elem_u64,
                    prep.elem_size,
                    &big_endian_bytes[range],
                )
            },
        )
    }

    /// Flush buffered writes (and call `sync_all` on disk-backed files).
    pub fn sync(&mut self) -> Result<()> {
        if self.dirty_header && !self.define_mode {
            let _ = self.commit_header(ClassicEnddefParams::minimal())?;
            self.dirty_header = false;
        }
        let sync_fn = self.sync_fn;
        let persist_fn = self.persist_fn;
        let persist_path = self.persist_path.clone();
        let sink = self.sink_mut()?;
        sink.flush()?;
        if let Some(sync_fn) = sync_fn {
            sync_fn(sink)?;
        }
        if let (Some(persist_fn), Some(target)) = (persist_fn, persist_path.as_deref()) {
            persist_fn(sink, target)?;
        }
        Ok(())
    }

    /// Alias for [`sync`](Self::sync).
    pub fn flush(&mut self) -> Result<()> {
        self.sync()
    }

    fn noop_outcome(&self) -> ClassicEditOutcome {
        ClassicEditOutcome {
            in_place: true,
            name_only_patch: false,
            bytes_written: 0,
            header_slack_bytes: self.header_slack(),
        }
    }

    fn find_var_index(&self, name: &str) -> Result<usize> {
        self.header
            .vars
            .iter()
            .position(|v| v.name == name)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{name}' not found")))
    }

    fn finish_metadata_edit(&mut self) -> Result<ClassicEditOutcome> {
        if self.define_mode {
            self.dirty_header = true;
            return Ok(self.noop_outcome());
        }
        let out = self.commit_header(ClassicEnddefParams::minimal())?;
        if self.config.sync_on_commit {
            self.sync()?;
        }
        Ok(out)
    }

    fn finish_rename_edit(
        &mut self,
        name_offset: u64,
        old_padded_len: usize,
        new_name: &str,
    ) -> Result<ClassicEditOutcome> {
        if self.define_mode {
            self.dirty_header = true;
            return Ok(self.noop_outcome());
        }
        let mut encoded = Vec::new();
        write_raw_name(&mut encoded, self.header.format, new_name.as_bytes())?;
        if !self.dirty_header && name_offset > 0 && encoded.len() == old_padded_len {
            // Exact-width in-place patch touching only the renamed field bytes.
            let sink = self.sink_mut()?;
            sink.seek(SeekFrom::Start(name_offset))?;
            sink.write_all(&encoded)?;
            if self.config.sync_on_commit {
                self.sync()?;
            }
            return Ok(ClassicEditOutcome {
                in_place: true,
                name_only_patch: true,
                bytes_written: encoded.len() as u64,
                header_slack_bytes: self.header_slack(),
            });
        }
        let out = self.commit_header(ClassicEnddefParams::minimal())?;
        if self.config.sync_on_commit {
            self.sync()?;
        }
        Ok(out)
    }

    fn commit_header(&mut self, params: ClassicEnddefParams) -> Result<ClassicEditOutcome> {
        let encoded_same_offsets = encode_parsed_header(&self.header, self.header.format)?;
        let encoded_len = encoded_same_offsets.len() as u64;
        let current_slack = self.header.data_start.saturating_sub(encoded_len);
        let fits_in_slack = encoded_len <= self.header.data_start;
        let satisfies_h_minfree = params.h_minfree == 0 || current_slack >= params.h_minfree;
        let satisfies_align = self.existing_offsets_satisfy(&params);

        if fits_in_slack && satisfies_h_minfree && satisfies_align {
            let pad = self.header.data_start - encoded_len;
            let data_start = self.header.data_start;
            let record_start = self.header.record_start;
            let record_size = self.header.record_size;
            let sink = self.sink_mut()?;
            sink.seek(SeekFrom::Start(0))?;
            sink.write_all(&encoded_same_offsets)?;
            if pad > 0 {
                write_zero_padding(sink, pad)?;
            }
            self.file_len = self.file_len.max(data_start);
            // Re-parse header from the written bytes (O(header), zero data bytes).
            let mut updated = parse_classic_header_from_slice(&encoded_same_offsets, data_start)?;
            updated.data_start = data_start;
            updated.header_len = encoded_len;
            updated.record_start = record_start;
            updated.record_size = record_size;
            self.header = updated;
            return Ok(ClassicEditOutcome {
                in_place: true,
                name_only_patch: false,
                bytes_written: encoded_len + pad,
                header_slack_bytes: pad,
            });
        }

        // Safe rewrite fallback: move raw data bytes cleanly with requested padding.
        self.rewrite_with_params(params)
    }

    fn existing_offsets_satisfy(&self, params: &ClassicEnddefParams) -> bool {
        if params.v_align > 4 {
            for var in &self.header.vars {
                if !var.is_record && var.begin % params.v_align != 0 {
                    return false;
                }
            }
        }
        if params.r_align > 4 {
            if let Some(rec_start) = self.header.record_start {
                if rec_start % params.r_align != 0 {
                    return false;
                }
            }
        }
        if params.v_minfree > 0 {
            if let Some(rec_start) = self.header.record_start {
                let fixed_end = self
                    .header
                    .vars
                    .iter()
                    .filter(|v| !v.is_record)
                    .map(|v| v.begin.saturating_add(v.layout_vsize))
                    .max()
                    .unwrap_or(self.header.data_start);
                if rec_start.saturating_sub(fixed_end) < params.v_minfree {
                    return false;
                }
            }
        }
        true
    }

    fn rewrite_with_params(&mut self, params: ClassicEnddefParams) -> Result<ClassicEditOutcome> {
        let hints = params.to_layout_hints();
        let format = self.header.format;
        let old_vars = self.header.vars.clone();
        let old_record_start = self.header.record_start;
        let old_record_size = self.header.record_size;

        // Iteratively stabilize variable `begin` offsets and header length.
        let mut candidate = self.header.clone();
        let (new_data_start, new_header_bytes) = stabilize_header(&mut candidate, format, &hints)?;

        let total_written = if let (Some(target_path), Some(reopen_fn)) =
            (self.file_path.clone(), self.reopen_fn)
        {
            let parent = target_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let stem = target_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("classic");
            let tmp_path = unique_sibling_temp_path(parent, stem);
            struct RemoveOnDrop<'a> {
                path: &'a Path,
                keep: bool,
            }
            impl Drop for RemoveOnDrop<'_> {
                fn drop(&mut self) {
                    if !self.keep {
                        let _ = std::fs::remove_file(self.path);
                    }
                }
            }
            let mut guard = RemoveOnDrop {
                path: &tmp_path,
                keep: false,
            };
            let mut out = OpenOptions::new()
                .create_new(true)
                .write(true)
                .read(true)
                .open(&tmp_path)?;
            let copy_buf_bytes = self.config.copy_buffer_bytes;
            let written = stream_rewrite_classic(
                self.sink_mut()?,
                &mut out,
                &new_header_bytes,
                new_data_start,
                &old_vars,
                &candidate.vars,
                old_record_start,
                candidate.record_start,
                old_record_size,
                candidate.numrecs,
                copy_buf_bytes,
            )?;
            out.sync_all()?;
            let prev_locking_mode = self.guards.as_ref().map(|g| g.locking_mode);
            let new_lease = if prev_locking_mode.is_some() {
                let new_id = file_id_from_file(&out, Some(&tmp_path))?;
                if matches!(new_id, FileId::DeviceInode { .. }) {
                    // Acquire an FD-free write lease on the replacement inode
                    // before releasing the old handle and guards.
                    Some(global_registry().acquire(
                        new_id,
                        AccessMode::Write,
                        display_clean_path(&target_path),
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            // Release all open handles, advisory locks, and old-inode lease
            // before atomic rename (required on Windows and avoids stale leases).
            drop(out);
            drop(self.sink.take());
            drop(self.guards.take());
            let replace_res =
                replace_file_with_retry(&tmp_path, &target_path, AtomicReplacePolicy::default());
            match replace_res {
                Ok(()) => {
                    guard.keep = true;
                    let reopen_mode = match (new_lease, prev_locking_mode) {
                        (Some(lease), Some(locking_mode)) => ClassicReopen::AttachReplaced {
                            lease,
                            locking_mode,
                        },
                        (None, Some(locking_mode)) => ClassicReopen::AcquireFresh(locking_mode),
                        _ => ClassicReopen::Unguarded,
                    };
                    let (reopened, guards) = reopen_fn(&target_path, reopen_mode)?;
                    self.sink = Some(reopened);
                    self.guards = guards;
                    self.file_len = written;
                    written
                }
                Err(replace_err) => {
                    drop(new_lease);
                    let restore_mode = prev_locking_mode
                        .map_or(ClassicReopen::Unguarded, ClassicReopen::AcquireFresh);
                    if let Ok((reopened, guards)) = reopen_fn(&target_path, restore_mode) {
                        self.sink = Some(reopened);
                        self.guards = guards;
                    }
                    return Err(replace_err.into());
                }
            }
        } else {
            let mut staged = Cursor::new(Vec::new());
            let copy_buf_bytes = self.config.copy_buffer_bytes;
            let written = stream_rewrite_classic(
                self.sink_mut()?,
                &mut staged,
                &new_header_bytes,
                new_data_start,
                &old_vars,
                &candidate.vars,
                old_record_start,
                candidate.record_start,
                old_record_size,
                candidate.numrecs,
                copy_buf_bytes,
            )?;
            let bytes = staged.into_inner();
            let truncate_fn = self.truncate_fn;
            let sink = self.sink_mut()?;
            sink.seek(SeekFrom::Start(0))?;
            sink.write_all(&bytes)?;
            if let Some(tf) = truncate_fn {
                tf(sink, bytes.len() as u64)?;
            }
            self.file_len = bytes.len() as u64;
            written
        };

        let new_header_len = new_header_bytes.len() as u64;
        let mut parsed = parse_classic_header_from_slice(&new_header_bytes, new_data_start)?;
        parsed.data_start = new_data_start;
        parsed.header_len = new_header_len;
        parsed.record_start = candidate.record_start;
        parsed.record_size = candidate.record_size;
        self.header = parsed;
        Ok(ClassicEditOutcome {
            in_place: false,
            name_only_patch: false,
            bytes_written: total_written,
            header_slack_bytes: new_data_start.saturating_sub(new_header_len),
        })
    }
}

fn stabilize_header(
    header: &mut ParsedClassicHeader,
    format: NcFormat,
    hints: &LayoutHints,
) -> Result<(u64, Vec<u8>)> {
    let mut data_start = 0u64;
    let mut bytes = Vec::new();
    for _ in 0..4 {
        let mut fixed_off = data_start;
        for var in &mut header.vars {
            if !var.is_record {
                let aligned = hints.align_classic_var_begin(fixed_off)?;
                var.begin = aligned;
                fixed_off = checked_add(aligned, var.layout_vsize, "classic fixed var end")?;
            }
        }
        let rec_base = checked_add(fixed_off, hints.var_min_free, "classic v_minfree")?;
        let rec_start = hints.align_classic_record_start(rec_base)?;
        let mut rec_off = rec_start;
        let mut first_rec = None;
        for var in &mut header.vars {
            if var.is_record {
                if first_rec.is_none() {
                    first_rec = Some(rec_off);
                }
                var.begin = rec_off;
                rec_off = checked_add(rec_off, var.layout_vsize, "classic record var end")?;
            }
        }
        header.record_start = first_rec;
        bytes = encode_parsed_header(header, format)?;
        let next_start = hints.classic_data_start(bytes.len() as u64)?;
        if next_start == data_start {
            if format == NcFormat::Classic {
                require_cdf1_offset(data_start, "CDF-1 data_start")?;
                for var in &header.vars {
                    require_cdf1_offset(var.begin, "CDF-1 var begin")?;
                }
            }
            return Ok((data_start, bytes));
        }
        data_start = next_start;
    }
    Ok((data_start, bytes))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single streaming copier shared by file and in-memory Classic fallback rewrites"
)]
fn stream_rewrite_classic<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dst: &mut W,
    new_header: &[u8],
    new_data_start: u64,
    old_vars: &[ClassicVarEntry],
    new_vars: &[ClassicVarEntry],
    old_record_start: Option<u64>,
    new_record_start: Option<u64>,
    record_size: u64,
    numrecs: u64,
    copy_buf_bytes: usize,
) -> Result<u64> {
    dst.seek(SeekFrom::Start(0))?;
    dst.write_all(new_header)?;
    let mut written = new_header.len() as u64;
    if new_data_start > written {
        write_zero_padding(dst, new_data_start - written)?;
        written = new_data_start;
    }
    let mut buf = vec![0u8; copy_buf_bytes];
    for (old_v, new_v) in old_vars.iter().zip(new_vars.iter()) {
        if old_v.is_record {
            continue;
        }
        if new_v.begin > written {
            write_zero_padding(dst, new_v.begin - written)?;
            written = new_v.begin;
        }
        copy_range(src, dst, old_v.begin, old_v.layout_vsize, &mut buf)?;
        written = checked_add(written, old_v.layout_vsize, "classic copied fixed var")?;
    }
    if let (Some(old_rs), Some(new_rs)) = (old_record_start, new_record_start) {
        if new_rs > written {
            write_zero_padding(dst, new_rs - written)?;
            written = new_rs;
        }
        let rec_bytes = checked_mul_u64(numrecs, record_size, "classic record total bytes")?;
        if rec_bytes > 0 {
            copy_range(src, dst, old_rs, rec_bytes, &mut buf)?;
            written = checked_add(written, rec_bytes, "classic copied records")?;
        }
    }
    Ok(written)
}

fn copy_range<R: Read + Seek, W: Write>(
    src: &mut R,
    dst: &mut W,
    src_offset: u64,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<()> {
    src.seek(SeekFrom::Start(src_offset))?;
    while remaining > 0 {
        let take = (remaining.min(buf.len() as u64)) as usize;
        src.read_exact(&mut buf[..take])?;
        dst.write_all(&buf[..take])?;
        remaining -= take as u64;
    }
    Ok(())
}

fn var_fill_pattern(var: &ClassicVarEntry) -> Result<Vec<u8>> {
    if let Some(attr) = var.attributes.iter().find(|a| a.name == "_FillValue") {
        let (_dt, count, bytes) = encode_attr_value(&attr.value)?;
        if count == 1 && bytes.len() == var.dtype.size()? {
            return Ok(bytes);
        }
    }
    default_classic_fill_bytes(&var.dtype)
}

fn write_repeated_pattern(dst: &mut impl Write, mut remaining: u64, pattern: &[u8]) -> Result<()> {
    if pattern.is_empty() {
        return write_zero_padding(dst, remaining);
    }
    let repeats = (4096 / pattern.len()).max(1);
    let mut block = Vec::with_capacity(repeats * pattern.len());
    for _ in 0..repeats {
        block.extend_from_slice(pattern);
    }
    while remaining > 0 {
        let take = (remaining.min(block.len() as u64)) as usize;
        dst.write_all(&block[..take])?;
        remaining -= take as u64;
    }
    Ok(())
}

fn encode_parsed_header(header: &ParsedClassicHeader, format: NcFormat) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(match format {
        NcFormat::Classic => b"CDF\x01",
        NcFormat::Offset64 => b"CDF\x02",
        NcFormat::Cdf5 => b"CDF\x05",
        _ => {
            return Err(Error::InvalidDefinition(
                "classic lifecycle editor requires CDF-1, CDF-2, or CDF-5".into(),
            ))
        }
    });
    write_count(&mut out, format, header.numrecs)?;
    if header.dims.is_empty() {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(&mut out, format, 0)?;
    } else {
        out.extend_from_slice(&NC_DIMENSION.to_be_bytes());
        write_count(&mut out, format, header.dims.len() as u64)?;
        for dim in &header.dims {
            write_raw_name(&mut out, format, &dim.raw_name)?;
            write_count(
                &mut out,
                format,
                if dim.is_unlimited { 0 } else { dim.size },
            )?;
        }
    }
    if header.global_attrs.is_empty() {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(&mut out, format, 0)?;
    } else {
        out.extend_from_slice(&NC_ATTRIBUTE.to_be_bytes());
        write_count(&mut out, format, header.global_attrs.len() as u64)?;
        for attr in &header.global_attrs {
            write_classic_raw_attr(
                &mut out,
                format,
                &attr.raw_name,
                attr.raw_char_bytes.as_deref(),
                &attr.attr.value,
            )?;
        }
    }
    if header.vars.is_empty() {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(&mut out, format, 0)?;
    } else {
        out.extend_from_slice(&NC_VARIABLE.to_be_bytes());
        write_count(&mut out, format, header.vars.len() as u64)?;
        for (vidx, var) in header.vars.iter().enumerate() {
            let raw_attrs = header.var_attr_raw.get(vidx).map(Vec::as_slice);
            encode_classic_var_entry_raw(
                &mut out,
                format,
                &var.raw_name,
                var.dim_ids.iter().map(|&d| d as u64),
                &var.attributes,
                raw_attrs,
                &var.dtype,
                var.vsize,
                var.begin,
            )?;
        }
    }
    Ok(out)
}

fn validate_classic_name(name: &str, context: &str) -> Result<()> {
    crate::validate_name(name, context)
}

pub(crate) fn unique_sibling_temp_path(parent: &Path, stem: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{stem}.{pid}.{seq}.classic.tmp"))
}

pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp_path = unique_sibling_temp_path(parent, stem);
    struct RemoveGuard<'a> {
        path: &'a Path,
        keep: bool,
    }
    impl Drop for RemoveGuard<'_> {
        fn drop(&mut self) {
            if !self.keep {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut guard = RemoveGuard {
        path: &tmp_path,
        keep: false,
    };
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp_path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    replace_file_with_retry(&tmp_path, path, AtomicReplacePolicy::default())?;
    guard.keep = true;
    Ok(())
}

enum ClassicHeaderError {
    Truncated(String),
    Fatal(Error),
}

impl From<Error> for ClassicHeaderError {
    fn from(err: Error) -> Self {
        Self::Fatal(err)
    }
}

impl ClassicHeaderError {
    fn into_error(self) -> Error {
        match self {
            Self::Truncated(msg) => Error::InvalidDefinition(msg),
            Self::Fatal(err) => err,
        }
    }
}

struct HeaderCursor<'a> {
    data: &'a [u8],
    pos: usize,
    format: NcFormat,
}

impl<'a> HeaderCursor<'a> {
    fn remaining(&self) -> u64 {
        self.data.len().saturating_sub(self.pos) as u64
    }

    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], ClassicHeaderError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            ClassicHeaderError::Fatal(Error::InvalidDefinition("classic header overflow".into()))
        })?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| ClassicHeaderError::Truncated("truncated classic header".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> std::result::Result<u32, ClassicHeaderError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> std::result::Result<u64, ClassicHeaderError> {
        let b = self.take(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_count(&mut self) -> std::result::Result<u64, ClassicHeaderError> {
        match self.format {
            NcFormat::Cdf5 => self.read_u64(),
            _ => self.read_u32().map(u64::from),
        }
    }

    fn read_name_with_span(
        &mut self,
    ) -> std::result::Result<(String, Vec<u8>, u64, usize), ClassicHeaderError> {
        let start = self.pos as u64;
        let len_u64 = self.read_count()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            ClassicHeaderError::Fatal(Error::InvalidDefinition(
                "classic name length exceeds usize".into(),
            ))
        })?;
        let raw = self.take(len)?;
        let pad = (4 - (len % 4)) % 4;
        if pad > 0 {
            let _ = self.take(pad)?;
        }
        let span = (self.pos as u64) - start;
        let name = decode_classic_bytes_lossless(raw);
        Ok((name, raw.to_vec(), start, span as usize))
    }
}

fn parse_classic_header_from_stream<R: Read + Seek>(
    src: &mut R,
    file_len: u64,
) -> Result<ParsedClassicHeader> {
    if file_len < 12 {
        return Err(Error::InvalidDefinition(
            "file too short to be a classic NetCDF header".into(),
        ));
    }
    let mut cap_u64 = file_len.min(64 * 1024);
    loop {
        let cap = usize::try_from(cap_u64).map_err(|_| {
            Error::InvalidDefinition("classic header exceeds addressable memory".into())
        })?;
        let mut buf = vec![0u8; cap];
        src.seek(SeekFrom::Start(0))?;
        src.read_exact(&mut buf)?;
        match parse_classic_header_from_slice_typed(&buf, file_len) {
            Ok(parsed) => return Ok(parsed),
            Err(ClassicHeaderError::Truncated(_)) if cap_u64 < file_len => {
                cap_u64 = cap_u64.saturating_mul(2).min(file_len);
            }
            Err(err) => return Err(err.into_error()),
        }
    }
}

fn parse_classic_header_from_slice(data: &[u8], file_len: u64) -> Result<ParsedClassicHeader> {
    parse_classic_header_from_slice_typed(data, file_len).map_err(ClassicHeaderError::into_error)
}

fn parse_classic_header_from_slice_typed(
    data: &[u8],
    file_len: u64,
) -> std::result::Result<ParsedClassicHeader, ClassicHeaderError> {
    let magic = data
        .get(0..4)
        .ok_or_else(|| ClassicHeaderError::Truncated("truncated classic magic".into()))?;
    let format = match magic {
        b"CDF\x01" => NcFormat::Classic,
        b"CDF\x02" => NcFormat::Offset64,
        b"CDF\x05" => NcFormat::Cdf5,
        _ => {
            return Err(ClassicHeaderError::Fatal(Error::InvalidDefinition(
                "not a classic CDF-1/2/5 NetCDF file".into(),
            )))
        }
    };
    let mut cur = HeaderCursor {
        data,
        pos: 4,
        format,
    };
    let numrecs_raw = cur.read_count()?;
    let is_streaming = match format {
        NcFormat::Cdf5 => numrecs_raw == STREAMING_NUMRECS_64,
        NcFormat::Classic | NcFormat::Offset64 => numrecs_raw == u64::from(STREAMING_NUMRECS_32),
        _ => false,
    };

    let dim_tag = cur.read_u32()?;
    let dim_count = cur.read_count()?;
    let mut dims = Vec::new();
    if dim_tag == NC_DIMENSION {
        let min_dim_entry_bytes = match format {
            NcFormat::Cdf5 => 16u64,
            _ => 8u64,
        };
        let max_dims = cur.remaining() / min_dim_entry_bytes;
        if dim_count > max_dims {
            return Err(ClassicHeaderError::Truncated(
                "classic dimension count exceeds remaining header bytes".into(),
            ));
        }
        for _ in 0..dim_count {
            let (name, raw_name, name_offset, name_padded_len) = cur.read_name_with_span()?;
            let size = cur.read_count()?;
            dims.push(DimEntry {
                name,
                raw_name,
                size,
                is_unlimited: size == 0,
                name_offset,
                name_padded_len,
            });
        }
    } else if dim_tag != ABSENT {
        return Err(ClassicHeaderError::Fatal(Error::InvalidDefinition(
            "invalid classic dim tag".into(),
        )));
    }

    let global_attrs = parse_classic_attrs(&mut cur, format)?;

    let var_tag = cur.read_u32()?;
    let var_count = cur.read_count()?;
    let mut vars = Vec::new();
    let mut var_attr_spans = Vec::new();
    let mut var_attr_raw = Vec::new();
    if var_tag == NC_VARIABLE {
        let min_var_entry_bytes = match format {
            NcFormat::Cdf5 => 48u64,
            NcFormat::Offset64 => 32u64,
            _ => 28u64,
        };
        let max_vars = cur.remaining() / min_var_entry_bytes;
        if var_count > max_vars {
            return Err(ClassicHeaderError::Truncated(
                "classic variable count exceeds remaining header bytes".into(),
            ));
        }
        for _ in 0..var_count {
            let (name, raw_name, name_offset, name_padded_len) = cur.read_name_with_span()?;
            let ndims = cur.read_count()?;
            let dim_id_width = match format {
                NcFormat::Cdf5 => 8u64,
                _ => 4u64,
            };
            let max_dims = cur.remaining() / dim_id_width;
            if ndims > max_dims {
                return Err(ClassicHeaderError::Truncated(
                    "classic variable ndims exceeds remaining header bytes".into(),
                ));
            }
            let mut dim_ids = Vec::with_capacity(ndims as usize);
            for _ in 0..ndims {
                dim_ids.push(usize::try_from(cur.read_count()?).map_err(|_| {
                    ClassicHeaderError::Fatal(Error::InvalidDefinition(
                        "classic dim id exceeds usize".into(),
                    ))
                })?);
            }
            let attr_entries = parse_classic_attrs(&mut cur, format)?;
            let mut attributes = Vec::with_capacity(attr_entries.len());
            let mut spans = Vec::with_capacity(attr_entries.len());
            let mut raws = Vec::with_capacity(attr_entries.len());
            for ae in attr_entries {
                attributes.push(ae.attr);
                spans.push((ae.name_offset, ae.name_padded_len));
                raws.push((ae.raw_name, ae.raw_char_bytes));
            }
            let type_code = cur.read_u32()?;
            let dtype = classic_code_to_type(type_code, format)?;
            let _vsize = cur.read_count()?;
            let begin = match format {
                NcFormat::Classic => u64::from(cur.read_u32()?),
                NcFormat::Offset64 | NcFormat::Cdf5 => cur.read_u64()?,
                _ => unreachable!(),
            };
            let is_record = dim_ids
                .first()
                .and_then(|&id| dims.get(id))
                .is_some_and(|d| d.is_unlimited);
            let elem_size = dtype.size().map_err(Error::Core)? as u64;
            let elems =
                dim_ids
                    .iter()
                    .skip(usize::from(is_record))
                    .try_fold(1u64, |acc, &id| {
                        let d = dims.get(id).ok_or_else(|| {
                            Error::InvalidDefinition(format!("invalid dimension id {id}"))
                        })?;
                        checked_mul_u64(acc, d.size, "classic var elements")
                    })?;
            let raw_bytes = checked_mul_u64(elems, elem_size, "classic var bytes")?;
            let padded = pad4_u64(raw_bytes)?;
            vars.push(ClassicVarEntry {
                name,
                dim_ids,
                attributes,
                dtype,
                vsize: padded,
                begin,
                is_record,
                record_slab_len: if is_record { raw_bytes } else { 0 },
                layout_vsize: padded,
                fixed_data_len: if is_record { 0 } else { raw_bytes },
                raw_name,
                name_offset,
                name_padded_len,
            });
            var_attr_spans.push(spans);
            var_attr_raw.push(raws);
        }
    } else if var_tag != ABSENT {
        return Err(ClassicHeaderError::Fatal(Error::InvalidDefinition(
            "invalid classic var tag".into(),
        )));
    }

    let record_var_count = vars.iter().filter(|v| v.is_record).count();
    if record_var_count == 1 {
        for var in &mut vars {
            if var.is_record {
                var.layout_vsize = var.record_slab_len;
            }
        }
    }
    let header_len = cur.pos as u64;
    let data_start = vars
        .iter()
        .map(|v| v.begin)
        .min()
        .unwrap_or(file_len)
        .max(header_len);
    let record_start = vars.iter().filter(|v| v.is_record).map(|v| v.begin).min();
    let record_size = vars
        .iter()
        .filter(|v| v.is_record)
        .try_fold(0u64, |acc, v| {
            checked_add(acc, v.layout_vsize, "record size")
        })?;
    let numrecs = if is_streaming {
        match record_start {
            Some(start) if record_size > 0 && file_len > start => (file_len - start) / record_size,
            _ => 0,
        }
    } else {
        numrecs_raw
    };

    Ok(ParsedClassicHeader {
        format,
        numrecs,
        dims,
        global_attrs,
        vars,
        var_attr_spans,
        var_attr_raw,
        header_len,
        data_start,
        record_start,
        record_size,
    })
}

fn parse_classic_attrs(
    cur: &mut HeaderCursor<'_>,
    format: NcFormat,
) -> std::result::Result<Vec<AttrEntry>, ClassicHeaderError> {
    let tag = cur.read_u32()?;
    let count = cur.read_count()?;
    if tag == ABSENT {
        return Ok(Vec::new());
    }
    if tag != NC_ATTRIBUTE {
        return Err(ClassicHeaderError::Fatal(Error::InvalidDefinition(
            "invalid classic attribute tag".into(),
        )));
    }
    let min_entry_bytes = match format {
        NcFormat::Cdf5 => 20u64,
        _ => 12u64,
    };
    let max_attrs = cur.remaining() / min_entry_bytes;
    if count > max_attrs {
        return Err(ClassicHeaderError::Truncated(
            "classic attribute count exceeds remaining header bytes".into(),
        ));
    }
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let (name, raw_name, name_offset, name_padded_len) = cur.read_name_with_span()?;
        let code = cur.read_u32()?;
        let dtype = classic_code_to_type(code, format)?;
        let nvalues = usize::try_from(cur.read_count()?).map_err(|_| {
            ClassicHeaderError::Fatal(Error::InvalidDefinition(
                "classic attr count exceeds usize".into(),
            ))
        })?;
        let byte_len = nvalues
            .checked_mul(dtype.size().map_err(Error::Core)?)
            .ok_or_else(|| {
                ClassicHeaderError::Fatal(Error::InvalidDefinition(
                    "classic attr byte size overflow".into(),
                ))
            })?;
        let raw = cur.take(byte_len)?;
        let pad = (4 - (byte_len % 4)) % 4;
        if pad > 0 {
            let _ = cur.take(pad)?;
        }
        let value = decode_classic_attr_value(&dtype, raw)?;
        out.push(AttrEntry {
            attr: NcAttribute { name, value },
            raw_name,
            raw_char_bytes: (dtype == NcType::Char).then(|| raw.to_vec()),
            name_offset,
            name_padded_len,
        });
    }
    Ok(out)
}

fn classic_code_to_type(code: u32, format: NcFormat) -> Result<NcType> {
    match code {
        NC_BYTE => Ok(NcType::Byte),
        NC_CHAR => Ok(NcType::Char),
        NC_SHORT => Ok(NcType::Short),
        NC_INT => Ok(NcType::Int),
        NC_FLOAT => Ok(NcType::Float),
        NC_DOUBLE => Ok(NcType::Double),
        NC_UBYTE if format == NcFormat::Cdf5 => Ok(NcType::UByte),
        NC_USHORT if format == NcFormat::Cdf5 => Ok(NcType::UShort),
        NC_UINT if format == NcFormat::Cdf5 => Ok(NcType::UInt),
        NC_INT64 if format == NcFormat::Cdf5 => Ok(NcType::Int64),
        NC_UINT64 if format == NcFormat::Cdf5 => Ok(NcType::UInt64),
        other => Err(Error::InvalidDefinition(format!(
            "unsupported classic type code {other} for {format:?}"
        ))),
    }
}

fn decode_classic_bytes_lossless(raw: &[u8]) -> String {
    match std::str::from_utf8(raw) {
        Ok(s) => s.to_string(),
        Err(_) => raw.iter().map(|&b| char::from(b)).collect(),
    }
}

fn trim_trailing_nuls(raw: &[u8]) -> &[u8] {
    let end = raw.iter().rposition(|&b| b != 0).map_or(0, |idx| idx + 1);
    &raw[..end]
}

fn decode_classic_attr_value(dtype: &NcType, raw: &[u8]) -> Result<NcAttrValue> {
    Ok(match dtype {
        NcType::Byte => NcAttrValue::Bytes(raw.iter().map(|&b| b as i8).collect()),
        NcType::UByte => NcAttrValue::UBytes(raw.to_vec()),
        NcType::Char => NcAttrValue::Chars(decode_classic_bytes_lossless(trim_trailing_nuls(raw))),
        NcType::Short => NcAttrValue::Shorts(
            raw.chunks_exact(2)
                .map(|c| i16::from_be_bytes([c[0], c[1]]))
                .collect(),
        ),
        NcType::UShort => NcAttrValue::UShorts(
            raw.chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect(),
        ),
        NcType::Int => NcAttrValue::Ints(
            raw.chunks_exact(4)
                .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        NcType::UInt => NcAttrValue::UInts(
            raw.chunks_exact(4)
                .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        NcType::Int64 => NcAttrValue::Int64s(
            raw.chunks_exact(8)
                .map(|c| i64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        NcType::UInt64 => NcAttrValue::UInt64s(
            raw.chunks_exact(8)
                .map(|c| u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        NcType::Float => NcAttrValue::Floats(
            raw.chunks_exact(4)
                .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        NcType::Double => NcAttrValue::Doubles(
            raw.chunks_exact(8)
                .map(|c| f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        other => {
            return Err(Error::InvalidDefinition(format!(
                "unsupported classic attr type {other:?}"
            )))
        }
    })
}

fn validate_slice_bounds(
    var_name: &str,
    full_shape: &[u64],
    origin: &[u64],
    shape: &[u64],
    allow_axis0_grow: bool,
) -> Result<()> {
    if origin.len() != full_shape.len() || shape.len() != full_shape.len() {
        return Err(Error::InvalidDefinition(format!(
            "variable '{var_name}' rank mismatch: expected {}, got {}",
            full_shape.len(),
            origin.len()
        )));
    }
    for d in 0..full_shape.len() {
        let end = checked_add(origin[d], shape[d], "classic slice end")?;
        if !(allow_axis0_grow && d == 0) && end > full_shape[d] {
            return Err(Error::InvalidDefinition(format!(
                "variable '{var_name}' slice {origin_d}..{end} exceeds dim {d} size {}",
                full_shape[d],
                origin_d = origin[d]
            )));
        }
    }
    Ok(())
}

struct PreparedClassicVarIo {
    begin: u64,
    is_record: bool,
    is_scalar: bool,
    full_shape: Vec<u64>,
    elem_size: usize,
    total_bytes: usize,
}

fn access_var_be_slabs(
    prep: &PreparedClassicVarIo,
    record_stride: u64,
    origin: &[u64],
    shape: &[u64],
    mut on_slab: impl FnMut(u64, &[u64], &[u64], &[u64], std::ops::Range<usize>) -> Result<()>,
) -> Result<()> {
    if prep.is_scalar {
        return on_slab(prep.begin, &[], &[], &[], 0..prep.total_bytes);
    }
    if prep.is_record {
        let rec_elems = require_usize(
            checked_shape_elements(&shape[1..], "classic rec slab elems")?,
            "classic rec slab elems",
        )?;
        let rec_bytes = checked_mul_usize(rec_elems, prep.elem_size, "classic rec slab bytes")?;
        for r in 0..shape[0] {
            let rec_addr = checked_add(
                prep.begin,
                checked_mul_u64(origin[0] + r, record_stride, "classic rec off")?,
                "classic rec addr",
            )?;
            let buf_off = require_usize(r, "record index")?.saturating_mul(rec_bytes);
            on_slab(
                rec_addr,
                &prep.full_shape[1..],
                &origin[1..],
                &shape[1..],
                buf_off..buf_off + rec_bytes,
            )?;
        }
        return Ok(());
    }
    on_slab(
        prep.begin,
        &prep.full_shape,
        origin,
        shape,
        0..prep.total_bytes,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared classic strided row IO helper"
)]
fn access_strided_rows_be(
    rank: usize,
    base_addr: u64,
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
    elem_u64: u64,
    elem_size: usize,
    mut on_row: impl FnMut(u64, usize, usize) -> Result<()>,
) -> Result<()> {
    if rank == 0 {
        return on_row(base_addr, 0, elem_size);
    }
    let dst_strides = row_major_strides(full_shape, "classic editor dst stride")?;
    let mut split = rank - 1;
    while split > 0 && origin[split] == 0 && slab_shape[split] == full_shape[split] {
        split -= 1;
    }
    let chunk_elems = require_usize(
        checked_shape_elements(&slab_shape[split..], "classic editor chunk elems")?,
        "classic editor chunk elems",
    )?;
    let chunk_bytes = checked_mul_usize(chunk_elems, elem_size, "classic editor chunk bytes")?;
    let outer = require_usize(
        checked_shape_elements(&slab_shape[..split], "classic editor outer rows")?,
        "classic editor outer rows",
    )?;
    let mut coords = vec![0u64; split];
    for row_idx in 0..outer {
        let mut dst_elem =
            checked_mul_u64(origin[split], dst_strides[split], "classic editor off")?;
        for d in 0..split {
            dst_elem = checked_add(
                dst_elem,
                checked_mul_u64(origin[d] + coords[d], dst_strides[d], "classic editor off")?,
                "classic editor off",
            )?;
        }
        let dst_addr = checked_add(
            base_addr,
            checked_mul_u64(dst_elem, elem_u64, "classic editor byte")?,
            "classic editor addr",
        )?;
        let buf_off = row_idx.saturating_mul(chunk_bytes);
        on_row(dst_addr, buf_off, chunk_bytes)?;
        if row_idx + 1 < outer {
            netcdf_core::advance_row_major_coords(&mut coords, &slab_shape[..split]);
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared classic strided row reader"
)]
fn read_strided_rows_be<R: Read + Seek>(
    src: &mut R,
    base_addr: u64,
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
    elem_u64: u64,
    elem_size: usize,
    out: &mut [u8],
) -> Result<()> {
    access_strided_rows_be(
        full_shape.len(),
        base_addr,
        full_shape,
        origin,
        slab_shape,
        elem_u64,
        elem_size,
        |addr, buf_off, row_bytes| {
            src.seek(SeekFrom::Start(addr))?;
            src.read_exact(&mut out[buf_off..buf_off + row_bytes])?;
            Ok(())
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared classic strided row writer"
)]
fn write_strided_rows_be<W: Write + Seek>(
    dst: &mut W,
    base_addr: u64,
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
    elem_u64: u64,
    elem_size: usize,
    bytes: &[u8],
) -> Result<()> {
    access_strided_rows_be(
        full_shape.len(),
        base_addr,
        full_shape,
        origin,
        slab_shape,
        elem_u64,
        elem_size,
        |addr, buf_off, row_bytes| {
            dst.seek(SeekFrom::Start(addr))?;
            dst.write_all(&bytes[buf_off..buf_off + row_bytes])?;
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reopen_classic_file_rejects_identity_mismatch_and_releases_lease() {
        let dir = tempfile::tempdir().unwrap();
        let path_a = dir.path().join("a.nc");
        let path_b = dir.path().join("b.nc");
        std::fs::write(&path_a, b"aaaa").unwrap();
        std::fs::write(&path_b, b"bbbb").unwrap();

        let id_a = file_id_from_file(&File::open(&path_a).unwrap(), Some(&path_a)).unwrap();
        let lease_a = global_registry()
            .acquire(id_a.clone(), AccessMode::Write, "a.nc")
            .unwrap();

        let Err(err) = reopen_classic_file(
            &path_b,
            ClassicReopen::AttachReplaced {
                lease: lease_a,
                locking_mode: FileLockingMode::None,
            },
        ) else {
            panic!("expected identity mismatch error");
        };
        assert!(matches!(
            err,
            Error::Guard(GuardError::FileModifiedExternally { .. })
        ));

        let reacquired = global_registry()
            .acquire(id_a, AccessMode::Write, "a.nc")
            .expect("lease must be dropped when reopen identity mismatches");
        drop(reacquired);
    }

    #[test]
    fn reopen_classic_file_lock_failure_releases_lease() {
        use io_guard::locking::{try_lock_file_nb, unlock_file};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("contended.nc");
        std::fs::write(&path, b"data").unwrap();

        let holder = open_read_write_shared(&path).unwrap();
        try_lock_file_nb(&holder, true).unwrap();
        let id = file_id_from_file(&holder, Some(&path)).unwrap();
        let lease = global_registry()
            .acquire(id.clone(), AccessMode::Write, "contended.nc")
            .unwrap();

        let Err(err) = reopen_classic_file(
            &path,
            ClassicReopen::AttachReplaced {
                lease,
                locking_mode: FileLockingMode::AdvisoryExclusive,
            },
        ) else {
            panic!("expected lock contention error");
        };
        assert!(matches!(err, Error::Guard(GuardError::LockFailed { .. })));

        let reacquired = global_registry()
            .acquire(id, AccessMode::Write, "contended.nc")
            .expect("lease must be dropped when lock re-acquisition fails");
        drop(reacquired);
        unlock_file(&holder);
    }

    #[test]
    fn access_strided_rows_be_coalesces_trailing_full_axes() {
        let mut calls = Vec::new();
        access_strided_rows_be(
            3,
            1000,
            &[4, 5, 6],
            &[1, 0, 0],
            &[2, 5, 6],
            4,
            4,
            |addr, buf_off, len| {
                calls.push((addr, buf_off, len));
                Ok(())
            },
        )
        .unwrap();
        // [1..3, 0..5, 0..6] is one contiguous 60-element (240-byte) slab starting at 1000 + 30*4.
        assert_eq!(calls, vec![(1120, 0, 240)]);

        let mut partial_calls = Vec::new();
        access_strided_rows_be(
            3,
            1000,
            &[4, 5, 6],
            &[0, 2, 0],
            &[2, 2, 6],
            4,
            4,
            |addr, buf_off, len| {
                partial_calls.push((addr, buf_off, len));
                Ok(())
            },
        )
        .unwrap();
        // Trailing axis 2 is full (0..6), so axis 1..2 (2*6 = 12 elems = 48 bytes) coalesces per outer idx.
        assert_eq!(
            partial_calls,
            vec![(1000 + 12 * 4, 0, 48), (1000 + 42 * 4, 48, 48)]
        );
    }
}
