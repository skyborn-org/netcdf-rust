//! Pure-Rust TAR archive reader (USTAR, PAX `x`/`g`, and GNU LongName `L`).
//!
//! Uncompressed `.tar` archives expose zero-copy [`SubRangeStorage`] views over
//! member payloads. Compressed streams (`.tar.gz`, `.tar.zst`) reuse the exact
//! same header parser with bounded streaming reads.

use std::io::{self, Read};
use std::sync::Arc;

use hdf5_reader::storage::{BytesStorage, DynStorage};

use super::{
    is_netcdf_member_name, read_up_to, select_archive_member, validate_member_name,
    ArchiveMemberInfo, SubRangeStorage, DEFAULT_MAX_ARCHIVE_ENTRIES, TAR_STREAM_BUDGET_FACTOR,
};
use crate::error::{Error, Result};

const TAR_BLOCK_SIZE: usize = 512;
const MAX_TAR_EXT_HEADER_BYTES: usize = 1024 * 1024;

/// Return `true` when `block` starts with a valid USTAR/GNU tar header and checksum.
pub fn is_tar_header_bytes(block: &[u8]) -> bool {
    if block.len() < TAR_BLOCK_SIZE {
        return false;
    }
    let magic = &block[257..263];
    if magic != b"ustar\0" && magic != b"ustar " {
        return false;
    }
    verify_checksum(block)
}

fn verify_checksum(block: &[u8]) -> bool {
    let Ok(expected) = parse_octal(&block[148..156]) else {
        return false;
    };
    let mut unsigned_sum: u64 = 0;
    let mut signed_sum: i64 = 0;
    for (idx, &byte) in block[..TAR_BLOCK_SIZE].iter().enumerate() {
        let effective = if (148..156).contains(&idx) {
            b' '
        } else {
            byte
        };
        unsigned_sum += u64::from(effective);
        signed_sum += i64::from(i8::from_ne_bytes([effective]));
    }
    expected == unsigned_sum || u64::try_from(signed_sum).is_ok_and(|s| s == expected)
}

fn parse_octal(field: &[u8]) -> Result<u64> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let trimmed = field[..end]
        .iter()
        .copied()
        .skip_while(|&b| b == b' ')
        .collect::<Vec<_>>();
    let end_trimmed = trimmed
        .iter()
        .rposition(|&b| b != b' ')
        .map_or(0, |i| i + 1);
    let digits = &trimmed[..end_trimmed];
    if digits.is_empty() {
        return Ok(0);
    }
    let mut acc = 0u64;
    for &b in digits {
        if !(b'0'..=b'7').contains(&b) {
            return Err(Error::InvalidData(
                "invalid octal digit in TAR header".into(),
            ));
        }
        acc = acc
            .checked_mul(8)
            .and_then(|v| v.checked_add(u64::from(b - b'0')))
            .ok_or_else(|| Error::InvalidData("TAR octal field overflow".into()))?;
    }
    Ok(acc)
}

fn parse_tar_size(field: &[u8]) -> Result<u64> {
    if field.len() == 12 && (field[0] & 0x80) != 0 {
        if (field[0] & 0x40) != 0 {
            return Err(Error::InvalidData("negative GNU base-256 TAR size".into()));
        }
        let mut acc = u64::from(field[0] & 0x3f);
        for &b in &field[1..] {
            acc = acc
                .checked_shl(8)
                .and_then(|v| v.checked_add(u64::from(b)))
                .ok_or_else(|| Error::InvalidData("GNU base-256 TAR size overflow".into()))?;
        }
        return Ok(acc);
    }
    parse_octal(field)
}

fn trim_nul_str(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = std::str::from_utf8(&bytes[..end])
        .map_err(|_| Error::InvalidData("TAR header path is not valid UTF-8".into()))?;
    Ok(text.to_string())
}

fn pad_tar_size(size: u64) -> Result<u64> {
    let rem = size % (TAR_BLOCK_SIZE as u64);
    if rem == 0 {
        Ok(size)
    } else {
        size.checked_add((TAR_BLOCK_SIZE as u64) - rem)
            .ok_or_else(|| Error::InvalidData("TAR padded entry size overflow".into()))
    }
}

#[derive(Default)]
struct PaxOverrides {
    path: Option<String>,
    size: Option<u64>,
}

fn parse_pax_records(data: &[u8], out: &mut PaxOverrides) -> Result<()> {
    let mut pos = 0usize;
    while pos < data.len() {
        let Some(sp_rel) = data[pos..].iter().position(|&b| b == b' ') else {
            return Err(Error::InvalidData(
                "malformed PAX extended header record".into(),
            ));
        };
        let len_str = std::str::from_utf8(&data[pos..pos + sp_rel])
            .map_err(|_| Error::InvalidData("invalid UTF-8 in PAX record length".into()))?;
        let rec_len: usize = len_str
            .parse()
            .map_err(|_| Error::InvalidData("invalid integer in PAX record length".into()))?;
        let rec_end = pos
            .checked_add(rec_len)
            .ok_or_else(|| Error::InvalidData("PAX record length overflow".into()))?;
        if rec_len == 0 || rec_end > data.len() || rec_end <= pos + sp_rel + 1 {
            return Err(Error::InvalidData(
                "PAX record extends past header payload".into(),
            ));
        }
        let body = &data[pos + sp_rel + 1..rec_end];
        let body = body.strip_suffix(b"\n").unwrap_or(body);
        if let Some(eq_rel) = body.iter().position(|&b| b == b'=') {
            let key = std::str::from_utf8(&body[..eq_rel])
                .map_err(|_| Error::InvalidData("invalid UTF-8 in PAX key".into()))?;
            let val = std::str::from_utf8(&body[eq_rel + 1..])
                .map_err(|_| Error::InvalidData("invalid UTF-8 in PAX value".into()))?;
            match key {
                "path" => out.path = Some(val.to_string()),
                "size" => {
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|_| Error::InvalidData("invalid integer in PAX size".into()))?;
                    out.size = Some(parsed);
                }
                _ => {}
            }
        }
        pos = rec_end;
    }
    Ok(())
}

enum TarAction {
    Eof,
    LoadExt {
        kind: ExtKind,
        size: u64,
        padded: u64,
    },
    SkipPayload {
        padded: u64,
    },
    Regular {
        name: String,
        size: u64,
        padded: u64,
    },
    Disallowed {
        name: String,
        kind: &'static str,
        padded: u64,
    },
}

enum ExtKind {
    PaxLocal,
    PaxGlobal,
    GnuLongName,
}

#[derive(Default)]
struct TarHeaderCursor {
    pax_global: PaxOverrides,
    pax_local: PaxOverrides,
    gnu_long_name: Option<String>,
    entries_seen: usize,
}

impl TarHeaderCursor {
    fn step_header(&mut self, block: &[u8]) -> Result<TarAction> {
        if block.iter().all(|&b| b == 0) {
            return Ok(TarAction::Eof);
        }
        if !verify_checksum(block) {
            return Err(Error::InvalidData("TAR header checksum mismatch".into()));
        }
        self.entries_seen = self
            .entries_seen
            .checked_add(1)
            .ok_or_else(|| Error::InvalidData("TAR entry counter overflow".into()))?;
        if self.entries_seen > DEFAULT_MAX_ARCHIVE_ENTRIES {
            return Err(Error::InvalidData(format!(
                "TAR entry count exceeds limit ({DEFAULT_MAX_ARCHIVE_ENTRIES})"
            )));
        }

        let raw_size = parse_tar_size(&block[124..136])?;
        let typeflag = block[156];
        match typeflag {
            b'x' | b'g' | b'L' => {
                if raw_size > u64::try_from(MAX_TAR_EXT_HEADER_BYTES).unwrap_or(u64::MAX) {
                    return Err(Error::InvalidData(
                        "TAR extended header exceeds safety limit".into(),
                    ));
                }
                let kind = match typeflag {
                    b'x' => ExtKind::PaxLocal,
                    b'g' => ExtKind::PaxGlobal,
                    _ => ExtKind::GnuLongName,
                };
                return Ok(TarAction::LoadExt {
                    kind,
                    size: raw_size,
                    padded: pad_tar_size(raw_size)?,
                });
            }
            b'5' | b'V' => {
                // Consume local PAX/GNU overrides attached to directory or volume headers so they
                // cannot leak onto the following regular entry.
                self.pax_local = PaxOverrides::default();
                self.gnu_long_name = None;
                return Ok(TarAction::SkipPayload {
                    padded: pad_tar_size(raw_size)?,
                });
            }
            b'K' => {
                return Ok(TarAction::SkipPayload {
                    padded: pad_tar_size(raw_size)?,
                });
            }
            _ => {}
        }

        let pax_local = std::mem::take(&mut self.pax_local);
        let gnu_name = self.gnu_long_name.take();
        let size = pax_local.size.or(self.pax_global.size).unwrap_or(raw_size);
        let padded = pad_tar_size(size)?;

        let raw_name = if let Some(p) = pax_local.path {
            p
        } else if let Some(p) = gnu_name {
            p
        } else if let Some(global_p) = &self.pax_global.path {
            global_p.clone()
        } else {
            let name_part = trim_nul_str(&block[..100])?;
            let prefix_part = if &block[257..263] == b"ustar\0" || &block[257..263] == b"ustar " {
                trim_nul_str(&block[345..500])?
            } else {
                String::new()
            };
            if !prefix_part.is_empty() {
                format!("{prefix_part}/{name_part}")
            } else {
                name_part
            }
        };

        if typeflag == b'0' || typeflag == 0 {
            let name = validate_member_name(&raw_name)?;
            Ok(TarAction::Regular { name, size, padded })
        } else {
            let kind = match typeflag {
                b'1' => "hardlink",
                b'2' => "symlink",
                b'3' => "char device",
                b'4' => "block device",
                b'6' => "FIFO",
                _ => "non-regular entry",
            };
            let name = raw_name.strip_prefix("./").unwrap_or(&raw_name).to_string();
            Ok(TarAction::Disallowed { name, kind, padded })
        }
    }

    fn apply_ext(&mut self, kind: ExtKind, payload: &[u8]) -> Result<()> {
        match kind {
            ExtKind::PaxLocal => parse_pax_records(payload, &mut self.pax_local),
            ExtKind::PaxGlobal => parse_pax_records(payload, &mut self.pax_global),
            ExtKind::GnuLongName => {
                let name = trim_nul_str(payload)?;
                self.gnu_long_name = Some(name);
                Ok(())
            }
        }
    }
}

/// Scan an uncompressed TAR archive via random-access `Storage` without reading payloads.
fn scan_tar_storage(storage: &DynStorage) -> Result<Vec<ArchiveMemberInfo>> {
    let total = storage.len();
    let mut cursor = TarHeaderCursor::default();
    let mut pos = 0u64;
    let mut block = [0u8; TAR_BLOCK_SIZE];
    let mut members = Vec::new();

    while pos
        .checked_add(TAR_BLOCK_SIZE as u64)
        .is_some_and(|e| e <= total)
    {
        storage.read_range_into(pos, &mut block)?;
        pos += TAR_BLOCK_SIZE as u64;
        match cursor.step_header(&block)? {
            TarAction::Eof => break,
            TarAction::LoadExt { kind, size, padded } => {
                let len = usize::try_from(size)
                    .map_err(|_| Error::InvalidData("TAR extended header exceeds usize".into()))?;
                let payload = storage.read_range(pos, len)?;
                cursor.apply_ext(kind, payload.as_ref())?;
                pos = advance_offset(pos, padded, total)?;
            }
            TarAction::SkipPayload { padded } | TarAction::Disallowed { padded, .. } => {
                pos = advance_offset(pos, padded, total)?;
            }
            TarAction::Regular { name, size, padded } => {
                let data_end = pos
                    .checked_add(size)
                    .ok_or_else(|| Error::InvalidData("TAR member byte range overflow".into()))?;
                if data_end > total {
                    return Err(Error::InvalidData(format!(
                        "TAR member '{name}' extends past EOF"
                    )));
                }
                members.push(ArchiveMemberInfo {
                    name,
                    size: Some(size),
                    compressed_size: None,
                    method: "tar".to_string(),
                    data_offset: Some(pos),
                    is_zero_copy: true,
                });
                pos = advance_offset(pos, padded, total)?;
            }
        }
    }
    Ok(members)
}

fn advance_offset(pos: u64, delta: u64, total: u64) -> Result<u64> {
    let next = pos
        .checked_add(delta)
        .ok_or_else(|| Error::InvalidData("TAR cursor offset overflow".into()))?;
    if next > total {
        return Err(Error::InvalidData("TAR entry extends past EOF".into()));
    }
    Ok(next)
}

/// List selectable regular members in an uncompressed TAR archive.
pub fn list_tar_members(storage: &DynStorage, _max_bytes: usize) -> Result<Vec<ArchiveMemberInfo>> {
    scan_tar_storage(storage)
}

/// Open a member from an uncompressed TAR archive as a zero-copy [`SubRangeStorage`].
pub fn open_tar_member_storage(
    storage: DynStorage,
    member: Option<&str>,
    _max_bytes: usize,
) -> Result<DynStorage> {
    let members = scan_tar_storage(&storage)?;
    let selected = select_archive_member(&members, member)?;
    let offset = selected
        .data_offset
        .ok_or_else(|| Error::InvalidData("TAR member missing byte offset".into()))?;
    let size = selected
        .size
        .ok_or_else(|| Error::InvalidData("TAR member missing byte size".into()))?;
    let view = SubRangeStorage::new(storage, offset, size)?;
    Ok(Arc::new(view))
}

fn read_block_or_eof<R: Read>(reader: &mut R, block: &mut [u8; TAR_BLOCK_SIZE]) -> Result<bool> {
    let filled = read_up_to(reader, block)?;
    if filled == 0 {
        Ok(false)
    } else if filled < TAR_BLOCK_SIZE {
        Err(Error::InvalidData("truncated TAR header block".into()))
    } else {
        Ok(true)
    }
}

fn skip_stream_bytes<R: Read>(
    reader: &mut R,
    count: u64,
    total_read: &mut u64,
    max_total: u64,
) -> Result<()> {
    let next = total_read
        .checked_add(count)
        .ok_or_else(|| Error::InvalidData("TAR stream byte counter overflow".into()))?;
    if next > max_total {
        return Err(Error::InvalidData(format!(
            "compressed TAR stream exceeded safety limit ({max_total} bytes)"
        )));
    }
    let copied = io::copy(&mut reader.take(count), &mut io::sink()).map_err(Error::Io)?;
    if copied != count {
        return Err(Error::InvalidData("truncated TAR entry payload".into()));
    }
    *total_read = next;
    Ok(())
}

fn read_stream_exact_bounded<R: Read>(
    reader: &mut R,
    size: u64,
    total_read: &mut u64,
    max_total: u64,
    max_member: usize,
) -> Result<Vec<u8>> {
    if size > u64::try_from(max_member).unwrap_or(u64::MAX) {
        return Err(Error::InvalidData(format!(
            "TAR member size ({size} bytes) exceeds max archive limit ({max_member} bytes)"
        )));
    }
    let next = total_read
        .checked_add(size)
        .ok_or_else(|| Error::InvalidData("TAR stream byte counter overflow".into()))?;
    if next > max_total {
        return Err(Error::InvalidData(format!(
            "compressed TAR stream exceeded safety limit ({max_total} bytes)"
        )));
    }
    let mut buf = Vec::new();
    reader.take(size).read_to_end(&mut buf).map_err(Error::Io)?;
    if buf.len() as u64 != size {
        return Err(Error::InvalidData("truncated TAR entry payload".into()));
    }
    *total_read = next;
    Ok(buf)
}

/// Stream-scan a compressed TAR stream while enforcing a bounded total decompressed budget.
fn walk_tar_stream<R: Read>(
    reader: &mut R,
    requested: Option<&str>,
    max_member_bytes: usize,
    capture_data: bool,
) -> Result<(Vec<ArchiveMemberInfo>, Option<Vec<u8>>)> {
    let mut cursor = TarHeaderCursor::default();
    let mut block = [0u8; TAR_BLOCK_SIZE];
    let mut total_read = 0u64;
    let max_total = u64::try_from(max_member_bytes)
        .unwrap_or(u64::MAX)
        .saturating_mul(TAR_STREAM_BUDGET_FACTOR);
    let wanted = match requested {
        Some(name) => Some(validate_member_name(name)?),
        None => None,
    };
    let mut members = Vec::new();
    let mut captured: Option<Vec<u8>> = None;
    let mut nc_count = 0usize;

    while read_block_or_eof(reader, &mut block)? {
        total_read = total_read.saturating_add(TAR_BLOCK_SIZE as u64);
        match cursor.step_header(&block)? {
            TarAction::Eof => break,
            TarAction::LoadExt { kind, size, padded } => {
                let ext = read_stream_exact_bounded(
                    reader,
                    size,
                    &mut total_read,
                    max_total,
                    MAX_TAR_EXT_HEADER_BYTES,
                )?;
                cursor.apply_ext(kind, &ext)?;
                skip_stream_bytes(reader, padded - size, &mut total_read, max_total)?;
            }
            TarAction::SkipPayload { padded } => {
                skip_stream_bytes(reader, padded, &mut total_read, max_total)?;
            }
            TarAction::Disallowed { name, kind, padded } => {
                if wanted.as_deref().is_some_and(|w| w == name) {
                    return Err(Error::InvalidData(format!(
                        "refusing to open TAR {kind} member '{name}'"
                    )));
                }
                skip_stream_bytes(reader, padded, &mut total_read, max_total)?;
            }
            TarAction::Regular { name, size, padded } => {
                members.push(ArchiveMemberInfo {
                    name: name.clone(),
                    size: Some(size),
                    compressed_size: None,
                    method: "tar".to_string(),
                    data_offset: None,
                    is_zero_copy: false,
                });
                let is_wanted = wanted.as_deref() == Some(name.as_str());
                let is_nc = is_netcdf_member_name(&name);
                if wanted.is_none() && is_nc {
                    nc_count += 1;
                }
                let within_member_limit =
                    size <= u64::try_from(max_member_bytes).unwrap_or(u64::MAX);
                let should_capture = capture_data
                    && (is_wanted
                        || (wanted.is_none()
                            && ((is_nc && nc_count == 1)
                                || (!is_nc
                                    && nc_count == 0
                                    && members.len() == 1
                                    && within_member_limit))));
                let should_clear = capture_data
                    && wanted.is_none()
                    && ((is_nc && nc_count == 2) || (nc_count == 0 && members.len() == 2));
                if should_capture {
                    let bytes = read_stream_exact_bounded(
                        reader,
                        size,
                        &mut total_read,
                        max_total,
                        max_member_bytes,
                    )?;
                    skip_stream_bytes(reader, padded - size, &mut total_read, max_total)?;
                    if is_wanted {
                        return Ok((members, Some(bytes)));
                    }
                    captured = Some(bytes);
                } else {
                    if should_clear {
                        captured = None;
                    }
                    skip_stream_bytes(reader, padded, &mut total_read, max_total)?;
                }
            }
        }
    }
    Ok((members, captured))
}

/// List regular members in a streaming (compressed) TAR reader.
pub fn list_tar_stream_members<R: Read>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Vec<ArchiveMemberInfo>> {
    let (members, _) = walk_tar_stream(reader, None, max_bytes, false)?;
    Ok(members)
}

/// Extract the requested or uniquely auto-selected member from a streaming TAR reader.
pub fn open_tar_stream_member_storage<R: Read>(
    reader: &mut R,
    member: Option<&str>,
    max_bytes: usize,
) -> Result<DynStorage> {
    let (members, captured) = walk_tar_stream(reader, member, max_bytes, true)?;
    let selected = select_archive_member(&members, member)?;
    let Some(bytes) = captured else {
        if let Some(size) = selected
            .size
            .filter(|&s| s > u64::try_from(max_bytes).unwrap_or(u64::MAX))
        {
            return Err(Error::InvalidData(format!(
                "TAR member size ({size} bytes) exceeds max archive limit ({max_bytes} bytes)"
            )));
        }
        return Err(Error::InvalidData(format!(
            "TAR archive contains multiple members ({}); specify member='{}' explicitly",
            members.len(),
            selected.name
        )));
    };
    Ok(Arc::new(BytesStorage::new(bytes)))
}
