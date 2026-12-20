//! Local filesystem directory store with path-traversal protection and atomic writes.

use crate::error::{Error, Result};
use crate::key::{validate_store_key, validate_store_prefix};
use crate::store::{ByteRange, ZarrStore};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::time::Duration;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn replace_file_with_retry(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
    #[cfg(windows)]
    {
        const MAX_RETRIES: u32 = 8;
        let mut delay_ms = 5u64;
        for attempt in 0..=MAX_RETRIES {
            match fs::rename(src, dst) {
                Ok(()) => return Ok(()),
                Err(err)
                    if attempt < MAX_RETRIES
                        && matches!(err.raw_os_error(), Some(5 | 32 | 33 | 183)) =>
                {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms.saturating_mul(2)).min(200);
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!()
    }
}

/// Directory-backed [`ZarrStore`] supporting positional range reads and atomic `put`.
#[derive(Debug, Clone)]
pub struct DirectoryStore {
    root: PathBuf,
}

impl DirectoryStore {
    /// Open an existing directory store.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let path = root.as_ref().to_path_buf();
        if !path.is_dir() {
            return Err(Error::NotFound(format!(
                "store directory does not exist: {}",
                path.display()
            )));
        }
        Ok(Self { root: path })
    }

    /// Create (if needed) and open a directory store.
    pub fn create(root: impl AsRef<Path>) -> Result<Self> {
        let path = root.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        Ok(Self { root: path })
    }

    /// Return the store root directory path.
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve_key(&self, key: &str) -> Result<PathBuf> {
        let valid = validate_store_key(key)?;
        let mut full = self.root.clone();
        for seg in valid.split('/') {
            full.push(seg);
        }
        Ok(full)
    }
}

impl ZarrStore for DirectoryStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let path = self.resolve_key(key)?;
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
            Err(err) => Err(Error::Io(err)),
        }
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        let path = self.resolve_key(key)?;
        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(Error::Io(err)),
        };
        let total_len = file.metadata()?.len();
        let (start, end) = range.resolve(total_len)?;
        let span = usize::try_from(end - start)
            .map_err(|_| Error::InvalidShape("byte range span exceeds usize".into()))?;
        let mut buf = vec![0u8; span];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut buf)?;
        Ok(Some(buf))
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        let path = self.resolve_key(key)?;
        let parent = path
            .parent()
            .ok_or_else(|| Error::InvalidKey(format!("key has no parent directory: '{key}'")))?;
        fs::create_dir_all(parent)?;
        let nonce = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_name = format!(".nczarr_tmp_{pid}_{nonce}");
        let tmp_path = parent.join(tmp_name);
        let write_result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp_path)?;
            file.write_all(value)?;
            file.sync_data()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        if let Err(err) = replace_file_with_retry(&tmp_path, &path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        Ok(())
    }

    fn delete(&self, key: &str) -> Result<()> {
        let path = self.resolve_key(key)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
            Err(err) => Err(Error::Io(err)),
        }
    }

    fn exists(&self, key: &str) -> Result<bool> {
        let path = self.resolve_key(key)?;
        Ok(path.is_file())
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let norm = validate_store_prefix(prefix)?;
        let start_dir = if norm.is_empty() {
            self.root.clone()
        } else {
            self.resolve_key(&norm)?
        };
        let mut out = Vec::new();
        if start_dir.is_file() {
            out.push(norm);
            return Ok(out);
        }
        if !start_dir.is_dir() {
            return Ok(out);
        }
        walk_dir(&start_dir, &norm, &mut out)?;
        out.sort();
        Ok(out)
    }
}

fn walk_dir(dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name = file_name.to_str().ok_or_else(|| {
            Error::InvalidKey("non-UTF-8 filename encountered in directory store".into())
        })?;
        let key = if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}/{name}")
        };
        let ftype = entry.file_type()?;
        if ftype.is_dir() {
            walk_dir(&entry.path(), &key, out)?;
        } else if ftype.is_file() {
            out.push(key);
        }
    }
    Ok(())
}
