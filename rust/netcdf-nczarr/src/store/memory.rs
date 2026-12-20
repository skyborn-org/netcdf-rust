//! Thread-safe in-memory [`ZarrStore`] backed by a sorted `BTreeMap`.

use crate::error::{Error, Result};
use crate::key::{validate_store_key, validate_store_prefix};
use crate::store::{ByteRange, ZarrStore};
use std::collections::BTreeMap;
use std::sync::RwLock;

/// In-memory key-value store useful for testing, virtual staging, and round-trip checks.
#[derive(Debug, Default)]
pub struct MemoryStore {
    entries: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_map(map: BTreeMap<String, Vec<u8>>) -> Result<Self> {
        for key in map.keys() {
            validate_store_key(key)?;
        }
        Ok(Self {
            entries: RwLock::new(map),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ZarrStore for MemoryStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        Ok(guard.get(&valid).cloned())
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        let Some(data) = guard.get(&valid) else {
            return Ok(None);
        };
        let (start, end) = range.resolve(data.len() as u64)?;
        let s = usize::try_from(start)
            .map_err(|_| Error::InvalidShape("range start exceeds usize".into()))?;
        let e = usize::try_from(end)
            .map_err(|_| Error::InvalidShape("range end exceeds usize".into()))?;
        Ok(Some(data[s..e].to_vec()))
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        let valid = validate_store_key(key)?;
        let mut guard = self
            .entries
            .write()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        guard.insert(valid, value.to_vec());
        Ok(())
    }

    fn delete(&self, key: &str) -> Result<()> {
        let valid = validate_store_key(key)?;
        let mut guard = self
            .entries
            .write()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        guard.remove(&valid);
        Ok(())
    }

    fn exists(&self, key: &str) -> Result<bool> {
        let valid = validate_store_key(key)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        Ok(guard.contains_key(&valid))
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let norm = validate_store_prefix(prefix)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| Error::InvalidArgument("memory store lock poisoned".into()))?;
        let out = guard
            .keys()
            .filter(|k| {
                norm.is_empty()
                    || *k == &norm
                    || k.strip_prefix(&norm)
                        .is_some_and(|rest| rest.starts_with('/'))
            })
            .cloned()
            .collect();
        Ok(out)
    }
}
