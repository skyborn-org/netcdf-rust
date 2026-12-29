# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `netcdf-rust` (for example a crash, out-of-bounds read, or unbounded allocation triggered by malformed NetCDF/HDF5 input), please report it privately via GitHub Security Advisories on `skyborn-org/netcdf-rust` rather than opening a public issue.

## Concurrency & Storage Safety Boundaries

Lock-free parallel reads in `netcdf-rust` assume each opened handle reads an **immutable file snapshot**. To update datasets while readers run in parallel, write the new file to a temporary path on the same filesystem and publish it with an atomic rename rather than truncating or overwriting in place.

### `mmap` vs Positional Reads (`NcStorageMode::Auto`)

- On Linux (`fstatfs` `f_type`), macOS (`fstatfs` `f_fstypename`), and Windows (UNC prefix check and `GetDriveTypeW`), `netcdf-rust` classifies the backing filesystem as `local`, `network` (NFS, Lustre, GPFS, BeeGFS, CephFS, CIFS/SMB, 9P, AFS, OCFS2, GFS2, OrangeFS), `fuse` (FUSE, sshfs, macFUSE), or `unknown`.
- `NcStorageMode::Auto` (the default) selects stateless positional I/O (`FileStorage`, using `pread` on Unix and `seek_read` on Windows) to prevent uncatchable `SIGBUS` process crashes if a file on a network, FUSE, or local filesystem is truncated or disconnected externally.
- Explicit opt-in via `storage_mode="mmap"` (`NcStorageMode::Mmap`) is reserved for callers who guarantee the mapped file will not be truncated, overwritten in place, or unmounted while open. Rust's memory safety cannot intercept OS `SIGBUS` signals.
- Diagnostic getters (`storage_kind()` / `storage_mode`, `filesystem_kind()`, and `file_locking_mode()` / `file_locking`) expose the resolved backend and classification.

### In-Process Reader/Writer Isolation

- A process-local `FileAccessRegistry` (shared across `Hdf5File`, `NcFile`, `Hdf5Appender`, `Nc4Appender`, and path-based streaming writers via `io-guard`) tracks active reader reference counts and exclusive writer leases keyed by canonical file identity (`(dev, ino)` on Unix, `(volume_serial, file_index)` or normalized path fallback on Windows).
- Multiple concurrent readers on the same canonical file are allowed.
- Opening an in-place writer or path-based overwrite writer while any reader or writer is active on the same file (including through symlinks or hardlinks) fails fast with `GuardError::ConcurrentAccess` without truncating or modifying the file. Likewise, opening a reader while an in-process writer is active fails fast.
- Leases are acquired once at `open` and released automatically on `Drop`, `finish()`, or Python `close()` (zero per-chunk overhead).
- Isolation is **in-process only**; cross-process coordination requires atomic rename or opt-in advisory locking.

### External Snapshot-Drift Guard

- Each positional file reader captures `(dev, ino, size, mtime)` from the open handle metadata at open time.
- On unexpected EOF / short reads or bounds-check failures, the reader re-checks metadata and raises `GuardError::FileModifiedExternally` (mapped to `OSError` in Python) instead of silently returning partial or stale data.
- Passing `strict_snapshot=True` (`NcOpenOptions::with_strict_snapshot(true)`) verifies snapshot metadata before every positional read at the cost of one `fstat` per read call.

### HPC Lockless Reads, SWMR Policy, and Transient Retries

- Read-only opens default to `FileLockingMode::None`, issuing zero `flock` / `LockFileEx` syscalls on parallel filesystems where advisory locking stalls or fails.
- When callers leave locking unset, `HDF5_USE_FILE_LOCKING` is honored: `FALSE` maps to `None`, `TRUE` maps to `AdvisoryShared` (readers) or `AdvisoryExclusive` (writers), and `BEST_EFFORT` maps to `BestEffort` (falling back silently on `ENOLCK` / `EOPNOTSUPP` / `ENOTSUP` / `ENOSYS`).
- `ConsistencyPolicy` (`Ignore`, `Warn`, `Error`, `Retry`) controls reader handling when HDF5 superblock v2/v3 `consistency_flags` signals an active writer (`0x01`) or SWMR write mode (`0x04`).
- `IoRetryPolicy` provides bounded exponential backoff for transient `EINTR` (always retried up to a safety cap), `EAGAIN` / `EWOULDBLOCK`, and opt-in NFS `ESTALE` (including handle reopen when opened by path).

### Deterministic `NC_NOFILL` / Unwritten Chunk Semantics

- When writers create datasets with `NcFillMode::NoFill` (`H5D_FILL_TIME_NEVER`), prefill write passes are skipped on disk.
- When reading sparse or unwritten chunks, `netcdf-rust` deterministically zero-initializes the output buffer and stamps the dataset's declared fill value (when present and evenly tiling the element buffer), avoiding uninitialized memory exposure. Note that this differs from `libhdf5` if a caller relies on undefined contents inside unwritten `H5D_FILL_TIME_NEVER` allocations.

## Verifying Release Artifacts

Official release wheels and `SHA256SUMS.txt` published by [`.github/workflows/build-wheels.yml`](.github/workflows/build-wheels.yml) include SLSA build provenance attestations. You can verify any downloaded wheel or checksum file using the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify <wheel-file>.whl --repo skyborn-org/netcdf-rust
gh attestation verify SHA256SUMS.txt --repo skyborn-org/netcdf-rust
```

To also verify local checksums against the attested `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```
