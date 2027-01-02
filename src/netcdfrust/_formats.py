"""Canonical NetCDF, HDF5, HDF4, and archive format registry.

Keep this module free of heavy imports (``numpy``, ``xarray``, ``asyncio``,
``urllib``, ``fsspec``, ``obstore``) so ``import netcdfrust`` and lazy startup
paths remain lightweight.
"""

from __future__ import annotations

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".he5", ".hdf", ".hdf4"}
)

COMPRESSED_SUFFIXES: tuple[str, ...] = (
    ".nc.gz",
    ".nc4.gz",
    ".cdf.gz",
    ".h5.gz",
    ".hdf5.gz",
    ".hdf.gz",
    ".hdf4.gz",
    ".nc.zst",
    ".nc4.zst",
    ".cdf.zst",
    ".h5.zst",
    ".hdf5.zst",
    ".hdf.zst",
    ".hdf4.zst",
)

ARCHIVE_SUFFIXES: tuple[str, ...] = (".tar.gz", ".tgz", ".tar.zst", ".tzst", ".zip", ".tar")

CDF_MAGICS: tuple[bytes, ...] = (b"CDF\x01", b"CDF\x02", b"CDF\x05")
HDF4_MAGIC: bytes = b"\x0e\x03\x13\x01"
HDF5_MAGIC: bytes = b"\x89HDF\r\n\x1a\n"
GZIP_MAGIC: bytes = b"\x1f\x8b"
ZSTD_MAGIC: bytes = b"\x28\xb5\x2f\xfd"
ZIP_MAGICS: tuple[bytes, ...] = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def is_netcdf_magic(head: bytes) -> bool:
    """Return ``True`` if ``head`` starts with a NetCDF-3/CDF-5, HDF4, or HDF5 magic header."""
    return (len(head) >= 4 and (head[:4] in CDF_MAGICS or head[:4] == HDF4_MAGIC)) or (
        len(head) >= 8 and head[:8] == HDF5_MAGIC
    )


def is_archive_magic(head: bytes) -> bool:
    """Return ``True`` if ``head`` starts with a supported compressed or archive container header."""
    if len(head) >= 2 and head[:2] == GZIP_MAGIC:
        return True
    if len(head) >= 4 and (head[:4] == ZSTD_MAGIC or head[:4] in ZIP_MAGICS):
        return True
    if len(head) >= 263 and head[257:263] in (b"ustar\x00", b"ustar "):
        return True
    return False


def is_supported_magic(head: bytes) -> bool:
    """Return ``True`` if ``head`` matches any supported NetCDF/HDF or archive magic header."""
    return is_netcdf_magic(head) or is_archive_magic(head)
