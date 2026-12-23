"""Stateful differential writer fuzzing: netcdfrust vs netCDF4 (netcdf-c).

Generates deterministic seed-driven random sequences of stateful NetCDF
operations (nested groups, unlimited dimension growth/appends, partial and
strided chunk overwrites, attribute add/update/delete/rename storms triggering
compact<->dense/OCHK transitions, object renames, filter/chunk variations, and
close/reopen checkpoints) and executes them concurrently against both
``netcdfrust`` and ``netCDF4``. Every checkpoint performs 4-way cross-reads
(Rust->Rust, Rust->C, C->Rust, C->C) with strict ``f64`` parity
(``rtol=1e-11``, ``atol=1e-12``, ``equal_nan=True``) and optional ``h5stat`` /
``h5debug`` / ``h5repack`` structural validation.
"""

from __future__ import annotations

import os
import pathlib
import random
import shutil
import struct
import subprocess
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import compat

netCDF4 = pytest.importorskip("netCDF4")

HEAVY_STRESS = os.environ.get("NETCDF_RUST_HEAVY_STRESS") == "1"


def _default_seeds() -> list[int]:
    if HEAVY_STRESS:
        return [7, 19, 42, 101, 257, 512, 1337, 2026, 4099, 8191]
    return [7, 42, 1337]


def _run_hdf5_cli_oracle(path: pathlib.Path, scratch: pathlib.Path, *, check_repack: bool = True) -> None:
    h5stat = shutil.which("h5stat")
    if h5stat is not None:
        res = subprocess.run([h5stat, str(path)], check=False, capture_output=True, text=True)
        assert res.returncode == 0 and "HDF5-DIAG" not in res.stderr, (
            f"h5stat failed on {path}: rc={res.returncode} stderr={res.stderr}"
        )

    h5debug = shutil.which("h5debug")
    if h5debug is not None:
        res_sb = subprocess.run([h5debug, str(path)], check=False, capture_output=True, text=True)
        assert res_sb.returncode == 0 and "HDF5-DIAG" not in res_sb.stderr, (
            f"h5debug superblock failed on {path}: rc={res_sb.returncode} stderr={res_sb.stderr}"
        )
        raw = path.read_bytes()
        if len(raw) >= 44 and raw[:8] == b"\x89HDF\r\n\x1a\n" and raw[8] in (2, 3):
            root_addr = struct.unpack("<Q", raw[36:44])[0]
            res_root = subprocess.run(
                [h5debug, str(path), str(root_addr)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert res_root.returncode == 0 and "HDF5-DIAG" not in res_root.stderr, (
                f"h5debug root OHDR failed on {path}: rc={res_root.returncode} stderr={res_root.stderr}"
            )

    h5repack = shutil.which("h5repack")
    if check_repack and h5repack is not None:
        repacked = scratch / f"repacked_{path.name}"
        if repacked.exists():
            repacked.unlink()
        res = subprocess.run(
            [h5repack, str(path), str(repacked)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0 and "HDF5-DIAG" not in res.stderr, (
            f"h5repack failed on {path}: rc={res.returncode} stderr={res.stderr}"
        )


def _normalize_attr(val: Any) -> Any:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").rstrip("\x00")
    if isinstance(val, str):
        return val.rstrip("\x00")
    arr = np.asarray(val)
    if arr.dtype.kind in ("U", "S", "O"):
        if arr.ndim == 0:
            return str(arr.item()).rstrip("\x00")
        return [str(x).rstrip("\x00") for x in arr.ravel().tolist()]
    return arr.astype(np.float64)


def _snapshot_group(grp: Any) -> dict[str, Any]:
    dims = {name: (len(dim), bool(dim.isunlimited())) for name, dim in grp.dimensions.items()}
    attrs = {
        name: _normalize_attr(grp.getncattr(name))
        for name in grp.ncattrs()
        if name != "_FillValue"
    }
    variables: dict[str, dict[str, Any]] = {}
    for vname, var in grp.variables.items():
        raw = np.asarray(var[:])
        if np.ma.isMaskedArray(raw):
            raw = np.ma.filled(raw, np.nan)
        vattrs = {
            aname: _normalize_attr(var.getncattr(aname))
            for aname in var.ncattrs()
            if aname != "_FillValue"
        }
        variables[vname] = {
            "dims": tuple(var.dimensions),
            "shape": tuple(var.shape),
            "dtype": str(var.dtype),
            "values": raw.astype(np.float64) if raw.dtype.kind in ("i", "u", "f") else raw,
            "attrs": vattrs,
        }
    groups = {gname: _snapshot_group(child) for gname, child in grp.groups.items()}
    return {
        "dims": dims,
        "attrs": attrs,
        "vars": variables,
        "groups": groups,
    }


def _read_snapshot(path: pathlib.Path, *, engine: str) -> dict[str, Any]:
    if engine == "rust":
        with compat.Dataset(path, "r") as ds:
            ds.set_auto_maskandscale(False)
            return _snapshot_group(ds)
    with netCDF4.Dataset(path, "r") as ds:
        ds.set_auto_maskandscale(False)
        return _snapshot_group(ds)


def _assert_attr_maps_equal(label: str, lhs: dict[str, Any], rhs: dict[str, Any]) -> None:
    assert sorted(lhs.keys()) == sorted(rhs.keys()), (
        f"attribute keys mismatch at {label}: {sorted(lhs.keys())} vs {sorted(rhs.keys())}"
    )
    for k in lhs:
        lv, rv = lhs[k], rhs[k]
        if isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray):
            np.testing.assert_allclose(
                np.asarray(lv, dtype=np.float64),
                np.asarray(rv, dtype=np.float64),
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"numeric attr mismatch at {label}@{k}",
            )
        else:
            assert lv == rv, f"attr mismatch at {label}@{k}: {lv!r} vs {rv!r}"


def _assert_snapshots_equal(prefix: str, lhs: dict[str, Any], rhs: dict[str, Any]) -> None:
    assert lhs["dims"] == rhs["dims"], f"dims mismatch at {prefix}: {lhs['dims']} vs {rhs['dims']}"
    _assert_attr_maps_equal(prefix, lhs["attrs"], rhs["attrs"])
    assert sorted(lhs["vars"].keys()) == sorted(rhs["vars"].keys()), (
        f"var names mismatch at {prefix}: {sorted(lhs['vars'].keys())} vs {sorted(rhs['vars'].keys())}"
    )
    for vname in lhs["vars"]:
        lv = lhs["vars"][vname]
        rv = rhs["vars"][vname]
        vpath = f"{prefix}/{vname}"
        assert lv["dims"] == rv["dims"], f"var dims mismatch at {vpath}: {lv['dims']} vs {rv['dims']}"
        assert lv["shape"] == rv["shape"], f"var shape mismatch at {vpath}: {lv['shape']} vs {rv['shape']}"
        _assert_attr_maps_equal(vpath, lv["attrs"], rv["attrs"])
        if isinstance(lv["values"], np.ndarray) and lv["values"].dtype.kind == "f":
            np.testing.assert_allclose(
                lv["values"],
                rv["values"],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"value mismatch at {vpath}",
            )
        else:
            np.testing.assert_array_equal(lv["values"], rv["values"])
    assert sorted(lhs["groups"].keys()) == sorted(rhs["groups"].keys()), (
        f"groups mismatch at {prefix}: {sorted(lhs['groups'].keys())} vs {sorted(rhs['groups'].keys())}"
    )
    for gname in lhs["groups"]:
        _assert_snapshots_equal(f"{prefix}/{gname}", lhs["groups"][gname], rhs["groups"][gname])


def _verify_4way_checkpoint(
    rust_path: pathlib.Path,
    c_path: pathlib.Path,
    scratch: pathlib.Path,
    *,
    is_hdf5: bool,
    expect_superblock_v2: bool = False,
    check_repack: bool = False,
) -> None:
    rr = _read_snapshot(rust_path, engine="rust")
    rc = _read_snapshot(rust_path, engine="c")
    cr = _read_snapshot(c_path, engine="rust")
    cc = _read_snapshot(c_path, engine="c")

    _assert_snapshots_equal("rust_file(rust_vs_c)", rr, rc)
    _assert_snapshots_equal("c_file(rust_vs_c)", cr, cc)
    _assert_snapshots_equal("writers(rust_vs_c)", rr, cc)

    if expect_superblock_v2:
        raw = rust_path.read_bytes()
        assert raw[:8] == b"\x89HDF\r\n\x1a\n" and raw[8] == 2, (
            f"expected HDF5 superblock v2, got version={raw[8] if len(raw) > 8 else None}"
        )

    if is_hdf5:
        _run_hdf5_cli_oracle(rust_path, scratch, check_repack=check_repack)


def _rand_f64_array(rng: random.Random, shape: tuple[int, ...]) -> np.ndarray:
    total = int(np.prod(shape))
    vals = [
        float("nan") if rng.randrange(17) == 0 else (rng.randint(-500, 500) * 0.125)
        for _ in range(total)
    ]
    return np.array(vals, dtype=np.float64).reshape(shape)


@pytest.mark.parametrize("seed", _default_seeds())
@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF4"])
def test_stateful_differential_writer_concurrent_parity(
    tmp_path: pathlib.Path,
    seed: int,
    fmt: str,
) -> None:
    rng = random.Random(seed)
    rust_path = tmp_path / f"rust_{fmt}_{seed}.nc"
    c_path = tmp_path / f"c_{fmt}_{seed}.nc"
    is_nc4 = fmt == "NETCDF4"

    nx = rng.randint(4, 8)
    init_t = rng.randint(2, 4)
    x_dim = "x"
    main_var = "tas"
    init_tas = _rand_f64_array(rng, (init_t, nx))
    init_lon = np.linspace(0.0, 360.0, nx, endpoint=False, dtype=np.float64)

    # Initial creation concurrently in both netcdfrust and netCDF4.
    with (
        compat.Dataset(rust_path, "w", format=fmt) as rds,
        netCDF4.Dataset(c_path, "w", format=fmt) as cds,
    ):
        for ds in (rds, cds):
            ds.createDimension("time", None)
            ds.createDimension(x_dim, nx)
            kwargs: dict[str, Any] = {}
            if is_nc4:
                kwargs = {
                    "chunksizes": (2, 2),
                    "zlib": True,
                    "complevel": 3,
                    "shuffle": True,
                    "fletcher32": True,
                }
            vt = ds.createVariable(main_var, "f8", ("time", x_dim), **kwargs)
            vl = ds.createVariable("lon", "f8", (x_dim,))
            vt[:] = init_tas
            vl[:] = init_lon
            ds.setncattr("title", f"diff_seed_{seed}")
            vt.setncattr("units", "K")

    _verify_4way_checkpoint(rust_path, c_path, tmp_path, is_hdf5=is_nc4, check_repack=is_nc4)

    t_len = init_t
    root_attrs = ["title"]
    time_vars = [main_var]
    attr_seq = 0
    extra_seq = 0
    grp_seq = 0
    checkpoints = 6 if HEAVY_STRESS else 4

    for ckpt in range(checkpoints):
        with (
            compat.Dataset(rust_path, "r+") as rds,
            netCDF4.Dataset(c_path, "r+") as cds,
        ):
            # 1. Append along unlimited dimension across all active time-varying vars.
            add_t = rng.randint(1, 3)
            for tv in time_vars:
                slab = _rand_f64_array(rng, (add_t, nx))
                rds.variables[tv][t_len : t_len + add_t, :] = slab
                cds.variables[tv][t_len : t_len + add_t, :] = slab
            t_len += add_t

            # 2. Partial and strided hyperslab overwrites.
            t0 = rng.randrange(t_len)
            t1 = min(t_len, t0 + rng.randint(1, 3))
            x0 = rng.randrange(nx)
            x1 = min(nx, x0 + rng.randint(1, 3))
            patch = _rand_f64_array(rng, (t1 - t0, x1 - x0))
            rds.variables[main_var][t0:t1, x0:x1] = patch
            cds.variables[main_var][t0:t1, x0:x1] = patch

            # Strided slice overwrite across chunks.
            stride_shape = (len(range(0, t_len, 2)), len(range(0, nx, 2)))
            strided_vals = _rand_f64_array(rng, stride_shape)
            rds.variables[main_var][0:t_len:2, 0:nx:2] = strided_vals
            cds.variables[main_var][0:t_len:2, 0:nx:2] = strided_vals

            # 3. Attribute mutations: storm (>10 attrs + large payload -> OCHK) + updates + delete.
            burst = 12 if ckpt == 1 else 2
            for j in range(burst):
                attr_seq += 1
                aname = f"meta_{attr_seq:03d}"
                payload = (
                    f"ochk_diff_{seed}_{attr_seq}_" * 64
                    if (ckpt == 1 and j == 0)
                    else f"val_{seed}_{attr_seq}"
                )
                rds.setncattr(aname, payload)
                cds.setncattr(aname, payload)
                root_attrs.append(aname)

            # Update existing variable numeric attribute.
            calib = np.array([rng.randint(-50, 50) * 0.25, float(ckpt)], dtype=np.float64)
            rds.variables[main_var].setncattr("calib", calib)
            cds.variables[main_var].setncattr("calib", calib)

            # Delete an attribute.
            if root_attrs and ckpt >= 1:
                victim = root_attrs.pop(0)
                rds.delncattr(victim)
                cds.delncattr(victim)

            # Rename an attribute (netCDF4-python supports renameAttribute in data mode on NETCDF4;
            # classic-model rename_attribute is covered in Rust stateful_diff_writer & C-FFI fuzz target).
            if is_nc4 and root_attrs and ckpt == 2:
                old_attr = root_attrs.pop(0)
                attr_seq += 1
                new_attr = f"renamed_a_{attr_seq:03d}"
                rds.renameAttribute(old_attr, new_attr)
                cds.renameAttribute(old_attr, new_attr)
                root_attrs.append(new_attr)

            # 4. Object renames (variable and dimension).
            if ckpt == 2:
                new_var = f"tas_v{seed}"
                rds.renameVariable(main_var, new_var)
                cds.renameVariable(main_var, new_var)
                time_vars = [new_var if v == main_var else v for v in time_vars]
                main_var = new_var
            if ckpt == 3:
                new_dim = f"x_d{seed}"
                rds.renameDimension(x_dim, new_dim)
                cds.renameDimension(x_dim, new_dim)
                x_dim = new_dim

            # 5. NetCDF-4 only: nested groups + new variables with varied chunks/filters.
            if is_nc4:
                if ckpt in (0, 2):
                    grp_seq += 1
                    parent = f"grp_{grp_seq}"
                    child = f"sub_{grp_seq}"
                    rg = rds.createGroup(parent).createGroup(child)
                    cg = cds.createGroup(parent).createGroup(child)
                    rg.setncattr("note", f"nested_{seed}_{grp_seq}")
                    cg.setncattr("note", f"nested_{seed}_{grp_seq}")
                    rg.createDimension("k", 3)
                    cg.createDimension("k", 3)
                    gvals = _rand_f64_array(rng, (3,))
                    rv = rg.createVariable("leaf", "f8", ("k",), chunksizes=(2,), zlib=True)
                    cv = cg.createVariable("leaf", "f8", ("k",), chunksizes=(2,), zlib=True)
                    rv[:] = gvals
                    cv[:] = gvals

                if ckpt in (1, 3):
                    extra_seq += 1
                    ev_name = f"extra_{extra_seq}"
                    ev_vals = _rand_f64_array(rng, (t_len, nx))
                    ev_kwargs: dict[str, Any] = (
                        {"chunksizes": (3, max(1, nx // 2)), "zlib": True, "complevel": 2, "shuffle": True}
                        if ckpt == 1
                        else {"chunksizes": (2, nx), "fletcher32": True}
                    )
                    rv = rds.createVariable(ev_name, "f8", ("time", x_dim), **ev_kwargs)
                    cv = cds.createVariable(ev_name, "f8", ("time", x_dim), **ev_kwargs)
                    rv[:] = ev_vals
                    cv[:] = ev_vals
                    time_vars.append(ev_name)

        _verify_4way_checkpoint(
            rust_path,
            c_path,
            tmp_path,
            is_hdf5=is_nc4,
            check_repack=(is_nc4 and ckpt == checkpoints - 1),
        )

    if is_nc4:
        assert b"OCHK" in rust_path.read_bytes(), "expected OCHK header continuation in NC4 file"


@pytest.mark.parametrize("seed", _default_seeds())
def test_stateful_differential_archival_nc4_classic_parity(
    tmp_path: pathlib.Path,
    seed: int,
) -> None:
    rng = random.Random(seed)
    rust_path = tmp_path / f"rust_archival_{seed}.nc"
    c_path = tmp_path / f"c_archival_{seed}.nc"

    nx = rng.randint(4, 8)
    init_t = rng.randint(2, 4)
    init_tas = _rand_f64_array(rng, (init_t, nx))
    init_lon = np.linspace(0.0, 360.0, nx, endpoint=False, dtype=np.float64)

    # Initial archival emission using strict profile='archival_nc4_classic'.
    ds_spec = {
        "dims": {"time": init_t, "x": nx},
        "attrs": {"Conventions": "CF-1.10", "title": f"archival_{seed}"},
        "vars": {
            "lon": (("x",), init_lon, {"units": "degrees_east"}),
            "tas": (("time", "x"), init_tas, {"units": "K"}),
        },
    }
    enc = {
        "tas": {
            "chunksizes": (2, 2),
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "fletcher32": True,
        }
    }
    ncr.to_netcdf(
        ds_spec,
        rust_path,
        encoding=enc,
        unlimited_dims=["time"],
        profile="archival_nc4_classic",
        atomic=True,
        verify_on_close=True,
    )

    with netCDF4.Dataset(c_path, "w", format="NETCDF4_CLASSIC") as cds:
        cds.setncattr("Conventions", "CF-1.10")
        cds.setncattr("title", f"archival_{seed}")
        cds.createDimension("time", None)
        cds.createDimension("x", nx)
        vl = cds.createVariable("lon", "f8", ("x",))
        vl.setncattr("units", "degrees_east")
        vl[:] = init_lon
        vt = cds.createVariable(
            "tas",
            "f8",
            ("time", "x"),
            chunksizes=(2, 2),
            zlib=True,
            complevel=4,
            shuffle=True,
            fletcher32=True,
        )
        vt.setncattr("units", "K")
        vt[:] = init_tas

    _verify_4way_checkpoint(
        rust_path,
        c_path,
        tmp_path,
        is_hdf5=True,
        expect_superblock_v2=True,
        check_repack=True,
    )

    # Multi-checkpoint stateful edits on NETCDF4_CLASSIC archival file.
    t_len = init_t
    for ckpt in range(3):
        with (
            compat.Dataset(rust_path, "r+") as rds,
            netCDF4.Dataset(c_path, "r+") as cds,
        ):
            add_t = rng.randint(1, 3)
            slab = _rand_f64_array(rng, (add_t, nx))
            rds.variables["tas"][t_len : t_len + add_t, :] = slab
            cds.variables["tas"][t_len : t_len + add_t, :] = slab
            t_len += add_t

            # Partial & strided chunk overwrite.
            strided = _rand_f64_array(rng, (len(range(0, t_len, 2)), len(range(0, nx, 2))))
            rds.variables["tas"][0:t_len:2, 0:nx:2] = strided
            cds.variables["tas"][0:t_len:2, 0:nx:2] = strided

            # Attribute storm pushing across OCHK continuation boundaries.
            if ckpt == 1:
                for i in range(12):
                    val = f"arch_ochk_{seed}_{i}_" * (48 if i == 0 else 1)
                    rds.setncattr(f"arch_meta_{i:02d}", val)
                    cds.setncattr(f"arch_meta_{i:02d}", val)
            elif ckpt == 2:
                rds.delncattr("arch_meta_03")
                cds.delncattr("arch_meta_03")
                rds.setncattr("arch_meta_04", f"updated_arch_{seed}")
                cds.setncattr("arch_meta_04", f"updated_arch_{seed}")
                extra = _rand_f64_array(rng, (t_len, nx))
                for ds in (rds, cds):
                    ev = ds.createVariable(
                        "pr",
                        "f8",
                        ("time", "x"),
                        chunksizes=(2, 2),
                        zlib=True,
                        complevel=3,
                        shuffle=True,
                        fletcher32=True,
                    )
                    ev[:] = extra

        _verify_4way_checkpoint(
            rust_path,
            c_path,
            tmp_path,
            is_hdf5=True,
            expect_superblock_v2=True,
            check_repack=(ckpt == 2),
        )

    assert b"OCHK" in rust_path.read_bytes(), "expected OCHK continuation in archival_nc4_classic"
