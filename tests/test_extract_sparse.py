"""Parity, chunk-pruning telemetry, and CLI tests for sparse point/trajectory/mask extraction."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset
from netcdfrust.ops import (
    ExtractConfig,
    extract_mask,
    extract_points,
    extract_trajectory,
    iter_extract_points,
    trace_io,
)

VAR = "t2m"
RTOL = 1e-11
ATOL = 1e-12


def _grid_axes(ny: int, nx: int, *, jitter: bool) -> tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(-60.0, 60.0, ny)
    lon = np.linspace(0.0, 350.0, nx)
    if jitter:
        lat = lat + 0.05 * np.sin(np.arange(ny))
        lon = lon + 0.03 * np.cos(np.arange(nx))
    return lat, lon


def _write_grid(
    path: Path,
    *,
    t0: int = 0,
    nt: int = 6,
    ny: int = 24,
    nx: int = 36,
    chunks: tuple[int, ...] | None = (1, 8, 12),
    seed: int = 0,
    fmt: str = "NETCDF4",
    descending_lat: bool = False,
    fill_cells: tuple[tuple[int, int, int], ...] = (),
    jitter: bool = True,
    levels: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lat, lon = _grid_axes(ny, nx, jitter=jitter)
    if descending_lat:
        lat = lat[::-1].copy()
    shape = (nt, ny, nx) if levels is None else (nt, levels, ny, nx)
    data = rng.normal(loc=280.0, scale=7.0, size=shape)
    for t, y, x in fill_cells:
        data[t, ..., y, x] = -9999.0
    with CompatDataset(path, "w", format=fmt) as ds:
        ds.createDimension("time", nt)
        if levels is not None:
            ds.createDimension("lev", levels)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "days since 2020-01-01"
        tv[:] = np.arange(t0, t0 + nt, dtype=np.float64)
        la = ds.createVariable("lat", "f8", ("lat",))
        la.units = "degrees_north"
        la[:] = lat
        lo = ds.createVariable("lon", "f8", ("lon",))
        lo.units = "degrees_east"
        lo[:] = lon
        dims = ("time", "lat", "lon") if levels is None else ("time", "lev", "lat", "lon")
        kwargs: dict[str, Any] = {"fill_value": -9999.0}
        if chunks is not None and fmt == "NETCDF4":
            kwargs.update(chunksizes=chunks, zlib=True, complevel=4)
        v = ds.createVariable(VAR, "f8", dims, **kwargs)
        v.units = "K"
        v.set_auto_maskandscale(False)
        v[:] = data
    return data


def _open_ref(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, decode_times=False)


def _pt(name: str, values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values, dims="p", name=name)


def _random_points(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.uniform(-55.0, 55.0, n), rng.uniform(5.0, 345.0, n)


@pytest.fixture()
def two_files(tmp_path: Path) -> list[Path]:
    f0, f1 = tmp_path / "a.nc", tmp_path / "b.nc"
    _write_grid(f0, t0=0, seed=1)
    _write_grid(f1, t0=6, seed=2)
    return [f0, f1]


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_points_parity_against_xarray_multi_file(two_files: list[Path], method: str) -> None:
    lat, lon = _random_points(np.random.default_rng(7), 17)
    res = extract_points(two_files, var=VAR, points=np.column_stack([lat, lon]), method=method)
    refs = []
    for p in two_files:
        with _open_ref(p) as ds:
            if method == "nearest":
                sel = ds[VAR].sel(lat=_pt("lat", lat), lon=_pt("lon", lon), method="nearest")
            else:
                sel = ds[VAR].interp(lat=_pt("lat", lat), lon=_pt("lon", lon), method="linear")
            refs.append(sel.values.astype(np.float64))
    expected = np.concatenate(refs, axis=0)
    assert res.values.shape == (12, 17)
    np.testing.assert_allclose(res.values, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
    np.testing.assert_array_equal(res.times, np.arange(12, dtype=np.float64))
    assert res.time_units == "days since 2020-01-01"
    assert len(res.reports) == 2


def test_points_fill_values_become_nan_and_mapping_input(tmp_path: Path) -> None:
    f = tmp_path / "fill.nc"
    _write_grid(f, fill_cells=((2, 3, 4), (0, 3, 4)))
    lat, lon = _grid_axes(24, 36, jitter=True)
    res = extract_points(f, var=VAR, points={"lat": [lat[3]], "lon": [lon[4]]})
    assert np.isnan(res.values[0, 0]) and np.isnan(res.values[2, 0])
    assert np.isfinite(res.values[1, 0])
    with _open_ref(f) as ds:
        ref = ds[VAR].sel(
            lat=_pt("lat", np.array([lat[3]])), lon=_pt("lon", np.array([lon[4]])), method="nearest"
        )
    np.testing.assert_allclose(res.values, ref.values, rtol=RTOL, atol=ATOL, equal_nan=True)


def test_descending_latitude_axis_matches_xarray(tmp_path: Path) -> None:
    f = tmp_path / "desc.nc"
    _write_grid(f, descending_lat=True)
    lat, lon = _random_points(np.random.default_rng(3), 11)
    for method in ("nearest", "bilinear"):
        res = extract_points(f, var=VAR, points=np.column_stack([lat, lon]), method=method)
        with _open_ref(f) as ds:
            ref = (
                ds[VAR].sel(lat=_pt("lat", lat), lon=_pt("lon", lon), method="nearest")
                if method == "nearest"
                else ds[VAR].interp(lat=_pt("lat", lat), lon=_pt("lon", lon), method="linear")
            )
        np.testing.assert_allclose(res.values, ref.values, rtol=RTOL, atol=ATOL, equal_nan=True)


def test_classic_format_has_no_chunk_accounting(tmp_path: Path) -> None:
    f = tmp_path / "classic.nc"
    data = _write_grid(f, fmt="NETCDF3_CLASSIC", chunks=None)
    lat, lon = _grid_axes(24, 36, jitter=True)
    res = extract_points(f, var=VAR, points=[(lat[5], lon[7])], method="nearest")
    np.testing.assert_allclose(res.values[:, 0], data[:, 5, 7], rtol=RTOL, atol=ATOL)
    assert res.reports[0]["chunked"] is False
    assert res.reports[0]["total_chunks"] is None


def test_longitude_wrap_nearest_and_bilinear(tmp_path: Path) -> None:
    f = tmp_path / "wrap.nc"
    data = _write_grid(f, jitter=False)
    lat, _ = _grid_axes(24, 36, jitter=False)
    near = extract_points(f, var=VAR, points=[(lat[10], -4.0), (lat[10], -6.0)], method="nearest")
    np.testing.assert_array_equal(near.values[:, 0], data[:, 10, 0])
    np.testing.assert_array_equal(near.values[:, 1], data[:, 10, 35])
    lin = extract_points(f, var=VAR, points=[(lat[10], -5.0)], method="bilinear")
    np.testing.assert_allclose(
        lin.values[:, 0], 0.5 * (data[:, 10, 35] + data[:, 10, 0]), rtol=RTOL, atol=ATOL
    )
    off = extract_points(
        f, var=VAR, points=[(lat[10], -5.0)], method="bilinear", config=ExtractConfig(wrap_longitude=False)
    )
    assert np.isnan(off.values).all()


def test_regional_longitude_grid_does_not_wrap_across_empty_space(tmp_path: Path) -> None:
    f = tmp_path / "regional.nc"
    nt, ny, nx = 3, 8, 12
    lat = np.linspace(25.0, 50.0, ny)
    lon = np.linspace(-125.0, -65.0, nx)
    data = np.arange(nt * ny * nx, dtype=np.float64).reshape(nt, ny, nx)
    with CompatDataset(f, "w", format="NETCDF4") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "days since 2020-01-01"
        tv[:] = np.arange(nt, dtype=np.float64)
        la = ds.createVariable("lat", "f8", ("lat",))
        la.units = "degrees_north"
        la[:] = lat
        lo = ds.createVariable("lon", "f8", ("lon",))
        lo.units = "degrees_east"
        lo[:] = lon
        v = ds.createVariable(VAR, "f8", ("time", "lat", "lon"), chunksizes=(1, 4, 6))
        v[:] = data

    # Outside regional longitude domain [-125, -65]: must return NaN (or error), never wrap across 300 deg.
    res = extract_points(f, var=VAR, points=[(35.0, 0.0), (35.0, -100.0)], method="bilinear")
    assert np.isnan(res.values[:, 0]).all()
    assert np.isfinite(res.values[:, 1]).all()
    with pytest.raises(ValueError, match="outside the grid"):
        extract_points(
            f,
            var=VAR,
            points=[(35.0, 0.0)],
            method="bilinear",
            config=ExtractConfig(out_of_bounds="error"),
        )


def test_out_of_bounds_policy_and_tolerance(tmp_path: Path) -> None:
    f = tmp_path / "oob.nc"
    _write_grid(f)
    res = extract_points(f, var=VAR, points=[(80.0, 100.0), (0.0, 100.0)], method="bilinear")
    assert np.isnan(res.values[:, 0]).all() and np.isfinite(res.values[:, 1]).all()
    with pytest.raises(ValueError, match="outside the grid"):
        extract_points(
            f, var=VAR, points=[(80.0, 100.0)], method="bilinear", config=ExtractConfig(out_of_bounds="error")
        )
    tol = extract_points(
        f, var=VAR, points=[(80.0, 100.0)], method="nearest", config=ExtractConfig(nearest_tolerance=1.0)
    )
    assert np.isnan(tol.values).all()


def test_fixed_indices_required_for_extra_dimension(tmp_path: Path) -> None:
    f = tmp_path / "lev.nc"
    data = _write_grid(f, levels=3, chunks=(1, 1, 8, 12))
    lat, lon = _grid_axes(24, 36, jitter=True)
    with pytest.raises(ValueError, match="fixed_indices"):
        extract_points(f, var=VAR, points=[(lat[2], lon[3])])
    res = extract_points(
        f, var=VAR, points=[(lat[2], lon[3])], config=ExtractConfig(fixed_indices={"lev": 1})
    )
    np.testing.assert_allclose(res.values[:, 0], data[:, 1, 2, 3], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_trajectory_parity_and_gap_handling(two_files: list[Path], method: str) -> None:
    rng = np.random.default_rng(11)
    t = np.concatenate([rng.uniform(0.0, 5.0, 8), rng.uniform(6.0, 11.0, 8)])
    rng.shuffle(t)
    lat, lon = _random_points(rng, t.size)
    gap_t = np.concatenate([t, [5.5]])
    gap_lat = np.concatenate([lat, [0.0]])
    gap_lon = np.concatenate([lon, [100.0]])
    res = extract_trajectory(
        two_files, var=VAR, track=np.column_stack([gap_t, gap_lat, gap_lon]), method=method
    )
    assert res.values.shape == (t.size + 1,)
    assert np.isnan(res.values[-1])
    with _open_ref(two_files[0]) as d0, _open_ref(two_files[1]) as d1:
        both = xr.concat([d0, d1], dim="time")
        indexers = {"time": _pt("time", t), "lat": _pt("lat", lat), "lon": _pt("lon", lon)}
        ref = (
            both[VAR].sel(**indexers, method="nearest")
            if method == "nearest"
            else both[VAR].interp(**indexers, method="linear")
        )
        expected = ref.values.astype(np.float64)
    np.testing.assert_allclose(res.values[:-1], expected, rtol=RTOL, atol=ATOL, equal_nan=True)


def test_trajectory_stops_opening_files_once_answered(two_files: list[Path], tmp_path: Path) -> None:
    track = {"time": [1.0, 2.0], "lat": [0.0, 10.0], "lon": [100.0, 120.0]}
    res = extract_trajectory([two_files[0], tmp_path / "never_opened.nc"], var=VAR, track=track)
    assert np.isfinite(res.values).all()
    assert len(res.reports) == 1


@pytest.mark.parametrize("reduce", ["mean", "sum", "min", "max"])
def test_mask_reduction_parity(two_files: list[Path], reduce: str) -> None:
    rng = np.random.default_rng(5)
    mask = rng.random((24, 36)) < 0.2
    mask[3, 4] = True
    res = extract_mask(two_files, var=VAR, mask=mask, reduce=reduce)
    refs = []
    for p in two_files:
        with _open_ref(p) as ds:
            masked = ds[VAR].where(xr.DataArray(mask, dims=("lat", "lon")))
            refs.append(getattr(masked, reduce)(("lat", "lon"), skipna=True).values)
    np.testing.assert_allclose(res.values, np.concatenate(refs), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert res.mask_cells == int(mask.sum())
    assert res.values.shape == (12,)


def test_mask_skips_fill_cells_and_empty_mask_is_nan(tmp_path: Path) -> None:
    f = tmp_path / "m.nc"
    data = _write_grid(f, fill_cells=((1, 2, 2),))
    mask = np.zeros((24, 36), dtype=bool)
    mask[2:4, 2:4] = True
    res = extract_mask(f, var=VAR, mask=mask)
    sel = data[:, 2:4, 2:4].reshape(6, -1).copy()
    expected = np.array([np.nanmean(np.where(row == -9999.0, np.nan, row)) for row in sel])
    np.testing.assert_allclose(res.values, expected, rtol=RTOL, atol=ATOL)
    empty = extract_mask(f, var=VAR, mask=np.zeros((24, 36), dtype=bool))
    assert np.isnan(empty.values).all()
    with pytest.raises(ValueError, match="mask has"):
        extract_mask(f, var=VAR, mask=np.ones((3, 3), dtype=bool))


def test_chunk_pruning_telemetry_points(tmp_path: Path) -> None:
    f = tmp_path / "big.nc"
    nt, ny, nx = 4, 64, 64
    data = _write_grid(f, nt=nt, ny=ny, nx=nx, chunks=(1, 16, 16), jitter=False)
    lat, lon = _grid_axes(ny, nx, jitter=False)
    pts = [(lat[3], lon[5]), (lat[9], lon[2]), (lat[14], lon[15])]
    with trace_io("summary") as tr:
        res = extract_points(f, var=VAR, points=pts)
    rep = tr.to_dict()["profiles"][0]
    assert rep["chunked"] is True
    assert rep["chunk_shape"] == [1, 16, 16]
    assert rep["total_chunks"] == nt * 4 * 4
    assert rep["planned_chunks"] == nt
    assert rep["pruned_chunks"] == nt * 4 * 4 - nt
    io = rep["io"]
    assert io["payload_bytes"] > 0
    assert io["payload_bytes"] == rep["planned_stored_bytes"]
    assert io["chunks_decoded"] == rep["planned_chunks"]
    assert io["payload_bytes"] < 0.1 * rep["total_stored_bytes"]
    for k, (la, lo) in enumerate([(3, 5), (9, 2), (14, 15)]):
        np.testing.assert_array_equal(res.values[:, k], data[:, la, lo])
    summary = res.summary()
    assert summary["pruned_chunks"] == nt * 4 * 4 - nt


def test_chunk_pruning_telemetry_mask_and_trajectory(tmp_path: Path) -> None:
    f = tmp_path / "big2.nc"
    nt, ny, nx = 4, 64, 64
    _write_grid(f, nt=nt, ny=ny, nx=nx, chunks=(1, 16, 16), jitter=False)
    mask = np.zeros((ny, nx), dtype=bool)
    mask[2:10, 3:12] = True
    cfg = ExtractConfig(profile_io=True)
    res = extract_mask(f, var=VAR, mask=mask, config=cfg)
    rep = res.reports[0]
    assert rep["planned_chunks"] == nt
    assert rep["io"]["payload_bytes"] == rep["planned_stored_bytes"]
    assert rep["io"]["chunks_decoded"] == nt

    # Disconnected two-corner mask: bounding box covers all 16 spatial chunks,
    # but chunk-pruning must read ONLY the 2 intersecting spatial chunks.
    corners = np.zeros((ny, nx), dtype=bool)
    corners[2, 2] = True
    corners[60, 60] = True
    cres = extract_mask(f, var=VAR, mask=corners, config=cfg)
    crep = cres.reports[0]
    assert crep["total_chunks"] == nt * 4 * 4
    assert crep["planned_chunks"] == 2 * nt
    assert crep["pruned_chunks"] == nt * 14
    assert crep["io"]["payload_bytes"] == crep["planned_stored_bytes"]
    assert crep["io"]["chunks_decoded"] == 2 * nt
    assert crep["io"]["payload_bytes"] < 0.25 * crep["total_stored_bytes"]

    lat, lon = _grid_axes(ny, nx, jitter=False)
    traj = extract_trajectory(
        f,
        var=VAR,
        track={"time": [1.0, 1.0], "lat": [lat[40], lat[41]], "lon": [lon[50], lon[50]]},
        config=cfg,
    )
    trep = traj.reports[0]
    assert trep["planned_chunks"] == 1
    assert trep["io"]["payload_bytes"] == trep["planned_stored_bytes"]
    assert trep["io"]["chunks_decoded"] == 1


def test_storage_medium_rotational_and_tape_fail_fast(tmp_path: Path) -> None:
    f = tmp_path / "med.nc"
    _write_grid(f)
    lat, lon = _grid_axes(24, 36, jitter=True)
    rot = extract_points(
        f,
        var=VAR,
        points=[(lat[1], lon[1]), (lat[20], lon[30])],
        config=ExtractConfig(storage_medium="rotational"),
    )
    assert rot.reports[0]["storage_medium"] == "rotational"
    assert any("sequential" in w for w in rot.reports[0]["warnings"])
    with pytest.raises(OSError, match="fail_fast"):
        extract_points(
            f,
            var=VAR,
            points=[(lat[1], lon[1])],
            config=ExtractConfig(storage_medium="tape_or_offline", offline_storage_policy="fail_fast"),
        )


def test_bilinear_exact_hit_adjacent_to_nan_and_tight_budget_parity(tmp_path: Path) -> None:
    f = tmp_path / "edge.nc"
    data = _write_grid(f, fill_cells=((0, 5, 6), (1, 6, 5)), jitter=False)
    lat, lon = _grid_axes(24, 36, jitter=False)
    # Exact grid hit at (5, 5) whose neighbors (5, 6) and (6, 5) are fill/NaN.
    exact = extract_points(f, var=VAR, points=[(lat[5], lon[5])], method="bilinear")
    np.testing.assert_allclose(exact.values[:, 0], data[:, 5, 5], rtol=RTOL, atol=ATOL)

    # Tight budget forcing multi-slab streaming must match unconstrained extraction.
    pts = [(lat[2] + 0.3, lon[3] + 0.7), (lat[18] + 0.1, lon[25] + 0.2)]
    mono = extract_points(f, var=VAR, points=pts, method="bilinear")
    stream = extract_points(
        f,
        var=VAR,
        points=pts,
        method="bilinear",
        config=ExtractConfig(max_mem_bytes=256, auto_stream="always"),
    )
    np.testing.assert_allclose(stream.values, mono.values, rtol=RTOL, atol=ATOL, equal_nan=True)
    assert stream.reports[0]["peak_buffer_bytes"] <= 256


def test_multi_file_runs_stream_one_file_at_a_time_within_budget(tmp_path: Path) -> None:
    files = []
    for i in range(5):
        p = tmp_path / f"m{i}.nc"
        _write_grid(p, t0=i * 6, seed=i)
        files.append(p)
    lat, lon = _grid_axes(24, 36, jitter=True)
    budget = 8 * 1024 * 1024
    cfg = ExtractConfig(max_mem_bytes=budget, profile_io=True)
    seen = 0
    for batch in iter_extract_points(files, var=VAR, points=[(lat[1], lon[2])], config=cfg):
        assert batch.values.shape == (6, 1)
        assert batch.report["peak_buffer_bytes"] <= batch.report["budget_bytes"]
        seen += 1
    assert seen == 5


def test_extraction_is_deterministic(two_files: list[Path]) -> None:
    lat, lon = _random_points(np.random.default_rng(9), 9)
    a = extract_points(two_files, var=VAR, points=np.column_stack([lat, lon]), method="bilinear")
    b = extract_points(two_files, var=VAR, points=np.column_stack([lat, lon]), method="bilinear")
    np.testing.assert_array_equal(a.values, b.values)
    assert [r["planned_chunks"] for r in a.reports] == [r["planned_chunks"] for r in b.reports]


def test_argument_validation(two_files: list[Path]) -> None:
    with pytest.raises(ValueError, match="points must be"):
        extract_points(two_files, var=VAR, points=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="at least one path"):
        extract_points([], var=VAR, points=[(0.0, 0.0)])
    with pytest.raises(ValueError, match="method"):
        extract_points(two_files, var=VAR, points=[(0.0, 100.0)], method="cubic")
    with pytest.raises(TypeError):
        extract_trajectory(
            two_files,
            var=VAR,
            track={"time": np.array(["2020-01-01"], dtype="datetime64[D]"), "lat": [0.0], "lon": [1.0]},
        )
    with pytest.raises(TypeError):
        ExtractConfig(bogus=1)  # type: ignore[call-arg]


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], np.asarray([[float(c) for c in r] for r in rows[1:]], dtype=np.float64)


def test_cli_extract_points_csv_json_and_report(
    two_files: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lat, lon = _random_points(np.random.default_rng(21), 3)
    argv = ["extract", "points", *map(str, two_files), "-v", VAR, "--method", "bilinear"]
    for la, lo in zip(lat, lon, strict=True):
        argv += ["--point", f"{float(la)!r},{float(lo)!r}"]
    out = tmp_path / "pts.csv"
    rep = tmp_path / "rep.json"
    assert cli_main([*argv, "-o", str(out), "--report", str(rep), "--profile-io"]) == 0
    header, table = _read_csv(out)
    assert header == ["time", "point", "lat", "lon", "value"]
    api = extract_points(two_files, var=VAR, points=np.column_stack([lat, lon]), method="bilinear")
    np.testing.assert_allclose(table[:, 4], api.values.reshape(-1), rtol=RTOL, atol=ATOL)
    assert table.shape[0] == 12 * 3
    reports = json.loads(rep.read_text(encoding="utf-8"))
    assert len(reports) == 2 and reports[0]["io"]["payload_bytes"] > 0

    assert cli_main([*argv, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "points"
    np.testing.assert_allclose(payload["columns"]["value"], api.values.reshape(-1), rtol=RTOL, atol=ATOL)


def test_cli_extract_trajectory_mask_and_npz(two_files: list[Path], tmp_path: Path) -> None:
    track = tmp_path / "track.csv"
    track.write_text("time,lat,lon\n1.5,10.0,100.0\n7.25,-20.0,200.0\n", encoding="utf-8")
    out = tmp_path / "traj.csv"
    assert (
        cli_main(
            [
                "extract",
                "trajectory",
                *map(str, two_files),
                "-v",
                VAR,
                "--track-csv",
                str(track),
                "-o",
                str(out),
            ]
        )
        == 0
    )
    header, table = _read_csv(out)
    assert header == ["vertex", "time", "lat", "lon", "value"]
    api = extract_trajectory(
        two_files, var=VAR, track={"time": [1.5, 7.25], "lat": [10.0, -20.0], "lon": [100.0, 200.0]}
    )
    np.testing.assert_allclose(table[:, 4], api.values, rtol=RTOL, atol=ATOL)

    mask = np.zeros((24, 36), dtype=bool)
    mask[4:8, 4:8] = True
    mask_path = tmp_path / "mask.npy"
    np.save(mask_path, mask)
    npz = tmp_path / "mask.npz"
    assert (
        cli_main(
            [
                "extract",
                "mask",
                *map(str, two_files),
                "-v",
                VAR,
                "--mask",
                str(mask_path),
                "--reduce",
                "max",
                "-o",
                str(npz),
            ]
        )
        == 0
    )
    with np.load(npz) as z:
        np.testing.assert_allclose(
            z["value"], extract_mask(two_files, var=VAR, mask=mask, reduce="max").values
        )
        assert z["time"].shape == (12,)


def test_cli_extract_parquet_is_optional_and_lazy(two_files: list[Path], tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    out = tmp_path / "pts.parquet"
    assert (
        cli_main(
            ["extract", "points", *map(str, two_files), "-v", VAR, "--point", "0.0,100.0", "-o", str(out)]
        )
        == 0
    )
    table = pq.read_table(out)
    assert table.num_rows == 12
    assert table.column_names == ["time", "point", "lat", "lon", "value"]


def test_cli_extract_unmatched_trajectory_writes_valid_empty_outputs(
    two_files: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    track = tmp_path / "empty_track.csv"
    track.write_text("time,lat,lon\n999.0,10.0,100.0\n", encoding="utf-8")

    # JSON output must carry kind="trajectory" and empty schema columns.
    assert (
        cli_main(["extract", "trajectory", str(two_files[0]), "-v", VAR, "--track-csv", str(track), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "trajectory"
    assert payload["columns"] == {"vertex": [], "time": [], "lat": [], "lon": [], "value": []}

    # CSV output must write a valid header row and 0 data rows.
    out_csv = tmp_path / "empty.csv"
    assert (
        cli_main(
            [
                "extract",
                "trajectory",
                str(two_files[0]),
                "-v",
                VAR,
                "--track-csv",
                str(track),
                "-o",
                str(out_csv),
            ]
        )
        == 0
    )
    assert out_csv.read_text(encoding="utf-8").splitlines() == ["vertex,time,lat,lon,value"]

    # NPZ output must contain typed 0-length arrays.
    out_npz = tmp_path / "empty.npz"
    assert (
        cli_main(
            [
                "extract",
                "trajectory",
                str(two_files[0]),
                "-v",
                VAR,
                "--track-csv",
                str(track),
                "-o",
                str(out_npz),
            ]
        )
        == 0
    )
    with np.load(out_npz) as z:
        assert set(z.files) == {"vertex", "time", "lat", "lon", "value"}
        assert z["value"].shape == (0,)
        assert z["vertex"].dtype == np.int64

    # Parquet output: when pyarrow is installed, verify schema-valid 0-row Parquet;
    # when absent, verify no corrupt 0-byte file is left behind on error.
    out_pq = tmp_path / "empty.parquet"
    rc = cli_main(
        ["extract", "trajectory", str(two_files[0]), "-v", VAR, "--track-csv", str(track), "-o", str(out_pq)]
    )
    try:
        import pyarrow.parquet as pq
    except ImportError:
        assert rc == 1
        assert not out_pq.exists()
    else:
        assert rc == 0
        table = pq.read_table(out_pq)
        assert table.num_rows == 0
        assert table.column_names == ["vertex", "time", "lat", "lon", "value"]


def test_cli_extract_errors_return_nonzero(
    two_files: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["extract", "points", str(two_files[0]), "-v", VAR]) == 1
    assert "at least one --point" in capsys.readouterr().err
    assert (
        cli_main(["extract", "points", str(two_files[0]), "-v", VAR, "--point", "1.0,2.0", "--format", "npz"])
        == 1
    )
    assert "requires -o" in capsys.readouterr().err
