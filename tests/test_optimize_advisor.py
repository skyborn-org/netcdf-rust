"""Advisor determinism, amplification math, bit-exact repack, quantize opt-in, and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset
from netcdfrust.dataset import open as open_nc
from netcdfrust.ops import OptimizeConfig, optimize_defaults, optimize_netcdf

NT, NY, NX = 48, 32, 64


def _field() -> np.ndarray:
    t = np.arange(NT, dtype=np.float64)[:, None, None]
    y = np.linspace(-1.0, 1.0, NY)[None, :, None]
    x = np.linspace(0.0, 6.0, NX)[None, None, :]
    return (280.0 + 5.0 * np.sin(t / 7.0) + 2.0 * y + 0.5 * np.cos(x)).astype(np.float32)


def _write_fixture(
    path: Path,
    *,
    fmt: str = "NETCDF4",
    chunks: tuple[int, int, int] | None = (4, NY, NX),
) -> np.ndarray:
    data = _field()
    with CompatDataset(path, "w", format=fmt) as ds:
        ds.createDimension("time", NT)
        ds.createDimension("lat", NY)
        ds.createDimension("lon", NX)
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "days since 2025-01-01"
        tv[:] = np.arange(NT, dtype=np.float64)
        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.linspace(-45.0, 45.0, NY, dtype=np.float32)
        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.linspace(0.0, 300.0, NX, dtype=np.float32)
        if fmt.startswith("NETCDF4") and chunks is not None:
            var = ds.createVariable(
                "tas", "f4", ("time", "lat", "lon"), zlib=True, complevel=2, chunksizes=chunks
            )
        else:
            var = ds.createVariable("tas", "f4", ("time", "lat", "lon"))
        var.units = "K"
        var[:] = data
    return data


def _advise(path: Path, **kw: object) -> dict:
    kw.setdefault("measure_latency", False)
    kw.setdefault("min_variable_bytes", 1)
    kw.setdefault("target_chunk_bytes", 64 * 1024)
    return optimize_netcdf(path, **kw)


def _tas(report: dict) -> dict:
    (var,) = [v for v in report["variables"] if v["name"] == "tas"]
    return var


def test_defaults_are_lossless_and_exposed() -> None:
    defaults = optimize_defaults()
    assert defaults["quantize"] is None
    assert defaults["access"] == "balanced"
    assert defaults["target_chunk_bytes"] == 4 * 1024 * 1024
    assert "shuffle+deflate:4" in defaults["codecs"]
    assert OptimizeConfig().to_mapping() == {}


def test_report_is_deterministic_and_amplification_matches_layout(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    a = _advise(src, access="timeseries")
    b = _advise(src, access="timeseries")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["lossless"] is True and a["quantize"] is None and a["applied"] is None

    var = _tas(a)
    assert var["current_chunks"] == [4, NY, NX]
    current = [c for c in var["candidates"] if c["layout"] == "current"]
    assert current, "current layout must be benchmarked as a candidate"
    chunk_elems = 4 * NY * NX
    # time-series probe touches ceil(NT/4) chunks to read NT values.
    assert current[0]["timeseries_amplification"] == pytest.approx(-(-NT // 4) * chunk_elems / NT)
    # spatial probe touches exactly one chunk to read NY*NX values.
    assert current[0]["spatial_amplification"] == pytest.approx(chunk_elems / (NY * NX))

    ranks = sorted(c["rank"] for c in var["candidates"])
    assert ranks == list(range(len(var["candidates"])))
    best = var["candidates"][var["recommended"]]
    assert best["rank"] == 0
    assert best["access_amplification"] == min(c["access_amplification"] for c in var["candidates"])
    assert all(c["compression_ratio"] > 0 for c in var["candidates"])
    assert all(c["timeseries_latency_ms"] is None for c in var["candidates"])


def test_access_pattern_drives_recommendation(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    ts = _tas(_advise(src, access="timeseries"))
    sp = _tas(_advise(src, access="spatial"))
    ts_best = ts["candidates"][ts["recommended"]]
    sp_best = sp["candidates"][sp["recommended"]]
    assert ts_best["timeseries_amplification"] <= sp_best["timeseries_amplification"]
    assert sp_best["spatial_amplification"] <= ts_best["spatial_amplification"]
    assert ts_best["chunk_shape"][0] > sp_best["chunk_shape"][0]
    assert all(c["chunk_bytes"] <= 64 * 1024 for c in ts["candidates"] if c["layout"] != "current")


def test_latency_is_measured_when_requested_but_never_ranks(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    timed = _tas(_advise(src, measure_latency=True, probe_repeats=2))
    quiet = _tas(_advise(src, measure_latency=False))
    assert all(c["timeseries_latency_ms"] is not None for c in timed["candidates"])
    assert [c["rank"] for c in timed["candidates"]] == [c["rank"] for c in quiet["candidates"]]


def test_lossless_repack_is_bit_exact_and_applies_recommended_layout(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    dst = tmp_path / "out.nc"
    data = _write_fixture(src)
    report = _advise(src, access="spatial", output=dst)
    applied = report["applied"]
    assert applied["roundtrip_verified"] is True
    assert applied["lossy_variables"] == []
    assert "tas" in applied["repacked_variables"]
    assert applied["verified_variables"] >= 1
    best = _tas(report)["candidates"][_tas(report)["recommended"]]
    with open_nc(dst) as ds:
        assert list(ds.variables["tas"].chunking()) == best["chunk_shape"]
    with xr.open_dataset(dst, mask_and_scale=False) as got:
        np.testing.assert_array_equal(got["tas"].values, data)
    assert dst.exists() and not list(tmp_path.glob("*.tmp*"))


def test_quantize_is_explicit_opt_in(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    lossless_dst = tmp_path / "lossless.nc"
    lossy_dst = tmp_path / "lossy.nc"
    data = _write_fixture(src)

    plain = _advise(src, output=lossless_dst)
    assert plain["lossless"] is True
    with xr.open_dataset(lossless_dst, mask_and_scale=False) as got:
        np.testing.assert_array_equal(got["tas"].values, data)

    lossy = _advise(src, output=lossy_dst, quantize="bitround:3")
    assert lossy["lossless"] is False and lossy["quantize"] == "bitround:3"
    assert lossy["applied"]["lossy_variables"] == ["tas"]
    assert lossy["applied"]["roundtrip_verified"] is None
    assert _tas(lossy)["quantization"]["max_rel_error"] > 0.0
    with xr.open_dataset(lossy_dst, mask_and_scale=False) as got:
        out = got["tas"].values
    assert not np.array_equal(out, data)
    # BitRound keeping 3 mantissa bits bounds the relative error by 2**-4.
    assert np.max(np.abs(out - data) / np.abs(data)) <= 2.0**-4 + 1e-6

    gbr_dst = tmp_path / "gbr.nc"
    gbr = _advise(src, output=gbr_dst, quantize="granular:3")
    assert gbr["lossless"] is False and gbr["quantize"] == "granular:3"
    assert gbr["applied"]["lossy_variables"] == ["tas"]
    assert _tas(gbr)["quantization"]["max_rel_error"] > 0.0
    with xr.open_dataset(gbr_dst, mask_and_scale=False) as got:
        assert not np.array_equal(got["tas"].values, data)


def test_zstd_and_fletcher32_codec_presets_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    dst = tmp_path / "zstd_out.nc"
    data = _write_fixture(src)
    report = _advise(
        src,
        access="spatial",
        codecs=["shuffle+zstd:3", "shuffle+deflate:4+fletcher32"],
        output=dst,
    )
    assert report["applied"]["roundtrip_verified"] is True
    codecs_seen = {c["codec"] for c in _tas(report)["candidates"]}
    assert codecs_seen == {"shuffle+zstd:3", "shuffle+deflate:4+fletcher32"}
    with open_nc(dst) as ds:
        np.testing.assert_array_equal(np.asarray(ds.variables["tas"][:]), data)


def test_classic_input_is_converted_only_when_allowed(tmp_path: Path) -> None:
    src = tmp_path / "classic.nc"
    dst = tmp_path / "converted.nc"
    data = _write_fixture(src, fmt="NETCDF3_CLASSIC", chunks=None)
    report = _advise(src, output=dst)
    assert report["applied"]["roundtrip_verified"] is True
    with open_nc(dst) as ds:
        assert "NETCDF4" in str(ds.file_format).upper()
    with xr.open_dataset(dst, mask_and_scale=False) as got:
        np.testing.assert_array_equal(got["tas"].values, data)
    with pytest.raises(ValueError):
        _advise(src, output=tmp_path / "refused.nc", convert_classic_to_nc4=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantize": "zfp:3"},
        {"quantize": "bitround"},
        {"access": "diagonal"},
        {"codecs": ["deflate:x"]},
        {"codecs": []},
        {"target_chunk_bytes": 0},
        {"probe_repeats": 0, "measure_latency": True},
        {"variables": ["no_such_variable"]},
    ],
)
def test_invalid_configuration_is_rejected(tmp_path: Path, kwargs: dict) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    with pytest.raises(ValueError):
        _advise(src, **kwargs)


def test_output_must_differ_from_input_and_unknown_keys_fail(tmp_path: Path) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    with pytest.raises(ValueError):
        _advise(src, output=src)
    with pytest.raises(ValueError, match="unknown optimize config key"):
        OptimizeConfig.from_mapping({"bogus": 1})
    from netcdfrust._netcdfrust_rs import optimize_netcdf_file

    with pytest.raises(ValueError, match="unknown optimize config key"):
        optimize_netcdf_file(str(src), config={"bogus": 1})


def _run_cli(argv: list[str]) -> int:
    return cli_main(["optimize", *argv])


def test_cli_json_report_shape_and_repack(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in.nc"
    dst = tmp_path / "cli_out.nc"
    _write_fixture(src)
    rc = _run_cli(
        [
            str(src),
            "--access",
            "timeseries",
            "--target-chunk-mb",
            "0.0625",
            "--no-latency",
            "--min-variable-bytes",
            "1",
            "--json",
            "-o",
            str(dst),
            "--no-history",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["access"] == "timeseries"
    assert payload["target_chunk_bytes"] == 64 * 1024
    assert payload["applied"]["roundtrip_verified"] is True
    assert {"layout", "chunk_shape", "codec", "compression_ratio", "access_amplification"} <= set(
        _tas(payload)["candidates"][0]
    )
    assert dst.exists()


def test_cli_terminal_summary_and_error_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in.nc"
    _write_fixture(src)
    rc = _run_cli(
        [
            str(src),
            "--plain",
            "--width",
            "140",
            "--no-latency",
            "--min-variable-bytes",
            "1",
            "--target-chunk-mb",
            "0.0625",
        ]
    )
    assert rc == 0
    text = capsys.readouterr().out
    assert "Advisor" in text and "tas" in text and "lossless" in text

    assert _run_cli([str(src), "--quantize", "wavelet:3"]) == 2
    assert "error:" in capsys.readouterr().err
