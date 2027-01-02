"""Tests for packed datetime64/timedelta64 decoding and CF/WRF/CDO Python bridges."""

from __future__ import annotations

import gc
import pathlib
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import pytest

import netcdfrust

cftime = pytest.importorskip("cftime")
netCDF4 = pytest.importorskip("netCDF4")
xr = pytest.importorskip("xarray")


def _cftime_to_epoch_i64(dts: object, unit: str) -> np.ndarray:
    arr = np.empty(len(dts), dtype=f"datetime64[{unit}]")  # type: ignore[arg-type]
    for idx, dt in enumerate(dts):  # type: ignore[attr-defined]
        iso = (
            f"{dt.year:+05d}-{dt.month:02d}-{dt.day:02d}"
            if dt.year < 0
            else f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
        )
        iso += f"T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}.{dt.microsecond:06d}"
        arr[idx] = np.datetime64(iso, unit)
    return arr


@pytest.mark.parametrize("time_unit", ["s", "ms", "us", "ns"])
def test_decode_cf_times_packed_matches_cftime_and_xarray(time_unit: str) -> None:
    units = "hours since 2000-01-01 00:00:00"
    values = np.array([0.0, 1.0, 24.0, 24.0 * 365.0, -48.0], dtype=np.float64)
    got = netcdfrust.decode_cf_times(values, units, "proleptic_gregorian", time_unit=time_unit)
    assert got.dtype == np.dtype(f"datetime64[{time_unit}]")
    ref_cf = cftime.num2date(values, units, calendar="proleptic_gregorian")
    ref_arr = _cftime_to_epoch_i64(ref_cf, time_unit)
    np.testing.assert_array_equal(got.view("i8"), ref_arr.view("i8"))

    # Also cross-check against xarray's CFDatetimeCoder with matching time_unit.
    xr_coder = xr.coders.CFDatetimeCoder(time_unit=time_unit)
    xr_var = xr.Variable(("time",), values, {"units": units, "calendar": "proleptic_gregorian"})
    xr_decoded = xr_coder.decode(xr_var, name="time")
    np.testing.assert_array_equal(got.view("i8"), np.asarray(xr_decoded.values).view("i8"))


@pytest.mark.parametrize("time_unit", ["s", "ms", "us"])
def test_wide_years_decode_without_overflow_under_coarse_units(time_unit: str) -> None:
    cases = [
        ("days since 0001-01-01 00:00:00", [0.0, 1.0, 365.0]),
        ("days since 1500-01-01 00:00:00", [0.0, 30.0]),
        ("days since 2300-01-01 00:00:00", [0.0, 365.0]),
        ("hours since 2500-06-15 12:00:00", [0.0, 12.0, 24.0]),
        ("days since 9999-12-30 00:00:00", [0.0, 1.0]),
    ]
    for units, vals in cases:
        arr = np.asarray(vals, dtype=np.float64)
        got, diag = netcdfrust.decode_cf_datetime64(arr, units, "proleptic_gregorian", time_unit=time_unit)
        assert got is not None, diag
        assert diag["ok"] is True
        assert diag["unit"] == time_unit
        assert got.dtype == np.dtype(f"datetime64[{time_unit}]")
        ref_cf = cftime.num2date(arr, units, calendar="proleptic_gregorian")
        np.testing.assert_array_equal(got.view("i8"), _cftime_to_epoch_i64(ref_cf, time_unit).view("i8"))

    # Out of range under ns produces structured diagnostic and deterministic cftime fallback.
    out_arr, out_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0]),
        "days since 2500-01-01 00:00:00",
        "proleptic_gregorian",
        time_unit="ns",
    )
    assert out_arr is None
    assert out_diag["ok"] is False
    assert out_diag["fallback_reason"] == "out_of_range"
    assert out_diag["index"] == 0

    fallback_vals, fb_diag = netcdfrust.decode_cf_datetime(
        np.array([0.0]),
        "days since 2500-01-01 00:00:00",
        "proleptic_gregorian",
        time_unit="ns",
    )
    assert fb_diag["used_cftime"] is True
    assert fallback_vals[0].year == 2500


def test_standard_cutover_and_negative_years_match_cftime() -> None:
    units = "days since 1582-10-04 00:00:00"
    pre_arr, pre_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0, 1.0]), units, "standard", time_unit="s"
    )
    assert pre_arr is None
    assert pre_diag["fallback_reason"] == "pre_reform_standard"
    assert pre_diag["index"] == 0

    # High-level helper falls back deterministically to cftime across the reform jump.
    cf_vals, cf_diag = netcdfrust.decode_cf_datetime(np.array([0.0, 1.0]), units, "standard", time_unit="s")
    assert cf_diag["used_cftime"] is True
    ref = cftime.num2date([0.0, 1.0], units, calendar="standard")
    assert [(d.year, d.month, d.day) for d in cf_vals] == [(1582, 10, 4), (1582, 10, 15)]
    assert [(d.year, d.month, d.day) for d in ref] == [(1582, 10, 4), (1582, 10, 15)]

    # Post-reform timestamps starting at 1582-10-15 pack cleanly in standard calendar.
    post_arr, post_diag = netcdfrust.decode_cf_datetime64(
        np.array([1.0, 2.0, 10.0]), units, "standard", time_unit="s"
    )
    assert post_arr is not None
    assert post_diag["ok"] is True
    post_ref = cftime.num2date([1.0, 2.0, 10.0], units, calendar="standard")
    np.testing.assert_array_equal(post_arr.view("i8"), _cftime_to_epoch_i64(post_ref, "s").view("i8"))

    # Negative / BCE years under proleptic_gregorian match cftime astronomical numbering.
    bce_units = "days since 0001-01-01 00:00:00"
    bce_vals = np.array([-366.0, -1.0, 0.0], dtype=np.float64)
    bce_tuples = netcdfrust.decode_cf_times(bce_vals, bce_units, "proleptic_gregorian")
    bce_ref = cftime.num2date(bce_vals, bce_units, calendar="proleptic_gregorian", has_year_zero=True)
    for got_t, ref_dt in zip(bce_tuples, bce_ref, strict=True):
        assert got_t[:6] == (
            ref_dt.year,
            ref_dt.month,
            ref_dt.day,
            ref_dt.hour,
            ref_dt.minute,
            ref_dt.second,
        )
    bce_s = netcdfrust.decode_cf_times(bce_vals, bce_units, "proleptic_gregorian", time_unit="s")
    np.testing.assert_array_equal(bce_s.view("i8"), _cftime_to_epoch_i64(bce_ref, "s").view("i8"))


def test_exact_int64_and_uint64_precision_beyond_f64_mantissa(tmp_path: pathlib.Path) -> None:
    ns_units = "nanoseconds since 1970-01-01 00:00:00"
    exact_ns = 1_700_000_000_000_000_001

    # NumPy int64, NumPy uint64, and Python int list all preserve the low nanosecond bit.
    for payload in (
        np.array([exact_ns], dtype=np.int64),
        np.array([exact_ns], dtype=np.uint64),
        [exact_ns],
    ):
        arr = netcdfrust.decode_cf_times(payload, ns_units, "proleptic_gregorian", time_unit="ns")
        assert arr.dtype == np.dtype("datetime64[ns]")
        assert int(arr.view("i8")[0]) == exact_ns

        tuples = netcdfrust.decode_cf_times(payload, ns_units, "proleptic_gregorian")
        assert tuples[0][6] == 1

    # Exact int64 timedelta64[ns] beyond 2^53.
    td_in = np.array([exact_ns, -exact_ns], dtype=np.int64)
    td_out = netcdfrust.decode_cf_timedeltas(td_in, "nanoseconds", time_unit="ns")
    assert td_out.dtype == np.dtype("timedelta64[ns]")
    np.testing.assert_array_equal(td_out.view("i8"), td_in)

    # Overflow / NaT sentinel checks report out_of_range instead of wrapping or producing NaT.
    for bad_vals, bad_units in (
        (np.array([np.iinfo(np.int64).max], dtype=np.int64), "seconds since 1970-01-01 00:00:00"),
        (np.array([np.iinfo(np.uint64).max], dtype=np.uint64), ns_units),
        (np.array([np.iinfo(np.int64).min], dtype=np.int64), ns_units),
    ):
        bad_arr, bad_diag = netcdfrust.decode_cf_datetime64(
            bad_vals, bad_units, "proleptic_gregorian", time_unit="ns"
        )
        assert bad_arr is None
        assert bad_diag["ok"] is False
        assert bad_diag["fallback_reason"] == "out_of_range"

    # Integer standard calendar pre-reform check.
    pre_int, pre_diag = netcdfrust.decode_cf_datetime64(
        np.array([0], dtype=np.int64), "days since 1582-10-04 00:00:00", "standard", time_unit="s"
    )
    assert pre_int is None and pre_diag["fallback_reason"] == "pre_reform_standard"

    # NetCDF-4 int64 and uint64 file variables bypass f64 conversion in both modes.
    path = tmp_path / "exact_int64_time.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 2)
        t_i8 = nc.createVariable("time_i8", "i8", ("time",))
        t_i8.units = ns_units
        t_i8.calendar = "proleptic_gregorian"
        t_i8[:] = np.array([exact_ns, exact_ns + 7], dtype=np.int64)

        t_u8 = nc.createVariable("time_u8", "u8", ("time",))
        t_u8.units = ns_units
        t_u8.calendar = "proleptic_gregorian"
        t_u8[:] = np.array([exact_ns, exact_ns + 9], dtype=np.uint64)

    handle = netcdfrust.NcFileHandle.open(str(path))
    _m_i8, arr_i8 = handle.decode_cf_time_variable("time_i8", time_unit="ns")
    np.testing.assert_array_equal(arr_i8.view("i8"), np.array([exact_ns, exact_ns + 7], dtype=np.int64))
    _m_i8t, tup_i8 = handle.decode_cf_time_variable("time_i8")
    assert [t[6] for t in tup_i8] == [1, 8]
    _m_u8, arr_u8, diag_u8 = handle.decode_cf_time_variable_checked("time_u8", time_unit="ns")
    assert diag_u8["ok"] is True
    np.testing.assert_array_equal(arr_u8.view("i8"), np.array([exact_ns, exact_ns + 9], dtype=np.int64))

    # Integer CDO YYYYMMDD path.
    cdo_int = netcdfrust.decode_cf_day_as_format(
        np.array([20240115], dtype=np.int64), "proleptic_gregorian", time_unit="s"
    )
    assert cdo_int[0] == np.datetime64("2024-01-15T00:00:00", "s")


@pytest.mark.parametrize("calendar", ["360_day", "noleap", "all_leap", "julian"])
def test_non_gregorian_calendars_trigger_cftime_fallback(calendar: str) -> None:
    units = "days since 2000-01-01 00:00:00"
    arr, diag = netcdfrust.decode_cf_datetime64(np.array([0.0, 59.0]), units, calendar, time_unit="s")
    assert arr is None
    assert diag["ok"] is False
    assert diag["fallback_reason"] == "non_gregorian_calendar"

    vals, high_diag = netcdfrust.decode_cf_datetime(np.array([0.0, 59.0]), units, calendar, time_unit="s")
    assert high_diag["used_cftime"] is True
    ref = cftime.num2date([0.0, 59.0], units, calendar=calendar)
    assert [(d.year, d.month, d.day) for d in vals] == [(d.year, d.month, d.day) for d in ref]


def test_auto_resolution_rounding_and_dyadic_parity() -> None:
    units = "seconds since 2000-01-01 00:00:00"
    # Whole seconds -> s
    s_arr, s_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0, 1.0, 60.0]), units, "proleptic_gregorian", time_unit="auto"
    )
    assert s_arr is not None and s_diag["unit"] == "s"

    # Millisecond step -> ms
    ms_arr, ms_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0, 1_000_000_000.125]), units, "proleptic_gregorian", time_unit="auto"
    )
    assert ms_arr is not None and ms_diag["unit"] == "ms"
    assert ms_arr[1] == np.datetime64("2031-09-09T01:46:40.125", "ms")

    # Microsecond step -> us
    us_arr, us_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0, 0.000001]), units, "proleptic_gregorian", time_unit="auto"
    )
    assert us_arr is not None and us_diag["unit"] == "us"

    # Sub-second without rounding rejected under fixed "s", allowed when allow_rounding=True.
    sub_arr, sub_diag = netcdfrust.decode_cf_datetime64(
        np.array([0.0, 1.5]), units, "proleptic_gregorian", time_unit="s", allow_rounding=False
    )
    assert sub_arr is None and sub_diag["fallback_reason"] == "sub_unit_precision_loss"
    rounded = netcdfrust.decode_cf_times(
        np.array([0.0, 1.5]), units, "proleptic_gregorian", time_unit="s", allow_rounding=True
    )
    np.testing.assert_array_equal(
        rounded,
        np.array(["2000-01-01T00:00:00", "2000-01-01T00:00:02"], dtype="datetime64[s]"),
    )

    # Non-contiguous float64 slice and integer/float32 inputs.
    full = np.arange(0.0, 10.0, 1.0, dtype=np.float64)
    strided = netcdfrust.decode_cf_times(full[::2], units, "proleptic_gregorian", time_unit="s")
    assert len(strided) == 5
    int_in = netcdfrust.decode_cf_times(
        np.array([0, 2, 4], dtype=np.int64), units, "proleptic_gregorian", time_unit="s"
    )
    assert int_in.dtype == np.dtype("datetime64[s]")
    f32_in = netcdfrust.decode_cf_times(
        np.array([0.0, 2.0], dtype=np.float32), units, "proleptic_gregorian", time_unit="s"
    )
    assert f32_in.dtype == np.dtype("datetime64[s]")

    # Empty array preserves unit-specific dtype.
    empty_ns = netcdfrust.decode_cf_times(
        [], "nanoseconds since 2024-01-01", "proleptic_gregorian", time_unit="auto"
    )
    assert empty_ns.dtype == np.dtype("datetime64[ns]") and empty_ns.size == 0

    # Calendar 'none' and non-finite input surface diagnostics and raise in strict helper.
    none_arr, none_diag = netcdfrust.decode_cf_datetime64([0.0], units, "none", time_unit="s")
    assert none_arr is None and none_diag["fallback_reason"] == "calendar_none"
    nan_arr, nan_diag = netcdfrust.decode_cf_datetime64(
        [0.0, float("nan")], units, "proleptic_gregorian", time_unit="s"
    )
    assert nan_arr is None and nan_diag["fallback_reason"] == "non_finite_value"
    assert nan_diag["index"] == 1
    with pytest.raises(ValueError, match="non_finite_value"):
        netcdfrust.decode_cf_datetime([float("nan")], units, "proleptic_gregorian", time_unit="s")


def test_timedeltas_day_as_format_and_classification() -> None:
    td = netcdfrust.decode_cf_timedeltas(np.array([0.0, 1.5, -2.0]), "hours", time_unit="s")
    assert td.dtype == np.dtype("timedelta64[s]")
    np.testing.assert_array_equal(td.view("i8"), np.array([0, 5400, -7200], dtype=np.int64))

    td_auto = netcdfrust.decode_cf_timedeltas([0.0, 0.25], "milliseconds", time_unit="auto")
    assert td_auto.dtype == np.dtype("timedelta64[us]")
    np.testing.assert_array_equal(td_auto.view("i8"), np.array([0, 250], dtype=np.int64))

    td_sub, td_sub_diag = netcdfrust.decode_cf_timedelta64([0.0, 0.5], "seconds", time_unit="s")
    assert td_sub is None and td_sub_diag["ok"] is False
    assert td_sub_diag["fallback_reason"] == "sub_unit_precision_loss"
    td_oor, td_oor_diag = netcdfrust.decode_cf_timedelta64([1e20], "days", time_unit="ns")
    assert td_oor is None and td_oor_diag["fallback_reason"] == "out_of_range"
    with pytest.raises(ValueError):
        netcdfrust.decode_cf_timedeltas([1.0], "months", time_unit="s")

    cdo_vals = np.array([20240115.0, 20240115.5, 20240229.25], dtype=np.float64)
    cdo_tuples = netcdfrust.decode_cf_day_as_format(cdo_vals, "proleptic_gregorian")
    assert cdo_tuples == [
        (2024, 1, 15, 0, 0, 0, 0),
        (2024, 1, 15, 12, 0, 0, 0),
        (2024, 2, 29, 6, 0, 0, 0),
    ]
    cdo_dt = netcdfrust.decode_cf_day_as_format(cdo_vals, "proleptic_gregorian", time_unit="s")
    np.testing.assert_array_equal(
        cdo_dt,
        np.array(
            ["2024-01-15T00:00:00", "2024-01-15T12:00:00", "2024-02-29T06:00:00"],
            dtype="datetime64[s]",
        ),
    )

    k_since = netcdfrust.classify_cf_time_units("days since 2000-01-01", "proleptic_gregorian")
    assert k_since is not None and k_since["kind"] == "since"
    k_dur = netcdfrust.classify_cf_time_units("hours", "standard")
    assert k_dur == {"kind": "duration", "unit": "hours"}
    k_cdo = netcdfrust.classify_cf_time_units("day as %Y%m%d.%f", "standard")
    assert k_cdo == {"kind": "day_as_format"}
    assert netcdfrust.classify_cf_time_units("meters", "standard") is None


def test_file_handle_wrf_cdo_duration_and_time_variables(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "cf_time_bridge.nc"
    wrf_rows = [b"2024-07-01_00:00:00", b"2024-07-01 06:00:00", b"2024-07-01T12:30:00"]
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("Time", 3)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("step", 2)
        nc.createDimension("cdo_t", 2)

        times = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for idx, row in enumerate(wrf_rows):
            times[idx, :] = np.frombuffer(row, dtype="S1")

        step = nc.createVariable("step", "f8", ("step",))
        step.units = "hours"
        step[:] = np.array([0.0, 6.0])

        cdo = nc.createVariable("cdo_t", "f8", ("cdo_t",))
        cdo.units = "day as %Y%m%d.%f"
        cdo.calendar = "proleptic_gregorian"
        cdo[:] = np.array([20250101.0, 20250102.5])

        future = nc.createVariable("future", "f8", ("step",))
        future.standard_name = "time"
        future.axis = "T"
        future.units = "days since 2500-01-01 00:00:00"
        future.calendar = "proleptic_gregorian"
        future[:] = np.array([0.0, 1.0])

    handle = netcdfrust.NcFileHandle.open(str(path))
    found, errs = handle.cf_time_variables()
    assert errs == []
    by_name = {entry["name"]: entry for entry in found}
    assert by_name["Times"]["kind"] == "char"
    assert by_name["step"]["kind"] == "duration"
    assert by_name["cdo_t"]["kind"] == "day_as_format"
    assert by_name["future"]["kind"] == "since"

    wrf_tuples = netcdfrust.decode_wrf_times(handle, "Times")
    assert [t[:6] for t in wrf_tuples] == [
        (2024, 7, 1, 0, 0, 0),
        (2024, 7, 1, 6, 0, 0),
        (2024, 7, 1, 12, 30, 0),
    ]
    wrf_dt = handle.decode_wrf_times("Times", time_unit="s")
    assert wrf_dt.dtype == np.dtype("datetime64[s]")
    np.testing.assert_array_equal(
        wrf_dt,
        np.array(
            ["2024-07-01T00:00:00", "2024-07-01T06:00:00", "2024-07-01T12:30:00"],
            dtype="datetime64[s]",
        ),
    )

    step_meta, step_td = handle.decode_cf_time_variable("step", time_unit="s")
    assert step_meta["kind"] == "duration"
    assert step_td.dtype == np.dtype("timedelta64[s]")
    np.testing.assert_array_equal(step_td.view("i8"), np.array([0, 21600], dtype=np.int64))

    cdo_meta, cdo_dt = handle.decode_cf_time_variable("cdo_t", time_unit="s")
    assert cdo_meta["kind"] == "day_as_format"
    np.testing.assert_array_equal(
        cdo_dt,
        np.array(["2025-01-01T00:00:00", "2025-01-02T12:00:00"], dtype="datetime64[s]"),
    )

    fut_meta, fut_arr, fut_diag = handle.decode_cf_time_variable_checked("future", time_unit="ns")
    assert fut_meta["calendar"] == "proleptic_gregorian"
    assert fut_arr is None and fut_diag["fallback_reason"] == "out_of_range"
    fut_meta_s, fut_arr_s, fut_diag_s = handle.decode_cf_time_variable_checked("future", time_unit="s")
    assert fut_meta_s["kind"] == "since"
    assert fut_arr_s is not None and fut_diag_s["ok"] is True


def test_one_million_hourly_decode_speed_and_memory() -> None:
    values = np.arange(1_000_000, dtype=np.float64)
    units = "hours since 2000-01-01 00:00:00"

    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    tuples = netcdfrust.decode_cf_times(values, units, "proleptic_gregorian")
    t_tuple = time.perf_counter() - t0
    _, peak_tuple = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(tuples) == 1_000_000
    del tuples
    gc.collect()

    tracemalloc.start()
    t1 = time.perf_counter()
    packed = netcdfrust.decode_cf_times(values, units, "proleptic_gregorian", time_unit="s")
    t_packed = time.perf_counter() - t1
    _, peak_packed = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert packed.shape == (1_000_000,)
    assert packed.dtype == np.dtype("datetime64[s]")
    assert packed[0] == np.datetime64("2000-01-01T00:00:00", "s")
    assert packed[-1] == np.datetime64("2000-01-01T00:00:00", "s") + np.timedelta64(999_999, "h")

    # Packed i64 array should be much faster and use far less Python heap memory.
    assert t_packed < t_tuple, f"packed={t_packed:.4f}s tuple={t_tuple:.4f}s"
    assert peak_packed < peak_tuple, f"peak_packed={peak_packed} peak_tuple={peak_tuple}"
    print(
        f"\n[bench 1M hourly] tuple={t_tuple * 1000:.2f}ms (peak={peak_tuple / 1e6:.2f}MB) "
        f"packed_s={t_packed * 1000:.2f}ms (peak={peak_packed / 1e6:.2f}MB) "
        f"speedup={t_tuple / max(t_packed, 1e-9):.1f}x"
    )


def test_time_decode_module_lazy_imports() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfrust.time_decode\n"
        "bad = [m for m in ('numpy', 'xarray', 'pandas', 'cftime') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_cf_time_decoders_accept_2d_narrow_float16_and_big_endian_arrays() -> None:
    int_dtypes = ["i1", "u1", "i2", "u2", ">i2", ">u2", ">i4", ">u4", ">i8", ">u8"]
    float_dtypes = ["f2", ">f2", ">f4", ">f8"]
    base_ints = np.array([[0, 1], [2, 3]], dtype=np.int64)
    base_floats = np.array([[0.0, 1.5], [2.0, 3.5]], dtype=np.float64)
    base_days = np.array([[20240101, 20240102], [20240103, 20240104]], dtype=np.int32)

    for dt in int_dtypes:
        arr = base_ints.astype(dt)
        tuples = netcdfrust.decode_cf_times(arr, "days since 2024-01-01", "proleptic_gregorian")
        assert len(tuples) == 2 and len(tuples[0]) == 2
        assert tuples[1][1] == (2024, 1, 4, 0, 0, 0, 0)

        dt64, diag = netcdfrust.decode_cf_datetime64(
            arr, "days since 2024-01-01", "proleptic_gregorian", time_unit="s"
        )
        assert diag["ok"] is True
        assert dt64.shape == (2, 2)
        assert dt64[1, 1] == np.datetime64("2024-01-04T00:00:00", "s")

        td = netcdfrust.decode_cf_timedeltas(arr, "hours", time_unit="s")
        assert td.shape == (2, 2)
        assert td[1, 0] == np.timedelta64(7200, "s")

        td64, td_diag = netcdfrust.decode_cf_timedelta64(arr, "hours", time_unit="s")
        assert td_diag["ok"] is True
        assert td64.shape == (2, 2)
        assert td64[1, 1] == np.timedelta64(10800, "s")

        if np.dtype(dt).itemsize >= 4:
            day_arr = base_days.astype(dt)
            day_dt = netcdfrust.decode_cf_day_as_format(day_arr, "proleptic_gregorian", time_unit="s")
            assert day_dt.shape == (2, 2)
            assert day_dt[1, 1] == np.datetime64("2024-01-04T00:00:00", "s")

    # Large non-native int64 preserves exact i128 precision in 2-D arrays.
    exact_big = np.array([[1_700_000_000_000_000_001, 1_700_000_000_000_000_007]], dtype=">i8")
    ns_arr, ns_diag = netcdfrust.decode_cf_datetime64(
        exact_big, "nanoseconds since 1970-01-01", "proleptic_gregorian", time_unit="ns"
    )
    assert ns_diag["ok"] is True
    assert ns_arr.shape == (1, 2)
    assert ns_arr.view(np.int64)[0, 0] == 1_700_000_000_000_000_001
    assert ns_arr.view(np.int64)[0, 1] == 1_700_000_000_000_000_007

    for dt in float_dtypes:
        f_arr = base_floats.astype(dt)
        f_tuples = netcdfrust.decode_cf_times(f_arr, "days since 2024-01-01", "proleptic_gregorian")
        assert len(f_tuples) == 2 and f_tuples[0][1] == (2024, 1, 2, 12, 0, 0, 0)

        f_dt64, f_diag = netcdfrust.decode_cf_datetime64(
            f_arr, "days since 2024-01-01", "proleptic_gregorian", time_unit="s"
        )
        assert f_diag["ok"] is True
        assert f_dt64.shape == (2, 2)
        assert f_dt64[1, 1] == np.datetime64("2024-01-04T12:00:00", "s")

        f_td = netcdfrust.decode_cf_timedeltas(f_arr, "hours", time_unit="s")
        assert f_td.shape == (2, 2)
        assert f_td[0, 1] == np.timedelta64(5400, "s")

        f_td64, f_td_diag = netcdfrust.decode_cf_timedelta64(f_arr, "hours", time_unit="s")
        assert f_td_diag["ok"] is True
        assert f_td64[1, 1] == np.timedelta64(12600, "s")

        if np.dtype(dt).itemsize == 2:
            f_day = np.array([[10104.0, 10112.0]], dtype=dt)
            day_out = netcdfrust.decode_cf_day_as_format(f_day, "proleptic_gregorian")
            assert day_out == [[(1, 1, 4, 0, 0, 0, 0), (1, 1, 12, 0, 0, 0, 0)]]
        else:
            f_day = np.array([[20240101.5, 20240102.0]], dtype=dt)
            day_out = netcdfrust.decode_cf_day_as_format(f_day, "proleptic_gregorian")
            assert len(day_out) == 1 and len(day_out[0]) == 2

    with pytest.raises(ValueError, match="boolean"):
        netcdfrust.decode_cf_times(np.array([[True, False]]), "days since 2024-01-01")
