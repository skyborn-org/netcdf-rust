"""Tests for unified plain-text __repr__() and escaped _repr_html_() views in netcdf-rust."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import netcdfrust
from netcdfrust import compat
from netcdfrust import compat_h5py as h5py


def _write_sample_nc4(path: Path, *, n_vars: int = 2, title: str = "Demo <script>alert(1)</script>") -> None:
    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", 4)
        ds.setncattr("title", title)
        ds.setncattr("notes", 'a & b "quoted"')
        for i in range(n_vars):
            v = ds.createVariable(f"var_{i}", "f4", ("time", "lat"))
            v.setncattr("units", "K" if i == 0 else f"u_{i}")
            v[:] = np.arange(8, dtype=np.float32).reshape(2, 4)
        grp = ds.createGroup("sub<grp>")
        grp.createDimension("x", 3)
        gv = grp.createVariable("gvar", "i4", ("x",))
        gv[:] = np.array([1, 2, 3], dtype=np.int32)
        grp.setncattr("desc", "<b>group</b>")


def test_netcdf_dataset_and_variable_repr_html_and_closed(tmp_path: Path) -> None:
    nc_path = tmp_path / "sample.nc"
    _write_sample_nc4(nc_path)

    ds = netcdfrust.open(nc_path)
    text = repr(ds)
    html_out = ds._repr_html_()

    assert "netcdfrust.NetcdfDataset" in text
    assert "time=2 (unlimited)" in text
    assert "var_0(time, lat)" in text
    assert "sub<grp>" in text

    assert "ncr-card" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "sub&lt;grp&gt;" in html_out
    assert "&quot;quoted&quot;" in html_out

    var = ds.variables["var_0"]
    vtext = repr(var)
    vhtml = var._repr_html_()
    assert "netcdfrust.NetcdfVariable" in vtext
    assert "var_0" in vtext
    assert "units: K" in vtext
    assert "ncr-card" in vhtml
    assert "float32" in vhtml

    ds.close()
    assert "CLOSED" in repr(ds)
    closed_html = ds._repr_html_()
    assert "CLOSED" in closed_html
    assert "ncr-badge-closed" in closed_html


def test_netcdf_dataset_truncation_and_metadata_only(tmp_path: Path) -> None:
    nc_path = tmp_path / "many_vars.nc"
    _write_sample_nc4(nc_path, n_vars=16, title="normal")

    with netcdfrust.open(nc_path) as ds:
        text = repr(ds)
        html_out = ds._repr_html_()
        assert "... (4 more)" in text
        assert "... (4 more)" in html_out


def test_compat_dataset_group_variable_and_closed(tmp_path: Path) -> None:
    nc_path = tmp_path / "compat.nc"
    _write_sample_nc4(nc_path)

    ds = compat.Dataset(nc_path, "r")
    text = repr(ds)
    html_out = ds._repr_html_()
    assert "netcdfrust.compat.Dataset" in text
    assert "NETCDF4" in text
    assert "var_0(time, lat)" in text
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    grp = ds.groups["sub<grp>"]
    gtext = repr(grp)
    ghtml = grp._repr_html_()
    assert "netcdfrust.compat.Group" in gtext
    assert "gvar(x)" in gtext
    assert "<b>group</b>" not in ghtml
    assert "&lt;b&gt;group&lt;/b&gt;" in ghtml

    v = ds.variables["var_0"]
    assert "netcdfrust.compat.Variable" in repr(v)
    assert "ncr-card" in v._repr_html_()

    ds.close()
    assert "CLOSED" in repr(ds)
    assert "CLOSED" in ds._repr_html_()
    assert "CLOSED" in repr(grp)
    assert "CLOSED" in grp._repr_html_()
    assert "CLOSED" in repr(v)
    assert "CLOSED" in v._repr_html_()


def test_compat_mfdataset_and_mfvariable_repr_html_and_closed(tmp_path: Path) -> None:
    paths = []
    for idx in range(2):
        p = tmp_path / f"mf_{idx}.nc"
        with compat.Dataset(p, "w", format="NETCDF4") as ds:
            ds.createDimension("time", None)
            ds.createDimension("x", 2)
            ds.setncattr("title", "<mf>&test")
            v = ds.createVariable("temp", "f4", ("time", "x"))
            v.setncattr("units", "K")
            v[:] = np.full((2, 2), float(idx), dtype=np.float32)
        paths.append(p)

    mf = compat.MFDataset(paths)
    text = repr(mf)
    html_out = mf._repr_html_()
    assert "netcdfrust.compat.MFDataset" in text
    assert "files=2" in text
    assert "temp(time, x)" in text
    assert "<mf>" not in html_out
    assert "&lt;mf&gt;&amp;test" in html_out

    mfv = mf.variables["temp"]
    assert "netcdfrust.compat._MFVariable" in repr(mfv)
    assert "concat_axis: 0" in repr(mfv)
    assert "ncr-card" in mfv._repr_html_()

    mf.close()
    assert "CLOSED" in repr(mf)
    assert "CLOSED" in mf._repr_html_()


def test_compat_h5py_file_group_dataset_repr_html_and_closed(tmp_path: Path) -> None:
    h5_path = tmp_path / "sample.h5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["title"] = "<h5-xss>"
        ds = f.create_dataset("data", data=np.arange(6, dtype=np.float32).reshape(2, 3))
        ds.attrs["units"] = "m/s"
        grp = f.create_group("nested")
        grp.attrs["info"] = "<em>hi</em>"
        grp.create_dataset("sub", data=np.array([1, 2], dtype=np.int32))

    f = h5py.File(h5_path, "r")
    assert "netcdfrust.compat_h5py.File" in repr(f)
    assert "data" in repr(f)
    f_html = f._repr_html_()
    assert "ncr-card" in f_html
    assert "<h5-xss>" not in f_html
    assert "&lt;h5-xss&gt;" in f_html

    grp = f["nested"]
    assert "netcdfrust.compat_h5py.Group" in repr(grp)
    g_html = grp._repr_html_()
    assert "<em>hi</em>" not in g_html
    assert "&lt;em&gt;hi&lt;/em&gt;" in g_html

    dset = f["data"]
    assert "netcdfrust.compat_h5py.Dataset" in repr(dset)
    assert "float32" in repr(dset)
    assert "ncr-card" in dset._repr_html_()

    f.close()
    assert "CLOSED" in repr(f)
    assert "CLOSED" in f._repr_html_()
    assert "CLOSED" in repr(grp)
    assert "CLOSED" in grp._repr_html_()
    assert "CLOSED" in repr(dset)
    assert "CLOSED" in dset._repr_html_()


def test_repr_helpers_accept_default_none_attrs() -> None:
    from netcdfrust import _repr

    assert "Demo" in _repr.render_schema_text("Demo")
    assert "ncr-card" in _repr.render_schema_html("Demo")
    assert "v" in _repr.render_variable_text("Var", "v", shape=(2,), dtype="float32")
    assert "ncr-card" in _repr.render_variable_html("Var", "v", shape=(2,), dtype="float32")
    assert "Grp" in _repr.render_h5_group_text("Grp", "/")
    assert "ncr-card" in _repr.render_h5_group_html("Grp", "/")


def test_repr_html_contrast_tokens_and_scroll_wrapper() -> None:
    from netcdfrust import _repr

    html_out = _repr.render_schema_html(
        "netcdfrust.NetcdfDataset",
        variables=[("temp", ("time", "lat"), (2, 4), "float32")],
    )
    closed_html = _repr.render_closed_html("netcdfrust.NetcdfDataset", "sample.nc")

    for doc in (html_out, closed_html):
        assert "color-scheme: light dark;" in doc
        assert "rgba(128, 128, 128, 0.9)" not in doc
        assert "rgba(128, 128, 128, 0.85)" not in doc
        assert "--jp-error-color1" not in doc
        assert "rgba(200, 60, 60, 0.18)" not in doc
        assert "light-dark(#525252, #b8b8b8)" in doc
        assert "light-dark(#fde8e8, #5c1212)" in doc
        assert "light-dark(#9b1c1c, #fecaca)" in doc
        assert "@media (prefers-color-scheme: dark)" in doc

    assert ".ncr-table-wrap:focus-visible" in html_out
    assert (
        "<div class='ncr-table-wrap' tabindex='0' role='region' aria-label='Variables (1)'>"
        "<table class='ncr-table'><thead><tr>"
        "<th scope='col'>name</th><th scope='col'>dims</th>"
        "<th scope='col'>shape</th><th scope='col'>dtype</th>"
        "</tr></thead>"
    ) in html_out
