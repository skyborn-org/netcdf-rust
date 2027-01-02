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


def test_repr_summary_helpers_and_format_bytes() -> None:
    from netcdfrust import _repr

    assert _repr.format_bytes(0) == "0 B"
    assert _repr.format_bytes(512) == "512 B"
    assert _repr.format_bytes(2048) == "2.00 KiB"
    assert _repr.format_bytes(3 * 1024 * 1024) == "3.00 MiB"
    assert _repr.format_value_list([]) == "(none)"
    assert "... (+2 more)" in _repr.format_value_list([f"v{i}" for i in range(14)])

    xss = "<script>alert('x')</script>"
    rows = [(f"k{i}", xss if i == 0 else i) for i in range(15)]
    text = _repr.render_summary_text(
        "netcdfrust.Summary",
        subtitle=xss,
        badges=["b1"],
        fields=[("size", _repr.format_bytes(4096)), ("note", xss)],
        table=("Items (15)", ("k", "v"), rows, 15),
    )
    html_out = _repr.render_summary_html(
        "netcdfrust.Summary",
        subtitle=xss,
        badges=["b1"],
        fields=[("size", _repr.format_bytes(4096)), ("note", xss)],
        table=("Items (15)", ("k", "v"), rows, 15),
    )
    assert "4.00 KiB" in text
    assert "... (3 more)" in text
    assert "ncr-card" in html_out
    assert "ncr-kv" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in html_out
    assert "... (3 more)" in html_out
    assert "(empty)" in _repr.render_summary_html("netcdfrust.Empty")


def test_display_source_name_strips_url_userinfo_and_query() -> None:
    from netcdfrust._repr import display_source_name

    assert display_source_name(None) is None
    assert display_source_name("") is None

    # Pathless URLs must strip userinfo, query, and fragment instead of returning netloc.
    pathless_https = "https://user:secret@example.com/?token=x#frag"
    label = display_source_name(pathless_https)
    assert label == "example.com"
    assert "user" not in label and "secret" not in label and "token" not in label

    s3_label = display_source_name("s3://ak:sk@bucket/")
    assert s3_label == "bucket"
    assert "ak" not in s3_label and "sk" not in s3_label
    assert display_source_name("s3://ak:sk@bucket") == "bucket"

    # IPv6 hosts retain brackets and valid ports without leaking userinfo.
    ipv6_label = display_source_name("https://user:secret@[::1]:8443/?token=x")
    assert ipv6_label == "[::1]:8443"
    assert "secret" not in ipv6_label
    assert display_source_name("https://user:secret@[2001:db8::1]/?token=x") == "[2001:db8::1]"

    # URLs with a non-empty path derive basename while stripping userinfo and query.
    path_label = display_source_name("https://user:secret@example.com/nested/obs.nc?token=x#v")
    assert path_label == "obs.nc"
    assert display_source_name("https://user:secret@example.com/nested/dir/?token=x") == "dir"

    # Malformed port or IPv6 authority must never leak embedded credentials.
    bad_port = display_source_name("https://user:secret@example.com:notaport/?token=x")
    assert bad_port is not None
    assert "user" not in bad_port and "secret" not in bad_port and "token" not in bad_port
    assert "example.com" in bad_port

    bad_ipv6 = display_source_name("https://user:secret@[::1/?token=x")
    assert bad_ipv6 is not None
    assert "user" not in bad_ipv6 and "secret" not in bad_ipv6 and "token" not in bad_ipv6

    empty_host = display_source_name("https://user:secret@/?token=x")
    assert empty_host is not None
    assert "user" not in empty_host and "secret" not in empty_host

    # Chained fsspec URIs must peel "::" segments and never leak embedded credentials.
    chained_https = display_source_name("simplecache::https://user:secret@example.com/?token=x")
    assert chained_https == "example.com"
    assert "user" not in chained_https and "secret" not in chained_https and "token" not in chained_https

    chained_s3 = display_source_name("simplecache::s3://ak:sk@bucket/")
    assert chained_s3 == "bucket"
    assert "ak" not in chained_s3 and "sk" not in chained_s3

    chained_zip = display_source_name("zip://inner.nc::https://user:secret@example.com/?token=x")
    assert chained_zip == "inner.nc"
    assert "secret" not in chained_zip

    chained_zip_sub = display_source_name(
        "simplecache::zip://sub/inner.nc::https://user:secret@example.com/archive.zip?token=x"
    )
    assert chained_zip_sub == "inner.nc"

    chained_zip_empty = display_source_name("zip://::https://user:secret@example.com/?token=x")
    assert chained_zip_empty == "example.com"

    chained_malformed = display_source_name("simplecache::https://user:secret@[::1/?token=x")
    assert chained_malformed is not None
    assert "user" not in chained_malformed and "secret" not in chained_malformed
    assert "token" not in chained_malformed

    chained_ipv6 = display_source_name("simplecache::https://user:secret@[::1]:8443/?token=x")
    assert chained_ipv6 == "[::1]:8443"
    assert "secret" not in chained_ipv6

    chained_zip_ipv6 = display_source_name("zip://inner.nc::https://user:secret@[2001:db8::1]/a.zip?token=x")
    assert chained_zip_ipv6 == "inner.nc"

    nested_colon = display_source_name("simplecache:https://user:secret@example.com/?token=x")
    assert nested_colon == "example.com"

    query_colons = display_source_name("https://user:secret@example.com/?q=a::/b/c")
    assert query_colons == "example.com"

    # Plain local file paths preserve basename semantics (including "::" in filenames).
    assert display_source_name("/var/data/climate/tas_2025.nc") == "tas_2025.nc"
    assert display_source_name("/var/data/a/b::c.nc") == "b::c.nc"
    assert display_source_name("tas_2025.nc") == "tas_2025.nc"
    assert display_source_name("/") == "/"


def test_compat_h5netcdf_repr_html_escaping_and_closed(tmp_path: Path) -> None:
    from netcdfrust import compat_h5netcdf as h5nc

    nc_path = tmp_path / "h5nc_sample.nc"
    _write_sample_nc4(nc_path)

    f = h5nc.File(nc_path, "r")
    f_text = repr(f)
    f_html = f._repr_html_()
    assert "netcdfrust.compat_h5netcdf.File" in f_text
    assert "var_0(time, lat)" in f_text
    assert "time=2 (unlimited)" in f_text
    assert "ncr-card" in f_html
    assert "<script>" not in f_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in f_html

    grp = f.groups["sub<grp>"]
    assert "netcdfrust.compat_h5netcdf.Group" in repr(grp)
    g_html = grp._repr_html_()
    assert "ncr-card" in g_html
    assert "<b>group</b>" not in g_html
    assert "&lt;b&gt;group&lt;/b&gt;" in g_html

    var = f.variables["var_0"]
    assert "netcdfrust.compat_h5netcdf.Variable" in repr(var)
    assert "units: K" in repr(var)
    assert "ncr-card" in var._repr_html_()

    dim = f.dimensions["time"]
    assert "netcdfrust.compat_h5netcdf.Dimension" in repr(dim)
    assert "unlimited" in repr(dim)
    assert "ncr-card" in dim._repr_html_()

    dims = f.dimensions
    assert "netcdfrust.compat_h5netcdf.Dimensions" in repr(dims)
    assert "2 dims" in repr(dims)
    assert "ncr-card" in dims._repr_html_()

    attrs = f.attrs
    assert "netcdfrust.compat_h5netcdf.Attributes" in repr(attrs)
    a_html = attrs._repr_html_()
    assert "ncr-card" in a_html
    assert "<script>" not in a_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in a_html

    var_attrs = var.attrs
    assert "units" in repr(var_attrs)
    assert "ncr-card" in var_attrs._repr_html_()

    # Empty attributes / dimensions on a fresh group
    empty_path = tmp_path / "h5nc_empty.nc"
    with h5nc.File(empty_path, "w") as ef:
        assert "(empty)" in repr(ef.attrs)
        assert "(empty)" in ef.attrs._repr_html_()
        assert "(empty)" in repr(ef.dimensions)
        assert "(empty)" in ef.dimensions._repr_html_()

    f.close()
    for obj in (f, grp, var, dim, dims, attrs, var_attrs):
        closed_text = repr(obj)
        closed_html = obj._repr_html_()
        assert "CLOSED" in closed_text
        assert "CLOSED" in closed_html
        assert "ncr-badge-closed" in closed_html
        assert "var_0(time, lat)" not in closed_text
        assert "units: K" not in closed_text


def test_compat_h5netcdf_legacyapi_repr_html_and_closed(tmp_path: Path) -> None:
    from netcdfrust.compat_h5netcdf import legacyapi

    nc_path = tmp_path / "legacy_sample.nc"
    _write_sample_nc4(nc_path)

    ds = legacyapi.Dataset(nc_path, "r")
    assert "netcdfrust.compat_h5netcdf.legacyapi.Dataset" in repr(ds)
    assert "ncr-card" in ds._repr_html_()
    assert "<script>" not in ds._repr_html_()

    grp = ds.groups["sub<grp>"]
    assert "netcdfrust.compat_h5netcdf.legacyapi.Group" in repr(grp)
    assert "ncr-card" in grp._repr_html_()

    var = ds.variables["var_0"]
    assert "netcdfrust.compat_h5netcdf.legacyapi.Variable" in repr(var)
    assert "ncr-card" in var._repr_html_()

    dim = ds.dimensions["lat"]
    assert "netcdfrust.compat_h5netcdf.legacyapi.Dimension" in repr(dim)
    assert "ncr-card" in dim._repr_html_()

    ds.close()
    for obj in (ds, grp, var, dim):
        assert "CLOSED" in repr(obj)
        assert "CLOSED" in obj._repr_html_()
        assert "ncr-badge-closed" in obj._repr_html_()


def test_netcdf_catalog_repr_html_escaping_and_closed(tmp_path: Path) -> None:
    from netcdfrust import NetcdfCatalog

    # Empty in-memory catalog
    empty_cat = NetcdfCatalog(":memory:")
    assert "netcdfrust.NetcdfCatalog" in repr(empty_cat)
    assert "0 files" in repr(empty_cat)
    assert "ncr-card" in empty_cat._repr_html_()
    empty_cat.close()
    assert "CLOSED" in repr(empty_cat)
    assert "ncr-badge-closed" in empty_cat._repr_html_()

    # Populated catalog with HTML-special path
    nc_path = tmp_path / "cat_data.nc"
    with compat.Dataset(nc_path, "w", format="NETCDF4") as ds:
        ds.createDimension("lat", 2)
        ds.createDimension("lon", 3)
        lat = ds.createVariable("lat", "f4", ("lat",))
        lon = ds.createVariable("lon", "f4", ("lon",))
        temp = ds.createVariable("temp<xss>", "f4", ("lat", "lon"))
        lat[:] = np.array([10.0, 20.0], dtype=np.float32)
        lon[:] = np.array([100.0, 110.0, 120.0], dtype=np.float32)
        temp[:] = np.zeros((2, 3), dtype=np.float32)

    db_path = tmp_path / "cat_<img src=x>.sqlite"
    cat = NetcdfCatalog(db_path)
    cat.build([str(nc_path)])
    text = repr(cat)
    html_out = cat._repr_html_()
    assert "netcdfrust.NetcdfCatalog" in text
    assert "1 files" in text
    assert "NETCDF4=1" in text
    assert "temp<xss>" in text
    assert "ncr-card" in html_out
    assert "<img src=x>" not in html_out
    assert "&lt;img src=x&gt;" in html_out
    assert "temp&lt;xss&gt;" in html_out

    cat.close()
    assert "CLOSED" in repr(cat)
    closed_html = cat._repr_html_()
    assert "CLOSED" in closed_html
    assert "ncr-badge-closed" in closed_html
