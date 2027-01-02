"""Contract tests for unified CLI --json flags, human-readable defaults, and JSON stderr errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from netcdfrust.cli import _KNOWN_COMMANDS, _build_parser
from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset


def _collect_leaf_parsers(
    parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()
) -> dict[str, argparse.ArgumentParser]:
    subparsers_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subparsers_actions:
        return {" ".join(prefix): parser} if prefix else {}
    leaves: dict[str, argparse.ArgumentParser] = {}
    for sp_action in subparsers_actions:
        for name, sub in sp_action.choices.items():
            leaves.update(_collect_leaf_parsers(sub, (*prefix, name)))
    return leaves


def _option_strings(parser: argparse.ArgumentParser) -> set[str]:
    return {opt for action in parser._actions for opt in action.option_strings}


def _make_sample_nc4(path: Path, *, offset: float = 0.0) -> Path:
    with CompatDataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.12"
        ds.title = "CLI contract fixture"
        ds.createDimension("time", None)
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 4)

        t = ds.createVariable("time", "f8", ("time",), chunksizes=(1,))
        t.units = "days since 2025-01-01 00:00:00"
        t[:] = np.array([0.0 + offset, 1.0 + offset], dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.array([-10.0, 0.0, 10.0], dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float32)

        tas = ds.createVariable("tas", "f4", ("time", "lat", "lon"), chunksizes=(1, 3, 4), zlib=True)
        tas.units = "K"
        tas.standard_name = "air_temperature"
        tas[:] = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 280.0 + offset
    return path


def _assert_not_raw_json(text: str) -> None:
    stripped = text.strip()
    assert stripped, "expected non-empty human-readable summary"
    assert not stripped.startswith("{"), f"expected human-readable summary, got JSON: {stripped!r}"
    with pytest.raises(json.JSONDecodeError):
        json.loads(stripped)


def test_every_subcommand_registers_json_flag() -> None:
    parser = _build_parser()
    leaves = _collect_leaf_parsers(parser)
    top_level = {name.split(" ", 1)[0] for name in leaves}
    assert top_level == set(_KNOWN_COMMANDS)
    assert len(_KNOWN_COMMANDS) == 27
    for name, sub in sorted(leaves.items()):
        assert "--json" in _option_strings(sub), f"subcommand {name!r} is missing --json"


def test_transform_and_trace_commands_human_default_and_json_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = _make_sample_nc4(tmp_path / "f1.nc", offset=0.0)
    f2 = _make_sample_nc4(tmp_path / "f2.nc", offset=2.0)

    cases: list[tuple[str, list[str], Path | None, tuple[str, ...]]] = [
        (
            "cat",
            ["cat", str(f1), str(f2), "-o", str(tmp_path / "cat.nc")],
            tmp_path / "cat.nc",
            ("target_format", "variable_count"),
        ),
        (
            "subset",
            ["subset", str(f1), "-o", str(tmp_path / "sub.nc"), "-v", "tas"],
            tmp_path / "sub.nc",
            ("target_format", "variable_count"),
        ),
        (
            "convert",
            ["convert", str(f1), "-o", str(tmp_path / "conv.nc"), "-k", "classic"],
            tmp_path / "conv.nc",
            ("target_format", "variable_count"),
        ),
        (
            "rechunk",
            ["rechunk", str(f1), "-o", str(tmp_path / "rch.nc"), "-c", "1,3,4"],
            tmp_path / "rch.nc",
            ("plans", "max_stage_count"),
        ),
        (
            "recover",
            ["recover", str(f1), "-o", str(tmp_path / "rec.nc")],
            tmp_path / "rec.nc",
            ("health", "intact_chunks_copied_raw"),
        ),
        (
            "copy",
            ["copy", str(f1), "-o", str(tmp_path / "cpy.nc")],
            tmp_path / "cpy.nc",
            ("plans", "max_stage_count"),
        ),
        (
            "copy-kind",
            ["copy", str(f1), "-o", str(tmp_path / "cpy_k.nc"), "-k", "classic"],
            tmp_path / "cpy_k.nc",
            ("target_format", "variable_count"),
        ),
        (
            "repack",
            ["repack", str(f1), "-o", str(tmp_path / "rep.nc")],
            tmp_path / "rep.nc",
            ("engine", "input_bytes", "output_bytes"),
        ),
        ("trace", ["trace", str(f1)], None, ("read_ops", "fetched_bytes", "logical_bytes")),
        (
            "ensemble-mean",
            ["ensemble-mean", str(f1), str(f2), "-o", str(tmp_path / "em.nc")],
            tmp_path / "em.nc",
            ("operation", "input_count", "variables"),
        ),
        (
            "ensemble-diff",
            ["ensemble-diff", str(f2), str(f1), "-o", str(tmp_path / "ed.nc")],
            tmp_path / "ed.nc",
            ("operation", "input_count", "variables"),
        ),
        (
            "anomaly",
            ["anomaly", str(f2), str(f1), "-o", str(tmp_path / "anom.nc")],
            tmp_path / "anom.nc",
            ("operation", "input_count", "variables"),
        ),
    ]

    for label, argv, out_file, expected_keys in cases:
        # 1. Default mode: concise human-readable summary (not raw JSON)
        rc_text = cli_main(argv)
        assert rc_text == 0, f"{label} failed in text mode"
        text_out = capsys.readouterr().out
        _assert_not_raw_json(text_out)
        if out_file is not None:
            assert str(out_file) in text_out, f"{label} text summary missing output path"
            assert out_file.is_file()
        else:
            assert str(f1) in text_out, f"{label} text summary missing input path"

        # 2. --json mode: valid pretty-printed JSON with preserved payload schema
        rc_json = cli_main([*argv, "--json"])
        assert rc_json == 0, f"{label} failed in --json mode"
        json_out = capsys.readouterr().out
        assert "\n" in json_out.strip(), f"{label} --json output should be pretty-printed"
        payload: dict[str, Any] = json.loads(json_out)
        for key in expected_keys:
            assert key in payload, f"{label} --json payload missing key {key!r}"


def test_cf_check_json_alias_and_sarif_preserved(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f1 = _make_sample_nc4(tmp_path / "cf.nc")

    rc_fmt = cli_main(["cf-check", str(f1), "--format", "json"])
    out_fmt = capsys.readouterr().out

    rc_flag = cli_main(["cf-check", str(f1), "--json"])
    out_flag = capsys.readouterr().out

    assert rc_fmt == rc_flag
    assert json.loads(out_flag) == json.loads(out_fmt)

    rc_sarif = cli_main(["cf-check", str(f1), "--format", "sarif"])
    out_sarif = capsys.readouterr().out
    assert rc_sarif == rc_fmt
    assert json.loads(out_sarif)["version"] == "2.1.0"


def test_gen_json_and_dump_mutually_exclusive_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cdl_path = tmp_path / "sample.cdl"
    cdl_path.write_text(
        "netcdf sample {\ndimensions:\n  x = 2 ;\nvariables:\n  float v(x) ;\ndata:\n  v = 1.f, 2.f ;\n}\n",
        encoding="utf-8",
    )
    out_default = tmp_path / "default.nc"
    assert cli_main(["gen", str(cdl_path), "-k", "classic", "-o", str(out_default)]) == 0
    assert capsys.readouterr().out == ""
    assert out_default.is_file()

    out_json = tmp_path / "with_json.nc"
    assert cli_main(["gen", str(cdl_path), "-k", "classic", "-o", str(out_json), "--json"]) == 0
    gen_payload = json.loads(capsys.readouterr().out)
    assert gen_payload["output_path"] == str(out_json)
    assert gen_payload["format"] == "classic"

    # dump mutually exclusive flags emit structured JSON error when --json is set
    rc_mutex_json = cli_main(["dump", "-k", "--json", str(out_json)])
    cap_json = capsys.readouterr()
    assert rc_mutex_json == 2
    assert cap_json.out == ""
    mutex_payload = json.loads(cap_json.err)
    assert mutex_payload["error"]["type"] == "ValueError"
    assert "mutually exclusive" in mutex_payload["error"]["message"]

    # non-JSON mutual exclusion keeps plain text stderr and exit code 2
    rc_mutex_text = cli_main(["dump", "-k", "-x", str(out_json)])
    cap_text = capsys.readouterr()
    assert rc_mutex_text == 2
    assert "mutually exclusive" in cap_text.err


@pytest.mark.parametrize(
    "argv",
    [
        ["cf-check", "{missing}", "--json"],
        ["cat", "{missing}", "-o", "{out}", "--json"],
        ["subset", "{missing}", "-o", "{out}", "--json"],
        ["convert", "{missing}", "-o", "{out}", "-k", "classic", "--json"],
        ["rechunk", "{missing}", "-o", "{out}", "--json"],
        ["recover", "{missing}", "-o", "{out}", "--json"],
        ["copy", "{missing}", "-o", "{out}", "--json"],
        ["repack", "{missing}", "-o", "{out}", "--json"],
        ["trace", "{missing}", "--json"],
        ["ensemble-mean", "{missing}", "-o", "{out}", "--json"],
        ["ensemble-diff", "{missing}", "{missing}", "-o", "{out}", "--json"],
        ["anomaly", "{missing}", "{missing}", "-o", "{out}", "--json"],
    ],
)
def test_json_mode_emits_structured_stderr_errors(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "does_not_exist.nc")
    out = str(tmp_path / "out.nc")
    resolved = [tok.format(missing=missing, out=out) for tok in argv]

    rc = cli_main(resolved)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    err_payload = json.loads(captured.err)
    assert "error" in err_payload
    assert isinstance(err_payload["error"]["type"], str) and err_payload["error"]["type"]
    assert isinstance(err_payload["error"]["message"], str) and err_payload["error"]["message"]


@pytest.mark.parametrize(
    ("argv", "expected_rc"),
    [
        (["repack", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["rechunk", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["gen", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["ensemble-mean", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["ensemble-diff", "{missing}", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["anomaly", "{missing}", "{missing}", "-o", "{out}", "-k", "json"], 1),
        (["catalog", "query", "{missing}", "--format", "json"], 2),
    ],
)
def test_non_report_format_flags_do_not_trigger_json_error_envelope(
    argv: list[str], expected_rc: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from netcdfrust.cli import _wants_json_output

    missing = str(tmp_path / "does_not_exist.nc")
    out = str(tmp_path / "out.nc")
    resolved = [tok.format(missing=missing, out=out) for tok in argv]

    parsed = _build_parser().parse_args(resolved)
    assert not _wants_json_output(parsed)

    rc = cli_main(resolved)
    captured = capsys.readouterr()
    assert rc == expected_rc
    assert captured.out == ""
    _assert_not_raw_json(captured.err)
    assert captured.err.startswith("error: ")

    parsed_json = _build_parser().parse_args([*resolved, "--json"])
    assert _wants_json_output(parsed_json)
