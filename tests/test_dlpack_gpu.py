"""Tests for chunk-offset GPU DMA planning and CUDA DLPack staging contracts."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

import netcdfrust
from netcdfrust import UnsupportedEncodingError, UnsupportedFilterError, compat
from netcdfrust.dlpack import (
    K_DL_CPU,
    K_DL_CUDA,
    ChunkDmaPlan,
    CudaDeviceStagingConfig,
    CudaRuntimeInfo,
    CudaRuntimeUnavailableError,
    cuda_runtime_info,
    parse_dlpack_device,
    plan_chunk_dma,
    read_dlpack,
    read_tensor,
)


def _write_dma_fixture(nc4_path: pathlib.Path, classic_path: pathlib.Path) -> None:
    with compat.Dataset(nc4_path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 4)
        ds.createDimension("y", 4)
        ds.createDimension("x", 4)
        ds.createDimension("u", None)

        raw = ds.createVariable(
            "raw_chunked",
            "f4",
            ("t", "y", "x"),
            chunksizes=(2, 2, 4),
            endian="little",
        )
        raw[:] = np.arange(64, dtype=np.float32).reshape(4, 4, 4)

        contig = ds.createVariable(
            "raw_contig",
            "i4",
            ("y", "x"),
            contiguous=True,
            endian="little",
        )
        contig[:] = np.arange(16, dtype=np.int32).reshape(4, 4)

        comp = ds.createVariable(
            "compressed",
            "f4",
            ("t", "y", "x"),
            chunksizes=(2, 2, 4),
            zlib=True,
            complevel=4,
            shuffle=True,
        )
        comp[:] = np.arange(64, dtype=np.float32).reshape(4, 4, 4)

        be = ds.createVariable(
            "big_endian",
            "f8",
            ("y", "x"),
            chunksizes=(2, 4),
            endian="big",
        )
        be[:] = np.arange(16, dtype=np.float64).reshape(4, 4)

        sc = ds.createVariable("scalar_f4", "f4", ())
        sc.assignValue(np.float32(3.5))

        txt = ds.createVariable("labels", str, ("y",))
        txt[:] = np.array(["a", "b", "c", "d"], dtype=object)

    with compat.Dataset(classic_path, "w", format="NETCDF3_CLASSIC") as nc3:
        nc3.createDimension("time", None)
        nc3.createDimension("x", 4)
        fixed = nc3.createVariable("fixed", "f4", ("x",))
        fixed[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        rec = nc3.createVariable("rec", "f4", ("time", "x"))
        rec[:] = np.arange(12, dtype=np.float32).reshape(3, 4)


def test_gpu_dlpack_imports_stay_lazy() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfrust.dlpack\n"
        "bad = [m for m in ('numpy', 'xarray', 'pandas', 'torch', 'jax', 'cupy', 'kvikio') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_device_parsing_and_staging_config_validation() -> None:
    assert parse_dlpack_device(None) == (K_DL_CPU, 0)
    assert parse_dlpack_device("cpu") == (K_DL_CPU, 0)
    assert parse_dlpack_device("CPU:0") == (K_DL_CPU, 0)
    assert parse_dlpack_device("cuda") == (K_DL_CUDA, 0)
    assert parse_dlpack_device("CUDA:2") == (K_DL_CUDA, 2)
    assert parse_dlpack_device((K_DL_CUDA, 1)) == (K_DL_CUDA, 1)

    for bad in ("cpu:1", "cuda:-1", "cuda:abc", "tpu:0", (9, 0), (K_DL_CPU, 1)):
        with pytest.raises(ValueError):
            parse_dlpack_device(bad)  # type: ignore[arg-type]

    cfg = CudaDeviceStagingConfig(
        device="cuda:1",
        max_batch_bytes=1024,
        max_coalesce_gap_bytes=128,
        max_chunks_per_batch=4,
    )
    assert cfg.dl_device == (K_DL_CUDA, 1)
    assert cfg.replace(max_chunks_per_batch=8).max_chunks_per_batch == 8
    roundtrip = CudaDeviceStagingConfig.from_mapping(cfg.to_dict())
    assert roundtrip == cfg

    with pytest.raises(ValueError):
        CudaDeviceStagingConfig(max_batch_bytes=0)
    with pytest.raises(ValueError):
        CudaDeviceStagingConfig(max_coalesce_gap_bytes=-1)
    with pytest.raises(ValueError):
        CudaDeviceStagingConfig(max_chunks_per_batch=True)  # type: ignore[arg-type]


def test_chunk_dma_planner_parity_and_coalescing(tmp_path: pathlib.Path) -> None:
    nc4_path = tmp_path / "dma_nc4.nc"
    classic_path = tmp_path / "dma_classic.nc"
    _write_dma_fixture(nc4_path, classic_path)

    with netcdfrust.open(nc4_path) as ds:
        handle = ds._require_open_handle()
        manifest = handle.variable_manifest("raw_chunked")

        # Zero-gap coalescing with small chunk cap exercises splitting + offset sorting.
        cfg = CudaDeviceStagingConfig(
            device="cuda:0",
            max_batch_bytes=1024 * 1024,
            max_coalesce_gap_bytes=65536,
            max_chunks_per_batch=2,
        )
        plan = plan_chunk_dma(ds, "raw_chunked", config=cfg)
        assert isinstance(plan, ChunkDmaPlan)
        assert plan.direct_dma_eligible is True
        assert plan.ineligible_reason is None
        assert plan.total_chunks == int(manifest["chunk_count"])
        assert plan.total_bytes == sum(int(x) for x in manifest["lengths"])

        flattened = [ext for grp in plan.batches for ext in grp.extents]
        assert len(flattened) == int(manifest["chunk_count"])
        assert [ext.file_offset for ext in flattened] == sorted(int(o) for o in manifest["offsets"])
        assert all(len(grp.extents) <= 2 for grp in plan.batches)
        assert all(grp.span_bytes <= cfg.max_batch_bytes for grp in plan.batches)

        # Contiguous NC4 variable is also direct-DMA eligible.
        contig_plan = plan_chunk_dma(ds, "raw_contig")
        assert contig_plan.direct_dma_eligible is True
        assert contig_plan.layout == "contiguous"
        assert contig_plan.total_chunks == 1

        # Compressed, big-endian, compact/scalar, string, and partial selections mark ineligible cleanly.
        comp_plan = plan_chunk_dma(ds, "compressed")
        assert comp_plan.direct_dma_eligible is False
        assert comp_plan.ineligible_reason == "compressed_or_filtered"

        be_plan = plan_chunk_dma(ds, "big_endian")
        assert be_plan.direct_dma_eligible is False
        assert be_plan.ineligible_reason == "non_little_endian"

        str_plan = plan_chunk_dma(ds, "labels")
        assert str_plan.direct_dma_eligible is False
        assert str_plan.ineligible_reason == "unsupported_dtype"

        partial_plan = plan_chunk_dma(
            ds,
            "raw_chunked",
            selections=[(True, 0, 2, 1), (True, 0, 4, 1), (True, 0, 4, 1)],
        )
        assert partial_plan.direct_dma_eligible is False
        assert partial_plan.ineligible_reason == "partial_selection"

        with pytest.raises(UnsupportedFilterError, match="filter pipeline"):
            plan_chunk_dma(
                ds,
                "compressed",
                config=CudaDeviceStagingConfig(require_direct_dma=True),
            )
        with pytest.raises(UnsupportedEncodingError, match="non_little_endian"):
            plan_chunk_dma(
                ds,
                "big_endian",
                config=CudaDeviceStagingConfig(require_direct_dma=True),
            )

    with netcdfrust.open(classic_path) as nc3_ds:
        # Classic big-endian float32 is non_little_endian for direct GPU DMA.
        rec_plan = plan_chunk_dma(nc3_ds, "rec")
        assert rec_plan.direct_dma_eligible is False


def test_missing_cuda_runtime_and_codec_fallback_contracts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nc4_path = tmp_path / "cuda_contracts.nc"
    classic_path = tmp_path / "cuda_classic.nc"
    _write_dma_fixture(nc4_path, classic_path)

    with netcdfrust.open(nc4_path) as ds:
        # CPU path remains 100% zero-copy.
        cpu_cap = read_dlpack(ds, "raw_chunked", device="cpu")
        assert type(cpu_cap).__name__ == "PyCapsule"
        cpu_tensor = read_tensor(ds, "raw_chunked", device="cpu:0")
        assert cpu_tensor.__dlpack_device__() == (K_DL_CPU, 0)

        # Force missing-CUDA-runtime path deterministically.
        monkeypatch.setattr(
            "netcdfrust.dlpack.cuda_runtime_info",
            lambda: CudaRuntimeInfo(
                available=False,
                provider=None,
                gpudirect_cufile=False,
                device_count=0,
                reason="No CUDA driver present in CPU-only test environment",
            ),
        )
        with pytest.raises(CudaRuntimeUnavailableError, match="cuda:0"):
            read_dlpack(ds, "raw_chunked", device="cuda:0")

        # Strict direct DMA rejects compressed codec before attempting CUDA runtime.
        with pytest.raises(UnsupportedFilterError):
            read_dlpack(
                ds,
                "compressed",
                device="cuda:0",
                staging_config=CudaDeviceStagingConfig(
                    require_direct_dma=True,
                ),
            )
        with pytest.raises(UnsupportedFilterError):
            read_dlpack(
                ds,
                "compressed",
                device="cuda:0",
                staging_config=CudaDeviceStagingConfig(
                    fallback_on_unsupported_codec=False,
                ),
            )

        # Mocked torch CUDA runtime verifies host-staged fallback for compressed variables.
        class _FakeDeviceTensor:
            def __init__(self, arr: np.ndarray, dev_idx: int) -> None:
                self._arr = arr
                self._dev_idx = dev_idx

            def __dlpack__(self, **_kwargs: Any) -> tuple[str, int, tuple[int, ...], np.ndarray]:
                return ("fake_cuda_capsule", self._dev_idx, self._arr.shape, self._arr)

        fake_torch = types.SimpleNamespace(
            from_dlpack=lambda t: types.SimpleNamespace(
                to=lambda device: _FakeDeviceTensor(np.from_dlpack(t).copy(), int(device.split(":")[1]))
            )
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(
            "netcdfrust.dlpack.cuda_runtime_info",
            lambda: CudaRuntimeInfo(
                available=True,
                provider="torch",
                gpudirect_cufile=False,
                device_count=2,
            ),
        )

        cap = read_dlpack(ds, "compressed", device="cuda:1")
        assert cap[0] == "fake_cuda_capsule"
        assert cap[1] == 1
        assert cap[2] == (4, 4, 4)
        np.testing.assert_array_equal(cap[3], np.arange(64, dtype=np.float32).reshape(4, 4, 4))

        # Out-of-range CUDA device id produces clear ValueError.
        with pytest.raises(ValueError, match="out of range"):
            read_dlpack(ds, "raw_chunked", device="cuda:5")

    assert isinstance(cuda_runtime_info(), CudaRuntimeInfo)


def test_gpu_dlpack_empty_and_fortran_order_direct_dma_contracts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from netcdfrust.compat import h5py as compat_h5py

    nc4_path = tmp_path / "dma_orders_and_empty.nc"
    with compat.Dataset(nc4_path, "w", format="NETCDF4") as ds:
        ds.createDimension("empty_n", 0)
        ds.createDimension("n4", 4)
        ds.createDimension("n5", 5)
        ds.createDimension("n6", 6)
        ds.createVariable("empty_2d", "f4", ("empty_n", "n4"))
        v1d = ds.createVariable("chunked_1d", "f4", ("n6",), chunksizes=(2,), endian="little")
        v1d[:] = np.arange(6, dtype=np.float32)
        edge1d = ds.createVariable("edge_1d", "f4", ("n5",), chunksizes=(4,), endian="little")
        edge1d[:] = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
        v2d = ds.createVariable("contig_2d", "i4", ("n4", "n4"), contiguous=True, endian="little")
        v2d[:] = np.arange(16, dtype=np.int32).reshape(4, 4)

    with compat_h5py.File(nc4_path, "r+") as hf:
        sparse = hf.create_dataset(
            "sparse_1d",
            shape=(8,),
            dtype=np.float32,
            chunks=(4,),
            fillvalue=np.float32(-99.0),
        )
        sparse[4:8] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    pread_calls: list[tuple[int, int]] = []

    class _FakeCuArray:
        def __init__(self, arr: np.ndarray, dev_id: int) -> None:
            self._arr = arr
            self._dev_id = dev_id

        @property
        def nbytes(self) -> int:
            return int(self._arr.nbytes)

        def ravel(self) -> _FakeCuArray:
            return _FakeCuArray(self._arr.ravel(), self._dev_id)

        def view(self, _dtype: Any) -> _FakeCuArray:
            return _FakeCuArray(self._arr.ravel().view(np.uint8), self._dev_id)

        def __getitem__(self, item: Any) -> _FakeCuArray:
            return _FakeCuArray(self._arr[item], self._dev_id)

        def __dlpack__(self, **_kwargs: Any) -> tuple[str, int, np.ndarray]:
            return ("fake_cupy_capsule", self._dev_id, self._arr)

    class _FakeCuFile:
        def __init__(self, path: str, mode: str) -> None:
            self._path = path
            self._mode = mode

        def __enter__(self) -> _FakeCuFile:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def pread(self, target: _FakeCuArray, *, size: int, file_offset: int) -> None:
            pread_calls.append((int(size), int(file_offset)))
            with open(self._path, "rb") as fh:
                fh.seek(file_offset)
                raw = fh.read(size)
            target._arr[...] = np.frombuffer(raw, dtype=target._arr.dtype).reshape(target._arr.shape)

    class _FakeDeviceCtx:
        def __init__(self, dev_id: int) -> None:
            self._dev_id = dev_id

        def __enter__(self) -> _FakeDeviceCtx:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_from_dlpack(obj: Any) -> np.ndarray:
        return np.from_dlpack(obj)

    def _fake_asarray(obj: Any) -> _FakeCuArray:
        if isinstance(obj, _FakeCuArray):
            return obj
        return _FakeCuArray(np.array(obj, copy=True), 0)

    fake_kvikio = types.SimpleNamespace(CuFile=_FakeCuFile)
    fake_cupy = types.SimpleNamespace(
        uint8=np.uint8,
        cuda=types.SimpleNamespace(Device=_FakeDeviceCtx),
        empty=lambda shape, dtype, order="C": _FakeCuArray(
            np.empty(shape, dtype=np.dtype(dtype), order=order), 0
        ),
        from_dlpack=_fake_from_dlpack,
        asarray=_fake_asarray,
    )
    monkeypatch.setitem(sys.modules, "kvikio", fake_kvikio)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setattr(
        "netcdfrust.dlpack.cuda_runtime_info",
        lambda: CudaRuntimeInfo(
            available=True,
            provider="kvikio+cupy",
            gpudirect_cufile=True,
            device_count=2,
        ),
    )

    with netcdfrust.open(nc4_path) as ds:
        strict_cfg = CudaDeviceStagingConfig(require_direct_dma=True)
        empty_plan = plan_chunk_dma(ds, "empty_2d", config=strict_cfg)
        assert empty_plan.direct_dma_eligible is True
        empty_cap = read_dlpack(ds, "empty_2d", device="cuda:0", staging_config=strict_cfg)
        assert empty_cap[0] == "fake_cupy_capsule"
        assert empty_cap[2].shape == (0, 4)

        # Multi-D order="F" must NOT invoke raw linear CuFile.pread and must preserve Fortran layout.
        pread_calls.clear()
        f_cap = read_dlpack(ds, "contig_2d", device="cuda:0", order="F")
        assert pread_calls == []
        assert f_cap[2].flags.f_contiguous
        np.testing.assert_array_equal(f_cap[2], np.arange(16, dtype=np.int32).reshape(4, 4))

        # C-order contiguous and 1-D chunked variables use CuFile.pread directly.
        c_cap = read_dlpack(ds, "contig_2d", device="cuda:0", order="C")
        assert len(pread_calls) == 1
        np.testing.assert_array_equal(c_cap[2], np.arange(16, dtype=np.int32).reshape(4, 4))

        pread_calls.clear()
        c1d_cap = read_dlpack(ds, "chunked_1d", device="cuda:0", order="C")
        assert len(pread_calls) == 3
        np.testing.assert_array_equal(c1d_cap[2], np.arange(6, dtype=np.float32))

        # Trailing edge 1-D chunk (shape=(5,), chunks=(4,)) clamps CuFile.pread to 4 bytes.
        pread_calls.clear()
        edge_cap = read_dlpack(ds, "edge_1d", device="cuda:0", order="C")
        assert [sz for sz, _off in pread_calls] == [16, 4]
        np.testing.assert_array_equal(
            edge_cap[2], np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
        )

        # Sparse 1-D chunked dataset with missing chunk falls back to host read_tensor with fill values.
        sparse_plan = plan_chunk_dma(ds, "sparse_1d")
        assert sparse_plan.total_chunks == 1
        pread_calls.clear()
        sparse_cap = read_dlpack(ds, "sparse_1d", device="cuda:0", order="C")
        assert pread_calls == []
        np.testing.assert_array_equal(
            sparse_cap[2],
            np.array([-99.0, -99.0, -99.0, -99.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        )

