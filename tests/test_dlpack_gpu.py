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
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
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
        np.testing.assert_array_equal(edge_cap[2], np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32))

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


def test_raw_chunk_dma_and_gpu_decompression_hook_parity_2d_to_4d(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import zlib

    from netcdfrust.dlpack import (
        KvikioNvcompBackend,
        RawChunkBatch,
        get_gpu_decompression_backend,
        read_raw_chunks,
        register_gpu_decompression_backend,
        scatter_decompressed_chunks,
        unregister_gpu_decompression_backend,
    )

    nc4_path = tmp_path / "compressed_multidim.nc"
    data_2d = np.arange(35, dtype=np.float32).reshape(5, 7)
    data_2d[0, 0] = np.nan
    data_2d[4, 6] = np.nan

    data_3d = (np.arange(3 * 5 * 7, dtype=np.float64).reshape(3, 5, 7) * 0.25) - 10.0
    data_3d[1, 2, 3] = np.nan
    data_3d[2, 4, 6] = np.nan

    data_4d = np.arange(2 * 3 * 5 * 4, dtype=np.float32).reshape(2, 3, 5, 4)
    data_4d[1, 2, 4, 3] = np.nan

    with compat.Dataset(nc4_path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 2)
        ds.createDimension("z", 3)
        ds.createDimension("y", 5)
        ds.createDimension("x", 7)
        ds.createDimension("w", 4)

        v2 = ds.createVariable(
            "temp_2d",
            "f4",
            ("y", "x"),
            chunksizes=(3, 4),
            zlib=True,
            complevel=4,
            shuffle=True,
            fill_value=np.float32(-999.0),
        )
        v2[:] = data_2d

        vf = ds.createVariable(
            "temp_fletcher",
            "f4",
            ("y", "x"),
            chunksizes=(3, 4),
            zlib=True,
            complevel=4,
            fletcher32=True,
        )
        vf[:] = data_2d

        v3 = ds.createVariable(
            "temp_3d",
            "f8",
            ("z", "y", "x"),
            chunksizes=(2, 3, 4),
            zlib=True,
            complevel=3,
            shuffle=True,
        )
        v3[:] = data_3d

        v4 = ds.createVariable(
            "temp_4d",
            "f4",
            ("t", "z", "y", "w"),
            chunksizes=(1, 2, 3, 3),
            zlib=True,
            complevel=3,
            shuffle=True,
        )
        v4[:] = data_4d

    # Exercise KvikioNvcompBackend with CPU-testable fake kvikio + nvcomp + cupy
    # verifying direct file pread DMA, RFC 1950 zlib deframing to raw RFC 1951
    # deflate for nvcomp, GPU unshuffle, 2D-4D edge-clamped scatter, and zero
    # CPU host-bounce read_tensor calls.
    dma_preads: list[tuple[int, int]] = []
    nvcomp_decodes: list[str] = []

    class _MockCuFile:
        def __init__(self, path: str, mode: str) -> None:
            self._path = path
            self._mode = mode

        def __enter__(self) -> _MockCuFile:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def pread(self, target: np.ndarray, *, size: int, file_offset: int) -> None:
            dma_preads.append((int(size), int(file_offset)))
            with open(self._path, "rb") as fh:
                fh.seek(file_offset)
                raw = fh.read(size)
            target[...] = np.frombuffer(raw, dtype=np.uint8)

    class _MockDeviceCtx:
        def __init__(self, dev_id: int) -> None:
            self._dev_id = dev_id

        def __enter__(self) -> _MockDeviceCtx:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _MockNvcompCodec:
        def __init__(self, *, algorithm: str) -> None:
            self._algo = algorithm

        def decode(self, dev_u8: np.ndarray) -> np.ndarray:
            nvcomp_decodes.append(self._algo)
            if self._algo == "deflate":
                # Real nvCOMP deflate consumes raw RFC 1951 deflate streams (wbits=-15).
                raw = zlib.decompress(bytes(dev_u8.tobytes()), -15)
                return np.frombuffer(raw, dtype=np.uint8).copy()
            if self._algo == "lz4":
                # Reversed-byte toy codec for testing HDF5 LZ4 framing boundaries.
                return dev_u8[::-1].copy()
            raise AssertionError(f"unexpected nvcomp algorithm {self._algo!r}")

    fake_kvikio = types.SimpleNamespace(CuFile=_MockCuFile)
    fake_nvcomp = types.SimpleNamespace(Codec=_MockNvcompCodec)
    # Intentionally omit `frombuffer` to mirror real CuPy's module surface.
    fake_cupy = types.SimpleNamespace(
        uint8=np.uint8,
        dtype=np.dtype,
        empty=np.empty,
        full=np.full,
        zeros=np.zeros,
        asarray=np.asarray,
        concatenate=np.concatenate,
        asfortranarray=np.asfortranarray,
        cuda=types.SimpleNamespace(Device=_MockDeviceCtx),
    )
    monkeypatch.setitem(sys.modules, "kvikio", fake_kvikio)
    monkeypatch.setitem(sys.modules, "nvidia.nvcomp", fake_nvcomp)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    with netcdfrust.open(nc4_path) as ds:
        # 1. Verify raw chunk metadata & payload reader API directly.
        meta_only = read_raw_chunks(ds, "temp_3d", include_bytes=False)
        assert isinstance(meta_only, RawChunkBatch)
        assert meta_only.layout == "chunked"
        assert len(meta_only.chunks) == 2 * 2 * 2
        assert all(c.data is None for c in meta_only.chunks)
        assert meta_only.summary()["has_bytes"] is False

        with_bytes = ds.read_raw_chunks("temp_3d", chunk_coords=[[0, 0, 0], [1, 1, 1]], include_bytes=True)
        assert len(with_bytes.chunks) == 2
        assert all(c.data is not None and len(c.data) == c.byte_length for c in with_bytes.chunks)

        # Selection-filtered raw chunk read only fetches intersecting chunks.
        sub_sel = [(True, 0, 1, 1), (True, 0, 2, 1), (True, 0, 3, 1)]
        sub_raw = read_raw_chunks(ds, "temp_3d", selections=sub_sel, include_bytes=True)
        assert [c.chunk_coords for c in sub_raw.chunks] == [(0, 0, 0)]

        # 2. Verify plan marks compressed chunked datasets gpu_decompress_eligible
        #    and excludes fletcher32 (requires checksum verification).
        plan_3d = plan_chunk_dma(ds, "temp_3d")
        assert plan_3d.gpu_decompress_eligible is True
        assert plan_3d.summary()["gpu_decompress_eligible"] is True
        plan_fletcher = plan_chunk_dma(ds, "temp_fletcher")
        assert plan_fletcher.gpu_decompress_eligible is False
        assert (
            KvikioNvcompBackend().supports_filters(
                plan_fletcher.filters, plan_fletcher.dtype, plan_fletcher.byte_order
            )
            is False
        )

        # 3. Spy on handle.read_tensor to guarantee ZERO CPU host bounce copies!
        handle = ds._require_open_handle()
        orig_read_tensor = handle.read_tensor

        def _forbid_host_bounce(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("CPU host bounce read_tensor must not be called when GPU hook handles DMA")

        backend = KvikioNvcompBackend()
        register_gpu_decompression_backend(backend)
        try:
            assert get_gpu_decompression_backend() is backend

            # Patch dataset handle wrapper to assert zero host fallback.
            class _GuardedSource:
                _source_path = str(nc4_path)
                _group_path = None

                def _require_open_handle(self) -> Any:
                    return types.SimpleNamespace(
                        variable_manifest=handle.variable_manifest,
                        read_raw_chunks=handle.read_raw_chunks,
                        read_tensor=_forbid_host_bounce,
                        read_dlpack=_forbid_host_bounce,
                    )

            guarded = _GuardedSource()
            for var_name, expected in (
                ("temp_2d", data_2d),
                ("temp_3d", data_3d),
                ("temp_4d", data_4d),
            ):
                dma_preads.clear()
                nvcomp_decodes.clear()
                got = read_tensor(guarded, var_name, device="cuda:0")
                assert len(dma_preads) > 0
                assert len(nvcomp_decodes) == len(dma_preads)
                np.testing.assert_array_equal(got, expected)

            # Partial selection and Fortran order on 3D compressed chunked array.
            dma_preads.clear()
            nvcomp_decodes.clear()
            got_sub = read_tensor(
                guarded,
                "temp_3d",
                selections=[(True, 1, 3, 1), (True, 1, 5, 2), (True, 2, 7, 1)],
                order="F",
                device="cuda:0",
            )
            assert got_sub.flags.f_contiguous
            np.testing.assert_array_equal(got_sub, data_3d[1:3, 1:5:2, 2:7])
        finally:
            unregister_gpu_decompression_backend()
            assert get_gpu_decompression_backend() is None
            _ = orig_read_tensor

        # 4. Also verify custom GpuDecompressionBackend using raw payload bytes (no CuFile).
        class _CustomBytesBackend:
            def supports_filters(self, filters: Any, dtype: str, byte_order: str | None) -> bool:
                return dtype in {"f4", "f8"} and byte_order != ">"

            def dma_and_decompress_chunks(
                self,
                plan: ChunkDmaPlan,
                raw_batch: RawChunkBatch,
                *,
                dev_id: int,
                selections: list[tuple[bool, int, int, int]] | None = None,
                order: str = "C",
            ) -> np.ndarray:
                decoded: list[np.ndarray] = []
                for rec in raw_batch.chunks:
                    assert rec.data is not None
                    cur = np.frombuffer(zlib.decompress(rec.data), dtype=np.uint8)
                    # Reverse shuffle (element_size bytes)
                    w = raw_batch.element_size
                    n_elems = cur.size // w
                    cur = cur.reshape(w, n_elems).T.ravel()
                    decoded.append(cur)
                return scatter_decompressed_chunks(
                    np,
                    raw_batch,
                    decoded,
                    selections=selections,
                    order=order,  # type: ignore[arg-type]
                )

        got_custom = read_tensor(
            ds,
            "temp_4d",
            device="cuda:0",
            staging_config=CudaDeviceStagingConfig(prefer_gpudirect_cufile=False),
            gpu_backend=_CustomBytesBackend(),
        )
        np.testing.assert_array_equal(got_custom, data_4d)


def test_gpu_decompression_wire_framing_negative_selections_and_strict_dma(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import struct
    import zlib

    from netcdfrust.compat import h5py as compat_h5py
    from netcdfrust.dlpack import (
        KvikioNvcompBackend,
        read_raw_chunks,
        register_gpu_decompression_backend,
        scatter_decompressed_chunks,
        unregister_gpu_decompression_backend,
    )

    nc4_path = tmp_path / "gpu_edge_cases.nc"
    arr_3d = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8)
    arr_3d[3, 5, 7] = np.nan

    with compat.Dataset(nc4_path, "w", format="NETCDF4") as ds:
        ds.createDimension("z", 4)
        ds.createDimension("y", 6)
        ds.createDimension("x", 8)
        ds.createDimension("zero", 0)
        v = ds.createVariable(
            "cube",
            "f4",
            ("z", "y", "x"),
            chunksizes=(2, 3, 4),
            zlib=True,
            complevel=3,
            shuffle=True,
            fill_value=np.float32(-123.5),
        )
        v[:] = arr_3d

        vf = ds.createVariable(
            "checked",
            "f4",
            ("y", "x"),
            chunksizes=(3, 4),
            zlib=True,
            fletcher32=True,
        )
        vf[:] = arr_3d[0]

    with compat_h5py.File(nc4_path, "r+") as hf:
        hf.create_dataset("empty_compact", shape=(0, 4), dtype=np.float32)

    class _MockDeviceCtx:
        def __init__(self, dev_id: int) -> None:
            self._dev_id = dev_id

        def __enter__(self) -> _MockDeviceCtx:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _MockNvcompCodec:
        def __init__(self, *, algorithm: str) -> None:
            self._algo = algorithm

        def decode(self, dev_u8: np.ndarray) -> np.ndarray:
            if self._algo == "deflate":
                raw = zlib.decompress(bytes(dev_u8.tobytes()), -15)
                return np.frombuffer(raw, dtype=np.uint8).copy()
            if self._algo == "lz4":
                # Toy expanding codec (2x repeat) so compressed blocks are strictly
                # shorter than orig_block_size and exercise the compressed block branch.
                return np.concatenate([dev_u8, dev_u8])
            raise AssertionError(self._algo)

    allocated_shapes: list[tuple[int, ...]] = []

    def _spy_full(shape: tuple[int, ...], fill_value: Any, dtype: Any) -> np.ndarray:
        allocated_shapes.append(tuple(shape))
        return np.full(shape, fill_value, dtype=dtype)

    fake_nvcomp = types.SimpleNamespace(Codec=_MockNvcompCodec)
    fake_cupy = types.SimpleNamespace(
        uint8=np.uint8,
        dtype=np.dtype,
        empty=np.empty,
        full=_spy_full,
        zeros=np.zeros,
        asarray=np.asarray,
        concatenate=np.concatenate,
        asfortranarray=np.asfortranarray,
        cuda=types.SimpleNamespace(Device=_MockDeviceCtx),
    )

    # 1. Verify HDF5 LZ4 framing (uncompressed + compressed multi-block) and shuffle=0 rejection.
    blk0_plain = bytes(range(16))
    blk1_half = bytes(range(16, 22))
    blk1_plain = blk1_half + blk1_half
    blk1_comp = blk1_half
    lz4_payload = (
        struct.pack(">Q", len(blk0_plain) + len(blk1_plain))
        + struct.pack(">II", len(blk0_plain), len(blk0_plain))
        + blk0_plain
        + struct.pack(">II", len(blk1_plain), len(blk1_comp))
        + blk1_comp
    )
    decoded_lz4 = KvikioNvcompBackend._reverse_device_filters(
        fake_cupy,
        fake_nvcomp,
        np.frombuffer(lz4_payload, dtype=np.uint8),
        [{"id": 32004, "client_data": []}],
        0,
        4,
        len(blk0_plain) + len(blk1_plain),
    )
    assert bytes(decoded_lz4.tobytes()) == blk0_plain + blk1_plain

    with pytest.raises(ValueError, match="shuffle element width"):
        KvikioNvcompBackend._reverse_device_filters(
            fake_cupy,
            fake_nvcomp,
            np.zeros(16, dtype=np.uint8),
            [{"id": 2, "client_data": [0]}],
            0,
            4,
            16,
        )

    # 2. Simulate cupy + nvcomp WITHOUT kvikio (prefer_gpudirect_cufile=True must use rec.data).
    monkeypatch.setitem(sys.modules, "kvikio", None)
    monkeypatch.setitem(sys.modules, "nvidia.nvcomp", fake_nvcomp)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    with netcdfrust.open(nc4_path) as ds:
        # 0-sized compact dataset must return 0 chunks cleanly.
        empty_raw = read_raw_chunks(ds, "empty_compact", include_bytes=True)
        assert len(empty_raw.chunks) == 0

        # Negative slice stop & negative integer index + output-sized allocation only.
        neg_sel = [(False, -1, 0, 1), (True, 1, -1, 2), (True, 2, -1, 1)]
        raw_sub = read_raw_chunks(ds, "cube", selections=neg_sel, include_bytes=True)
        assert len(raw_sub.chunks) > 0

        allocated_shapes.clear()
        got_neg = read_tensor(
            ds,
            "cube",
            selections=neg_sel,
            device="cuda:0",
            gpu_backend=KvikioNvcompBackend(),
        )
        expected_neg = arr_3d[-1, 1:-1:2, 2:-1]
        assert allocated_shapes == [expected_neg.shape]
        assert got_neg.flags.c_contiguous
        np.testing.assert_array_equal(got_neg, expected_neg)

        # Direct scatter_decompressed_chunks preserves fill_value without cupy.frombuffer.
        raw_empty_chunks = read_raw_chunks(ds, "cube", chunk_coords=[], include_bytes=True)
        allocated_shapes.clear()
        sparse_out = scatter_decompressed_chunks(
            fake_cupy,
            raw_empty_chunks,
            [],
            selections=[(True, 0, 2, 1), (True, 0, 3, 1), (True, 0, 4, 1)],
        )
        assert allocated_shapes == [(2, 3, 4)]
        np.testing.assert_array_equal(sparse_out, np.full((2, 3, 4), -123.5, dtype=np.float32))

        # 3. require_direct_dma=True must raise when registered GPU backend rejects filters.
        register_gpu_decompression_backend(KvikioNvcompBackend())
        try:
            with pytest.raises(UnsupportedFilterError):
                read_tensor(
                    ds,
                    "checked",
                    device="cuda:0",
                    staging_config=CudaDeviceStagingConfig(require_direct_dma=True),
                )
        finally:
            unregister_gpu_decompression_backend()
