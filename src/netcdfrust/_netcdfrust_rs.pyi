import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, overload

__version__: str

class FilterRegistry:
    def __init__(self, *, legacy_fletcher32_fallback: bool = False) -> None: ...
    @property
    def legacy_fletcher32_fallback(self) -> bool: ...
    def with_legacy_fletcher32_fallback(self, enabled: bool) -> FilterRegistry: ...
    def supported_filter_ids(self) -> list[int]: ...
    def has_filter(self, id: int) -> bool: ...
    @staticmethod
    def filter_name(id: int) -> str | None: ...
    def register(
        self,
        id: int,
        callback: Callable[[dict[str, Any], bytes, int], bytes | bytearray | memoryview],
    ) -> None: ...

class DeflateProfile:
    @staticmethod
    def balanced() -> DeflateProfile: ...
    @staticmethod
    def fast() -> DeflateProfile: ...
    @staticmethod
    def compact() -> DeflateProfile: ...
    def __init__(self, name: str = "balanced") -> None: ...
    @property
    def name(self) -> str: ...
    def level_map(self) -> list[int]: ...
    def effective_level(self, requested: int) -> int: ...

class Nc4Editor:
    @staticmethod
    def create(
        path: str,
        *,
        format: str = "NETCDF4",
        clobber: bool = True,
        swmr: bool = False,
    ) -> Nc4Editor: ...
    @staticmethod
    def open(path: str, *, swmr: bool = False) -> Nc4Editor: ...
    def create_group(self, path: str) -> None: ...
    def add_dimension(self, name: str, size: int, is_unlimited: bool = False) -> None: ...
    def add_variable(
        self,
        name: str,
        dim_names: list[str],
        dtype_spec: Any,
        *,
        raw_le_bytes: bytes | None = None,
        chunks: list[int] | None = None,
        deflate_level: int | None = None,
        shuffle: bool = False,
        fletcher32: bool = False,
        no_fill: bool = False,
        fill_value_le: bytes | None = None,
        quantize_digits: int | None = None,
        quantize_mode: str | None = None,
        attrs: list[tuple[str, str | None, Any]] | None = None,
        compression: str | None = None,
        complevel: int | None = None,
        blosc_shuffle: int | None = None,
        blocksize: int | None = None,
        endian: str | None = None,
        deflate_profile: DeflateProfile | str | None = None,
        auto_chunk: bool = False,
        committed_datatype: str | None = None,
    ) -> None: ...
    def commit_datatype(self, path: str, dtype_spec: Any) -> None: ...
    def set_variable_deflate_profile(
        self,
        name: str,
        profile: DeflateProfile | str | None = None,
    ) -> None: ...
    def write_region(
        self,
        name: str,
        dtype_spec: Any,
        origin: list[int],
        shape: list[int],
        raw_le_bytes: bytes | bytearray | memoryview,
    ) -> None: ...
    def write_vlen_region(
        self,
        name: str,
        dtype_spec: Any,
        origin: list[int],
        shape: list[int],
        payloads: Any,
    ) -> None: ...
    def rename_dimension(self, old_name: str, new_name: str) -> None: ...
    def rename_variable(self, old_path: str, new_path: str) -> None: ...
    def rename_group(self, old_path: str, new_path: str) -> None: ...
    def variable_dtype_spec(self, name: str) -> Any: ...
    def append_along_dim(
        self,
        dim_name: str,
        count: int,
        entries: list[tuple[str, Any, bytes]],
    ) -> None: ...
    def set_attribute(
        self,
        path: str,
        name: str,
        value: Any,
        dtype_tag: str | None = None,
    ) -> None: ...
    def delete_attribute(self, path: str, name: str) -> bool: ...
    def dimension_names(self) -> list[str]: ...
    def dimension_size(self, name: str) -> int: ...
    def variable_names(self) -> list[str]: ...
    def variable_shape(self, name: str) -> list[int]: ...
    def variable_dimensions(self, name: str) -> list[str]: ...
    def add_link(
        self,
        kind: str,
        link_path: str,
        target_path: str,
        external_file: str | None = None,
    ) -> None: ...
    def resize_dataset(self, name: str, new_shape: list[int]) -> None: ...
    def enter_swmr_write(self) -> None: ...
    def swmr_flush(self) -> None: ...
    def is_swmr_active(self) -> bool: ...
    def close(self) -> None: ...

def write_nc_dataset_spec(
    path: str | None,
    spec: Mapping[str, Any],
    *,
    diskless_bytes: bool = False,
) -> Any: ...

class StreamingNcWriter:
    @staticmethod
    def create(
        path: str,
        dims: Sequence[tuple[str, int, bool]],
        vars: Sequence[Mapping[str, Any]],
        *,
        groups: Sequence[str] | None = None,
        attrs: Sequence[tuple[str, str, str | None, Any]] | None = None,
        global_attrs: Mapping[str, Any] | None = None,
        format: str = "NETCDF4",
        fill_mode: str = "fill",
        cloud_optimized: bool = False,
        file_space_page_size: int | None = None,
        profile: str | None = None,
        verify_on_close: bool | None = None,
        atomic: bool = True,
        exclusive: bool = False,
    ) -> StreamingNcWriter: ...
    def write_slab_bytes(
        self,
        var_name: str,
        origin: list[int],
        shape: list[int],
        dtype: str,
        data: Any,
    ) -> None: ...
    def finish(self) -> dict[str, Any]: ...
    def close(self) -> None: ...

def compute_cf_packing_params(
    vmin: float | None,
    vmax: float | None,
    target_dtype: str,
    fill_value: int | None = None,
) -> tuple[float, float, int]: ...

class NetcdfError(Exception): ...
class UnsupportedFilterError(NetcdfError): ...
class UnsupportedEncodingError(NetcdfError): ...
class ChecksumError(NetcdfError): ...
class ResourceLimitError(NetcdfError): ...

class SecurityLimits:
    def __init__(
        self,
        *,
        max_groups: int | None = None,
        max_group_depth: int | None = None,
        max_visited_objects: int | None = None,
        max_attrs_per_object: int | None = None,
        max_string_bytes: int | None = None,
        max_vlen_elements: int | None = None,
        max_external_link_depth: int | None = None,
        max_external_file_opens: int | None = None,
        max_filter_expansion_ratio: int | None = None,
        max_total_alloc_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
    ) -> None: ...
    @staticmethod
    def default() -> SecurityLimits: ...
    @staticmethod
    def untrusted() -> SecurityLimits: ...
    def replace(
        self,
        *,
        max_groups: int | None = None,
        max_group_depth: int | None = None,
        max_visited_objects: int | None = None,
        max_attrs_per_object: int | None = None,
        max_string_bytes: int | None = None,
        max_vlen_elements: int | None = None,
        max_external_link_depth: int | None = None,
        max_external_file_opens: int | None = None,
        max_filter_expansion_ratio: int | None = None,
        max_total_alloc_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
    ) -> SecurityLimits: ...
    @staticmethod
    def from_dict(mapping: Mapping[str, int | None]) -> SecurityLimits: ...
    def to_dict(self) -> dict[str, int | None]: ...
    @property
    def max_groups(self) -> int: ...
    @property
    def max_group_depth(self) -> int: ...
    @property
    def max_visited_objects(self) -> int: ...
    @property
    def max_attrs_per_object(self) -> int: ...
    @property
    def max_string_bytes(self) -> int: ...
    @property
    def max_vlen_elements(self) -> int: ...
    @property
    def max_external_link_depth(self) -> int: ...
    @property
    def max_external_file_opens(self) -> int: ...
    @property
    def max_filter_expansion_ratio(self) -> int: ...
    @property
    def max_total_alloc_bytes(self) -> int: ...
    @property
    def max_chunk_bytes(self) -> int: ...
    @property
    def max_object_header_bytes(self) -> int | None: ...
    @property
    def max_metadata_cache_bytes(self) -> int | None: ...

SecurityOption = SecurityLimits | Literal["default", "untrusted"] | None

class SliceOutOfBoundsError(IndexError): ...
class DatasetNotFoundError(KeyError): ...
class GroupNotFoundError(KeyError): ...
class AttributeNotFoundError(KeyError): ...

class ArrowArrayHolder:
    @property
    def num_rows(self) -> int: ...
    @property
    def null_count(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def name(self) -> str: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...

class ArrowTableStream:
    @property
    def num_columns(self) -> int: ...
    @property
    def column_names(self) -> list[str]: ...
    @property
    def schema_metadata(self) -> dict[str, str]: ...
    def pushdown_stats(self) -> dict[str, Any]: ...
    def close(self) -> None: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...

def backend_info() -> dict[str, Any]: ...
def capabilities() -> dict[str, bool]: ...
def arrow_live_buffer_count() -> int: ...
def arrow_abi_info() -> dict[str, Any]: ...
def open_arrow_stream(
    path: str,
    *,
    variables: list[str] | None = None,
    group_path: str | None = None,
    mode: str = "auto",
    row_group_rows: int = 65536,
    max_mem_bytes: int | None = None,
    filters: list[tuple[str, float, float]] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    time_range: tuple[str, str] | None = None,
    mask_fill: bool = True,
    scale_values: bool = True,
    nan_as_null: bool = False,
    include_coords: bool = True,
    include_geometry: bool = True,
) -> ArrowTableStream: ...

class NcFileHandle:
    @staticmethod
    def open(
        path: str,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        member: str | None = None,
        max_archive_bytes: int | None = None,
        strict_snapshot: bool = False,
        file_locking: str | None = None,
        consistency_policy: str | None = None,
        io_max_retries: int = 0,
        retry_estale: bool = False,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        filter_registry: FilterRegistry | None = None,
        security: SecurityOption = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Mapping[str, Any] | Any | None = None,
    ) -> NcFileHandle: ...
    @staticmethod
    def from_bytes(
        data: Any,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        chunk_cache_preemption: float | None = None,
        member: str | None = None,
        max_archive_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        filter_registry: FilterRegistry | None = None,
        security: SecurityOption = None,
    ) -> NcFileHandle: ...
    @staticmethod
    def open_http(
        url: str,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        chunk_cache_preemption: float | None = None,
        block_size: int = 1048576,
        max_blocks: int = 128,
        max_concurrency: int = 8,
        max_coalesce_gap: int = 65536,
        max_coalesce_bytes: int | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 30.0,
        max_retries: int = 3,
        retry_base_backoff_s: float = 0.1,
        retry_max_backoff_s: float = 5.0,
        headers: list[tuple[str, str]] | None = None,
        follow_redirects: bool = True,
        max_redirects: int | None = None,
        member: str | None = None,
        max_archive_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        filter_registry: Any = None,
        security: SecurityOption = None,
    ) -> NcFileHandle: ...
    @staticmethod
    def from_range_reader(
        total_len: int,
        reader: Callable[[int, int], bytes | bytearray | memoryview],
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        chunk_cache_preemption: float | None = None,
        block_size: int = 1048576,
        max_blocks: int = 128,
        member: str | None = None,
        max_archive_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        filter_registry: Any = None,
        security: SecurityOption = None,
        batch_reader: Callable[[list[tuple[int, int]]], Sequence[bytes | bytearray | memoryview]]
        | None = None,
    ) -> NcFileHandle: ...
    def cache_stats(self) -> dict[str, int] | None: ...
    def remote_io_stats(self) -> dict[str, int] | None: ...
    @property
    def format(self) -> str: ...
    @property
    def max_read_bytes(self) -> int | None: ...
    @property
    def num_threads(self) -> int | None: ...
    @property
    def storage_mode(self) -> str: ...
    def chunk_cache_config(self) -> dict[str, Any] | None: ...
    def get_chunk_cache(self) -> tuple[int, int, float] | None: ...
    def set_chunk_cache(
        self,
        size: int | None = None,
        nelems: int | None = None,
        preemption: float | None = None,
    ) -> None: ...
    def chunk_cache_stats(self) -> dict[str, int] | None: ...
    def get_var_chunk_cache(
        self,
        name: str,
        group_path: str | None = None,
    ) -> tuple[int, int, float] | None: ...
    def set_var_chunk_cache(
        self,
        name: str,
        size: int | None = None,
        nelems: int | None = None,
        preemption: float | None = None,
        group_path: str | None = None,
    ) -> None: ...
    def var_chunk_cache_stats(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, int] | None: ...
    def auto_size_var_chunk_cache(
        self,
        name: str,
        fastest_axis: int,
        budget_bytes: int,
        *,
        slot_multiplier: int = 100,
        min_slots: int = 521,
        preemption: float = 0.75,
        group_path: str | None = None,
    ) -> dict[str, Any] | None: ...
    def header_cache_stats(self) -> dict[str, Any] | None: ...
    def variable_manifest(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any]: ...
    def read_raw_chunks(
        self,
        name: str,
        *,
        group_path: str | None = None,
        chunk_coords: list[list[int]] | None = None,
        include_bytes: bool = True,
    ) -> dict[str, Any]: ...
    def all_variable_manifests(self) -> dict[str, dict[str, Any]]: ...
    def attribute_metadata(
        self,
        attr_name: str,
        var_name: str | None = None,
        group_path: str | None = None,
    ) -> dict[str, Any] | None: ...
    def read_many(
        self,
        requests: list[
            tuple[
                str,
                list[tuple[bool, int, int, int]] | None,
                list[int],
                list[tuple[list[tuple[bool, int, int, int]], list[int]]] | None,
            ]
        ],
        *,
        group_path: str | None = None,
        on_error: str = "raise",
        max_gap_bytes: int = 65536,
        max_coalesced_bytes: int | None = None,
        max_memory_bytes: int | None = None,
        use_parallel_decode: bool = True,
    ) -> list[Any]: ...
    def chunk_manifest(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any] | None: ...
    @property
    def resolved_storage_mode(self) -> str: ...
    @property
    def filesystem_kind(self) -> str: ...
    @property
    def storage_medium(self) -> str: ...
    @property
    def io_concurrency(self) -> int | None: ...
    @property
    def io_prefetch_bytes(self) -> int: ...
    @property
    def single_file_decoupled_runs(self) -> int: ...
    @property
    def file_locking(self) -> str: ...
    @overload
    def dump_cdl(
        self,
        *,
        output_format: str = "cdl",
        header_only: bool = False,
        coord_data_only: bool = False,
        dataset_name: str | None = None,
        location: str | None = None,
        output_path: None = None,
    ) -> str: ...
    @overload
    def dump_cdl(
        self,
        *,
        output_format: str = "cdl",
        header_only: bool = False,
        coord_data_only: bool = False,
        dataset_name: str | None = None,
        location: str | None = None,
        output_path: str,
    ) -> None: ...
    def variable_filters(
        self,
        name: str,
        group_path: str | None = None,
    ) -> list[dict[str, Any]]: ...
    def variable_storage_meta(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any]: ...
    def variable_attrs(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any]: ...
    def group_metadata_compat(
        self,
        group_path: str | None = None,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[tuple[str, tuple[str, ...], tuple[int, ...], str, dict[str, Any] | None]],
        dict[str, Any],
        list[str],
    ]: ...
    def group_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[Any],
        dict[str, Any],
        list[str],
    ]: ...
    def read_variable_decoded(
        self,
        name: str,
        mask: bool = True,
        unpack: bool = True,
        mask_default_fill: bool = True,
        group_path: str | None = None,
    ) -> Any: ...
    def read_slice_decoded(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        mask: bool = True,
        unpack: bool = True,
        mask_default_fill: bool = True,
        group_path: str | None = None,
    ) -> Any: ...
    @property
    def has_committed_types(self) -> bool: ...
    def group_udt_types(
        self,
        group_path: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]: ...
    def read_variable(
        self,
        name: str,
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_slice(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def group_paths(self, group_path: str | None = None) -> list[str]: ...
    def group_links(
        self,
        group_path: str | None = None,
    ) -> list[tuple[str, str, str, str | None]]: ...
    def walk_groups_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> list[
        tuple[
            str,
            list[tuple[str, int, bool]],
            list[Any],
            dict[str, Any],
            list[str],
        ]
    ]: ...
    def read_outer(
        self,
        name: str,
        axes: list[tuple[Any, ...]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_vectorized(
        self,
        name: str,
        axes: list[tuple[Any, ...]],
        vec_shape: list[int],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def cf_coordinate_axes(
        self,
        group_path: str | None = None,
    ) -> list[tuple[str, str, str]]: ...
    def cf_variable_axes(
        self,
        name: str,
        group_path: str | None = None,
    ) -> list[tuple[str, str, str]]: ...
    def cf_variable_bounds(
        self,
        name: str,
        group_path: str | None = None,
    ) -> str | None: ...
    def cf_variable_crs(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any] | None: ...
    def cf_time_coordinates(
        self,
        group_path: str | None = None,
    ) -> list[dict[str, Any]]: ...
    def cf_time_coordinates_with_errors(
        self,
        group_path: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]: ...
    def cf_variable_time_coordinate(
        self,
        name: str,
        group_path: str | None = None,
    ) -> dict[str, Any] | None: ...
    def cf_time_variables(
        self,
        group_path: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]: ...
    def decode_cf_time_variable(
        self,
        name: str,
        group_path: str | None = None,
        time_unit: str | None = None,
        allow_rounding: bool = False,
    ) -> tuple[dict[str, Any], Any]: ...
    def decode_cf_time_variable_checked(
        self,
        name: str,
        group_path: str | None = None,
        time_unit: str = "ns",
        allow_rounding: bool = False,
    ) -> tuple[dict[str, Any], Any | None, dict[str, Any]]: ...
    def decode_wrf_times(
        self,
        name: str,
        group_path: str | None = None,
        time_unit: str | None = None,
        allow_rounding: bool = False,
    ) -> Any: ...
    def read_tensor(
        self,
        name: str,
        group_path: str | None = None,
        selections: list[tuple[bool, int, int, int]] | None = None,
        order: str = "C",
        read_only: bool = False,
    ) -> DlpackTensor: ...
    def read_dlpack(
        self,
        name: str,
        group_path: str | None = None,
        selections: list[tuple[bool, int, int, int]] | None = None,
        order: str = "C",
        read_only: bool = False,
        max_version: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def variable_to_arrow(
        self,
        name: str,
        group_path: str | None = None,
        selections: list[tuple[bool, int, int, int]] | None = None,
        mask_fill: bool = True,
        scale_values: bool = True,
        nan_as_null: bool = False,
    ) -> ArrowArrayHolder: ...

def decode_cf_times(
    values: Any,
    units: str,
    calendar: str = "standard",
    time_unit: str | None = None,
    allow_rounding: bool = False,
) -> Any: ...
def decode_cf_datetime64(
    values: Any,
    units: str,
    calendar: str = "standard",
    time_unit: str = "ns",
    allow_rounding: bool = False,
) -> tuple[Any | None, dict[str, Any]]: ...
def decode_cf_timedeltas(
    values: Any,
    units: str,
    time_unit: str = "ns",
    allow_rounding: bool = False,
) -> Any: ...
def decode_cf_timedelta64(
    values: Any,
    units: str,
    time_unit: str = "ns",
    allow_rounding: bool = False,
) -> tuple[Any | None, dict[str, Any]]: ...
def decode_cf_day_as_format(
    values: Any,
    calendar: str = "standard",
    time_unit: str | None = None,
    allow_rounding: bool = False,
) -> Any: ...
def classify_cf_time_units(
    units: str,
    calendar: str = "standard",
) -> dict[str, Any] | None: ...

class DlpackTensor:
    @property
    def shape(self) -> list[int]: ...
    @property
    def strides(self) -> list[int]: ...
    @property
    def byte_strides(self) -> list[int]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def itemsize(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def read_only(self) -> bool: ...
    @property
    def is_c_contiguous(self) -> bool: ...
    @property
    def is_f_contiguous(self) -> bool: ...
    @property
    def order(self) -> str: ...
    @property
    def data_ptr(self) -> int: ...
    def to_order(self, order: str = "C") -> DlpackTensor: ...
    def transpose(self) -> DlpackTensor: ...
    def read_only_view(self) -> DlpackTensor: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __buffer__(self, flags: int) -> memoryview: ...

def dlpack_abi_version() -> tuple[int, int]: ...
def dlpack_live_buffer_count() -> int: ...
@overload
def dump_cdl(
    path: str,
    *,
    output_format: str = "cdl",
    header_only: bool = False,
    coord_data_only: bool = False,
    special_attrs: bool = False,
    iso_times: bool = False,
    variables: list[str] | None = None,
    groups: list[str] | None = None,
    precision: tuple[int, int] | None = None,
    line_length: int = 80,
    brief_annotation: Literal["c", "fortran"] | None = None,
    full_annotation: Literal["c", "fortran"] | None = None,
    output_path: None = None,
    security: SecurityOption = None,
) -> str: ...
@overload
def dump_cdl(
    path: str,
    *,
    output_format: str = "cdl",
    header_only: bool = False,
    coord_data_only: bool = False,
    special_attrs: bool = False,
    iso_times: bool = False,
    variables: list[str] | None = None,
    groups: list[str] | None = None,
    precision: tuple[int, int] | None = None,
    line_length: int = 80,
    brief_annotation: Literal["c", "fortran"] | None = None,
    full_annotation: Literal["c", "fortran"] | None = None,
    output_path: str,
    security: SecurityOption = None,
) -> None: ...
@overload
def compile_cdl(
    cdl: str,
    output_path: None = None,
    *,
    format: str | None = None,
    exclusive: bool = False,
) -> bytes: ...
@overload
def compile_cdl(
    cdl: str,
    output_path: str,
    *,
    format: str | None = None,
    exclusive: bool = False,
) -> str: ...

class MfNcStore:
    @staticmethod
    def open(
        paths: list[str],
        group_path: str | None = None,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_open_files: int | None = None,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        outer_workers: int | None = None,
        scan_io_cap: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        rlimit_nofile: int | None = None,
        max_mem_bytes: int | None = None,
        ledger_dir: str | os.PathLike[str] | None = None,
        policy: Mapping[str, Any] | Any | None = None,
        session: PlannedSession | None = None,
        collect_manifests: bool = True,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        security: SecurityOption = None,
        remote_config: Mapping[str, Any] | None = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> MfNcStore: ...
    @property
    def paths(self) -> list[str]: ...
    @property
    def num_files(self) -> int: ...
    @property
    def group_path(self) -> str | None: ...
    @property
    def open_file_count(self) -> int: ...
    @property
    def max_open_files(self) -> int: ...
    @property
    def per_file_chunk_cache_bytes(self) -> int: ...
    @property
    def total_chunk_cache_bytes(self) -> int: ...
    @property
    def scan_workers(self) -> int: ...
    @property
    def file_workers(self) -> int: ...
    @property
    def inner_rayon_threads(self) -> int: ...
    @property
    def flat_threads(self) -> int: ...
    @property
    def io_concurrency(self) -> int | None: ...
    @property
    def io_prefetch_bytes(self) -> int: ...
    @property
    def storage_mode(self) -> str: ...
    @property
    def storage_medium(self) -> str: ...
    def reorder(self, order: list[int]) -> None: ...
    def close(self) -> None: ...
    def metadata(
        self,
    ) -> list[
        tuple[
            str,
            str,
            list[tuple[str, int, bool]],
            list[tuple[str, list[str], list[int], str, dict[str, Any], list[int] | None]],
            dict[str, Any],
            list[str],
        ]
    ]: ...
    def chunk_manifests(self) -> list[dict[str, dict[str, Any]]]: ...
    def plan_summary(self) -> dict[str, Any]: ...
    def cf_time_coordinates(self) -> list[list[dict[str, Any]]]: ...
    def complex_variable_kinds(self) -> dict[str, str]: ...
    def read_file_slice(
        self,
        file_idx: int,
        name: str,
        axes: list[tuple[Any, ...]],
        decode_complex: bool = True,
    ) -> Any: ...
    def read_concat_slice(
        self,
        name: str,
        concat_axis: int,
        file_lengths: list[int],
        axes: list[tuple[Any, ...]],
        decode_complex: bool = True,
    ) -> Any: ...
    def peak_open_file_count(self) -> int: ...
    def discover_tree_metadata(
        self,
        group_filter: list[str] | None = None,
        policy: str = "strict",
    ) -> dict[str, Any]: ...
    def read_group_file_slice(
        self,
        file_idx: int,
        group_path: str | None,
        name: str,
        axes: list[tuple[Any, ...]],
        decode_complex: bool = True,
    ) -> Any: ...
    def read_group_concat_slice(
        self,
        group_path: str | None,
        name: str,
        file_indices: list[int],
        concat_axis: int,
        file_lengths: list[int],
        axes: list[tuple[Any, ...]],
        decode_complex: bool = True,
    ) -> Any: ...
    def read_batch_chunks(
        self,
        file_idx: int,
        requests: list[
            tuple[
                str,
                list[tuple[bool, int, int, int]] | None,
                list[int],
                list[tuple[list[tuple[bool, int, int, int]], list[int]]] | None,
            ]
        ],
        group_path: str | None = None,
        on_error: str = "raise",
        max_gap_bytes: int = 1048576,
        max_coalesced_bytes: int | None = None,
        max_memory_bytes: int | None = None,
        use_parallel_decode: bool = False,
    ) -> list[Any]: ...

def probe_system_memory() -> dict[str, Any]: ...
def probe_system_topology() -> dict[str, Any]: ...
def probe_storage_medium(path: str) -> str: ...
def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    prefetch_buffers: int = 1,
    prefer_physical_cores: bool = False,
    clamp_low_ram: bool = False,
    max_mem_bytes: int | None = None,
    ledger_dir: str | os.PathLike[str] | None = None,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def set_scoped_threads(n: int | None = None) -> int | None: ...
def current_scoped_threads() -> int | None: ...
def active_rayon_threads() -> int: ...
def consolidate_chunks(
    shape: list[int],
    base_chunks: list[int],
    itemsize: int,
    max_bytes: int,
    axis_priority: list[int] | None = None,
    fixed_axes: list[bool] | None = None,
) -> list[int]: ...
def plan_streaming_rechunk(
    shape: list[int],
    itemsize: int,
    source_chunks: list[int] | None = None,
    target_chunks: list[int] | None = None,
    concurrent_vars: int = 1,
    unlimited_axis: int | None = None,
    explicit_window: list[int] | None = None,
    max_mem_bytes: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    prefetch_buffers: int = 1,
    num_workers: int | None = None,
    threads_per_worker: int | None = None,
    auto_stream: str = "auto",
    ledger_dir: str | os.PathLike[str] | None = None,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def clamp_open_limits(
    available_bytes: int,
    explicit_max_mem: int | None = None,
    default_read_cap: int = ...,
    default_chunk_cap: int = 268435456,
    default_header_cap: int = 67108864,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, int]: ...
def adjust_batch_window(
    current_batch: list[int],
    align_chunks: list[int],
    domain_shape: list[int],
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    estimated_working_set_bytes: int,
    pareto_cap_bytes: int | None = None,
    allow_coalesce: bool = True,
    num_workers: int = 1,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def adjust_vertical_chunk_levels(
    current_window: int,
    total_extent: int,
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    per_slice_bytes: int,
    storage_chunk: int | None = None,
    prefetch_buffers: int = 1,
    allow_grow: bool = True,
    policy: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]: ...
def read_cooperative_ledger(
    ledger_dir: str | os.PathLike[str] | None = None,
    exclude_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]: ...

class LiveRssGovernor:
    def __init__(
        self,
        shape: list[int],
        itemsize: int,
        align_chunks: list[int],
        source_chunks: list[int] | None = None,
        target_chunks: list[int] | None = None,
        max_mem_bytes: int | None = None,
        allow_coalesce: bool = True,
        num_workers: int | None = None,
        threads_per_worker: int | None = None,
        auto_stream: str = "auto",
        policy: Mapping[str, Any] | Any | None = None,
    ) -> None: ...
    @staticmethod
    def from_plan(
        plan: dict[str, Any],
        align_chunks: list[int],
        domain_shape: list[int],
        allow_coalesce: bool = True,
        policy: Mapping[str, Any] | Any | None = None,
    ) -> LiveRssGovernor: ...
    def observe_and_adjust(
        self,
        current_batch: list[int],
        current_rss_bytes: int,
        available_bytes: int,
        estimated_working_set_bytes: int,
    ) -> dict[str, Any]: ...
    def step_live(
        self,
        current_batch: list[int],
        estimated_working_set_bytes: int,
    ) -> dict[str, Any]: ...

class CooperativeHostLease:
    def __init__(
        self,
        reserved_bytes: int,
        reserved_cpus: int = 1,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> None: ...
    @property
    def path(self) -> str: ...
    @property
    def reserved_bytes(self) -> int: ...
    @property
    def reserved_cpus(self) -> int: ...
    @property
    def pid(self) -> int: ...
    @property
    def is_active(self) -> bool: ...
    def release(self) -> None: ...
    def __enter__(self) -> CooperativeHostLease: ...
    def __exit__(
        self,
        exc_type: Any = None,
        exc: Any = None,
        tb: Any = None,
    ) -> bool: ...

class PlannedSession:
    def __init__(
        self,
        max_mem_bytes: int | None = None,
        num_threads: int | None = None,
        num_workers: int | None = None,
        auto_stream: str = "auto",
        shared_mmap_bytes: int = 0,
        extra_private_bytes: int = 0,
        clamp_low_ram: bool = False,
        prefer_physical_cores: bool = False,
        prefetch_buffers: int = 1,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        ledger_dir: str | os.PathLike[str] | None = None,
        policy: Mapping[str, Any] | Any | None = None,
        available_bytes_override: int | None = None,
        total_bytes_override: int | None = None,
        process_rss_bytes_override: int | None = None,
        alloc_cpus_override: int | None = None,
        physical_cpus_override: int | None = None,
    ) -> None: ...
    @property
    def budget_cpus(self) -> int: ...
    @property
    def budget_bytes(self) -> int: ...
    @property
    def max_mem_bytes(self) -> int | None: ...
    @property
    def num_threads(self) -> int | None: ...
    @property
    def num_workers(self) -> int | None: ...
    @property
    def auto_stream(self) -> str: ...
    @property
    def io_concurrency(self) -> int | None: ...
    @property
    def io_prefetch_bytes(self) -> int | None: ...
    def open_limits(
        self,
        default_read_cap: int = ...,
        default_chunk_cap: int = 268435456,
        default_header_cap: int = 67108864,
    ) -> dict[str, int]: ...
    def plan_worker_pool(
        self,
        task_count: int | None = None,
        per_worker_base_bytes: int = 0,
        per_task_bytes: int = 0,
        min_worker_budget_bytes: int | None = None,
        max_workers: int | None = None,
        threads_per_worker: int | None = None,
    ) -> dict[str, Any]: ...
    def plan_streaming_rechunk(
        self,
        shape: list[int],
        itemsize: int,
        source_chunks: list[int] | None = None,
        target_chunks: list[int] | None = None,
        concurrent_vars: int = 1,
        unlimited_axis: int | None = None,
        explicit_window: list[int] | None = None,
        auto_stream: str | None = None,
    ) -> dict[str, Any]: ...
    def plan_multifile(
        self,
        file_count: int,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        max_open_files: int | None = None,
        rlimit_nofile: int | None = None,
        outer_workers: int | None = None,
        scan_io_cap: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        storage_medium: str | None = None,
    ) -> dict[str, Any]: ...
    def plan_mf_chunks(
        self,
        virtual_shape: list[int],
        base_chunks: list[int],
        itemsize: int,
        concat_axis: int,
        max_chunk_bytes: int | None = None,
    ) -> list[int]: ...
    def bounded_write_batch_bytes(self) -> int: ...
    def bounded_write_batch_chunks(self, chunk_bytes: int) -> int: ...
    def acquire_lease(
        self,
        reserved_bytes: int,
        reserved_cpus: int = 1,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> str: ...
    def release_lease(self) -> None: ...
    def refresh_state(self) -> None: ...
    def telemetry(self) -> dict[str, Any]: ...

class ProgressReporter:
    def __init__(
        self,
        label: str = "read",
        codec_name: str = "none",
        total_items: int | None = None,
        target_name: str | None = None,
        mode: str = "auto",
        is_child_worker: bool = False,
    ) -> None: ...
    @property
    def effective_mode(self) -> str: ...
    @property
    def is_enabled(self) -> bool: ...
    @property
    def elapsed_s(self) -> float: ...
    def report(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
        done: bool = False,
    ) -> None: ...
    def finish(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
    ) -> None: ...
    def format_line(
        self,
        items_done: int,
        items_total: int | None = None,
        raw_bytes: int = 0,
        encoded_bytes: int = 0,
        elapsed_s: float | None = None,
        done: bool = False,
    ) -> str: ...
    def __enter__(self) -> ProgressReporter: ...
    def __exit__(
        self,
        exc_type: Any = None,
        exc: Any = None,
        tb: Any = None,
    ) -> bool: ...

class DiffReport:
    @property
    def left_path(self) -> str: ...
    @property
    def right_path(self) -> str: ...
    @property
    def left_format(self) -> str: ...
    @property
    def right_format(self) -> str: ...
    @property
    def identical(self) -> bool: ...
    @property
    def truncated(self) -> bool: ...
    @property
    def exit_code(self) -> int: ...
    @property
    def schema_diffs(self) -> list[dict[str, Any]]: ...
    @property
    def variable_diffs(self) -> list[dict[str, Any]]: ...
    def to_text(self) -> str: ...
    def to_json(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

def compare_netcdf(
    left: str,
    right: str,
    *,
    compare_metadata: bool = True,
    compare_data: bool = True,
    compare_format: bool = True,
    compare_global_attrs: bool = True,
    compare_attrs: bool = True,
    compare_groups: bool = True,
    compare_chunking: bool = False,
    ignore_attrs: list[str] | None = None,
    include_vars: list[str] | None = None,
    exclude_vars: list[str] | None = None,
    force_dtype_compare: bool = False,
    atol: float = 0.0,
    rtol: float = 0.0,
    max_ulp: int | None = None,
    equal_nan: bool = True,
    check_nan_payload: bool = False,
    check_signed_zero: bool = False,
    check_fill_mask: bool = True,
    max_diffs_per_var: int | None = None,
    max_total_diffs: int | None = None,
    quiet: bool = False,
    slab_budget_bytes: int = 16777216,
    num_threads: int | None = None,
    record_samples: int = 5,
    security: SecurityOption = None,
) -> DiffReport: ...

class CfLintReport:
    @property
    def file(self) -> str | None: ...
    @property
    def cf_version(self) -> str: ...
    @property
    def declared_conventions(self) -> str | None: ...
    @property
    def error_count(self) -> int: ...
    @property
    def warning_count(self) -> int: ...
    @property
    def info_count(self) -> int: ...
    @property
    def diagnostics(self) -> list[dict[str, Any]]: ...
    def is_clean(self, strict: bool = False) -> bool: ...
    def exit_code(self, strict: bool = False) -> int: ...
    def to_text(self) -> str: ...
    def to_json(self) -> str: ...
    def to_sarif(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

def lint_cf(
    path: str,
    *,
    cf_version: str | None = None,
    strict: bool = False,
    check_coord_monotonic: bool = False,
    check_recommended_metadata: bool = True,
    check_standard_names: bool = True,
    standard_name_table_xml: str | None = None,
    security: SecurityOption = None,
) -> CfLintReport: ...
def list_archive_members(
    path: str,
    *,
    max_archive_bytes: int | None = None,
) -> list[dict[str, Any]]: ...
def scan_catalog(
    paths: list[str],
    *,
    recursive: bool = True,
    attrs: list[str] | None = None,
    num_threads: int | None = None,
    include_archives: bool = True,
    ignore_errors: bool = False,
    skip_unchanged: dict[str, tuple[int, int]] | None = None,
    max_archive_bytes: int | None = None,
) -> dict[str, Any]: ...
def concat_netcdf(
    inputs: list[str],
    output: str,
    *,
    dim: str = "time",
    mode: str = "record",
    append_history: bool = False,
    history_entry: str | None = None,
    record_threads: bool = False,
    jobs: int | None = None,
    max_mem_bytes: int | None = None,
    dry_run: bool = False,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def ensemble_mean(
    inputs: list[str],
    output: str,
    *,
    variables: list[str] | None = None,
    include_coords: bool = True,
    max_mem_bytes: int | None = None,
    auto_stream: str = "auto",
    offline_storage_policy: str = "sequential",
    storage_medium: str | None = None,
    format: str | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    max_open_files: int | None = None,
    chunk_cache_bytes: int | None = None,
    chunk_cache_slots: int | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def ensemble_diff(
    left: str,
    right: str,
    output: str,
    *,
    op: str = "sub",
    variables: list[str] | None = None,
    include_coords: bool = True,
    max_mem_bytes: int | None = None,
    auto_stream: str = "auto",
    offline_storage_policy: str = "sequential",
    storage_medium: str | None = None,
    format: str | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    max_open_files: int | None = None,
    chunk_cache_bytes: int | None = None,
    chunk_cache_slots: int | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def subset_netcdf(
    input: str,
    output: str,
    *,
    variables: list[str] | None = None,
    groups: list[str] | None = None,
    include_coords: bool = True,
    hyperslab: dict[str, tuple[int | None, int | None, int | None]] | None = None,
    fix_unlimited: list[str] | None = None,
    make_unlimited: list[str] | None = None,
    fix_all_unlimited: bool = False,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    max_mem_bytes: int | None = None,
    dry_run: bool = False,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def convert_netcdf_kind(
    input: str,
    output: str,
    kind: str,
    *,
    fix_all_unlimited: bool = False,
    fix_unlimited: list[str] | None = None,
    make_unlimited: list[str] | None = None,
    default_chunks: list[int] | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    var_overrides: dict[str, dict[str, Any]] | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    max_mem_bytes: int | None = None,
    dry_run: bool = False,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def plan_two_stage_rechunk(
    shape: list[int],
    source_chunks: list[int],
    target_chunks: list[int],
    element_size: int,
    max_mem_bytes: int,
    *,
    order: list[int] | None = None,
    compression_ratio_hint: float = 1.0,
) -> dict[str, Any]: ...
def rechunk_netcdf(
    input: str,
    output: str,
    *,
    variable_chunks: dict[str, list[int]] | None = None,
    default_chunks: list[int] | None = None,
    transpose: dict[str, list[int]] | None = None,
    deflate_level: int | None = None,
    shuffle: bool = False,
    fletcher32: bool = False,
    max_mem_bytes: int | None = None,
    temp_dir: str | None = None,
    format: str | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    compression_ratio_hint: float = 1.0,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def transpose_netcdf(
    input: str,
    output: str,
    order: dict[str, list[int]],
    *,
    variable_chunks: dict[str, list[int]] | None = None,
    default_chunks: list[int] | None = None,
    deflate_level: int | None = None,
    shuffle: bool = False,
    fletcher32: bool = False,
    max_mem_bytes: int | None = None,
    temp_dir: str | None = None,
    format: str | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def scan_file(
    path: str,
    *,
    verify_decompress: bool = True,
    max_chunk_bytes: int | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def recover_file(
    input: str,
    output: str,
    *,
    report_path: str | None = None,
    truncate_to_complete_records: bool = False,
    max_chunk_bytes: int | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def set_log_level(level: int | str) -> None: ...
def get_log_level() -> int: ...
def profile_netcdf_read(
    path: str,
    *,
    variables: list[str] | None = None,
    level: str = "summary",
    chunk_cache_bytes: int | None = None,
    chunk_cache_slots: int | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def plan_range_coalesce(
    ranges: list[tuple[int, int]],
    total_len: int,
    max_gap_bytes: int = 65536,
    max_coalesced_bytes: int | None = None,
    max_concurrency: int = 8,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]: ...
def create_virtual_variable(
    name: str,
    sources: list[tuple[str, str, list[int]]],
    dim: str = "time",
    *,
    output: str | None = None,
    relative_paths: bool = True,
    fill_value_le: bytes | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
) -> dict[str, Any]: ...
def aggregate_netcdf(
    paths: list[str],
    out: str,
    dim: str = "time",
    mode: str = "virtual",
    *,
    relative_paths: bool = True,
    fill_value_le: bytes | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
) -> dict[str, Any]: ...
def write_netcdf_dataset(
    path: str,
    dims: list[tuple[str, int]],
    vars: list[dict[str, Any]],
    *,
    mode: str = "w",
    format: str = "NETCDF4",
    unlimited_dims: list[str] | None = None,
    append_dim: str | None = None,
    region: dict[str, tuple[int, int]] | None = None,
    global_attrs: dict[str, Any] | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    max_mem_bytes: int | None = None,
    atomic: bool = True,
) -> dict[str, Any]: ...
def write_netcdf_bytes(
    dims: list[tuple[str, int]],
    vars: list[dict[str, Any]],
    *,
    format: str = "NETCDF4",
    unlimited_dims: list[str] | None = None,
    global_attrs: dict[str, Any] | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
) -> tuple[str, bytes]: ...
def supported_filters() -> list[dict[str, Any]]: ...
def filter_name(id: int) -> str | None: ...
def shared_chunk_cache_stats() -> dict[str, Any]: ...
def configure_shared_chunk_cache(
    *,
    max_bytes: int | None = None,
    max_slots: int | None = None,
    preemption: float | None = None,
) -> dict[str, Any]: ...
def shared_chunk_cache_control(
    *,
    clear: bool = False,
    invalidate_path: str | None = None,
    push_budget_bytes: int | None = None,
    pop_budget_token: int | None = None,
) -> int: ...
def write_netcdf_with_encoding(
    path: str,
    dims: list[tuple[str, int, bool]],
    variables: list[dict[str, Any]],
    *,
    global_attrs: dict[str, Any] | None = None,
    format: str = "NETCDF4",
    atomic: bool = True,
) -> None: ...
def extract_chunk_manifests(
    paths: list[str],
    variables: list[str] | None = None,
    parallel: bool = True,
    max_open_files: int | None = None,
    num_threads: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
) -> list[tuple[str, dict[str, dict[str, Any]]]]: ...

# ---------------------------------------------------------------------------
# NCZarr v2 / Zarr v2 / Zarr v3 and DAP2 / DAP4 bindings
# ---------------------------------------------------------------------------

def is_nczarr_store(path: str) -> bool: ...

class NczarrDatasetHandle:
    @staticmethod
    def open_uri(
        uri: str,
        *,
        try_consolidated: bool = True,
        max_chunk_bytes: int | None = None,
        max_metadata_bytes: int | None = None,
        max_zip_entry_bytes: int | None = None,
        max_zip_entries: int | None = None,
        num_threads: int | None = None,
        timeout_s: float = 30.0,
        security: SecurityOption = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> NczarrDatasetHandle: ...
    @staticmethod
    def open_directory(
        path: str,
        *,
        try_consolidated: bool = True,
        max_chunk_bytes: int | None = None,
        max_metadata_bytes: int | None = None,
        num_threads: int | None = None,
        security: SecurityOption = None,
    ) -> NczarrDatasetHandle: ...
    @staticmethod
    def open_zip(
        path: str,
        *,
        try_consolidated: bool = True,
        max_chunk_bytes: int | None = None,
        max_metadata_bytes: int | None = None,
        max_zip_entry_bytes: int | None = None,
        max_zip_entries: int | None = None,
        num_threads: int | None = None,
        security: SecurityOption = None,
    ) -> NczarrDatasetHandle: ...
    @property
    def format(self) -> str: ...
    @property
    def storage_mode(self) -> str: ...
    @property
    def resolved_storage_mode(self) -> str: ...
    @property
    def filesystem_kind(self) -> str: ...
    @property
    def storage_medium(self) -> str: ...
    @property
    def file_locking(self) -> str: ...
    def group_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> tuple[list[tuple[str, int, bool]], list[Any], dict[str, Any], list[str]]: ...
    def walk_groups_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> list[tuple[str, list[tuple[str, int, bool]], list[Any], dict[str, Any], list[str]]]: ...
    def array_metadata(self, var_path: str) -> dict[str, Any]: ...
    def variable_filters(self, name: str, group_path: str | None = None) -> list[dict[str, Any]]: ...
    def read_chunk(self, var_path: str, chunk_coords: list[int]) -> Any: ...
    def read_variable(
        self,
        name: str,
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_slice(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_outer(
        self,
        name: str,
        axes: list[tuple[Any, ...]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...

class NczarrWriterHandle:
    @staticmethod
    def create(
        path: str,
        *,
        format: str = "nczarr_v2",
        consolidate: bool = True,
        separator: str = ".",
        zip_compression: str = "store",
        timeout_s: float = 30.0,
        storage_options: Mapping[str, Any] | None = None,
        num_threads: int | None = None,
    ) -> NczarrWriterHandle: ...
    def create_group(self, path: str) -> None: ...
    def define_dimension(
        self,
        group_path: str,
        name: str,
        size: int,
        is_unlimited: bool = False,
    ) -> None: ...
    def resize_dimension(self, group_path: str, dim_name: str, new_size: int) -> None: ...
    def set_group_attribute(self, group_path: str, name: str, value: Any) -> None: ...
    def define_variable(
        self,
        group_path: str,
        name: str,
        dtype: str,
        dim_names: list[str],
        *,
        chunk_shape: list[int] | None = None,
        fill_value: bytes | None = None,
        codecs: list[dict[str, Any]] | None = None,
        shard_shape: list[int] | None = None,
        shard_index_location: str = "end",
        is_scalar: bool = False,
        attrs: dict[str, Any] | None = None,
    ) -> str: ...
    def write_variable(self, var_path: str, data: bytes) -> None: ...
    def write_variable_strings(self, var_path: str, data: list[str]) -> None: ...
    def finish(self) -> None: ...

class DapDatasetHandle:
    @staticmethod
    def open(
        url: str,
        *,
        version: str | None = None,
        timeout_s: float = 30.0,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 30.0,
        max_retries: int = 3,
        retry_base_backoff_s: float = 0.1,
        retry_max_backoff_s: float = 5.0,
        headers: list[tuple[str, str]] | None = None,
        follow_redirects: bool = True,
        max_redirects: int | None = None,
        fetch_dap2_das: bool = True,
        dap4_checksum: str = "verify",
        send_dap4_checksum_param: bool = False,
        max_response_bytes: int | None = None,
        max_read_bytes: int | None = None,
        max_elements: int | None = None,
        security: SecurityOption = None,
    ) -> DapDatasetHandle: ...
    @property
    def protocol(self) -> str: ...
    @property
    def base_url(self) -> str: ...
    @property
    def format(self) -> str: ...
    @property
    def storage_mode(self) -> str: ...
    @property
    def resolved_storage_mode(self) -> str: ...
    @property
    def filesystem_kind(self) -> str: ...
    @property
    def storage_medium(self) -> str: ...
    @property
    def file_locking(self) -> str: ...
    def group_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> tuple[list[tuple[str, int, bool]], list[Any], dict[str, Any], list[str]]: ...
    def walk_groups_metadata(
        self,
        group_path: str | None = None,
        schema_version: int = 1,
    ) -> list[tuple[str, list[tuple[str, int, bool]], list[Any], dict[str, Any], list[str]]]: ...
    def variable_filters(self, name: str, group_path: str | None = None) -> list[dict[str, Any]]: ...
    def read_variable(
        self,
        name: str,
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_slice(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_outer(
        self,
        name: str,
        axes: list[tuple[Any, ...]],
        group_path: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        enum_mode: str = "object",
    ) -> Any: ...
    def read_variables(
        self,
        requests: list[tuple[str, list[tuple[bool, int, int, int]] | None]],
    ) -> list[Any]: ...

# --- extract (#325) ---
def extract_points_file(
    path: str,
    variable: str,
    y: bytes,
    x: bytes,
    *,
    config: Mapping[str, Any] | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def extract_trajectory_file(
    path: str,
    variable: str,
    t: bytes,
    y: bytes,
    x: bytes,
    *,
    config: Mapping[str, Any] | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def extract_mask_file(
    path: str,
    variable: str,
    mask: bytes,
    *,
    config: Mapping[str, Any] | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...

# --- end extract (#325) ---

# --- optimize (#327) ---
def optimize_netcdf_file(
    path: str,
    *,
    output: str | None = None,
    config: Mapping[str, Any] | None = None,
    security: SecurityOption = None,
) -> dict[str, Any]: ...
def optimize_defaults() -> dict[str, Any]: ...
