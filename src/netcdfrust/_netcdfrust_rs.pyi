from typing import Any

__version__: str

class NcFileHandle:
    @staticmethod
    def open(
        path: str,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> NcFileHandle: ...
    @staticmethod
    def from_bytes(
        data: bytes,
        chunk_cache_bytes: int = 67108864,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> NcFileHandle: ...
    @property
    def format(self) -> str: ...
    def group_metadata(
        self,
        group_path: str | None = None,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[tuple[str, list[str], list[int], str, dict[str, Any]]],
        dict[str, Any],
        list[str],
    ]: ...
    def read_variable(
        self,
        name: str,
        group_path: str | None = None,
    ) -> Any: ...
    def read_slice(
        self,
        name: str,
        selections: list[tuple[bool, int, int, int]],
        group_path: str | None = None,
    ) -> Any: ...
