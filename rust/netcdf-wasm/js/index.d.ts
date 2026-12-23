export interface WasmSecurityConfig {
  max_groups?: number;
  max_group_depth?: number;
  max_visited_objects?: number;
  max_attrs_per_object?: number;
  max_string_bytes?: number;
  max_vlen_elements?: number;
  max_external_link_depth?: number;
  max_external_file_opens?: number;
  max_filter_expansion_ratio?: number;
  max_total_alloc_bytes?: number;
  max_chunk_bytes?: number;
}

export interface WasmRangeConfig {
  max_range_bytes?: number;
  max_total_fetch_bytes?: number;
  speculative_prefetch_bytes?: number;
  block_size?: number;
  max_cached_blocks?: number;
  max_read_bytes?: number;
  max_chunk_bytes?: number;
  max_object_header_bytes?: number;
  security?: WasmSecurityConfig;
}

export interface RangeBudgetStats {
  range_requests: number;
  bytes_fetched: number;
  prefetched_bytes: number;
  cache_hits: number;
  cache_misses: number;
  max_single_range_bytes: number;
  remaining_fetch_budget_bytes: number;
}

export interface WasmDimension {
  name: string;
  size: number;
  is_unlimited: boolean;
}

export type WasmAttrValue =
  | { kind: "text"; data: string }
  | { kind: "string_array"; data: string[] }
  | { kind: "int_array"; data: number[] }
  | { kind: "uint_array"; data: number[] }
  | { kind: "float_array"; data: (number | null)[] }
  | { kind: "user_defined"; data: { dtype: string; count: number } };

export interface WasmAttribute {
  name: string;
  value: WasmAttrValue;
}

export interface WasmVariable {
  path: string;
  name: string;
  dimensions: string[];
  shape: number[];
  dtype: string;
  chunk_shape: number[] | null;
  is_record_var: boolean;
  attributes: WasmAttribute[];
}

export interface WasmGroup {
  path: string;
  name: string;
  dimensions: WasmDimension[];
  attributes: WasmAttribute[];
  variables: WasmVariable[];
  groups: WasmGroup[];
}

export interface DatasetSummary {
  format: "classic" | "cdf2" | "cdf5" | "netcdf4" | "netcdf4_classic";
  total_len: number;
  root: WasmGroup;
  variables: WasmVariable[];
  stats: RangeBudgetStats;
}

export type WasmSliceElement =
  | { kind: "index"; index: number }
  | { kind: "slice"; start?: number; end?: number | null; step?: number };

export interface ReadSliceOptions {
  cfDecode?: boolean;
  maskDefaultFill?: boolean;
}

export interface SliceResult {
  variable: string;
  dtype: string;
  shape: number[];
  len: number;
  data: Float64Array;
  stats: RangeBudgetStats;
}

export interface OpenRemoteOptions {
  wasmUrl?: string | URL;
  wasmExports?: WebAssembly.Exports;
  config?: WasmRangeConfig;
  fetch?: typeof fetch;
  fetchInit?: RequestInit;
}

export declare class RemoteNetcdfDataset {
  summary(): Promise<DatasetSummary>;
  readSlice(
    variable: string,
    slices?: WasmSliceElement[],
    options?: ReadSliceOptions,
  ): Promise<SliceResult>;
  stats(): RangeBudgetStats;
  close(): void;
}

export declare function loadNetcdfWasm(
  wasmSource: string | URL | Response | BufferSource,
): Promise<WebAssembly.Exports>;

export declare function openRemote(
  url: string,
  options?: OpenRemoteOptions,
): Promise<RemoteNetcdfDataset>;
