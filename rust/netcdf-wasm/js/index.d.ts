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
  stats: RangeBudgetStats;
}

export type WasmSliceElement =
  | { kind: "index"; index: number }
  | { kind: "slice"; start?: number; end?: number | null; step?: number };

export type TypedArray =
  | Float32Array
  | Float64Array
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | BigInt64Array
  | BigUint64Array;

export interface ReadSliceOptions {
  /**
   * Apply CF `_FillValue`/`missing_value` masking and `scale_factor`/`add_offset` unpacking.
   * When `true`, numeric variables are returned as `Float64Array` (while `NC_STRING` and `NC_CHAR`
   * remain `string[]` and `Uint8Array`).
   */
  cfDecode?: boolean;
  /** When `cfDecode` is `true`, also mask NetCDF implicit default fill values (default `true`). */
  maskDefaultFill?: boolean;
  /** Coerce numeric slices to `Float64Array` instead of preserving native TypedArrays (default `false`). */
  asFloat64?: boolean;
  /** Force raw native storage dtypes without CF decoding (cannot be combined with `cfDecode: true`). */
  raw?: boolean;
}

export interface SliceResult {
  variable: string;
  /** NetCDF schema dtype (`"f32"`, `"f64"`, `"i8"`, `"u8"`, `"i16"`, `"u16"`, `"i32"`, `"u32"`, `"i64"`, `"u64"`, `"char"`, `"string"`, ...). */
  dtype: string;
  /** Output element dtype of `data` (`"f64"` when `cfDecode` or `asFloat64` is enabled; `"u8"` for `char`; `"string"` for `NC_STRING`). */
  output_dtype: string;
  shape: number[];
  len: number;
  data: TypedArray | string[];
  stats: RangeBudgetStats;
}

export interface CdlExportOptions {
  /** Emit CDL header metadata only without a `data:` section (default `true`). */
  headerOnly?: boolean;
  /** Convenience inverse of `headerOnly` (`true` emits the `data:` section). */
  includeData?: boolean;
  /** Emit virtual special attributes (`_Format`, `_Storage`, `_ChunkSizes`, ...). */
  specialAttrs?: boolean;
  /** Restrict CDL output to the named variables (leaf name or group path). */
  variables?: string[];
  /** Significant-digit precision `[floatDigits, doubleDigits]`. */
  precision?: [number, number];
  /** Dataset name printed after `netcdf ` (default `"data"`). */
  datasetName?: string;
}

export interface ManifestFilter {
  id: number;
  name: string | null;
  client_data: number[];
}

export interface ManifestChunk {
  chunk_coords: number[];
  offsets: number[];
  offset: number;
  length: number;
  filter_mask: number;
}

export interface VariableChunkManifest {
  variable: string;
  dimensions: string[];
  dataset_shape: number[];
  chunk_grid_shape: number[];
  chunk_shape: number[];
  dtype: string;
  byte_order: "little" | "big" | null;
  element_size: number;
  fill_value: number[] | null;
  layout:
    | "chunked"
    | "contiguous"
    | "compact"
    | "external"
    | "virtual"
    | "classic_contiguous"
    | "classic_record";
  filters: ManifestFilter[];
  chunks: ManifestChunk[];
  inline_data: number[] | null;
  record_stride: number | null;
  stats?: RangeBudgetStats;
}

export interface ChunkManifestReport {
  format: DatasetSummary["format"];
  manifests: VariableChunkManifest[];
  stats: RangeBudgetStats;
}

export interface ChunkManifestOptions {
  variable?: string;
  virtualChunkBytes?: number;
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
  toCdl(options?: CdlExportOptions): Promise<string>;
  cdl(options?: CdlExportOptions): Promise<string>;
  chunkManifest(options?: ChunkManifestOptions): Promise<ChunkManifestReport>;
  chunkManifest(
    variable: string,
    options?: Omit<ChunkManifestOptions, "variable">,
  ): Promise<VariableChunkManifest>;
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
