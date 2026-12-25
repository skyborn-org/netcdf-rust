const STATUS_OK = 0;
const STATUS_NEED_RANGE = 1;

const DEFAULT_MAX_RANGE_BYTES = 4 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_FETCH_BYTES = 64 * 1024 * 1024;

const TYPED_ARRAY_CTORS = {
  f32: Float32Array,
  f64: Float64Array,
  i8: Int8Array,
  u8: Uint8Array,
  char: Uint8Array,
  i16: Int16Array,
  u16: Uint16Array,
  i32: Int32Array,
  u32: Uint32Array,
  i64: BigInt64Array,
  u64: BigUint64Array,
};

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8");

function resolveBudgets(config) {
  return {
    maxRangeBytes: config?.max_range_bytes ?? DEFAULT_MAX_RANGE_BYTES,
    maxTotalFetchBytes: config?.max_total_fetch_bytes ?? DEFAULT_MAX_TOTAL_FETCH_BYTES,
  };
}

function readGuestUtf8(memory, ptr, len) {
  if (!ptr || len === 0) {
    return "";
  }
  return textDecoder.decode(new Uint8Array(memory.buffer, ptr, len));
}

function readResultJson(exports, handle) {
  const json = readGuestUtf8(
    exports.memory,
    exports.netcdf_wasm_result_ptr(handle),
    exports.netcdf_wasm_result_len(handle),
  );
  return JSON.parse(json);
}

function readLastError(exports) {
  const ptr = exports.netcdf_wasm_last_error_ptr();
  const len = exports.netcdf_wasm_last_error_len();
  return readGuestUtf8(exports.memory, ptr, len) || "unknown netcdf-wasm error";
}

function withGuestUtf8(exports, text, fn) {
  const encoded = textEncoder.encode(text);
  const ptr = exports.netcdf_wasm_alloc(encoded.length);
  try {
    if (encoded.length > 0) {
      new Uint8Array(exports.memory.buffer, ptr, encoded.length).set(encoded);
    }
    return fn(ptr, encoded.length);
  } finally {
    exports.netcdf_wasm_dealloc(ptr, encoded.length);
  }
}

async function withGuestUtf8Async(exports, text, fn) {
  const encoded = textEncoder.encode(text);
  const ptr = exports.netcdf_wasm_alloc(encoded.length);
  try {
    if (encoded.length > 0) {
      new Uint8Array(exports.memory.buffer, ptr, encoded.length).set(encoded);
    }
    return await fn(ptr, encoded.length);
  } finally {
    exports.netcdf_wasm_dealloc(ptr, encoded.length);
  }
}

function writeGuestAndCall(exports, handle, bytes, abiFn) {
  const ptr = exports.netcdf_wasm_alloc(bytes.length);
  try {
    if (bytes.length > 0) {
      new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
    }
    const rc = abiFn(handle, ptr, bytes.length);
    if (rc !== STATUS_OK) {
      throw new Error(readLastError(exports));
    }
  } finally {
    exports.netcdf_wasm_dealloc(ptr, bytes.length);
  }
}

function feedGuestBytes(exports, handle, offset, bytes) {
  writeGuestAndCall(exports, handle, bytes, (h, ptr, len) =>
    exports.netcdf_wasm_feed_range(h, BigInt(offset), ptr, len),
  );
}

function seedGuestPrefix(exports, handle, bytes) {
  writeGuestAndCall(exports, handle, bytes, (h, ptr, len) =>
    exports.netcdf_wasm_seed_prefix(h, ptr, len),
  );
}

function parseContentRange(headerValue) {
  if (!headerValue) {
    return null;
  }
  const match = /^\s*bytes\s+(?:(\d+)-(\d+)|\*)\/(\d+|\*)\s*$/i.exec(headerValue);
  if (!match) {
    return null;
  }
  const start = match[1] !== undefined ? Number(match[1]) : null;
  const end = match[2] !== undefined ? Number(match[2]) : null;
  const total = match[3] === "*" ? null : Number(match[3]);
  if (
    (start !== null && (!Number.isSafeInteger(start) || start < 0)) ||
    (end !== null && (!Number.isSafeInteger(end) || end < 0)) ||
    (total !== null && (!Number.isSafeInteger(total) || total < 0))
  ) {
    return null;
  }
  if (start !== null && end !== null && start > end) {
    return null;
  }
  if (end !== null && total !== null && end >= total) {
    return null;
  }
  return { start, end, total };
}

function parseStrictContentLength(headerValue) {
  if (headerValue === null || headerValue === undefined) {
    return null;
  }
  const trimmed = headerValue.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null;
}

async function readBoundedResponseBytes(resp, maxBytes, context) {
  const clHeader = parseStrictContentLength(resp.headers.get("content-length"));
  if (clHeader !== null && clHeader > maxBytes) {
    throw new Error(`${context} Content-Length ${clHeader} exceeds budget cap ${maxBytes}`);
  }
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let total = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        if (value && value.byteLength > 0) {
          total += value.byteLength;
          if (total > maxBytes) {
            await reader.cancel().catch(() => {});
            throw new Error(`${context} response body exceeds budget cap ${maxBytes}`);
          }
          chunks.push(value);
        }
      }
    } finally {
      reader.releaseLock?.();
    }
    const out = new Uint8Array(total);
    let pos = 0;
    for (const c of chunks) {
      out.set(c, pos);
      pos += c.byteLength;
    }
    return out;
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  if (bytes.length > maxBytes) {
    throw new Error(`${context} response length ${bytes.length} exceeds budget cap ${maxBytes}`);
  }
  return bytes;
}

async function probeRemoteLength(url, fetchImpl, fetchInit, budgets) {
  const headResp = await fetchImpl(url, { ...fetchInit, method: "HEAD" });
  if (headResp.ok) {
    const parsed = parseStrictContentLength(headResp.headers.get("content-length"));
    if (parsed !== null) {
      return { totalLen: parsed, initialPrefix: null };
    }
  }

  const probeCap = Math.min(budgets.maxRangeBytes, budgets.maxTotalFetchBytes);
  const headers = new Headers(fetchInit?.headers);
  headers.set("Range", "bytes=0-0");
  const probeResp = await fetchImpl(url, { ...fetchInit, method: "GET", headers });
  if (probeResp.status === 206) {
    const cr = parseContentRange(probeResp.headers.get("content-range"));
    if (!cr || cr.start !== 0 || cr.end !== 0 || cr.total === null) {
      throw new Error(`HTTP 206 probe for '${url}' returned invalid Content-Range`);
    }
    const initialPrefix = await readBoundedResponseBytes(
      probeResp,
      probeCap,
      `HTTP 206 probe for '${url}'`,
    );
    if (initialPrefix.length !== 1) {
      throw new Error(
        `HTTP 206 probe for '${url}' returned ${initialPrefix.length} bytes, expected 1`,
      );
    }
    return { totalLen: cr.total, initialPrefix };
  }
  if (probeResp.status === 416) {
    const cr = parseContentRange(probeResp.headers.get("content-range"));
    if (cr && cr.start === null && cr.total === 0) {
      return { totalLen: 0, initialPrefix: null };
    }
  }
  if (probeResp.status === 200) {
    const full = await readBoundedResponseBytes(
      probeResp,
      probeCap,
      `HTTP 200 probe fallback for '${url}'`,
    );
    return { totalLen: full.length, initialPrefix: full };
  }
  throw new Error(`Failed to probe remote NetCDF length for '${url}': HTTP ${probeResp.status}`);
}

async function fetchExactRange(url, offset, len, fetchImpl, fetchInit, budgets) {
  if (len === 0) {
    return new Uint8Array(0);
  }
  const singleCap = Math.min(budgets.maxRangeBytes, budgets.maxTotalFetchBytes);
  if (len > singleCap) {
    throw new Error(`Requested HTTP Range length ${len} exceeds budget cap ${singleCap}`);
  }
  const endInclusive = offset + len - 1;
  const headers = new Headers(fetchInit?.headers);
  headers.set("Range", `bytes=${offset}-${endInclusive}`);
  const resp = await fetchImpl(url, { ...fetchInit, method: "GET", headers });

  if (resp.status === 206) {
    const cr = parseContentRange(resp.headers.get("content-range"));
    if (!cr || cr.start !== offset || cr.end !== endInclusive) {
      throw new Error(
        `HTTP 206 Content-Range mismatch for '${url}': expected bytes ${offset}-${endInclusive}`,
      );
    }
    const bytes = await readBoundedResponseBytes(
      resp,
      singleCap,
      `HTTP 206 Range bytes=${offset}-${endInclusive} for '${url}'`,
    );
    if (bytes.length !== len) {
      throw new Error(
        `HTTP Range bytes=${offset}-${endInclusive} returned ${bytes.length} bytes, expected ${len}`,
      );
    }
    return bytes;
  }

  if (resp.status === 200 && offset === 0) {
    const bytes = await readBoundedResponseBytes(
      resp,
      singleCap,
      `HTTP 200 Range bytes=${offset}-${endInclusive} for '${url}'`,
    );
    if (bytes.length < len) {
      throw new Error(
        `HTTP 200 response for '${url}' returned ${bytes.length} bytes, expected at least ${len}`,
      );
    }
    return bytes.length === len ? bytes : bytes.subarray(0, len);
  }

  throw new Error(
    `HTTP Range GET bytes=${offset}-${endInclusive} for '${url}' failed with HTTP ${resp.status}`,
  );
}

async function driveReplayLoop(exports, handle, url, fetchImpl, fetchInit, budgets, stepFn) {
  while (true) {
    const status = stepFn();
    if (status === STATUS_OK) {
      return;
    }
    if (status === STATUS_NEED_RANGE) {
      const offset = Number(exports.netcdf_wasm_pending_offset(handle));
      const len = exports.netcdf_wasm_pending_len(handle);
      const fetched = await fetchExactRange(url, offset, len, fetchImpl, fetchInit, budgets);
      feedGuestBytes(exports, handle, offset, fetched);
      continue;
    }
    throw new Error(readLastError(exports));
  }
}

/**
 * Remote NetCDF-3/Classic and NetCDF-4/HDF5 inspection handle backed by WASM + HTTP Range.
 */
export class RemoteNetcdfDataset {
  #exports;
  #handle;
  #url;
  #fetchImpl;
  #fetchInit;
  #budgets;
  #closed = false;

  constructor(exports, handle, url, fetchImpl, fetchInit, budgets) {
    this.#exports = exports;
    this.#handle = handle;
    this.#url = url;
    this.#fetchImpl = fetchImpl;
    this.#fetchInit = fetchInit;
    this.#budgets = budgets;
  }

  #assertOpen() {
    if (this.#closed) {
      throw new Error("RemoteNetcdfDataset has already been closed");
    }
  }

  /** Return parsed dataset metadata without reading variable payload arrays. */
  async summary() {
    this.#assertOpen();
    const rc = this.#exports.netcdf_wasm_summary_json(this.#handle);
    if (rc !== STATUS_OK) {
      throw new Error(readLastError(this.#exports));
    }
    return readResultJson(this.#exports, this.#handle);
  }

  /**
   * Read a variable hyperslab preserving native TypedArrays (`Float32Array`, `Int16Array`,
   * `BigInt64Array`, `Uint8Array` for `char`, etc.) or `string[]` for `NC_STRING`.
   * Pass `{ cfDecode: true }` for masked/unpacked `Float64Array` or `{ asFloat64: true }`
   * to coerce numeric arrays to `Float64Array`.
   */
  async readSlice(variable, slices = [], options = {}) {
    this.#assertOpen();
    if (options.raw === true && options.cfDecode === true) {
      throw new Error("ReadSliceOptions: 'raw' and 'cfDecode' cannot both be true");
    }
    const cfDecode = options.raw ? false : Boolean(options.cfDecode);
    const payload = JSON.stringify({
      variable,
      slices,
      cf_decode: cfDecode,
      mask_default_fill: options.maskDefaultFill ?? true,
      as_float64: Boolean(options.asFloat64),
      raw: Boolean(options.raw),
    });
    return withGuestUtf8Async(this.#exports, payload, async (reqPtr, reqLen) => {
      await driveReplayLoop(
        this.#exports,
        this.#handle,
        this.#url,
        this.#fetchImpl,
        this.#fetchInit,
        this.#budgets,
        () => this.#exports.netcdf_wasm_step_read_slice(this.#handle, reqPtr, reqLen),
      );
      const { strings, ...meta } = readResultJson(this.#exports, this.#handle);
      const outputDtype = meta.output_dtype ?? meta.dtype;
      let data;
      if (outputDtype === "string") {
        data = Array.isArray(strings) ? strings : [];
      } else {
        const Ctor = TYPED_ARRAY_CTORS[outputDtype] ?? Float64Array;
        const binPtr = this.#exports.netcdf_wasm_binary_ptr(this.#handle);
        const binLen = this.#exports.netcdf_wasm_binary_len(this.#handle);
        const elemCount = binLen / Ctor.BYTES_PER_ELEMENT;
        data =
          binLen === 0 || !binPtr
            ? new Ctor(0)
            : new Ctor(this.#exports.memory.buffer, binPtr, elemCount).slice();
      }
      return { ...meta, data };
    });
  }

  /**
   * Export dataset metadata (or data when `headerOnly: false` / `includeData: true`) as CDL text.
   */
  async toCdl(options = {}) {
    this.#assertOpen();
    const headerOnly =
      options.includeData !== undefined
        ? !options.includeData
        : (options.headerOnly ?? true);
    const payload = JSON.stringify({
      header_only: headerOnly,
      special_attrs: Boolean(options.specialAttrs),
      variables: options.variables ?? null,
      precision: options.precision ?? null,
      dataset_name: options.datasetName ?? null,
    });
    return withGuestUtf8Async(this.#exports, payload, async (optsPtr, optsLen) => {
      await driveReplayLoop(
        this.#exports,
        this.#handle,
        this.#url,
        this.#fetchImpl,
        this.#fetchInit,
        this.#budgets,
        () => this.#exports.netcdf_wasm_step_to_cdl(this.#handle, optsPtr, optsLen),
      );
      return readGuestUtf8(
        this.#exports.memory,
        this.#exports.netcdf_wasm_result_ptr(this.#handle),
        this.#exports.netcdf_wasm_result_len(this.#handle),
      );
    });
  }

  /** Alias for `toCdl(options)`. */
  async cdl(options = {}) {
    return this.toCdl(options);
  }

  /**
   * Export metadata-only chunk / byte-range manifest(s) without reading data payloads.
   * When `variable` is provided, returns that variable's manifest (with `stats`);
   * otherwise returns the full dataset manifest report across all variables.
   */
  async chunkManifest(variable = undefined, options = {}) {
    this.#assertOpen();
    let varName = variable;
    let opts = options;
    if (variable !== null && typeof variable === "object") {
      opts = variable;
      varName = opts.variable ?? undefined;
    }
    const payload = JSON.stringify({
      variable: varName ?? null,
      virtual_chunk_bytes: opts.virtualChunkBytes ?? null,
    });
    return withGuestUtf8Async(this.#exports, payload, async (reqPtr, reqLen) => {
      await driveReplayLoop(
        this.#exports,
        this.#handle,
        this.#url,
        this.#fetchImpl,
        this.#fetchInit,
        this.#budgets,
        () => this.#exports.netcdf_wasm_step_chunk_manifest(this.#handle, reqPtr, reqLen),
      );
      const report = readResultJson(this.#exports, this.#handle);
      if (varName !== undefined && varName !== null) {
        if (!Array.isArray(report.manifests) || report.manifests.length === 0) {
          throw new Error(`Chunk manifest missing for variable '${varName}'`);
        }
        return { ...report.manifests[0], stats: report.stats };
      }
      return report;
    });
  }

  /** Return cumulative HTTP Range fetch and cache telemetry. */
  stats() {
    this.#assertOpen();
    const rc = this.#exports.netcdf_wasm_stats_json(this.#handle);
    if (rc !== STATUS_OK) {
      throw new Error(readLastError(this.#exports));
    }
    return readResultJson(this.#exports, this.#handle);
  }

  /** Release WASM-side session state and cached range buffers. */
  close() {
    if (!this.#closed) {
      this.#exports.netcdf_wasm_session_free(this.#handle);
      this.#closed = true;
    }
  }
}

/**
 * Instantiate the `netcdf_wasm` WebAssembly module from URL, Response, or BufferSource.
 */
export async function loadNetcdfWasm(wasmSource) {
  let instance;
  if (typeof wasmSource === "string" || wasmSource instanceof URL) {
    const resp = await fetch(wasmSource);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM module '${wasmSource}': HTTP ${resp.status}`);
    }
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(resp.clone(), {}));
      } catch {
        const bytes = await resp.arrayBuffer();
        ({ instance } = await WebAssembly.instantiate(bytes, {}));
      }
    } else {
      const bytes = await resp.arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(bytes, {}));
    }
  } else if (wasmSource instanceof Response) {
    const bytes = await wasmSource.arrayBuffer();
    ({ instance } = await WebAssembly.instantiate(bytes, {}));
  } else {
    ({ instance } = await WebAssembly.instantiate(wasmSource, {}));
  }
  return instance.exports;
}

/**
 * Open a remote NetCDF-3/Classic or NetCDF-4/HDF5 file in a browser over HTTP Range requests.
 */
export async function openRemote(url, options = {}) {
  const exports =
    options.wasmExports ?? (await loadNetcdfWasm(options.wasmUrl ?? "./netcdf_wasm.wasm"));
  const fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  const fetchInit = options.fetchInit ?? {};
  const budgets = resolveBudgets(options.config);
  const { totalLen, initialPrefix } = await probeRemoteLength(url, fetchImpl, fetchInit, budgets);
  const configJson = options.config ? JSON.stringify(options.config) : "";

  const handle = withGuestUtf8(exports, configJson, (cfgPtr, cfgLen) =>
    exports.netcdf_wasm_session_new(BigInt(totalLen), cfgPtr, cfgLen),
  );
  if (!handle) {
    throw new Error(readLastError(exports));
  }

  try {
    if (initialPrefix && initialPrefix.length > 0) {
      seedGuestPrefix(exports, handle, initialPrefix);
    }
    await driveReplayLoop(exports, handle, url, fetchImpl, fetchInit, budgets, () =>
      exports.netcdf_wasm_step_open(handle),
    );
    return new RemoteNetcdfDataset(exports, handle, url, fetchImpl, fetchInit, budgets);
  } catch (err) {
    exports.netcdf_wasm_session_free(handle);
    throw err;
  }
}
