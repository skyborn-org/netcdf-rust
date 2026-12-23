const STATUS_OK = 0;
const STATUS_NEED_RANGE = 1;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8");

function readGuestBytes(memory, ptr, len) {
  if (!ptr || len === 0) {
    return new Uint8Array(0);
  }
  return new Uint8Array(memory.buffer, ptr, len).slice();
}

function readGuestUtf8(memory, ptr, len) {
  if (!ptr || len === 0) {
    return "";
  }
  return textDecoder.decode(new Uint8Array(memory.buffer, ptr, len));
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

function feedGuestBytes(exports, handle, offset, bytes) {
  const ptr = exports.netcdf_wasm_alloc(bytes.length);
  try {
    if (bytes.length > 0) {
      new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
    }
    const rc = exports.netcdf_wasm_feed_range(handle, BigInt(offset), ptr, bytes.length);
    if (rc !== STATUS_OK) {
      throw new Error(readLastError(exports));
    }
  } finally {
    exports.netcdf_wasm_dealloc(ptr, bytes.length);
  }
}

function parseContentRangeTotal(headerValue) {
  if (!headerValue) {
    return null;
  }
  const slash = headerValue.lastIndexOf("/");
  if (slash === -1) {
    return null;
  }
  const totalPart = headerValue.slice(slash + 1).trim();
  if (totalPart === "*") {
    return null;
  }
  const total = Number(totalPart);
  return Number.isSafeInteger(total) && total >= 0 ? total : null;
}

async function probeRemoteLength(url, fetchImpl, fetchInit) {
  const headResp = await fetchImpl(url, { ...fetchInit, method: "HEAD" });
  if (headResp.ok) {
    const lenHeader = headResp.headers.get("content-length");
    if (lenHeader !== null) {
      const parsed = Number(lenHeader.trim());
      if (Number.isSafeInteger(parsed) && parsed >= 0) {
        return { totalLen: parsed, initialPrefix: null };
      }
    }
  }

  const headers = new Headers(fetchInit?.headers);
  headers.set("Range", "bytes=0-0");
  const probeResp = await fetchImpl(url, { ...fetchInit, method: "GET", headers });
  if (probeResp.status === 206) {
    const totalLen = parseContentRangeTotal(probeResp.headers.get("content-range"));
    if (totalLen === null) {
      throw new Error(`HTTP 206 probe for '${url}' omitted Content-Range total length`);
    }
    const initialPrefix = new Uint8Array(await probeResp.arrayBuffer());
    return { totalLen, initialPrefix };
  }
  if (probeResp.status === 200) {
    const full = new Uint8Array(await probeResp.arrayBuffer());
    return { totalLen: full.length, initialPrefix: full };
  }
  throw new Error(`Failed to probe remote NetCDF length for '${url}': HTTP ${probeResp.status}`);
}

async function fetchExactRange(url, offset, len, fetchImpl, fetchInit) {
  if (len === 0) {
    return new Uint8Array(0);
  }
  const endInclusive = offset + len - 1;
  const headers = new Headers(fetchInit?.headers);
  headers.set("Range", `bytes=${offset}-${endInclusive}`);
  const resp = await fetchImpl(url, { ...fetchInit, method: "GET", headers });
  if (resp.status !== 206 && !(offset === 0 && resp.status === 200)) {
    throw new Error(
      `HTTP Range GET bytes=${offset}-${endInclusive} for '${url}' failed with HTTP ${resp.status}`,
    );
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  if (bytes.length !== len) {
    if (resp.status === 200 && offset === 0 && bytes.length > len) {
      return bytes.subarray(0, len);
    }
    throw new Error(
      `HTTP Range bytes=${offset}-${endInclusive} returned ${bytes.length} bytes, expected ${len}`,
    );
  }
  return bytes;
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
  #closed = false;

  constructor(exports, handle, url, fetchImpl, fetchInit) {
    this.#exports = exports;
    this.#handle = handle;
    this.#url = url;
    this.#fetchImpl = fetchImpl;
    this.#fetchInit = fetchInit;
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
    const json = readGuestUtf8(
      this.#exports.memory,
      this.#exports.netcdf_wasm_result_ptr(this.#handle),
      this.#exports.netcdf_wasm_result_len(this.#handle),
    );
    return JSON.parse(json);
  }

  /** Read a variable hyperslab as a Float64Array with shape and HTTP Range telemetry. */
  async readSlice(variable, slices = [], options = {}) {
    this.#assertOpen();
    const payload = JSON.stringify({
      variable,
      slices,
      cf_decode: Boolean(options.cfDecode),
      mask_default_fill: options.maskDefaultFill ?? true,
    });
    return withGuestUtf8(this.#exports, payload, async (reqPtr, reqLen) => {
      while (true) {
        const status = this.#exports.netcdf_wasm_step_read_slice(this.#handle, reqPtr, reqLen);
        if (status === STATUS_OK) {
          const metaJson = readGuestUtf8(
            this.#exports.memory,
            this.#exports.netcdf_wasm_result_ptr(this.#handle),
            this.#exports.netcdf_wasm_result_len(this.#handle),
          );
          const meta = JSON.parse(metaJson);
          const raw = readGuestBytes(
            this.#exports.memory,
            this.#exports.netcdf_wasm_binary_ptr(this.#handle),
            this.#exports.netcdf_wasm_binary_len(this.#handle),
          );
          const data = new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8);
          return { ...meta, data };
        }
        if (status === STATUS_NEED_RANGE) {
          const offset = Number(this.#exports.netcdf_wasm_pending_offset(this.#handle));
          const len = this.#exports.netcdf_wasm_pending_len(this.#handle);
          const fetched = await fetchExactRange(
            this.#url,
            offset,
            len,
            this.#fetchImpl,
            this.#fetchInit,
          );
          feedGuestBytes(this.#exports, this.#handle, offset, fetched);
          continue;
        }
        throw new Error(readLastError(this.#exports));
      }
    });
  }

  /** Return cumulative HTTP Range fetch and cache telemetry. */
  stats() {
    this.#assertOpen();
    const rc = this.#exports.netcdf_wasm_stats_json(this.#handle);
    if (rc !== STATUS_OK) {
      throw new Error(readLastError(this.#exports));
    }
    const json = readGuestUtf8(
      this.#exports.memory,
      this.#exports.netcdf_wasm_result_ptr(this.#handle),
      this.#exports.netcdf_wasm_result_len(this.#handle),
    );
    return JSON.parse(json);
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
  const exports = options.wasmExports ?? (await loadNetcdfWasm(options.wasmUrl ?? "./netcdf_wasm.wasm"));
  const fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  const fetchInit = options.fetchInit ?? {};
  const { totalLen, initialPrefix } = await probeRemoteLength(url, fetchImpl, fetchInit);
  const configJson = options.config ? JSON.stringify(options.config) : "";

  const handle = withGuestUtf8(exports, configJson, (cfgPtr, cfgLen) =>
    exports.netcdf_wasm_session_new(BigInt(totalLen), cfgPtr, cfgLen),
  );
  if (!handle) {
    throw new Error(readLastError(exports));
  }

  try {
    if (initialPrefix && initialPrefix.length > 0) {
      feedGuestBytes(exports, handle, 0, initialPrefix);
    }
    while (true) {
      const status = exports.netcdf_wasm_step_open(handle);
      if (status === STATUS_OK) {
        return new RemoteNetcdfDataset(exports, handle, url, fetchImpl, fetchInit);
      }
      if (status === STATUS_NEED_RANGE) {
        const offset = Number(exports.netcdf_wasm_pending_offset(handle));
        const len = exports.netcdf_wasm_pending_len(handle);
        const fetched = await fetchExactRange(url, offset, len, fetchImpl, fetchInit);
        feedGuestBytes(exports, handle, offset, fetched);
        continue;
      }
      throw new Error(readLastError(exports));
    }
  } catch (err) {
    exports.netcdf_wasm_session_free(handle);
    throw err;
  }
}
