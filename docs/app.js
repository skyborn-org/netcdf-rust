/* ==========================================================================
   netcdf-rust Docs — Theme Switcher, Bilingual EN/中文, Benchmark Explorer,
   6-Tab Code Switcher & Interactive Right-Hand Vertical Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [];

  function collectSections() {
    SECTIONS = [];
    var els = document.querySelectorAll('main section[id][data-anchor-label]');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      SECTIONS.push({
        id: el.id,
        en: el.getAttribute('data-anchor-label') || el.id.toUpperCase(),
        zh: el.getAttribute('data-anchor-label-zh') || el.getAttribute('data-anchor-label') || el.id.toUpperCase()
      });
    }
  }

  var BENCH_MODES = {
    mf4d: [
      { name: 'N = 2 · [240, 32, 192, 288] (1,620 MiB)', val: '21.75×', pct: 100, sub: '10.46 s vs 227.57 s · max_abs = 0.0 · nan_mm = 0' },
      { name: 'N = 1 · [120, 32, 192, 288] (810 MiB)', val: '12.86×', pct: 68, sub: '9.52 s vs 122.40 s · max_abs = 0.0 · nan_mm = 0' },
      { name: 'N = 8 · [960, 32, 192, 288] (6,480 MiB)', val: '11.70×', pct: 64, sub: '21.10 s vs 246.98 s · RSS −296.2 MiB · max_abs = 0.0' },
      { name: 'N = 4 · [480, 32, 192, 288] (3,240 MiB)', val: '7.01×', pct: 46, sub: '13.28 s vs 93.09 s · max_abs = 0.0 · nan_mm = 0' }
    ],
    micro: [
      { name: 'cold_metadata_open', val: '99.0×', pct: 100, sub: '2.515 ms vs 249.102 ms (median latency, 5 runs)' },
      { name: 'compressed_4d_slice', val: '42.5×', pct: 74, sub: '6.239 ms vs 264.969 ms (deflate=3, shuffle=True)' },
      { name: 'concurrent_reads (workers=4)', val: '10.7×', pct: 48, sub: '42.361 ms vs 455.031 ms (lock-free Rayon decode)' },
      { name: 'open_mfdataset (mf_count=8)', val: '2.8×', pct: 30, sub: '112.939 ms vs 311.977 ms (synthetic small fixture)' }
    ]
  };

  var CODE_SNIPPETS = {
    quickstart: {
      code: [
        'import netcdfx as ncr  # concise alias for import netcdfrust as ncr',
        '',
        '# Zero eager NumPy/xarray import on module load (~44.9 ms)',
        'diag = ncr.doctor()',
        '',
        '# Zero-copy Arrow C Stream, streaming Parquet & DuckDB SQL views',
        'stream = ncr.to_arrow_stream("sample.nc", variables=["t2m"], max_mem_bytes=256 * 1024 * 1024)',
        'report = ncr.to_parquet("sample.nc", "sample.parquet", compression="zstd")',
        'df = ncr.to_polars("stations.nc", mode="dsg")',
        '',
        '# Zero-copy CPU DLPack v1.0 tensor export',
        'with ncr.open("sample.nc") as ds:',
        '    tensor = ncr.read_tensor(ds, "t2m", order="C", read_only=True)',
        '    capsule = ncr.to_dlpack_capsule(tensor)'
      ].join('\n'),
      footEn: 'Concise import netcdfx alias with zero eager NumPy/xarray import, Arrow C Stream, Parquet/Polars bridges, and DLPack v1.0 export.',
      footZh: '支持简洁别名 import netcdfx，导入零 NumPy/xarray 依赖（~44.9 ms），内置 Arrow C Stream、流式 Parquet、Polars 与 DLPack v1.0 零拷贝导出。'
    },
    xarray: {
      code: [
        'import netcdfrust as ncr',
        'import xarray as xr',
        '',
        '# Drop-in xarray backend (registered for "netcdf-rust", "netcdfrust", "netcdfx")',
        'with xr.open_dataset("sample.nc", engine="netcdf-rust") as ds:',
        '    t2m = ds["t2m"].isel(time=slice(0, 12)).load()',
        '',
        '# Parallel multi-file open with dynamic StorageMedium protection',
        'mf = ncr.open_mfdataset("runs/model_*.nc", combine="by_coords", parallel=True, chunks="auto")',
        '',
        '# Hierarchical multi-file DataTree with optional coalesced Dask HLG fusion',
        'tree = ncr.open_mfdatatree("runs/swath_*.nc", group_policy="strict", dask_fusion=True)',
        '',
        '# Scoped resource governance via contextvars + SQLite catalog',
        'with ncr.resource_budget(max_mem="2GiB", num_threads=4, auto_stream="auto"):',
        '    with ncr.NetcdfCatalog("catalog.sqlite") as cat:',
        '        cat.build("runs/")'
      ].join('\n'),
      footEn: 'Drop-in engine="netcdf-rust" backend, lock-free open_mfdataset, DataTree with Dask HLG fusion, and scoped resource_budget().',
      footZh: '原生注册 engine="netcdf-rust"（兼容 netcdfrust / netcdfx），支持无锁并行 open_mfdataset、DataTree Dask HLG 融合与 resource_budget() 资源治理。'
    },
    compat: {
      code: [
        'import numpy as np',
        'import netcdfrust as ncr',
        '',
        'with ncr.Dataset("sim.nc", "w", format="NETCDF4") as nc:',
        '    nc.set_fill_off()',
        '    nc.createDimension("time", None)',
        '    nc.createDimension("lat", 180)',
        '    nc.createDimension("lon", 360)',
        '',
        '    # User-defined types: Enum, Compound, and VLen',
        '    qc_enum = nc.createEnumType(np.uint8, "qc_flag", {"GOOD": 0, "SUSPECT": 1, "BAD": 2})',
        '    v_qc = nc.createVariable("qc", qc_enum, ("lat", "lon"))',
        '',
        '    # Pure-Rust BitRound quantization pre-filter',
        '    v_t = nc.createVariable("temp", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, shuffle=True, significant_digits=12, quantize_mode="bitround")',
        '    v_t[0, :, :] = np.ones((180, 360), dtype=np.float32) * 288.15',
        '    v_qc[:, :] = np.zeros((180, 360), dtype=np.uint8)',
        '',
        'with ncr.MFDataset("runs/sim_*.nc") as mf:',
        '    subset = mf["temp"][0:4, ::2, ::2]'
      ].join('\n'),
      footEn: 'Drop-in netCDF4.Dataset / Group / MFDataset compatibility including Enum, Compound, VLen user-defined types and CF-1.12 lossy quantization.',
      footZh: '兼容 netCDF4 的 Dataset / Group / MFDataset API，完整支持 Enum、Compound、VLen 自定义类型与 CF-1.12 无C依赖量化预处理。'
    },
    streaming: {
      code: [
        'import netcdfrust as ncr',
        '',
        '# Streaming cloud-optimized write (1 MiB paged allocation) with Zstd & ZFP codecs',
        'ncr.to_netcdf(',
        '    ds,',
        '    "sample_paged.nc",',
        '    format="NETCDF4",',
        '    cloud_optimized=True,',
        '    file_space_page_size=1024 * 1024,',
        '    encoding={',
        '        "t2m": {"compression": "zstd", "complevel": 3, "chunksizes": (16, 64, 64)},',
        '        "u10": {"compression": "zfp", "zfp_mode": "accuracy", "zfp_tolerance": 1e-3, "chunksizes": (16, 64, 64)},',
        '    },',
        ')',
        '',
        '# In-memory CDF-5 bytes or hierarchical DataTree serialization',
        'raw_bytes = ncr.to_bytes(ds, format="NETCDF3_64BIT_DATA")',
        'ncr.to_netcdf(tree, "nested_datatree.nc", format="NETCDF4")'
      ].join('\n'),
      footEn: 'Unified streaming writer across CDF-1/2/5, NETCDF4, DataTree, 16 pure-Rust filters (Zstd, LZF, FCIDECOMP, FILTER_ZFP 32013, FILTER_SZ3 32024), SWMR, and Onion VFD.',
      footZh: '统一流式写入支持 CDF-1/2/5、NETCDF4、DataTree 与 16 种纯 Rust 编解码器（含 Zstd、LZF、FCIDECOMP、FILTER_ZFP 32013、FILTER_SZ3 32024），并支持 SWMR 与 Onion VFD。'
    },
    remote: {
      code: [
        'import netcdfrust as ncr',
        'import xarray as xr',
        '',
        '# Harden untrusted NetCDF/HDF5 files against zip-bombs and link DAG blow-up',
        'limits = ncr.SecurityLimits.untrusted().replace(',
        '    max_chunk_bytes=8 * 1024 * 1024,',
        '    max_filter_expansion_ratio=32,',
        ')',
        'with xr.open_dataset("untrusted.nc", engine="netcdf-rust", security=limits) as ds:',
        '    ...',
        '',
        '# Direct range reads over HTTP(S) / S3 / GS / Azure + VirtualiZarr v2 / Kerchunk',
        'cfg = ncr.RemoteRangeConfig(block_size=1024 * 1024, max_concurrency=8, max_retries=3)',
        'handle = ncr.open_remote("https://example.org/sample.nc", config=cfg)',
        'kerchunk_refs = ncr.to_kerchunk_refs("day1.nc", url="https://example.org/day1.nc")',
        'manifest_store = ncr.NetcdfRustVirtualiZarrParser(variables=["t2m"])("day1.nc")'
      ].join('\n'),
      footEn: 'SecurityLimits.untrusted() prevents oversized allocations before buffer allocation; pure-Rust range reads power VirtualiZarr v2, Kerchunk, and Icechunk.',
      footZh: 'SecurityLimits.untrusted() 在分配缓冲区前阻断畸形/炸弹输入；纯 Rust 范围读取驱动 VirtualiZarr v2、Kerchunk 与 Icechunk 零载荷索引。'
    },
    cli: {
      code: [
        '# All 25 commands work identically with `netcdf-rust` or `netcdfx`',
        'netcdfx info sample.nc --values',
        'netcdfx stats sample.nc -v t2m --json',
        'netcdfx dump sample.nc -s -h',
        'netcdfx gen model.cdl -k netCDF-4 -o model.nc',
        'netcdfx diff left.nc right.nc --atol 1e-6 --stats',
        'netcdfx cf-check sample.nc --cf-version 1.12 --format sarif',
        'netcdfx validate sample.nc --archival --strict --check-coord-monotonic',
        'netcdfx copy in.nc -o out.nc -k nc4 -d 4 -s --fletcher32',
        'netcdfx repack in.nc -o packed.nc -k nc4 -c 16,64,64 -d 4 -s --jobs 4',
        'netcdfx optimize in.nc --apply -o optimized.nc',
        'netcdfx cat day1.nc day2.nc -o merged.nc --dim time --append-history',
        'netcdfx subset sample.nc -o sub.nc -v t2m -d time,0,24,1',
        'netcdfx extract sample.nc --points stations.csv -v t2m -o stations.parquet',
        'netcdfx ensemble-mean runs/model_*.nc -o clim.nc',
        'netcdfx ensemble-diff exp.nc ctrl.nc -o anom.nc',
        'netcdfx convert classic.nc -o modern.nc -k nc4 -d 4 -s',
        'netcdfx rechunk in.nc -o out.nc -c 1,128,128 --max-mem 1073741824 -d 4 -s',
        'netcdfx scan suspect.nc --untrusted --json',
        'netcdfx recover damaged.nc -o salvaged.nc --report damage.json',
        'netcdfx trace sample.nc -v t2m --chrome-trace io.jsonl',
        'netcdfx watch sim_swmr.nc --interval 1.0',
        'netcdfx export-parquet sample.nc -o sample.parquet --compression zstd',
        'netcdfx catalog build catalog.sqlite runs/',
        'netcdfx capabilities --json && netcdfx doctor --json'
      ].join('\n'),
      footEn: '25 pure-Rust CLI subcommands replacing ncdump/ncgen/nccopy/nco without C binary installs.',
      footZh: '内置 25 条纯 Rust CLI 子命令（支持 netcdf-rust 与 netcdfx 双入口），零 C 依赖替代 ncdump / ncgen / nccopy / nco。'
    }
  };

  var I18N = {
    en: {
      'nav.hero': 'NETCDF-RUST',
      'nav.highlights': 'HIGHLIGHTS',
      'nav.arch': 'ARCHITECTURE',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.ref': 'API & INSTALL',
      'nav.docs': 'DOCS',
      'nav.atlas': 'ATLAS',
      'nav.more': 'MORE',
      'eye.hero': '01 / NETCDF-RUST',
      'eye.heroMeta': 'PURE RUST · ZERO LIBNETCDF / LIBHDF5 · V0.4.0',
      'hero.title': 'NetCDF-3/4, <span class="accent">decoded &amp; streamed</span> in pure Rust.',
      'hero.sub': 'Zero-C-dependency NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) reader, writer, CLI, and xarray backend for Python—delivering lock-free Rayon chunk decoding, 16 built-in codecs, dynamic StorageMedium probing, and 175/175 bit-exact C-oracle parity.',
      'hero.ctaInstall': 'PIP INSTALL NETCDF-RUST',
      'hero.ctaDocs': 'DOCUMENTATION →',
      'hero.ctaAtlas': 'ARCHITECTURE ATLAS ↗',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'pill.license': 'Apache-2.0',
      'pill.wheel': '~5.84 MiB Wheel',
      'pill.cdeps': 'Zero C Deps',
      'pill.py': 'Python 3.10–3.15 · 3.14t',
      'promo.label': 'OVERVIEW FILM · 1080P60 ARCHITECTURE WALKTHROUGH',
      'promo.meta': '1080P · 60 FPS · 00:26 · SOUNDTRACK',
      'promo.cap': '16 pure-Rust codecs (including FILTER_LZF 32000, FILTER_FCIDECOMP 32011, FILTER_ZFP 32013 &amp; FILTER_SZ3 32024), dynamic StorageMedium probing &amp; Linux io_uring prefetch, archival_nc4_classic + SWMR + Onion VFD + DataTree, SecurityLimits.untrusted(), cloud range reads, Arrow/Parquet/DuckDB/DLPack, and 25-command CLI.',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO C LIBS · 16 CODECS · 25 CLI COMMANDS',
      'hl.title': 'Engineered for <span class="accent">zero friction.</span>',
      'hl.lead': 'Eliminates external libnetcdf/libhdf5 builds, global HDF5 lock contention, and fragile C filter plugins.',
      'hl.c1Title': 'Zero C Runtime &amp; Lazy Imports',
      'hl.c1Desc': 'Self-contained ~5.84 MiB wheel with zero libnetcdf/libhdf5 linkage (verified by doctor()), PEP 561 stubs, Python 3.10–3.15 &amp; free-threaded 3.14t wheels, and 44.9 ms import without eager NumPy/xarray loads.',
      'hl.c2Title': '16 Built-In Pure-Rust Codecs',
      'hl.c2Desc': 'Bundles Deflate (zlib-rs), Shuffle, Fletcher32, Zstd, LZ4, Blosc1/2, Bitshuffle, BZip2, SZIP/CCSDS, N-Bit, ScaleOffset, plus pure-Rust FILTER_LZF (32000), FILTER_FCIDECOMP (32011), FILTER_ZFP (32013) &amp; FILTER_SZ3 (32024), float16/bfloat16, and CF-1.12 lossy quantization.',
      'hl.c3Title': 'Dynamic StorageMedium Probing',
      'hl.c3Desc': 'Probes Linux sysfs/dm, macOS IOKit, and Windows seek penalties: zero-overhead parallel fast path on SolidState (NVMe/SSD) vs decoupled sequential protection on Rotational (HDD/RAID) and TapeOrOffline/HSM media.',
      'hl.c4Title': 'Streaming, SWMR, Onion &amp; DataTree',
      'hl.c4Desc': 'Unified streaming to_netcdf (1 MiB cloud-optimized paged space), HDF5 v3 SWMR &amp; Onion VFD revision layers, open_datatree / open_mfdatatree with Dask HLG fusion, and SecurityLimits.untrusted().',
      'hl.c5Title': 'Cloud Range &amp; Virtual Lakehouse',
      'hl.c5Desc': 'Direct range reads over http/s3/gs/az with pluggable TLS and SigV4/GCS/Azure signing, VirtualiZarr v2 ManifestStore, Kerchunk refs, Icechunk commits, NCZarr, OPeNDAP, and .gz/.zst/.zip/.tar archives.',
      'hl.c6Title': 'Arrow, DuckDB, DLPack &amp; 25-CLI',
      'hl.c6Desc': 'Zero-copy Arrow C Stream, streaming Parquet/GeoParquet, Polars, DuckDB SQL views, DLPack v1.0 &amp; CUDA chunk-DMA staging, STAC/GeoParquet/Iceberg NetcdfCatalog, resource_budget(), and 25 pure-Rust netcdf-rust / netcdfx CLI commands.',
      'eye.arch': '03 / ARCHITECTURE',
      'eye.archMeta': '15 RUST CRATES · 9 DEEP-DIVE GUIDES',
      'arch.title': 'Zero-C <span class="accent">architecture.</span>',
      'arch.lead': '15 pure-Rust crates separating storage guards, resource planning, format codecs, file operations, browser WASM inspection, and GIL-releasing PyO3 bindings.',
      'guide.arch': '15-crate workspace layering, storage modes, lazy imports, and io-guard.',
      'guide.bench': 'Environment specs, median latencies, and reproducible bench_vs_c.py suite.',
      'guide.doctor': 'Zero-C ldd/otool probes, CPU/NUMA/cgroup telemetry, and runtime overrides.',
      'guide.fuzz': 'SecurityLimits.untrusted() caps and 8 cargo-fuzz stateful differential targets.',
      'guide.lossy': 'Pure-Rust FILTER_LZF (32000), FILTER_FCIDECOMP (32011), FILTER_ZFP (32013) &amp; FILTER_SZ3 (32024) modes and cd_values.',
      'guide.tls': 'Pluggable rustls TLS, keep-alive range pooling, and S3/GCS/Azure signing.',
      'guide.oracle': '175/175 C-oracle validation against libnetcdf/libhdf5 and cross-mode parity.',
      'guide.writerMatrix': 'Format-by-format CDF-1/2/5 and NetCDF-4 writer support, filters, and parity matrix.',
      'guide.crates': 'Full crate map across 13 workspace crates plus optional netcdf-c-abi &amp; netcdf-wasm.',
      'arch.atlasEyebrow': 'INTERACTIVE ARCHITECTURE &amp; FEATURE ATLAS',
      'arch.atlasTitle': 'Explore all 15 Rust crates, 16 built-in codecs, VFDs &amp; Python bridges',
      'arch.atlasDesc': 'Inspect crate dependencies, StorageMedium probing, SecurityLimits, and 25 CLI commands on an interactive zoomable blueprint canvas.',
      'arch.atlasBtn': 'OPEN ARCHITECTURE ATLAS ↗',
      'eye.benchmarks': '04 / BENCHMARKS',
      'eye.benchmarksMeta': '11.70×–21.75× · 175/175 BIT-EXACT PARITY',
      'bench.title': 'Up to 21.75× faster. <span class="accent">Bit-exact parity.</span>',
      'bench.lead': 'Multi-file 4D compressed NetCDF-4 datasets (float32, Linux x86_64, [profile.dist] stripped) and synthetic deflated microbenchmarks.',
      'bexp.title': 'INTERACTIVE BENCHMARK EXPLORER',
      'bexp.mf4d': '4D MULTI-FILE (11.7×–21.8×)',
      'bexp.micro': 'MICROBENCHMARKS (2.8×–99×)',
      'btab.workload': 'Files &amp; Logical Shape',
      'btab.payload': 'Payload',
      'btab.nr': 'netcdf-rust',
      'btab.nc4': 'netCDF4',
      'btab.rss': 'Peak RSS (nr vs nc4)',
      'btab.speedup': 'Speedup',
      'btab.parity': 'Parity',
      'parity.checks': 'cross-engine C-oracle checks passed',
      'eye.code': '05 / CODE',
      'eye.codeMeta': '6 WORKFLOWS · NETCDFX TO 25-CLI',
      'code.title': 'Familiar APIs, <span class="accent">modern primitives.</span>',
      'code.lead': 'Switch examples below for netcdfx quickstart, xarray multi-file, netCDF4 compat, streaming to_netcdf, remote + SecurityLimits, and the 25-command CLI.',
      'tab.quickstart': 'netcdfx Quick Start',
      'tab.xarray': 'xarray &amp; mfdataset',
      'tab.compat': 'netCDF4 compat',
      'tab.streaming': 'Streaming to_netcdf',
      'tab.remote': 'Remote &amp; SecurityLimits',
      'tab.cli': '25 CLI Subcommands',
      'eye.ref': '06 / API &amp; INSTALL',
      'eye.refMeta': '16 FILTERS · 25 CLI COMMANDS · APACHE-2.0',
      'ref.title': 'Codecs, CLI &amp; <span class="accent">installation.</span>',
      'ref.lead': 'Self-contained ~5.84 MiB wheels for macOS, Linux, and Windows across Python 3.10–3.15 &amp; 3.14t.',
      'ref.fmtHead': 'FORMATS &amp; 16 BUILT-IN PURE-RUST CODECS',
      'ref.cliHead': '25 CANONICAL CLI SUBCOMMANDS + 2 ALIASES (NETCDF-RUST / NETCDFX)',
      'ref.cliDesc': 'Zero-subprocess binary entrypoints installed alongside the Python wheel for inspection, validation, transcoding, recovery, and Parquet export (plus convenience aliases compare → diff and anomaly → ensemble-diff):',
      'get.pkgHead': 'PYTHON PACKAGE &amp; EXTRAS',
      'get.resHead': 'RESOURCES &amp; LINKS',
      'get.resDesc': 'Explore the interactive Architecture Atlas, deep-dive guides, release wheels, security policy, and source crates across GitHub and Read the Docs.',
      'get.atlasBtn': 'ARCHITECTURE ATLAS ↗',
      'get.docsBtn': 'DOCUMENTATION →',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.ecosystem': 'SKYBORN ECOSYSTEM',
      'foot.copy': 'NETCDF-RUST · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': 'ATLAS',
      'foot.docs': 'DOCS',
      'foot.issues': 'ISSUES',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED ✓',
      'status.copied': 'Copied to clipboard',
      'aria.contrastToggle': 'Toggle high contrast mode',
      'aria.themeToggle': 'Toggle color theme',
      'aria.langSwitch': 'Language switcher',
      'aria.mobileNav': 'Toggle navigation menu',
      'aria.moreNav': 'More navigation links',
      'aria.codeTabs': 'Code examples',
      'aria.benchMode': 'Benchmark view mode',
      'aria.benchTable': 'Benchmark comparison table',
      'aria.installExtras': 'Optional installation commands',
      'aria.ecosystemNav': 'Skyborn ecosystem',
      'aria.sectionShortcuts': 'Section shortcuts',
      'aria.scrollRuler': 'Page scroll ruler',
      'skip.main': 'Skip to main content'
    },
    zh: {
      'nav.hero': 'NETCDF-RUST',
      'nav.highlights': '核心特性',
      'nav.arch': '架构体系',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.ref': 'API 与安装',
      'nav.docs': '文档',
      'nav.atlas': '架构图谱',
      'nav.more': '更多',
      'eye.hero': '01 / NETCDF-RUST',
      'eye.heroMeta': '纯 RUST · 零 LIBNETCDF / LIBHDF5 · V0.4.0',
      'hero.title': 'NetCDF-3/4，<span class="accent">纯 Rust 无锁解码与流式写入</span>。',
      'hero.sub': '零 C 依赖的 NetCDF-3（CDF-1/2/5）与 NetCDF-4（HDF5）读写引擎、CLI 及 xarray 后端：支持 Rayon 无锁并行块解码、16 种内置纯 Rust 编解码器、跨平台 StorageMedium 介质自适应防护与 175/175 比特级对拍校验。',
      'hero.ctaInstall': 'PIP INSTALL NETCDF-RUST',
      'hero.ctaDocs': '在线文档 →',
      'hero.ctaAtlas': '交互架构图谱 ↗',
      'hero.ctaGithub': 'GITHUB 仓库 ↗',
      'pill.license': 'Apache-2.0',
      'pill.wheel': '~5.84 MiB Wheel',
      'pill.cdeps': '零 C 运行时依赖',
      'pill.py': 'Python 3.10–3.15 · 3.14t',
      'promo.label': '宣传演示片 · 1080P60 全景架构导览',
      'promo.meta': '1080P · 60 FPS · 00:26 · 原创音轨',
      'promo.cap': '内置 16 种纯 Rust 编解码器（含 FILTER_LZF 32000、FILTER_FCIDECOMP 32011、FILTER_ZFP 32013 与 FILTER_SZ3 32024）、动态 StorageMedium 介质探测与 Linux io_uring 预取、archival_nc4_classic + SWMR + Onion VFD + DataTree、SecurityLimits.untrusted()、云端 Range 读取、Arrow/Parquet/DuckDB/DLPack 及 25 条 CLI 命令。',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 C 库依赖 · 16 种编解码器 · 25 条 CLI 命令',
      'hl.title': '为<span class="accent">零摩擦</span>科学计算而生。',
      'hl.lead': '彻底消除外部 libnetcdf/libhdf5 编译依赖、HDF5 全局互斥锁瓶颈与脆弱的 C 滤镜插件。',
      'hl.c1Title': '零 C 运行时与惰性导入',
      'hl.c1Desc': '自包含 ~5.84 MiB 预编译 Wheel，经 doctor() 验证零 libnetcdf/libhdf5 链接；提供 PEP 561 类型存根与 Python 3.10–3.15 / 3.14t 自由线程版本，导入仅 44.9 ms 且不急切加载 NumPy/xarray。',
      'hl.c2Title': '16 种内置纯 Rust 编解码器',
      'hl.c2Desc': '完整内置 Deflate (zlib-rs)、Shuffle、Fletcher32、Zstd、LZ4、Blosc1/2、Bitshuffle、BZip2、SZIP/CCSDS、N-Bit、ScaleOffset，以及纯 Rust FILTER_ZFP (32013) 与 FILTER_SZ3 (32024)、float16/bfloat16 与 CF-1.12 量化。',
      'hl.c3Title': '跨平台 StorageMedium 动态探测',
      'hl.c3Desc': '自动探测 Linux sysfs/dm、macOS IOKit 与 Windows 寻道代价：在 NVMe/SSD（SolidState）启用零开销并发快路径，在机械硬盘（Rotational）与磁带/HSM 离线介质（TapeOrOffline）自动切换为解耦顺序防护。',
      'hl.c4Title': '流式写入、SWMR、Onion 与 DataTree',
      'hl.c4Desc': '统一流式 to_netcdf（1 MiB 云优化分页分配）、HDF5 v3 SWMR 与 Onion VFD 版本增量写入、支持 Dask HLG 融合的 open_datatree / open_mfdatatree，以及 SecurityLimits.untrusted() 沙箱防护。',
      'hl.c5Title': '云端范围读取与虚拟湖仓',
      'hl.c5Desc': '原生支持 http/s3/gs/az 范围读取（可插拔 TLS 与纯 Rust SigV4/GCS/Azure 签名）、VirtualiZarr v2 ManifestStore、Kerchunk、Icechunk、NCZarr、OPeNDAP 及 .gz/.zst/.zip/.tar 归档直读。',
      'hl.c6Title': 'Arrow、DuckDB、DLPack 与 25 条 CLI',
      'hl.c6Desc': '支持零拷贝 Arrow C Stream、流式 Parquet/GeoParquet、Polars、DuckDB SQL 视图、DLPack v1.0 与 CUDA 块 DMA 直传规划、STAC/GeoParquet/Iceberg 目录导出、resource_budget() 与 25 条 netcdf-rust / netcdfx CLI 命令。',
      'eye.arch': '03 / 架构体系',
      'eye.archMeta': '15 个 RUST CRATE · 9 篇深度指南',
      'arch.title': '零 C 依赖<span class="accent">分层架构。</span>',
      'arch.lead': '15 个纯 Rust Crate 清晰解耦存储防护、资源规划、格式编解码、文件运维、浏览器 WASM 检视与释放 GIL 的 PyO3 绑定。',
      'guide.arch': '15 个 Rust Crate 分层、存储模式、惰性导入与 io-guard 防护设计。',
      'guide.bench': '测试环境说明、延迟中位数与可复现 bench_vs_c.py 基准套件。',
      'guide.doctor': '零 C 链接检测（ldd/otool）、CPU/NUMA/cgroup 探测与环境变量覆盖。',
      'guide.fuzz': 'SecurityLimits.untrusted() 资源上限与 8 个 cargo-fuzz 差分/有状态写入目标。',
      'guide.lossy': '纯 Rust FILTER_ZFP (32013) 与 FILTER_SZ3 (32024) 模式及 cd_values 布局。',
      'guide.tls': '可插拔 rustls TLS、长连接池与 S3/GCS/Azure 签名安全不变量。',
      'guide.oracle': '针对 libnetcdf/libhdf5 的 175/175 跨引擎与跨模式比特级验证。',
      'guide.writerMatrix': '按格式汇总 CDF-1/2/5 与 NetCDF-4 写入能力、滤镜支持与对拍成熟度矩阵。',
      'guide.crates': '13 个工作区 Crate 与可选 netcdf-c-abi / netcdf-wasm 的完整模块地图。',
      'arch.atlasEyebrow': '交互式架构全景图谱',
      'arch.atlasTitle': '在交互式蓝图中探索 15 个 Rust Crate、16 种编解码器、VFD 与生态桥接',
      'arch.atlasDesc': '在可缩放迷宫蓝图中检视 Crate 依赖通路、StorageMedium 介质探测、SecurityLimits 与 25 条 CLI 命令。',
      'arch.atlasBtn': '打开交互架构图谱 ↗',
      'eye.benchmarks': '04 / 性能基准',
      'eye.benchmarksMeta': '11.70×–21.75× · 175/175 比特级对拍',
      'bench.title': '最高提速 21.75×。<span class="accent">比特级零误差。</span>',
      'bench.lead': '基于多文件 4D 压缩 NetCDF-4 数据集（float32，Linux x86_64，[profile.dist] stripped）及合成微基准测试。',
      'bexp.title': '交互式性能对比浏览器',
      'bexp.mf4d': '4D 多文件加速 (11.7×–21.8×)',
      'bexp.micro': '合成微基准 (2.8×–99×)',
      'btab.workload': '文件数与逻辑维度',
      'btab.payload': '数据载荷',
      'btab.nr': 'netcdf-rust',
      'btab.nc4': 'netCDF4',
      'btab.rss': '峰值内存 (nr vs nc4)',
      'btab.speedup': '加速比',
      'btab.parity': '一致性',
      'parity.checks': '项跨引擎 C-Oracle 校验全部通过',
      'eye.code': '05 / 代码示例',
      'eye.codeMeta': '6 个核心工作流 · NETCDFX 到 25 条 CLI',
      'code.title': '熟悉的接口，<span class="accent">现代化的底层原语。</span>',
      'code.lead': '切换下方标签页浏览 netcdfx 快速上手、xarray 多文件、netCDF4 兼容、流式写入、远程与 SecurityLimits 及 25 条 CLI 命令。',
      'tab.quickstart': 'netcdfx 快速上手',
      'tab.xarray': 'xarray 与多文件',
      'tab.compat': 'netCDF4 兼容 API',
      'tab.streaming': '流式 to_netcdf',
      'tab.remote': '远程与安全边界',
      'tab.cli': '25 条 CLI 命令',
      'eye.ref': '06 / API 与安装',
      'eye.refMeta': '16 种滤镜 · 25 条 CLI 命令 · APACHE-2.0',
      'ref.title': '编解码器、CLI 与<span class="accent">快速安装。</span>',
      'ref.lead': '为 macOS、Linux 与 Windows 提供自包含 ~5.84 MiB 预编译包，覆盖 Python 3.10–3.15 与 3.14t。',
      'ref.fmtHead': '格式矩阵与 16 种内置纯 RUST 编解码器',
      'ref.cliHead': '25 条标准 CLI 子命令 + 2 个别名（NETCDF-RUST / NETCDFX）',
      'ref.cliDesc': '随 Python Wheel 一并安装的零子进程原生命令行工具，覆盖检视、校验、转码、损坏恢复与 Parquet 导出（另含 compare → diff 与 anomaly → ensemble-diff 快捷别名）：',
      'get.pkgHead': 'PYTHON 安装与可选生态扩展',
      'get.resHead': '文档与源码资源',
      'get.resDesc': '前往交互架构图谱、Read the Docs 与 GitHub 浏览完整指南、预编译 Wheel、安全策略与 Rust 源码。',
      'get.atlasBtn': '交互架构图谱 ↗',
      'get.docsBtn': '在线文档 →',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.ecosystem': 'SKYBORN 生态',
      'foot.copy': 'NETCDF-RUST · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': '架构图谱',
      'foot.docs': '在线文档',
      'foot.issues': '问题反馈',
      'btn.copy': '复制',
      'btn.copied': '已复制 ✓',
      'status.copied': '已复制到剪贴板',
      'aria.contrastToggle': '切换高对比度模式',
      'aria.themeToggle': '切换深浅色主题',
      'aria.langSwitch': '语言切换',
      'aria.mobileNav': '切换导航菜单',
      'aria.moreNav': '更多导航链接',
      'aria.codeTabs': '代码示例',
      'aria.benchMode': '基准视图模式',
      'aria.benchTable': '性能基准对比表',
      'aria.installExtras': '可选扩展安装命令',
      'aria.ecosystemNav': 'Skyborn 生态',
      'aria.sectionShortcuts': '章节快捷导航',
      'aria.scrollRuler': '页面滚动标尺',
      'skip.main': '跳至主要内容'
    }
  };

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('netcdf-rust-lang');
      return saved === 'zh' ? 'zh' : 'en';
    } catch (e) {
      return 'en';
    }
  }

  var state = {
    lang: getSavedLang(),
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    contrast: document.documentElement.getAttribute('data-contrast') === 'high' ? 'high' : 'standard',
    tab: 'quickstart',
    benchMode: 'mf4d',
    activeSectionIdx: 0
  };

  var desktopMQ = window.matchMedia ? window.matchMedia('(min-width: 1024px)') : null;
  var isDraggingRuler = false;

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightCode(src) {
    return src
      .split('\n')
      .map(function (line) {
        var commentIdx = -1;
        var inQuote = false;
        var quoteChar = '';
        for (var i = 0; i < line.length; i++) {
          var ch = line[i];
          if (inQuote) {
            if (ch === quoteChar && line[i - 1] !== '\\') {
              inQuote = false;
            }
          } else {
            if (ch === '"' || ch === "'") {
              inQuote = true;
              quoteChar = ch;
            } else if (ch === '#') {
              commentIdx = i;
              break;
            }
          }
        }
        var codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        var cmtPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

        var html = escapeHtml(codePart)
          .replace(/(&quot;|")([^"]*?)(\1)|'([^']*?)'/g, function (m) {
            return '<span class="syn-str">' + m + '</span>';
          })
          .replace(/\b(import|from|as|with|for|in|if|True|False|None)\b/g, '<span class="syn-kw">$1</span>')
          .replace(/\b(open|open_dataset|open_mfdataset|open_mfdatatree|open_remote|to_netcdf|to_bytes|to_arrow_stream|to_parquet|to_polars|to_dlpack_capsule|to_kerchunk_refs|read_tensor|doctor|resource_budget|NetcdfCatalog|Dataset|MFDataset|SecurityLimits|RemoteRangeConfig|NetcdfRustVirtualiZarrParser|createDimension|createEnumType|createVariable|set_fill_off|isel|load|replace|untrusted|netcdfx|netcdf-rust)\b/g, '<span class="syn-fn">$1</span>');

        if (cmtPart) {
          html += '<span class="syn-cmt">' + escapeHtml(cmtPart) + '</span>';
        }
        return html;
      })
      .join('\n');
  }

  function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
      localStorage.setItem('netcdf-rust-theme', state.theme);
      localStorage.setItem('netcdf-rust-atlas-theme', state.theme);
    } catch (e) {}

    var archPlate = document.getElementById('arch-plate');
    if (archPlate) {
      archPlate.src = state.theme === 'dark' ? 'assets/architecture-dark.svg' : 'assets/architecture.svg';
    }
    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = state.theme === 'dark' ? 'assets/benchmarks-dark.svg' : 'assets/benchmarks.svg';
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = state.theme === 'dark' ? '☀' : '◐';
    }
    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.setAttribute('aria-pressed', state.theme === 'dark' ? 'true' : 'false');
    }
  }

  function applyContrast(contrast, persist) {
    var isHigh = contrast === 'high';
    state.contrast = isHigh ? 'high' : 'standard';
    if (persist) {
      document.documentElement.setAttribute('data-contrast', state.contrast);
      try {
        localStorage.setItem('netcdf-rust-contrast', state.contrast);
      } catch (e) {}
    } else if (isHigh) {
      document.documentElement.setAttribute('data-contrast', 'high');
    }
    var btn = document.getElementById('contrast-toggle');
    if (btn) {
      btn.setAttribute('aria-pressed', isHigh ? 'true' : 'false');
    }
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function renderBenchExplorer(mode) {
    state.benchMode = mode === 'micro' ? 'micro' : 'mf4d';
    var btns = document.querySelectorAll('[data-bench-mode]');
    for (var i = 0; i < btns.length; i++) {
      var active = btns[i].getAttribute('data-bench-mode') === state.benchMode;
      btns[i].classList.toggle('is-active', active);
      btns[i].setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    var container = document.getElementById('bench-bars');
    if (!container) {
      return;
    }
    var items = BENCH_MODES[state.benchMode] || [];
    container.innerHTML = items.map(function (item) {
      return [
        '<div class="bbar-item">',
        '<div class="bbar-top">',
        '<span class="bbar-name">' + escapeHtml(item.name) + '</span>',
        '<span class="bbar-val">' + escapeHtml(item.val) + '</span>',
        '</div>',
        '<div class="bbar-track"><div class="bbar-fill" style="width:' + item.pct + '%"></div></div>',
        '<span class="bbar-sub">' + escapeHtml(item.sub) + '</span>',
        '</div>'
      ].join('');
    }).join('');
  }

  function applyLanguage(lang) {
    state.lang = lang === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
    try {
      localStorage.setItem('netcdf-rust-lang', state.lang);
    } catch (e) {}

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var ariaNodes = document.querySelectorAll('[data-i18n-aria]');
    for (var j = 0; j < ariaNodes.length; j++) {
      var ariaKey = ariaNodes[j].getAttribute('data-i18n-aria');
      if (dict[ariaKey] !== undefined) {
        ariaNodes[j].setAttribute('aria-label', dict[ariaKey]);
      }
    }

    var titleNodes = document.querySelectorAll('[data-i18n-title]');
    for (var k = 0; k < titleNodes.length; k++) {
      var titleKey = titleNodes[k].getAttribute('data-i18n-title');
      if (dict[titleKey] !== undefined) {
        titleNodes[k].setAttribute('title', dict[titleKey]);
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
      enBtn.setAttribute('aria-pressed', state.lang === 'en' ? 'true' : 'false');
      zhBtn.setAttribute('aria-pressed', state.lang === 'zh' ? 'true' : 'false');
    }

    renderCodeTab(state.tab);
    updateRulerLabelsLanguage();
    updateSectionMarks();
    updateRuler();
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function renderCodeTab(tabName) {
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'quickstart';
    }
    state.tab = tabName;

    var tabs = document.querySelectorAll('.code-tab');
    var activeTabId = '';
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute('data-tab') === tabName;
      tabs[i].classList.toggle('is-active', active);
      tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
      tabs[i].setAttribute('tabindex', active ? '0' : '-1');
      if (active && tabs[i].id) {
        activeTabId = tabs[i].id;
      }
    }

    var panel = document.getElementById('code-tabpanel');
    if (panel && activeTabId) {
      panel.setAttribute('aria-labelledby', activeTabId);
    }

    var snippet = CODE_SNIPPETS[tabName];
    var display = document.getElementById('code-display');
    var foot = document.getElementById('code-foot');
    if (display) {
      display.innerHTML = highlightCode(snippet.code);
    }
    if (foot) {
      foot.textContent = state.lang === 'zh' ? snippet.footZh : snippet.footEn;
    }
  }

  function announceStatus(msg) {
    var el = document.getElementById('a11y-status');
    if (!el || !msg) {
      return;
    }
    window.clearTimeout(el._liveTimer);
    el.textContent = '';
    el._liveTimer = window.setTimeout(function () {
      el.textContent = msg;
    }, 20);
  }

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    function flash() {
      btn.textContent = copied;
      announceStatus((I18N[state.lang] && I18N[state.lang]['status.copied']) || copied);
      window.setTimeout(function () {
        btn.textContent = I18N[state.lang]['btn.copy'] || orig;
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, flash);
    } else {
      flash();
    }
  }

  /* ========================================================================
     Interactive Right-Hand Vertical Scroll Ruler
     ======================================================================== */

  var rulerState = {
    normalPxPerPct: 64,
    currentPxPerPct: 64,
    targetPxPerPct: 64,
    pad: 14,
    topbarH: 48,
    zoomRaf: 0,
    dragLerpRaf: 0,
    dragTargetScrollY: 0,
    dragCurrentScrollY: 0,
    dragPointerY: null,
    scrollIdleTimer: 0,
    isScrubbing: false,
    activePointerId: null,
    digits: [],
    sectionMarks: [],
    sectionProgs: [],
    anchorBtns: []
  };

  function buildOdometer() {
    var odo = document.getElementById('ruler-odometer');
    if (!odo) {
      return;
    }
    odo.innerHTML = '';
    rulerState.digits = [];

    for (var col = 0; col < 3; col++) {
      var box = document.createElement('span');
      box.className = 'odo-digit';
      var strip = document.createElement('span');
      strip.className = 'odo-strip';
      for (var n = 0; n <= 9; n++) {
        var cell = document.createElement('span');
        cell.textContent = String(n);
        strip.appendChild(cell);
      }
      box.appendChild(strip);
      odo.appendChild(box);
      rulerState.digits.push(strip);
    }

    var pct = document.createElement('span');
    pct.textContent = '%';
    odo.appendChild(pct);
  }

  function setOdometer(pctInt) {
    var clamped = Math.max(0, Math.min(100, pctInt));
    var str = String(clamped).padStart(3, '0');
    for (var i = 0; i < 3; i++) {
      var digit = parseInt(str[i], 10);
      if (rulerState.digits[i]) {
        rulerState.digits[i].style.transform = 'translateY(' + (-digit * 12) + 'px)';
      }
    }
  }

  function buildRulerTape() {
    var tape = document.getElementById('ruler-tape');
    if (!tape) {
      return;
    }
    tape.innerHTML = '';
    rulerState.sectionMarks = [];

    tape.style.setProperty('--ruler-step', rulerState.currentPxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * rulerState.currentPxPerPct + 40) + 'px';

    for (var i = 0; i <= 100; i++) {
      var isMajor = i % 5 === 0;
      var tick = document.createElement('div');
      tick.className = 'ruler-tick ' + (isMajor ? 'ruler-tick--major' : 'ruler-tick--minor');
      tick.style.setProperty('--i', String(i));

      if (isMajor) {
        var num = document.createElement('span');
        num.className = 'ruler-tick-num';
        num.textContent = String(i);
        tick.appendChild(num);
      }
      tape.appendChild(tick);
    }

    for (var s = 0; s < SECTIONS.length; s++) {
      var mark = document.createElement('div');
      mark.className = 'ruler-section-mark';
      tape.appendChild(mark);
      rulerState.sectionMarks.push(mark);
    }
  }

  function buildRulerLabels() {
    var container = document.getElementById('ruler-labels');
    if (!container) {
      return;
    }
    container.innerHTML = '';
    rulerState.anchorBtns = [];

    for (var i = 0; i < SECTIONS.length; i++) {
      (function (idx, sec) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ruler-anchor';
        btn.setAttribute('data-section-target', sec.id);
        btn.textContent = state.lang === 'zh' ? sec.zh : sec.en;
        var suppressClick = false;
        var suppressClickTimer = 0;

        btn.addEventListener('click', function () {
          if (suppressClick) {
            suppressClick = false;
            if (suppressClickTimer) {
              window.clearTimeout(suppressClickTimer);
              suppressClickTimer = 0;
            }
            return;
          }
          var target = document.getElementById(sec.id);
          if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });

        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          suppressClick = false;
          if (suppressClickTimer) {
            window.clearTimeout(suppressClickTimer);
            suppressClickTimer = 0;
          }
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            suppressClick = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
              suppressClick = true;
              window.clearTimeout(holdTimer);
              enterScrubMode(ev.pointerId, rulerEl || btn);
            }
            if (promoted) {
              scrollFromPointer(ev.clientY);
            }
          }

          function onUp() {
            window.clearTimeout(holdTimer);
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            window.removeEventListener('pointercancel', onUp);
            if (promoted) {
              exitScrubMode(rulerEl || btn);
              suppressClickTimer = window.setTimeout(function () {
                suppressClick = false;
                suppressClickTimer = 0;
              }, 0);
            }
          }

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
          window.addEventListener('pointercancel', onUp);
        });
        container.appendChild(btn);
        rulerState.anchorBtns.push(btn);
      })(i, SECTIONS[i]);
    }
  }

  function updateRulerLabelsLanguage() {
    for (var i = 0; i < rulerState.anchorBtns.length; i++) {
      var sec = SECTIONS[i];
      rulerState.anchorBtns[i].textContent = state.lang === 'zh' ? sec.zh : sec.en;
    }
  }

  function getMaxScroll() {
    return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  }

  function updateSectionMarks() {
    var maxScroll = getMaxScroll();
    var offset = 84;
    var track = document.getElementById('ruler-track');
    var trackH = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    var pad = rulerState.pad;
    var usable = Math.max(1, trackH - 2 * pad);
    var minY = rulerState.topbarH + 20;
    var maxY = window.innerHeight - 20;
    var lastY = minY - 28;

    rulerState.sectionProgs = [];
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      var mark = rulerState.sectionMarks[i];
      var btn = rulerState.anchorBtns[i];
      if (!el || !mark) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY - (i === 0 ? 48 : offset);
      var prog = Math.max(0, Math.min(1, top / maxScroll));
      rulerState.sectionProgs[i] = prog;
      mark.style.setProperty('--prog', prog.toFixed(6));

      if (btn) {
        var rawY = rulerState.topbarH + pad + prog * usable;
        var y = Math.max(minY, Math.max(lastY + 28, Math.min(maxY, rawY)));
        lastY = y;
        btn.style.setProperty('--scrub-y', y.toFixed(1) + 'px');
      }
    }
  }

  function updateActiveSection() {
    if (SECTIONS.length === 0) {
      return;
    }
    var probe = window.scrollY + 140;
    var activeIdx = 0;
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (!el) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (probe >= top) {
        activeIdx = i;
      }
    }
    state.activeSectionIdx = activeIdx;

    var navLinks = document.querySelectorAll('.nav-link[data-section]');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      var isActive = b === activeIdx;
      btn.classList.toggle('is-active', isActive);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
      if (isActive) {
        btn.setAttribute('aria-current', 'location');
      } else {
        btn.removeAttribute('aria-current');
      }
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2.0, (H - 2 * rulerState.pad) / 100);
  }

  function updateRuler() {
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      updateActiveSection();
      return;
    }

    var track = document.getElementById('ruler-track');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var tape = document.getElementById('ruler-tape');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !needle || !tape || !band || !rulerEl) {
      updateActiveSection();
      return;
    }

    var maxScroll = getMaxScroll();
    var p = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    var trackH = track.clientHeight || Math.max(240, window.innerHeight - rulerState.topbarH);
    var usable = Math.max(1, trackH - 2 * rulerState.pad);

    var y = rulerState.pad + p * usable;
    needle.style.top = y.toFixed(1) + 'px';

    var step = rulerState.currentPxPerPct;
    tape.style.setProperty('--ruler-step', step.toFixed(3) + 'px');
    tape.style.height = (100 * step + 40) + 'px';
    tape.style.transform = 'translateY(' + (y - 100 * p * step).toFixed(2) + 'px)';

    var viewFrac = Math.min(1, window.innerHeight / Math.max(window.innerHeight, document.documentElement.scrollHeight));
    var bandH = Math.max(32, Math.min(usable * 0.42, viewFrac * usable));
    var bandTop = Math.max(0, Math.min(trackH - bandH, y - bandH * p));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var scrubY = null;
    if (scrubBar) {
      var barY = rulerState.isScrubbing && rulerState.dragPointerY !== null
        ? rulerState.dragPointerY
        : Math.min(trackH - 2, bandTop + bandH);
      scrubY = Math.max(2, Math.min(trackH - 2, barY));
      scrubBar.style.top = scrubY.toFixed(1) + 'px';
    }

    var odo = document.getElementById('ruler-odometer');
    if (odo) {
      var collidesScrub = scrubY !== null && scrubY >= y - 2 && scrubY <= y + 22;
      var nearBottom = y > trackH - 26;
      odo.classList.toggle('is-flipped', (collidesScrub || nearBottom) && y >= 22);
    }

    var pctInt = Math.round(p * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));
    updateActiveSection();
  }

  function stepZoom() {
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
      rulerState.zoomRaf = 0;
      updateRuler();
      return;
    }
    rulerState.currentPxPerPct += diff * 0.28;
    updateRuler();
    rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
  }

  function animateZoomTo(target) {
    rulerState.targetPxPerPct = target;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
    }
  }

  function enterScrubMode(pointerId, captureEl) {
    if (rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = true;
    isDraggingRuler = true;
    rulerState.dragTargetScrollY = window.scrollY;
    rulerState.dragCurrentScrollY = window.scrollY;
    rulerState.dragPointerY = null;
    rulerState.activePointerId = pointerId;
    if (captureEl && captureEl.setPointerCapture && pointerId != null) {
      try { captureEl.setPointerCapture(pointerId); } catch (e) {}
    }
    document.documentElement.setAttribute('data-ruler-scrub', 'on');
    document.documentElement.classList.add('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.add('is-dragging');
    }
    updateSectionMarks();
    animateZoomTo(getOverviewPxPerPct());
  }

  function exitScrubMode(captureEl) {
    if (!rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    rulerState.dragPointerY = null;
    if (rulerState.dragLerpRaf) {
      window.cancelAnimationFrame(rulerState.dragLerpRaf);
      rulerState.dragLerpRaf = 0;
    }
    if (captureEl && captureEl.releasePointerCapture && rulerState.activePointerId != null) {
      try { captureEl.releasePointerCapture(rulerState.activePointerId); } catch (e) {}
    }
    rulerState.activePointerId = null;
    document.documentElement.removeAttribute('data-ruler-scrub');
    document.documentElement.classList.remove('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.remove('is-dragging');
    }
    animateZoomTo(rulerState.normalPxPerPct);
  }

  function stepDragLerp() {
    rulerState.dragLerpRaf = 0;
    if (!rulerState.isScrubbing) {
      return;
    }
    var target = rulerState.dragTargetScrollY;
    var diff = target - rulerState.dragCurrentScrollY;
    if (Math.abs(diff) < 0.75) {
      rulerState.dragCurrentScrollY = target;
    } else {
      rulerState.dragCurrentScrollY += diff * 0.24;
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    window.scrollTo({
      top: rulerState.dragCurrentScrollY,
      behavior: 'auto'
    });
    updateRuler();
  }

  function scrollFromPointer(clientY) {
    var track = document.getElementById('ruler-track');
    if (!track) {
      return;
    }
    var rect = track.getBoundingClientRect();
    var pad = rulerState.pad;
    var usable = Math.max(1, rect.height - 2 * pad);
    var rel = Math.max(0, Math.min(1, (clientY - rect.top - pad) / usable));
    rulerState.dragPointerY = clientY - rect.top;
    rulerState.dragTargetScrollY = rel * getMaxScroll();
    if (!rulerState.dragLerpRaf) {
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

    rulerEl.addEventListener('pointerenter', function () {
      document.documentElement.setAttribute('data-ruler-hover', 'on');
    });
    rulerEl.addEventListener('pointerleave', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.removeAttribute('data-ruler-hover');
      }
    });

    rulerEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) {
        return;
      }
      e.preventDefault();
      enterScrubMode(e.pointerId, rulerEl);
      scrollFromPointer(e.clientY);
    });

    rulerEl.addEventListener('pointermove', function (e) {
      if (isDraggingRuler) {
        scrollFromPointer(e.clientY);
      }
    });

    function stopDrag() {
      exitScrubMode(rulerEl);
    }

    rulerEl.addEventListener('pointerup', stopDrag);
    rulerEl.addEventListener('pointercancel', stopDrag);
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('blur', stopDrag);

    rulerEl.addEventListener('keydown', function (e) {
      var step = 0;
      if (e.key === 'ArrowDown') {
        step = 120;
      } else if (e.key === 'ArrowUp') {
        step = -120;
      } else if (e.key === 'PageDown') {
        step = window.innerHeight * 0.85;
      } else if (e.key === 'PageUp') {
        step = -window.innerHeight * 0.85;
      } else if (e.key === 'Home') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        e.preventDefault();
        return;
      } else if (e.key === 'End') {
        window.scrollTo({ top: getMaxScroll(), behavior: 'smooth' });
        e.preventDefault();
        return;
      }
      if (step !== 0) {
        e.preventDefault();
        window.scrollBy({ top: step, behavior: 'smooth' });
      }
    });
  }

  function revealAllElements() {
    var all = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < all.length; i++) {
      all[i].classList.add('is-revealed');
    }
    var allLines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < allLines.length; l++) {
      allLines[l].classList.add('is-line-revealed');
    }
  }

  function revealVisibleElements() {
    var vh = window.innerHeight || 900;
    var items = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < items.length; i++) {
      var rect = items[i].getBoundingClientRect();
      if (rect.top < vh * 0.98) {
        items[i].classList.add('is-revealed');
      }
    }
    var lines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < lines.length; l++) {
      var lRect = lines[l].getBoundingClientRect();
      if (lRect.top < vh * 0.98) {
        lines[l].classList.add('is-line-revealed');
      }
    }
  }

  function initReveal() {
    var cells = document.querySelectorAll('.hairline-grid [data-reveal], .split-grid [data-reveal]');
    for (var c = 0; c < cells.length; c++) {
      cells[c].style.setProperty('--reveal-delay', ((c % 3) * 70) + 'ms');
    }

    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || !('IntersectionObserver' in window)) {
      revealAllElements();
      return;
    }

    document.documentElement.classList.add('js-reveal');

    var io = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].isIntersecting) {
          var t = entries[i].target;
          if (t.hasAttribute('data-reveal')) {
            t.classList.add('is-revealed');
          }
          if (t.hasAttribute('data-reveal-line')) {
            t.classList.add('is-line-revealed');
          }
          io.unobserve(t);
        }
      }
    }, { threshold: 0.06, rootMargin: '0px 0px -32px 0px' });

    var items = document.querySelectorAll('[data-reveal], .section-band[data-reveal-line]');
    for (var j = 0; j < items.length; j++) {
      io.observe(items[j]);
    }
    revealVisibleElements();
    window.setTimeout(revealVisibleElements, 250);
    window.setTimeout(revealAllElements, 1800);
  }

  function ensureRulerFrost() {
    if (!document.querySelector('.ruler-frost')) {
      var labels = document.getElementById('ruler-labels');
      if (labels && labels.parentNode) {
        var frost = document.createElement('div');
        frost.className = 'ruler-frost';
        frost.setAttribute('aria-hidden', 'true');
        labels.parentNode.insertBefore(frost, labels);
      }
    }
  }

  var navOverflowController = null;

  function initTopbarOverflow(primaryNav) {
    var overflowWrap = document.getElementById('nav-overflow');
    var moreBtn = document.getElementById('nav-more-btn');
    var morePanel = document.getElementById('nav-more-panel');
    if (!primaryNav || !overflowWrap || !moreBtn || !morePanel) {
      return null;
    }

    var allLinks = Array.prototype.slice.call(primaryNav.querySelectorAll('.nav-link'));
    if (!allLinks.length) {
      return null;
    }

    var topbarInner = primaryNav.closest ? primaryNav.closest('.topbar-inner') : null;
    var brandCell = topbarInner ? topbarInner.querySelector('.brand-cell') : null;
    var topbarRight = topbarInner ? topbarInner.querySelector('.topbar-right') : null;
    var desktopMq = window.matchMedia ? window.matchMedia('(min-width: 961px)') : null;
    var rafId = 0;

    primaryNav.classList.add('is-overflow-ready');

    function setOpen(open) {
      morePanel.hidden = !open;
      moreBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    function restoreAllLinks() {
      for (var i = 0; i < allLinks.length; i++) {
        if (allLinks[i].parentNode !== primaryNav) {
          primaryNav.insertBefore(allLinks[i], overflowWrap);
        }
      }
    }

    function update() {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }

      var activeEl = document.activeElement;
      var activeWasInNav = !!(activeEl && primaryNav.contains(activeEl));

      if (desktopMq && !desktopMq.matches) {
        setOpen(false);
        overflowWrap.hidden = true;
        restoreAllLinks();
        if (activeWasInNav && document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
        return;
      }

      var wasOpen = !morePanel.hidden;
      var prevHidden = overflowWrap.hidden;

      restoreAllLinks();
      overflowWrap.hidden = false;
      overflowWrap.style.visibility = 'hidden';

      var navStyle = window.getComputedStyle(primaryNav);
      var padL = parseFloat(navStyle.paddingLeft) || 0;
      var padR = parseFloat(navStyle.paddingRight) || 0;
      var gap = parseFloat(navStyle.columnGap || navStyle.gap) || 0;
      var innerBudget = primaryNav.clientWidth;
      if (topbarInner && brandCell && topbarRight) {
        var computedBudget = topbarInner.clientWidth - brandCell.offsetWidth - topbarRight.offsetWidth;
        if (computedBudget > 0 && computedBudget < innerBudget) {
          innerBudget = computedBudget;
        }
      }
      var avail = Math.max(0, innerBudget - padL - padR - 4);

      var widths = [];
      var totalAll = 0;
      for (var i = 0; i < allLinks.length; i++) {
        var w = Math.ceil(allLinks[i].getBoundingClientRect().width);
        widths.push(w);
        totalAll += w + (i > 0 ? gap : 0);
      }

      var moreStyle = window.getComputedStyle(overflowWrap);
      var moreMarginL = parseFloat(moreStyle.marginLeft) || 0;
      var moreW = Math.ceil(moreBtn.getBoundingClientRect().width) + moreMarginL;

      overflowWrap.style.visibility = '';

      var splitIdx = allLinks.length;
      if (totalAll > avail) {
        var budget = avail - moreW - gap;
        var used = 0;
        splitIdx = 0;
        for (var j = 0; j < allLinks.length; j++) {
          var nextUsed = j === 0 ? widths[j] : used + gap + widths[j];
          if (nextUsed <= budget) {
            used = nextUsed;
            splitIdx = j + 1;
          } else {
            break;
          }
        }
      }

      if (splitIdx < allLinks.length) {
        for (var k = splitIdx; k < allLinks.length; k++) {
          morePanel.appendChild(allLinks[k]);
        }
        overflowWrap.hidden = false;
        setOpen(wasOpen && !prevHidden);
      } else {
        setOpen(false);
        overflowWrap.hidden = true;
      }

      if (activeWasInNav && activeEl) {
        var inClosedPanel = morePanel.hidden && morePanel.contains(activeEl);
        if (inClosedPanel) {
          if (!overflowWrap.hidden) {
            moreBtn.focus({ preventScroll: true });
          }
        } else if (document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
      }
    }

    function scheduleUpdate() {
      if (rafId) {
        return;
      }
      rafId = window.requestAnimationFrame(function () {
        rafId = 0;
        update();
      });
    }

    moreBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      setOpen(morePanel.hidden);
    });

    morePanel.addEventListener('click', function (e) {
      if (e.target && e.target.closest && e.target.closest('a')) {
        setOpen(false);
      }
    });

    document.addEventListener('click', function (e) {
      if (!morePanel.hidden && !overflowWrap.contains(e.target)) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !morePanel.hidden) {
        setOpen(false);
        moreBtn.focus();
      }
    });

    overflowWrap.addEventListener('focusout', function (e) {
      if (morePanel.hidden) {
        return;
      }
      var next = e.relatedTarget;
      if (next && !overflowWrap.contains(next)) {
        setOpen(false);
      }
    });

    if (typeof window.ResizeObserver === 'function') {
      var ro = new window.ResizeObserver(scheduleUpdate);
      ro.observe(topbarInner || primaryNav);
    }

    window.addEventListener('resize', scheduleUpdate, { passive: true });
    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready.then(scheduleUpdate);
    }

    update();
    return { update: update, scheduleUpdate: scheduleUpdate, setOpen: setOpen };
  }

  function init() {
    collectSections();
    ensureRulerFrost();
    applyTheme(state.theme);
    applyContrast(state.contrast, false);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    renderBenchExplorer(state.benchMode);
    applyLanguage(state.lang);

    var contrastBtn = document.getElementById('contrast-toggle');
    if (contrastBtn) {
      contrastBtn.addEventListener('click', function () {
        applyContrast(state.contrast === 'high' ? 'standard' : 'high', true);
      });
    }

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var mobileNavBtn = document.getElementById('mobile-nav-toggle');
    var primaryNav = document.getElementById('primary-nav');
    if (mobileNavBtn && primaryNav) {
      var setMobileNav = function (open) {
        primaryNav.classList.toggle('is-open', open);
        mobileNavBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      };
      mobileNavBtn.addEventListener('click', function (e) {
        e.stopPropagation();
        setMobileNav(!primaryNav.classList.contains('is-open'));
      });
      primaryNav.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('a')) {
          setMobileNav(false);
        }
      });
      document.addEventListener('click', function (e) {
        if (primaryNav.classList.contains('is-open') && !primaryNav.contains(e.target) && !mobileNavBtn.contains(e.target)) {
          setMobileNav(false);
        }
      });
      document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && primaryNav.classList.contains('is-open')) {
          setMobileNav(false);
          mobileNavBtn.focus();
        }
      });
      if (window.matchMedia) {
        var desktopNavMq = window.matchMedia('(min-width: 961px)');
        var closeOnDesktop = function (e) {
          if (e.matches && primaryNav.classList.contains('is-open')) {
            setMobileNav(false);
          }
          if (navOverflowController) {
            navOverflowController.update();
          }
        };
        if (desktopNavMq.addEventListener) {
          desktopNavMq.addEventListener('change', closeOnDesktop);
        } else if (desktopNavMq.addListener) {
          desktopNavMq.addListener(closeOnDesktop);
        }
      }
    }

    navOverflowController = initTopbarOverflow(primaryNav);

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) {
      enBtn.addEventListener('click', function () { applyLanguage('en'); });
    }
    if (zhBtn) {
      zhBtn.addEventListener('click', function () { applyLanguage('zh'); });
    }

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn, idx) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
          updateSectionMarks();
          updateRuler();
        });
        btn.addEventListener('keydown', function (e) {
          var nextIdx = -1;
          if (e.key === 'ArrowRight') {
            nextIdx = (idx + 1) % codeTabs.length;
          } else if (e.key === 'ArrowLeft') {
            nextIdx = (idx - 1 + codeTabs.length) % codeTabs.length;
          } else if (e.key === 'Home') {
            nextIdx = 0;
          } else if (e.key === 'End') {
            nextIdx = codeTabs.length - 1;
          }
          if (nextIdx !== -1) {
            e.preventDefault();
            var nextBtn = codeTabs[nextIdx];
            renderCodeTab(nextBtn.getAttribute('data-tab'));
            nextBtn.focus();
            updateSectionMarks();
            updateRuler();
          }
        });
      })(codeTabs[i], i);
    }

    var benchBtns = document.querySelectorAll('[data-bench-mode]');
    for (var b = 0; b < benchBtns.length; b++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderBenchExplorer(btn.getAttribute('data-bench-mode'));
          updateSectionMarks();
          updateRuler();
        });
      })(benchBtns[b]);
    }

    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener('click', function () {
        var snippet = CODE_SNIPPETS[state.tab];
        copyWithFeedback(copyCodeBtn, snippet ? snippet.code : '');
      });
    }

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn) {
      copyInstallBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-cmd');
        copyWithFeedback(copyInstallBtn, cmd ? cmd.textContent : 'pip install netcdf-rust');
      });
    }

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();
    initReveal();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        revealVisibleElements();
        updateRuler();
      });
    }

    window.addEventListener('scroll', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.setAttribute('data-ruler-scrolling', 'on');
        window.clearTimeout(rulerState.scrollIdleTimer);
        rulerState.scrollIdleTimer = window.setTimeout(function () {
          document.documentElement.removeAttribute('data-ruler-scrolling');
        }, 650);
      }
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('resize', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('load', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });

    if (typeof window.fetch === 'function') {
      window.fetch('docs-manifest.json').then(function (res) {
        return res.ok ? res.json() : null;
      }).then(function (manifest) {
        if (!manifest) return;
        var guideGrid = document.getElementById('guide-grid');
        if (guideGrid && Array.isArray(manifest.guides)) {
          manifest.guides.forEach(function (g, idx) {
            if (guideGrid.querySelector('a[href="' + g.url + '"]')) return;
            var a = document.createElement('a');
            a.className = 'guide-card';
            a.href = g.url;
            a.innerHTML =
              '<div class="guide-card__top hud-label"><span>GUIDE ' + String(idx + 1).padStart(2, '0') + '</span><span>→</span></div>' +
              '<div><div class="guide-card__title">' + escapeHtml(g.title) + '</div></div>';
            guideGrid.appendChild(a);
          });
        }
        var cliChips = document.getElementById('cli-chips');
        if (cliChips && Array.isArray(manifest.cli_commands)) {
          manifest.cli_commands.forEach(function (c) {
            if (cliChips.querySelector('a[href="' + c.url + '"]')) return;
            var a = document.createElement('a');
            a.className = 'cli-chip';
            a.href = c.url;
            a.textContent = c.name;
            cliChips.appendChild(a);
          });
        }
        if (cliChips && Array.isArray(manifest.cli_aliases)) {
          manifest.cli_aliases.forEach(function (al) {
            if (cliChips.querySelector('a[href="' + al.url + '"]')) return;
            var a = document.createElement('a');
            a.className = 'cli-chip cli-chip--alias';
            a.href = al.url;
            a.title = 'Alias for ' + al.target;
            a.textContent = al.name + ' → ' + al.target;
            cliChips.appendChild(a);
          });
        }
      }).catch(function () {});
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
