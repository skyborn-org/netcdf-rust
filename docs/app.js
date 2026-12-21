/* ==========================================================================
   netcdf-rust Docs — Theme Switcher, Bilingual EN/中文, Benchmark Explorer,
   6-Tab Code Switcher, Video Modal & Interactive Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [
    { id: 'netcdf-rust', en: 'NETCDF-RUST', zh: 'NETCDF-RUST' },
    { id: 'highlights', en: 'HIGHLIGHTS', zh: '核心特性' },
    { id: 'architecture', en: 'ARCHITECTURE', zh: '架构与指南' },
    { id: 'benchmarks', en: 'BENCHMARKS', zh: '性能基准' },
    { id: 'code', en: 'CODE', zh: '代码示例' },
    { id: 'reference', en: 'API & INSTALL', zh: '编解码与安装' }
  ];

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
      footEn: 'Unified streaming writer across CDF-1/2/5, NETCDF4, DataTree, 14 pure-Rust filters (Zstd, FILTER_ZFP 32013, FILTER_SZ3 32024), SWMR, and Onion VFD.',
      footZh: '统一流式写入支持 CDF-1/2/5、NETCDF4、DataTree 与 14 种纯 Rust 编解码器（含 Zstd、FILTER_ZFP 32013、FILTER_SZ3 32024），并支持 SWMR 与 Onion VFD。'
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
        '    ... ',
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
        '# All 20 commands work identically with `netcdf-rust` or `netcdfx`',
        'netcdfx info sample.nc --values',
        'netcdfx stats sample.nc -v t2m --json',
        'netcdfx dump sample.nc -s -h',
        'netcdfx gen model.cdl -k netCDF-4 -o model.nc',
        'netcdfx diff left.nc right.nc --atol 1e-6 --stats',
        'netcdfx cf-check sample.nc --cf-version 1.12 --format sarif',
        'netcdfx validate sample.nc --strict --check-coord-monotonic',
        'netcdfx copy in.nc -o out.nc -k nc4 -d 4 -s --fletcher32',
        'netcdfx repack in.nc -o packed.nc -k nc4 -c 16,64,64 -d 4 -s --jobs 4',
        'netcdfx cat day1.nc day2.nc -o merged.nc --dim time --append-history',
        'netcdfx subset sample.nc -o sub.nc -v t2m -d time,0,24,1',
        'netcdfx convert classic.nc -o modern.nc -k nc4 -d 4 -s',
        'netcdfx rechunk in.nc -o out.nc -c 1,128,128 --max-mem 1073741824 -d 4 -s',
        'netcdfx scan suspect.nc --untrusted --json',
        'netcdfx recover damaged.nc -o salvaged.nc --report damage.json',
        'netcdfx trace sample.nc -v t2m --chrome-trace io.jsonl',
        'netcdfx export-parquet sample.nc -o sample.parquet --compression zstd',
        'netcdfx catalog build catalog.sqlite runs/',
        'netcdfx capabilities --json && netcdfx doctor --json'
      ].join('\n'),
      footEn: '20 pure-Rust CLI subcommands replacing ncdump/ncgen/nccopy/nco without C binary installs.',
      footZh: '内置 20 条纯 Rust CLI 子命令（支持 netcdf-rust 与 netcdfx 双入口），零 C 依赖替代 ncdump / ncgen / nccopy / nco。'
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
      'eye.hero': '01 / NETCDF-RUST',
      'eye.heroMeta': 'PURE RUST · ZERO LIBNETCDF / LIBHDF5 · V0.1.0',
      'hero.title': 'NetCDF-3/4, <span class="accent">decoded &amp; streamed</span> in pure Rust.',
      'hero.sub': 'Zero-C-dependency NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) reader, writer, CLI, and xarray backend for Python—delivering lock-free Rayon chunk decoding, 14 built-in codecs, dynamic StorageMedium probing, and 175/175 bit-exact C-oracle parity.',
      'hero.ctaInstall': 'PIP INSTALL NETCDF-RUST',
      'hero.ctaVideo': '▶ WATCH 1080P60 REEL',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'pill.license': 'Apache-2.0',
      'pill.wheel': '~5.61 MiB Wheel',
      'pill.cdeps': 'Zero C Deps',
      'pill.py': 'Python 3.10–3.15 · 3.14t',
      'hero.reelLabel': 'OVERVIEW DEMO · 20 FPS',
      'hero.reelMeta': '1024×576 PREVIEW · 1080P60 SOUNDTRACK IN MODAL',
      'hero.reelBtn': '▶ 1080P60 WITH AUDIO',
      'hero.reelCap': '14 pure-Rust codecs (including FILTER_ZFP 32013 & FILTER_SZ3 32024), dynamic StorageMedium probing (SSD fast path vs HDD/Tape sequential protection), streaming to_netcdf + SWMR + Onion VFD + DataTree, SecurityLimits.untrusted(), cloud range reads, Arrow/Parquet/DuckDB/DLPack, and 20-command CLI.',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO C LIBS · 14 CODECS · 20 CLI COMMANDS',
      'hl.title': 'Engineered for <span class="accent">zero friction.</span>',
      'hl.lead': 'Eliminates external libnetcdf/libhdf5 builds, global HDF5 lock contention, and fragile C filter plugins.',
      'hl.c1Title': 'Zero C Runtime &amp; Lazy Imports',
      'hl.c1Desc': 'Self-contained ~5.61 MiB wheel with zero libnetcdf/libhdf5 linkage (verified by doctor()), PEP 561 stubs, Python 3.10–3.15 &amp; free-threaded 3.14t wheels, and 44.9 ms import without eager NumPy/xarray loads.',
      'hl.c2Title': '14 Built-In Pure-Rust Codecs',
      'hl.c2Desc': 'Bundles Deflate (zlib-rs), Shuffle, Fletcher32, Zstd, LZ4, Blosc1/2, Bitshuffle, BZip2, SZIP/CCSDS, N-Bit, ScaleOffset, plus pure-Rust FILTER_ZFP (32013) &amp; FILTER_SZ3 (32024), float16/bfloat16, and CF-1.12 lossy quantization.',
      'hl.c3Title': 'Dynamic StorageMedium Probing',
      'hl.c3Desc': 'Probes Linux sysfs/dm, macOS IOKit, and Windows seek penalties: zero-overhead parallel fast path on SolidState (NVMe/SSD) vs decoupled sequential protection on Rotational (HDD/RAID) and TapeOrOffline/HSM media.',
      'hl.c4Title': 'Streaming, SWMR, Onion &amp; DataTree',
      'hl.c4Desc': 'Unified streaming to_netcdf (1 MiB cloud-optimized paged space), HDF5 v3 SWMR &amp; Onion VFD revision layers, open_datatree / open_mfdatatree with Dask HLG fusion, and SecurityLimits.untrusted().',
      'hl.c5Title': 'Cloud Range &amp; Virtual Lakehouse',
      'hl.c5Desc': 'Direct range reads over http/s3/gs/az with pluggable TLS and SigV4/GCS/Azure signing, VirtualiZarr v2 ManifestStore, Kerchunk refs, Icechunk commits, NCZarr, OPeNDAP, and .gz/.zst/.zip/.tar archives.',
      'hl.c6Title': 'Arrow, DuckDB, DLPack &amp; 20-CLI',
      'hl.c6Desc': 'Zero-copy Arrow C Stream, streaming Parquet/GeoParquet, Polars, DuckDB SQL views, DLPack v1.0 CPU tensors, SQLite NetcdfCatalog, resource_budget(), and 20 pure-Rust netcdf-rust / netcdfx CLI commands.',
      'eye.arch': '03 / ARCHITECTURE',
      'eye.archMeta': '14 RUST CRATES · 7 DEEP-DIVE GUIDES',
      'arch.title': 'Zero-C <span class="accent">architecture.</span>',
      'arch.lead': '14 pure-Rust crates separating storage guards, resource planning, format codecs, file operations, and GIL-releasing PyO3 bindings.',
      'guide.arch': '14-crate workspace layering, storage modes, lazy imports, and io-guard.',
      'guide.bench': 'Environment specs, median latencies, and reproducible bench_vs_c.py suite.',
      'guide.doctor': 'Zero-C ldd/otool probes, CPU/NUMA/cgroup telemetry, and runtime overrides.',
      'guide.fuzz': 'SecurityLimits.untrusted() caps and 5 cargo-fuzz differential targets.',
      'guide.lossy': 'Pure-Rust FILTER_ZFP (32013) & FILTER_SZ3 (32024) modes and cd_values.',
      'guide.tls': 'Pluggable rustls TLS, keep-alive range pooling, and S3/GCS/Azure signing.',
      'guide.oracle': '175/175 C-oracle validation against libnetcdf/libhdf5 and cross-mode parity.',
      'guide.crates': 'Full crate map across 13 workspace crates plus optional netcdf-c-abi.',
      'eye.benchmarks': '04 / BENCHMARKS',
      'eye.benchmarksMeta': '11.70×–21.75× · 175/175 BIT-EXACT PARITY',
      'bench.title': 'Up to 21.75× faster. <span class="accent">Bit-exact parity.</span>',
      'bench.lead': 'Multi-file 4D compressed NetCDF-4 datasets (float32, Linux x86_64, [profile.dist] stripped) and synthetic deflated microbenchmarks.',
      'bexp.title': 'INTERACTIVE BENCHMARK EXPLORER',
      'bexp.mf4d': '4D MULTI-FILE (11.7×–21.8×)',
      'bexp.micro': 'MICROBENCHMARKS (2.8×–99×)',
      'btab.workload': 'Files & Logical Shape',
      'btab.payload': 'Payload',
      'btab.nr': 'netcdf-rust',
      'btab.nc4': 'netCDF4',
      'btab.rss': 'Peak RSS (nr vs nc4)',
      'btab.speedup': 'Speedup',
      'btab.parity': 'Parity',
      'parity.checks': 'cross-engine C-oracle checks passed',
      'eye.code': '05 / CODE',
      'eye.codeMeta': '6 WORKFLOWS · NETCDFX TO 20-CLI',
      'code.title': 'Familiar APIs, <span class="accent">modern primitives.</span>',
      'code.lead': 'Switch examples below for netcdfx quickstart, xarray multi-file, netCDF4 compat, streaming to_netcdf, remote + SecurityLimits, and the 20-command CLI.',
      'tab.quickstart': 'netcdfx Quick Start',
      'tab.xarray': 'xarray & mfdataset',
      'tab.compat': 'netCDF4 compat',
      'tab.streaming': 'Streaming to_netcdf',
      'tab.remote': 'Remote & SecurityLimits',
      'tab.cli': '20 CLI Subcommands',
      'eye.ref': '06 / API & INSTALL',
      'eye.refMeta': '14 FILTERS · 20 CLI COMMANDS · APACHE-2.0',
      'ref.title': 'Codecs, CLI &amp; <span class="accent">installation.</span>',
      'ref.lead': 'Self-contained ~5.61 MiB wheels for macOS, Linux, and Windows across Python 3.10–3.15 & 3.14t.',
      'ref.fmtHead': 'FORMATS & 14 BUILT-IN PURE-RUST CODECS',
      'ref.cliHead': '20 PURE-RUST CLI SUBCOMMANDS (NETCDF-RUST / NETCDFX)',
      'ref.cliDesc': 'Zero-subprocess binary entrypoints installed alongside the Python wheel for inspection, validation, transcoding, recovery, and Parquet export:',
      'get.pkgHead': 'PYTHON PACKAGE & EXTRAS',
      'get.resHead': 'RESOURCES & LINKS',
      'get.resDesc': 'Explore guides, release wheels, security policy, and source crates across GitHub and Read the Docs.',
      'get.docsBtn': 'READ THE DOCS ↗',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.copy': 'NETCDF-RUST · APACHE-2.0 · SKYBORN-ORG',
      'foot.docs': 'DOCS',
      'foot.issues': 'ISSUES',
      'modal.title': 'NETCDF-RUST · 1080P60 LAUNCH FILM (26.25 S · SOUNDTRACK)',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED ✓'
    },
    zh: {
      'nav.hero': 'NETCDF-RUST',
      'nav.highlights': '核心特性',
      'nav.arch': '架构与指南',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.ref': '编解码与安装',
      'eye.hero': '01 / NETCDF-RUST',
      'eye.heroMeta': '纯 RUST · 零 LIBNETCDF / LIBHDF5 · V0.1.0',
      'hero.title': 'NetCDF-3/4，<span class="accent">纯 Rust 无锁解码与流式写入</span>。',
      'hero.sub': '零 C 依赖的 NetCDF-3（CDF-1/2/5）与 NetCDF-4（HDF5）读写引擎、CLI 及 xarray 后端：支持 Rayon 无锁并行块解码、14 种内置纯 Rust 编解码器、跨平台 StorageMedium 介质自适应防护与 175/175 比特级对拍校验。',
      'hero.ctaInstall': 'PIP INSTALL NETCDF-RUST',
      'hero.ctaVideo': '▶ 观看 1080P60 宣传片',
      'hero.ctaGithub': 'GITHUB 仓库 ↗',
      'pill.license': 'Apache-2.0',
      'pill.wheel': '~5.61 MiB Wheel',
      'pill.cdeps': '零 C 运行时依赖',
      'pill.py': 'Python 3.10–3.15 · 3.14t',
      'hero.reelLabel': '演示预览 · 20 FPS',
      'hero.reelMeta': '1024×576 预览 · 弹窗播放 1080P60 带音轨',
      'hero.reelBtn': '▶ 1080P60 音画完整版',
      'hero.reelCap': '内置 14 种纯 Rust 编解码器（含 FILTER_ZFP 32013 与 FILTER_SZ3 32024）、动态 StorageMedium 介质探测（SSD 零开销快路径 vs HDD/磁带顺序防护）、流式 to_netcdf + SWMR + Onion VFD + DataTree、SecurityLimits.untrusted()、云端 Range 读取、Arrow/Parquet/DuckDB/DLPack 及 20 条 CLI 命令。',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 C 库依赖 · 14 种编解码器 · 20 条 CLI 命令',
      'hl.title': '为<span class="accent">零摩擦</span>科学计算而生。',
      'hl.lead': '彻底消除外部 libnetcdf/libhdf5 编译依赖、HDF5 全局互斥锁瓶颈与脆弱的 C 滤镜插件。',
      'hl.c1Title': '零 C 运行时与惰性导入',
      'hl.c1Desc': '自包含 ~5.61 MiB 预编译 Wheel，经 doctor() 验证零 libnetcdf/libhdf5 链接；提供 PEP 561 类型存根与 Python 3.10–3.15 / 3.14t 自由线程版本，导入仅 44.9 ms 且不急切加载 NumPy/xarray。',
      'hl.c2Title': '14 种内置纯 Rust 编解码器',
      'hl.c2Desc': '完整内置 Deflate (zlib-rs)、Shuffle、Fletcher32、Zstd、LZ4、Blosc1/2、Bitshuffle、BZip2、SZIP/CCSDS、N-Bit、ScaleOffset，以及纯 Rust FILTER_ZFP (32013) 与 FILTER_SZ3 (32024)、float16/bfloat16 与 CF-1.12 量化。',
      'hl.c3Title': '跨平台 StorageMedium 动态探测',
      'hl.c3Desc': '自动探测 Linux sysfs/dm、macOS IOKit 与 Windows 寻道代价：在 NVMe/SSD（SolidState）启用零开销并发快路径，在机械硬盘（Rotational）与磁带/HSM 离线介质（TapeOrOffline）自动切换为解耦顺序防护。',
      'hl.c4Title': '流式写入、SWMR、Onion 与 DataTree',
      'hl.c4Desc': '统一流式 to_netcdf（1 MiB 云优化分页分配）、HDF5 v3 SWMR 与 Onion VFD 版本增量写入、支持 Dask HLG 融合的 open_datatree / open_mfdatatree，以及 SecurityLimits.untrusted() 沙箱防护。',
      'hl.c5Title': '云端范围读取与虚拟湖仓',
      'hl.c5Desc': '原生支持 http/s3/gs/az 范围读取（可插拔 TLS 与纯 Rust SigV4/GCS/Azure 签名）、VirtualiZarr v2 ManifestStore、Kerchunk、Icechunk、NCZarr、OPeNDAP 及 .gz/.zst/.zip/.tar 归档直读。',
      'hl.c6Title': 'Arrow、DuckDB、DLPack 与 20 条 CLI',
      'hl.c6Desc': '支持零拷贝 Arrow C Stream、流式 Parquet/GeoParquet、Polars、DuckDB SQL 视图、DLPack v1.0 CPU 张量、SQLite NetcdfCatalog、resource_budget() 与 20 条 netcdf-rust / netcdfx CLI 命令。',
      'eye.arch': '03 / 架构与指南',
      'eye.archMeta': '14 个 RUST CRATE · 7 篇深度指南',
      'arch.title': '零 C 依赖<span class="accent">分层架构。</span>',
      'arch.lead': '14 个纯 Rust Crate 清晰解耦存储防护、资源规划、格式编解码、文件运维与释放 GIL 的 PyO3 绑定。',
      'guide.arch': '14 个 Rust Crate 分层、存储模式、惰性导入与 io-guard 防护设计。',
      'guide.bench': '测试环境说明、延迟中位数与可复现 bench_vs_c.py 基准套件。',
      'guide.doctor': '零 C 链接检测（ldd/otool）、CPU/NUMA/cgroup 探测与环境变量覆盖。',
      'guide.fuzz': 'SecurityLimits.untrusted() 资源上限与 5 个 cargo-fuzz 差分目标。',
      'guide.lossy': '纯 Rust FILTER_ZFP (32013) 与 FILTER_SZ3 (32024) 模式及 cd_values 布局。',
      'guide.tls': '可插拔 rustls TLS、长连接池与 S3/GCS/Azure 签名安全不变量。',
      'guide.oracle': '针对 libnetcdf/libhdf5 的 175/175 跨引擎与跨模式比特级验证。',
      'guide.crates': '13 个工作区 Crate 与可选 netcdf-c-abi 的完整模块地图。',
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
      'eye.codeMeta': '6 个核心工作流 · NETCDFX 到 20 条 CLI',
      'code.title': '熟悉的接口，<span class="accent">现代化的底层原语。</span>',
      'code.lead': '切换下方标签页浏览 netcdfx 快速上手、xarray 多文件、netCDF4 兼容、流式写入、远程与 SecurityLimits 及 20 条 CLI 命令。',
      'tab.quickstart': 'netcdfx 快速上手',
      'tab.xarray': 'xarray 与多文件',
      'tab.compat': 'netCDF4 兼容 API',
      'tab.streaming': '流式 to_netcdf',
      'tab.remote': '远程与安全边界',
      'tab.cli': '20 条 CLI 命令',
      'eye.ref': '06 / 编解码与安装',
      'eye.refMeta': '14 种滤镜 · 20 条 CLI 命令 · APACHE-2.0',
      'ref.title': '编解码器、CLI 与<span class="accent">快速安装。</span>',
      'ref.lead': '为 macOS、Linux 与 Windows 提供自包含 ~5.61 MiB 预编译包，覆盖 Python 3.10–3.15 与 3.14t。',
      'ref.fmtHead': '格式矩阵与 14 种内置纯 RUST 编解码器',
      'ref.cliHead': '20 条纯 RUST CLI 子命令（NETCDF-RUST / NETCDFX）',
      'ref.cliDesc': '随 Python Wheel 一并安装的零子进程原生命令行工具，覆盖检视、校验、转码、损坏恢复与 Parquet 导出：',
      'get.pkgHead': 'PYTHON 安装与可选生态扩展',
      'get.resHead': '文档与源码资源',
      'get.resDesc': '在 Read the Docs 与 GitHub 浏览完整指南、预编译 Wheel、安全策略与 Rust 源码。',
      'get.docsBtn': 'READ THE DOCS ↗',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.copy': 'NETCDF-RUST · APACHE-2.0 · SKYBORN-ORG',
      'foot.docs': '在线文档',
      'foot.issues': '问题反馈',
      'modal.title': 'NETCDF-RUST · 1080P60 宣传片（26.25 秒 · 原创音轨）',
      'btn.copy': '复制',
      'btn.copied': '已复制 ✓'
    }
  };

  var state = {
    lang: 'en',
    theme: document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light',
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
  }

  function renderBenchExplorer(mode) {
    state.benchMode = mode === 'micro' ? 'micro' : 'mf4d';
    var btns = document.querySelectorAll('[data-bench-mode]');
    for (var i = 0; i < btns.length; i++) {
      btns[i].classList.toggle('is-active', btns[i].getAttribute('data-bench-mode') === state.benchMode);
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

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
    }

    renderCodeTab(state.tab);
    updateRulerLabelsLanguage();
  }

  function renderCodeTab(tabName) {
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'quickstart';
    }
    state.tab = tabName;

    var tabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute('data-tab') === tabName;
      tabs[i].classList.toggle('is-active', active);
      tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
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

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    function flash() {
      btn.textContent = copied;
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

  function openVideoModal() {
    var modal = document.getElementById('promo-modal');
    var video = document.getElementById('promo-modal-video');
    if (!modal) {
      return;
    }
    modal.hidden = false;
    if (video && video.play) {
      try {
        video.currentTime = 0;
        var p = video.play();
        if (p && p.catch) {
          p.catch(function () {});
        }
      } catch (e) {}
    }
  }

  function closeVideoModal() {
    var modal = document.getElementById('promo-modal');
    var video = document.getElementById('promo-modal-video');
    if (video && video.pause) {
      video.pause();
    }
    if (modal) {
      modal.hidden = true;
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
        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          e.preventDefault();
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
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
              exitScrubMode();
            } else {
              var target = document.getElementById(sec.id);
              if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }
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

    var navLinks = document.querySelectorAll('.nav-link');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      btn.classList.toggle('is-active', b === activeIdx);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2, (H - 2 * rulerState.pad) / 100);
  }

  function stepRulerZoom() {
    rulerState.zoomRaf = 0;
    rulerState.targetPxPerPct = rulerState.isScrubbing
      ? getOverviewPxPerPct()
      : rulerState.normalPxPerPct;
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
    } else {
      rulerState.currentPxPerPct += diff * 0.42;
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
    updateRuler();
  }

  function enterScrubMode(pointerId, captureTarget) {
    if (!rulerState.isScrubbing) {
      rulerState.isScrubbing = true;
      isDraggingRuler = true;
      document.documentElement.setAttribute('data-ruler-scrub', 'on');
      updateSectionMarks();
    }
    if (pointerId !== undefined && captureTarget && captureTarget.setPointerCapture) {
      rulerState.activePointerId = pointerId;
      try {
        captureTarget.setPointerCapture(pointerId);
      } catch (err) {}
    }
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
  }

  function exitScrubMode(captureTarget) {
    if (!rulerState.isScrubbing && !isDraggingRuler) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    document.documentElement.removeAttribute('data-ruler-scrub');
    window.clearTimeout(rulerState.scrollIdleTimer);
    document.documentElement.removeAttribute('data-ruler-scrolling');
    if (rulerState.activePointerId !== null && captureTarget && captureTarget.releasePointerCapture) {
      try {
        captureTarget.releasePointerCapture(rulerState.activePointerId);
      } catch (err) {}
    }
    rulerState.activePointerId = null;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
  }

  function updateRuler() {
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      return;
    }

    var track = document.getElementById('ruler-track');
    var tape = document.getElementById('ruler-tape');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !tape || !needle || !band || !rulerEl) {
      return;
    }

    var H = track.clientHeight || 600;
    var pad = rulerState.pad;
    var usable = Math.max(1, H - 2 * pad);
    var maxScroll = getMaxScroll();
    var progress = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    var pxPerPct = rulerState.currentPxPerPct;
    var needleY = pad + progress * usable;
    var tapeY = needleY - progress * 100 * pxPerPct;

    tape.style.setProperty('--ruler-step', pxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * pxPerPct + 40).toFixed(1) + 'px';
    tape.style.transform = 'translateY(' + tapeY.toFixed(2) + 'px)';

    if (scrubBar) {
      scrubBar.style.top = needleY.toFixed(2) + 'px';
    }
    needle.style.top = (needleY + (rulerState.isScrubbing ? 2 : 0)).toFixed(2) + 'px';

    var docH = Math.max(window.innerHeight, document.documentElement.scrollHeight);
    var bandH = Math.max(22, Math.min(H * 0.45, (window.innerHeight / docH) * (100 * pxPerPct)));
    var bandTop;
    if (rulerState.isScrubbing) {
      bandTop = pad + (window.scrollY / docH) * (100 * pxPerPct);
    } else {
      bandTop = Math.max(0, Math.min(H - bandH, needleY - bandH * 0.5));
    }
    bandTop = Math.max(0, Math.min(H - bandH, bandTop));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var pctInt = Math.round(progress * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));

    updateActiveSection();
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
    window.scrollTo({
      top: rel * getMaxScroll(),
      behavior: 'auto'
    });
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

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
      if (e.key === 'ArrowDown') step = 120;
      else if (e.key === 'ArrowUp') step = -120;
      else if (e.key === 'PageDown') step = window.innerHeight * 0.85;
      else if (e.key === 'PageUp') step = -window.innerHeight * 0.85;
      else if (e.key === 'Home') {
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

  function init() {
    applyTheme(state.theme);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    renderBenchExplorer('mf4d');
    applyLanguage(state.lang);

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) enBtn.addEventListener('click', function () { applyLanguage('en'); });
    if (zhBtn) zhBtn.addEventListener('click', function () { applyLanguage('zh'); });

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
        });
      })(codeTabs[i]);
    }

    var benchBtns = document.querySelectorAll('[data-bench-mode]');
    for (var b = 0; b < benchBtns.length; b++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderBenchExplorer(btn.getAttribute('data-bench-mode'));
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

    var openModalBtn = document.getElementById('open-video-modal');
    var stageOpenBtn = document.getElementById('stage-open-modal');
    var closeModalBtn = document.getElementById('close-video-modal');
    var modalEl = document.getElementById('promo-modal');
    if (openModalBtn) openModalBtn.addEventListener('click', openVideoModal);
    if (stageOpenBtn) stageOpenBtn.addEventListener('click', openVideoModal);
    if (closeModalBtn) closeModalBtn.addEventListener('click', closeVideoModal);
    if (modalEl) {
      modalEl.addEventListener('click', function (e) {
        if (e.target && e.target.getAttribute('data-close-modal') === 'true') {
          closeVideoModal();
        }
      });
    }
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') closeVideoModal();
    });

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) return;
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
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
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
