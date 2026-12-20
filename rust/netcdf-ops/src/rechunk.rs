//! Memory-bounded two-stage streaming transpose and rechunking executor (`rechunker` parity).
//!
//! Composes `netcdf-planner`'s overflow-safe `u128` multi-stage planner with an
//! explicit-`temp_dir` raw-shard spill executor and atomic output replacement.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use hdf5_core::{FilterDescription, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE};
use hdf5_reader::Hdf5File;
use netcdf_core::{NcFormat, NcVariable};
use netcdf_planner::{
    multistage_rechunking_plan, probe_system_memory, run_with_threads, MultiStageRechunkPlan,
};
use netcdf_reader::NcFile;
use netcdf_writer::{NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter};

use crate::common::{
    apply_classic_fill_attr, atomic_write_file, checked_bytes_usize, checked_product_u64,
    classic_write_slab_bytes, collect_groups, default_fill_bytes_le, extract_box,
    extract_fill_bytes_le, h5_path, increment_coords, is_classic_format, is_nc4_write_format,
    join_path, nc_format_to_write, nc_type_to_h5, normalize_rel_path, read_var_slab_bytes_le,
    schema_add_variable, slice_for_box, split_parent_leaf, transpose_bytes, unique_temp_path,
};
use crate::json::{
    field_bool, field_f64, field_u128, field_usize, key, push_str, push_u64_array, sep,
};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::{OpsError, Result};

/// Input specification for [`plan_two_stage_rechunk`].
#[derive(Debug, Clone)]
pub struct TwoStageRechunkConfig {
    pub shape: Vec<u64>,
    pub source_chunks: Vec<u64>,
    pub target_chunks: Vec<u64>,
    /// Optional axis permutation mapping destination axis `i` -> source axis `order[i]`.
    pub order: Option<Vec<usize>>,
    pub element_size: usize,
    pub max_mem_bytes: u128,
    /// Expected compression ratio (`decoded / on_disk`), used for spill-byte estimation.
    pub compression_ratio_hint: f64,
}

impl TwoStageRechunkConfig {
    pub fn new(
        shape: Vec<u64>,
        source_chunks: Vec<u64>,
        target_chunks: Vec<u64>,
        element_size: usize,
        max_mem_bytes: u128,
    ) -> Self {
        Self {
            shape,
            source_chunks,
            target_chunks,
            order: None,
            element_size,
            max_mem_bytes,
            compression_ratio_hint: 1.0,
        }
    }
}

/// Planned single- or two-stage execution strategy and cost estimate.
#[derive(Debug, Clone)]
pub struct TwoStageRechunkPlan {
    pub stage_count: usize,
    pub source_shape: Vec<u64>,
    pub target_shape: Vec<u64>,
    pub order: Vec<usize>,
    pub source_read_block: Vec<u64>,
    /// Intermediate spill shard geometry in **target** (post-transpose) axis order.
    pub intermediate_chunks: Vec<u64>,
    pub target_chunks: Vec<u64>,
    pub estimated_peak_bytes: u128,
    pub estimated_spill_bytes: u128,
    pub read_amplification: f64,
    pub write_amplification: f64,
    pub total_io_ops: u128,
    pub base_plan: MultiStageRechunkPlan,
}

impl TwoStageRechunkPlan {
    /// Serialize the plan to RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        let mut first = true;
        field_usize(&mut out, &mut first, "stage_count", self.stage_count);
        key(&mut out, &mut first, "intermediate_chunks");
        push_u64_array(&mut out, &self.intermediate_chunks);
        key(&mut out, &mut first, "source_read_block");
        push_u64_array(&mut out, &self.source_read_block);
        key(&mut out, &mut first, "target_chunks");
        push_u64_array(&mut out, &self.target_chunks);
        field_u128(
            &mut out,
            &mut first,
            "estimated_peak_bytes",
            self.estimated_peak_bytes,
        );
        field_u128(
            &mut out,
            &mut first,
            "estimated_spill_bytes",
            self.estimated_spill_bytes,
        );
        field_f64(
            &mut out,
            &mut first,
            "read_amplification",
            self.read_amplification,
        );
        field_f64(
            &mut out,
            &mut first,
            "write_amplification",
            self.write_amplification,
        );
        field_u128(&mut out, &mut first, "total_io_ops", self.total_io_ops);
        out.push('}');
        out
    }
}

fn validate_permutation(order: &[usize], rank: usize) -> Result<()> {
    if order.len() != rank {
        return Err(OpsError::InvalidOption(format!(
            "transpose order length {} does not match variable rank {rank}",
            order.len()
        )));
    }
    let mut seen = vec![false; rank];
    for &axis in order {
        if axis >= rank {
            return Err(OpsError::InvalidOption(format!(
                "transpose axis {axis} out of bounds for rank {rank}"
            )));
        }
        if seen[axis] {
            return Err(OpsError::InvalidOption(format!(
                "duplicate axis {axis} in transpose permutation"
            )));
        }
        seen[axis] = true;
    }
    Ok(())
}

fn box_bytes_u128(shape: &[u64], elem_size: usize) -> u128 {
    shape
        .iter()
        .fold(u128::try_from(elem_size).unwrap_or(1), |acc, &d| {
            acc.saturating_mul(u128::from(d))
        })
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_u64_capped(a: u64, b: u64, cap: u64) -> u64 {
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b).map_or(cap, |v| v.min(cap))
}

/// Compute a memory-bounded single- or two-stage rechunking and transpose plan.
pub fn plan_two_stage_rechunk(cfg: &TwoStageRechunkConfig) -> Result<TwoStageRechunkPlan> {
    let rank = cfg.shape.len();
    if cfg.source_chunks.len() != rank || cfg.target_chunks.len() != rank {
        return Err(OpsError::InvalidOption(
            "shape, source_chunks, and target_chunks must share the same rank".into(),
        ));
    }
    if cfg.element_size == 0 {
        return Err(OpsError::InvalidOption("element_size must be >= 1".into()));
    }
    if cfg.max_mem_bytes == 0 {
        return Err(OpsError::InvalidOption("max_mem_bytes must be >= 1".into()));
    }
    if !cfg.compression_ratio_hint.is_finite() || cfg.compression_ratio_hint <= 0.0 {
        return Err(OpsError::InvalidOption(
            "compression_ratio_hint must be finite and > 0".into(),
        ));
    }
    if cfg.source_chunks.contains(&0) || cfg.target_chunks.contains(&0) {
        return Err(OpsError::InvalidOption(
            "chunk dimensions must be non-zero".into(),
        ));
    }

    let order: Vec<usize> = match &cfg.order {
        Some(o) => {
            validate_permutation(o, rank)?;
            o.clone()
        }
        None => (0..rank).collect(),
    };

    let src_shape: Vec<u64> = cfg.shape.clone();
    let dst_shape: Vec<u64> = order.iter().map(|&ax| src_shape[ax]).collect();
    let clamped_src: Vec<u64> = src_shape
        .iter()
        .zip(&cfg.source_chunks)
        .map(|(&s, &c)| if s == 0 { c } else { c.min(s) })
        .collect();
    let clamped_dst: Vec<u64> = dst_shape
        .iter()
        .zip(&cfg.target_chunks)
        .map(|(&s, &c)| if s == 0 { c } else { c.min(s) })
        .collect();

    // Map target chunks back into source axis space for `netcdf-planner`.
    let mut target_in_src = vec![1u64; rank];
    for (dst_ax, &src_ax) in order.iter().enumerate() {
        target_in_src[src_ax] = clamped_dst[dst_ax];
    }

    let elem_u64 = u64::try_from(cfg.element_size).unwrap_or(1);
    let base_plan = multistage_rechunking_plan(
        &src_shape,
        &clamped_src,
        &target_in_src,
        elem_u64,
        cfg.max_mem_bytes,
    )?;

    let array_bytes = box_bytes_u128(&src_shape, cfg.element_size);
    if array_bytes == 0 {
        return Ok(TwoStageRechunkPlan {
            stage_count: 1,
            source_shape: src_shape,
            target_shape: dst_shape,
            order,
            source_read_block: clamped_src,
            intermediate_chunks: clamped_dst.clone(),
            target_chunks: clamped_dst,
            estimated_peak_bytes: 0,
            estimated_spill_bytes: 0,
            read_amplification: 0.0,
            write_amplification: 0.0,
            total_io_ops: 0,
            base_plan,
        });
    }

    // Single-stage frontier covers aligned multiples of both source and target chunks.
    let single_block: Vec<u64> = src_shape
        .iter()
        .zip(clamped_src.iter().zip(&target_in_src))
        .map(|(&s, (&sc, &tc))| lcm_u64_capped(sc, tc, s))
        .collect();
    let single_ws = box_bytes_u128(&single_block, cfg.element_size);
    let needs_transpose = order.iter().enumerate().any(|(i, &ax)| i != ax);
    // Account for transpose scratch buffer when axes are permuted.
    let single_peak = if needs_transpose {
        single_ws.saturating_mul(2)
    } else {
        single_ws
    };

    if single_peak <= cfg.max_mem_bytes {
        return Ok(TwoStageRechunkPlan {
            stage_count: 1,
            source_shape: src_shape,
            target_shape: dst_shape,
            order,
            source_read_block: single_block,
            intermediate_chunks: clamped_dst.clone(),
            target_chunks: clamped_dst,
            estimated_peak_bytes: single_peak,
            estimated_spill_bytes: 0,
            read_amplification: 1.0,
            write_amplification: 1.0,
            total_io_ops: base_plan.total_io_ops,
            base_plan,
        });
    }

    // Two-stage out-of-core plan:
    // Stage 1 reads bounded source blocks (each <= max_mem / 2 when transposing,
    // else <= max_mem) and scatters into intermediate uncompressed shard files
    // in target axis order. Each shard fits completely in memory during Stage 2.
    let stage_mem = if needs_transpose {
        (cfg.max_mem_bytes / 2).max(u128::from(elem_u64))
    } else {
        cfg.max_mem_bytes
    };

    let src_block = choose_bounded_box(&src_shape, &clamped_src, cfg.element_size, stage_mem)?;
    let inter_chunks = choose_intermediate_shard(
        &dst_shape,
        &clamped_dst,
        cfg.element_size,
        cfg.max_mem_bytes,
    )?;

    let peak_stage1 = {
        let ws = box_bytes_u128(&src_block, cfg.element_size);
        if needs_transpose {
            ws.saturating_mul(2)
        } else {
            ws
        }
    };
    let peak_stage2 = box_bytes_u128(&inter_chunks, cfg.element_size);
    let peak = peak_stage1.max(peak_stage2);
    // Overflow-safe grid helper retained for future cost weighting.
    if peak > cfg.max_mem_bytes {
        return Err(OpsError::InsufficientMemoryBudget {
            context: "two-stage rechunking shard".into(),
            budget_bytes: cfg.max_mem_bytes,
            required_bytes: peak,
        });
    }

    let est_spill_raw = array_bytes;
    let read_amp = 2.0;
    let write_amp = 2.0;

    Ok(TwoStageRechunkPlan {
        stage_count: 2,
        source_shape: src_shape,
        target_shape: dst_shape,
        order,
        source_read_block: src_block,
        intermediate_chunks: inter_chunks,
        target_chunks: clamped_dst,
        estimated_peak_bytes: peak,
        estimated_spill_bytes: est_spill_raw,
        read_amplification: read_amp,
        write_amplification: write_amp,
        total_io_ops: base_plan.total_io_ops,
        base_plan,
    })
}

fn choose_bounded_box(
    shape: &[u64],
    preferred: &[u64],
    elem_size: usize,
    budget: u128,
) -> Result<Vec<u64>> {
    let mut box_dims: Vec<u64> = shape
        .iter()
        .zip(preferred)
        .map(|(&s, &p)| p.clamp(1, s.max(1)))
        .collect();
    if box_bytes_u128(&box_dims, elem_size) <= budget {
        // Greedily grow along trailing axes first while staying within budget.
        for d in (0..box_dims.len()).rev() {
            let cap = shape[d].max(1);
            let step = preferred[d].max(1);
            while box_dims[d] < cap {
                let next = box_dims[d].saturating_add(step).min(cap);
                let prev = box_dims[d];
                box_dims[d] = next;
                if box_bytes_u128(&box_dims, elem_size) > budget {
                    box_dims[d] = prev;
                    break;
                }
            }
        }
        return Ok(box_dims);
    }
    // Shrink largest dimensions until a single box fits inside `budget`.
    while box_bytes_u128(&box_dims, elem_size) > budget {
        let Some((idx, _)) = box_dims
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 1)
            .max_by_key(|(_, &v)| v)
        else {
            break;
        };
        box_dims[idx] = (box_dims[idx] / 2).max(1);
    }
    if box_bytes_u128(&box_dims, elem_size) > budget {
        return Err(OpsError::InsufficientMemoryBudget {
            context: "single source element".into(),
            budget_bytes: budget,
            required_bytes: box_bytes_u128(&box_dims, elem_size),
        });
    }
    Ok(box_dims)
}

fn choose_intermediate_shard(
    dst_shape: &[u64],
    target_chunks: &[u64],
    elem_size: usize,
    budget: u128,
) -> Result<Vec<u64>> {
    // Prefer whole multiples of `target_chunks` fitting inside `budget` so Stage 2
    // writes complete target chunks without cross-shard read-modify-write.
    let mut shard: Vec<u64> = dst_shape
        .iter()
        .zip(target_chunks)
        .map(|(&s, &tc)| tc.clamp(1, s.max(1)))
        .collect();
    if box_bytes_u128(&shard, elem_size) <= budget {
        for d in 0..shard.len() {
            let cap = dst_shape[d].max(1);
            let step = target_chunks[d].max(1);
            while shard[d] < cap {
                let next = shard[d].saturating_add(step).min(cap);
                let prev = shard[d];
                shard[d] = next;
                if box_bytes_u128(&shard, elem_size) > budget {
                    shard[d] = prev;
                    break;
                }
            }
        }
        return Ok(shard);
    }
    choose_bounded_box(dst_shape, target_chunks, elem_size, budget)
}

/// Options for [`rechunk_netcdf`] and [`transpose_netcdf`].
#[derive(Debug, Clone)]
pub struct RechunkOptions {
    pub variable_chunks: BTreeMap<String, Vec<u64>>,
    pub default_chunks: Option<Vec<u64>>,
    pub transpose: BTreeMap<String, Vec<usize>>,
    pub deflate_level: Option<u8>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub max_mem_bytes: Option<u128>,
    /// Explicit staging directory required whenever a two-stage spill plan is chosen.
    pub temp_dir: Option<PathBuf>,
    pub format: Option<NcWriteFormat>,
    pub jobs: Option<usize>,
    pub dry_run: bool,
    pub compression_ratio_hint: f64,
}

impl Default for RechunkOptions {
    fn default() -> Self {
        Self {
            variable_chunks: BTreeMap::new(),
            default_chunks: None,
            transpose: BTreeMap::new(),
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            max_mem_bytes: None,
            temp_dir: None,
            format: None,
            jobs: None,
            dry_run: false,
            compression_ratio_hint: 1.0,
        }
    }
}

/// Report returned by [`rechunk_netcdf`] and [`transpose_netcdf`].
#[derive(Debug, Clone)]
pub struct RechunkReport {
    pub dry_run: bool,
    pub output_path: Option<PathBuf>,
    pub plans: BTreeMap<String, TwoStageRechunkPlan>,
    pub spill_files_created: usize,
    pub max_stage_count: usize,
}

impl RechunkReport {
    /// Serialize the report to RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        let mut first = true;
        field_bool(&mut out, &mut first, "dry_run", self.dry_run);
        field_usize(
            &mut out,
            &mut first,
            "spill_files_created",
            self.spill_files_created,
        );
        field_usize(
            &mut out,
            &mut first,
            "max_stage_count",
            self.max_stage_count,
        );
        sep(&mut out, &mut first);
        push_str(&mut out, "plans");
        out.push_str(":{");
        let mut pf = true;
        for (name, plan) in &self.plans {
            key(&mut out, &mut pf, name);
            out.push_str(&plan.to_json());
        }
        out.push('}');
        out.push('}');
        out
    }
}

/// RAII owner guaranteeing all staging shard files are removed on drop or error.
struct TempSpillGuard {
    files: Vec<PathBuf>,
}

impl TempSpillGuard {
    fn new() -> Self {
        Self { files: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) {
        self.files.push(path);
    }

    fn count(&self) -> usize {
        self.files.len()
    }
}

impl Drop for TempSpillGuard {
    fn drop(&mut self) {
        for p in &self.files {
            let _ = fs::remove_file(p);
        }
    }
}

fn build_rechunk_filters(opts: &RechunkOptions, elem_size: usize) -> Vec<FilterDescription> {
    let mut out = Vec::new();
    if opts.shuffle {
        out.push(FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![u32::try_from(elem_size.max(1)).unwrap_or(1)],
        });
    }
    if let Some(level) = opts.deflate_level {
        if level > 0 {
            out.push(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![u32::from(level.min(9))],
            });
        }
    }
    if opts.fletcher32 {
        out.push(FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        });
    }
    out
}

fn resolve_budget_bytes(explicit: Option<u128>) -> u128 {
    if let Some(b) = explicit {
        return b;
    }
    let info = probe_system_memory();
    u128::from(info.available_bytes / 4).max(64 * 1024 * 1024)
}

#[derive(Debug, Clone)]
struct RechunkVarMeta {
    rel_path: String,
    group_path: String,
    var: NcVariable,
    src_dim_paths: Vec<String>,
    src_chunks: Vec<u64>,
    plan: TwoStageRechunkPlan,
}

/// Rechunk and/or transpose variables in `input`, writing atomically to `output`.
pub fn rechunk_netcdf(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    opts: &RechunkOptions,
) -> Result<RechunkReport> {
    rechunk_with_hook(input.as_ref(), output.as_ref(), opts, None)
}

/// Transpose variables according to `var_orders` (`dest_axis -> src_axis`) with optional rechunking.
pub fn transpose_netcdf(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    var_orders: BTreeMap<String, Vec<usize>>,
    mut opts: RechunkOptions,
) -> Result<RechunkReport> {
    opts.transpose = var_orders;
    rechunk_netcdf(input, output, &opts)
}

type StageHook<'a> = &'a (dyn Fn(&str) -> Result<()> + Sync);

/// Internal entry point allowing tests to inject a fault after Stage 1 spill writes.
pub(crate) fn rechunk_with_hook(
    input: &Path,
    output: &Path,
    opts: &RechunkOptions,
    after_stage1_hook: Option<StageHook<'_>>,
) -> Result<RechunkReport> {
    run_with_threads(opts.jobs, || {
        rechunk_inner(input, output, opts, after_stage1_hook)
    })
}

fn rechunk_inner(
    input: &Path,
    output: &Path,
    opts: &RechunkOptions,
    after_stage1_hook: Option<StageHook<'_>>,
) -> Result<RechunkReport> {
    let nc = NcFile::open(input)?;
    let src_fmt = nc.format();
    let h5 = if is_classic_format(src_fmt) {
        None
    } else {
        Some(Hdf5File::open(input)?)
    };
    let root = nc.root_group()?;

    let mut groups = Vec::new();
    collect_groups(root, "", &mut groups);
    let mut dims: Vec<(String, u64, bool)> = Vec::new();
    let mut dim_names = BTreeSet::new();
    for (gp, grp) in &groups {
        let norm_gp = normalize_rel_path(gp);
        for d in &grp.dimensions {
            let p = join_path(&norm_gp, &d.name);
            dim_names.insert(p.clone());
            dims.push((p, d.size, d.is_unlimited));
        }
    }

    let max_mem = resolve_budget_bytes(opts.max_mem_bytes);
    let mut var_metas = Vec::new();
    let mut plans = BTreeMap::new();
    let mut max_stage_count = 1usize;

    for (gp, grp) in &groups {
        let norm_gp = normalize_rel_path(gp);
        for v in &grp.variables {
            let rel_path = join_path(&norm_gp, &v.name);
            let leaf = split_parent_leaf(&rel_path).1;
            let src_dim_paths: Vec<String> = v
                .dimensions()
                .iter()
                .map(|d| {
                    let local = join_path(&norm_gp, &d.name);
                    if dim_names.contains(&local) {
                        local
                    } else {
                        d.name.clone()
                    }
                })
                .collect();
            let shape = v.shape();
            let elem_sz = v.dtype.size().unwrap_or(1);
            let src_chunks = h5
                .as_ref()
                .and_then(|f| f.dataset(&h5_path(&rel_path)).ok())
                .and_then(|ds| ds.chunk_shape().map(|c| c.to_vec()))
                .unwrap_or_else(|| shape.iter().map(|&s| s.max(1)).collect());
            let order = opts
                .transpose
                .get(&rel_path)
                .or_else(|| opts.transpose.get(leaf))
                .cloned();
            let dst_shape: Vec<u64> = match &order {
                Some(o) => {
                    validate_permutation(o, shape.len())?;
                    o.iter().map(|&ax| shape[ax]).collect()
                }
                None => shape.clone(),
            };
            let target_chunks = opts
                .variable_chunks
                .get(&rel_path)
                .or_else(|| opts.variable_chunks.get(leaf))
                .or(opts.default_chunks.as_ref())
                .cloned()
                .unwrap_or_else(|| {
                    if let Some(ref o) = order {
                        o.iter().map(|&ax| src_chunks[ax]).collect()
                    } else {
                        src_chunks.clone()
                    }
                });
            let plan = if shape.is_empty() {
                let mut cfg = TwoStageRechunkConfig::new(vec![], vec![], vec![], elem_sz, max_mem);
                cfg.compression_ratio_hint = opts.compression_ratio_hint;
                plan_two_stage_rechunk(&cfg)?
            } else {
                let target_clamped: Vec<u64> = target_chunks
                    .iter()
                    .zip(&dst_shape)
                    .map(|(&c, &s)| if s == 0 { c } else { c.min(s) })
                    .collect();
                let mut cfg = TwoStageRechunkConfig::new(
                    shape.clone(),
                    src_chunks.clone(),
                    target_clamped,
                    elem_sz,
                    max_mem,
                );
                cfg.order = order;
                cfg.compression_ratio_hint = opts.compression_ratio_hint;
                plan_two_stage_rechunk(&cfg)?
            };
            max_stage_count = max_stage_count.max(plan.stage_count);
            plans.insert(rel_path.clone(), plan.clone());
            var_metas.push(RechunkVarMeta {
                rel_path,
                group_path: norm_gp.clone(),
                var: v.clone(),
                src_dim_paths,
                src_chunks,
                plan,
            });
        }
    }

    if opts.dry_run {
        return Ok(RechunkReport {
            dry_run: true,
            output_path: None,
            plans,
            spill_files_created: 0,
            max_stage_count,
        });
    }

    if max_stage_count > 1 && opts.temp_dir.is_none() {
        return Err(OpsError::MissingTempDir);
    }

    let target_fmt = opts.format.unwrap_or_else(|| nc_format_to_write(src_fmt));
    let effective_fmt = match target_fmt {
        NcWriteFormat::AutoClassic => NcFormat::Cdf5,
        NcWriteFormat::Classic => NcFormat::Classic,
        NcWriteFormat::Offset64 => NcFormat::Offset64,
        NcWriteFormat::Cdf5 => NcFormat::Cdf5,
        NcWriteFormat::Nc4 => NcFormat::Nc4,
        NcWriteFormat::Nc4Classic => NcFormat::Nc4Classic,
    };

    let mut spill_guard = TempSpillGuard::new();

    if is_nc4_write_format(target_fmt) {
        let res = atomic_write_file(output, |writer| {
            let mut sb = Nc4SinkBuilder::new(effective_fmt);
            sb.root_attrs = root.attributes.clone();
            sb.group_attrs = groups
                .iter()
                .filter(|(gp, _)| gp != "/")
                .map(|(gp, g)| (normalize_rel_path(gp), g.attributes.clone()))
                .collect();
            let mut dim_ids = BTreeMap::new();
            for (name, size, unlim) in &dims {
                dim_ids.insert(name.clone(), sb.add_dim(name, *size, *unlim));
            }
            for vm in &var_metas {
                let dst_dims: Vec<usize> = vm
                    .plan
                    .order
                    .iter()
                    .map(|&ax| dim_ids[&vm.src_dim_paths[ax]])
                    .collect();
                let elem_sz = vm.var.dtype.size().unwrap_or(1);
                let fill_value = extract_fill_bytes_le(&vm.var.attributes, &vm.var.dtype, elem_sz)
                    .or_else(|| default_fill_bytes_le(&vm.var.dtype));
                let chunk_shape = if vm.plan.target_shape.is_empty() {
                    None
                } else {
                    Some(vm.plan.target_chunks.clone())
                };
                let filters = if chunk_shape.is_some() {
                    let built = build_rechunk_filters(opts, elem_sz);
                    if built.is_empty() {
                        h5.as_ref()
                            .and_then(|f| f.dataset(&h5_path(&vm.rel_path)).ok())
                            .map(|ds| ds.filters().to_vec())
                            .unwrap_or_default()
                    } else {
                        built
                    }
                } else {
                    Vec::new()
                };
                let _ = vm.group_path.len();
                let _ = vm.src_chunks.len();
                sb.add_var(SinkVar {
                    path: vm.rel_path.clone(),
                    datatype: nc_type_to_h5(&vm.var.dtype)?,
                    dims: dst_dims,
                    shape: vm.plan.target_shape.clone(),
                    chunk_shape,
                    filters,
                    fill_value,
                    fill_time: None,
                    attributes: vm.var.attributes.clone(),
                });
            }
            let mut sink = sb.create(writer)?;
            for (vidx, vm) in var_metas.iter().enumerate() {
                execute_var_rechunk(
                    &nc,
                    vm,
                    opts.temp_dir.as_deref(),
                    &mut spill_guard,
                    after_stage1_hook,
                    |origin, box_shape, bytes| {
                        if sink.chunk_shape(vidx).is_some() {
                            sink.write_slab(vidx, origin, box_shape, bytes)
                        } else {
                            sink.write_contiguous_at(vidx, 0, bytes)
                        }
                    },
                )?;
            }
            let _ = sink.finish()?;
            Ok(())
        });
        let spill_count = spill_guard.count();
        drop(spill_guard);
        res?;
        return Ok(RechunkReport {
            dry_run: false,
            output_path: Some(output.to_path_buf()),
            plans,
            spill_files_created: spill_count,
            max_stage_count,
        });
    }

    // Classic output path.
    let res = atomic_write_file(output, |writer| {
        let mut schema = StreamingNcSchema::new();
        let mut dim_ids = BTreeMap::new();
        for (name, size, unlim) in &dims {
            let id = if *unlim {
                schema.add_unlimited_dimension(name)?
            } else {
                schema.add_dimension(name, *size)?
            };
            dim_ids.insert(name.clone(), id);
        }
        for attr in &root.attributes {
            let _ = schema.add_attribute(&attr.name, attr.value.clone());
        }
        let mut var_ids = Vec::with_capacity(var_metas.len());
        for vm in &var_metas {
            let dst_dims: Vec<_> = vm
                .plan
                .order
                .iter()
                .map(|&ax| dim_ids[&vm.src_dim_paths[ax]])
                .collect();
            let vid = schema_add_variable(&mut schema, &vm.rel_path, &vm.var.dtype, &dst_dims)?;
            apply_classic_fill_attr(&mut schema, vid, &vm.var.attributes, &vm.var.dtype)?;
            for attr in &vm.var.attributes {
                if attr.name != "_FillValue" {
                    let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                }
            }
            var_ids.push(vid);
        }
        let mut sw =
            StreamingNetcdfWriter::create(writer, schema, NcWriteOptions { format: target_fmt })?;
        for (vidx, vm) in var_metas.iter().enumerate() {
            execute_var_rechunk(
                &nc,
                vm,
                opts.temp_dir.as_deref(),
                &mut spill_guard,
                after_stage1_hook,
                |origin, box_shape, bytes| {
                    classic_write_slab_bytes(
                        &mut sw,
                        var_ids[vidx],
                        &vm.var.dtype,
                        origin,
                        box_shape,
                        bytes,
                    )
                },
            )?;
        }
        let _ = sw.finish()?;
        Ok(())
    });
    let spill_count = spill_guard.count();
    drop(spill_guard);
    res?;

    Ok(RechunkReport {
        dry_run: false,
        output_path: Some(output.to_path_buf()),
        plans,
        spill_files_created: spill_count,
        max_stage_count,
    })
}

fn execute_var_rechunk(
    nc: &NcFile,
    vm: &RechunkVarMeta,
    temp_dir: Option<&Path>,
    spill_guard: &mut TempSpillGuard,
    after_stage1_hook: Option<StageHook<'_>>,
    mut emit_slab: impl FnMut(&[u64], &[u64], &[u8]) -> Result<()>,
) -> Result<()> {
    let plan = &vm.plan;
    let rank = plan.source_shape.len();
    if rank == 0 {
        let sel = netcdf_core::NcSliceInfo {
            selections: Vec::new(),
        };
        let bytes = read_var_slab_bytes_le(nc, &vm.rel_path, &vm.var.dtype, &sel)?;
        return emit_slab(&[], &[], &bytes);
    }
    if plan.source_shape.contains(&0) {
        return Ok(());
    }
    let elem_sz = vm.var.dtype.size().unwrap_or(1);

    if plan.stage_count == 1 {
        let grid: Vec<u64> = plan
            .source_shape
            .iter()
            .zip(&plan.source_read_block)
            .map(|(&s, &b)| s.div_ceil(b))
            .collect();
        let mut blk_idx = vec![0u64; rank];
        loop {
            let src_origin: Vec<u64> = blk_idx
                .iter()
                .zip(&plan.source_read_block)
                .map(|(&i, &b)| i.saturating_mul(b))
                .collect();
            let src_box: Vec<u64> = src_origin
                .iter()
                .zip(plan.source_read_block.iter().zip(&plan.source_shape))
                .map(|(&o, (&b, &s))| b.min(s.saturating_sub(o)))
                .collect();
            let sel = slice_for_box(&src_origin, &src_box)?;
            let raw = read_var_slab_bytes_le(nc, &vm.rel_path, &vm.var.dtype, &sel)?;
            let transposed = transpose_bytes(&raw, &src_box, &plan.order, elem_sz)?;
            let dst_origin: Vec<u64> = plan.order.iter().map(|&ax| src_origin[ax]).collect();
            let dst_box: Vec<u64> = plan.order.iter().map(|&ax| src_box[ax]).collect();
            emit_slab(&dst_origin, &dst_box, &transposed)?;
            if !increment_coords(&mut blk_idx, &grid) {
                break;
            }
        }
        return Ok(());
    }

    // Two-stage out-of-core spill path.
    let dir = temp_dir.ok_or(OpsError::MissingTempDir)?;
    fs::create_dir_all(dir)?;

    let shard_dims = &plan.intermediate_chunks;
    let shard_grid: Vec<u64> = plan
        .target_shape
        .iter()
        .zip(shard_dims)
        .map(|(&s, &c)| s.div_ceil(c))
        .collect();
    let shard_total = usize::try_from(checked_product_u64(&shard_grid)?)
        .map_err(|_| OpsError::InvalidOption("shard count exceeds usize".into()))?;

    // Allocate one flat raw shard file per intermediate tile in target axis order.
    let mut shard_paths = Vec::with_capacity(shard_total);
    let mut shard_shapes = Vec::with_capacity(shard_total);
    let mut shard_origins = Vec::with_capacity(shard_total);
    let mut sc = vec![0u64; rank];
    loop {
        let orig: Vec<u64> = sc
            .iter()
            .zip(shard_dims)
            .map(|(&i, &c)| i.saturating_mul(c))
            .collect();
        let shp: Vec<u64> = orig
            .iter()
            .zip(shard_dims.iter().zip(&plan.target_shape))
            .map(|(&o, (&c, &s))| c.min(s.saturating_sub(o)))
            .collect();
        let byte_len = checked_bytes_usize(&shp, elem_sz)?;
        let spath = unique_temp_path(dir, "ncops_shard", ".bin");
        let f = File::create(&spath)?;
        f.set_len(u64::try_from(byte_len).unwrap_or(0))?;
        drop(f);
        spill_guard.track(spath.clone());
        shard_paths.push(spath);
        shard_shapes.push(shp);
        shard_origins.push(orig);
        if !increment_coords(&mut sc, &shard_grid) {
            break;
        }
    }

    // Stage 1: read each source block once, transpose, scatter sub-boxes into shard files.
    let src_grid: Vec<u64> = plan
        .source_shape
        .iter()
        .zip(&plan.source_read_block)
        .map(|(&s, &b)| s.div_ceil(b))
        .collect();
    let shard_strides = crate::common::row_major_strides(&shard_grid)?;
    let mut blk_idx = vec![0u64; rank];
    loop {
        let src_origin: Vec<u64> = blk_idx
            .iter()
            .zip(&plan.source_read_block)
            .map(|(&i, &b)| i.saturating_mul(b))
            .collect();
        let src_box: Vec<u64> = src_origin
            .iter()
            .zip(plan.source_read_block.iter().zip(&plan.source_shape))
            .map(|(&o, (&b, &s))| b.min(s.saturating_sub(o)))
            .collect();
        let sel = slice_for_box(&src_origin, &src_box)?;
        let raw = read_var_slab_bytes_le(nc, &vm.rel_path, &vm.var.dtype, &sel)?;
        let transposed = transpose_bytes(&raw, &src_box, &plan.order, elem_sz)?;
        let dst_origin: Vec<u64> = plan.order.iter().map(|&ax| src_origin[ax]).collect();
        let dst_box: Vec<u64> = plan.order.iter().map(|&ax| src_box[ax]).collect();

        // Enumerate every shard overlapped by [dst_origin, dst_origin + dst_box).
        let first_sh: Vec<u64> = dst_origin
            .iter()
            .zip(shard_dims)
            .map(|(&o, &c)| o / c)
            .collect();
        let last_sh: Vec<u64> = dst_origin
            .iter()
            .zip(dst_box.iter().zip(shard_dims))
            .map(|(&o, (&len, &c))| (o.saturating_add(len).saturating_sub(1)) / c)
            .collect();
        let span_extents: Vec<u64> = first_sh
            .iter()
            .zip(&last_sh)
            .map(|(&a, &b)| b.saturating_sub(a).saturating_add(1))
            .collect();
        let mut rel = vec![0u64; rank];
        loop {
            let mut lin = 0u64;
            let mut inter_start = vec![0u64; rank];
            let mut inter_box = vec![0u64; rank];
            for d in 0..rank {
                let s_coord = first_sh[d].saturating_add(rel[d]);
                lin = lin.saturating_add(s_coord.saturating_mul(shard_strides[d]));
                let sh_lo = s_coord.saturating_mul(shard_dims[d]);
                let sh_hi = sh_lo
                    .saturating_add(shard_dims[d])
                    .min(plan.target_shape[d]);
                let blk_lo = dst_origin[d];
                let blk_hi = blk_lo.saturating_add(dst_box[d]);
                inter_start[d] = sh_lo.max(blk_lo);
                inter_box[d] = sh_hi.min(blk_hi).saturating_sub(inter_start[d]);
            }
            let lin_idx = usize::try_from(lin)
                .map_err(|_| OpsError::InvalidOption("shard index exceeds usize".into()))?;
            let sub_src_off: Vec<u64> = inter_start
                .iter()
                .zip(&dst_origin)
                .map(|(&a, &b)| a.saturating_sub(b))
                .collect();
            let sub_dst_off: Vec<u64> = inter_start
                .iter()
                .zip(&shard_origins[lin_idx])
                .map(|(&a, &b)| a.saturating_sub(b))
                .collect();
            let sub_bytes = extract_box(&transposed, &dst_box, &sub_src_off, &inter_box, elem_sz)?;
            write_sub_box_to_file(
                &shard_paths[lin_idx],
                &shard_shapes[lin_idx],
                &sub_dst_off,
                &inter_box,
                &sub_bytes,
                elem_sz,
            )?;
            if !increment_coords(&mut rel, &span_extents) {
                break;
            }
        }
        if !increment_coords(&mut blk_idx, &src_grid) {
            break;
        }
    }

    if let Some(hook) = after_stage1_hook {
        hook(&vm.rel_path)?;
    }

    // Stage 2: stream each shard sequentially into the final target output.
    for idx in 0..shard_total {
        let shp = &shard_shapes[idx];
        let orig = &shard_origins[idx];
        let expected_len = checked_bytes_usize(shp, elem_sz)?;
        let mut buf = vec![0u8; expected_len];
        let mut f = File::open(&shard_paths[idx])?;
        f.read_exact(&mut buf)?;
        drop(f);
        emit_slab(orig, shp, &buf)?;
        // Release shard immediately as soon as emitted.
        let _ = fs::remove_file(&shard_paths[idx]);
    }

    Ok(())
}

fn write_sub_box_to_file(
    path: &Path,
    file_shape: &[u64],
    dst_origin: &[u64],
    box_shape: &[u64],
    src_bytes: &[u8],
    elem_sz: usize,
) -> Result<()> {
    let rank = file_shape.len();
    if box_shape.contains(&0) {
        return Ok(());
    }
    let mut file = fs::OpenOptions::new().read(true).write(true).open(path)?;
    if dst_origin.iter().all(|&o| o == 0) && box_shape == file_shape {
        file.seek(SeekFrom::Start(0))?;
        file.write_all(src_bytes)?;
        return Ok(());
    }
    let last_len = usize::try_from(box_shape[rank - 1])
        .map_err(|_| OpsError::InvalidOption("row length exceeds usize".into()))?;
    let row_bytes = last_len.saturating_mul(elem_sz);
    let src_strides = crate::common::row_major_strides(box_shape)?;
    let dst_strides = crate::common::row_major_strides(file_shape)?;
    let outer_dims = &box_shape[..rank - 1];
    let outer_count = usize::try_from(checked_product_u64(outer_dims)?)
        .map_err(|_| OpsError::InvalidOption("outer count exceeds usize".into()))?;
    let mut coords = vec![0u64; rank - 1];
    for _ in 0..outer_count {
        let mut s_elem = 0u64;
        let mut d_elem = dst_origin[rank - 1].saturating_mul(dst_strides[rank - 1]);
        for d in 0..(rank - 1) {
            s_elem = s_elem.saturating_add(coords[d].saturating_mul(src_strides[d]));
            d_elem = d_elem.saturating_add(
                dst_origin[d]
                    .saturating_add(coords[d])
                    .saturating_mul(dst_strides[d]),
            );
        }
        let s_off = usize::try_from(s_elem)
            .map_err(|_| OpsError::InvalidOption("src offset exceeds usize".into()))?
            .saturating_mul(elem_sz);
        let d_off = d_elem.saturating_mul(u64::try_from(elem_sz).unwrap_or(1));
        file.seek(SeekFrom::Start(d_off))?;
        if let Some(row) = src_bytes.get(s_off..s_off.saturating_add(row_bytes)) {
            file.write_all(row)?;
        }
        let _ = increment_coords(&mut coords, outer_dims);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use netcdf_writer::NcFileBuilder;
    use tempfile::TempDir;

    #[test]
    fn spill_files_cleaned_up_on_injected_error() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src.nc");
        let dst = dir.path().join("dst.nc");
        let spill = dir.path().join("spill");
        fs::create_dir_all(&spill).unwrap();

        let mut b = NcFileBuilder::new();
        let t = b.add_dimension("time", 16).unwrap();
        let y = b.add_dimension("lat", 16).unwrap();
        let x = b.add_dimension("lon", 16).unwrap();
        let v = b.add_variable::<f32>("field", &[t, y, x]).unwrap();
        b.set_variable_chunking(v, vec![1, 16, 16]).unwrap();
        let data: Vec<f32> = (0..(16 * 16 * 16)).map(|i| i as f32).collect();
        b.write_variable(v, &data).unwrap();
        b.write(
            fs::File::create(&src).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();

        let mut opts = RechunkOptions::default();
        opts.variable_chunks.insert("field".into(), vec![16, 4, 4]);
        opts.max_mem_bytes = Some(4096);
        opts.temp_dir = Some(spill.clone());

        let hook = |_var: &str| Err(OpsError::InvalidOption("injected failure".into()));
        assert!(rechunk_with_hook(&src, &dst, &opts, Some(&hook)).is_err());
        assert!(!dst.exists());
        assert_eq!(fs::read_dir(&spill).unwrap().count(), 0);
    }
}
