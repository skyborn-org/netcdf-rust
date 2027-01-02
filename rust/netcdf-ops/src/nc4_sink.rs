//! NetCDF-4 streaming HDF5 sink supporting raw chunk passthrough and dimension scales.

use std::io::{Seek, SeekFrom, Write};

/// Combined `Write + Seek` object-safe trait used to keep [`Nc4Sink`]
/// single-monomorphized across file and in-memory sinks.
pub(crate) trait WriteSeek: Write + Seek {}
impl<T: Write + Seek + ?Sized> WriteSeek for T {}

/// Thin borrowed wrapper over `&mut dyn WriteSeek` implementing `Write + Seek`.
pub(crate) struct DynWriteSeek<'a>(&'a mut dyn WriteSeek);

impl Write for DynWriteSeek<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl Seek for DynWriteSeek<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

use hdf5_core::{Datatype, FillTime, FilterDescription, UNLIMITED};
use hdf5_writer::{
    AttributeBuilder, DeflateProfile, FileSpaceStrategy, GroupAttributeBuilder,
    StreamingDatasetDef, StreamingDatasetId, StreamingHdf5Writer, WriteOptions,
};
use netcdf_core::{NcAttribute, NcFormat};

use crate::common::{copy_user_attrs, nc_attr_to_h5, split_parent_leaf};
use crate::{OpsError, Result};

/// Dimension specification for [`Nc4SinkBuilder`].
#[derive(Debug, Clone)]
pub(crate) struct SinkDim {
    pub(crate) path: String,
    pub(crate) size: u64,
    pub(crate) is_unlimited: bool,
}

/// Variable specification for [`Nc4SinkBuilder`].
#[derive(Debug, Clone)]
pub(crate) struct SinkVar {
    pub(crate) path: String,
    pub(crate) datatype: Datatype,
    pub(crate) dims: Vec<usize>,
    pub(crate) shape: Vec<u64>,
    pub(crate) chunk_shape: Option<Vec<u64>>,
    pub(crate) filters: Vec<FilterDescription>,
    pub(crate) fill_value: Option<Vec<u8>>,
    pub(crate) fill_time: Option<FillTime>,
    pub(crate) attributes: Vec<NcAttribute>,
}

/// Builder producing a NetCDF-4 compliant [`Nc4Sink`] backed by [`StreamingHdf5Writer`].
pub(crate) struct Nc4SinkBuilder {
    pub(crate) classic_model: bool,
    pub(crate) dims: Vec<SinkDim>,
    pub(crate) vars: Vec<SinkVar>,
    pub(crate) root_attrs: Vec<NcAttribute>,
    pub(crate) groups: Vec<String>,
    pub(crate) group_attrs: Vec<(String, Vec<NcAttribute>)>,
    pub(crate) file_space: FileSpaceStrategy,
    pub(crate) deflate_profile: DeflateProfile,
    var_deflate_profiles: std::collections::BTreeMap<usize, DeflateProfile>,
    raw_var_attrs: std::collections::BTreeMap<usize, Vec<AttributeBuilder>>,
}

impl Nc4SinkBuilder {
    pub(crate) fn new(format: NcFormat) -> Self {
        Self {
            classic_model: matches!(format, NcFormat::Nc4Classic),
            dims: Vec::new(),
            vars: Vec::new(),
            root_attrs: Vec::new(),
            groups: Vec::new(),
            group_attrs: Vec::new(),
            file_space: FileSpaceStrategy::Default,
            deflate_profile: DeflateProfile::default(),
            var_deflate_profiles: std::collections::BTreeMap::new(),
            raw_var_attrs: std::collections::BTreeMap::new(),
        }
    }

    pub(crate) fn add_var_raw_attr(&mut self, var_id: usize, attr: AttributeBuilder) {
        self.raw_var_attrs.entry(var_id).or_default().push(attr);
    }

    pub(crate) fn set_var_deflate_profile(&mut self, var_id: usize, profile: DeflateProfile) {
        self.var_deflate_profiles.insert(var_id, profile);
    }

    pub(crate) fn with_file_space(mut self, file_space: FileSpaceStrategy) -> Self {
        self.file_space = file_space;
        self
    }

    pub(crate) fn add_dim(
        &mut self,
        path: impl Into<String>,
        size: u64,
        is_unlimited: bool,
    ) -> usize {
        let id = self.dims.len();
        self.dims.push(SinkDim {
            path: path.into().trim_matches('/').to_string(),
            size,
            is_unlimited,
        });
        id
    }

    pub(crate) fn add_var(&mut self, var: SinkVar) -> usize {
        let id = self.vars.len();
        self.vars.push(var);
        id
    }

    pub(crate) fn create<'a, W: Write + Seek>(self, sink: &'a mut W) -> Result<Nc4Sink<'a>> {
        self.create_dyn(sink)
    }

    pub(crate) fn create_dyn<'a>(self, sink: &'a mut dyn WriteSeek) -> Result<Nc4Sink<'a>> {
        let mut root_attrs = Vec::new();
        if self.classic_model {
            root_attrs.push(AttributeBuilder::scalar("_nc3_strict", 1_i32)?);
        }
        for attr in &self.root_attrs {
            if attr.name == "_nc3_strict" || attr.name == "_NCProperties" {
                continue;
            }
            root_attrs.push(nc_attr_to_h5(attr)?);
        }

        let mut explicit_groups = std::collections::BTreeSet::new();
        for gp in &self.groups {
            let norm = gp.trim_matches('/');
            if !norm.is_empty() {
                explicit_groups.insert(norm.to_string());
            }
        }
        let mut group_attrs = Vec::new();
        for (gp, attrs) in &self.group_attrs {
            let norm = gp.trim_matches('/');
            if norm.is_empty() {
                continue;
            }
            explicit_groups.insert(norm.to_string());
            for attr in attrs {
                group_attrs.push(GroupAttributeBuilder::new(norm, nc_attr_to_h5(attr)?));
            }
        }
        if self.classic_model && !explicit_groups.is_empty() {
            return Err(OpsError::IncompatibleFormat {
                target: netcdf_writer::NcWriteFormat::Nc4Classic,
                reason: "nested groups require NetCDF-4".into(),
            });
        }

        // Identify which dimension each 1-D coordinate variable serves as scale.
        // Only 1-D variables matching `(parent, leaf)` qualify so a 2-D variable
        // (e.g. `lat(lat, lon)`) defined before `lat(lat)` cannot steal the slot.
        let mut dim_scale_path: Vec<Option<String>> = vec![None; self.dims.len()];
        let mut var_is_scale: Vec<Option<usize>> = vec![None; self.vars.len()];
        let mut h5_var_paths: Vec<String> = self.vars.iter().map(|v| v.path.clone()).collect();
        for (vidx, var) in self.vars.iter().enumerate() {
            if var.dims.len() != 1 {
                continue;
            }
            let (vparent, vleaf) = split_parent_leaf(&var.path);
            let first_dim = var.dims[0];
            let (dparent, dleaf) = split_parent_leaf(&self.dims[first_dim].path);
            if dparent == vparent && dleaf == vleaf && dim_scale_path[first_dim].is_none() {
                dim_scale_path[first_dim] = Some(var.path.clone());
                var_is_scale[vidx] = Some(first_dim);
            }
        }
        // Prefix non-coordinate variables that share a path with a dimension scale
        // so libnetcdf/HDF5 readers distinguish the dimension scale from the variable.
        let dim_paths: std::collections::BTreeSet<&str> =
            self.dims.iter().map(|d| d.path.as_str()).collect();
        for (vidx, var) in self.vars.iter().enumerate() {
            if var_is_scale[vidx].is_none() && dim_paths.contains(var.path.as_str()) {
                let (vparent, vleaf) = split_parent_leaf(&var.path);
                let prefixed = if vparent.is_empty() {
                    format!("_nc4_non_coord_{vleaf}")
                } else {
                    format!("{vparent}/_nc4_non_coord_{vleaf}")
                };
                h5_var_paths[vidx] = prefixed;
            }
        }

        // Build per-dimension reference lists pointing to datasets that use each dim.
        let mut ref_lists: Vec<Vec<(String, u32)>> = vec![Vec::new(); self.dims.len()];
        for (vidx, var) in self.vars.iter().enumerate() {
            if var_is_scale[vidx].is_some() && var.dims.len() == 1 {
                continue;
            }
            for (axis, &dim_id) in var.dims.iter().enumerate() {
                if var_is_scale[vidx] == Some(dim_id) {
                    continue;
                }
                let axis_u32 = u32::try_from(axis).unwrap_or(u32::MAX);
                ref_lists[dim_id].push((h5_var_paths[vidx].clone(), axis_u32));
            }
        }

        let mut defs = Vec::new();
        for (dim_id, dim) in self.dims.iter().enumerate() {
            if dim_scale_path[dim_id].is_some() {
                continue;
            }
            let (_, leaf) = split_parent_leaf(&dim.path);
            let ds_name = dim.path.clone();
            dim_scale_path[dim_id] = Some(ds_name.clone());
            let mut def = StreamingDatasetDef::typed::<i32>(&ds_name, vec![dim.size])
                .unallocated()
                .fill_time(FillTime::Never)
                .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
                .attribute(AttributeBuilder::fixed_string(
                    "NAME",
                    format!("This is a netCDF dimension but not a netCDF variable. {leaf}"),
                ))
                .attribute(AttributeBuilder::scalar(
                    "_Netcdf4Dimid",
                    i32::try_from(dim_id).unwrap_or(i32::MAX),
                )?);
            if dim.is_unlimited {
                let chunk_len = dim.size.clamp(1, 1024);
                def = def.max_shape(vec![UNLIMITED]).chunked(vec![chunk_len]);
            }
            if !ref_lists[dim_id].is_empty() {
                def = def.attribute(AttributeBuilder::object_reference_list(
                    "REFERENCE_LIST",
                    ref_lists[dim_id].clone(),
                ));
            }
            defs.push(def);
        }

        let mut var_names = Vec::with_capacity(self.vars.len());
        let mut var_shapes = Vec::with_capacity(self.vars.len());
        let mut var_chunk_shapes = Vec::with_capacity(self.vars.len());
        for (vidx, var) in self.vars.iter().enumerate() {
            let max_shape: Option<Vec<u64>> = if var.dims.iter().any(|&d| self.dims[d].is_unlimited)
            {
                Some(
                    var.dims
                        .iter()
                        .zip(&var.shape)
                        .map(|(&d, &s)| {
                            if self.dims[d].is_unlimited {
                                UNLIMITED
                            } else {
                                s
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
            let mut def = StreamingDatasetDef::new(
                &h5_var_paths[vidx],
                var.datatype.clone(),
                var.shape.clone(),
            );
            if let Some(ft) = var.fill_time {
                def = def.fill_time(ft);
            }
            if let Some(fv) = &var.fill_value {
                def = def.fill_value(fv.clone());
            }
            if let Some(ms) = max_shape {
                def = def.max_shape(ms);
            }
            let is_unlim: Vec<bool> = var
                .dims
                .iter()
                .map(|&d| self.dims[d].is_unlimited)
                .collect();
            let has_unlimited = is_unlim.iter().any(|&u| u);
            let elem_size = hdf5_writer::datatype_element_size(&var.datatype)?;
            let mut effective_filters = var.filters.clone();
            let effective_chunk = match &var.chunk_shape {
                Some(cs) => {
                    let clamped = crate::common::clamp_chunk_shape_to_fixed(
                        cs,
                        &var.shape,
                        &is_unlim,
                        !effective_filters.is_empty(),
                    );
                    if clamped.as_deref() != Some(cs.as_slice()) {
                        effective_filters = crate::common::refresh_filters_for_chunk_shape(
                            &effective_filters,
                            clamped.as_deref(),
                            elem_size,
                        )?;
                    }
                    clamped
                }
                None if !var.shape.is_empty() && (has_unlimited || !var.filters.is_empty()) => {
                    Some(crate::common::choose_default_nc4_chunk_shape(
                        &var.shape, &is_unlim, elem_size,
                    )?)
                }
                None => None,
            };
            if let Some(cs) = &effective_chunk {
                def = def.chunked(cs.clone());
            }
            for filter in &effective_filters {
                def = def.filter(filter.clone());
            }
            if let Some(&dp) = self.var_deflate_profiles.get(&vidx) {
                def = def.deflate_profile(dp);
            }

            if let Some(scale_dim) = var_is_scale[vidx] {
                let (_, dleaf) = split_parent_leaf(&self.dims[scale_dim].path);
                def = def
                    .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
                    .attribute(AttributeBuilder::fixed_string("NAME", dleaf))
                    .attribute(AttributeBuilder::scalar(
                        "_Netcdf4Dimid",
                        i32::try_from(scale_dim).unwrap_or(i32::MAX),
                    )?);
                if var.dims.len() > 1 {
                    let dim_ids: Vec<i32> = var
                        .dims
                        .iter()
                        .map(|&d| i32::try_from(d).unwrap_or(i32::MAX))
                        .collect();
                    def = def.attribute(AttributeBuilder::vector("_Netcdf4Coordinates", &dim_ids)?);
                }
                if !ref_lists[scale_dim].is_empty() {
                    def = def.attribute(AttributeBuilder::object_reference_list(
                        "REFERENCE_LIST",
                        ref_lists[scale_dim].clone(),
                    ));
                }
            } else {
                let scale_refs: Vec<Vec<String>> = var
                    .dims
                    .iter()
                    .map(|&d| dim_scale_path[d].clone().into_iter().collect::<Vec<_>>())
                    .collect();
                def = def.attribute(AttributeBuilder::vlen_object_references(
                    "DIMENSION_LIST",
                    scale_refs,
                ));
            }

            let raw_extras = self
                .raw_var_attrs
                .get(&vidx)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for attr in copy_user_attrs(&var.attributes) {
                if raw_extras.iter().any(|r| r.name() == attr.name) {
                    continue;
                }
                def = def.attribute(nc_attr_to_h5(&attr)?);
            }
            for raw_attr in raw_extras {
                def = def.attribute(raw_attr.clone());
            }

            var_names.push(h5_var_paths[vidx].clone());
            var_shapes.push(var.shape.clone());
            var_chunk_shapes.push(effective_chunk);
            defs.push(def);
        }

        let writer = StreamingHdf5Writer::create_with_groups(
            DynWriteSeek(sink),
            defs,
            root_attrs,
            group_attrs,
            explicit_groups.into_iter().collect(),
            WriteOptions::default()
                .with_file_space(self.file_space)
                .with_deflate_profile(self.deflate_profile),
        )?;

        let mut var_ids = Vec::with_capacity(var_names.len());
        for name in &var_names {
            let id = writer.dataset_id(name).ok_or_else(|| {
                OpsError::InvalidOption(format!("created dataset '{name}' missing from sink"))
            })?;
            var_ids.push(id);
        }

        Ok(Nc4Sink {
            writer,
            var_ids,
            var_shapes,
            var_chunk_shapes,
        })
    }
}

/// Active NetCDF-4 streaming HDF5 writer exposing raw-chunk and slab writes.
pub(crate) struct Nc4Sink<'a> {
    writer: StreamingHdf5Writer<DynWriteSeek<'a>>,
    var_ids: Vec<StreamingDatasetId>,
    var_shapes: Vec<Vec<u64>>,
    var_chunk_shapes: Vec<Option<Vec<u64>>>,
}

impl Nc4Sink<'_> {
    pub(crate) fn chunk_shape(&self, var_idx: usize) -> Option<&[u64]> {
        self.var_chunk_shapes
            .get(var_idx)
            .and_then(|o| o.as_deref())
    }

    pub(crate) fn shape(&self, var_idx: usize) -> &[u64] {
        self.var_shapes.get(var_idx).map_or(&[], Vec::as_slice)
    }

    /// Write an already-filtered raw chunk payload with its exact HDF5 `filter_mask`.
    pub(crate) fn write_raw_chunk(
        &mut self,
        var_idx: usize,
        chunk_coords: &[u64],
        filter_mask: u32,
        raw_bytes: &[u8],
    ) -> Result<()> {
        let id = self.var_ids[var_idx];
        self.writer
            .write_raw_chunk(id, chunk_coords, filter_mask, raw_bytes)?;
        Ok(())
    }

    /// Compress and write an unfiltered chunk payload in native little-endian order.
    pub(crate) fn write_chunk(
        &mut self,
        var_idx: usize,
        chunk_coords: &[u64],
        native_le_bytes: &[u8],
    ) -> Result<()> {
        let id = self.var_ids[var_idx];
        self.writer.write_chunk(id, chunk_coords, native_le_bytes)?;
        Ok(())
    }

    /// Stream an N-D hyperslab into a chunked dataset.
    pub(crate) fn write_slab(
        &mut self,
        var_idx: usize,
        origin: &[u64],
        slab_shape: &[u64],
        native_le_bytes: &[u8],
    ) -> Result<()> {
        let id = self.var_ids[var_idx];
        self.writer
            .write_slab(id, origin, slab_shape, native_le_bytes)?;
        Ok(())
    }

    /// Write bytes directly into a contiguous dataset at `byte_offset`.
    pub(crate) fn write_contiguous_at(
        &mut self,
        var_idx: usize,
        byte_offset: u64,
        native_le_bytes: &[u8],
    ) -> Result<()> {
        let id = self.var_ids[var_idx];
        self.writer
            .write_contiguous_at(id, byte_offset, native_le_bytes)?;
        Ok(())
    }

    /// Finalize B-tree indexes, headers, and superblock.
    pub(crate) fn finish(mut self) -> Result<()> {
        // Raw chunk and slab writes can expand unlimited datasets to chunk multiples;
        // restore each variable's declared logical shape before sealing headers.
        for (vidx, &id) in self.var_ids.iter().enumerate() {
            let expected = self.var_shapes[vidx].as_slice();
            if self.writer.current_shape(id)? != expected {
                self.writer.set_dataset_shape(id, expected)?;
            }
        }
        let _ = self.writer.finish()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_core::ByteOrder;
    use std::io::Cursor;

    #[test]
    fn two_dim_variable_before_one_dim_coord_preserves_dimension_scale() {
        let mut sb = Nc4SinkBuilder::new(NcFormat::Nc4);
        let lat = sb.add_dim("lat", 2, false);
        let lon = sb.add_dim("lon", 2, false);
        let f32_le = Datatype::FloatingPoint {
            size: 4,
            byte_order: ByteOrder::LittleEndian,
        };
        // Register 2-D `lat(lat, lon)` BEFORE 1-D coordinate `lat(lat)`.
        sb.add_var(SinkVar {
            path: "lat".into(),
            datatype: f32_le.clone(),
            dims: vec![lat, lon],
            shape: vec![2, 2],
            chunk_shape: None,
            filters: vec![],
            fill_value: None,
            fill_time: None,
            attributes: vec![],
        });
        sb.add_var(SinkVar {
            path: "lat".into(),
            datatype: f32_le,
            dims: vec![lat],
            shape: vec![2],
            chunk_shape: None,
            filters: vec![],
            fill_value: None,
            fill_time: None,
            attributes: vec![],
        });
        let mut buf = Cursor::new(Vec::new());
        let mut sink = sb.create(&mut buf).unwrap();
        let data2d: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let data1d: Vec<u8> = [10.0_f32, 20.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        sink.write_contiguous_at(0, 0, &data2d).unwrap();
        sink.write_contiguous_at(1, 0, &data1d).unwrap();
        let _ = sink.finish().unwrap();
        let bytes = buf.into_inner();
        let h5 = hdf5_reader::Hdf5File::from_bytes(&bytes).unwrap();
        let scale_ds = h5.dataset("/lat").unwrap();
        assert_eq!(scale_ds.shape(), &[2]);
        let non_coord_ds = h5.dataset("/_nc4_non_coord_lat").unwrap();
        assert_eq!(non_coord_ds.shape(), &[2, 2]);
    }

    #[test]
    fn bare_dimension_scales_remain_unallocated_in_nc4_sink() {
        let mut sb = Nc4SinkBuilder::new(NcFormat::Nc4);
        let time = sb.add_dim("time", 2, true);
        let spec_high = sb.add_dim("spec_high", 262_144, false);
        let f32_le = Datatype::FloatingPoint {
            size: 4,
            byte_order: ByteOrder::LittleEndian,
        };
        sb.add_var(SinkVar {
            path: "var_high".into(),
            datatype: f32_le,
            dims: vec![time, spec_high],
            shape: vec![2, 262_144],
            chunk_shape: Some(vec![1, 262_144]),
            filters: vec![FilterDescription {
                id: hdf5_core::FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            }],
            fill_value: None,
            fill_time: None,
            attributes: vec![],
        });
        let mut buf = Cursor::new(Vec::new());
        let mut sink = sb.create(&mut buf).unwrap();
        let zero_chunk = vec![0_u8; 262_144 * 4];
        for t in 0..2_u64 {
            sink.write_chunk(0, &[t, 0], &zero_chunk).unwrap();
        }
        sink.finish().unwrap();

        let bytes = buf.into_inner();
        // Eager allocation of `spec_high = 262_144` as contiguous i32 would exceed 1 MiB.
        assert!(
            bytes.len() < 65_536,
            "bare dimension scale bloated NetCDF-4 output to {} bytes",
            bytes.len()
        );

        let h5 = hdf5_reader::Hdf5File::from_bytes(&bytes).unwrap();
        let high_ds = h5.dataset("/spec_high").unwrap();
        assert_eq!(high_ds.shape(), &[262_144]);
        assert!(
            high_ds.contiguous_extent().is_none(),
            "fixed bare dimension scale must stay unallocated"
        );
        let high_manifest = high_ds.chunk_manifest().unwrap();
        assert_eq!(
            high_manifest.layout,
            hdf5_reader::ManifestLayout::Contiguous
        );
        assert!(high_manifest.chunks.is_empty());
        assert_eq!(
            high_ds.attribute("CLASS").unwrap().read_string().unwrap(),
            "DIMENSION_SCALE"
        );

        let time_ds = h5.dataset("/time").unwrap();
        assert_eq!(time_ds.shape(), &[2]);
        assert!(time_ds.contiguous_extent().is_none());
        let time_manifest = time_ds.chunk_manifest().unwrap();
        assert_eq!(time_manifest.layout, hdf5_reader::ManifestLayout::Chunked);
        assert!(time_manifest.chunks.is_empty());
        assert_eq!(
            time_ds.attribute("CLASS").unwrap().read_string().unwrap(),
            "DIMENSION_SCALE"
        );

        let nc = netcdf_reader::NcFile::from_bytes(&bytes).unwrap();
        let dims = nc.dimensions().unwrap();
        let time_dim = dims.iter().find(|d| d.name == "time").unwrap();
        assert_eq!(time_dim.size, 2);
        assert!(time_dim.is_unlimited);
        let high_dim = dims.iter().find(|d| d.name == "spec_high").unwrap();
        assert_eq!(high_dim.size, 262_144);
        assert!(!high_dim.is_unlimited);
        let got = nc.read_variable::<f32>("var_high").unwrap();
        assert_eq!(got.shape(), &[2, 262_144]);
        assert!(got.iter().all(|&v| v == 0.0));
    }
}
