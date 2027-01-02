#![cfg(feature = "netcdf4")]

use hdf5_reader::Hdf5File;
use netcdf_reader::{NcFile, NcFormat};
use netcdf_writer::{
    NcAttrValue, NcCompoundField, NcEnumMember, NcFileBuilder, NcIntegerValue, NcSliceInfo,
    NcSliceInfoElem, NcType, NcWriteFormat, NcWriteOptions, NC_FILL_INT,
};

#[test]
fn nc4_char_attributes_have_exact_bytes_and_empty_text_has_null_space() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 1).unwrap();
    let variable = builder.add_variable::<i32>("data", &[x]).unwrap();
    builder.write_variable(variable, &[1]).unwrap();
    builder
        .add_attribute("version", NcAttrValue::Chars("1.0.0".into()))
        .unwrap();
    builder
        .add_attribute("empty", NcAttrValue::Chars(String::new()))
        .unwrap();
    builder
        .add_variable_attribute(variable, "units", NcAttrValue::Chars("µm".into()))
        .unwrap();
    let (_, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let root = h5.root_group().unwrap();
    let attrs = root.raw_attributes().unwrap();
    let version = attrs
        .iter()
        .find(|attr| attr.name() == "version")
        .unwrap()
        .message();
    assert_eq!(version.raw_data, b"1.0.0");
    let empty = attrs
        .iter()
        .find(|attr| attr.name() == "empty")
        .unwrap()
        .message();
    assert!(empty.raw_data.is_empty());
    assert_eq!(
        empty.dataspace.dataspace_type,
        hdf5_reader::messages::dataspace::DataspaceType::Null
    );
    let units = h5.dataset("data").unwrap().raw_attributes().unwrap();
    let units = units
        .iter()
        .find(|attr| attr.name() == "units")
        .unwrap()
        .message();
    assert_eq!(units.raw_data, "µm".as_bytes());

    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.dimension("x").unwrap().size, 1);
}

#[test]
fn writes_nc4_coordinate_variable() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 4).unwrap();
    builder
        .add_attribute("title", NcAttrValue::Chars("nc4 roundtrip".to_string()))
        .unwrap();
    let coordinate = builder.add_variable::<f32>("x", &[x]).unwrap();
    builder
        .add_variable_attribute(coordinate, "units", NcAttrValue::Chars("m".to_string()))
        .unwrap();
    builder
        .write_variable(coordinate, &[0.0_f32, 1.5, 3.0, 4.5])
        .unwrap();

    let (format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    assert_eq!(format, NcFormat::Nc4);

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.format(), NcFormat::Nc4);
    assert_eq!(file.dimension("x").unwrap().size, 4);
    assert_eq!(
        file.global_attribute("title")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "nc4 roundtrip"
    );

    let variable = file.variable("x").unwrap();
    assert!(variable.is_coordinate_variable_for("x"));
    assert_eq!(
        variable
            .attribute("units")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "m"
    );

    let values = file.read_variable::<f32>("x").unwrap();
    assert_eq!(values.shape(), &[4]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[0.0, 1.5, 3.0, 4.5]
    );
}

#[test]
fn writes_nc4_group_dimension_and_variable_paths() {
    let mut builder = NcFileBuilder::new();
    builder
        .add_group_attribute(
            "/science/",
            "title",
            NcAttrValue::Chars("science profile".to_string()),
        )
        .unwrap();
    builder
        .add_group_attribute(
            "metadata",
            "Conventions",
            NcAttrValue::Chars("CF-1.11".to_string()),
        )
        .unwrap();
    let z = builder.add_dimension_path("science/z", 3).unwrap();
    let temp = builder
        .add_variable_path::<f32>("science/temp", &[z])
        .unwrap();
    builder
        .write_variable(temp, &[280.0_f32, 281.0, 282.0])
        .unwrap();

    let x = builder.add_dimension_path("/science/x/", 3).unwrap();
    let coordinate = builder.add_variable_path::<f32>("science/x", &[x]).unwrap();
    builder
        .write_variable(coordinate, &[0.0_f32, 1.0, 2.0])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let group = file.group("science").unwrap();
    assert_eq!(group.name, "science");
    assert_eq!(
        group.attribute("title").unwrap().value.as_string().unwrap(),
        "science profile"
    );
    assert_eq!(
        file.global_attribute("science/title")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "science profile"
    );
    assert_eq!(
        file.group("metadata")
            .unwrap()
            .attribute("Conventions")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "CF-1.11"
    );
    assert_eq!(group.dimension("z").unwrap().size, 3);
    assert_eq!(group.dimension("x").unwrap().size, 3);
    assert_eq!(file.dimension("science/z").unwrap().size, 3);
    assert_eq!(file.dimension("science/x").unwrap().size, 3);

    let temp_variable = file.variable("science/temp").unwrap();
    assert_eq!(temp_variable.shape(), vec![3]);
    assert!(!temp_variable.is_coordinate_variable());
    let temp_values = file.read_variable::<f32>("science/temp").unwrap();
    assert_eq!(
        temp_values.as_slice_memory_order().unwrap(),
        &[280.0, 281.0, 282.0]
    );

    let coordinate_variable = file.variable("science/x").unwrap();
    assert!(coordinate_variable.is_coordinate_variable_for("x"));
    let coordinate_values = file.read_variable::<f32>("science/x").unwrap();
    assert_eq!(
        coordinate_values.as_slice_memory_order().unwrap(),
        &[0.0, 1.0, 2.0]
    );
}

#[test]
fn writes_nc4_scalar_variable() {
    let mut builder = NcFileBuilder::new();
    let variable = builder.add_variable::<i32>("answer", &[]).unwrap();
    builder.write_variable(variable, &[42_i32]).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("answer").unwrap();
    assert_eq!(variable.shape(), Vec::<u64>::new());

    let values = file.read_variable::<i32>("answer").unwrap();
    assert_eq!(values.shape(), &[] as &[usize]);
    assert_eq!(values.as_slice_memory_order().unwrap(), &[42]);
}

#[test]
fn writes_nc4_fill_value_for_unwritten_variable() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 2).unwrap();
    let x = builder.add_dimension("x", 3).unwrap();
    let temp = builder.add_variable::<i16>("temp", &[y, x]).unwrap();
    builder.set_variable_fill_value(temp, -999_i16).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("temp").unwrap();
    assert_eq!(variable.shape(), vec![2, 3]);
    assert_eq!(
        variable.attribute("_FillValue").unwrap().value,
        NcAttrValue::Shorts(vec![-999])
    );

    let values = file.read_variable::<i16>("temp").unwrap();
    assert_eq!(values.shape(), &[2, 3]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[-999_i16, -999, -999, -999, -999, -999]
    );
}

#[test]
fn writes_nc4_strided_variable_slice() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 3).unwrap();
    let x = builder.add_dimension("x", 4).unwrap();
    let temp = builder.add_variable::<i32>("temp", &[y, x]).unwrap();
    builder
        .write_variable_slice(
            temp,
            &NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 3,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 2,
                    },
                ],
            },
            &[1_i32, 2, 3, 4],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let values = file.read_variable::<i32>("temp").unwrap();
    assert_eq!(values.shape(), &[3, 4]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[
            1,
            NC_FILL_INT,
            2,
            NC_FILL_INT,
            NC_FILL_INT,
            NC_FILL_INT,
            NC_FILL_INT,
            NC_FILL_INT,
            3,
            NC_FILL_INT,
            4,
            NC_FILL_INT
        ]
    );
}

#[test]
fn writes_nc4_char_variable() {
    let mut builder = NcFileBuilder::new();
    let name = builder.add_dimension("name", 2).unwrap();
    let strlen = builder.add_dimension("strlen", 5).unwrap();
    let variable = builder
        .add_char_variable("station_name", &[name, strlen])
        .unwrap();
    builder
        .write_char_variable(variable, b"alphabeta\0")
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("station_name").unwrap();
    assert_eq!(variable.dtype(), &netcdf_writer::NcType::Char);
    assert_eq!(variable.shape(), vec![2, 5]);
    assert_eq!(
        file.read_variable_raw_bytes("station_name").unwrap(),
        b"alphabeta\0"
    );
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec!["alpha".to_string(), "beta".to_string()]
    );
}

#[test]
fn writes_nc4_char_variable_slice() {
    let mut builder = NcFileBuilder::new();
    let station = builder.add_dimension("station", 2).unwrap();
    let strlen = builder.add_dimension("strlen", 5).unwrap();
    let variable = builder
        .add_char_variable("station_name", &[station, strlen])
        .unwrap();
    builder
        .write_char_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(0),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 5,
                        step: 1,
                    },
                ],
            },
            b"alpha",
        )
        .unwrap();
    builder
        .write_char_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(1),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    },
                ],
            },
            b"beta",
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.read_variable_raw_bytes("station_name").unwrap(),
        b"alphabeta\0"
    );
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec!["alpha".to_string(), "beta".to_string()]
    );
}

#[test]
fn writes_nc4_char_variable_strings() {
    let mut builder = NcFileBuilder::new();
    let station = builder.add_dimension("station", 2).unwrap();
    let strlen = builder.add_dimension("strlen", 5).unwrap();
    let variable = builder
        .add_char_variable("station_name", &[station, strlen])
        .unwrap();
    builder
        .write_char_variable_strings(variable, &["alpha", "beta"])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.read_variable_raw_bytes("station_name").unwrap(),
        b"alphabeta\0"
    );
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec!["alpha".to_string(), "beta".to_string()]
    );
}

#[test]
fn writes_nc4_multiple_unlimited_char_variable_string_slices() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let strlen = builder.add_dimension("strlen", 5).unwrap();
    let variable = builder
        .add_char_variable("station_name", &[time, member, strlen])
        .unwrap();

    for (time_index, member_index, value) in [
        (0, 0, "t0m0"),
        (1, 0, "t1m0"),
        (0, 1, "t0m1"),
        (2, 1, "t2m1"),
    ] {
        builder
            .write_char_variable_strings_slice(
                variable,
                &NcSliceInfo {
                    selections: vec![
                        NcSliceInfoElem::Index(time_index),
                        NcSliceInfoElem::Index(member_index),
                    ],
                },
                &[value],
            )
            .unwrap();
    }

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 3);
    assert_eq!(file.dimension("member").unwrap().size, 2);
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec![
            "t0m0".to_string(),
            "t0m1".to_string(),
            "t1m0".to_string(),
            "".to_string(),
            "".to_string(),
            "t2m1".to_string()
        ]
    );
}

#[test]
fn writes_nc4_string_vector_attributes() {
    let mut builder = NcFileBuilder::new();
    builder
        .add_attribute(
            "history",
            NcAttrValue::Strings(vec!["created".to_string(), "updated".to_string()]),
        )
        .unwrap();
    builder
        .add_attribute(
            "single_string_array",
            NcAttrValue::Strings(vec!["kept as array".to_string()]),
        )
        .unwrap();
    let variable = builder.add_variable::<i32>("value", &[]).unwrap();
    builder
        .add_variable_attribute(
            variable,
            "labels",
            NcAttrValue::Strings(vec!["minimum".to_string(), "maximum".to_string()]),
        )
        .unwrap();
    builder.write_variable(variable, &[7_i32]).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.global_attribute("history").unwrap().value,
        NcAttrValue::Strings(vec!["created".to_string(), "updated".to_string()])
    );
    assert_eq!(
        file.global_attribute("single_string_array").unwrap().value,
        NcAttrValue::Strings(vec!["kept as array".to_string()])
    );
    assert_eq!(
        file.variable("value")
            .unwrap()
            .attribute("labels")
            .unwrap()
            .value,
        NcAttrValue::Strings(vec!["minimum".to_string(), "maximum".to_string()])
    );
}

#[test]
fn writes_nc4_string_variable() {
    let mut builder = NcFileBuilder::new();
    let station = builder.add_dimension("station", 3).unwrap();
    let variable = builder
        .add_string_variable("station_name", &[station])
        .unwrap();
    builder
        .write_string_variable(variable, &["alpha", "bravo", "charlie"])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("station_name").unwrap();
    assert_eq!(variable.dtype(), &netcdf_writer::NcType::String);
    assert_eq!(variable.shape(), vec![3]);
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec![
            "alpha".to_string(),
            "bravo".to_string(),
            "charlie".to_string()
        ]
    );
}

#[test]
fn writes_nc4_string_variable_slices() {
    let mut builder = NcFileBuilder::new();
    let station = builder.add_dimension("station", 3).unwrap();
    let variable = builder
        .add_string_variable("station_name", &[station])
        .unwrap();
    builder
        .write_string_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &["bravo"],
        )
        .unwrap();
    builder
        .write_string_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 0,
                    end: 3,
                    step: 2,
                }],
            },
            &["alpha", "charlie"],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("station_name").unwrap();
    assert_eq!(variable.dtype(), &netcdf_writer::NcType::String);
    assert_eq!(variable.shape(), vec![3]);
    assert_eq!(
        file.read_variable_as_strings("station_name").unwrap(),
        vec![
            "alpha".to_string(),
            "bravo".to_string(),
            "charlie".to_string()
        ]
    );
}

#[test]
fn writes_nc4_unlimited_string_variable() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_unlimited_dimension("obs").unwrap();
    let variable = builder.add_string_variable("quality", &[obs]).unwrap();
    builder
        .write_string_variable(variable, &["good", "suspect", "bad"])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let obs_dim = file.dimension("obs").unwrap();
    assert_eq!(obs_dim.size, 3);
    assert!(obs_dim.is_unlimited);
    assert_eq!(
        file.read_variable_as_strings("quality").unwrap(),
        vec!["good".to_string(), "suspect".to_string(), "bad".to_string()]
    );
}

#[test]
fn writes_nc4_unlimited_string_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_unlimited_dimension("obs").unwrap();
    let variable = builder.add_string_variable("quality", &[obs]).unwrap();
    builder
        .write_string_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &["suspect"],
        )
        .unwrap();
    builder
        .write_string_variable_slice(
            variable,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(3)],
            },
            &["bad"],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let obs_dim = file.dimension("obs").unwrap();
    assert_eq!(obs_dim.size, 4);
    assert!(obs_dim.is_unlimited);
    assert_eq!(
        file.read_variable_as_strings("quality").unwrap(),
        vec![
            "".to_string(),
            "suspect".to_string(),
            "".to_string(),
            "bad".to_string()
        ]
    );
}

#[test]
fn writes_nc4_multiple_unlimited_string_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let variable = builder
        .add_string_variable("quality", &[time, member])
        .unwrap();

    for (time_index, member_index, value) in [
        (0, 0, "t0m0"),
        (1, 0, "t1m0"),
        (0, 1, "t0m1"),
        (2, 1, "t2m1"),
    ] {
        builder
            .write_string_variable_slice(
                variable,
                &NcSliceInfo {
                    selections: vec![
                        NcSliceInfoElem::Index(time_index),
                        NcSliceInfoElem::Index(member_index),
                    ],
                },
                &[value],
            )
            .unwrap();
    }

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 3);
    assert_eq!(file.dimension("member").unwrap().size, 2);
    assert_eq!(
        file.read_variable_as_strings("quality").unwrap(),
        vec![
            "t0m0".to_string(),
            "t0m1".to_string(),
            "t1m0".to_string(),
            "".to_string(),
            "".to_string(),
            "t2m1".to_string()
        ]
    );
}

#[test]
fn writes_nc4_user_defined_variables() {
    let mut builder = NcFileBuilder::new();
    let n = builder.add_dimension("n", 2).unwrap();
    let quality_type = NcType::Enum {
        base: Box::new(NcType::UByte),
        members: vec![
            NcEnumMember {
                name: "bad".to_string(),
                value: NcIntegerValue::U8(1),
            },
            NcEnumMember {
                name: "good".to_string(),
                value: NcIntegerValue::U8(2),
            },
        ],
    };
    let samples_type = NcType::Array {
        base: Box::new(NcType::Short),
        dims: vec![3],
    };
    let obs_type = NcType::Compound {
        size: 12,
        fields: vec![
            NcCompoundField {
                name: "temp".to_string(),
                offset: 0,
                dtype: NcType::Float,
            },
            NcCompoundField {
                name: "quality".to_string(),
                offset: 4,
                dtype: quality_type.clone(),
            },
            NcCompoundField {
                name: "samples".to_string(),
                offset: 6,
                dtype: samples_type.clone(),
            },
        ],
    };

    let quality = builder
        .add_user_defined_variable("quality", &[n], quality_type.clone())
        .unwrap();
    let blob = builder
        .add_user_defined_variable(
            "blob",
            &[n],
            NcType::Opaque {
                size: 4,
                tag: "blob".to_string(),
            },
        )
        .unwrap();
    let obs = builder
        .add_user_defined_variable("obs", &[], obs_type.clone())
        .unwrap();
    let samples = builder
        .add_user_defined_variable("samples", &[n], samples_type.clone())
        .unwrap();

    builder
        .write_enum_variable(quality, &[NcIntegerValue::U8(2), NcIntegerValue::U8(1)])
        .unwrap();
    builder
        .write_opaque_variable(blob, &[&[1_u8, 2, 3, 4][..], &[5_u8, 6, 7, 8][..]])
        .unwrap();
    builder
        .write_array_variable(samples, &[1_i16, 2, 3, 10, 11, 12])
        .unwrap();
    let mut obs_bytes = Vec::new();
    obs_bytes.extend_from_slice(&12.5_f32.to_le_bytes());
    obs_bytes.push(2);
    obs_bytes.push(0);
    obs_bytes.extend_from_slice(&10_i16.to_le_bytes());
    obs_bytes.extend_from_slice(&11_i16.to_le_bytes());
    obs_bytes.extend_from_slice(&12_i16.to_le_bytes());
    builder
        .write_user_defined_variable_bytes(obs, &obs_bytes)
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.variable("quality").unwrap().dtype(), &quality_type);
    assert_eq!(file.read_variable_raw_bytes("quality").unwrap(), vec![2, 1]);

    let quality_values = file.read_variable_user_defined("quality").unwrap();
    match &quality_values.as_slice().unwrap()[0] {
        netcdf_reader::NcValue::Enum(value) => {
            assert_eq!(value.value, NcIntegerValue::U8(2));
            assert_eq!(value.member.as_deref(), Some("good"));
        }
        other => panic!("expected enum value, got {other:?}"),
    }

    let blob_values = file.read_variable_user_defined("blob").unwrap();
    assert_eq!(
        blob_values.as_slice().unwrap()[1],
        netcdf_reader::NcValue::Opaque(vec![5, 6, 7, 8])
    );

    let sample_values = file.read_variable_user_defined("samples").unwrap();
    match &sample_values.as_slice().unwrap()[1] {
        netcdf_reader::NcValue::Array(array) => {
            assert_eq!(array.dims, vec![3]);
            assert_eq!(
                array.values,
                vec![
                    netcdf_reader::NcValue::Short(10),
                    netcdf_reader::NcValue::Short(11),
                    netcdf_reader::NcValue::Short(12),
                ]
            );
        }
        other => panic!("expected array value, got {other:?}"),
    }

    assert_eq!(file.variable("obs").unwrap().dtype(), &obs_type);
    let obs_values = file.read_variable_user_defined("obs").unwrap();
    match &obs_values.as_slice().unwrap()[0] {
        netcdf_reader::NcValue::Compound(fields) => {
            assert_eq!(fields[0].name, "temp");
            assert_eq!(fields[0].value, netcdf_reader::NcValue::Float(12.5));
            match &fields[1].value {
                netcdf_reader::NcValue::Enum(value) => {
                    assert_eq!(value.member.as_deref(), Some("good"));
                }
                other => panic!("expected enum field, got {other:?}"),
            }
            match &fields[2].value {
                netcdf_reader::NcValue::Array(array) => {
                    assert_eq!(array.dims, vec![3]);
                    assert_eq!(
                        array.values,
                        vec![
                            netcdf_reader::NcValue::Short(10),
                            netcdf_reader::NcValue::Short(11),
                            netcdf_reader::NcValue::Short(12),
                        ]
                    );
                }
                other => panic!("expected array field, got {other:?}"),
            }
        }
        other => panic!("expected compound value, got {other:?}"),
    }
}

#[test]
fn writes_nc4_user_defined_variable_slices() {
    let mut builder = NcFileBuilder::new();
    let n = builder.add_dimension("n", 3).unwrap();
    let quality_type = NcType::Enum {
        base: Box::new(NcType::UByte),
        members: vec![
            NcEnumMember {
                name: "bad".to_string(),
                value: NcIntegerValue::U8(1),
            },
            NcEnumMember {
                name: "good".to_string(),
                value: NcIntegerValue::U8(2),
            },
        ],
    };
    let samples_type = NcType::Array {
        base: Box::new(NcType::Short),
        dims: vec![3],
    };
    let obs_type = NcType::Compound {
        size: 12,
        fields: vec![
            NcCompoundField {
                name: "temp".to_string(),
                offset: 0,
                dtype: NcType::Float,
            },
            NcCompoundField {
                name: "quality".to_string(),
                offset: 4,
                dtype: NcType::UByte,
            },
            NcCompoundField {
                name: "samples".to_string(),
                offset: 6,
                dtype: NcType::Array {
                    base: Box::new(NcType::Short),
                    dims: vec![3],
                },
            },
        ],
    };
    let quality = builder
        .add_user_defined_variable("quality", &[n], quality_type)
        .unwrap();
    let blob = builder
        .add_user_defined_variable(
            "blob",
            &[n],
            NcType::Opaque {
                size: 4,
                tag: "blob".to_string(),
            },
        )
        .unwrap();
    let samples = builder
        .add_user_defined_variable("samples", &[n], samples_type)
        .unwrap();
    let obs = builder
        .add_user_defined_variable("obs", &[n], obs_type)
        .unwrap();

    builder
        .write_enum_variable_slice(
            quality,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 1,
                    end: 3,
                    step: 1,
                }],
            },
            &[NcIntegerValue::U8(2), NcIntegerValue::U8(1)],
        )
        .unwrap();
    builder
        .write_opaque_variable_slice(
            blob,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(2)],
            },
            &[&[5_u8, 6, 7, 8][..]],
        )
        .unwrap();
    builder
        .write_array_variable_slice(
            samples,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &[10_i16, 11, 12],
        )
        .unwrap();
    let mut obs_bytes = Vec::new();
    obs_bytes.extend_from_slice(&12.5_f32.to_le_bytes());
    obs_bytes.push(2);
    obs_bytes.push(0);
    obs_bytes.extend_from_slice(&10_i16.to_le_bytes());
    obs_bytes.extend_from_slice(&11_i16.to_le_bytes());
    obs_bytes.extend_from_slice(&12_i16.to_le_bytes());
    builder
        .write_user_defined_variable_slice_bytes(
            obs,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(2)],
            },
            &obs_bytes,
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.read_variable_raw_bytes("quality").unwrap(),
        vec![0, 2, 1]
    );
    assert_eq!(
        file.read_variable_raw_bytes("blob").unwrap(),
        vec![0, 0, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8]
    );
    let mut expected_samples = vec![0_u8; 18];
    expected_samples[6..8].copy_from_slice(&10_i16.to_le_bytes());
    expected_samples[8..10].copy_from_slice(&11_i16.to_le_bytes());
    expected_samples[10..12].copy_from_slice(&12_i16.to_le_bytes());
    assert_eq!(
        file.read_variable_raw_bytes("samples").unwrap(),
        expected_samples
    );
    let mut expected_obs = vec![0_u8; 36];
    expected_obs[24..36].copy_from_slice(&obs_bytes);
    assert_eq!(file.read_variable_raw_bytes("obs").unwrap(), expected_obs);
}

#[test]
fn writes_nc4_user_defined_unlimited_slice_append() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_unlimited_dimension("obs").unwrap();
    let blob = builder
        .add_user_defined_variable(
            "blob",
            &[obs],
            NcType::Opaque {
                size: 4,
                tag: "blob".to_string(),
            },
        )
        .unwrap();
    builder
        .write_opaque_variable_slice(
            blob,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &[&[1_u8, 2, 3, 4][..]],
        )
        .unwrap();
    builder
        .write_opaque_variable_slice(
            blob,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(3)],
            },
            &[&[9_u8, 8, 7, 6][..]],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let obs_dim = file.dimension("obs").unwrap();
    assert_eq!(obs_dim.size, 4);
    assert!(obs_dim.is_unlimited);
    assert_eq!(
        file.read_variable_raw_bytes("blob").unwrap(),
        vec![0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 9, 8, 7, 6]
    );
}

#[test]
fn writes_nc4_user_defined_multiple_unlimited_slice_append() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let blob = builder
        .add_user_defined_variable(
            "blob",
            &[time, member],
            NcType::Opaque {
                size: 2,
                tag: "blob".to_string(),
            },
        )
        .unwrap();

    for (time_index, member_index, value) in [
        (0, 0, [1_u8, 0_u8]),
        (1, 0, [2_u8, 0_u8]),
        (0, 1, [1_u8, 1_u8]),
        (2, 1, [3_u8, 1_u8]),
    ] {
        builder
            .write_opaque_variable_slice(
                blob,
                &NcSliceInfo {
                    selections: vec![
                        NcSliceInfoElem::Index(time_index),
                        NcSliceInfoElem::Index(member_index),
                    ],
                },
                &[&value[..]],
            )
            .unwrap();
    }

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 3);
    assert_eq!(file.dimension("member").unwrap().size, 2);
    assert_eq!(
        file.read_variable_raw_bytes("blob").unwrap(),
        vec![1, 0, 1, 1, 2, 0, 0, 0, 0, 0, 3, 1]
    );
}

#[test]
fn writes_nc4_vlen_sequence_variable() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_unlimited_dimension("obs").unwrap();
    let dtype = NcType::VLen {
        base: Box::new(NcType::Short),
    };
    let ragged = builder
        .add_user_defined_variable("ragged", &[obs], dtype.clone())
        .unwrap();
    let sequences = vec![vec![1_i16, 2], Vec::<i16>::new(), vec![10_i16, 11, 12]];
    builder.write_vlen_variable(ragged, &sequences).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let obs_dim = file.dimension("obs").unwrap();
    assert_eq!(obs_dim.size, 3);
    assert!(obs_dim.is_unlimited);
    assert_eq!(file.variable("ragged").unwrap().dtype(), &dtype);

    let decoded = file.read_variable_user_defined("ragged").unwrap();
    let values = decoded.as_slice().unwrap();
    assert_eq!(
        values[0],
        netcdf_reader::NcValue::VLen(vec![
            netcdf_reader::NcValue::Short(1),
            netcdf_reader::NcValue::Short(2)
        ])
    );
    assert_eq!(values[1], netcdf_reader::NcValue::VLen(Vec::new()));
    assert_eq!(
        values[2],
        netcdf_reader::NcValue::VLen(vec![
            netcdf_reader::NcValue::Short(10),
            netcdf_reader::NcValue::Short(11),
            netcdf_reader::NcValue::Short(12)
        ])
    );
}

#[test]
fn writes_nc4_vlen_sequence_variable_slices() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_dimension("obs", 3).unwrap();
    let dtype = NcType::VLen {
        base: Box::new(NcType::Short),
    };
    let ragged = builder
        .add_user_defined_variable("ragged", &[obs], dtype.clone())
        .unwrap();
    builder
        .write_vlen_variable_slice(
            ragged,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &[vec![3_i16, 4]],
        )
        .unwrap();
    builder
        .write_vlen_variable_slice(
            ragged,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 0,
                    end: 3,
                    step: 2,
                }],
            },
            &[vec![1_i16], vec![10_i16, 11, 12]],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("ragged").unwrap();
    assert_eq!(variable.dtype(), &dtype);
    assert_eq!(variable.shape(), vec![3]);

    let decoded = file.read_variable_user_defined("ragged").unwrap();
    let values = decoded.as_slice().unwrap();
    assert_eq!(
        values[0],
        netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(1)])
    );
    assert_eq!(
        values[1],
        netcdf_reader::NcValue::VLen(vec![
            netcdf_reader::NcValue::Short(3),
            netcdf_reader::NcValue::Short(4)
        ])
    );
    assert_eq!(
        values[2],
        netcdf_reader::NcValue::VLen(vec![
            netcdf_reader::NcValue::Short(10),
            netcdf_reader::NcValue::Short(11),
            netcdf_reader::NcValue::Short(12)
        ])
    );
}

#[test]
fn writes_nc4_unlimited_vlen_sequence_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let obs = builder.add_unlimited_dimension("obs").unwrap();
    let dtype = NcType::VLen {
        base: Box::new(NcType::Short),
    };
    let ragged = builder
        .add_user_defined_variable("ragged", &[obs], dtype.clone())
        .unwrap();
    builder
        .write_vlen_variable_slice_bytes(
            ragged,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(1)],
            },
            &[2_i16.to_le_bytes().to_vec()],
        )
        .unwrap();
    let mut sequence = Vec::new();
    sequence.extend_from_slice(&4_i16.to_le_bytes());
    sequence.extend_from_slice(&5_i16.to_le_bytes());
    builder
        .write_vlen_variable_slice_bytes(
            ragged,
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(3)],
            },
            &[sequence],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let obs_dim = file.dimension("obs").unwrap();
    assert_eq!(obs_dim.size, 4);
    assert!(obs_dim.is_unlimited);
    assert_eq!(file.variable("ragged").unwrap().dtype(), &dtype);

    let decoded = file.read_variable_user_defined("ragged").unwrap();
    let values = decoded.as_slice().unwrap();
    assert_eq!(values[0], netcdf_reader::NcValue::VLen(Vec::new()));
    assert_eq!(
        values[1],
        netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(2)])
    );
    assert_eq!(values[2], netcdf_reader::NcValue::VLen(Vec::new()));
    assert_eq!(
        values[3],
        netcdf_reader::NcValue::VLen(vec![
            netcdf_reader::NcValue::Short(4),
            netcdf_reader::NcValue::Short(5)
        ])
    );
}

#[test]
fn writes_nc4_multiple_unlimited_vlen_sequence_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let dtype = NcType::VLen {
        base: Box::new(NcType::Short),
    };
    let ragged = builder
        .add_user_defined_variable("ragged", &[time, member], dtype)
        .unwrap();

    for (time_index, member_index, value) in [
        (0, 0, vec![1_i16]),
        (1, 0, vec![2_i16]),
        (0, 1, vec![3_i16]),
        (2, 1, vec![4_i16, 5]),
    ] {
        builder
            .write_vlen_variable_slice(
                ragged,
                &NcSliceInfo {
                    selections: vec![
                        NcSliceInfoElem::Index(time_index),
                        NcSliceInfoElem::Index(member_index),
                    ],
                },
                &[value],
            )
            .unwrap();
    }

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 3);
    assert_eq!(file.dimension("member").unwrap().size, 2);

    let decoded = file.read_variable_user_defined("ragged").unwrap();
    let values = decoded.as_slice().unwrap();
    assert_eq!(
        values,
        &[
            netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(1)]),
            netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(3)]),
            netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(2)]),
            netcdf_reader::NcValue::VLen(Vec::new()),
            netcdf_reader::NcValue::VLen(Vec::new()),
            netcdf_reader::NcValue::VLen(vec![
                netcdf_reader::NcValue::Short(4),
                netcdf_reader::NcValue::Short(5)
            ])
        ]
    );
}

#[test]
fn writes_nc4_classic_marker() {
    let mut builder = NcFileBuilder::new();
    let variable = builder.add_variable::<f64>("value", &[]).unwrap();
    builder.write_variable(variable, &[6.25_f64]).unwrap();

    let (format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap();
    assert_eq!(format, NcFormat::Nc4Classic);

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.format(), NcFormat::Nc4Classic);
    let values = file.read_variable::<f64>("value").unwrap();
    assert_eq!(values.as_slice_memory_order().unwrap(), &[6.25]);
}

#[test]
fn rejects_nc4_classic_string_attributes() {
    let mut builder = NcFileBuilder::new();
    builder
        .add_attribute(
            "history",
            NcAttrValue::Strings(vec!["requires enhanced model".to_string()]),
        )
        .unwrap();
    let variable = builder.add_variable::<f64>("value", &[]).unwrap();
    builder.write_variable(variable, &[6.25_f64]).unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap_err();

    assert!(err.to_string().contains("NC_STRING attributes"));
}

#[test]
fn rejects_nc4_classic_string_variable() {
    let mut builder = NcFileBuilder::new();
    let variable = builder.add_string_variable("name", &[]).unwrap();
    builder
        .write_string_variable(variable, &["enhanced"])
        .unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap_err();

    assert!(matches!(err, netcdf_writer::Error::RequiresNetcdf4 { .. }));
}

#[test]
fn rejects_nc4_classic_group_paths() {
    let mut builder = NcFileBuilder::new();
    let dim = builder.add_dimension_path("science/x", 2).unwrap();
    let variable = builder
        .add_variable_path::<i32>("science/value", &[dim])
        .unwrap();
    builder.write_variable(variable, &[1_i32, 2]).unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap_err();

    assert!(matches!(err, netcdf_writer::Error::RequiresNetcdf4 { .. }));
}

#[test]
fn rejects_nc4_classic_group_attributes() {
    let mut builder = NcFileBuilder::new();
    builder
        .add_group_attribute(
            "science",
            "title",
            NcAttrValue::Chars("enhanced model".to_string()),
        )
        .unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap_err();

    assert!(matches!(err, netcdf_writer::Error::RequiresNetcdf4 { .. }));
}

#[test]
fn writes_nc4_one_dimensional_non_coordinate_variable() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 4).unwrap();
    let coordinate = builder.add_variable::<f32>("x", &[x]).unwrap();
    builder
        .write_variable(coordinate, &[0.0_f32, 1.0, 2.0, 3.0])
        .unwrap();
    let temp = builder.add_variable::<f32>("temp", &[x]).unwrap();
    builder
        .write_variable(temp, &[10.0_f32, 11.0, 12.0, 13.0])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("x").unwrap().size, 4);

    let variable = file.variable("temp").unwrap();
    assert_eq!(variable.shape(), vec![4]);
    assert!(!variable.is_coordinate_variable());

    let values = file.read_variable::<f32>("temp").unwrap();
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[10.0, 11.0, 12.0, 13.0]
    );
}

#[test]
fn writes_nc4_multidimensional_variable_with_hidden_dimension_scales() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 2).unwrap();
    let x = builder.add_dimension("x", 3).unwrap();
    let temp = builder.add_variable::<f32>("temp", &[y, x]).unwrap();
    builder
        .add_variable_attribute(temp, "units", NcAttrValue::Chars("K".to_string()))
        .unwrap();
    builder
        .write_variable(temp, &[280.0_f32, 281.0, 282.0, 283.0, 284.0, 285.0])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimensions().unwrap().len(), 2);
    assert_eq!(file.dimension("y").unwrap().size, 2);
    assert_eq!(file.dimension("x").unwrap().size, 3);
    assert!(file.variable("y").is_err());
    assert!(file.variable("x").is_err());

    let variable = file.variable("temp").unwrap();
    assert_eq!(variable.shape(), vec![2, 3]);
    assert_eq!(
        variable
            .attribute("units")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "K"
    );

    let values = file.read_variable::<f32>("temp").unwrap();
    assert_eq!(values.shape(), &[2, 3]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[280.0, 281.0, 282.0, 283.0, 284.0, 285.0]
    );
}

#[test]
fn writes_nc4_unlimited_dimension_variables() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let station = builder.add_dimension("station", 2).unwrap();
    let time_var = builder.add_variable::<i32>("time", &[time]).unwrap();
    let temp = builder
        .add_variable::<f32>("temp", &[time, station])
        .unwrap();

    builder.write_variable(time_var, &[0_i32, 1, 2]).unwrap();
    builder
        .write_variable(temp, &[10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let time_dim = file.dimension("time").unwrap();
    assert_eq!(time_dim.size, 3);
    assert!(time_dim.is_unlimited);
    assert!(!file.dimension("station").unwrap().is_unlimited);

    let time_variable = file.variable("time").unwrap();
    assert!(time_variable.is_coordinate_variable_for("time"));
    let time_values = file.read_variable::<i32>("time").unwrap();
    assert_eq!(time_values.as_slice_memory_order().unwrap(), &[0, 1, 2]);

    let temp_values = file.read_variable::<f32>("temp").unwrap();
    assert_eq!(temp_values.shape(), &[3, 2]);
    assert_eq!(
        temp_values.as_slice_memory_order().unwrap(),
        &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0]
    );
}

#[test]
fn writes_nc4_unlimited_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let station = builder.add_dimension("station", 2).unwrap();
    let temp = builder
        .add_variable::<i32>("temp", &[time, station])
        .unwrap();
    builder
        .write_variable_slice(
            temp,
            &NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(0),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 2,
                        step: 1,
                    },
                ],
            },
            &[10_i32, 11],
        )
        .unwrap();
    builder
        .write_variable_slice(
            temp,
            &NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(2),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 2,
                        step: 1,
                    },
                ],
            },
            &[30_i32, 31],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let time_dim = file.dimension("time").unwrap();
    assert_eq!(time_dim.size, 3);
    assert!(time_dim.is_unlimited);
    let values = file.read_variable::<i32>("temp").unwrap();
    assert_eq!(values.shape(), &[3, 2]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[10, 11, NC_FILL_INT, NC_FILL_INT, 30, 31]
    );
}

#[test]
fn writes_nc4_multiple_unlimited_variable_slice_append() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let temp = builder
        .add_variable::<i32>("temp", &[time, member])
        .unwrap();

    for (time_index, member_index, value) in [(0, 0, 10), (1, 0, 20), (0, 1, 11), (2, 1, 31)] {
        builder
            .write_variable_slice(
                temp,
                &NcSliceInfo {
                    selections: vec![
                        NcSliceInfoElem::Index(time_index),
                        NcSliceInfoElem::Index(member_index),
                    ],
                },
                &[value],
            )
            .unwrap();
    }

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let time_dim = file.dimension("time").unwrap();
    let member_dim = file.dimension("member").unwrap();
    assert_eq!(time_dim.size, 3);
    assert_eq!(member_dim.size, 2);
    assert!(time_dim.is_unlimited);
    assert!(member_dim.is_unlimited);

    let values = file.read_variable::<i32>("temp").unwrap();
    assert_eq!(values.shape(), &[3, 2]);
    assert_eq!(
        values.as_slice_memory_order().unwrap(),
        &[10, 11, 20, NC_FILL_INT, NC_FILL_INT, 31]
    );
}

#[test]
fn writes_nc4_zero_record_unlimited_dimension_variables() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let station = builder.add_dimension("station", 2).unwrap();
    let time_var = builder.add_variable::<i32>("time", &[time]).unwrap();
    let temp = builder
        .add_variable::<f32>("temp", &[time, station])
        .unwrap();

    builder.write_variable(time_var, &[] as &[i32]).unwrap();
    builder.write_variable(temp, &[] as &[f32]).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let time_dim = file.dimension("time").unwrap();
    assert_eq!(time_dim.size, 0);
    assert!(time_dim.is_unlimited);
    assert!(!file.dimension("station").unwrap().is_unlimited);

    let time_values = file.read_variable::<i32>("time").unwrap();
    assert_eq!(time_values.shape(), &[0]);
    assert!(time_values.as_slice_memory_order().unwrap().is_empty());

    let temp_values = file.read_variable::<f32>("temp").unwrap();
    assert_eq!(temp_values.shape(), &[0, 2]);
    assert!(temp_values.as_slice_memory_order().unwrap().is_empty());
}

#[test]
fn writes_nc4_multiple_unlimited_dimensions() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let time_var = builder.add_variable::<i32>("time", &[time]).unwrap();
    let member_var = builder.add_variable::<i32>("member", &[member]).unwrap();
    let temp = builder
        .add_variable::<f32>("temp", &[time, member])
        .unwrap();

    builder.write_variable(time_var, &[0_i32, 1, 2]).unwrap();
    builder.write_variable(member_var, &[10_i32, 20]).unwrap();
    builder
        .write_variable(temp, &[10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0])
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let time_dim = file.dimension("time").unwrap();
    let member_dim = file.dimension("member").unwrap();
    assert_eq!(time_dim.size, 3);
    assert_eq!(member_dim.size, 2);
    assert!(time_dim.is_unlimited);
    assert!(member_dim.is_unlimited);

    let temp_values = file.read_variable::<f32>("temp").unwrap();
    assert_eq!(temp_values.shape(), &[3, 2]);
    assert_eq!(
        temp_values.as_slice_memory_order().unwrap(),
        &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0]
    );
}

#[test]
fn writes_nc4_filtered_chunked_variable() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 5).unwrap();
    let x = builder.add_dimension("x", 6).unwrap();
    let temp = builder.add_variable::<i32>("temp", &[y, x]).unwrap();
    builder.set_variable_chunking(temp, vec![2, 3]).unwrap();
    builder.set_variable_deflate(temp, Some(6), true).unwrap();
    builder.set_variable_fletcher32(temp, true).unwrap();
    let values = (0_i32..30).map(|value| value * 257).collect::<Vec<_>>();
    builder.write_variable(temp, &values).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let decoded = file.read_variable::<i32>("temp").unwrap();
    assert_eq!(decoded.shape(), &[5, 6]);
    assert_eq!(decoded.as_slice_memory_order().unwrap(), values.as_slice());
}

#[test]
fn writes_nc4_filtered_chunked_string_variable() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 2).unwrap();
    let x = builder.add_dimension("x", 3).unwrap();
    let name = builder.add_string_variable("name", &[y, x]).unwrap();
    builder.set_variable_chunking(name, vec![1, 2]).unwrap();
    builder.set_variable_deflate(name, Some(6), false).unwrap();
    builder
        .write_string_variable(
            name,
            &["alpha", "beta", "gamma", "delta", "epsilon", "zeta"],
        )
        .unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.read_variable_as_strings("name").unwrap(),
        vec![
            "alpha".to_string(),
            "beta".to_string(),
            "gamma".to_string(),
            "delta".to_string(),
            "epsilon".to_string(),
            "zeta".to_string()
        ]
    );
}

#[test]
fn writes_nc4_filtered_chunked_vlen_sequence_variable() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 2).unwrap();
    let x = builder.add_dimension("x", 2).unwrap();
    let dtype = NcType::VLen {
        base: Box::new(NcType::Short),
    };
    let ragged = builder
        .add_user_defined_variable("ragged", &[y, x], dtype)
        .unwrap();
    builder.set_variable_chunking(ragged, vec![1, 1]).unwrap();
    builder
        .set_variable_deflate(ragged, Some(6), false)
        .unwrap();
    let values = vec![
        vec![1_i16, 2],
        vec![3_i16],
        Vec::new(),
        vec![10_i16, 11, 12],
    ];
    builder.write_vlen_variable(ragged, &values).unwrap();

    let (_format, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();

    let file = NcFile::from_bytes(&bytes).unwrap();
    let decoded = file.read_variable_user_defined("ragged").unwrap();
    assert_eq!(
        decoded.as_slice().unwrap(),
        &[
            netcdf_reader::NcValue::VLen(vec![
                netcdf_reader::NcValue::Short(1),
                netcdf_reader::NcValue::Short(2)
            ]),
            netcdf_reader::NcValue::VLen(vec![netcdf_reader::NcValue::Short(3)]),
            netcdf_reader::NcValue::VLen(Vec::new()),
            netcdf_reader::NcValue::VLen(vec![
                netcdf_reader::NcValue::Short(10),
                netcdf_reader::NcValue::Short(11),
                netcdf_reader::NcValue::Short(12)
            ])
        ]
    );
}

#[test]
fn rejects_classic_variable_storage_options() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 4).unwrap();
    let value = builder.add_variable::<i32>("value", &[x]).unwrap();
    builder.set_variable_chunking(value, vec![2]).unwrap();
    builder.write_variable(value, &[1_i32, 2, 3, 4]).unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .unwrap_err();
    assert!(err.to_string().contains("NetCDF-4 storage options"));
}

#[test]
fn rejects_nc4_classic_multiple_unlimited_dimensions() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let member = builder.add_unlimited_dimension("member").unwrap();
    let time_var = builder.add_variable::<i32>("time", &[time]).unwrap();
    let member_var = builder.add_variable::<i32>("member", &[member]).unwrap();

    builder.write_variable(time_var, &[0_i32, 1]).unwrap();
    builder.write_variable(member_var, &[10_i32, 20]).unwrap();

    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .unwrap_err();
    assert!(err.to_string().contains("at most one unlimited"));
}

#[test]
fn emits_non_coord_prefix_for_scalar_sharing_dimension_name() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 2).unwrap();
    let temp = builder.add_variable::<f32>("temp", &[x]).unwrap();
    builder.write_variable(temp, &[10.0_f32, 11.0]).unwrap();
    let x_scalar = builder.add_variable::<i32>("x", &[]).unwrap();
    builder.write_variable(x_scalar, &[5]).unwrap();

    let (_, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    assert!(h5.dataset("x").is_ok());
    assert!(h5.dataset("_nc4_non_coord_x").is_ok());
    let file = NcFile::from_bytes(&bytes).unwrap();
    let values = file.read_variable::<i32>("x").unwrap();
    assert_eq!(values.shape(), &[] as &[usize]);
    assert_eq!(values.as_slice_memory_order().unwrap(), &[5]);
}

#[test]
fn reads_nc4_behind_a_user_block() {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 3).unwrap();
    let values = builder.add_variable::<f32>("values", &[x]).unwrap();
    builder
        .write_variable(values, &[1.0_f32, 2.0, 3.0])
        .unwrap();
    let (_, nc4) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let mut bytes = vec![0_u8; 1024];
    bytes.extend_from_slice(&nc4);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("user_block.nc");
    std::fs::write(&path, &bytes).unwrap();
    let storage = std::sync::Arc::new(netcdf_reader::BytesStorage::new(bytes.clone()));

    for file in [
        NcFile::from_bytes(&bytes).unwrap(),
        NcFile::open(&path).unwrap(),
        NcFile::from_storage(storage).unwrap(),
    ] {
        assert_eq!(file.format(), NcFormat::Nc4);
        let read = file.read_variable::<f32>("values").unwrap();
        assert_eq!(read.iter().copied().collect::<Vec<_>>(), [1.0, 2.0, 3.0]);
    }
}

fn nc4_options() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

fn index_slice(start: u64, end: u64) -> NcSliceInfo {
    NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start,
            end,
            step: 1,
        }],
    }
}

#[test]
fn nc4_unlimited_extent_follows_overwrites_and_multiple_variables() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let v1 = builder.add_variable::<i32>("v1", &[time]).unwrap();
    let v2 = builder.add_variable::<i32>("v2", &[time]).unwrap();
    builder.write_variable(v1, &[1, 2]).unwrap();
    // Overwrite with a longer buffer: the first write must not freeze the extent.
    builder.write_variable(v1, &[1, 2, 3, 4]).unwrap();
    builder.write_variable(v2, &[5, 6, 7, 8]).unwrap();
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 4);
    assert_eq!(
        file.read_variable::<i32>("v1")
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );

    // Shrinking the only writer of the dimension shrinks the dimension too.
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let v1 = builder.add_variable::<i32>("v1", &[time]).unwrap();
    builder.write_variable(v1, &[1, 2, 3, 4]).unwrap();
    builder.write_variable(v1, &[9, 8]).unwrap();
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 2);
}

#[test]
fn nc4_char_strings_can_be_overwritten_with_a_different_record_count() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let strlen = builder.add_dimension("strlen", 4).unwrap();
    let names = builder.add_char_variable("names", &[time, strlen]).unwrap();
    builder
        .write_char_variable_strings(names, &["ab", "cd"])
        .unwrap();
    builder
        .write_char_variable_strings(names, &["ab", "cd", "ef"])
        .unwrap();
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 3);
}

#[test]
fn nc4_slice_writes_use_the_variables_own_extent_not_the_shared_dimension() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let v1 = builder.add_variable::<i32>("v1", &[time]).unwrap();
    let v2 = builder.add_variable::<i32>("v2", &[time]).unwrap();
    builder.write_variable(v1, &[10, 20]).unwrap();
    builder.write_variable(v2, &[1, 2, 3, 4]).unwrap();
    builder
        .write_variable_slice(v1, &index_slice(2, 4), &[30, 40])
        .unwrap();
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.read_variable::<i32>("v1")
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [10, 20, 30, 40]
    );
}

#[test]
fn classic_formats_report_requires_netcdf4_for_nc4_only_metadata() {
    let mut builder = NcFileBuilder::new();
    builder
        .add_attribute("tags", NcAttrValue::Strings(vec!["a".into(), "b".into()]))
        .unwrap();
    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .unwrap_err();
    assert!(
        matches!(err, netcdf_writer::Error::RequiresNetcdf4 { .. }),
        "{err:?}"
    );

    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 4).unwrap();
    let v = builder.add_variable::<i32>("v", &[x]).unwrap();
    builder.write_variable(v, &[1, 2, 3, 4]).unwrap();
    builder.set_variable_deflate(v, Some(1), false).unwrap();
    let err = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .unwrap_err();
    assert!(
        matches!(err, netcdf_writer::Error::RequiresNetcdf4 { .. }),
        "{err:?}"
    );
}

#[test]
fn nc4_zero_element_string_and_vlen_variables_need_no_data() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let names = builder.add_string_variable("names", &[time]).unwrap();
    let _ = names;
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.dimension("time").unwrap().size, 0);
}

#[test]
fn nc4_multidimensional_coordinate_variable_is_its_own_dimension_scale() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_dimension("time", 2).unwrap();
    let strlen = builder.add_dimension("strlen", 4).unwrap();
    let time_var = builder.add_char_variable("time", &[time, strlen]).unwrap();
    builder
        .write_char_variable_strings(time_var, &["2020", "2021"])
        .unwrap();
    let (_, bytes) = builder.to_vec(nc4_options()).unwrap();

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    assert!(
        h5.dataset("_nc4_non_coord_time").is_err() && h5.dataset("strlen").is_ok(),
        "no hidden scale may collide with the multi-dimensional coordinate variable"
    );
    let coordinates = h5
        .dataset("time")
        .unwrap()
        .attribute("_Netcdf4Coordinates")
        .unwrap()
        .read_1d::<i32>()
        .unwrap();
    assert_eq!(coordinates, [0, 1]);

    let file = NcFile::from_bytes(&bytes).unwrap();
    let variable = file.variable("time").unwrap();
    let names: Vec<&str> = variable
        .dimensions()
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    assert_eq!(names, ["time", "strlen"]);
    assert_eq!(variable.shape(), [2, 4]);
    assert_eq!(
        file.read_variable_as_strings("time").unwrap(),
        ["2020", "2021"]
    );
}

#[test]
fn fletcher32_always_follows_extra_filters_and_dedups_across_builders() {
    use hdf5_writer::{FilterDescription, FILTER_FLETCHER32, FILTER_SHUFFLE, FILTER_ZSTD};
    use netcdf_writer::{
        AppendVariableSpec, Nc4Appender, NcEndianness, StreamingNcSchema, StreamingNetcdfWriter,
    };

    let zstd_filter = FilterDescription {
        id: FILTER_ZSTD,
        name: Some("zstd".into()),
        client_data: vec![3],
    };
    let dup_fletcher = FilterDescription {
        id: FILTER_FLETCHER32,
        name: None,
        client_data: Vec::new(),
    };
    let values: Vec<f32> = (0..16).map(|i| i as f32 * 1.5 - 3.0).collect();

    // 1. NcFileBuilder with shuffle + zstd + fletcher32 (+ duplicate fletcher32 in extra_filters)
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 16).unwrap();
    let v = builder.add_variable::<f32>("v", &[x]).unwrap();
    builder.set_variable_chunking(v, vec![8]).unwrap();
    builder.set_variable_shuffle(v, true).unwrap();
    builder
        .add_variable_filter(v, dup_fletcher.clone())
        .unwrap();
    builder.add_variable_filter(v, zstd_filter.clone()).unwrap();
    builder.set_variable_fletcher32(v, true).unwrap();
    builder.write_variable(v, &values).unwrap();
    let (_, builder_bytes) = builder.to_vec(nc4_options()).unwrap();

    // 2. StreamingNetcdfWriter with identical filter pipeline
    let mut schema = StreamingNcSchema::new();
    let sx = schema.add_dimension("x", 16).unwrap();
    let sv = schema.add_variable::<f32>("v", &[sx]).unwrap();
    schema.set_variable_chunking(sv, vec![8]).unwrap();
    schema.set_variable_shuffle(sv, true).unwrap();
    schema
        .add_variable_filter(sv, dup_fletcher.clone())
        .unwrap();
    schema.add_variable_filter(sv, zstd_filter.clone()).unwrap();
    schema.set_variable_fletcher32(sv, true).unwrap();
    let mut sw =
        StreamingNetcdfWriter::create(std::io::Cursor::new(Vec::new()), schema, nc4_options())
            .unwrap();
    sw.write_variable(sv, &values).unwrap();
    let stream_bytes = sw.finish().unwrap().into_inner();

    // 3. Nc4Appender adding a second variable with the same filter pipeline
    let dir = tempfile::tempdir().unwrap();
    let app_path = dir.path().join("append_filters.nc");
    std::fs::write(&app_path, &builder_bytes).unwrap();
    let app_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&app_path)
        .unwrap();
    let mut app = Nc4Appender::open(app_file).unwrap();
    let mut raw_le = Vec::with_capacity(values.len() * 4);
    for val in &values {
        raw_le.extend_from_slice(&val.to_le_bytes());
    }
    let mut app_spec = AppendVariableSpec::new::<f32>("v_app", vec!["x".into()]);
    app_spec.chunk_shape = Some(vec![8]);
    app_spec.shuffle = true;
    app_spec.fletcher32 = true;
    app.add_variable_raw_le_with_options(
        &app_spec,
        Some(&raw_le),
        &[dup_fletcher, zstd_filter],
        NcEndianness::Little,
    )
    .unwrap();
    drop(app.finish().unwrap());
    let app_bytes = std::fs::read(&app_path).unwrap();

    for (label, bytes, ds_name) in [
        ("builder", builder_bytes.as_slice(), "/v"),
        ("streaming", stream_bytes.as_slice(), "/v"),
        ("appender", app_bytes.as_slice(), "/v_app"),
    ] {
        let h5 = Hdf5File::from_bytes(bytes).unwrap();
        let ds = h5.dataset(ds_name).unwrap();
        let ids: Vec<u16> = ds.filters().iter().map(|f| f.id).collect();
        assert_eq!(
            ids,
            vec![FILTER_SHUFFLE, FILTER_ZSTD, FILTER_FLETCHER32],
            "{label}: unexpected filter order {ids:?}"
        );
        let nc = NcFile::from_bytes(bytes).unwrap();
        let got = nc
            .read_variable::<f32>(ds_name.trim_start_matches('/'))
            .unwrap();
        assert_eq!(got.as_slice().unwrap(), values.as_slice(), "{label}");
    }
}

#[test]
fn big_endian_udts_roundtrip_across_builder_streaming_and_appender() {
    use hdf5_reader::ByteOrder;
    use netcdf_core::{NcCompoundValueField, NcEnumValue, NcValue};
    use netcdf_writer::{
        AppendVariableSpec, Nc4Appender, NcEndianness, StreamingNcSchema, StreamingNetcdfWriter,
    };

    let enum_ty = NcType::Enum {
        base: Box::new(NcType::Short),
        members: vec![
            NcEnumMember {
                name: "LOW".into(),
                value: NcIntegerValue::I16(-10),
            },
            NcEnumMember {
                name: "HIGH".into(),
                value: NcIntegerValue::I16(300),
            },
        ],
    };
    let arr_ty = NcType::Array {
        base: Box::new(NcType::Int),
        dims: vec![2],
    };
    let cmp_ty = NcType::Compound {
        size: 16,
        fields: vec![
            NcCompoundField {
                name: "id".into(),
                offset: 0,
                dtype: NcType::Int,
            },
            NcCompoundField {
                name: "val".into(),
                offset: 4,
                dtype: NcType::Double,
            },
            NcCompoundField {
                name: "code".into(),
                offset: 12,
                dtype: enum_ty.clone(),
            },
        ],
    };
    let opq_ty = NcType::Opaque {
        size: 3,
        tag: "raw3".into(),
    };

    let mut cmp_le = Vec::new();
    for (id, val, code) in [
        (0x0102_0304_i32, 12.5_f64, 300_i16),
        (-7_i32, -0.25_f64, -10_i16),
    ] {
        cmp_le.extend_from_slice(&id.to_le_bytes());
        cmp_le.extend_from_slice(&val.to_le_bytes());
        cmp_le.extend_from_slice(&code.to_le_bytes());
        cmp_le.extend_from_slice(&[0u8; 2]);
    }
    let cmp_fill_val = NcValue::Compound(vec![
        NcCompoundValueField {
            name: "id".into(),
            value: NcValue::Int(99),
        },
        NcCompoundValueField {
            name: "val".into(),
            value: NcValue::Double(-1.5),
        },
        NcCompoundValueField {
            name: "code".into(),
            value: NcValue::Enum(NcEnumValue {
                member: Some("LOW".into()),
                value: NcIntegerValue::I16(-10),
            }),
        },
    ]);
    let enum_fill_val = NcValue::Enum(NcEnumValue {
        member: Some("HIGH".into()),
        value: NcIntegerValue::I16(300),
    });
    let arr_fill_val = NcValue::Array(netcdf_core::NcArrayValue {
        dims: vec![2],
        values: vec![NcValue::Int(111), NcValue::Int(222)],
    });
    let opq_fill_val = NcValue::Opaque(vec![0xAA, 0xBB, 0xCC]);

    let enum_le: Vec<u8> = [-10_i16, 300_i16]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let arr_le: Vec<u8> = [10_i32, 20, 30, 40]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let opq_le = vec![1_u8, 2, 3, 4, 5, 6];

    // 1. NcFileBuilder
    let mut b = NcFileBuilder::new();
    let n = b.add_dimension("n", 2).unwrap();
    let vc = b
        .add_user_defined_variable("cmp", &[n], cmp_ty.clone())
        .unwrap();
    let ve = b
        .add_user_defined_variable("enm", &[n], enum_ty.clone())
        .unwrap();
    let va = b
        .add_user_defined_variable("arr", &[n], arr_ty.clone())
        .unwrap();
    let vo = b
        .add_user_defined_variable("opq", &[n], opq_ty.clone())
        .unwrap();
    for v in [vc, ve, va, vo] {
        b.set_variable_endianness(v, NcEndianness::Big).unwrap();
    }
    b.add_variable_attribute(
        vc,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: cmp_ty.clone(),
            values: vec![cmp_fill_val.clone()],
        },
    )
    .unwrap();
    b.add_variable_attribute(
        ve,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: enum_ty.clone(),
            values: vec![enum_fill_val.clone()],
        },
    )
    .unwrap();
    b.add_variable_attribute(
        va,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: arr_ty.clone(),
            values: vec![arr_fill_val.clone()],
        },
    )
    .unwrap();
    b.add_variable_attribute(
        vo,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: opq_ty.clone(),
            values: vec![opq_fill_val.clone()],
        },
    )
    .unwrap();
    b.write_user_defined_variable_bytes(vc, &cmp_le).unwrap();
    b.write_enum_variable(ve, &[NcIntegerValue::I16(-10), NcIntegerValue::I16(300)])
        .unwrap();
    b.write_array_variable(va, &[10_i32, 20, 30, 40]).unwrap();
    b.write_opaque_variable(vo, &[&[1, 2, 3][..], &[4, 5, 6][..]])
        .unwrap();
    let (_, builder_bytes) = b.to_vec(nc4_options()).unwrap();

    // 2. StreamingNetcdfWriter
    let mut s = StreamingNcSchema::new();
    let sn = s.add_dimension("n", 2).unwrap();
    let svc = s
        .add_user_defined_variable("cmp", &[sn], cmp_ty.clone())
        .unwrap();
    let sve = s
        .add_user_defined_variable("enm", &[sn], enum_ty.clone())
        .unwrap();
    let sva = s
        .add_user_defined_variable("arr", &[sn], arr_ty.clone())
        .unwrap();
    let svo = s
        .add_user_defined_variable("opq", &[sn], opq_ty.clone())
        .unwrap();
    for v in [svc, sve, sva, svo] {
        s.set_variable_chunking(v, vec![2]).unwrap();
        s.set_variable_endianness(v, NcEndianness::Big).unwrap();
    }
    s.add_variable_attribute(
        svc,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: cmp_ty.clone(),
            values: vec![cmp_fill_val],
        },
    )
    .unwrap();
    s.add_variable_attribute(
        sve,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: enum_ty.clone(),
            values: vec![enum_fill_val],
        },
    )
    .unwrap();
    s.add_variable_attribute(
        sva,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: arr_ty.clone(),
            values: vec![arr_fill_val],
        },
    )
    .unwrap();
    s.add_variable_attribute(
        svo,
        "_FillValue",
        NcAttrValue::UserDefined {
            dtype: opq_ty.clone(),
            values: vec![opq_fill_val],
        },
    )
    .unwrap();
    let mut sw =
        StreamingNetcdfWriter::create(std::io::Cursor::new(Vec::new()), s, nc4_options()).unwrap();
    sw.write_chunk_bytes(svc, &[0], &cmp_le).unwrap();
    sw.write_chunk_bytes(sve, &[0], &enum_le).unwrap();
    sw.write_chunk_bytes(sva, &[0], &arr_le).unwrap();
    sw.write_chunk_bytes(svo, &[0], &opq_le).unwrap();
    let stream_bytes = sw.finish().unwrap().into_inner();

    // 3. Nc4Appender
    let dir = tempfile::tempdir().unwrap();
    let app_path = dir.path().join("be_udt_append.nc");
    std::fs::write(&app_path, &builder_bytes).unwrap();
    let app_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&app_path)
        .unwrap();
    let mut app = Nc4Appender::open(app_file).unwrap();
    for (name, ty, raw) in [
        ("cmp_app", cmp_ty, cmp_le.as_slice()),
        ("enm_app", enum_ty, enum_le.as_slice()),
        ("arr_app", arr_ty, arr_le.as_slice()),
        ("opq_app", opq_ty, opq_le.as_slice()),
    ] {
        let mut spec = AppendVariableSpec::new::<i8>(name, vec!["n".into()]);
        spec.dtype = ty;
        app.add_variable_raw_le_with_options(&spec, Some(raw), &[], NcEndianness::Big)
            .unwrap();
    }
    drop(app.finish().unwrap());
    let app_bytes = std::fs::read(&app_path).unwrap();

    for (label, bytes, prefix) in [
        ("builder", builder_bytes.as_slice(), ""),
        ("streaming", stream_bytes.as_slice(), ""),
        ("appender", app_bytes.as_slice(), "_app"),
    ] {
        let h5 = Hdf5File::from_bytes(bytes).unwrap();
        let cmp_ds = h5.dataset(&format!("/cmp{prefix}")).unwrap();
        match cmp_ds.dtype() {
            hdf5_reader::Datatype::Compound { fields, .. } => {
                assert!(
                    matches!(
                        fields[0].datatype,
                        hdf5_reader::Datatype::FixedPoint {
                            byte_order: ByteOrder::BigEndian,
                            ..
                        }
                    ),
                    "{label}/cmp field[0]: expected BE on disk, got {:?}",
                    fields[0].datatype
                );
                assert!(
                    matches!(
                        fields[1].datatype,
                        hdf5_reader::Datatype::FloatingPoint {
                            byte_order: ByteOrder::BigEndian,
                            ..
                        }
                    ),
                    "{label}/cmp field[1]: expected BE on disk, got {:?}",
                    fields[1].datatype
                );
            }
            other => panic!("{label}/cmp: expected Compound, got {other:?}"),
        }
        for name in ["enm", "arr"] {
            let ds = h5.dataset(&format!("/{name}{prefix}")).unwrap();
            assert_eq!(
                ds.byte_order(),
                Some(ByteOrder::BigEndian),
                "{label}/{name}: expected BE on disk"
            );
        }
        let nc = NcFile::from_bytes(bytes).unwrap();
        assert_eq!(
            nc.read_variable_native_bytes(&format!("enm{prefix}"))
                .unwrap(),
            enum_le,
            "{label}/enm"
        );
        assert_eq!(
            nc.read_variable_native_bytes(&format!("arr{prefix}"))
                .unwrap(),
            arr_le,
            "{label}/arr"
        );
        assert_eq!(
            nc.read_variable_native_bytes(&format!("opq{prefix}"))
                .unwrap(),
            opq_le,
            "{label}/opq"
        );
        assert_eq!(
            nc.read_variable_native_bytes(&format!("cmp{prefix}"))
                .unwrap(),
            cmp_le,
            "{label}/cmp"
        );
    }
}

#[test]
fn empty_netcdf4_subgroups_roundtrip_and_reject_classic() {
    use netcdf_writer::{StreamingNcSchema, StreamingNetcdfWriter};

    let mut b = NcFileBuilder::new();
    b.add_group("empty_top").unwrap();
    b.add_group("nested/leaf/deep").unwrap();
    assert!(b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .is_err());
    assert!(b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .is_err());

    let (_, bytes) = b.to_vec(nc4_options()).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert!(nc.group("empty_top").is_ok());
    assert!(nc.group("nested/leaf/deep").is_ok());

    let mut s = StreamingNcSchema::new();
    s.add_group("empty_top").unwrap();
    s.add_group("nested/leaf/deep").unwrap();
    let sw =
        StreamingNetcdfWriter::create(std::io::Cursor::new(Vec::new()), s, nc4_options()).unwrap();
    let stream_bytes = sw.finish().unwrap().into_inner();
    let s_nc = NcFile::from_bytes(&stream_bytes).unwrap();
    assert!(s_nc.group("empty_top").is_ok());
    assert!(s_nc.group("nested/leaf/deep").is_ok());
}

#[test]
fn interleaved_slice_writes_with_shared_and_multiple_unlimited_dims_pad_tails() {
    use netcdf_core::{NcSliceInfo, NcSliceInfoElem};

    let mut b = NcFileBuilder::new();
    let t1 = b.add_unlimited_dimension("t1").unwrap();
    let t2 = b.add_unlimited_dimension("t2").unwrap();
    let v1 = b.add_variable::<i32>("v1", &[t1, t2]).unwrap();
    let v2 = b.add_variable::<i32>("v2", &[t1]).unwrap();
    b.set_variable_fill_value(v1, -99_i32).unwrap();

    b.write_variable_slice(
        v1,
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        },
        &[1_i32, 2, 3, 4],
    )
    .unwrap();

    // Advance shared t1 via v2 to 4 before v1 writes its next slice.
    b.write_variable_slice(
        v2,
        &NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            }],
        },
        &[10_i32, 20, 30, 40],
    )
    .unwrap();

    // Writing [2..4, 0..2] on v1 must succeed using v1's own buffered shape [2, 2].
    b.write_variable_slice(
        v1,
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 2,
                    end: 4,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        },
        &[5_i32, 6, 7, 8],
    )
    .unwrap();

    // Advance t1 again to 5 and t2 to 3 without updating v1 or v2 tails.
    let v3 = b.add_variable::<i32>("v3", &[t1, t2]).unwrap();
    b.write_variable_slice(
        v3,
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 4,
                    end: 5,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 2,
                    end: 3,
                    step: 1,
                },
            ],
        },
        &[77_i32],
    )
    .unwrap();

    let (_, bytes) = b.to_vec(nc4_options()).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.dimension("t1").unwrap().size, 5);
    assert_eq!(nc.dimension("t2").unwrap().size, 3);

    let v1_vals = nc.read_variable::<i32>("v1").unwrap();
    assert_eq!(v1_vals.shape(), &[5, 3]);
    assert_eq!(
        v1_vals.as_slice_memory_order().unwrap(),
        &[
            1, 2, -99, //
            3, 4, -99, //
            5, 6, -99, //
            7, 8, -99, //
            -99, -99, -99, //
        ]
    );

    let v2_vals = nc.read_variable::<i32>("v2").unwrap();
    assert_eq!(v2_vals.shape(), &[5]);
    assert_eq!(
        v2_vals.as_slice_memory_order().unwrap(),
        &[10, 20, 30, 40, netcdf_core::NC_FILL_INT]
    );
}

#[test]
fn nc4_builder_into_vec_preserves_compact_storage_like_to_vec() {
    use hdf5_reader::ManifestLayout;
    use netcdf_writer::ChunkingConfig;

    let build = || {
        let mut b = NcFileBuilder::new();
        b.set_chunking_config(ChunkingConfig {
            compact_threshold_bytes: Some(1024),
            ..ChunkingConfig::default()
        });
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<i32>("small", &[x]).unwrap();
        b.write_variable_native(v, &[10_i32, 20, 30, 40]).unwrap();
        b
    };

    let opts = nc4_options();
    let (_, to_vec_bytes) = build().to_vec(opts).unwrap();
    let (_, into_vec_bytes) = build().into_vec(opts).unwrap();

    for (label, bytes) in [("to_vec", &to_vec_bytes), ("into_vec", &into_vec_bytes)] {
        let h5 = Hdf5File::from_bytes(bytes).unwrap();
        assert_eq!(
            h5.dataset("small").unwrap().layout_kind(),
            ManifestLayout::Compact,
            "{label} must preserve Compact layout"
        );
        let nc = NcFile::from_bytes(bytes).unwrap();
        assert_eq!(
            nc.read_variable::<i32>("small")
                .unwrap()
                .as_slice()
                .unwrap(),
            &[10, 20, 30, 40],
            "{label} data roundtrip mismatch"
        );
    }
}

#[test]
fn nc4_builder_deflate_profile_preserves_metadata_and_orders_sizes() {
    use netcdf_writer::DeflateProfile;

    let nt = 16usize;
    let ny = 48usize;
    let nx = 48usize;
    let mut vals = Vec::with_capacity(nt * ny * nx);
    for t in 0..nt {
        for y in 0..ny {
            for x in 0..nx {
                let lat = 288.0_f32 - 22.0_f32 * ((y as f32 - 24.0) / 24.0).powi(2);
                let wave = 2.0_f32 * ((x as f32 * 0.2) + (t as f32 * 0.15)).sin();
                vals.push(lat + wave);
            }
        }
    }

    let mut sizes = Vec::new();
    for profile in [
        DeflateProfile::Fast,
        DeflateProfile::Balanced,
        DeflateProfile::Compact,
    ] {
        let mut b = NcFileBuilder::new();
        let td = b.add_dimension("time", nt as u64).unwrap();
        let yd = b.add_dimension("lat", ny as u64).unwrap();
        let xd = b.add_dimension("lon", nx as u64).unwrap();
        let v = b.add_variable::<f32>("t2m", &[td, yd, xd]).unwrap();
        b.set_variable_chunking(v, vec![8, ny as u64, nx as u64])
            .unwrap();
        b.set_variable_deflate(v, Some(1), true).unwrap();
        b.set_variable_deflate_profile(v, profile).unwrap();
        b.write_variable_native(v, &vals).unwrap();
        let (_fmt, bytes) = b.into_vec(nc4_options()).unwrap();
        let h5 = Hdf5File::from_bytes(&bytes).unwrap();
        let ds = h5.dataset("t2m").unwrap();
        let deflate_flt = ds
            .filters()
            .iter()
            .find(|f| f.id == netcdf_writer::H5_FILTER_DEFLATE)
            .unwrap();
        assert_eq!(deflate_flt.client_data, vec![1]);
        let nc = NcFile::from_bytes(&bytes).unwrap();
        assert_eq!(
            nc.read_variable::<f32>("t2m")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            vals.as_slice()
        );
        sizes.push(bytes.len());
    }
    assert!(
        sizes[2] <= sizes[1] && sizes[1] <= sizes[0],
        "expected compact ({}) <= balanced ({}) <= fast ({})",
        sizes[2],
        sizes[1],
        sizes[0]
    );
    assert!(
        sizes[1] < sizes[0],
        "expected balanced ({}) < fast ({})",
        sizes[1],
        sizes[0]
    );
}

#[test]
fn nc4_appender_commits_shared_enum_and_preserves_fill_value() {
    use netcdf_core::{NcEnumMember, NcIntegerValue};
    use netcdf_writer::{AppendVariableSpec, Nc4Appender};

    let base = NcFileBuilder::new();
    let (_fmt, base_bytes) = base.into_vec(nc4_options()).unwrap();
    let enum_ty = NcType::Enum {
        base: Box::new(NcType::Byte),
        members: vec![
            NcEnumMember {
                name: "bad".to_string(),
                value: NcIntegerValue::I8(0),
            },
            NcEnumMember {
                name: "good".to_string(),
                value: NcIntegerValue::I8(1),
            },
            NcEnumMember {
                name: "missing".to_string(),
                value: NcIntegerValue::I8(-1),
            },
        ],
    };

    let mut appender = Nc4Appender::open(std::io::Cursor::new(base_bytes)).unwrap();
    appender.add_dimension("x", 4, false).unwrap();
    appender
        .commit_datatype_path("quality", enum_ty.clone())
        .unwrap();
    // Idempotent re-commit succeeds.
    appender
        .commit_datatype_path("quality", enum_ty.clone())
        .unwrap();
    // Conflicting commit fails.
    let bad_enum = NcType::Enum {
        base: Box::new(NcType::Byte),
        members: vec![NcEnumMember {
            name: "other".to_string(),
            value: NcIntegerValue::I8(9),
        }],
    };
    assert!(appender.commit_datatype_path("quality", bad_enum).is_err());

    let mut spec1 = AppendVariableSpec::new::<i8>("flag1", vec!["x".to_string()])
        .committed_datatype("quality")
        .fill_value(-1_i8)
        .unwrap();
    spec1.dtype = enum_ty.clone();
    let mut spec2 =
        AppendVariableSpec::new::<i8>("flag2", vec!["x".to_string()]).committed_datatype("quality");
    spec2.dtype = enum_ty.clone();
    appender
        .add_variable_raw_le(&spec1, Some(&[0_u8, 1, 0xFF, 1]))
        .unwrap();
    appender
        .add_variable_raw_le(&spec2, Some(&[1_u8, 0, 1, 0]))
        .unwrap();

    let out_bytes = appender.finish().unwrap().into_inner();
    let nc = NcFile::from_bytes(&out_bytes).unwrap();
    let committed = nc.group_committed_types("").unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].0, "quality");
    assert_eq!(committed[0].1, enum_ty);
    assert_eq!(
        nc.variable("flag1")
            .unwrap()
            .attribute("_FillValue")
            .map(|a| &a.value),
        Some(&NcAttrValue::Bytes(vec![-1]))
    );
    let raw1 = nc.read_variable_raw_bytes("flag1").unwrap();
    assert_eq!(raw1, vec![0_u8, 1, 0xFF, 1]);
}

#[test]
fn writer_exclusive_paths_reject_existing_without_clobbering() {
    use netcdf_writer::{StreamingNcSchema, StreamingNetcdfWriter};

    let dir = tempfile::tempdir().unwrap();

    for atomic in [false, true] {
        let existing = dir.path().join(format!("builder_existing_{atomic}.nc"));
        std::fs::write(&existing, b"keep-builder").unwrap();

        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 2).unwrap();
        let v = b.add_variable::<i32>("v", &[x]).unwrap();
        b.write_variable_native(v, &[10_i32, 20]).unwrap();

        let err = b
            .write_path_exclusive(&existing, nc4_options(), atomic)
            .unwrap_err();
        assert!(matches!(
            err,
            netcdf_writer::Error::Io(ref io_err)
                if io_err.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep-builder");

        let fresh = dir.path().join(format!("builder_fresh_{atomic}.nc"));
        b.write_path_exclusive(&fresh, nc4_options(), atomic)
            .unwrap();
        let nc = NcFile::open(&fresh).unwrap();
        assert_eq!(
            nc.read_variable::<i32>("v").unwrap().as_slice().unwrap(),
            &[10, 20]
        );
    }

    let stream_existing = dir.path().join("stream_existing.nc");
    std::fs::write(&stream_existing, b"keep-stream").unwrap();
    let mut schema = StreamingNcSchema::new();
    let x = schema.add_dimension("x", 2).unwrap();
    let v = schema.add_variable::<i32>("v", &[x]).unwrap();

    let stream_err = match StreamingNetcdfWriter::create_path_exclusive(
        &stream_existing,
        schema.clone(),
        nc4_options(),
    ) {
        Ok(_) => panic!("expected AlreadyExists error"),
        Err(e) => e,
    };
    assert!(matches!(
        stream_err,
        netcdf_writer::Error::Guard(netcdf_writer::GuardError::Io(ref io_err))
            if io_err.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert_eq!(std::fs::read(&stream_existing).unwrap(), b"keep-stream");

    let stream_fresh = dir.path().join("stream_fresh.nc");
    let mut sw =
        StreamingNetcdfWriter::create_path_exclusive(&stream_fresh, schema, nc4_options()).unwrap();
    sw.write_slab(v, &[0], &[2], &[30_i32, 40]).unwrap();
    sw.finish().unwrap();
    let s_nc = NcFile::open(&stream_fresh).unwrap();
    assert_eq!(
        s_nc.read_variable::<i32>("v").unwrap().as_slice().unwrap(),
        &[30, 40]
    );
}
