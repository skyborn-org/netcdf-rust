//! Recursive-descent parser for DAP2 Dataset Descriptor Structure (`.dds`) documents.

use crate::dap2::lexer::{tokenize, Token, TokenCursor};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{DapDatasetMeta, DapDim, DapGroup, DapPrimitive, DapVar, DapVarKind};
use crate::url::DapVersion;

/// Parse a DAP2 `.dds` ASCII document into [`DapDatasetMeta`].
pub fn parse_dds(input: &str, limits: &DapLimits) -> Result<DapDatasetMeta> {
    limits.check_response_bytes(u64::try_from(input.len()).unwrap_or(u64::MAX))?;
    let tokens = tokenize(input, false)?;
    let mut cursor = TokenCursor::new(tokens, false);

    let keyword = cursor.expect_ident("Dataset")?;
    if !keyword.eq_ignore_ascii_case("dataset") {
        return Err(Error::InvalidDds(format!(
            "expected 'Dataset' root keyword, got '{keyword}'"
        )));
    }
    cursor.expect_token(&Token::LBrace, "'{'")?;

    let mut variables = Vec::new();
    while let Some(tok) = cursor.peek() {
        if *tok == Token::RBrace {
            break;
        }
        variables.push(parse_var_decl(&mut cursor, limits, 0)?);
    }
    cursor.expect_token(&Token::RBrace, "'}'")?;

    let name = cursor.expect_name("dataset name")?;
    cursor.expect_token(&Token::Semi, "';'")?;
    if let Some(extra) = cursor.peek() {
        return Err(Error::InvalidDds(format!(
            "unexpected trailing token after DDS root block: {extra:?}"
        )));
    }

    let mut root = DapGroup::empty("/");
    // Populate root shared dimension entries from declared named dimensions.
    for var in &variables {
        for dim in var.effective_dims() {
            if let Some(dim_name) = &dim.name {
                if !root
                    .dimensions
                    .iter()
                    .any(|existing| existing.name.as_deref() == Some(dim_name.as_str()))
                {
                    root.dimensions.push(dim.clone());
                }
            }
        }
    }
    root.variables = variables;

    Ok(DapDatasetMeta {
        name,
        version: DapVersion::Dap2,
        dap_version: Some("2.0".to_string()),
        dmr_version: None,
        root,
        extra_containers: Vec::new(),
    })
}

fn parse_var_decl(cursor: &mut TokenCursor, limits: &DapLimits, depth: usize) -> Result<DapVar> {
    limits.check_nesting_depth(depth)?;
    let type_kw = cursor.expect_ident("variable type")?;
    let lower = type_kw.to_ascii_lowercase();

    match lower.as_str() {
        "structure" | "sequence" => {
            let is_sequence = lower == "sequence";
            cursor.expect_token(&Token::LBrace, "'{'")?;
            let mut fields = Vec::new();
            while let Some(tok) = cursor.peek() {
                if *tok == Token::RBrace {
                    break;
                }
                fields.push(parse_var_decl(cursor, limits, depth + 1)?);
            }
            cursor.expect_token(&Token::RBrace, "'}'")?;
            let label = if is_sequence {
                "Sequence name"
            } else {
                "Structure name"
            };
            let name = cursor.expect_name(label)?;
            let dims = parse_dims(cursor)?;
            cursor.expect_token(&Token::Semi, "';'")?;
            let kind = if is_sequence {
                DapVarKind::Sequence { fields }
            } else {
                DapVarKind::Structure { fields }
            };
            Ok(DapVar {
                name,
                kind,
                dims,
                maps: Vec::new(),
                attributes: Vec::new(),
            })
        }
        "grid" => parse_grid_decl(cursor, limits, depth),
        _ => {
            let primitive = DapPrimitive::parse_dap2(&type_kw)
                .ok_or_else(|| Error::InvalidDds(format!("unsupported DAP2 type '{type_kw}'")))?;
            let name = cursor.expect_name("variable name")?;
            let dims = parse_dims(cursor)?;
            cursor.expect_token(&Token::Semi, "';'")?;
            Ok(DapVar {
                name,
                kind: DapVarKind::Primitive(primitive),
                dims,
                maps: Vec::new(),
                attributes: Vec::new(),
            })
        }
    }
}

fn parse_grid_decl(cursor: &mut TokenCursor, limits: &DapLimits, depth: usize) -> Result<DapVar> {
    cursor.expect_token(&Token::LBrace, "'{'")?;
    let array_kw = cursor.expect_ident("ARRAY")?;
    if !array_kw.eq_ignore_ascii_case("array") {
        return Err(Error::InvalidDds(format!(
            "expected 'ARRAY' in Grid declaration, got '{array_kw}'"
        )));
    }
    cursor.expect_token(&Token::Colon, "':'")?;
    let array = parse_var_decl(cursor, limits, depth + 1)?;

    let maps_kw = cursor.expect_ident("MAPS")?;
    if !maps_kw.eq_ignore_ascii_case("maps") {
        return Err(Error::InvalidDds(format!(
            "expected 'MAPS' in Grid declaration, got '{maps_kw}'"
        )));
    }
    cursor.expect_token(&Token::Colon, "':'")?;

    let mut maps = Vec::new();
    while let Some(tok) = cursor.peek() {
        if *tok == Token::RBrace {
            break;
        }
        maps.push(parse_var_decl(cursor, limits, depth + 1)?);
    }
    cursor.expect_token(&Token::RBrace, "'}'")?;
    let name = cursor.expect_name("Grid name")?;
    let dims = parse_dims(cursor)?;
    cursor.expect_token(&Token::Semi, "';'")?;

    let map_names = maps.iter().map(|m| m.name.clone()).collect();
    Ok(DapVar {
        name,
        kind: DapVarKind::Grid {
            array: Box::new(array),
            maps,
        },
        dims,
        maps: map_names,
        attributes: Vec::new(),
    })
}

fn parse_dims(cursor: &mut TokenCursor) -> Result<Vec<DapDim>> {
    let mut dims = Vec::new();
    while matches!(cursor.peek(), Some(Token::LBracket)) {
        cursor.next();
        let first = cursor.expect_name("dimension name or size")?;
        let dim = if matches!(cursor.peek(), Some(Token::Equal)) {
            cursor.next();
            let size_tok = cursor.expect_ident("dimension size")?;
            let size = size_tok.parse::<u64>().map_err(|_| {
                Error::InvalidDds(format!("invalid dimension size '{size_tok}' for '{first}'"))
            })?;
            DapDim {
                name: Some(first),
                size,
            }
        } else {
            let size = first
                .parse::<u64>()
                .map_err(|_| Error::InvalidDds(format!("invalid anonymous dimension '{first}'")))?;
            DapDim { name: None, size }
        };
        cursor.expect_token(&Token::RBracket, "']'")?;
        dims.push(dim);
    }
    Ok(dims)
}
