//! Pure-Rust CDL lexer with 1-based line and column diagnostics.

use crate::ast::{IntSuffix, Span};
use crate::{CdlError, Result};

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TokenKind {
    Ident(String),
    Str(String),
    Char(u8),
    Hex(Vec<u8>, String),
    Int {
        raw: String,
        value: i128,
        unsigned_value: Option<u128>,
        suffix: IntSuffix,
    },
    Float {
        raw: String,
        value: f64,
        is_f32: bool,
    },
    LBrace,
    RBrace,
    LParen,
    RParen,
    Semi,
    Comma,
    Colon,
    Equals,
    Star,
    Plus,
    Minus,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) span: Span,
}

pub(crate) fn tokenize(input: &str) -> Result<Vec<Token>> {
    let mut lexer = Lexer {
        input,
        pos: 0,
        line: 1,
        col: 1,
    };
    let mut tokens = Vec::new();
    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.kind == TokenKind::Eof;
        tokens.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(tokens)
}

struct Lexer<'a> {
    input: &'a str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn span(&self) -> Span {
        Span::new(self.line, self.col)
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn peek_next(&self) -> Option<char> {
        let mut chars = self.input[self.pos..].chars();
        chars.next()?;
        chars.next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn err(&self, span: Span, message: impl Into<String>) -> CdlError {
        CdlError::Syntax {
            line: span.line,
            column: span.column,
            message: message.into(),
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<()> {
        loop {
            match self.peek() {
                Some(c) if c.is_whitespace() => {
                    self.bump();
                }
                Some('/') if self.peek_next() == Some('/') => {
                    while let Some(c) = self.bump() {
                        if c == '\n' {
                            break;
                        }
                    }
                }
                Some('/') if self.peek_next() == Some('*') => {
                    let start = self.span();
                    self.bump();
                    self.bump();
                    let mut closed = false;
                    while let Some(c) = self.bump() {
                        if c == '*' && self.peek() == Some('/') {
                            self.bump();
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        return Err(self.err(start, "unterminated block comment"));
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn next_token(&mut self) -> Result<Token> {
        self.skip_ws_and_comments()?;
        let span = self.span();
        let Some(ch) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
            });
        };

        let kind = match ch {
            '{' => {
                self.bump();
                TokenKind::LBrace
            }
            '}' => {
                self.bump();
                TokenKind::RBrace
            }
            '(' => {
                self.bump();
                TokenKind::LParen
            }
            ')' => {
                self.bump();
                TokenKind::RParen
            }
            ';' => {
                self.bump();
                TokenKind::Semi
            }
            ',' => {
                self.bump();
                TokenKind::Comma
            }
            ':' => {
                self.bump();
                TokenKind::Colon
            }
            '=' => {
                self.bump();
                TokenKind::Equals
            }
            '*' => {
                self.bump();
                TokenKind::Star
            }
            '+' => {
                self.bump();
                TokenKind::Plus
            }
            '-' => {
                self.bump();
                TokenKind::Minus
            }
            '"' => TokenKind::Str(self.lex_string(span)?),
            '\'' => TokenKind::Char(self.lex_char(span)?),
            '0' if matches!(self.peek_next(), Some('x' | 'X')) => self.lex_hex(span)?,
            c if c.is_ascii_digit() => self.lex_number(span)?,
            '.' if self.peek_next().is_some_and(|n| n.is_ascii_digit()) => self.lex_number(span)?,
            c if is_ident_start(c) => TokenKind::Ident(self.lex_ident()?),
            other => {
                return Err(self.err(span, format!("unexpected character '{other}'")));
            }
        };

        Ok(Token { kind, span })
    }

    fn lex_ident(&mut self) -> Result<String> {
        let mut out = String::new();
        while let Some(c) = self.peek() {
            if c == '\\' {
                let esc_span = self.span();
                self.bump();
                let Some(next) = self.bump() else {
                    return Err(self.err(esc_span, "dangling backslash in identifier"));
                };
                out.push(next);
            } else if is_ident_continue(c) {
                self.bump();
                out.push(c);
            } else {
                break;
            }
        }
        Ok(out)
    }

    fn lex_escape(&mut self, start: Span) -> Result<u8> {
        let Some(esc) = self.bump() else {
            return Err(self.err(start, "unterminated escape sequence"));
        };
        let byte = match esc {
            'n' => b'\n',
            'r' => b'\r',
            't' => b'\t',
            'b' => 0x08,
            'f' => 0x0c,
            'v' => 0x0b,
            '\\' => b'\\',
            '"' => b'"',
            '\'' => b'\'',
            'x' | 'X' => {
                let d1 = self
                    .bump()
                    .ok_or_else(|| self.err(start, "incomplete hex escape sequence"))?;
                let d2 = self
                    .bump()
                    .ok_or_else(|| self.err(start, "incomplete hex escape sequence"))?;
                let pair = format!("{d1}{d2}");
                u8::from_str_radix(&pair, 16)
                    .map_err(|_| self.err(start, format!("invalid hex escape '\\x{pair}'")))?
            }
            c @ '0'..='7' => {
                let mut digits = String::from(c);
                for _ in 0..2 {
                    if let Some(d @ '0'..='7') = self.peek() {
                        digits.push(d);
                        self.bump();
                    } else {
                        break;
                    }
                }
                u8::from_str_radix(&digits, 8)
                    .map_err(|_| self.err(start, format!("invalid octal escape '\\{digits}'")))?
            }
            other => {
                return Err(self.err(start, format!("unknown escape sequence '\\{other}'")));
            }
        };
        Ok(byte)
    }

    fn lex_string(&mut self, start: Span) -> Result<String> {
        self.bump(); // opening '"'
        let mut bytes = Vec::new();
        loop {
            let Some(c) = self.bump() else {
                return Err(self.err(start, "unterminated string literal"));
            };
            match c {
                '"' => break,
                '\\' => {
                    let esc_span = self.span();
                    bytes.push(self.lex_escape(esc_span)?);
                }
                other => {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(other.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8(bytes)
            .map_err(|e| self.err(start, format!("string literal is not valid UTF-8: {e}")))
    }

    fn lex_char(&mut self, start: Span) -> Result<u8> {
        self.bump(); // opening '\''
        let byte = match self.bump() {
            None => return Err(self.err(start, "unterminated character literal")),
            Some('\\') => {
                let esc_span = self.span();
                self.lex_escape(esc_span)?
            }
            Some(c) if c.is_ascii() => c as u8,
            Some(c) => {
                return Err(self.err(
                    start,
                    format!("non-ASCII character literal '{c}' is not supported"),
                ));
            }
        };
        match self.bump() {
            Some('\'') => Ok(byte),
            _ => Err(self.err(start, "unterminated character literal")),
        }
    }

    fn lex_hex(&mut self, start: Span) -> Result<TokenKind> {
        self.bump(); // '0'
        self.bump(); // 'x' / 'X'
        let mut hex = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_hexdigit() {
                hex.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if hex.is_empty() {
            return Err(self.err(start, "hex literal must contain at least one hex digit"));
        }
        let raw = format!("0x{hex}");
        let padded = if hex.len() % 2 == 1 {
            format!("0{hex}")
        } else {
            hex
        };
        let mut bytes = Vec::with_capacity(padded.len() / 2);
        let raw_bytes = padded.as_bytes();
        let mut idx = 0usize;
        while idx < raw_bytes.len() {
            let chunk = std::str::from_utf8(&raw_bytes[idx..idx + 2])
                .map_err(|_| self.err(start, "invalid hex literal"))?;
            let b = u8::from_str_radix(chunk, 16)
                .map_err(|_| self.err(start, format!("invalid hex byte '{chunk}'")))?;
            bytes.push(b);
            idx += 2;
        }
        Ok(TokenKind::Hex(bytes, raw))
    }

    fn lex_number(&mut self, start: Span) -> Result<TokenKind> {
        let mut raw = String::new();
        let mut is_float = false;

        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                raw.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if self.peek() == Some('.') {
            is_float = true;
            raw.push('.');
            self.bump();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    raw.push(c);
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            raw.push(self.bump().unwrap_or('e'));
            if matches!(self.peek(), Some('+' | '-')) {
                raw.push(self.bump().unwrap_or('+'));
            }
            let exp_start = raw.len();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    raw.push(c);
                    self.bump();
                } else {
                    break;
                }
            }
            if raw.len() == exp_start {
                return Err(self.err(
                    start,
                    format!("invalid exponent in numeric literal '{raw}'"),
                ));
            }
        }

        let mut suffix_raw = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                suffix_raw.push(c);
                self.bump();
            } else {
                break;
            }
        }
        let suffix_lc = suffix_raw.to_ascii_lowercase();
        let full_raw = format!("{raw}{suffix_raw}");

        if is_float || matches!(suffix_lc.as_str(), "f" | "d") {
            let is_f32 = match suffix_lc.as_str() {
                "" | "d" => false,
                "f" => true,
                other => {
                    return Err(self.err(
                        start,
                        format!("invalid floating-point suffix '{other}' in '{full_raw}'"),
                    ));
                }
            };
            let value = if is_f32 {
                let parsed = raw.parse::<f32>().map_err(|e| {
                    self.err(start, format!("invalid float literal '{full_raw}': {e}"))
                })?;
                f64::from(parsed)
            } else {
                raw.parse::<f64>().map_err(|e| {
                    self.err(start, format!("invalid float literal '{full_raw}': {e}"))
                })?
            };
            return Ok(TokenKind::Float {
                raw: full_raw,
                value,
                is_f32,
            });
        }

        let suffix = match suffix_lc.as_str() {
            "" => IntSuffix::None,
            "b" => IntSuffix::Byte,
            "ub" => IntSuffix::UByte,
            "s" => IntSuffix::Short,
            "us" => IntSuffix::UShort,
            "l" => IntSuffix::Int,
            "u" | "ul" => IntSuffix::UInt,
            "ll" => IntSuffix::Int64,
            "ull" => IntSuffix::UInt64,
            other => {
                return Err(self.err(
                    start,
                    format!("invalid integer suffix '{other}' in '{full_raw}'"),
                ));
            }
        };
        let unsigned_value = raw.parse::<u128>().ok();
        let value = raw
            .parse::<i128>()
            .map_err(|e| self.err(start, format!("invalid integer literal '{full_raw}': {e}")))?;
        Ok(TokenKind::Int {
            raw: full_raw,
            value,
            unsigned_value,
            suffix,
        })
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == '\\'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+' | '@' | '#')
}
