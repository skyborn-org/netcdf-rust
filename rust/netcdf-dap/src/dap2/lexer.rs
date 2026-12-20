//! Tokenizer shared by the DAP2 DDS and DAS parsers.

use crate::error::{Error, Result};

/// Lexical token emitted from a DAP2 DDS or DAS ASCII document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    Ident(String),
    Str(String),
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Equal,
    Colon,
}

/// Tokenize a DAP2 DDS or DAS document, stripping `#` comments and unescaping strings.
pub fn tokenize(input: &str, is_das: bool) -> Result<Vec<Token>> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    let err = |msg: String| {
        if is_das {
            Error::InvalidDas(msg)
        } else {
            Error::InvalidDds(msg)
        }
    };

    while let Some(&b) = bytes.get(pos) {
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if b == b'#' {
            while let Some(&cb) = bytes.get(pos) {
                pos += 1;
                if cb == b'\n' {
                    break;
                }
            }
            continue;
        }
        match b {
            b'{' => {
                tokens.push(Token::LBrace);
                pos += 1;
            }
            b'}' => {
                tokens.push(Token::RBrace);
                pos += 1;
            }
            b'[' => {
                tokens.push(Token::LBracket);
                pos += 1;
            }
            b']' => {
                tokens.push(Token::RBracket);
                pos += 1;
            }
            b';' => {
                tokens.push(Token::Semi);
                pos += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                pos += 1;
            }
            b'=' => {
                tokens.push(Token::Equal);
                pos += 1;
            }
            b':' => {
                tokens.push(Token::Colon);
                pos += 1;
            }
            b'"' => {
                let (s, next) = read_quoted_string(bytes, pos).map_err(err)?;
                tokens.push(Token::Str(s));
                pos = next;
            }
            _ => {
                let start = pos;
                while let Some(&ib) = bytes.get(pos) {
                    if ib.is_ascii_whitespace()
                        || matches!(
                            ib,
                            b'{' | b'}' | b'[' | b']' | b';' | b',' | b'=' | b':' | b'"' | b'#'
                        )
                    {
                        break;
                    }
                    pos += 1;
                }
                let slice = bytes.get(start..pos).unwrap_or(&[]);
                let text = std::str::from_utf8(slice)
                    .map_err(|_| err("non-UTF-8 token in DAP2 metadata".to_string()))?;
                tokens.push(Token::Ident(text.to_string()));
            }
        }
    }

    Ok(tokens)
}

fn read_quoted_string(bytes: &[u8], start: usize) -> std::result::Result<(String, usize), String> {
    let mut pos = start + 1;
    let mut out = Vec::new();
    while let Some(&b) = bytes.get(pos) {
        pos += 1;
        if b == b'"' {
            let text = String::from_utf8(out)
                .map_err(|_| "DAP2 quoted string is not valid UTF-8".to_string())?;
            return Ok((text, pos));
        }
        if b != b'\\' {
            out.push(b);
            continue;
        }
        let Some(&esc) = bytes.get(pos) else {
            return Err("unterminated escape sequence in DAP2 string".to_string());
        };
        pos += 1;
        match esc {
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'\\' => out.push(b'\\'),
            b'"' => out.push(b'"'),
            b'x' => {
                let hi = bytes.get(pos).copied().ok_or("truncated \\x escape")?;
                let lo = bytes.get(pos + 1).copied().ok_or("truncated \\x escape")?;
                let val = (hex_digit(hi)? << 4) | hex_digit(lo)?;
                out.push(val);
                pos += 2;
            }
            d if matches!(d, b'0'..=b'7') => {
                let mut val = u32::from(d - b'0');
                for _ in 0..2 {
                    if let Some(&od) = bytes.get(pos) {
                        if matches!(od, b'0'..=b'7') {
                            val = val * 8 + u32::from(od - b'0');
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                let byte =
                    u8::try_from(val).map_err(|_| "octal escape out of range".to_string())?;
                out.push(byte);
            }
            other => out.push(other),
        }
    }
    Err("unterminated quoted string in DAP2 metadata".to_string())
}

fn hex_digit(b: u8) -> std::result::Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex digit '{}' in \\x escape", b as char)),
    }
}

/// Cursor over a tokenized DAP2 metadata stream.
pub struct TokenCursor {
    tokens: Vec<Token>,
    pos: usize,
    is_das: bool,
}

impl TokenCursor {
    pub fn new(tokens: Vec<Token>, is_das: bool) -> Self {
        Self {
            tokens,
            pos: 0,
            is_das,
        }
    }

    pub fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    pub fn next(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    pub fn err(&self, msg: impl Into<String>) -> Error {
        if self.is_das {
            Error::InvalidDas(msg.into())
        } else {
            Error::InvalidDds(msg.into())
        }
    }

    pub fn expect_ident(&mut self, context: &str) -> Result<String> {
        match self.next() {
            Some(Token::Ident(s)) => Ok(s),
            Some(other) => {
                Err(self.err(format!("expected identifier for {context}, got {other:?}")))
            }
            None => Err(self.err(format!("unexpected EOF expecting {context}"))),
        }
    }

    pub fn expect_name(&mut self, context: &str) -> Result<String> {
        match self.next() {
            Some(Token::Ident(s)) | Some(Token::Str(s)) => Ok(s),
            Some(other) => Err(self.err(format!("expected name for {context}, got {other:?}"))),
            None => Err(self.err(format!("unexpected EOF expecting {context}"))),
        }
    }

    pub fn expect_token(&mut self, expected: &Token, label: &str) -> Result<()> {
        match self.next() {
            Some(ref tok) if tok == expected => Ok(()),
            Some(other) => Err(self.err(format!("expected {label}, got {other:?}"))),
            None => Err(self.err(format!("unexpected EOF expecting {label}"))),
        }
    }
}
