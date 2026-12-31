//! Zero-dependency JSON parser and serializer.

use std::collections::BTreeMap;
use std::fmt;

use crate::error::MixedLmError;

/// Represents a JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite IEEE-754 floating-point number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with sorted keys for deterministic serialization.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document from a string slice.
    pub fn parse(input: &str) -> Result<Self, MixedLmError> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(MixedLmError::ParseError(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Returns object reference if this value is an object.
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, MixedLmError> {
        match self {
            Self::Object(m) => Ok(m),
            _ => Err(MixedLmError::ParseError("expected JSON object".to_string())),
        }
    }

    /// Returns array slice if this value is an array.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Returns string slice if this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns `bool` if this value is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `f64` if this value is a number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) if x.is_finite() => Some(*x),
            _ => None,
        }
    }

    /// Returns `usize` if this value is a non-negative integer within range.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x) if x.is_finite() && *x >= 0.0 && (*x - x.trunc()).abs() < 1e-9 => {
                if *x <= (usize::MAX as f64) {
                    Some(*x as usize)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Looks up a field on an object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(m) => m.get(key),
            _ => None,
        }
    }

    /// Serializes to compact JSON.
    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, None, 0);
        out
    }

    /// Serializes to pretty-printed JSON with 2-space indentation.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, Some(2), 0);
        out
    }

    fn write_json(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if !x.is_finite() {
                    out.push_str("null");
                } else if *x == 0.0 {
                    out.push('0');
                } else {
                    let s = format!("{x:.15}");
                    if s.contains('.') && !s.contains('e') && !s.contains('E') {
                        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                        out.push_str(trimmed);
                    } else {
                        out.push_str(&s);
                    }
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                let primitives_only = arr.iter().all(|v| {
                    matches!(
                        v,
                        Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_)
                    )
                });
                out.push('[');
                if let Some(ind) = indent {
                    if primitives_only && arr.len() <= 16 {
                        for (i, v) in arr.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            v.write_json(out, None, depth + 1);
                        }
                        out.push(']');
                        return;
                    }
                    for (i, v) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('\n');
                        for _ in 0..((depth + 1) * ind) {
                            out.push(' ');
                        }
                        v.write_json(out, indent, depth + 1);
                    }
                    out.push('\n');
                    for _ in 0..(depth * ind) {
                        out.push(' ');
                    }
                } else {
                    for (i, v) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        v.write_json(out, None, depth + 1);
                    }
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                if let Some(ind) = indent {
                    for (i, (k, v)) in map.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('\n');
                        for _ in 0..((depth + 1) * ind) {
                            out.push(' ');
                        }
                        write_escaped_str(out, k);
                        out.push_str(": ");
                        v.write_json(out, indent, depth + 1);
                    }
                    out.push('\n');
                    for _ in 0..(depth * ind) {
                        out.push(' ');
                    }
                } else {
                    for (i, (k, v)) in map.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_escaped_str(out, k);
                        out.push(':');
                        v.write_json(out, None, depth + 1);
                    }
                }
                out.push('}');
            }
        }
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_json_compact())
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                out.push_str(&format!("\\u{code:04x}"));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, MixedLmError> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| MixedLmError::ParseError("unexpected EOF".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, MixedLmError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| MixedLmError::ParseError("unexpected EOF".to_string()))?;
        match b {
            b'n' => self.parse_null(),
            b't' | b'f' => self.parse_bool(),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(MixedLmError::ParseError(format!(
                "unexpected byte '{}' at {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, MixedLmError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(MixedLmError::ParseError(format!(
                "invalid token at {}",
                self.pos
            )))
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue, MixedLmError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(MixedLmError::ParseError(format!(
                "invalid boolean at {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, MixedLmError> {
        let q = self.next_byte()?;
        if q != b'"' {
            return Err(MixedLmError::ParseError("expected '\"'".to_string()));
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next_byte()? != b'\\' || self.next_byte()? != b'u' {
                                    return Err(MixedLmError::ParseError(
                                        "invalid UTF-16 surrogate pair".to_string(),
                                    ));
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(MixedLmError::ParseError(
                                        "invalid UTF-16 low surrogate".to_string(),
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    MixedLmError::ParseError("invalid unicode scalar".to_string())
                                })?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    MixedLmError::ParseError("invalid unicode scalar".to_string())
                                })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(MixedLmError::ParseError(format!(
                                "invalid escape sequence \\{}",
                                esc as char
                            )))
                        }
                    }
                }
                c if c < 0x80 => out.push(c as char),
                c => {
                    let start = self.pos - 1;
                    let width = if c & 0b1110_0000 == 0b1100_0000 {
                        2
                    } else if c & 0b1111_0000 == 0b1110_0000 {
                        3
                    } else if c & 0b1111_1000 == 0b1111_0000 {
                        4
                    } else {
                        return Err(MixedLmError::ParseError(
                            "invalid UTF-8 lead byte".to_string(),
                        ));
                    };
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(MixedLmError::ParseError(
                            "truncated UTF-8 sequence".to_string(),
                        ));
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|e| MixedLmError::ParseError(format!("invalid UTF-8: {e}")))?;
                    out.push_str(slice);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, MixedLmError> {
        let mut acc = 0u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(MixedLmError::ParseError(
                        "invalid hex digit in \\u escape".to_string(),
                    ))
                }
            };
            acc = (acc << 4) | d;
        }
        Ok(acc)
    }

    fn parse_number(&mut self) -> Result<JsonValue, MixedLmError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
        } else if matches!(self.peek(), Some(b'1'..=b'9')) {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        } else {
            return Err(MixedLmError::ParseError(format!(
                "invalid number at {start}"
            )));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(MixedLmError::ParseError(format!(
                    "expected digit after decimal point at {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(MixedLmError::ParseError(format!(
                    "expected digit in exponent at {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| MixedLmError::ParseError(format!("utf8 error: {e}")))?;
        let val: f64 = s
            .parse()
            .map_err(|e| MixedLmError::ParseError(format!("float parse error '{s}': {e}")))?;
        if !val.is_finite() {
            return Err(MixedLmError::ParseError(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, MixedLmError> {
        self.next_byte()?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                other => {
                    return Err(MixedLmError::ParseError(format!(
                        "expected ',' or ']' in array, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, MixedLmError> {
        self.next_byte()?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(MixedLmError::ParseError(
                    "expected ':' after object key".to_string(),
                ));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                other => {
                    return Err(MixedLmError::ParseError(format!(
                        "expected ',' or '}}' in object, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }
}
