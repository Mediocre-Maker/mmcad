//! Zero-dependency bounded RFC 8259 JSON parser and deterministic serializer.

use crate::math::{canon_f32, canon_f64};
use std::fmt::Write as _;

const MAX_JSON_DEPTH: usize = 64;

/// Ordered JSON value preserving deterministic insertion order in objects.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn obj(entries: Vec<(&str, JsonVal)>) -> Self {
        Self::Obj(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn num(v: f64) -> Self {
        if v.is_finite() {
            Self::Num(canon_f64(v))
        } else {
            Self::Null
        }
    }

    pub fn num_f32(v: f32) -> Self {
        if v.is_finite() {
            Self::Num(canon_f32(v) as f64)
        } else {
            Self::Null
        }
    }

    pub fn usize_val(v: usize) -> Self {
        Self::Num(v as f64)
    }

    pub fn i64_val(v: i64) -> Self {
        Self::Num(v as f64)
    }

    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= 9_007_199_254_740_992.0 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Obj(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    pub fn obj_push(&mut self, key: impl Into<String>, val: JsonVal) {
        if let Self::Obj(entries) = self {
            let k = key.into();
            if let Some((_, existing)) = entries.iter_mut().find(|(ek, _)| ek == &k) {
                *existing = val;
            } else {
                entries.push((k, val));
            }
        }
    }

    /// Render as a single compact valid JSON line.
    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Render with 2-space indentation for human-readable schema display.
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Num(n) => write_json_num(*n, out),
            Self::Str(s) => write_json_str(s, out),
            Self::Arr(items) => {
                out.push('[');
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    it.write_compact(out);
                }
                out.push(']');
            }
            Self::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null | Self::Bool(_) | Self::Num(_) | Self::Str(_) => self.write_compact(out),
            Self::Arr(items) if items.is_empty() => out.push_str("[]"),
            Self::Arr(items) => {
                out.push_str("[\n");
                for (i, it) in items.iter().enumerate() {
                    push_indent(out, indent + 2);
                    it.write_pretty(out, indent + 2);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            Self::Obj(entries) if entries.is_empty() => out.push_str("{}"),
            Self::Obj(entries) => {
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    push_indent(out, indent + 2);
                    write_json_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

pub fn write_json_num(raw: f64, out: &mut String) {
    if !raw.is_finite() {
        out.push_str("null");
        return;
    }
    let c = canon_f64(raw);
    if c.fract() == 0.0 && c.abs() <= 9_007_199_254_740_992.0 {
        let _ = write!(out, "{}", c as i64);
    } else {
        let _ = write!(out, "{c}");
    }
}

pub fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse a bounded RFC 8259 JSON document.
pub fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!(
            "JSON trailing token at byte offset {}",
            p.pos
        ));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeds {MAX_JSON_DEPTH}"));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "JSON unexpected end of input".to_string())?;
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => Ok(JsonVal::Num(self.parse_number()?)),
            other => Err(format!(
                "JSON unexpected byte 0x{other:02x} at offset {}",
                self.pos
            )),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("JSON invalid literal at offset {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("JSON truncated \\u escape".to_string());
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let d = self.bytes[self.pos];
            self.pos += 1;
            let nib = match d {
                b'0'..=b'9' => (d - b'0') as u16,
                b'a'..=b'f' => (d - b'a' + 10) as u16,
                b'A'..=b'F' => (d - b'A' + 10) as u16,
                _ => return Err("JSON invalid hex digit in \\u escape".to_string()),
            };
            val = (val << 4) | nib;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("JSON expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "JSON invalid UTF-8 string".to_string())?;
                s.push_str(chunk);
            }
            let b = self
                .peek()
                .ok_or_else(|| "JSON unterminated string".to_string())?;
            if b == b'"' {
                self.pos += 1;
                return Ok(s);
            }
            if b < 0x20 {
                return Err(format!("JSON unescaped control byte 0x{b:02x}"));
            }
            // Escape sequence
            self.pos += 1;
            let esc = self
                .peek()
                .ok_or_else(|| "JSON truncated escape".to_string())?;
            self.pos += 1;
            match esc {
                b'"' => s.push('"'),
                b'\\' => s.push('\\'),
                b'/' => s.push('/'),
                b'b' => s.push('\x08'),
                b'f' => s.push('\x0c'),
                b'n' => s.push('\n'),
                b'r' => s.push('\r'),
                b't' => s.push('\t'),
                b'u' => {
                    let hi = self.parse_hex4()?;
                    let ch = if (0xD800..=0xDBFF).contains(&hi) {
                        if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                            return Err("JSON missing low surrogate after high surrogate".to_string());
                        }
                        self.pos += 2;
                        let lo = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&lo) {
                            return Err("JSON invalid low surrogate".to_string());
                        }
                        let code = 0x10000
                            + (((hi - 0xD800) as u32) << 10)
                            + ((lo - 0xDC00) as u32);
                        char::from_u32(code)
                            .ok_or_else(|| "JSON invalid Unicode scalar".to_string())?
                    } else if (0xDC00..=0xDFFF).contains(&hi) {
                        return Err("JSON unexpected lone low surrogate".to_string());
                    } else {
                        char::from_u32(hi as u32)
                            .ok_or_else(|| "JSON invalid Unicode escape".to_string())?
                    };
                    s.push(ch);
                }
                other => return Err(format!("JSON invalid escape '\\{}'", other as char)),
            }
        }
        Err("JSON unterminated string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("JSON invalid number at offset {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("JSON invalid fractional part at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("JSON invalid exponent at offset {start}"));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "JSON invalid number UTF-8".to_string())?;
        let val: f64 = slice
            .parse()
            .map_err(|e| format!("JSON number parse error '{slice}': {e}"))?;
        if !val.is_finite() {
            return Err(format!("JSON non-finite number '{slice}'"));
        }
        Ok(canon_f64(val))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("JSON expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("JSON expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val(depth)?;
            entries.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err(format!("JSON expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_roundtrip_and_rejects() {
        let src = r#"{"a":1,"b":[-0.0,true,null,"hi\n\u0041\uD83D\uDE00"],"c":{"k":"v"}}"#;
        let parsed = parse_json(src).unwrap();
        assert_eq!(parsed.get("a").unwrap().as_u64(), Some(1));
        assert_eq!(
            parsed.get("b").unwrap().as_array().unwrap()[3].as_str(),
            Some("hi\nA\u{1F600}")
        );
        let out = parsed.to_compact_string();
        assert!(!out.contains('\n'));
        assert_eq!(parse_json(&out).unwrap(), parsed);
        assert!(parse_json("{\"a\":1} trailing").is_err());
        assert!(parse_json(&format!("{}0{}", "[".repeat(70), "]".repeat(70))).is_err());
        assert!(parse_json("1e999").is_err());
    }
}
