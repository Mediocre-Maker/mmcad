//! Candidate A (Mmcad-Pipe): In-distribution declarative/pipeline modeling dialect.
//!
//! Grammar overview:
//!   stmt  := ID '=' expr | expr
//!   expr  := pipe_item ('|' pipe_item)*
//!   item  := call | ID | scalar_expr | tuple | list
//!   call  := ID '(' [arg (',' arg)*] ')'
//!   arg   := [ID '='] expr

use mmcad_core::boolean::BoolOp;
use mmcad_core::math::Vec3;
use mmcad_core::selector::{EdgeSelector, FaceSelector};
use mmcad_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Pipe,
    EqEq,
    Ne,
    Ge,
    Gt,
    Le,
    Lt,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Newline,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span(u64);

impl Span {
    #[inline(always)]
    const fn new(line: u32, col: u32) -> Self {
        Self(((line as u64) << 32) | (col as u64))
    }
    #[inline(always)]
    const fn line(self) -> u32 {
        (self.0 >> 32) as u32
    }
    #[inline(always)]
    const fn col(self) -> u32 {
        self.0 as u32
    }
}

#[derive(Clone, Copy)]
struct Ctx<'a> {
    span: Span,
    op: &'a str,
    is_pipe: bool,
}

impl<'a> Ctx<'a> {
    #[inline(always)]
    const fn bare(span: Span) -> Self {
        Self { span, op: "", is_pipe: false }
    }
    #[inline(always)]
    const fn call(span: Span, op: &'a str) -> Self {
        Self { span, op, is_pipe: false }
    }
    #[inline(always)]
    const fn pipe(span: Span, op: &'a str) -> Self {
        Self { span, op, is_pipe: true }
    }
}

impl std::fmt::Display for Ctx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}, col {}", self.span.line(), self.span.col())?;
        if !self.op.is_empty() {
            if self.is_pipe {
                write!(f, ": | {}()", self.op)?;
            } else {
                write!(f, ": {}()", self.op)?;
            }
        }
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn fmt_msg(ctx: &Ctx<'_>, msg: &str) -> String {
    format!("{ctx}: {msg}")
}

#[cold]
#[inline(never)]
fn fmt_args(ctx: &Ctx<'_>, args: std::fmt::Arguments<'_>) -> String {
    format!("{ctx}: {args}")
}

#[cold]
#[inline(never)]
fn fmt_missing(ctx: &Ctx<'_>, what: &str) -> String {
    format!("{ctx}: missing {what}")
}

#[cold]
#[inline(never)]
fn fmt_display(ctx: &Ctx<'_>, err: &dyn std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

#[inline(always)]
fn err_msg<T>(ctx: &Ctx<'_>, msg: &str) -> Result<T, String> {
    Err(fmt_msg(ctx, msg))
}

#[inline(always)]
fn err_fmt<T>(ctx: &Ctx<'_>, args: std::fmt::Arguments<'_>) -> Result<T, String> {
    Err(fmt_args(ctx, args))
}

#[inline(always)]
fn err_missing<T>(ctx: &Ctx<'_>, what: &str) -> Result<T, String> {
    Err(fmt_missing(ctx, what))
}

#[inline(always)]
fn req_opt<T>(opt: Option<T>, ctx: &Ctx<'_>, what: &str) -> Result<T, String> {
    match opt {
        Some(v) => Ok(v),
        None => err_missing(ctx, what),
    }
}

#[inline(always)]
fn map_err_ctx<T, E: std::fmt::Display>(res: Result<T, E>, ctx: &Ctx<'_>) -> Result<T, String> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(fmt_display(ctx, &e)),
    }
}

#[inline(never)]
fn parse_count_ctx(val: f64, param: &str, min_val: usize, ctx: &Ctx<'_>) -> Result<usize, String> {
    crate::parse_count(val, param, min_val, &ctx.to_string())
}

#[inline(never)]
fn ensure_finite_verts(verts: &[Vec3], ctx: &Ctx<'_>) -> Result<(), String> {
    if verts.iter().any(|v| !v.is_finite()) {
        err_msg(ctx, "non-finite vertex coordinates after transform")
    } else {
        Ok(())
    }
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn tokenize(src: &str) -> Result<Vec<(Tok, Span)>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut line = 1u32;
    let mut col = 1u32;
    let mut depth = 0i32;

    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            if c != '\r' {
                col = col.saturating_add(1);
            }
            continue;
        }
        if c == '\\' {
            let mut k = i + 1;
            while k < chars.len() && (chars[k] == ' ' || chars[k] == '\t') {
                k += 1;
            }
            if k < chars.len() && chars[k] == '\r' && k + 1 < chars.len() && chars[k + 1] == '\n' {
                i = k + 2;
                line = line.saturating_add(1);
                col = 1;
                continue;
            }
            if k < chars.len() && chars[k] == '\n' {
                i = k + 1;
                line = line.saturating_add(1);
                col = 1;
                continue;
            }
        }
        if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
                col = col.saturating_add(1);
            }
            continue;
        }
        if c == '\n' {
            line = line.saturating_add(1);
            col = 1;
            i += 1;
            if depth == 0 {
                if matches!(
                    out.last(),
                    Some((
                        Tok::Pipe
                            | Tok::Eq
                            | Tok::EqEq
                            | Tok::Ne
                            | Tok::Ge
                            | Tok::Gt
                            | Tok::Le
                            | Tok::Lt,
                        _
                    ))
                ) {
                    continue;
                }
                let mut k = i;
                while k < chars.len() {
                    if chars[k] == ' ' || chars[k] == '\t' || chars[k] == '\r' || chars[k] == '\n' {
                        k += 1;
                    } else if chars[k] == '#' {
                        while k < chars.len() && chars[k] != '\n' {
                            k += 1;
                        }
                    } else {
                        break;
                    }
                }
                if k < chars.len()
                    && (chars[k] == '|'
                        || chars[k] == '<'
                        || chars[k] == '>'
                        || (k + 1 < chars.len()
                            && matches!((chars[k], chars[k + 1]), ('=', '=') | ('!', '='))))
                {
                    continue;
                }
                out.push((Tok::Newline, Span::new(line, 1)));
            }
            continue;
        }
        let sp = Span::new(line, col);
        let tok_col = col;
        match c {
            '(' => { depth += 1; out.push((Tok::LParen, sp)); i += 1; col += 1; }
            ')' => { depth = (depth - 1).max(0); out.push((Tok::RParen, sp)); i += 1; col += 1; }
            '[' => { depth += 1; out.push((Tok::LBracket, sp)); i += 1; col += 1; }
            ']' => { depth = (depth - 1).max(0); out.push((Tok::RBracket, sp)); i += 1; col += 1; }
            ',' => { out.push((Tok::Comma, sp)); i += 1; col += 1; }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::EqEq, sp));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Eq, sp));
                    i += 1;
                    col += 1;
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Ne, sp));
                    i += 2;
                    col += 2;
                } else {
                    return err_msg(&Ctx::bare(sp), "unexpected character '!' (use '!=')");
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Ge, sp));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Gt, sp));
                    i += 1;
                    col += 1;
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Le, sp));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Lt, sp));
                    i += 1;
                    col += 1;
                }
            }
            '|' => { out.push((Tok::Pipe, sp)); i += 1; col += 1; }
            '+' => { out.push((Tok::Plus, sp)); i += 1; col += 1; }
            '-' => { out.push((Tok::Minus, sp)); i += 1; col += 1; }
            '*' => { out.push((Tok::Star, sp)); i += 1; col += 1; }
            '/' => { out.push((Tok::Slash, sp)); i += 1; col += 1; }
            '%' => { out.push((Tok::Percent, sp)); i += 1; col += 1; }
            ';' => { out.push((Tok::Newline, sp)); i += 1; col += 1; }
            '"' | '\'' => {
                let q = c;
                i += 1;
                col += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != q {
                    if chars[i] == '\n' {
                        line = line.saturating_add(1);
                        col = 1;
                    } else if chars[i] != '\r' {
                        col = col.saturating_add(1);
                    }
                    s.push(chars[i]);
                    i += 1;
                }
                if i >= chars.len() {
                    return err_msg(&Ctx::bare(Span::new(line, tok_col)), "unterminated string literal");
                }
                i += 1;
                col = col.saturating_add(1);
                out.push((Tok::Str(s), sp));
            }
            c if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) => {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E'
                        || ((chars[i] == '+' || chars[i] == '-')
                            && i > start
                            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
                {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                col = col.saturating_add((i - start) as u32);
                let Ok(v) = s.parse::<f64>() else {
                    return err_fmt(&Ctx::bare(sp), format_args!("invalid number '{s}'"));
                };
                if !v.is_finite() {
                    return err_fmt(&Ctx::bare(sp), format_args!("non-finite numeric literal '{s}'"));
                }
                out.push((Tok::Num(v), sp));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                col = col.saturating_add((i - start) as u32);
                out.push((Tok::Ident(s), sp));
            }
            _ => return err_fmt(&Ctx::bare(sp), format_args!("unexpected character '{c}'")),
        }
    }
    out.push((Tok::Eof, Span::new(line, col)));
    Ok(out)
}

#[derive(Debug, Clone)]
struct InstVal {
    proto: Arc<PolyMesh>,
    translation: Vec3,
    rotation_deg: Vec3,
    scale: Vec3,
    baked: Arc<PolyMesh>,
    node_extras: mmcad_core::mesh::ExtrasMap,
    extra_sockets: mmcad_core::mesh::SocketMap,
}

#[derive(Debug, Clone)]
enum Val {
    None,
    Num(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Mesh(Arc<PolyMesh>),
    Inst(Box<InstVal>),
    Socket(String, mmcad_core::mesh::SocketAnchor),
    Frame(Box<mmcad_core::nature::Frame>),
    Frames(Vec<mmcad_core::nature::Frame>),
    Field(Box<mmcad_core::nature::NoiseField>),
    SceneLoaded,
}

/// Pre-parsed inline parametric `--variant 'k=v;...'` binding overrides.
#[derive(Debug, Clone)]
pub struct ParsedVariant {
    pub raw: String,
    pub slug: String,
    bindings: Vec<(String, Val)>,
}

impl Val {
    fn as_num(&self, ctx: &Ctx<'_>) -> Result<f64, String> {
        match self {
            Val::Num(n) => {
                if n.is_finite() {
                    Ok(*n)
                } else {
                    err_fmt(ctx, format_args!("expected finite number (got {n})"))
                }
            }
            _ => err_msg(ctx, "expected number"),
        }
    }
    fn as_bool(&self, ctx: &Ctx<'_>) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => err_msg(ctx, "expected bool"),
        }
    }
    fn as_str(&self, ctx: &Ctx<'_>) -> Result<&str, String> {
        match self {
            Val::Str(s) => Ok(s.as_str()),
            _ => err_msg(ctx, "expected string"),
        }
    }
    fn as_vec3(&self, ctx: &Ctx<'_>) -> Result<Vec3, String> {
        match self {
            Val::Frame(f) => Ok(f.origin),
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => err_msg(ctx, "expected 3-tuple (x, y, z) or Frame"),
        }
    }
    fn as_vec3_list(&self, ctx: &Ctx<'_>) -> Result<Vec<Vec3>, String> {
        match self {
            Val::Frame(f) => Ok(vec![f.origin]),
            Val::Frames(fs) => Ok(fs.iter().map(|f| f.origin).collect()),
            Val::List(v) if v.len() == 3 && matches!(v[0], Val::Num(_)) => {
                Ok(vec![self.as_vec3(ctx)?])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_vec3(ctx)?);
                }
                Ok(out)
            }
            _ => err_msg(ctx, "expected (x,y,z), [(x,y,z), ...], or Frames"),
        }
    }
    fn as_frames(&self, ctx: &Ctx<'_>) -> Result<Vec<mmcad_core::nature::Frame>, String> {
        match self {
            Val::Frame(f) => Ok(vec![**f]),
            Val::Frames(fs) => Ok(fs.clone()),
            Val::List(v) if v.len() == 3 && matches!(v[0], Val::Num(_)) => {
                let p = self.as_vec3(ctx)?;
                Ok(vec![mmcad_core::nature::Frame::from_origin_normal_yaw(
                    p,
                    Vec3::Z,
                    0.0,
                    1.0,
                )])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::Frame(f) => out.push(**f),
                        Val::Frames(fs) => out.extend_from_slice(fs),
                        _ => {
                            let p = it.as_vec3(ctx)?;
                            out.push(mmcad_core::nature::Frame::from_origin_normal_yaw(
                                p,
                                Vec3::Z,
                                0.0,
                                1.0,
                            ));
                        }
                    }
                }
                Ok(out)
            }
            _ => err_msg(ctx, "expected Frame, Frames, or list of points"),
        }
    }
    fn as_vec2_list(&self, ctx: &Ctx<'_>) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return err_msg(ctx, "expected list of (a, b) pairs"),
                    }
                }
                Ok(out)
            }
            _ => err_msg(ctx, "expected list of (a, b) pairs"),
        }
    }
    fn as_mesh(&self, ctx: &Ctx<'_>) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok((**m).clone()),
            Val::Inst(iv) => Ok((*iv.baked).clone()),
            Val::SceneLoaded => err_msg(
                ctx,
                "load(..., preserve_scene=true) populates scene parts directly and cannot be piped or used as a single mesh expression",
            ),
            _ => err_msg(ctx, "expected mesh"),
        }
    }
    fn as_mesh_list(&self, ctx: &Ctx<'_>) -> Result<Vec<PolyMesh>, String> {
        let mut out = Vec::new();
        self.collect_meshes_rec(&mut out, ctx)?;
        if out.is_empty() {
            return err_msg(ctx, "solid list must not be empty");
        }
        Ok(out)
    }
    fn collect_meshes_rec(&self, out: &mut Vec<PolyMesh>, ctx: &Ctx<'_>) -> Result<(), String> {
        match self {
            Val::Mesh(m) => {
                if out.len() >= MAX_BATCH_POINTS {
                    return err_fmt(ctx, format_args!("solid list count exceeds limit ({MAX_BATCH_POINTS})"));
                }
                out.push((**m).clone());
                Ok(())
            }
            Val::Inst(iv) => {
                if out.len() >= MAX_BATCH_POINTS {
                    return err_fmt(ctx, format_args!("solid list count exceeds limit ({MAX_BATCH_POINTS})"));
                }
                out.push((*iv.baked).clone());
                Ok(())
            }
            Val::List(items) => {
                for it in items {
                    it.collect_meshes_rec(out, ctx)?;
                }
                Ok(())
            }
            _ => err_msg(ctx, "expected list of meshes"),
        }
    }
}

const MAX_PARSE_DEPTH: usize = 128;
const MAX_BATCH_POINTS: usize = 1024;
const MAX_RANGE_ITERS: usize = 4_096;
const MAX_MACRO_DEPTH: usize = 48;
const MAX_MACRO_CALLS: usize = 32_768;
const MAX_EVAL_STEPS: usize = 1_600_000;

#[derive(Debug, Clone)]
struct MacroParam {
    name: String,
    default_span: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
struct MacroDef {
    params: Vec<MacroParam>,
    body_span: (usize, usize),
}

fn is_reserved_ident(s: &str) -> bool {
    matches!(
        s,
        "def"
            | "assert"
            | "for"
            | "in"
            | "all"
            | "true"
            | "True"
            | "false"
            | "False"
            | "none"
            | "None"
            | "pi"
            | "PI"
    )
}

fn parse_range_int(val: f64, param: &str, ctx: &Ctx<'_>) -> Result<i64, String> {
    if !val.is_finite() || (val - val.round()).abs() > 1e-9 || val.abs() > 1e12 {
        return err_fmt(ctx, format_args!("'{param}' must be a finite integer (got {val})"));
    }
    Ok(val.round() as i64)
}

#[inline(always)]
fn check_finite(v: f64, ctx: &Ctx<'_>) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        err_fmt(ctx, format_args!("non-finite numeric result ({v})"))
    }
}

#[inline(never)]
fn require_non_empty<'a>(s: &'a str, field: &str, ctx: &Ctx<'_>) -> Result<&'a str, String> {
    if s.trim().is_empty() {
        err_fmt(ctx, format_args!("{field} must not be empty"))
    } else {
        Ok(s)
    }
}

#[inline(never)]
fn parse_axis_xyz(val: &Val, ctx: &Ctx<'_>) -> Result<char, String> {
    let s = val.as_str(ctx)?;
    match s {
        "x" | "X" => Ok('x'),
        "y" | "Y" => Ok('y'),
        "z" | "Z" => Ok('z'),
        _ => err_fmt(ctx, format_args!("invalid axis '{s}' (expected 'x', 'y', or 'z')")),
    }
}

#[inline(never)]
fn check_max_pos(pos: &[Val], max: usize, ctx: &Ctx<'_>) -> Result<(), String> {
    if pos.len() > max {
        err_fmt(
            ctx,
            format_args!("expected at most {max} positional argument(s), got {}", pos.len()),
        )
    } else {
        Ok(())
    }
}

#[inline(never)]
fn pick_arg<'a>(
    pos: &'a [Val],
    kw: &'a HashMap<String, Val>,
    idx: usize,
    keys: &[&str],
    ctx: &Ctx<'_>,
) -> Result<Option<&'a Val>, String> {
    let mut found: Option<(&str, &'a Val)> = None;
    for &k in keys {
        if let Some(v) = kw.get(k) {
            if let Some((prev, _)) = found {
                return err_fmt(ctx, format_args!("duplicate argument '{k}' (conflicts with '{prev}')"));
            }
            if idx < pos.len() {
                return err_fmt(ctx, format_args!("duplicate argument '{k}'"));
            }
            found = Some((k, v));
        }
    }
    Ok(found.map(|(_, v)| v).or_else(|| pos.get(idx)))
}

struct Args<'a> {
    pos: &'a [Val],
    kw: &'a HashMap<String, Val>,
    ctx: &'a Ctx<'a>,
}

impl<'a> Args<'a> {
    #[inline(never)]
    fn max_pos(&self, max: usize) -> Result<(), String> {
        check_max_pos(self.pos, max, self.ctx)
    }
    #[inline(never)]
    fn pick(&self, idx: usize, keys: &[&str]) -> Result<Option<&'a Val>, String> {
        pick_arg(self.pos, self.kw, idx, keys, self.ctx)
    }
    #[inline(never)]
    fn kw(&self, keys: &[&str]) -> Result<Option<&'a Val>, String> {
        pick_arg(&[], self.kw, 0, keys, self.ctx)
    }
    #[inline(never)]
    fn req(&self, idx: usize, keys: &[&str], what: &str) -> Result<&'a Val, String> {
        match pick_arg(self.pos, self.kw, idx, keys, self.ctx)? {
            Some(v) => Ok(v),
            None => err_missing(self.ctx, what),
        }
    }
    #[inline(never)]
    fn req_kw(&self, keys: &[&str], what: &str) -> Result<&'a Val, String> {
        match pick_arg(&[], self.kw, 0, keys, self.ctx)? {
            Some(v) => Ok(v),
            None => err_missing(self.ctx, what),
        }
    }
    #[inline(never)]
    fn opt_num(&self, idx: usize, keys: &[&str]) -> Result<Option<f64>, String> {
        match pick_arg(self.pos, self.kw, idx, keys, self.ctx)? {
            Some(v) => Ok(Some(v.as_num(self.ctx)?)),
            None => Ok(None),
        }
    }
    #[inline(never)]
    fn kw_num(&self, keys: &[&str]) -> Result<Option<f64>, String> {
        match pick_arg(&[], self.kw, 0, keys, self.ctx)? {
            Some(v) => Ok(Some(v.as_num(self.ctx)?)),
            None => Ok(None),
        }
    }
    #[inline(never)]
    fn opt_bool(&self, idx: usize, keys: &[&str]) -> Result<Option<bool>, String> {
        match pick_arg(self.pos, self.kw, idx, keys, self.ctx)? {
            Some(v) => Ok(Some(v.as_bool(self.ctx)?)),
            None => Ok(None),
        }
    }
    #[inline(never)]
    fn get_num(&self, key: &str) -> Result<Option<f64>, String> {
        match self.kw.get(key) {
            Some(v) => Ok(Some(v.as_num(self.ctx)?)),
            None => Ok(None),
        }
    }
    #[inline(never)]
    fn get_bool(&self, key: &str) -> Result<Option<bool>, String> {
        match self.kw.get(key) {
            Some(v) => Ok(Some(v.as_bool(self.ctx)?)),
            None => Ok(None),
        }
    }
    #[inline(never)]
    fn req_num(&self, idx: usize, keys: &[&str], what: &str) -> Result<f64, String> {
        self.req(idx, keys, what)?.as_num(self.ctx)
    }
    #[inline(never)]
    fn req_str(&self, idx: usize, keys: &[&str], what: &str) -> Result<&'a str, String> {
        self.req(idx, keys, what)?.as_str(self.ctx)
    }
    #[inline(never)]
    fn num(&self, idx: usize, keys: &[&str], def: Option<f64>) -> Result<f64, String> {
        if let Some(v) = pick_arg(self.pos, self.kw, idx, keys, self.ctx)? {
            v.as_num(self.ctx)
        } else if let Some(d) = def {
            Ok(d)
        } else {
            err_fmt(self.ctx, format_args!("missing argument '{}' (pos {idx})", keys[0]))
        }
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

#[cold]
#[inline(never)]
fn check_allowed_kwargs(kw: &HashMap<String, Val>, allowed: &[&str], ctx: &Ctx<'_>) -> Result<(), String> {
    if kw.is_empty() {
        return Ok(());
    }
    let mut unknown: Vec<&str> = kw
        .keys()
        .map(|k| k.as_str())
        .filter(|k| !allowed.contains(k))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    for i in 1..unknown.len() {
        let mut j = i;
        while j > 0 && unknown[j] < unknown[j - 1] {
            unknown.swap(j, j - 1);
            j -= 1;
        }
    }
    let first = unknown[0];
    let suggestion = allowed
        .iter()
        .map(|&cand| (edit_distance(first, cand), cand))
        .filter(|&(d, _)| d <= 2)
        .min_by_key(|&(d, _)| d)
        .map(|(_, cand)| format!(" — did you mean '{cand}'?"))
        .unwrap_or_default();
    if allowed.is_empty() {
        err_fmt(ctx, format_args!("unknown keyword argument '{first}' (accepts positional arguments only)"))
    } else {
        err_fmt(
            ctx,
            format_args!(
                "unknown keyword argument '{first}'{suggestion} (valid: {})",
                allowed.join(", ")
            ),
        )
    }
}

fn warn_if_clamped(scene: &mut Scene, op: &str, param: &str, requested: usize, lo: usize, hi: usize) {
    if requested < lo || requested > hi {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

fn allowed_call_kwargs(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg" | "rad"
        | "floor" | "ceil" | "round" => &["x"],
        "atan2" => &["y", "x"],
        "pow" => &["base", "x", "exp", "y", "p"],
        "clamp" => &["x", "lo", "min", "hi", "max"],
        "min" | "max" => &["a", "b"],
        "range" => &[],
        "bezier" => &["points", "pts", "segs", "segments"],
        "nurbs" | "bspline" => &["points", "pts", "degree", "deg", "segs", "segments", "weights"],
        "clearance" => &["a", "b"],
        "connected" => &["target", "parts", "tol"],
        "grounded" => &["target", "parts", "z", "z_plane", "tol"],
        "wall_around_hole" => &["part", "selector", "hole", "tag", "at"],
        "fillet2d" | "fillet_2d" => &["points", "pts", "r", "radius", "closed", "segs", "segments"],
        "component" | "group" => &["parts", "items"],
        "pivot" => &["at", "x", "y", "z"],
        "socket" | "marker" => &["part", "name", "at", "pos", "rot", "rotate"],
        "section" => &["part", "z"],
        "units" | "unit" => &["unit", "name"],
        "checkpoint" | "rollback" | "del" | "remove" => &["name", "tag"],
        "undo" => &[],
        "box" => &["sx", "x", "w", "width", "sy", "y", "d", "depth", "sz", "z", "h", "height", "rot", "rotate", "at", "center", "z0"],
        "cyl" | "cylinder" | "prism" => &["r", "radius", "h", "height", "len", "length", "segs", "segments", "sides", "axis", "rot", "rotate", "at", "center", "z0"],
        "cone" | "frustum" => &["r0", "r_bot", "r_bottom", "r1", "r_top", "h", "height", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "sphere" => &["r", "radius", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "torus" => &["R", "major", "r", "minor", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "revolve" => &["profile", "points", "pts", "segs", "segments", "elliptic", "pleats", "depth", "phase", "rot", "rotate", "at", "center", "z0"],
        "arc_tube" => &["center", "at", "rx", "r_x", "rz", "r_z", "start", "start_deg", "a0", "end", "end_deg", "a1", "r", "tube_r", "radius", "segs", "segments", "arc_segs", "rot", "rotate", "z0"],
        "tube" => &["points", "pts", "r", "radius", "segs", "segments", "closed", "rot", "rotate", "at", "center", "z0"],
        "extrude2d" => &[
            "points", "pts", "z0", "z1", "y0", "y1", "x0", "x1", "h", "height", "center", "plane", "holes",
            "bevel", "mode", "angle", "slope", "dir", "spread", "edge", "edge_thickness", "crease",
            "rot", "rotate", "at",
        ],
        "bevel_extrude" | "ridge_extrude" => &[
            "points", "pts", "z0", "z1", "mode", "bevel", "angle", "slope",
            "dir", "spread", "edge", "edge_thickness", "crease",
            "rot", "rotate", "at", "center",
        ],
        "crease" => &["mesh", "angle", "weighted"],
        "pipe" | "hollow_cyl" => &["r_out", "ro", "outer", "r", "r_in", "ri", "inner", "h", "height", "len", "length", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "gear" => &[
            "teeth", "z", "module", "m", "mod", "h", "height", "thickness", "width",
            "pressure_angle", "alpha", "pa", "bore", "d_bore", "hole", "backlash",
            "rot", "rotate", "at", "center", "z0",
        ],
        "loft" => &["sections", "profiles", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "loft3d" => &[
            "sections", "profiles", "loops", "segs", "segments", "closed", "subdiv",
            "sharp_corners", "crease_angle", "rot", "rotate", "at", "center", "z0",
        ],
        "thread" | "helix" => &["r_minor", "r_min", "r_in", "r", "r_major", "r_maj", "r_out", "pitch", "p", "turns", "n", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "sweep" => &["profile", "path", "closed", "scale_end", "taper", "twist", "twist_deg", "rot", "rotate", "at", "center", "z0"],
        "strand" => &["path", "points", "pts", "width", "w", "thick", "t", "thickness", "normal", "twist", "twist_deg", "segs", "segments", "blunt", "subdiv", "band_attr", "attr", "band_id", "rot", "rotate", "at", "center", "z0"],
        "on_hull" => &["az", "azimuth", "el", "elevation", "out", "offset", "center", "at", "radius", "r", "crown_volume", "top_lift"],
        "on_hull_normal" => &["az", "azimuth", "el", "elevation", "center", "at", "radius", "r", "crown_volume", "top_lift"],
        "text3d" | "text" => &["text", "size", "h", "height", "depth", "d", "t", "rot", "rotate", "at", "center", "z0"],
        "load" | "import" => &["path", "file", "yup", "preserve_scene", "rot", "rotate", "at", "center", "z0"],
        "intent" => &["part", "note", "kind", "with", "target"],
        // 6 Procedural Nature Principles
        "noise" | "fbm" | "ridged" | "strata" => &["freq", "scale", "octaves", "warp", "lacunarity", "gain", "seed", "at"],
        "waves" => &["freq", "scale", "octaves", "warp", "dir", "axis", "seed", "at"],
        "hull" => &["points", "pts", "mesh", "count", "n", "r", "radius", "rx", "ry", "rz", "size", "jitter", "flat_bottom", "seed", "rot", "rotate", "at", "center", "z0"],
        "subdivide" => &["mesh", "step", "max_edge", "size"],
        "displace" => &["mesh", "field", "mode", "amp", "amplitude", "step", "fade", "pin_bottom", "dir", "axis", "freq", "scale", "octaves", "warp", "seed"],
        "branches" => &[
            "length", "len", "h", "d", "diameter", "r", "radius", "levels", "children",
            "attach", "angle", "azimuth", "length_ratio", "diameter_ratio", "tip_ratio",
            "min_d", "min_diameter",
            "wander", "droop", "jitter", "segs", "segments", "facets", "crown_tip",
            "union", "seed", "rot", "rotate", "at", "center", "z0",
        ],
        "tips" => &["mesh", "tree"],
        "frame" => &["origin", "at", "normal", "tangent", "yaw", "scale"],
        "frames" => &["points", "pts", "items"],
        "scatter" => &["mesh", "target", "count", "n", "min_dist", "seed"],
        "filter" => &["frames", "min_normal_z", "max_normal_z", "max_slope", "min_z", "max_z", "limit"],
        "offset" => &["frames", "dist", "d", "delta"],
        "snap" => &["prop", "target", "at", "pts", "points", "offset", "upright", "z_min"],
        "place" => &["prop", "frames", "at", "offset", "upright", "scale_var", "scale_by_frame", "yaw_jitter", "z_min", "union", "seed"],
        "merge" => &["parts", "other", "union"],
        "join" => &["parts", "other", "at"],
        "inst" => &["proto", "mesh", "at", "center", "frames", "rot", "rotate", "scale", "z0"],
        "tufts" => &[
            "shape", "kind", "mode", "blades", "lobes", "n", "count", "height", "h",
            "width", "w", "r", "radius", "spread", "lean", "lean_deg", "curl", "amp", "tip_ratio",
            "facets", "segs", "segments", "detail", "seed", "rot", "rotate", "at", "center", "z0",
        ],
        "vary" => &["base", "spread", "index", "i", "seed"],
        "jitter" => &["target", "spread", "pos", "angle", "yaw", "scale", "index", "i", "seed", "pin_bottom"],
        "phyllotaxis" => &["count", "n", "r", "radius", "h", "height", "z0", "angle", "dome", "seed"],
        "shade" | "paint" => &[
            "mesh", "mode", "name", "color", "accent", "freq", "scale", "warp", "moss",
            "moss_nz", "moss_blend", "moss_noise", "metallic", "m", "roughness", "r",
            "edge_accent", "ridge", "bevel_accent",
            "faces", "tag", "seed",
        ],
        "moss" => &["mesh", "color", "min_normal_z", "threshold", "blend", "noise", "seed"],
        "bake" | "bake_texture" => &["mesh", "size", "tex_size", "res"],
        #[cfg(feature = "mmcad-model")]
        "station_loft" => &[
            "rows", "stations", "axis", "path", "segs", "segments", "rings",
            "open", "start_ring", "end_ring", "folds", "at", "center", "z0", "rot", "rotate",
        ],
        #[cfg(feature = "mmcad-model")]
        "station" | "row" => &["s", "half_width", "hw", "w", "front", "back", "square", "cx", "cy", "twist", "twist_deg"],
        #[cfg(feature = "mmcad-model")]
        "ring_of" => &["part", "mesh", "end", "which"],
        #[cfg(feature = "mmcad-model")]
        "weld" => &["parts", "items", "other", "tol"],
        #[cfg(feature = "mmcad-model")]
        "hem" => &["part", "mesh", "end", "which", "thickness", "t", "wall", "turn", "depth", "len", "length", "flare"],
        _ => return None,
    })
}

fn allowed_pipe_kwargs(op_name: &str) -> Option<&'static [&'static str]> {
    Some(match op_name {
        "add" | "union" | "intersect" => &["other", "at"],
        "cut" | "sub" | "diff" => &["other", "at", "tag"],
        "fillet2d" | "fillet_2d" => &["r", "radius", "closed", "segs", "segments"],
        "connected" => &["tol"],
        "grounded" => &["z", "z_plane", "tol"],
        "wall_around_hole" => &["selector", "hole", "tag", "at"],
        "pivot" => &["at", "x", "y", "z"],
        "socket" | "marker" => &["name", "at", "pos", "rot", "rotate"],
        "bevel" => &["edges", "w", "width", "r", "radius", "segs", "segments", "angle", "slope"],
        "shell" => &["t", "thickness", "wall", "open_top"],
        "extrude" => &["faces", "dist", "d"],
        "inset" => &["faces", "amt", "amount", "depth"],
        "subsurf" | "subdiv" => &["levels", "level", "n", "crease"],
        "move" | "translate" | "scale" | "align_z0" | "color" | "flat" => &[],
        "rot" | "rotate" | "rot_local" => &["rx", "ry", "rz", "x", "y", "z", "pivot"],
        "align" => &["axis", "mode", "val", "to"],
        "on" | "place_on" => &["base", "gap"],
        "mat" | "material" => &["name", "color", "alpha", "a", "metallic", "m", "roughness", "r", "faces", "tag"],
        "vcolor" => &["r", "g", "b", "a", "alpha", "color", "rgba", "faces", "tag"],
        "vattr" => &["name", "attr", "val", "value", "kind", "faces", "tag"],
        "smooth_normals" => &["attr", "name"],
        "volume_normals" => &["center", "at", "radius", "r", "attr", "name"],
        "mirror" => &["axis", "union"],
        "pattern_linear" | "array" => &["count", "n", "step", "union"],
        "pattern_radial" | "radial" => &["count", "n", "r", "radius", "axis", "union"],
        "decimate" | "lod" => &["ratio", "faces", "target_faces", "strict", "preserve_creases", "preserve_uv"],
        "smooth" | "crease" => &["angle", "weighted"],
        "solidify" => &["t", "thickness", "offset", "open_top"],
        "deform" => &[
            "mode", "axis", "path", "corners", "nx", "ny", "nz", "points", "pts", "deltas", "offsets",
            "at", "center", "r", "radius", "dir", "strength", "factor", "amount", "angle", "falloff",
            "mirror_x", "subdivs", "adaptive",
        ],
        "unwrap" | "uv" => &["angle", "margin"],
        "project_uv" => &["mode", "axis", "bounds", "uv_rect", "rect", "channel", "uv_channel", "faces", "tag"],
        "oct_normals" | "pack_oct_normals" => &["src", "source", "from", "attr", "range"],
        "material_slot" | "slot" => &["name", "slot", "faces", "tag"],
        "transfer_normals" => &["proxy", "blend", "weight", "attr", "name", "faces", "tag"],
        "remesh" => &["voxel_size", "size"],
        "bisect" => &["normal", "offset", "clear_inner"],
        "intent" => &["note", "kind", "with", "target"],
        // 6 Procedural Nature Pipe Ops
        "hull" => &[],
        "subdivide" => &["step", "max_edge", "size"],
        "displace" => &["field", "mode", "amp", "amplitude", "step", "fade", "pin_bottom", "dir", "axis", "freq", "scale", "octaves", "warp", "seed"],
        "tips" => &[],
        "scatter" => &["count", "n", "min_dist", "seed"],
        "filter" => &["min_normal_z", "max_normal_z", "max_slope", "min_z", "max_z", "limit"],
        "offset" => &["dist", "d", "delta"],
        "snap" => &["target", "at", "offset", "upright", "z_min"],
        "place" => &["frames", "at", "prop", "offset", "upright", "scale_var", "scale_by_frame", "yaw_jitter", "z_min", "union", "seed"],
        "merge" => &["other", "parts", "union"],
        "join" => &["other", "parts", "at"],
        "inst" => &["at", "center", "frames", "rot", "rotate", "scale", "z0"],
        "jitter" => &["spread", "pos", "angle", "yaw", "scale", "index", "i", "seed", "pin_bottom"],
        "shade" | "paint" => &[
            "mode", "name", "color", "accent", "freq", "scale", "warp", "moss",
            "moss_nz", "moss_blend", "moss_noise", "metallic", "m", "roughness", "r",
            "edge_accent", "ridge", "bevel_accent",
            "faces", "tag", "seed",
        ],
        "moss" => &["color", "min_normal_z", "threshold", "blend", "noise", "seed"],
        "bake" | "bake_texture" => &["size", "tex_size", "res"],
        #[cfg(feature = "mmcad-model")]
        "ring_of" => &["end", "which"],
        #[cfg(feature = "mmcad-model")]
        "weld" => &["other", "parts", "tol"],
        #[cfg(feature = "mmcad-model")]
        "hem" => &["end", "which", "thickness", "t", "wall", "turn", "depth", "len", "length", "flare"],
        _ => return None,
    })
}

struct Parser<'a> {
    toks: Vec<(Tok, Span)>,
    pos: usize,
    end: usize,
    depth: usize,
    stmts: usize,
    eval_steps: usize,
    macro_depth: usize,
    macro_calls: usize,
    scene: &'a mut Scene,
    globals: HashMap<String, Val>,
    local_frames: Vec<HashMap<String, Val>>,
    macros: HashMap<String, MacroDef>,
    consumed_ptrs: Vec<usize>,
    pending_overrides: Vec<String>,
    last_witness: Option<([f64; 3], String)>,
    last_cmp: Option<String>,
    in_bare_stmt_root: bool,
    can_preserve_scene_here: bool,
    #[cfg(feature = "mmcad-model")]
    staged_open_parts: Vec<(String, Arc<PolyMesh>)>,
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return err_fmt(
                &Ctx::bare(self.span()),
                format_args!("expression nesting exceeds limit ({MAX_PARSE_DEPTH})"),
            );
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> &Tok {
        if self.pos >= self.end {
            &Tok::Eof
        } else {
            &self.toks[self.pos].0
        }
    }
    #[inline(always)]
    fn span(&self) -> Span {
        let idx = self.pos.min(self.toks.len().saturating_sub(1));
        self.toks[idx].1
    }
    #[inline(always)]
    fn line(&self) -> usize {
        self.span().line() as usize
    }
    fn bump(&mut self) -> Tok {
        if self.pos >= self.end {
            Tok::Eof
        } else {
            let t = self.toks[self.pos].0.clone();
            self.pos += 1;
            t
        }
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek() == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!("line {}: expected {:?}, got {:?}", self.line(), expected, self.peek()))
        }
    }

    fn mark_consumed_val(&mut self, val: &Val) {
        match val {
            Val::Mesh(arc) => {
                self.consumed_ptrs.push(Arc::as_ptr(arc) as usize);
                self.scene.mark_part_consumed_arc(arc);
            }
            Val::Inst(iv) => {
                self.consumed_ptrs.push(Arc::as_ptr(&iv.baked) as usize);
                self.scene.mark_part_consumed_arc(&iv.baked);
            }
            Val::List(items) => {
                for it in items {
                    if let Val::Mesh(arc) = it {
                        self.consumed_ptrs.push(Arc::as_ptr(arc) as usize);
                        self.scene.mark_part_consumed_arc(arc);
                    } else if let Val::Inst(iv) = it {
                        self.consumed_ptrs.push(Arc::as_ptr(&iv.baked) as usize);
                        self.scene.mark_part_consumed_arc(&iv.baked);
                    }
                }
            }
            _ => {}
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_intent_call(
        &mut self,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        let mut target_part: Option<String> = kw
            .get("part")
            .map(|v| v.as_str(ctx).map(str::to_string))
            .transpose()?;
        check_max_pos(&pos, if target_part.is_some() { 1 } else { 2 }, ctx)?;
        let mut raw_mesh: Option<PolyMesh> = None;
        let kw_note = pick_arg(&[], &kw, 0, &["note", "kind"], ctx)?.cloned();
        let mut note_val = kw_note.clone();
        if target_part.is_none() {
            match pos.first() {
                Some(Val::Mesh(m)) => {
                    target_part = self.scene.part_name_for_arc(m);
                    if target_part.is_none() {
                        raw_mesh = Some((**m).clone());
                    }
                    if let Some(second) = pos.get(1) {
                        if kw_note.is_some() {
                            return err_msg(ctx, "duplicate argument 'note'");
                        }
                        note_val = Some(second.clone());
                    }
                }
                Some(Val::Str(s)) => {
                    if let Some(second) = pos.get(1) {
                        if kw_note.is_some() {
                            return err_msg(ctx, "duplicate argument 'note'");
                        }
                        target_part = Some(s.clone());
                        note_val = Some(second.clone());
                    } else if kw_note.is_some() {
                        target_part = Some(s.clone());
                    } else {
                        note_val = Some(Val::Str(s.clone()));
                    }
                }
                Some(_other) => {
                    return err_msg(ctx, "first argument must be a mesh, part name, or intent string");
                }
                None => {}
            }
        } else if let Some(first) = pos.first() {
            if kw_note.is_some() {
                return err_msg(ctx, "duplicate argument 'note'");
            }
            note_val = Some(first.clone());
        }
        let note_str = match note_val.as_ref() {
            Some(v) => require_non_empty(v.as_str(ctx)?, "intent note", ctx)?.trim().to_string(),
            None => return err_missing(ctx, "intent note"),
        };
        let tag = if let Some(w) = pick_arg(&[], &kw, 0, &["with", "target"], ctx)? {
            let ws = require_non_empty(w.as_str(ctx)?, "with", ctx)?.trim();
            format!("{note_str} (with {ws})")
        } else {
            note_str
        };
        if let Some(pname) = target_part {
            let updated = map_err_ctx(self.scene.add_part_intent(&pname, &tag), ctx)?;
            let v = Val::Mesh(updated);
            if self.globals.contains_key(&pname) {
                self.globals.insert(pname, v.clone());
            }
            Ok(v)
        } else if let Some(mut nm) = raw_mesh {
            nm.add_intent(&tag);
            Ok(Val::Mesh(Arc::new(nm)))
        } else {
            self.scene.add_scene_intent(&tag);
            Ok(Val::Str(tag))
        }
    }

    fn lookup_var(&self, name: &str) -> Option<&Val> {
        if let Some(frame) = self.local_frames.last() {
            if let Some(v) = frame.get(name) {
                return Some(v);
            }
        }
        self.globals.get(name)
    }

    fn get_current_frame_var(&self, name: &str) -> Option<Val> {
        if let Some(frame) = self.local_frames.last() {
            frame.get(name).cloned()
        } else {
            self.globals.get(name).cloned()
        }
    }

    fn set_current_frame_var(&mut self, name: String, val: Option<Val>) {
        let target = if let Some(frame) = self.local_frames.last_mut() {
            frame
        } else {
            &mut self.globals
        };
        match val {
            Some(v) => {
                target.insert(name, v);
            }
            None => {
                target.remove(&name);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn resolve_predicate_meshes(&self, target_opt: Option<&Val>, ctx: &Ctx<'_>) -> Result<Vec<PolyMesh>, String> {
        match target_opt {
            None => {
                let active = self.scene.active_assembly_parts();
                if active.is_empty() {
                    return err_msg(ctx, "scene has no active parts");
                }
                Ok(active.into_iter().map(|(_, m)| m.clone()).collect())
            }
            Some(Val::Str(s)) if s.trim().eq_ignore_ascii_case("scene") => {
                let active = self.scene.active_assembly_parts();
                if active.is_empty() {
                    return err_msg(ctx, "scene has no active parts");
                }
                Ok(active.into_iter().map(|(_, m)| m.clone()).collect())
            }
            Some(Val::Str(s)) if s.trim().is_empty() => {
                err_msg(ctx, "target must not be empty (omit or pass 'scene')")
            }
            Some(Val::Mesh(m)) => Ok(vec![(**m).clone()]),
            Some(Val::Inst(iv)) => Ok(vec![(*iv.baked).clone()]),
            Some(v @ Val::List(_)) => v.as_mesh_list(ctx),
            Some(_) => err_msg(ctx, "target must be a mesh, list of meshes, or 'scene'"),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn eval_span(&mut self, start: usize, end: usize) -> Result<Val, String> {
        let saved_pos = self.pos;
        let saved_end = self.end;
        let saved_bare = self.in_bare_stmt_root;
        self.pos = start;
        self.end = end;
        self.in_bare_stmt_root = false;
        let res = self.parse_expr();
        let final_pos = self.pos;
        let err_span = self.span();
        self.pos = saved_pos;
        self.end = saved_end;
        self.in_bare_stmt_root = saved_bare;
        let val = res?;
        if final_pos != end {
            return err_fmt(
                &Ctx::bare(err_span),
                format_args!("unexpected token {:?}", self.toks[final_pos].0),
            );
        }
        Ok(val)
    }

    fn run(&mut self) -> Result<(), String> {
        while !matches!(self.peek(), Tok::Eof) {
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            self.stmts += 1;
            let max_stmts = self.scene.max_statements;
            if max_stmts > 0 && self.stmts > max_stmts {
                return Err(format!("script exceeds maximum statement limit ({max_stmts})"));
            }
            self.parse_stmt()?;
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
        }
        if !self.pending_overrides.is_empty() {
            for i in 1..self.pending_overrides.len() {
                let mut j = i;
                while j > 0 && self.pending_overrides[j] < self.pending_overrides[j - 1] {
                    self.pending_overrides.swap(j, j - 1);
                    j -= 1;
                }
            }
            return Err(format!(
                "unknown --variant parameter '{}' (not a top-level binding in script)",
                self.pending_overrides[0]
            ));
        }
        if self.globals.values().any(|v| matches!(v, Val::List(_))) {
            self.check_dropped_mesh_lists()?;
        }
        #[cfg(feature = "mmcad-model")]
        self.flush_staged_open_parts()?;
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn check_dropped_mesh_lists(&mut self) -> Result<(), String> {
        let mut dropped: Vec<(&str, usize)> = Vec::new();
        for (name, val) in &self.globals {
            if !name.starts_with('_') {
                if let Val::List(items) = val {
                    let cnt = items.iter().filter(|x| matches!(x, Val::Mesh(_))).count();
                    let any_used = items.iter().any(|x| {
                        matches!(
                            x,
                            Val::Mesh(a)
                                if self.consumed_ptrs.contains(&(Arc::as_ptr(a) as usize))
                                    || self.scene.part_name_for_arc(a).is_some()
                        )
                    });
                    if cnt > 0 && !any_used {
                        dropped.push((name.as_str(), cnt));
                    }
                }
            }
        }
        for i in 1..dropped.len() {
            let mut j = i;
            while j > 0 && dropped[j].0 < dropped[j - 1].0 {
                dropped.swap(j, j - 1);
                j -= 1;
            }
        }
        for (name, cnt) in dropped {
            self.scene.record_authoring_trap(
                "dropped_mesh_list",
                format!("binding '{name}' holds {cnt} meshes dropped from export (use union/merge or '_')"),
            )?;
        }
        Ok(())
    }

    fn parse_def(&mut self) -> Result<(), String> {
        let def_line = self.line();
        self.bump(); // 'def'
        let macro_name = match self.bump() {
            Tok::Ident(s) => s,
            other => return Err(format!("line {def_line}: expected macro name after 'def', got {other:?}")),
        };
        if is_reserved_ident(&macro_name)
            || allowed_call_kwargs(&macro_name).is_some()
            || allowed_pipe_kwargs(&macro_name).is_some()
        {
            return Err(format!(
                "line {def_line}: cannot redefine reserved or built-in name '{macro_name}'"
            ));
        }
        self.expect(&Tok::LParen)?;
        let mut params: Vec<MacroParam> = Vec::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let pline = self.line();
            let pname = match self.bump() {
                Tok::Ident(s) => s,
                other => return Err(format!("line {pline}: expected parameter name, got {other:?}")),
            };
            if is_reserved_ident(&pname) {
                return Err(format!("line {pline}: invalid parameter name '{pname}'"));
            }
            if params.iter().any(|p| p.name == pname) {
                return Err(format!(
                    "line {pline}: duplicate parameter '{pname}' in macro '{macro_name}'"
                ));
            }
            let default_span = if matches!(self.peek(), Tok::Eq) {
                self.bump(); // '='
                let ds = self.pos;
                let mut d = 0usize;
                while !matches!(self.peek(), Tok::Eof) {
                    match self.peek() {
                        Tok::LParen | Tok::LBracket => {
                            d += 1;
                            self.bump();
                        }
                        Tok::RParen => {
                            if d == 0 {
                                break;
                            }
                            d -= 1;
                            self.bump();
                        }
                        Tok::RBracket => {
                            if d == 0 {
                                return Err(format!("line {}: unexpected ']'", self.line()));
                            }
                            d -= 1;
                            self.bump();
                        }
                        Tok::Comma if d == 0 => break,
                        Tok::Newline => {
                            return Err(format!(
                                "line {}: unexpected statement separator in default argument",
                                self.line()
                            ));
                        }
                        _ => {
                            self.bump();
                        }
                    }
                }
                if d != 0 {
                    return Err(format!(
                        "line {pline}: unclosed delimiter in default argument for '{pname}'"
                    ));
                }
                let de = self.pos;
                if ds == de {
                    return Err(format!(
                        "line {pline}: missing default expression for parameter '{pname}'"
                    ));
                }
                Some((ds, de))
            } else {
                None
            };
            params.push(MacroParam {
                name: pname,
                default_span,
            });
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        self.expect(&Tok::Eq)?;
        while matches!(self.peek(), Tok::Newline) {
            self.bump();
        }
        let body_start = self.pos;
        let mut d = 0usize;
        while !matches!(self.peek(), Tok::Eof) {
            match self.peek() {
                Tok::LParen | Tok::LBracket => {
                    d += 1;
                    self.bump();
                }
                Tok::RParen | Tok::RBracket => {
                    if d == 0 {
                        return Err(format!(
                            "line {}: unmatched closing delimiter in macro '{macro_name}'",
                            self.line()
                        ));
                    }
                    d -= 1;
                    self.bump();
                }
                Tok::Newline if d == 0 => break,
                Tok::Newline => {
                    return Err(format!(
                        "line {}: unexpected ';' inside macro '{macro_name}'",
                        self.line()
                    ));
                }
                _ => {
                    self.bump();
                }
            }
        }
        if d != 0 {
            return Err(format!(
                "line {def_line}: unclosed delimiter in macro '{macro_name}'"
            ));
        }
        let body_end = self.pos;
        if body_start == body_end {
            return Err(format!(
                "line {def_line}: missing body expression in macro '{macro_name}'"
            ));
        }
        self.macros.insert(
            macro_name,
            MacroDef {
                params,
                body_span: (body_start, body_end),
            },
        );
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_stmt(&mut self) -> Result<(), String> {
        self.in_bare_stmt_root = false;
        if let Tok::Ident(name) = self.peek().clone() {
            if name == "def" {
                return self.parse_def();
            }
            if name == "assert" && !(self.pos + 1 < self.end && matches!(self.toks[self.pos + 1].0, Tok::Eq)) {
                return self.parse_assert();
            }
            if self.pos + 1 < self.end && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                let stmt_line = self.line();
                if is_reserved_ident(&name) {
                    return Err(format!("line {stmt_line}: cannot assign to reserved keyword '{name}'"));
                }
                self.bump(); // ident
                self.bump(); // '='
                if self.local_frames.is_empty() {
                    if let Some(ov_idx) = self.pending_overrides.iter().position(|k| k == &name) {
                        self.pending_overrides.remove(ov_idx);
                        // Skip the script's default RHS tokens so the --variant binding stays authoritative.
                        let mut d = 0usize;
                        while !matches!(self.peek(), Tok::Eof) {
                            match self.peek() {
                                Tok::LParen | Tok::LBracket => {
                                    d += 1;
                                    self.bump();
                                }
                                Tok::RParen | Tok::RBracket => {
                                    if d == 0 {
                                        return Err(format!(
                                            "line {}: unmatched closing delimiter overriding '{name}'",
                                            self.line()
                                        ));
                                    }
                                    d -= 1;
                                    self.bump();
                                }
                                Tok::Newline if d == 0 => break,
                                _ => {
                                    self.bump();
                                }
                            }
                        }
                        if d != 0 {
                            return Err(format!(
                                "line {stmt_line}: unclosed delimiter overriding '{name}'"
                            ));
                        }
                        if let Some(Val::Mesh(m_arc)) = self.globals.get(&name).cloned() {
                            if !name.starts_with('_') {
                                self.scene
                                    .set_part(name.clone(), (*m_arc).clone())
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                        return Ok(());
                    }
                }
                while matches!(self.peek(), Tok::Newline) {
                    self.bump();
                }
                if matches!(self.peek(), Tok::Ident(ref rhs) if rhs == "all")
                    && self
                        .toks
                        .get(self.pos + 1)
                        .is_none_or(|(t, _)| matches!(t, Tok::Newline | Tok::Eof))
                {
                    return Err(format!(
                        "line {stmt_line}: 'all' is a selector keyword, not a part or value; use union([...]) or component(...) to combine parts"
                    ));
                }
                let val = self.parse_expr()?;
                if matches!(val, Val::SceneLoaded) {
                    return Err(format!(
                        "line {stmt_line}: load(..., preserve_scene=true) populates scene parts directly and cannot be assigned to '{name}'"
                    ));
                }
                if name.starts_with('_') {
                    // Local `_`-prefixed binding: keep in evaluation scope only, excluded from scene.parts
                    let val = match val {
                        Val::Mesh(m_arc) => {
                            if self.scene.max_faces_per_part > 0
                                && m_arc.faces.len() > self.scene.max_faces_per_part
                            {
                                return Err(format!(
                                    "local '{name}' has {} faces, exceeding safety budget ({})",
                                    m_arc.faces.len(),
                                    self.scene.max_faces_per_part
                                ));
                            }
                            let mut m = Arc::unwrap_or_clone(m_arc);
                            #[cfg(feature = "mmcad-model")]
                            if !has_open_boundary_edges(&m) {
                                m.ensure_outward_winding();
                            }
                            #[cfg(not(feature = "mmcad-model"))]
                            m.ensure_outward_winding();
                            Val::Mesh(Arc::new(m))
                        }
                        other => other,
                    };
                    self.globals.insert(name, val);
                    return Ok(());
                }
                let val = match val {
                    Val::Mesh(m_arc) => {
                        let mesh_owned = Arc::unwrap_or_clone(m_arc);
                        #[cfg(feature = "mmcad-model")]
                        if has_open_boundary_edges(&mesh_owned) {
                            if self.scene.max_faces_per_part > 0
                                && mesh_owned.faces.len() > self.scene.max_faces_per_part
                            {
                                return Err(format!(
                                    "part '{name}' has {} faces, exceeding safety budget ({})",
                                    mesh_owned.faces.len(),
                                    self.scene.max_faces_per_part
                                ));
                            }
                            let _ = self.scene.remove_part(&name);
                            let arc = Arc::new(mesh_owned);
                            self.stage_open_part(name.clone(), Arc::clone(&arc));
                            self.globals.insert(name, Val::Mesh(arc));
                            return Ok(());
                        }
                        #[cfg(feature = "mmcad-model")]
                        self.staged_open_parts.retain(|(k, _)| k != &name);
                        self.scene
                            .set_part(name.clone(), mesh_owned)
                            .map_err(|e| e.to_string())?;
                        Val::Mesh(Arc::clone(self.scene.get_part(&name).map_err(|e| e.to_string())?))
                    }
                    Val::Inst(iv) => {
                        let spec = mmcad_core::scene::InstanceSpec {
                            proto: iv.proto,
                            translation: iv.translation,
                            rotation_deg: iv.rotation_deg,
                            scale: iv.scale,
                            node_extras: iv.node_extras,
                            extra_sockets: iv.extra_sockets,
                        };
                        self.scene
                            .set_instance(&name, spec)
                            .map_err(|e| e.to_string())?;
                        Val::Mesh(Arc::clone(self.scene.get_part(&name).map_err(|e| e.to_string())?))
                    }
                    Val::List(items) if !items.is_empty() && items.iter().all(|x| matches!(x, Val::Inst(_))) => {
                        let mut baked_list = Vec::with_capacity(items.len());
                        for (idx, it) in items.into_iter().enumerate() {
                            if let Val::Inst(iv) = it {
                                let child_name = format!("{name}_{idx}");
                                let spec = mmcad_core::scene::InstanceSpec {
                                    proto: iv.proto,
                                    translation: iv.translation,
                                    rotation_deg: iv.rotation_deg,
                                    scale: iv.scale,
                                    node_extras: iv.node_extras,
                                    extra_sockets: iv.extra_sockets,
                                };
                                self.scene
                                    .set_instance(&child_name, spec)
                                    .map_err(|e| e.to_string())?;
                                baked_list.push(Val::Mesh(Arc::clone(
                                    self.scene.get_part(&child_name).map_err(|e| e.to_string())?,
                                )));
                            }
                        }
                        Val::List(baked_list)
                    }
                    Val::Socket(sname, sock) => {
                        self.scene
                            .set_scene_socket(sname.clone(), sock.clone())
                            .map_err(|e| e.to_string())?;
                        Val::Socket(sname, sock)
                    }
                    other => other,
                };
                self.globals.insert(name, val);
                return Ok(());
            }
        }
        if matches!(self.peek(), Tok::Ident(ref id) if id == "all")
            && self
                .toks
                .get(self.pos + 1)
                .is_none_or(|(t, _)| matches!(t, Tok::Newline | Tok::Eof))
        {
            return Err(format!(
                "line {}: 'all' is a selector keyword, not a part or value; use union([...]) or component(...) to combine parts",
                self.line()
            ));
        }
        self.in_bare_stmt_root = true;
        let val = self.parse_expr()?;
        self.in_bare_stmt_root = false;
        // If a standalone expression evaluates to a mesh and scene has no parts yet, keep it as "result"
        match val {
            Val::SceneLoaded => {}
            Val::Mesh(m) => {
                if self.scene.part_names().is_empty() {
                    self.scene
                        .set_part("result", Arc::unwrap_or_clone(m))
                        .map_err(|e| e.to_string())?;
                }
            }
            Val::Inst(iv) => {
                if self.scene.part_names().is_empty() {
                    self.scene
                        .set_instance(
                            "result",
                            mmcad_core::scene::InstanceSpec {
                                proto: iv.proto,
                                translation: iv.translation,
                                rotation_deg: iv.rotation_deg,
                                scale: iv.scale,
                                node_extras: iv.node_extras,
                                extra_sockets: iv.extra_sockets,
                            },
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
            Val::Socket(sname, sock) => {
                self.scene
                    .set_scene_socket(sname, sock)
                    .map_err(|e| e.to_string())?;
            }
            Val::List(items) => {
                let n = items.iter().filter(|x| matches!(x, Val::Mesh(_))).count();
                if n > 0 {
                    self.scene.record_authoring_trap(
                        "dropped_mesh_list",
                        format!("un-unioned list of {n} meshes dropped from export (use union/merge)"),
                    )?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_assert(&mut self) -> Result<(), String> {
        let line = self.line();
        self.bump(); // 'assert'
        self.in_bare_stmt_root = false;
        self.last_witness = None;
        self.last_cmp = None;
        let mut label: Option<String> = None;

        // Disambiguate `assert(expr [, label | msg=label | label=label])` vs `assert expr [, label]`
        let mut paren_form = false;
        if matches!(self.peek(), Tok::LParen) {
            let mut k = self.pos;
            let mut d = 0i32;
            while k < self.end {
                match self.toks[k].0 {
                    Tok::LParen | Tok::LBracket => d += 1,
                    Tok::RParen => {
                        d -= 1;
                        if d == 0 {
                            k += 1;
                            break;
                        }
                    }
                    Tok::RBracket => d -= 1,
                    _ => {}
                }
                k += 1;
            }
            if d == 0 && (k >= self.end || matches!(self.toks[k].0, Tok::Newline | Tok::Eof)) {
                paren_form = true;
            }
        }

        let val = if paren_form {
            self.bump(); // '('
            let v = self.parse_expr()?;
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
                if let Tok::Ident(k) = self.peek().clone() {
                    if self.pos + 1 < self.end && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                        if k != "msg" && k != "label" {
                            return Err(format!(
                                "line {line}: assert(): unknown keyword argument '{k}' (valid: msg, label)"
                            ));
                        }
                        self.bump();
                        self.bump();
                    }
                }
                let lv = self.parse_expr()?;
                label = Some(lv.as_str(&Ctx::call(Span::new(line as u32, 1), "assert"))?.to_string());
                if matches!(self.peek(), Tok::Comma) {
                    self.bump();
                }
            }
            self.expect(&Tok::RParen)?;
            v
        } else {
            let v = self.parse_expr()?;
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
                let lv = self.parse_expr()?;
                label = Some(lv.as_str(&Ctx::call(Span::new(line as u32, 1), "assert"))?.to_string());
            }
            v
        };

        let passed = match val {
            Val::Bool(b) => b,
            Val::Num(n) => n.is_finite() && n != 0.0,
            _ => return Err(format!("line {line}: assert expects boolean or numeric condition")),
        };
        if !passed {
            let lbl = label
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| format!(" '{s}'"))
                .unwrap_or_default();
            let (at, wit_detail) = match self.last_witness.take() {
                Some((p, d)) => (p, d),
                None => ([0.0, 0.0, 0.0], String::new()),
            };
            let cmp_detail = self.last_cmp.take().unwrap_or_default();
            let detail = match (cmp_detail.is_empty(), wit_detail.is_empty()) {
                (false, false) => format!("{cmp_detail}; {wit_detail}"),
                (false, true) => cmp_detail,
                (true, false) => wit_detail,
                (true, true) => "condition evaluated to false".to_string(),
            };
            return Err(format!(
                "assertion failed (line {line}{lbl}): {detail} at=({:.3}, {:.3}, {:.3})",
                at[0], at[1], at[2]
            ));
        }
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_expr(&mut self) -> Result<Val, String> {
        let lhs = self.parse_pipe()?;
        let op = match self.peek() {
            Tok::EqEq | Tok::Ne | Tok::Ge | Tok::Gt | Tok::Le | Tok::Lt => self.bump(),
            _ => return Ok(lhs),
        };
        let lhs_witness = self.last_witness.clone();
        let rhs = self.parse_pipe()?;
        if self.last_witness.is_none() {
            self.last_witness = lhs_witness;
        }
        let op_s = match op {
            Tok::EqEq => "==",
            Tok::Ne => "!=",
            Tok::Ge => ">=",
            Tok::Gt => ">",
            Tok::Le => "<=",
            Tok::Lt => "<",
            _ => unreachable!(),
        };
        let res = match (&lhs, &rhs) {
            (Val::Num(a), Val::Num(b)) => {
                let ok = match op {
                    Tok::EqEq => (a - b).abs() <= 1e-9,
                    Tok::Ne => (a - b).abs() > 1e-9,
                    Tok::Ge => *a >= *b - 1e-12,
                    Tok::Gt => *a > *b,
                    Tok::Le => *a <= *b + 1e-12,
                    Tok::Lt => *a < *b,
                    _ => unreachable!(),
                };
                self.last_cmp = Some(format!("lhs={a:.4} {op_s} rhs={b:.4}"));
                ok
            }
            (Val::Bool(a), Val::Bool(b)) => match op {
                Tok::EqEq => {
                    self.last_cmp = Some(format!("lhs={a} == rhs={b}"));
                    a == b
                }
                Tok::Ne => {
                    self.last_cmp = Some(format!("lhs={a} != rhs={b}"));
                    a != b
                }
                _ => return Err(format!("line {}: operator '{op_s}' is not valid for bools", self.line())),
            },
            (Val::Str(a), Val::Str(b)) => match op {
                Tok::EqEq => {
                    self.last_cmp = Some(format!("lhs='{a}' == rhs='{b}'"));
                    a == b
                }
                Tok::Ne => {
                    self.last_cmp = Some(format!("lhs='{a}' != rhs='{b}'"));
                    a != b
                }
                _ => return Err(format!("line {}: operator '{op_s}' is not valid for strings", self.line())),
            },
            _ => return Err(format!("line {}: incompatible operands for '{op_s}'", self.line())),
        };
        Ok(Val::Bool(res))
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_pipe(&mut self) -> Result<Val, String> {
        self.eval_steps += 1;
        if self.eval_steps > MAX_EVAL_STEPS {
            return Err(format!(
                "line {}: evaluation step budget exceeded ({MAX_EVAL_STEPS})",
                self.line()
            ));
        }
        self.enter()?;
        let res = (|| {
            let mut cur = self.parse_add()?;
            let mut pipe_origin = match &cur {
                Val::Mesh(arc) => self.scene.part_name_for_arc(arc),
                _ => None,
            };
            while matches!(self.peek(), Tok::Pipe) {
                self.bump();
                let sp = self.span();
                let op_name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => return err_fmt(&Ctx::bare(sp), format_args!("expected op name after '|', got {other:?}")),
                };
                let (pos_args, kw_args) = if matches!(self.peek(), Tok::LParen) {
                    self.parse_call_args()?
                } else if allowed_pipe_kwargs(&op_name).is_none() && self.macros.contains_key(&op_name) {
                    (Vec::new(), HashMap::new())
                } else {
                    self.parse_call_args()?
                };
                if allowed_pipe_kwargs(&op_name).is_none() {
                    if let Some(mdef) = self.macros.get(&op_name).cloned() {
                        if mdef.params.is_empty() {
                            return err_fmt(
                                &Ctx::bare(sp),
                                format_args!("macro '{op_name}' takes 0 parameters and cannot be invoked in pipe position"),
                            );
                        }
                        if matches!(cur, Val::List(_)) {
                            self.mark_consumed_val(&cur);
                        }
                        let mut all_pos = Vec::with_capacity(pos_args.len() + 1);
                        all_pos.push(cur);
                        all_pos.extend(pos_args);
                        cur = self.eval_macro_call(&op_name, mdef, all_pos, kw_args, sp)?;
                        pipe_origin = None;
                        continue;
                    }
                }
                if matches!(op_name.as_str(), "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "merge" | "join") {
                    if let Some(ref orig) = pipe_origin {
                        self.scene.mark_part_consumed(orig);
                    }
                }
                #[cfg(feature = "mmcad-model")]
                if matches!(op_name.as_str(), "weld" | "hem") {
                    self.mark_consumed_val(&cur);
                    if let Some(ref orig) = pipe_origin {
                        self.scene.mark_part_consumed(orig);
                    }
                }
                cur = self.apply_pipe_val(cur, &op_name, pos_args, kw_args, sp)?;
                pipe_origin = None;
            }
            Ok(cur)
        })();
        self.leave();
        res
    }

    #[inline(never)]
    fn try_concat_vals(lhs: &Val, rhs: &Val) -> Option<Val> {
        match (lhs, rhs) {
            (Val::Frames(a), Val::Frames(b)) => {
                let mut c = a.clone();
                c.extend_from_slice(b);
                Some(Val::Frames(c))
            }
            (Val::Frames(a), Val::Frame(b)) => {
                let mut c = a.clone();
                c.push(**b);
                Some(Val::Frames(c))
            }
            (Val::Frame(a), Val::Frames(b)) => {
                let mut c = vec![**a];
                c.extend_from_slice(b);
                Some(Val::Frames(c))
            }
            (Val::List(a), Val::List(b)) => {
                let mut c = a.clone();
                c.extend_from_slice(b);
                Some(Val::List(c))
            }
            _ => None,
        }
    }

    fn parse_add(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            let op_ctx = &Ctx::bare(self.span());
            let op = self.bump();
            let rhs = self.parse_mul()?;
            if op == Tok::Plus {
                if let Some(joined) = Self::try_concat_vals(&lhs, &rhs) {
                    lhs = joined;
                    continue;
                }
            }
            let a = lhs.as_num(op_ctx)?;
            let b = rhs.as_num(op_ctx)?;
            let r = if op == Tok::Plus { a + b } else { a - b };
            lhs = Val::Num(check_finite(r, op_ctx)?);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Tok::Star | Tok::Slash | Tok::Percent) {
            let op_ctx = &Ctx::bare(self.span());
            let op = self.bump();
            let rhs = self.parse_unary()?;
            let a = lhs.as_num(op_ctx)?;
            let b = rhs.as_num(op_ctx)?;
            let r = match op {
                Tok::Star => a * b,
                Tok::Slash => {
                    if b == 0.0 {
                        return err_msg(op_ctx, "arithmetic: division by zero");
                    }
                    a / b
                }
                _ => {
                    if b == 0.0 {
                        return err_msg(op_ctx, "arithmetic: modulo by zero");
                    }
                    a % b
                }
            };
            lhs = Val::Num(check_finite(r, op_ctx)?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            self.in_bare_stmt_root = false;
            let op_ctx = &Ctx::bare(self.span());
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(check_finite(-v.as_num(op_ctx)?, op_ctx)?))
        } else if matches!(self.peek(), Tok::Plus) {
            self.in_bare_stmt_root = false;
            let op_ctx = &Ctx::bare(self.span());
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(check_finite(v.as_num(op_ctx)?, op_ctx)?))
        } else {
            self.parse_atom()
        };
        self.leave();
        res
    }

    fn eval_comp_clauses(
        &mut self,
        expr_start: usize,
        expr_end: usize,
        clauses: &[(String, usize, usize)],
        ci: usize,
        out: &mut Vec<Val>,
        line: usize,
    ) -> Result<(), String> {
        let (ref var_name, is, ie) = clauses[ci];
        let iter_val = self.eval_span(is, ie)?;
        let items = match iter_val {
            Val::List(items) => items,
            Val::Frames(fs) => fs.into_iter().map(|f| Val::Frame(Box::new(f))).collect(),
            _ => {
                return Err(format!(
                    "line {line}: list comprehension requires list, range(), or Frames after 'in'"
                ))
            }
        };
        let prev = self.get_current_frame_var(var_name);
        let mut res = Ok(());
        for item in items {
            if out.len() >= MAX_RANGE_ITERS && ci + 1 == clauses.len() {
                res = Err(format!(
                    "line {line}: list comprehension exceeds maximum iteration limit ({MAX_RANGE_ITERS})"
                ));
                break;
            }
            self.set_current_frame_var(var_name.clone(), Some(item));
            if ci + 1 < clauses.len() {
                if let Err(e) = self.eval_comp_clauses(expr_start, expr_end, clauses, ci + 1, out, line) {
                    res = Err(e);
                    break;
                }
            } else {
                match self.eval_span(expr_start, expr_end) {
                    Ok(v) => out.push(v),
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
        }
        self.set_current_frame_var(var_name.clone(), prev);
        res
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_atom(&mut self) -> Result<Val, String> {
        let sp = self.span();
        let line = sp.line() as usize;
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
                self.in_bare_stmt_root = false;
                if matches!(self.peek(), Tok::RParen) {
                    self.bump();
                    return Ok(Val::List(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.peek(), Tok::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        if matches!(self.peek(), Tok::RParen) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Val::List(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Tok::LBracket => {
                self.in_bare_stmt_root = false;
                if matches!(self.peek(), Tok::RBracket) {
                    self.bump();
                    return Ok(Val::List(Vec::new()));
                }
                // Detect `[expr for var in iter ...]` comprehension at depth 0 inside `[...]`
                let expr_start = self.pos;
                let mut first_for: Option<usize> = None;
                {
                    let mut k = expr_start;
                    let mut d = 0usize;
                    while k < self.end {
                        match &self.toks[k].0 {
                            Tok::LParen | Tok::LBracket => d += 1,
                            Tok::RParen => {
                                if d == 0 {
                                    break;
                                }
                                d -= 1;
                            }
                            Tok::RBracket => {
                                if d == 0 {
                                    break;
                                }
                                d -= 1;
                            }
                            Tok::Comma if d == 0 => break,
                            Tok::Ident(s) if d == 0 && s == "for" => {
                                first_for = Some(k);
                                break;
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                }
                if let Some(for_pos) = first_for {
                    if for_pos == expr_start {
                        return Err(format!("line {line}: expected expression before 'for'"));
                    }
                    self.pos = for_pos;
                    let mut clauses: Vec<(String, usize, usize)> = Vec::new();
                    loop {
                        let cline = self.line();
                        self.bump(); // 'for'
                        let var_name = match self.bump() {
                            Tok::Ident(s) => s,
                            other => {
                                return Err(format!(
                                    "line {cline}: expected loop variable after 'for', got {other:?}"
                                ))
                            }
                        };
                        if is_reserved_ident(&var_name) {
                            return Err(format!(
                                "line {cline}: invalid comprehension variable '{var_name}'"
                            ));
                        }
                        match self.bump() {
                            Tok::Ident(s) if s == "in" => {}
                            other => {
                                return Err(format!(
                                    "line {cline}: expected 'in' after '{var_name}', got {other:?}"
                                ))
                            }
                        }
                        let iter_start = self.pos;
                        let mut d = 0usize;
                        while !matches!(self.peek(), Tok::Eof) {
                            match self.peek() {
                                Tok::LParen | Tok::LBracket => {
                                    d += 1;
                                    self.bump();
                                }
                                Tok::RParen => {
                                    if d == 0 {
                                        return Err(format!("line {}: unexpected ')'", self.line()));
                                    }
                                    d -= 1;
                                    self.bump();
                                }
                                Tok::RBracket => {
                                    if d == 0 {
                                        break;
                                    }
                                    d -= 1;
                                    self.bump();
                                }
                                Tok::Ident(s) if d == 0 && s == "for" => break,
                                _ => {
                                    self.bump();
                                }
                            }
                        }
                        if d != 0 {
                            return Err(format!("line {cline}: unclosed delimiter in comprehension"));
                        }
                        let iter_end = self.pos;
                        if iter_start == iter_end {
                            return Err(format!("line {cline}: expected iterable expression after 'in'"));
                        }
                        clauses.push((var_name, iter_start, iter_end));
                        if !matches!(self.peek(), Tok::Ident(s) if s == "for") {
                            break;
                        }
                    }
                    self.expect(&Tok::RBracket)?;
                    let mut out = Vec::new();
                    self.eval_comp_clauses(expr_start, for_pos, &clauses, 0, &mut out, line)?;
                    return Ok(Val::List(out));
                }

                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_expr()?);
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Val::List(items))
            }
            Tok::Ident(id) => {
                if matches!(self.peek(), Tok::LParen) {
                    let was_stmt_root = self.in_bare_stmt_root;
                    self.in_bare_stmt_root = false;
                    let (pos_args, kw_args) = self.parse_call_args()?;
                    let prev_can = self.can_preserve_scene_here;
                    self.can_preserve_scene_here = was_stmt_root
                        && self.local_frames.is_empty()
                        && matches!(self.peek(), Tok::Newline | Tok::Eof);
                    let call_res = self.eval_call(&id, pos_args, kw_args, sp);
                    self.can_preserve_scene_here = prev_can;
                    return call_res;
                }
                match id.as_str() {
                    "true" | "True" => Ok(Val::Bool(true)),
                    "false" | "False" => Ok(Val::Bool(false)),
                    "none" | "None" => Ok(Val::None),
                    "pi" | "PI" => Ok(Val::Num(PI)),
                    _ => {
                        if let Some(v) = self.lookup_var(&id) {
                            Ok(v.clone())
                        } else if let Ok(m) = self.scene.get_part(&id) {
                            Ok(Val::Mesh(Arc::clone(m)))
                        } else if matches!(id.to_ascii_lowercase().as_str(), "inf" | "infinity" | "nan") {
                            err_fmt(&Ctx::bare(sp), format_args!("non-finite numeric literal '{id}'"))
                        } else if matches!(
                            id.as_str(),
                            "vertical"
                                | "horizontal"
                                | "top_rim"
                                | "bottom_rim"
                                | "outer_rim"
                                | "rim"
                                | "sharp"
                                | "boundary"
                                | "all"
                                | "top"
                                | "bottom"
                                | "front"
                                | "back"
                                | "left"
                                | "right"
                                | "sides"
                                | "side"
                                | "x"
                                | "y"
                                | "z"
                                | "X"
                                | "Y"
                                | "Z"
                                | "max_z"
                                | "min_z"
                                | "max_x"
                                | "min_x"
                                | "max_y"
                                | "min_y"
                                | "MAX_Z"
                                | "MIN_Z"
                                | "MAX_X"
                                | "MIN_X"
                                | "MAX_Y"
                                | "MIN_Y"
                                | "min"
                                | "center"
                                | "mid"
                                | "max"
                                | "mm"
                                | "cm"
                                | "m"
                                | "in"
                                | "xy"
                                | "xz"
                                | "yz"
                                | "fbm"
                                | "ridged"
                                | "strata"
                                | "waves"
                                | "smooth"
                                | "linear"
                                | "planar"
                                | "cylindrical"
                                | "snorm"
                                | "bark"
                                | "canopy"
                                | "foliage"
                                | "pad"
                        ) || (cfg!(feature = "mmcad-model")
                            && matches!(id.as_str(), "start" | "end" | "both"))
                        {
                            Ok(Val::Str(id))
                        } else {
                            Err(format!("line {line}: unknown identifier '{id}'"))
                        }
                    }
                }
            }
            other => err_fmt(&Ctx::bare(sp), format_args!("unexpected token {other:?}")),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn parse_call_args(&mut self) -> Result<(Vec<Val>, HashMap<String, Val>), String> {
        self.expect(&Tok::LParen)?;
        let mut pos_args = Vec::new();
        let mut kw_args = HashMap::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let arg_line = self.line();
            if let Tok::Ident(k) = self.peek().clone() {
                if self.pos + 1 < self.end && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                    self.bump();
                    self.bump();
                    if kw_args.contains_key(&k) {
                        return Err(format!("line {arg_line}: duplicate keyword argument '{k}'"));
                    }
                    let v = self.parse_expr()?;
                    kw_args.insert(k, v);
                } else {
                    if !kw_args.is_empty() {
                        return Err(format!(
                            "line {arg_line}: positional argument cannot follow keyword argument"
                        ));
                    }
                    pos_args.push(self.parse_expr()?);
                }
            } else {
                if !kw_args.is_empty() {
                    return Err(format!(
                        "line {arg_line}: positional argument cannot follow keyword argument"
                    ));
                }
                pos_args.push(self.parse_expr()?);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok((pos_args, kw_args))
    }

    #[cold]
    #[inline(never)]
    fn eval_macro_call(
        &mut self,
        name: &str,
        mdef: MacroDef,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<Val, String> {
        let ctx = &Ctx::call(sp, name);
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return err_fmt(ctx, format_args!("maximum macro call depth ({MAX_MACRO_DEPTH}) exceeded"));
        }
        self.macro_calls += 1;
        if self.macro_calls > MAX_MACRO_CALLS {
            return err_fmt(ctx, format_args!("maximum macro call budget ({MAX_MACRO_CALLS}) exceeded"));
        }
        if pos.len() > mdef.params.len() {
            return err_fmt(
                ctx,
                format_args!("expected at most {} arguments, got {}", mdef.params.len(), pos.len()),
            );
        }
        let allowed: Vec<&str> = mdef.params.iter().map(|p| p.name.as_str()).collect();
        check_allowed_kwargs(&kw, &allowed, ctx)?;
        for (i, param) in mdef.params.iter().enumerate() {
            if i < pos.len() && kw.contains_key(&param.name) {
                return err_fmt(ctx, format_args!("duplicate argument for '{}'", param.name));
            }
        }

        self.local_frames
            .push(HashMap::with_capacity(mdef.params.len()));
        self.macro_depth += 1;
        let res = (|| {
            for (i, param) in mdef.params.iter().enumerate() {
                let v = if i < pos.len() {
                    pos[i].clone()
                } else if let Some(kv) = kw.get(&param.name) {
                    kv.clone()
                } else if let Some((ds, de)) = param.default_span {
                    self.eval_span(ds, de)?
                } else {
                    return err_fmt(ctx, format_args!("missing required argument '{}'", param.name));
                };
                self.local_frames
                    .last_mut()
                    .unwrap()
                    .insert(param.name.clone(), v);
            }
            self.eval_span(mdef.body_span.0, mdef.body_span.1)
        })();
        self.macro_depth -= 1;
        self.local_frames.pop();
        res
    }

    fn eval_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<Val, String> {
        if let Some(mdef) = self.macros.get(name).cloned() {
            return self.eval_macro_call(name, mdef, pos, kw, sp);
        }
        self.eval_builtin_call(name, pos, kw, sp)
    }

    #[cold]
    #[inline(never)]
    fn eval_builtin_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<Val, String> {
        let ctx = &Ctx::call(sp, name);
        let ac = &Args { pos: &pos, kw: &kw, ctx };
        if let Some(allowed) = allowed_call_kwargs(name) {
            check_allowed_kwargs(&kw, allowed, ctx)?;
        }
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            ac.num(idx, keys, def)
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };
        let get_1 = || -> Result<f64, String> {
            if pos.len() > 1 {
                return err_fmt(ctx, format_args!("expected 1 argument, got {}", pos.len()));
            }
            get_num(0, "x", None)
        };

        // Math helpers, range(), & spatial inspection queries
        match name {
            "sqrt" => return Ok(Val::Num(check_finite(get_1()?.sqrt(), ctx)?)),
            "sin" => return Ok(Val::Num(check_finite(mmcad_core::det_math::sin(get_1()?), ctx)?)),
            "cos" => return Ok(Val::Num(check_finite(mmcad_core::det_math::cos(get_1()?), ctx)?)),
            "tan" => return Ok(Val::Num(check_finite(mmcad_core::det_math::tan(get_1()?), ctx)?)),
            "asin" => return Ok(Val::Num(check_finite(mmcad_core::det_math::asin(get_1()?), ctx)?)),
            "acos" => return Ok(Val::Num(check_finite(mmcad_core::det_math::acos(get_1()?), ctx)?)),
            "atan" => return Ok(Val::Num(check_finite(mmcad_core::det_math::atan(get_1()?), ctx)?)),
            "abs" => return Ok(Val::Num(check_finite(get_1()?.abs(), ctx)?)),
            "deg" => return Ok(Val::Num(check_finite(get_1()?.to_degrees(), ctx)?)),
            "rad" => return Ok(Val::Num(check_finite(get_1()?.to_radians(), ctx)?)),
            "floor" => return Ok(Val::Num(check_finite(get_1()?.floor(), ctx)?)),
            "ceil" => return Ok(Val::Num(check_finite(get_1()?.ceil(), ctx)?)),
            "round" => return Ok(Val::Num(check_finite(get_1()?.round(), ctx)?)),
            "atan2" => {
                if pos.len() > 2 {
                    return err_fmt(ctx, format_args!("expected 2 arguments, got {}", pos.len()));
                }
                let y = get_num(0, "y", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(check_finite(mmcad_core::det_math::atan2(y, x), ctx)?));
            }
            "pow" => {
                if pos.len() > 2 {
                    return err_fmt(ctx, format_args!("expected 2 arguments, got {}", pos.len()));
                }
                let base = get_num_any(0, &["base", "x"], None)?;
                let exp = get_num_any(1, &["exp", "y", "p"], None)?;
                return Ok(Val::Num(check_finite(mmcad_core::det_math::powf(base, exp), ctx)?));
            }
            "clamp" => {
                if pos.len() > 3 {
                    return err_fmt(ctx, format_args!("expected 3 arguments, got {}", pos.len()));
                }
                let x = get_num(0, "x", None)?;
                let lo = get_num_any(1, &["lo", "min"], None)?;
                let hi = get_num_any(2, &["hi", "max"], None)?;
                if lo > hi {
                    return err_fmt(ctx, format_args!("clamp requires lo <= hi (got lo={lo}, hi={hi})"));
                }
                return Ok(Val::Num(check_finite(x.max(lo).min(hi), ctx)?));
            }
            "min" | "max" => {
                let is_min = name == "min";
                let fold = |a: f64, b: f64| if is_min { a.min(b) } else { a.max(b) };
                if !kw.is_empty() {
                    ac.max_pos(2)?;
                    let a = get_num(0, "a", None)?;
                    let b = get_num(1, "b", None)?;
                    return Ok(Val::Num(check_finite(fold(a, b), ctx)?));
                }
                if pos.len() == 1 {
                    if let Val::List(items) = &pos[0] {
                        if items.is_empty() {
                            return err_msg(ctx, "list must not be empty");
                        }
                        let mut acc = items[0].as_num(ctx)?;
                        for it in &items[1..] {
                            acc = fold(acc, it.as_num(ctx)?);
                        }
                        return Ok(Val::Num(check_finite(acc, ctx)?));
                    }
                }
                if pos.len() < 2 {
                    return err_msg(ctx, "requires at least 2 numeric arguments (or a non-empty list)");
                }
                let mut acc = pos[0].as_num(ctx)?;
                for it in &pos[1..] {
                    acc = fold(acc, it.as_num(ctx)?);
                }
                return Ok(Val::Num(check_finite(acc, ctx)?));
            }
            "range" => {
                let (start, stop, step) = match pos.len() {
                    1 => (0i64, parse_range_int(pos[0].as_num(ctx)?, "stop", ctx)?, 1i64),
                    2 => (
                        parse_range_int(pos[0].as_num(ctx)?, "start", ctx)?,
                        parse_range_int(pos[1].as_num(ctx)?, "stop", ctx)?,
                        1i64,
                    ),
                    3 => (
                        parse_range_int(pos[0].as_num(ctx)?, "start", ctx)?,
                        parse_range_int(pos[1].as_num(ctx)?, "stop", ctx)?,
                        parse_range_int(pos[2].as_num(ctx)?, "step", ctx)?,
                    ),
                    n => return err_fmt(ctx, format_args!("expected 1 to 3 arguments, got {n}")),
                };
                if step == 0 {
                    return err_msg(ctx, "step must not be zero");
                }
                let count: i128 = if (step > 0 && start >= stop) || (step < 0 && start <= stop) {
                    0
                } else {
                    let span = ((stop as i128) - (start as i128)).abs();
                    (span - 1) / (step as i128).abs() + 1
                };
                if count > MAX_RANGE_ITERS as i128 {
                    return err_fmt(ctx, format_args!("count {count} exceeds maximum iteration limit ({MAX_RANGE_ITERS})"));
                }
                let mut vals = Vec::with_capacity(count as usize);
                for k in 0..(count as i64) {
                    vals.push(Val::Num((start + k * step) as f64));
                }
                return Ok(Val::List(vals));
            }
            "bezier" => {
                ac.max_pos(2)?;
                let ctrl = ac.req(0, &["points", "pts"], "control points")?.as_vec3_list(ctx)?;
                let segs = parse_count_ctx(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 1, ctx)?;
                warn_if_clamped(self.scene, "bezier", "segs", segs, 4, 128);
                let pts = map_err_ctx(mmcad_core::curves::eval_bezier_3d(&ctrl, segs), ctx)?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "nurbs" | "bspline" => {
                ac.max_pos(3)?;
                let ctrl = ac.req(0, &["points", "pts"], "control points")?.as_vec3_list(ctx)?;
                let degree = parse_count_ctx(get_num_any(1, &["degree", "deg"], Some(3.0))?, "degree", 1, ctx)?;
                let segs = parse_count_ctx(get_num_any(2, &["segs", "segments"], Some(32.0))?, "segs", 1, ctx)?;
                warn_if_clamped(self.scene, "nurbs", "segs", segs, 4, 128);
                let weights: Option<Vec<f64>> = kw.get("weights").map(|v| match v {
                    Val::List(items) => items.iter().map(|it| it.as_num(ctx)).collect::<Result<Vec<_>, _>>(),
                    _ => err_msg(ctx, "weights must be list of numbers"),
                }).transpose()?;
                let pts = map_err_ctx(mmcad_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs), ctx)?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "on_hull" => {
                ac.max_pos(7)?;
                let az = get_num_any(0, &["az", "azimuth"], None)?;
                let el = get_num_any(1, &["el", "elevation"], None)?;
                let out = get_num_any(2, &["out", "offset"], Some(0.0))?;
                let center = match ac.pick(3, &["center", "at"])? {
                    Some(v) => v.as_vec3(ctx)?,
                    None => mmcad_core::primitives::HullParams::default().center,
                };
                let radius = match ac.pick(4, &["radius", "r"])? {
                    Some(Val::Num(r)) => Vec3::splat(*r),
                    Some(v) => v.as_vec3(ctx)?,
                    None => mmcad_core::primitives::HullParams::default().radius,
                };
                let crown_volume = get_num(5, "crown_volume", Some(0.0))?;
                let top_lift = get_num(6, "top_lift", Some(0.0))?;
                let hp = mmcad_core::primitives::HullParams { center, radius, crown_volume, top_lift };
                let p = map_err_ctx(mmcad_core::primitives::on_hull_point(az, el, out, &hp), ctx)?;
                return Ok(Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]));
            }
            "on_hull_normal" => {
                ac.max_pos(6)?;
                let az = get_num_any(0, &["az", "azimuth"], None)?;
                let el = get_num_any(1, &["el", "elevation"], None)?;
                let center = match ac.pick(2, &["center", "at"])? {
                    Some(v) => v.as_vec3(ctx)?,
                    None => mmcad_core::primitives::HullParams::default().center,
                };
                let radius = match ac.pick(3, &["radius", "r"])? {
                    Some(Val::Num(r)) => Vec3::splat(*r),
                    Some(v) => v.as_vec3(ctx)?,
                    None => mmcad_core::primitives::HullParams::default().radius,
                };
                let crown_volume = get_num(4, "crown_volume", Some(0.0))?;
                let top_lift = get_num(5, "top_lift", Some(0.0))?;
                let hp = mmcad_core::primitives::HullParams { center, radius, crown_volume, top_lift };
                let n = map_err_ctx(mmcad_core::primitives::on_hull_normal(az, el, &hp), ctx)?;
                return Ok(Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]));
            }
            "clearance" => {
                ac.max_pos(2)?;
                let va = ac.req(0, &["a"], "part a")?;
                let vb = ac.req(1, &["b"], "part b")?;
                let ma = va.as_mesh_list(ctx).or_else(|_| va.as_mesh(ctx).map(|m| vec![m]))?;
                let mb = vb.as_mesh_list(ctx).or_else(|_| vb.as_mesh(ctx).map(|m| vec![m]))?;
                let mut best: Option<mmcad_core::spatial::SignedClearanceReport> = None;
                for a in &ma {
                    for b in &mb {
                        let rep = mmcad_core::spatial::signed_clearance(a, b);
                        if best.as_ref().is_none_or(|cur| rep.signed_distance < cur.signed_distance) {
                            best = Some(rep);
                        }
                    }
                }
                let rep = req_opt(best, ctx, "empty mesh operand")?;
                self.last_witness = Some((
                    rep.witness,
                    format!(
                        "clearance={:.4} (penetrating={})",
                        rep.signed_distance, rep.penetrating
                    ),
                ));
                let note = if rep.penetrating {
                    format!(
                        "clearance(a, b): min_dist={:.4} penetrating=true at=({:.3},{:.3},{:.3})",
                        rep.signed_distance, rep.witness[0], rep.witness[1], rep.witness[2]
                    )
                } else {
                    format!(
                        "clearance(a, b): min_dist={:.4} intersecting={} at=({:.3},{:.3},{:.3})",
                        rep.signed_distance, rep.intersecting, rep.witness[0], rep.witness[1], rep.witness[2]
                    )
                };
                self.scene.push_note(note);
                return Ok(Val::Num(rep.signed_distance));
            }
            "connected" => {
                ac.max_pos(2)?;
                let target_v = ac.pick(0, &["target", "parts"])?;
                let tol = get_num(1, "tol", Some(1e-3))?;
                return self.eval_connected_op(target_v, tol, ctx);
            }
            "grounded" => {
                ac.max_pos(3)?;
                let target_v = ac.pick(0, &["target", "parts"])?;
                let z_plane = get_num_any(1, &["z", "z_plane"], Some(0.0))?;
                let tol = get_num(2, "tol", Some(1e-3))?;
                return self.eval_grounded_op(target_v, z_plane, tol, ctx);
            }
            "wall_around_hole" => {
                ac.max_pos(2)?;
                let part_v = ac.req(0, &["part"], "part")?;
                return self.eval_hole_wall_op(part_v, pos.get(1), &kw, ctx);
            }
            "fillet2d" | "fillet_2d" => {
                ac.max_pos(2)?;
                let pts_v = ac.req(0, &["points", "pts"], "2D points")?;
                let r_opt = ac.pick(1, &["r", "radius"])?;
                return eval_fillet2d_val(self.scene, pts_v, r_opt, &kw, ctx);
            }
            "component" | "group" => {
                let mut meshes = Vec::new();
                if let Some(pv) = ac.kw(&["parts", "items"])? {
                    if !pos.is_empty() {
                        return err_msg(ctx, "cannot combine positional meshes with parts=/items=");
                    }
                    self.mark_consumed_val(pv);
                    pv.collect_meshes_rec(&mut meshes, ctx)?;
                } else {
                    for p in &pos {
                        self.mark_consumed_val(p);
                        p.collect_meshes_rec(&mut meshes, ctx)?;
                    }
                }
                if meshes.is_empty() {
                    return err_msg(ctx, "component requires at least one mesh");
                }
                let mut iter = meshes.into_iter();
                let mut combined = iter.next().unwrap();
                for m in iter {
                    combined.append_mesh(&m);
                }
                return Ok(Val::Mesh(Arc::new(combined)));
            }
            "pivot" => {
                if pos.is_empty() {
                    return err_missing(ctx, "target mesh");
                }
                let mut rest = pos;
                let base = rest.remove(0);
                return self.apply_pipe_val(base, "pivot", rest, kw, sp);
            }
            "socket" | "marker" => {
                let mut kw_rest = kw;
                if let Some(tp) = kw_rest.remove("part") {
                    if pos.len() > 3 {
                        return err_msg(ctx, "expected at most 3 positional argument(s) when part= is specified");
                    }
                    return self.apply_pipe_val(tp, "socket", pos, kw_rest, sp);
                }
                if !pos.is_empty() && matches!(pos[0], Val::Mesh(_) | Val::Inst(_)) {
                    let mut r = pos;
                    let t = r.remove(0);
                    return self.apply_pipe_val(t, "socket", r, kw_rest, sp);
                }
                check_allowed_kwargs(&kw_rest, &["name", "at", "pos", "rot", "rotate"], ctx)?;
                let (sname, anchor) = parse_socket_anchor(&pos, &kw_rest, ctx)?;
                return Ok(Val::Socket(sname, anchor));
            }
            "extras" | "node_extras" | "mat_extras" => {
                if pos.is_empty() {
                    return err_missing(ctx, "target mesh or instance");
                }
                let mut rest = pos;
                let base = rest.remove(0);
                return self.apply_pipe_val(base, name, rest, kw, sp);
            }
            "section" => {
                ac.max_pos(2)?;
                let m = ac.req(0, &["part"], "part")?.as_mesh(ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let rep = mmcad_core::spatial::section_z(&m, z);
                self.scene.push_note(rep.summary("part"));
                return Ok(Val::Num(rep.area));
            }
            "checkpoint" => {
                ac.max_pos(1)?;
                let tag = require_non_empty(
                    ac.req_str(0, &["name", "tag"], "tag")?,
                    "tag",
                    ctx,
                )?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                ac.max_pos(1)?;
                let tag = require_non_empty(
                    ac.req_str(0, &["name", "tag"], "tag")?,
                    "tag",
                    ctx,
                )?;
                map_err_ctx(self.scene.rollback(tag), ctx)?;
                return Ok(Val::Bool(true));
            }
            "undo" => {
                ac.max_pos(0)?;
                map_err_ctx(self.scene.undo(), ctx)?;
                return Ok(Val::Bool(true));
            }
            "del" | "remove" => {
                ac.max_pos(1)?;
                let target = require_non_empty(
                    ac.req_str(0, &["name", "tag"], "part name")?,
                    "part name",
                    ctx,
                )?;
                #[cfg(feature = "mmcad-model")]
                if let Some(idx) = self.staged_open_parts.iter().position(|(k, _)| k == target) {
                    self.staged_open_parts.remove(idx);
                    let _ = self.scene.remove_part(target);
                    return Ok(Val::Bool(true));
                }
                map_err_ctx(self.scene.remove_part(target), ctx)?;
                return Ok(Val::Bool(true));
            }
            "units" | "unit" => {
                ac.max_pos(1)?;
                let raw = require_non_empty(
                    ac.req(0, &["unit", "name"], "unit (mm|cm|m|in)")?.as_str(ctx)?,
                    "unit",
                    ctx,
                )?;
                let u = map_err_ctx(mmcad_core::LengthUnit::parse(raw), ctx)?;
                self.scene.unit = u;
                return Ok(Val::Str(u.as_str().to_string()));
            }
            // Procedural Nature: Noise Fields, Variation, Frames & Placement
            "noise" | "fbm" | "ridged" | "strata" | "waves"
            | "vary" | "phyllotaxis" | "frame" | "frames" | "tips"
            | "scatter" | "filter" | "offset" | "jitter" | "snap" | "place" | "merge" | "join" | "inst" => {
                return self.eval_nature_val_call(name, pos, kw, sp, ctx);
            }
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), union([m1, m2, ...])
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "bevel" | "shell"
            | "extrude" | "inset" | "subsurf" | "subdiv" | "move" | "translate" | "rot"
            | "rotate" | "rot_local" | "scale" | "align_z0" | "align" | "on" | "place_on" | "mirror"
            | "pattern_linear" | "pattern_radial" | "array" | "radial"
            | "smooth" | "crease" | "flat" | "decimate" | "lod"
            | "mat" | "material" | "material_slot" | "slot"
            | "color" | "vcolor" | "vattr" | "smooth_normals" | "volume_normals"
            | "project_uv" | "oct_normals" | "pack_oct_normals" | "transfer_normals"
            | "deform" | "solidify"
            | "subdivide" | "displace" | "shade" | "paint"
            | "moss" | "bake" | "bake_texture" => {
                if pos.len() == 1
                    && kw.is_empty()
                    && matches!(pos[0], Val::List(_))
                    && matches!(name, "add" | "union")
                {
                    self.mark_consumed_val(&pos[0]);
                    let mut meshes = pos[0].as_mesh_list(ctx)?;
                    let first = meshes.remove(0);
                    if meshes.is_empty() {
                        return Ok(Val::Mesh(Arc::new(first)));
                    }
                    let op_id = self.scene.next_op();
                    let mut out = map_err_ctx(
                        mmcad_core::boolean::boolean_batch(&first, &meshes, BoolOp::Union, None, op_id),
                        ctx,
                    )?;
                    for s in &first.intents {
                        out.add_intent(s);
                    }
                    for m in &meshes {
                        for s in &m.intents {
                            out.add_intent(s);
                        }
                    }
                    return Ok(Val::Mesh(Arc::new(out)));
                }
                if pos.is_empty() {
                    return err_fmt(ctx, format_args!("requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let base_val = rest.remove(0);
                if matches!(name, "add" | "union" | "cut" | "sub" | "diff" | "intersect") {
                    self.mark_consumed_val(&base_val);
                }
                let base = base_val.as_mesh(ctx)?;
                let out = self.apply_pipe_op(base, name, rest, kw, sp)?;
                return Ok(Val::Mesh(Arc::new(out)));
            }
            "intent" => return self.eval_intent_call(pos, kw, ctx),
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut mesh = match name {
            "box" => {
                ac.max_pos(3)?;
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
                    return err_fmt(ctx, format_args!("box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"));
                }
                mmcad_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                ac.max_pos(4)?;
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                    return err_fmt(ctx, format_args!("cyl requires positive radius and height (r={r}, h={h})"));
                }
                let segs = parse_count_ctx(get_num_any(2, &["segs", "segments", "sides"], Some(32.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "cyl", "segs", segs, 3, 128);
                let mut m = mmcad_core::primitives::make_cylinder(r, h, segs, op_id);
                if let Some(ax_val) = ac.pick(3, &["axis"])? {
                    match parse_axis_xyz(ax_val, ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "cone" | "frustum" => {
                ac.max_pos(5)?;
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                if !h.is_finite() || h <= 1e-9 || !r0.is_finite() || !r1.is_finite() || r0 < 0.0 || r1 < 0.0 || r0.max(r1) <= 1e-9 {
                    return err_fmt(ctx, format_args!("cone requires positive height and at least one positive radius (r0={r0}, r1={r1}, h={h})"));
                }
                let segs = parse_count_ctx(get_num_any(3, &["segs", "segments"], Some(32.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "cone", "segs", segs, 3, 128);
                let mut m = mmcad_core::primitives::make_cone(r0, r1, h, segs, op_id);
                if let Some(ax_val) = ac.pick(4, &["axis"])? {
                    match parse_axis_xyz(ax_val, ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "sphere" => {
                ac.max_pos(2)?;
                let r = get_num_any(0, &["r", "radius"], None)?;
                if !r.is_finite() || r <= 1e-9 {
                    return err_fmt(ctx, format_args!("sphere requires positive radius (r={r})"));
                }
                let segs = parse_count_ctx(get_num_any(1, &["segs", "segments"], Some(32.0))?, "segs", 4, ctx)?;
                warn_if_clamped(self.scene, "sphere", "segs", segs, 4, 96);
                mmcad_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
            }
            "torus" => {
                ac.max_pos(3)?;
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                if !maj.is_finite() || !min.is_finite() || maj <= 1e-9 || min <= 1e-9 {
                    return err_fmt(ctx, format_args!("torus requires positive major and minor radii (R={maj}, r={min})"));
                }
                let segs = parse_count_ctx(get_num_any(2, &["segs", "segments"], Some(32.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "torus", "segs", segs, 6, 96);
                mmcad_core::primitives::make_torus(maj, min, segs, (segs / 2).max(12), op_id)
            }
            "revolve" => {
                ac.max_pos(2)?;
                let prof_val = ac.req(0, &["profile", "points", "pts"], "profile list")?;
                let prof = prof_val.as_vec2_list(ctx)?;
                let segs_raw = parse_count_ctx(get_num_any(1, &["segs", "segments"], Some(32.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "revolve", "segs", segs_raw, 6, 128);
                let segs_eff = segs_raw.clamp(6, 128);
                let elliptic = match kw.get("elliptic") {
                    None => (1.0, 1.0),
                    Some(Val::List(v)) if v.len() == 2 => (v[0].as_num(ctx)?, v[1].as_num(ctx)?),
                    Some(_) => return err_msg(ctx, "elliptic must be a 2-tuple (ex, ey)"),
                };
                let pleats = match kw.get("pleats") {
                    None => 0usize,
                    Some(v) => parse_count_ctx(v.as_num(ctx)?, "pleats", 0, ctx)?,
                };
                let depth = ac.get_num("depth")?.unwrap_or(0.0);
                let phase = ac.get_num("phase")?.unwrap_or(0.0);
                if pleats > 0 && segs_eff < 2 * pleats {
                    self.scene.push_warning(format!(
                        "revolve: segs={segs_eff} is less than 2 * pleats ({}) — increase segs to avoid aliasing",
                        2 * pleats
                    ));
                }
                map_err_ctx(mmcad_core::primitives::make_revolve_ex(&prof, segs_raw, elliptic, pleats, depth, phase, op_id), ctx)?
            }
            "arc_tube" => {
                ac.max_pos(7)?;
                let center = match ac.pick(0, &["center", "at"])? {
                    Some(v) => v.as_vec3(ctx)?,
                    None => Vec3::ZERO,
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = parse_count_ctx(get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))?, "segs", 1, ctx)?;
                warn_if_clamped(self.scene, "arc_tube", "segs", segs, 4, 128);
                map_err_ctx(mmcad_core::primitives::make_arc_tube(center, rx, rz, start, end, r, segs, 12, op_id), ctx)?
            }
            "tube" => {
                ac.max_pos(3)?;
                let pts = ac.req(0, &["points", "pts"], "points")?.as_vec3_list(ctx)?;
                let r = get_num_any(1, &["r", "radius"], Some(0.08))?;
                let segs = parse_count_ctx(get_num_any(2, &["segs", "segments"], Some(12.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "tube", "segs", segs, 6, 64);
                let closed = ac.get_bool("closed")?.unwrap_or(false);
                map_err_ctx(mmcad_core::primitives::make_tube(&pts, r, segs, closed, op_id), ctx)?
            }
            "extrude2d" => {
                ac.max_pos(3)?;
                let pts = ac.req(0, &["points", "pts"], "points")?.as_vec2_list(ctx)?;
                let plane = match kw.get("plane") {
                    None => mmcad_core::primitives::SketchPlane::Xy,
                    Some(v) => map_err_ctx(
                        mmcad_core::primitives::SketchPlane::parse(require_non_empty(v.as_str(ctx)?, "plane", ctx)?),
                        ctx,
                    )?,
                };
                let (lo_keys, hi_keys): (&[&str], &[&str]) = match plane {
                    mmcad_core::primitives::SketchPlane::Xy => (&["z0"], &["z1"]),
                    mmcad_core::primitives::SketchPlane::Xz => (&["y0", "z0"], &["y1", "z1"]),
                    mmcad_core::primitives::SketchPlane::Yz => (&["x0", "z0"], &["x1", "z1"]),
                };
                let h_opt = ac.kw(&["h", "height"])?
                    .map(|v| v.as_num(ctx))
                    .transpose()?;
                let center_flag = match kw.get("center") {
                    Some(Val::Bool(b)) => *b,
                    Some(v) => return err_msg(ctx, match v { _ => "center must be a bool" }),
                    None => false,
                };
                let lo_opt = ac.opt_num(1, lo_keys)?;
                let hi_opt = ac.opt_num(2, hi_keys)?;
                if lo_opt.is_some() && hi_opt.is_some() && h_opt.is_some() {
                    return err_msg(ctx, "cannot specify start, end, and h/height simultaneously");
                }
                let (w0, w1) = match (lo_opt, hi_opt, h_opt) {
                    (Some(a), Some(b), _) => (a, b),
                    (Some(a), None, Some(h)) => (a, a + h),
                    (None, Some(b), Some(h)) => (b - h, b),
                    (None, None, Some(h)) => {
                        if center_flag { (-0.5 * h, 0.5 * h) } else { (0.0, h) }
                    }
                    (Some(a), None, None) => (a, a + 1.0),
                    (None, Some(b), None) => (b - 1.0, b),
                    (None, None, None) => {
                        if center_flag { (-0.5, 0.5) } else { (0.0, 1.0) }
                    }
                };
                let bevel_req = ac.kw(&["bevel", "mode"])?;
                let use_bevel_mode = match bevel_req {
                    None | Some(Val::Bool(false)) => None,
                    Some(Val::Bool(true)) => Some(mmcad_core::primitives::BevelExtrudeMode::Hex),
                    Some(v) => Some(map_err_ctx(mmcad_core::primitives::BevelExtrudeMode::parse(v.as_str(ctx)?), ctx)?),
                };
                if let Some(mode) = use_bevel_mode {
                    if kw.contains_key("holes") {
                        return err_msg(ctx, "bevel extrude does not support holes= yet");
                    }
                    let angle_deg = ac.kw(&["angle", "slope"])?
                        .map(|v| v.as_num(ctx))
                        .transpose()?;
                    let dir = parse_dir_2d(kw.get("dir"), ctx)?;
                    let spread_deg = ac.get_num("spread")?.unwrap_or(75.0);
                    let edge_thickness = ac.kw(&["edge", "edge_thickness"])?
                        .map(|v| v.as_num(ctx))
                        .transpose()?
                        .unwrap_or(0.0);
                    let params = mmcad_core::primitives::BevelExtrudeParams {
                        z0: w0, z1: w1, mode, angle_deg, dir, spread_deg, edge_thickness,
                    };
                    let mut m = map_err_ctx(mmcad_core::primitives::make_bevel_extrude_2d(&pts, &params, op_id), ctx)?;
                    if plane != mmcad_core::primitives::SketchPlane::Xy {
                        mmcad_core::curves::remap_mesh_plane(&mut m, plane);
                    }
                    apply_optional_crease(&mut m, kw.get("crease"), Some(28.0), ctx)?;
                    m
                } else {
                    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();
                    if let Some(holes_v) = kw.get("holes") {
                        if let Val::List(items) = holes_v {
                            for h in items {
                                holes.push(h.as_vec2_list(ctx)?);
                            }
                        } else {
                            return err_msg(ctx, "holes must be list of 2D polygons");
                        }
                    }
                    let mut m = map_err_ctx(mmcad_core::curves::make_extrude_2d_on_plane(&pts, &holes, w0, w1, plane, op_id), ctx)?;
                    apply_optional_crease(&mut m, kw.get("crease"), None, ctx)?;
                    m
                }
            }
            "bevel_extrude" | "ridge_extrude" => {
                ac.max_pos(5)?;
                let pts = ac.req(0, &["points", "pts"], "points")?.as_vec2_list(ctx)?;
                let z0 = get_num(1, "z0", Some(-0.05))?;
                let default_z1 = if kw.contains_key("z0") && !kw.contains_key("z1") && pos.get(2).is_none() {
                    z0 + 0.1
                } else {
                    0.05
                };
                let z1 = get_num(2, "z1", Some(default_z1))?;
                let mode = if let Some(mv) = ac.pick(3, &["mode", "bevel"])? {
                    map_err_ctx(mmcad_core::primitives::BevelExtrudeMode::parse(mv.as_str(ctx)?), ctx)?
                } else {
                    mmcad_core::primitives::BevelExtrudeMode::Diamond
                };
                let angle_deg = ac.pick(4, &["angle", "slope"])?
                    .map(|v| v.as_num(ctx))
                    .transpose()?;
                let dir = parse_dir_2d(kw.get("dir"), ctx)?;
                let spread_deg = ac.get_num("spread")?.unwrap_or(75.0);
                let edge_thickness = ac.kw(&["edge", "edge_thickness"])?
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let params = mmcad_core::primitives::BevelExtrudeParams {
                    z0, z1, mode, angle_deg, dir, spread_deg, edge_thickness,
                };
                let mut m = map_err_ctx(mmcad_core::primitives::make_bevel_extrude_2d(&pts, &params, op_id), ctx)?;
                apply_optional_crease(&mut m, kw.get("crease"), Some(28.0), ctx)?;
                m
            }
            "pipe" | "hollow_cyl" => {
                ac.max_pos(5)?;
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs = parse_count_ctx(get_num_any(3, &["segs", "segments"], Some(32.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "pipe", "segs", segs, 6, 128);
                let mut m = map_err_ctx(mmcad_core::primitives::make_pipe(r_out, r_in, h, segs, op_id), ctx)?;
                if let Some(ax_val) = ac.pick(4, &["axis"])? {
                    match parse_axis_xyz(ax_val, ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "loft" => {
                ac.max_pos(2)?;
                let secs_val = ac.req(0, &["sections", "profiles"], "sections [(z, [(x,y),...]), ...]")?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(ctx)?;
                                let poly = pair[1].as_vec2_list(ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return err_msg(ctx, "each loft section must be (z, [(x,y), ...])");
                    }
                } else {
                    return err_msg(ctx, "sections must be a list");
                }
                let segs = parse_count_ctx(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "loft", "segs", segs, 8, 128);
                map_err_ctx(mmcad_core::primitives::make_loft(&sections, segs, op_id), ctx)?
            }
            "loft3d" => {
                ac.max_pos(6)?;
                let secs_val = ac.req(0, &["sections", "profiles", "loops"], "sections")?;
                let Val::List(items) = secs_val else {
                    return err_msg(ctx, "sections must be a list");
                };
                let mut sections = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(tup) if tup.len() == 2 && matches!(tup[0], Val::Frame(_)) => {
                            let Val::Frame(ref f) = tup[0] else { unreachable!() };
                            let poly = tup[1].as_vec2_list(ctx)?;
                            let def_f = mmcad_core::nature::Frame::from_origin_normal_yaw(
                                f.origin, f.normal, 0.0, f.scale,
                            );
                            let explicit_roll = (f.tangent - def_f.tangent).len_sq() > 1e-12;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Framed2d {
                                frame: **f, explicit_roll, profile: poly,
                            });
                        }
                        Val::List(tup)
                            if tup.len() == 3
                                && matches!(tup[0], Val::List(_))
                                && matches!(tup[1], Val::List(_))
                                && matches!(tup[2], Val::List(ref p) if !p.is_empty() && matches!(p[0], Val::List(_))) =>
                        {
                            let origin = tup[0].as_vec3(ctx)?;
                            let tangent = tup[1].as_vec3(ctx)?;
                            let poly = tup[2].as_vec2_list(ctx)?;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Tangent2d {
                                origin, tangent, profile: poly,
                            });
                        }
                        _ => {
                            let loop_pts = it.as_vec3_list(ctx)?;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Loop3d(loop_pts));
                        }
                    }
                }
                let segs = parse_count_ctx(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "loft3d", "segs", segs, 3, 128);
                let closed = ac.pick(2, &["closed"])?
                    .map(|v| v.as_bool(ctx))
                    .transpose()?
                    .unwrap_or(false);
                let subdiv_v = ac.pick(3, &["subdiv"])?
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let subdiv = parse_count_ctx(subdiv_v, "subdiv", 0, ctx)?;
                warn_if_clamped(self.scene, "loft3d", "subdiv", subdiv, 0, 16);
                let sharp_corners = ac.pick(4, &["sharp_corners"])?
                    .map(|v| v.as_bool(ctx))
                    .transpose()?
                    .unwrap_or(false);
                let crease_angle = ac.pick(5, &["crease_angle"])?
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .unwrap_or(35.0);
                map_err_ctx(
                    mmcad_core::primitives::make_loft3d_ex(&sections, segs, closed, subdiv, sharp_corners, crease_angle, op_id),
                    ctx,
                )?
            }
            "thread" | "helix" => {
                ac.max_pos(5)?;
                let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r"], None)?;
                let r_maj = get_num_any(1, &["r_major", "r_maj", "r_out"], Some(r_min * 1.15))?;
                let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                let turns = get_num_any(3, &["turns", "n"], Some(4.0))?;
                let segs = parse_count_ctx(get_num_any(4, &["segs", "segments"], Some(28.0))?, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "thread", "segs", segs, 12, 96);
                map_err_ctx(mmcad_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id), ctx)?
            }
            "gear" => {
                ac.max_pos(6)?;
                let teeth = parse_count_ctx(get_num_any(0, &["teeth", "z"], None)?, "teeth", 4, ctx)?;
                let module = get_num_any(1, &["module", "m", "mod"], Some(1.0))?;
                let h = get_num_any(2, &["h", "height", "thickness", "width"], Some(1.0))?;
                let pa = get_num_any(3, &["pressure_angle", "alpha", "pa"], Some(20.0))?;
                let bore = get_num_any(4, &["bore", "d_bore", "hole"], Some(0.0))?;
                let backlash = get_num_any(5, &["backlash"], Some(0.0))?;
                map_err_ctx(mmcad_core::primitives::make_gear(teeth, module, h, pa, bore, backlash, op_id), ctx)?
            }
            "sweep" => {
                ac.max_pos(2)?;
                let prof = ac.req(0, &["profile"], "2D profile")?.as_vec2_list(ctx)?;
                let path = ac.req(1, &["path"], "3D path")?.as_vec3_list(ctx)?;
                let closed = ac.get_bool("closed")?.unwrap_or(false);
                let scale_end = ac.kw_num(&["scale_end", "taper"])?.unwrap_or(1.0);
                let twist_deg = ac.kw_num(&["twist", "twist_deg"])?.unwrap_or(0.0);
                if (scale_end - 1.0).abs() > 1e-6 || twist_deg.abs() > 1e-6 {
                    map_err_ctx(mmcad_core::curves::make_sweep_advanced(&prof, &path, scale_end, twist_deg, closed, op_id), ctx)?
                } else {
                    map_err_ctx(mmcad_core::primitives::make_sweep(&prof, &path, closed, op_id), ctx)?
                }
            }
            "strand" => {
                ac.max_pos(8)?;
                let path = ac.req(0, &["path", "points", "pts"], "path")?.as_vec3_list(ctx)?;
                let n = path.len();
                if n < 2 {
                    return err_msg(ctx, "strand requires at least 2 path points");
                }
                let parse_scalar_or_vec = |v: &Val, label: &str| -> Result<(Option<f64>, Vec<f64>), String> {
                    match v {
                        Val::Num(x) => {
                            if !x.is_finite() {
                                return err_fmt(ctx, format_args!("{label} must be finite"));
                            }
                            Ok((Some(*x), vec![*x; n]))
                        }
                        Val::List(items) => {
                            let mut out = Vec::with_capacity(items.len());
                            for it in items {
                                out.push(it.as_num(ctx)?);
                            }
                            if out.len() != n {
                                return err_fmt(
                                    ctx,
                                    format_args!("strand {label} length ({}) must match path length ({n})", out.len()),
                                );
                            }
                            Ok((None, out))
                        }
                        _ => err_fmt(ctx, format_args!("{label} must be a number or list of numbers")),
                    }
                };
                let width_opt = ac.pick(1, &["width", "w"])?;
                let thick_opt = ac.pick(2, &["thick", "t", "thickness"])?;
                let (w_scalar, mut widths) = match width_opt {
                    Some(v) => parse_scalar_or_vec(v, "width")?,
                    None => (Some(0.20), vec![0.20; n]),
                };
                let thicks = match thick_opt {
                    None => widths.iter().map(|&w| 0.4 * w).collect(),
                    Some(v) => {
                        let (t_scalar, ts) = parse_scalar_or_vec(v, "thick")?;
                        if let Some(t0) = t_scalar {
                            if w_scalar.is_none() && (widths[0] <= 1e-7 || widths[n - 1] <= 1e-7) {
                                let w_max = widths.iter().copied().fold(0.0f64, f64::max);
                                if w_max > 1e-7 {
                                    widths.iter().map(|&w| t0 * (w / w_max)).collect()
                                } else {
                                    ts
                                }
                            } else {
                                ts
                            }
                        } else {
                            if let Some(w0) = w_scalar {
                                if ts[0] <= 1e-7 || ts[n - 1] <= 1e-7 {
                                    let t_max = ts.iter().copied().fold(0.0f64, f64::max);
                                    if t_max > 1e-7 {
                                        widths = ts.iter().map(|&t| w0 * (t / t_max)).collect();
                                    }
                                }
                            }
                            ts
                        }
                    }
                };
                let normal_opt: Option<Vec<Vec3>> = match ac.pick(3, &["normal"])? {
                    None => None,
                    Some(Val::Frame(f)) => Some(vec![f.normal; n]),
                    Some(Val::Frames(fs)) => {
                        if fs.len() != n {
                            return err_fmt(ctx, format_args!("strand normal length ({}) must match path length ({n})", fs.len()));
                        }
                        Some(fs.iter().map(|f| f.normal).collect())
                    }
                    Some(Val::List(items)) if items.len() == 3 && matches!(items[0], Val::Num(_)) => {
                        let v = Val::List(items.clone()).as_vec3(ctx)?;
                        Some(vec![v; n])
                    }
                    Some(v) => {
                        let ns = v.as_vec3_list(ctx)?;
                        if ns.len() != n {
                            return err_fmt(ctx, format_args!("strand normal length ({}) must match path length ({n})", ns.len()));
                        }
                        Some(ns)
                    }
                };
                let twists = match ac.pick(4, &["twist", "twist_deg"])? {
                    None => vec![0.0; n],
                    Some(Val::Num(deg)) => {
                        if !deg.is_finite() {
                            return err_msg(ctx, "twist must be finite");
                        }
                        let denom = (n - 1) as f64;
                        (0..n).map(|i| *deg * (i as f64) / denom).collect()
                    }
                    Some(v) => parse_scalar_or_vec(v, "twist")?.1,
                };
                let segs_v = ac.pick(5, &["segs", "segments"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(8.0);
                let segs = parse_count_ctx(segs_v, "segs", 3, ctx)?;
                warn_if_clamped(self.scene, "strand", "segs", segs, 3, 64);
                let blunt = ac.pick(6, &["blunt"])?
                    .map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(false);
                let subdiv_v = ac.pick(7, &["subdiv"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(2.0);
                let subdiv = parse_count_ctx(subdiv_v, "subdiv", 0, ctx)?;
                warn_if_clamped(self.scene, "strand", "subdiv", subdiv, 0, 16);
                let band_attr = match ac.kw(&["band_attr", "attr"])? {
                    Some(v) => Some(require_non_empty(v.as_str(ctx)?, "band_attr", ctx)?),
                    None => None,
                };
                let band_id = ac.get_num("band_id")?.unwrap_or(0.0) as f32;
                let sp = mmcad_core::primitives::StrandParams {
                    path: &path, width: &widths, thick: &thicks, normal: normal_opt.as_deref(),
                    twist_deg: &twists, segs, blunt, subdiv,
                };
                map_err_ctx(mmcad_core::primitives::make_strand_with_band(&sp, band_attr, band_id, op_id), ctx)?
            }
            "text3d" | "text" => {
                ac.max_pos(3)?;
                let txt = require_non_empty(
                    ac.req_str(0, &["text"], "text string")?,
                    "text",
                    ctx,
                )?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                map_err_ctx(mmcad_core::primitives::make_text_3d(txt, h, d, op_id), ctx)?
            }
            "load" | "import" => {
                ac.max_pos(2)?;
                let path_or_key = require_non_empty(
                    ac.req_str(0, &["path", "file"], "path/asset string")?,
                    "path",
                    ctx,
                )?;
                let yup = ac.pick(1, &["yup"])?
                    .map(|v| v.as_bool(ctx))
                    .transpose()?;
                let preserve_scene = ac.kw(&["preserve_scene"])?
                    .map(|v| v.as_bool(ctx))
                    .transpose()?
                    .unwrap_or(false);
                if preserve_scene {
                    if !self.can_preserve_scene_here {
                        return err_msg(
                            ctx,
                            "load(..., preserve_scene=true) is a top-level scene statement and cannot be assigned, piped, or used in an expression (omit preserve_scene=true for single-mesh load)",
                        );
                    }
                    if kw.contains_key("rot")
                        || kw.contains_key("rotate")
                        || kw.contains_key("at")
                        || kw.contains_key("center")
                        || kw.contains_key("z0")
                    {
                        return err_msg(
                            ctx,
                            "load(..., preserve_scene=true) preserves per-node scene transforms and cannot be combined with at=/rot=/z0=",
                        );
                    }
                    let (loaded_parts, loaded_sockets) =
                        map_err_ctx(self.scene.load_asset_scene_with_opts(path_or_key, yup), ctx)?;
                    for pname in loaded_parts {
                        if let Ok(m) = self.scene.get_part(&pname) {
                            self.globals.insert(pname, Val::Mesh(Arc::clone(m)));
                        }
                    }
                    for sname in loaded_sockets {
                        if let Ok(idx) = self
                            .scene
                            .scene_sockets
                            .binary_search_by(|(k, _)| k.as_str().cmp(sname.as_str()))
                        {
                            let (ref k, ref sock) = self.scene.scene_sockets[idx];
                            self.globals
                                .insert(k.clone(), Val::Socket(k.clone(), sock.clone()));
                        }
                    }
                    return Ok(Val::SceneLoaded);
                }
                map_err_ctx(self.scene.load_asset_mesh_with_opts(path_or_key, yup), ctx)?
            }
            "hull" | "branches" | "tufts" => self.eval_nature_mesh_call(name, &pos, &kw, op_id, ctx)?,
            #[cfg(feature = "mmcad-model")]
            "station" | "row" => return self.eval_station_row_call(&pos, &kw, ctx),
            #[cfg(feature = "mmcad-model")]
            "ring_of" => return self.eval_ring_of_call(None, &pos, &kw, ctx),
            #[cfg(feature = "mmcad-model")]
            "station_loft" => self.eval_station_loft_call(&pos, &kw, op_id, ctx)?,
            #[cfg(feature = "mmcad-model")]
            "weld" => self.eval_weld_call(None, &pos, &kw, op_id, ctx)?,
            #[cfg(feature = "mmcad-model")]
            "hem" => self.eval_hem_call(None, &pos, &kw, op_id, ctx)?,
            _ => return err_fmt(ctx, format_args!("unknown function '{name}'")),
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = ac.kw(&["rot", "rotate"])? {
            let rv = rot.as_vec3(ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
        }
        if name != "arc_tube" {
            let at_val = if name == "extrude2d" && matches!(kw.get("center"), Some(Val::Bool(_))) {
                kw.get("at")
            } else {
                ac.kw(&["at", "center"])?
            };
            if let Some(at) = at_val {
                let pts = at.as_vec3_list(ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    return err_fmt(ctx, format_args!("at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                }
                if pts.len() == 1 {
                    mesh.translate(pts[0]);
                } else if pts.len() > 1 {
                    let base = mesh;
                    let mut combined = PolyMesh::new();
                    for p in pts {
                        let mut inst = base.clone();
                        inst.translate(p);
                        if combined.faces.is_empty() {
                            combined = inst;
                        } else if combined.aabb().overlaps(&inst.aabb(), 1e-5) {
                            combined = map_err_ctx(mmcad_core::boolean::boolean_op(&combined, &inst, BoolOp::Union, None, op_id), ctx)?;
                        } else {
                            combined.append_mesh(&inst);
                        }
                    }
                    mesh = combined;
                }
            }
        }
        if !matches!(name, "extrude2d" | "bevel_extrude" | "ridge_extrude") {
            if let Some(z0v) = kw.get("z0") {
                let z0 = z0v.as_num(ctx)?;
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
                }
            }
        }
        ensure_finite_verts(&mesh.verts, ctx)?;
        Ok(Val::Mesh(Arc::new(mesh)))
    }

    #[cold]
    #[inline(never)]
    fn apply_pipe_val(
        &mut self,
        cur: Val,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<Val, String> {
        let ctx = &Ctx::pipe(sp, op_name);
        if matches!(cur, Val::SceneLoaded) {
            return err_msg(
                ctx,
                "load(..., preserve_scene=true) populates scene parts directly and cannot be piped or used as a single mesh expression",
            );
        }
        let ac = &Args { pos: &pos, kw: &kw, ctx };
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, ctx)?;
        }
        let op_id = self.scene.next_op();
        match op_name {
            "fillet2d" | "fillet_2d" => {
                ac.max_pos(1)?;
                let r_opt = ac.pick(0, &["r", "radius"])?;
                eval_fillet2d_val(self.scene, &cur, r_opt, &kw, ctx)
            }
            "connected" => {
                ac.max_pos(1)?;
                let tol = ac.opt_num(0, &["tol"])?.unwrap_or(1e-3);
                self.eval_connected_op(Some(&cur), tol, ctx)
            }
            "grounded" => {
                ac.max_pos(2)?;
                let z_plane = ac.opt_num(0, &["z", "z_plane"])?.unwrap_or(0.0);
                let tol = ac.opt_num(1, &["tol"])?.unwrap_or(1e-3);
                self.eval_grounded_op(Some(&cur), z_plane, tol, ctx)
            }
            "wall_around_hole" => {
                ac.max_pos(1)?;
                self.eval_hole_wall_op(&cur, pos.first(), &kw, ctx)
            }
            #[cfg(feature = "mmcad-model")]
            "ring_of" => self.eval_ring_of_call(Some(&cur), &pos, &kw, ctx),
            #[cfg(feature = "mmcad-model")]
            "weld" => {
                self.mark_consumed_val(&cur);
                let out = self.eval_weld_call(Some(cur.as_mesh(ctx)?), &pos, &kw, op_id, ctx)?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            #[cfg(feature = "mmcad-model")]
            "hem" => {
                self.mark_consumed_val(&cur);
                let out = self.eval_hem_call(Some(cur.as_mesh(ctx)?), &pos, &kw, op_id, ctx)?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            "pivot" => {
                let p = parse_pivot_vec3(&pos, &kw, ctx)?;
                let mut m = cur.as_mesh(ctx)?;
                m.pivot = Some(p);
                Ok(Val::Mesh(Arc::new(m)))
            }
            "socket" | "marker" => {
                let (sname, anchor) = parse_socket_anchor(&pos, &kw, ctx)?;
                match cur {
                    Val::Inst(mut iv) => {
                        mmcad_core::mesh::sockets_insert(&mut iv.extra_sockets, sname, anchor);
                        Ok(Val::Inst(iv))
                    }
                    other => {
                        let mut m = other.as_mesh(ctx)?;
                        mmcad_core::mesh::sockets_insert(&mut m.sockets, sname, anchor);
                        Ok(Val::Mesh(Arc::new(m)))
                    }
                }
            }
            "extras" | "node_extras" => {
                ac.max_pos(0)?;
                let kv_json = parse_extras_map(&kw, ctx)?;
                match cur {
                    Val::Inst(mut iv) => {
                        mmcad_core::mesh::extras_extend(&mut iv.node_extras, &kv_json);
                        Ok(Val::Inst(iv))
                    }
                    Val::Socket(sname, mut sock) => {
                        mmcad_core::mesh::extras_extend(&mut sock.extras, &kv_json);
                        Ok(Val::Socket(sname, sock))
                    }
                    other => {
                        let mut m = other.as_mesh(ctx)?;
                        mmcad_core::mesh::extras_extend(&mut m.node_extras, &kv_json);
                        Ok(Val::Mesh(Arc::new(m)))
                    }
                }
            }
            "mat_extras" => {
                ac.max_pos(0)?;
                let kv_json = parse_extras_map(&kw, ctx)?;
                let mut m = cur.as_mesh(ctx)?;
                if m.materials.is_empty() {
                    m.materials.push(mmcad_core::Material::default());
                }
                for mat in &mut m.materials {
                    mmcad_core::mesh::extras_extend(&mut mat.extras, &kv_json);
                }
                Ok(Val::Mesh(Arc::new(m)))
            }
            "move" | "translate" if matches!(cur, Val::Inst(_)) => {
                ac.max_pos(3)?;
                let Val::Inst(mut iv) = cur else { unreachable!() };
                let d = if pos.len() == 1 {
                    pos[0].as_vec3(ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                iv.translation += d;
                if !iv.translation.is_finite() {
                    return err_msg(ctx, "non-finite instance translation");
                }
                let mut baked = (*iv.baked).clone();
                baked.translate(d);
                ensure_finite_verts(&baked.verts, ctx)?;
                iv.baked = Arc::new(baked);
                Ok(Val::Inst(iv))
            }
            "move" | "translate" if matches!(cur, Val::Socket(_, _)) => {
                ac.max_pos(3)?;
                let Val::Socket(sname, mut sock) = cur else { unreachable!() };
                let d = if pos.len() == 1 {
                    pos[0].as_vec3(ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                sock.position += d;
                if !sock.position.is_finite() {
                    return err_msg(ctx, "non-finite socket position");
                }
                Ok(Val::Socket(sname, sock))
            }
            "rot" | "rotate" | "rot_local" if matches!(cur, Val::Socket(_, _)) => {
                let Val::Socket(sname, mut sock) = cur else { unreachable!() };
                let rv = parse_rot_euler_deg(&pos, &kw, ctx)?;
                if !rv.is_finite() {
                    return err_msg(ctx, "non-finite socket rotation");
                }
                let piv = match kw.get("pivot") {
                    None if op_name == "rot_local" => sock.position,
                    None | Some(Val::None) => Vec3::ZERO,
                    Some(Val::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "center" | "mid" | "bbox" | "centroid" | "pivot" | "local" => sock.position,
                        "origin" | "world" => Vec3::ZERO,
                        other => {
                            return err_fmt(
                                ctx,
                                format_args!("unknown pivot '{other}' (expected 'center', 'centroid', 'pivot', 'origin', or (px, py, pz))"),
                            );
                        }
                    },
                    Some(v @ (Val::List(_) | Val::Frame(_))) => v.as_vec3(ctx)?,
                    Some(_) => return err_msg(ctx, "pivot expects 'center' or (px, py, pz)"),
                };
                if (sock.position - piv).len_sq() > 1e-24 {
                    sock.position = (sock.position - piv).rotate_euler_xyz_deg(rv.x, rv.y, rv.z) + piv;
                }
                sock.rotation_deg += rv;
                if !sock.position.is_finite() || !sock.rotation_deg.is_finite() {
                    return err_msg(ctx, "non-finite socket transform");
                }
                Ok(Val::Socket(sname, sock))
            }
            "rot" | "rotate" | "rot_local" if matches!(cur, Val::Inst(_)) && !kw.contains_key("pivot") && op_name != "rot_local" => {
                let Val::Inst(mut iv) = cur else { unreachable!() };
                let rv = parse_rot_euler_deg(&pos, &kw, ctx)?;
                iv.rotation_deg += rv;
                if !iv.rotation_deg.is_finite() {
                    return err_msg(ctx, "non-finite instance rotation");
                }
                let mut baked = (*iv.proto).clone();
                baked.scale(iv.scale);
                baked.rotate_deg(iv.rotation_deg.x, iv.rotation_deg.y, iv.rotation_deg.z);
                baked.translate(iv.translation);
                ensure_finite_verts(&baked.verts, ctx)?;
                iv.baked = Arc::new(baked);
                Ok(Val::Inst(iv))
            }
            "scale" if matches!(cur, Val::Inst(_)) => {
                ac.max_pos(3)?;
                let Val::Inst(mut iv) = cur else { unreachable!() };
                if pos.is_empty() {
                    return err_missing(ctx, "scale");
                }
                let sv = if pos.len() == 1 {
                    match &pos[0] {
                        Val::Num(n) => Vec3::splat(*n),
                        _ => pos[0].as_vec3(ctx)?,
                    }
                } else {
                    let sx = pos[0].as_num(ctx)?;
                    let sy = pos.get(1).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(sx);
                    let sz = pos.get(2).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(sy);
                    Vec3::new(sx, sy, sz)
                };
                if !sv.is_finite() || sv.x.abs() <= 1e-9 || sv.y.abs() <= 1e-9 || sv.z.abs() <= 1e-9 {
                    return err_fmt(ctx, format_args!("scale requires non-zero finite axes (sx={}, sy={}, sz={})", sv.x, sv.y, sv.z));
                }
                iv.scale = Vec3::new(iv.scale.x * sv.x, iv.scale.y * sv.y, iv.scale.z * sv.z);
                if !iv.scale.is_finite() {
                    return err_msg(ctx, "non-finite instance scale");
                }
                let mut baked = (*iv.proto).clone();
                baked.scale(iv.scale);
                baked.rotate_deg(iv.rotation_deg.x, iv.rotation_deg.y, iv.rotation_deg.z);
                baked.translate(iv.translation);
                ensure_finite_verts(&baked.verts, ctx)?;
                iv.baked = Arc::new(baked);
                Ok(Val::Inst(iv))
            }
            "tips" => {
                ac.max_pos(0)?;
                let m = cur.as_mesh(ctx)?;
                Ok(Val::Frames(m.tip_frames))
            }
            "scatter" => {
                ac.max_pos(3)?;
                let m = cur.as_mesh(ctx)?;
                let cnt_v = ac.pick(0, &["count", "n"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(24.0);
                let cnt = parse_count_ctx(cnt_v, "count", 1, ctx)?;
                let min_dist = ac.pick(1, &["min_dist"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let seed = ac.pick(2, &["seed"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let frames = map_err_ctx(
                    mmcad_core::nature::scatter_mesh(&m, cnt, min_dist, mmcad_core::nature::seed_u64(seed)),
                    ctx,
                )?;
                Ok(Val::Frames(frames))
            }
            "filter" => {
                ac.max_pos(0)?;
                let frames = cur.as_frames(ctx)?;
                if kw.contains_key("min_normal_z") && kw.contains_key("max_slope") {
                    return err_msg(ctx, "duplicate argument 'max_slope' (conflicts with 'min_normal_z')");
                }
                let min_nz_slope = kw.get("max_slope")
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .map(|deg| mmcad_core::det_math::cos(mmcad_core::det_math::to_radians(deg.clamp(0.0, 180.0))));
                let min_nz = kw.get("min_normal_z")
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .or(min_nz_slope);
                let max_nz = ac.get_num("max_normal_z")?;
                let min_z = ac.get_num("min_z")?;
                let max_z = ac.get_num("max_z")?;
                let limit = kw.get("limit")
                    .map(|v| v.as_num(ctx).and_then(|x| parse_count_ctx(x, "limit", 0, ctx)))
                    .transpose()?;
                Ok(Val::Frames(mmcad_core::nature::filter_frames(
                    &frames, min_nz, max_nz, min_z, max_z, limit,
                )))
            }
            "offset" => {
                ac.max_pos(1)?;
                let frames = cur.as_frames(ctx)?;
                let (dist, delta) = if let Some(dv) = kw.get("delta") {
                    if !pos.is_empty() && (kw.contains_key("dist") || kw.contains_key("d")) {
                        return err_msg(ctx, "duplicate argument 'dist'");
                    }
                    let d = ac.pick(0, &["dist", "d"])?
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                    (d, Some(dv.as_vec3(ctx)?))
                } else if let Some(Val::List(_)) = pos.first() {
                    if kw.contains_key("dist") || kw.contains_key("d") {
                        return err_msg(ctx, "duplicate argument 'dist'");
                    }
                    (0.0, Some(pos[0].as_vec3(ctx)?))
                } else {
                    let d = ac.pick(0, &["dist", "d"])?
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                    (d, None)
                };
                Ok(Val::Frames(mmcad_core::nature::offset_frames(&frames, dist, delta)))
            }
            "jitter" => {
                let seed = ac.get_num("seed")?.unwrap_or(1.0);
                let s_u64 = mmcad_core::nature::seed_u64(seed);
                match cur {
                    Val::Frames(_) | Val::Frame(_) => {
                        ac.max_pos(3)?;
                        let frames = cur.as_frames(ctx)?;
                        let pos_v = match ac.pick(0, &["pos", "spread"])? {
                            Some(v @ Val::List(_)) => v.as_vec3(ctx)?,
                            Some(v) => Vec3::splat(v.as_num(ctx)?),
                            None => Vec3::ZERO,
                        };
                        let angle = ac.pick(1, &["angle", "yaw"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                        let scale_sp = ac.pick(2, &["scale"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                        Ok(Val::Frames(mmcad_core::nature::jitter_frames(&frames, pos_v, angle, scale_sp, s_u64)))
                    }
                    Val::Num(base) => {
                        ac.max_pos(1)?;
                        let spread = ac.opt_num(0, &["spread", "pos"])?.unwrap_or(0.1);
                        let idx = ac.kw_num(&["index", "i"])?.unwrap_or(0.0).round() as i64;
                        Ok(Val::Num(mmcad_core::nature::vary(base, spread, idx, s_u64)))
                    }
                    Val::List(ref items) if items.len() == 3 && matches!(items[0], Val::Num(_)) => {
                        ac.max_pos(1)?;
                        let p = cur.as_vec3(ctx)?;
                        let spread = match ac.pick(0, &["spread", "pos"])? {
                            Some(v @ Val::List(_)) => v.as_vec3(ctx)?,
                            Some(v) => Vec3::splat(v.as_num(ctx)?),
                            None => Vec3::splat(0.1),
                        };
                        let idx = ac.kw_num(&["index", "i"])?.unwrap_or(0.0).round() as i64;
                        let j = mmcad_core::nature::jitter_vec3(p, spread, idx, s_u64);
                        Ok(Val::List(vec![Val::Num(j.x), Val::Num(j.y), Val::Num(j.z)]))
                    }
                    Val::List(_) => {
                        ac.max_pos(1)?;
                        let pts = cur.as_vec3_list(ctx)?;
                        let spread = match ac.pick(0, &["spread", "pos"])? {
                            Some(v @ Val::List(_)) => v.as_vec3(ctx)?,
                            Some(v) => Vec3::splat(v.as_num(ctx)?),
                            None => Vec3::splat(0.1),
                        };
                        let mut out = Vec::with_capacity(pts.len());
                        for (i, p) in pts.into_iter().enumerate() {
                            let j = mmcad_core::nature::jitter_vec3(p, spread, i as i64, s_u64);
                            out.push(Val::List(vec![Val::Num(j.x), Val::Num(j.y), Val::Num(j.z)]));
                        }
                        Ok(Val::List(out))
                    }
                    Val::Mesh(m) => {
                        ac.max_pos(1)?;
                        let spread = ac.pick(0, &["spread", "pos"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.05);
                        let pin_bottom = ac.get_bool("pin_bottom")?.unwrap_or(true);
                        let field = mmcad_core::nature::NoiseField::new(
                            mmcad_core::nature::NoiseKind::Fbm, 2.4, 3, 1.0, Vec3::X, s_u64,
                        );
                        let out = map_err_ctx(
                            mmcad_core::nature::displace_mesh(&m, &field, spread, None, None, None, pin_bottom, op_id),
                            ctx,
                        )?;
                        Ok(Val::Mesh(Arc::new(out)))
                    }
                    _ => err_msg(ctx, "jitter requires number, point(s), Frame(s), or mesh"),
                }
            }
            "snap" => {
                ac.max_pos(3)?;
                let target = ac.req(0, &["target"], "target mesh")?.as_mesh(ctx)?;
                let offset = ac.opt_num(1, &["offset"])?.unwrap_or(0.0);
                match cur {
                    Val::Mesh(prop) => {
                        let upright = ac.opt_num(2, &["upright"])?.unwrap_or(1.0);
                        let z_min = ac.get_num("z_min")?;
                        let xy = match kw.get("at") {
                            Some(Val::List(v)) if v.len() >= 2 => {
                                Some((v[0].as_num(ctx)?, v[1].as_num(ctx)?))
                            }
                            Some(Val::Frame(f)) => Some((f.origin.x, f.origin.y)),
                            Some(_) => return err_msg(ctx, "at expects (x, y), (x, y, z), or Frame"),
                            None => None,
                        };
                        let out = map_err_ctx(
                            mmcad_core::nature::snap_mesh_to_target(&prop, &target, xy, offset, upright, z_min),
                            ctx,
                        )?;
                        Ok(Val::Mesh(Arc::new(out)))
                    }
                    _ => {
                        ac.max_pos(2)?;
                        let frames = cur.as_frames(ctx)?;
                        let pts: Vec<Vec3> = frames.iter().map(|f| f.origin).collect();
                        Ok(Val::Frames(mmcad_core::nature::snap_points_to_mesh(&target, &pts, offset)))
                    }
                }
            }
            "inst" => match cur {
                Val::Mesh(a) => self.eval_inst_val(a, Vec3::ZERO, Vec3::ZERO, Vec3::splat(1.0), &[], &[], &pos, &kw, ctx),
                Val::Inst(iv) => self.eval_inst_val(iv.proto, iv.translation, iv.rotation_deg, iv.scale, &iv.node_extras, &iv.extra_sockets, &pos, &kw, ctx),
                _ => err_msg(ctx, "expected mesh prototype"),
            },
            "place" => {
                check_max_pos(&pos, 1, ctx)?;
                let (prop, frames) = match cur {
                    Val::Mesh(m) => {
                        let fr_v = req_opt(pick_arg(&pos, &kw, 0, &["frames", "at"], ctx)?, ctx, "frames or points")?;
                        ((*m).clone(), fr_v.as_frames(ctx)?)
                    }
                    _ => {
                        let fr = cur.as_frames(ctx)?;
                        let pr = req_opt(pick_arg(&pos, &kw, 0, &["prop"], ctx)?, ctx, "prop mesh")?.as_mesh(ctx)?;
                        (pr, fr)
                    }
                };
                let offset = kw.get("offset").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let upright = kw.get("upright").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let scale_var = kw.get("scale_var").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let scale_by_frame = kw.get("scale_by_frame").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(false);
                let yaw_jitter = kw.get("yaw_jitter").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(true);
                let z_min = kw.get("z_min").map(|v| v.as_num(ctx)).transpose()?;
                let union_all = kw.get("union").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(false);
                let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let out = map_err_ctx(
                    mmcad_core::nature::place_on_frames(
                        &prop, &frames, offset, upright, scale_var, scale_by_frame,
                        yaw_jitter, z_min, union_all, mmcad_core::nature::seed_u64(seed), op_id,
                    ),
                    ctx,
                )?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            _ => {
                let base = cur.as_mesh(ctx)?;
                let next_mesh = self.apply_pipe_op(base, op_name, pos, kw, sp)?;
                Ok(Val::Mesh(Arc::new(next_mesh)))
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_connected_op(&mut self, target: Option<&Val>, tol: f64, ctx: &Ctx<'_>) -> Result<Val, String> {
        let meshes = self.resolve_predicate_meshes(target, ctx)?;
        let rep = map_err_ctx(mmcad_core::spatial::check_connected(&meshes, tol), ctx)?;
        let msg = format!(
            "connected={} components={} min_gap={:.4}",
            rep.connected, rep.components, rep.min_gap
        );
        self.scene.push_note(format!(
            "connected(): {msg} at=({:.3},{:.3},{:.3})",
            rep.witness[0], rep.witness[1], rep.witness[2]
        ));
        self.last_witness = Some((rep.witness, msg));
        Ok(Val::Bool(rep.connected))
    }

    #[cold]
    #[inline(never)]
    fn eval_grounded_op(&mut self, target: Option<&Val>, z_plane: f64, tol: f64, ctx: &Ctx<'_>) -> Result<Val, String> {
        let meshes = self.resolve_predicate_meshes(target, ctx)?;
        let rep = map_err_ctx(mmcad_core::spatial::check_grounded(&meshes, z_plane, tol), ctx)?;
        let msg = format!(
            "grounded={} min_z={:.4} z={:.4} delta_z={:+.4} ({})",
            rep.grounded, rep.min_z, rep.z_plane, rep.delta_z, rep.reason
        );
        self.scene.push_note(format!(
            "grounded(z={:.3}): ok={} min_z={:.4} delta_z={:+.4} at=({:.3},{:.3},{:.3})",
            rep.z_plane, rep.grounded, rep.min_z, rep.delta_z, rep.witness[0], rep.witness[1], rep.witness[2]
        ));
        self.last_witness = Some((rep.witness, msg));
        Ok(Val::Bool(rep.grounded))
    }

    #[cold]
    #[inline(never)]
    fn eval_hole_wall_op(
        &mut self,
        part_v: &Val,
        sel_pos: Option<&Val>,
        kw: &HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        let mesh = part_v.as_mesh(ctx)?;
        let (sel_opt, pt_opt) = parse_hole_query_args(sel_pos, kw, ctx)?;
        let rep = map_err_ctx(mmcad_core::spatial::wall_around_hole(&mesh, sel_opt.as_deref(), pt_opt), ctx)?;
        let msg = format!(
            "wall_around_hole={:.4} holes_checked={}",
            rep.min_wall, rep.holes_checked
        );
        self.scene.push_note(format!(
            "wall_around_hole(): min_wall={:.4} holes={} at=({:.3},{:.3},{:.3})",
            rep.min_wall, rep.holes_checked, rep.outer_hit[0], rep.outer_hit[1], rep.outer_hit[2]
        ));
        self.last_witness = Some((rep.outer_hit, msg));
        Ok(Val::Num(rep.min_wall))
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_inst_val(
        &self,
        proto: Arc<PolyMesh>,
        base_translation: Vec3,
        base_rotation_deg: Vec3,
        base_scale: Vec3,
        base_extras: &[(String, mmcad_core::mesh::ExtraVal)],
        base_sockets: &[(String, mmcad_core::mesh::SocketAnchor)],
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        check_max_pos(pos, 1, ctx)?;
        let scale = if let Some(sv) = kw.get("scale") {
            let s = match sv {
                Val::Num(n) => Vec3::new(*n, *n, *n),
                _ => sv.as_vec3(ctx)?,
            };
            Vec3::new(base_scale.x * s.x, base_scale.y * s.y, base_scale.z * s.z)
        } else {
            base_scale
        };
        if !scale.is_finite() || scale.x.abs() <= 1e-9 || scale.y.abs() <= 1e-9 || scale.z.abs() <= 1e-9 {
            return err_fmt(
                ctx,
                format_args!("scale requires finite non-zero axes (sx={}, sy={}, sz={})", scale.x, scale.y, scale.z),
            );
        }
        let rot = if let Some(rv) = pick_arg(&[], kw, 0, &["rot", "rotate"], ctx)? {
            base_rotation_deg + rv.as_vec3(ctx)?
        } else {
            base_rotation_deg
        };
        if !rot.is_finite() {
            return err_msg(ctx, "non-finite instance rotation");
        }
        let z0_opt = kw.get("z0").map(|v| v.as_num(ctx)).transpose()?;

        let mut base_scaled_rot = (*proto).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            base_scaled_rot.scale(scale);
        }
        if rot.len_sq() > 1e-12 {
            base_scaled_rot.rotate_deg(rot.x, rot.y, rot.z);
        }
        ensure_finite_verts(&base_scaled_rot.verts, ctx)?;
        let base_bb = base_scaled_rot.aabb();
        let z0_shift = match z0_opt {
            Some(z0) if base_bb.is_valid() => Some(z0 - base_bb.min.z),
            _ => None,
        };

        let at_val = pick_arg(pos, kw, 0, &["at", "center", "frames"], ctx)?;
        let translations = match at_val {
            Some(v) => v.as_vec3_list(ctx)?,
            None => vec![Vec3::ZERO],
        };
        if translations.is_empty() {
            return err_msg(ctx, "empty placement list");
        }
        if translations.len() > MAX_BATCH_POINTS {
            return err_fmt(ctx, format_args!("placement count {} exceeds limit ({MAX_BATCH_POINTS})", translations.len()));
        }

        let make_one = |tr_delta: Vec3| -> Result<InstVal, String> {
            let mut tr = base_translation + tr_delta;
            if let Some(dz) = z0_shift {
                tr.z = dz;
            }
            if !tr.is_finite() {
                return err_msg(ctx, "non-finite instance translation");
            }
            let mut baked = base_scaled_rot.clone();
            if tr.len_sq() > 1e-12 {
                baked.translate(tr);
            }
            ensure_finite_verts(&baked.verts, ctx)?;
            Ok(InstVal {
                proto: Arc::clone(&proto),
                translation: tr,
                rotation_deg: rot,
                scale,
                baked: Arc::new(baked),
                node_extras: base_extras.to_vec(),
                extra_sockets: base_sockets.to_vec(),
            })
        };

        if translations.len() == 1 {
            Ok(Val::Inst(Box::new(make_one(translations[0])?)))
        } else {
            let mut out = Vec::with_capacity(translations.len());
            for tr in translations {
                out.push(Val::Inst(Box::new(make_one(tr)?)));
            }
            Ok(Val::List(out))
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_join_meshes(
        &mut self,
        first: Option<PolyMesh>,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let mut others: Vec<PolyMesh> = Vec::new();
        if let Some(pv) = kw.get("parts") {
            if !pos.is_empty() || kw.contains_key("other") {
                return err_msg(ctx, "cannot combine parts= with positional meshes or other=");
            }
            self.mark_consumed_val(pv);
            others.extend(pv.as_mesh_list(ctx)?);
        } else if pos.len() == 1 && matches!(pos[0], Val::List(_)) {
            if kw.contains_key("other") {
                return err_msg(ctx, "cannot combine mesh list operand with other=");
            }
            self.mark_consumed_val(&pos[0]);
            others.extend(pos[0].as_mesh_list(ctx)?);
        } else {
            for p in pos {
                self.mark_consumed_val(p);
                others.push(p.as_mesh(ctx)?);
            }
            if let Some(ov) = kw.get("other") {
                self.mark_consumed_val(ov);
                if matches!(ov, Val::List(_)) {
                    others.extend(ov.as_mesh_list(ctx)?);
                } else {
                    others.push(ov.as_mesh(ctx)?);
                }
            }
        }
        if first.is_some() && others.is_empty() {
            return err_missing(ctx, "mesh or list to join");
        }
        let mut all = Vec::with_capacity(usize::from(first.is_some()) + others.len());
        if let Some(base) = first {
            all.push(base);
        }
        if let Some(at_v) = kw.get("at") {
            let pts = at_v.as_vec3_list(ctx)?;
            if pts.len() > MAX_BATCH_POINTS {
                return err_fmt(ctx, format_args!("at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
            }
            for p in pts {
                for bm in &others {
                    let mut inst = bm.clone();
                    if p.len_sq() > 1e-12 {
                        inst.translate(p);
                    }
                    all.push(inst);
                }
            }
        } else {
            all.extend(others);
        }
        map_err_ctx(PolyMesh::join_meshes(&all), ctx)
    }

    #[inline(never)]
    fn apply_pipe_op(
        &mut self,
        mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<PolyMesh, String> {
        let intents = mesh.intents.clone();
        let allow_overlap = mesh.allow_overlap;
        let inverted_shell = mesh.inverted_shell;
        let mut out = self.apply_pipe_op_inner(mesh, op_name, pos, kw, sp)?;
        ensure_finite_verts(&out.verts, &Ctx::pipe(sp, op_name))?;
        if op_name != "remesh" {
            out.allow_overlap |= allow_overlap;
            out.inverted_shell |= inverted_shell;
        }
        for s in &intents {
            out.add_intent(s);
        }
        Ok(out)
    }

    #[cold]
    #[inline(never)]
    fn apply_pipe_op_inner(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
    ) -> Result<PolyMesh, String> {
        let ctx = &Ctx::pipe(sp, op_name);
        let ac = &Args { pos: &pos, kw: &kw, ctx };
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, ctx)?;
        }
        let op_id = self.scene.next_op();
        match op_name {
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" => {
                ac.max_pos(1)?;
                let kind = match op_name {
                    "add" | "union" => BoolOp::Union,
                    "intersect" => BoolOp::Intersect,
                    _ => BoolOp::Difference,
                };
                let operand = ac.req(0, &["other"], "operand")?;
                self.mark_consumed_val(operand);
                let b_tag = if kind == BoolOp::Difference {
                    match kw.get("tag") {
                        Some(v) => Some(require_non_empty(v.as_str(ctx)?, "tag", ctx)?),
                        None => None,
                    }
                } else {
                    None
                };
                if matches!(operand, Val::List(_)) {
                    if kw.contains_key("at") {
                        return err_msg(ctx, "solid list operand cannot be combined with at=");
                    }
                    let tools = operand.as_mesh_list(ctx)?;
                    mesh = if kind == BoolOp::Intersect {
                        for t in &tools {
                            mesh = map_err_ctx(mmcad_core::boolean::boolean_op(&mesh, t, kind, b_tag, op_id), ctx)?;
                        }
                        mesh
                    } else {
                        map_err_ctx(mmcad_core::boolean::boolean_batch(&mesh, &tools, kind, b_tag, op_id), ctx)?
                    };
                    if kind == BoolOp::Union {
                        for t in &tools {
                            for s in &t.intents {
                                mesh.add_intent(s);
                            }
                        }
                    }
                    return Ok(mesh);
                }
                let other_mesh = operand.as_mesh(ctx)?;
                let union_intents = if kind == BoolOp::Union {
                    other_mesh.intents.clone()
                } else {
                    Vec::new()
                };
                let placements = if let Some(at) = kw.get("at") {
                    let pts = at.as_vec3_list(ctx)?;
                    if pts.len() > MAX_BATCH_POINTS {
                        return err_fmt(ctx, format_args!("at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                    }
                    pts
                } else {
                    vec![Vec3::ZERO]
                };
                if placements.len() > 1 {
                    let tools: Vec<PolyMesh> = placements
                        .into_iter()
                        .map(|p| {
                            let mut inst = other_mesh.clone();
                            if p.len_sq() > 1e-12 {
                                inst.translate(p);
                            }
                            inst
                        })
                        .collect();
                    mesh = map_err_ctx(mmcad_core::boolean::boolean_batch(&mesh, &tools, kind, b_tag, op_id), ctx)?;
                } else if let Some(&p) = placements.first() {
                    let mut inst = other_mesh;
                    if p.len_sq() > 1e-12 {
                        inst.translate(p);
                    }
                    mesh = map_err_ctx(mmcad_core::boolean::boolean_op(&mesh, &inst, kind, b_tag, op_id), ctx)?;
                }
                for s in &union_intents {
                    mesh.add_intent(s);
                }
                Ok(mesh)
            }
            "bevel" => {
                ac.max_pos(3)?;
                let sel_s = ac.req_str(0, &["edges"], "edges selector")?;
                let sel = map_err_ctx(EdgeSelector::parse_simple(require_non_empty(sel_s, "edges", ctx)?), ctx)?;
                let w = ac.req_num(1, &["w", "width", "r", "radius"], "width")?;
                let segs_v = ac.opt_num(2, &["segs", "segments"])?.unwrap_or(1.0);
                let segs = parse_count_ctx(segs_v, "segs", 1, ctx)?;
                warn_if_clamped(self.scene, "bevel", "segs", segs, 1, 8);
                let angle_deg = ac.kw_num(&["angle", "slope"])?;
                map_err_ctx(mmcad_core::ops::bevel_edges_with_angle(&mesh, &sel, w, segs, angle_deg, op_id), ctx)
            }
            "shell" => {
                ac.max_pos(2)?;
                let t = ac.req_num(0, &["t", "thickness", "wall"], "thickness")?;
                let open_top = ac.opt_bool(1, &["open_top"])?.unwrap_or(true);
                map_err_ctx(mmcad_core::ops::shell_solid(&mesh, t, open_top, op_id), ctx)
            }
            "extrude" => {
                ac.max_pos(2)?;
                let sel_s = ac.req_str(0, &["faces"], "faces selector")?;
                let sel = map_err_ctx(FaceSelector::parse_simple(require_non_empty(sel_s, "faces", ctx)?), ctx)?;
                let dist = ac.req_num(1, &["dist", "d"], "dist")?;
                map_err_ctx(mmcad_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id), ctx)
            }
            "inset" => {
                ac.max_pos(3)?;
                let sel_s = ac.req_str(0, &["faces"], "faces selector")?;
                let sel = map_err_ctx(FaceSelector::parse_simple(require_non_empty(sel_s, "faces", ctx)?), ctx)?;
                let amt = ac.req_num(1, &["amt", "amount"], "amount")?;
                let depth = ac.opt_num(2, &["depth"])?.unwrap_or(0.0);
                map_err_ctx(mmcad_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id), ctx)
            }
            "subsurf" | "subdiv" => {
                ac.max_pos(2)?;
                let lv_v = ac.pick(0, &["levels", "level", "n"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let lv = parse_count_ctx(lv_v, "levels", 0, ctx)?;
                warn_if_clamped(self.scene, "subsurf", "levels", lv, 0, 4);
                let crease_deg = if let Some(cv) = ac.pick(1, &["crease"])? {
                    match cv {
                        Val::Bool(true) => Some(55.0),
                        Val::Bool(false) => None,
                        Val::Num(deg) if *deg > 0.0 => Some(*deg),
                        _ => None,
                    }
                } else {
                    None
                };
                Ok(mmcad_core::ops::subsurf_catmull_clark_creased(&mesh, lv, crease_deg, op_id))
            }
            "move" | "translate" => {
                ac.max_pos(3)?;
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" | "rot_local" => {
                let rv = parse_rot_euler_deg(&pos, &kw, ctx)?;
                let piv = resolve_rot_pivot(&mesh, kw.get("pivot"), op_name == "rot_local", ctx)?;
                mesh.rotate_around_deg(rv.x, rv.y, rv.z, piv);
                Ok(mesh)
            }
            "scale" => {
                ac.max_pos(3)?;
                let sx = req_opt(pos.first(), ctx, "scale")?.as_num(ctx)?;
                let sy = pos.get(1).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(sx);
                let sz = pos.get(2).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(sy);
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite()
                    || sx.abs() <= 1e-9 || sy.abs() <= 1e-9 || sz.abs() <= 1e-9
                {
                    return err_fmt(ctx, format_args!("scale requires non-zero finite axes (sx={sx}, sy={sy}, sz={sz})"));
                }
                mesh.scale(Vec3::new(sx, sy, sz));
                Ok(mesh)
            }
            "align_z0" => {
                ac.max_pos(1)?;
                let z = pos.first().map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                ac.max_pos(3)?;
                let ax_val = ac.req(0, &["axis"], "axis")?;
                let ax = parse_axis_xyz(ax_val, ctx)?;
                let mode = match ac.pick(1, &["mode"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "mode", ctx)?,
                    None => "min",
                };
                let val = ac.opt_num(2, &["val", "to"])?.unwrap_or(0.0);
                map_err_ctx(mmcad_core::spatial::align_mesh(&mut mesh, ax, mode, val), ctx)?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                ac.max_pos(2)?;
                let base = ac.req(0, &["base"], "base part")?.as_mesh(ctx)?;
                let gap = ac.opt_num(1, &["gap"])?.unwrap_or(0.0);
                mmcad_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "mat" | "material" => {
                ac.max_pos(4)?;
                let mname = match ac.pick(0, &["name"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "material name", ctx)?.to_string(),
                    None => "mat".to_string(),
                };
                let (col_v, col_a) = if let Some(cv) = ac.pick(1, &["color"])? {
                    match cv {
                        Val::List(v) if v.len() == 4 => {
                            let c = Vec3::new(v[0].as_num(ctx)?, v[1].as_num(ctx)?, v[2].as_num(ctx)?);
                            check_rgb_unit_range(self.scene, c, op_name)?;
                            (c, v[3].as_num(ctx)?)
                        }
                        _ => {
                            let c = cv.as_vec3(ctx)?;
                            check_rgb_unit_range(self.scene, c, op_name)?;
                            (c, 1.0)
                        }
                    }
                } else {
                    (Vec3::new(0.78, 0.80, 0.84), 1.0)
                };
                let alpha = ac.kw(&["alpha", "a"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(col_a) as f32;
                let metallic = ac.pick(2, &["metallic", "m"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.1) as f32;
                let roughness = ac.pick(3, &["roughness", "r"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.5) as f32;
                let sel_faces: Option<Vec<usize>> = match ac.kw(&["faces", "tag"])? {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                        Some(sel.select(&mesh))
                    }
                };
                let mat = mmcad_core::Material {
                    name: mname,
                    color: [
                        (col_v.x as f32).clamp(0.0, 1.0),
                        (col_v.y as f32).clamp(0.0, 1.0),
                        (col_v.z as f32).clamp(0.0, 1.0),
                        alpha.clamp(0.0, 1.0),
                    ],
                    metallic: metallic.clamp(0.0, 1.0),
                    roughness: roughness.clamp(0.0, 1.0),
                    shader: None,
                    extras: Vec::new(),
                };
                if let Some(sel) = sel_faces {
                    if mesh.materials.is_empty() {
                        mesh.materials.push(mmcad_core::Material::default());
                    }
                    let id = mesh.add_material(mat);
                    for fi in sel {
                        if let Some(f) = mesh.faces.get_mut(fi) {
                            f.mat_id = id;
                        }
                    }
                } else {
                    mesh.assign_material(mat, None);
                }
                Ok(mesh)
            }
            "color" => {
                ac.max_pos(3)?;
                let col_v = if pos.len() == 1 {
                    pos[0].as_vec3(ctx)?
                } else {
                    Vec3::new(
                        req_opt(pos.first(), ctx, "r")?.as_num(ctx)?,
                        req_opt(pos.get(1), ctx, "g")?.as_num(ctx)?,
                        req_opt(pos.get(2), ctx, "b")?.as_num(ctx)?,
                    )
                };
                check_rgb_unit_range(self.scene, col_v, op_name)?;
                let r = (col_v.x as f32).clamp(0.0, 1.0);
                let g = (col_v.y as f32).clamp(0.0, 1.0);
                let b = (col_v.z as f32).clamp(0.0, 1.0);
                let mat = mmcad_core::Material {
                    name: format!("rgb_{:.2}_{:.2}_{:.2}", r, g, b),
                    color: [r, g, b, 1.0],
                    metallic: 0.1,
                    roughness: 0.5,
                    shader: None,
                    extras: Vec::new(),
                };
                mesh.assign_material(mat, None);
                Ok(mesh)
            }
            "vcolor" => {
                ac.max_pos(4)?;
                let rgba: [f32; 4] = if let Some(cv) = ac.kw(&["rgba", "color"])? {
                    if !pos.is_empty() || kw.contains_key("r") || kw.contains_key("g") || kw.contains_key("b") {
                        return err_msg(ctx, "cannot combine color=/rgba= with positional or r=/g=/b= arguments");
                    }
                    match cv {
                        Val::List(v) if v.len() == 4 => {
                            if kw.contains_key("a") || kw.contains_key("alpha") {
                                return err_msg(ctx, "cannot combine 4-tuple color=/rgba= with a=/alpha=");
                            }
                            [v[0].as_num(ctx)? as f32, v[1].as_num(ctx)? as f32, v[2].as_num(ctx)? as f32, v[3].as_num(ctx)? as f32]
                        }
                        Val::List(v) if v.len() == 3 => [
                            v[0].as_num(ctx)? as f32,
                            v[1].as_num(ctx)? as f32,
                            v[2].as_num(ctx)? as f32,
                            ac.kw(&["a", "alpha"])?.map(|x| x.as_num(ctx)).transpose()?.unwrap_or(1.0) as f32,
                        ],
                        _ => return err_msg(ctx, "color/rgba expects (r, g, b) or (r, g, b, a)"),
                    }
                } else if pos.len() == 1 && matches!(pos[0], Val::List(_) | Val::Frame(_)) {
                    if kw.contains_key("r") || kw.contains_key("g") || kw.contains_key("b") {
                        return err_msg(ctx, "cannot combine tuple color argument with r=/g=/b=");
                    }
                    match &pos[0] {
                        Val::List(v) if v.len() == 4 => {
                            if kw.contains_key("a") || kw.contains_key("alpha") {
                                return err_msg(ctx, "duplicate argument 'alpha'");
                            }
                            [v[0].as_num(ctx)? as f32, v[1].as_num(ctx)? as f32, v[2].as_num(ctx)? as f32, v[3].as_num(ctx)? as f32]
                        }
                        _ => {
                            let c = pos[0].as_vec3(ctx)?;
                            [
                                c.x as f32, c.y as f32, c.z as f32,
                                ac.kw(&["a", "alpha"])?.map(|x| x.as_num(ctx)).transpose()?.unwrap_or(1.0) as f32,
                            ]
                        }
                    }
                } else {
                    let r = ac.req_num(0, &["r"], "r")?;
                    let g = ac.req_num(1, &["g"], "g")?;
                    let b = ac.req_num(2, &["b"], "b")?;
                    let a = ac.opt_num(3, &["a", "alpha"])?.unwrap_or(1.0);
                    [r as f32, g as f32, b as f32, a as f32]
                };
                if rgba.iter().any(|c| !c.is_finite()) {
                    return err_msg(ctx, "COLOR_0 components must be finite");
                }
                let sel_faces: Option<Vec<usize>> = if let Some(fv) = ac.kw(&["faces", "tag"])? {
                    let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                    Some(sel.select(&mesh))
                } else {
                    None
                };
                mesh.assign_vertex_color(rgba, sel_faces.as_deref());
                Ok(mesh)
            }
            "vattr" => {
                ac.max_pos(2)?;
                let attr_name = require_non_empty(
                    ac.req(0, &["name", "attr"], "custom attribute name (e.g. '_MASK')")?.as_str(ctx)?,
                    "attr name",
                    ctx,
                )?;
                let val_v = ac.req(1, &["val", "value"], "attribute value tuple")?;
                let (mut kind, val) = match val_v {
                    Val::List(v) if v.len() == 3 => (
                        mmcad_core::CustomAttrKind::Vec3,
                        [v[0].as_num(ctx)? as f32, v[1].as_num(ctx)? as f32, v[2].as_num(ctx)? as f32, 0.0],
                    ),
                    Val::List(v) if v.len() == 4 => (
                        mmcad_core::CustomAttrKind::Vec4,
                        [v[0].as_num(ctx)? as f32, v[1].as_num(ctx)? as f32, v[2].as_num(ctx)? as f32, v[3].as_num(ctx)? as f32],
                    ),
                    _ => return err_msg(ctx, "val must be a 3-tuple or 4-tuple"),
                };
                if let Some(kv) = kw.get("kind") {
                    match kv.as_str(ctx)?.to_ascii_lowercase().as_str() {
                        "normal" | "normal3" => kind = mmcad_core::CustomAttrKind::Normal3,
                        "vec3" => kind = mmcad_core::CustomAttrKind::Vec3,
                        "vec4" => kind = mmcad_core::CustomAttrKind::Vec4,
                        other => return err_fmt(ctx, format_args!("unknown kind '{other}' (expected vec3|vec4|normal)")),
                    }
                }
                if val.iter().any(|x| !x.is_finite()) {
                    return err_msg(ctx, "attribute components must be finite");
                }
                let sel_faces: Option<Vec<usize>> = if let Some(fv) = ac.kw(&["faces", "tag"])? {
                    let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                    Some(sel.select(&mesh))
                } else {
                    None
                };
                map_err_ctx(mesh.assign_custom_attr(attr_name, kind, val, sel_faces.as_deref()), ctx)?;
                Ok(mesh)
            }
            "smooth_normals" => {
                ac.max_pos(1)?;
                let attr_name = match ac.pick(0, &["attr", "name"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "attr name", ctx)?,
                    None => "_OUTLINE_NORMAL",
                };
                map_err_ctx(mesh.compute_smooth_normals_attr(attr_name), ctx)?;
                Ok(mesh)
            }
            "volume_normals" => {
                ac.max_pos(3)?;
                let center = ac.pick(0, &["center", "at"])?.map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let radius = match ac.pick(1, &["radius", "r"])? {
                    None => Vec3::splat(1.0),
                    Some(Val::Num(r)) => Vec3::splat(*r),
                    Some(v) => v.as_vec3(ctx)?,
                };
                let attr_name = match ac.pick(2, &["attr", "name"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "attr name", ctx)?,
                    None => "_VOLUME_NORMAL",
                };
                map_err_ctx(mesh.compute_volume_normals_attr(center, radius, attr_name), ctx)?;
                Ok(mesh)
            }
            "mirror" => {
                ac.max_pos(2)?;
                let ax_val = ac.req(0, &["axis"], "axis")?;
                let ax = parse_axis_xyz(ax_val, ctx)?;
                let u = ac.opt_bool(1, &["union"])?.unwrap_or(true);
                map_err_ctx(mmcad_core::ops::mirror_mesh(&mesh, ax, u, op_id), ctx)
            }
            "pattern_linear" | "array" => {
                ac.max_pos(3)?;
                let cnt_v = ac.req_num(0, &["count", "n"], "count")?;
                let cnt = parse_count_ctx(cnt_v, "count", 1, ctx)?;
                let step = ac.req(1, &["step"], "step (dx,dy,dz)")?.as_vec3(ctx)?;
                let u = ac.opt_bool(2, &["union"])?.unwrap_or(true);
                map_err_ctx(mmcad_core::ops::array_linear(&mesh, cnt, step, u, op_id), ctx)
            }
            "pattern_radial" | "radial" => {
                let cnt_v = ac.req_num(0, &["count", "n"], "count")?;
                let cnt = parse_count_ctx(cnt_v, "count", 1, ctx)?;
                let (radius, u) = if matches!(pos.get(1), Some(Val::Bool(_))) {
                    ac.max_pos(2)?;
                    let r = ac.opt_num(usize::MAX, &["r", "radius"])?.unwrap_or(0.0);
                    let u = ac.opt_bool(1, &["union"])?.unwrap_or(true);
                    (r, u)
                } else {
                    ac.max_pos(3)?;
                    let r = ac.opt_num(1, &["r", "radius"])?.unwrap_or(0.0);
                    let u = ac.opt_bool(2, &["union"])?.unwrap_or(true);
                    (r, u)
                };
                let axis = match kw.get("axis") {
                    Some(v) => parse_axis_xyz(v, ctx)?,
                    None => 'z',
                };
                map_err_ctx(mmcad_core::ops::array_radial_ex(&mesh, cnt, radius, axis, u, op_id), ctx)
            }
            "decimate" | "lod" => {
                ac.max_pos(1)?;
                let ratio = ac.opt_num(0, &["ratio"])?.unwrap_or(0.5);
                let target_faces = match ac.kw(&["faces", "target_faces"])? {
                    None | Some(Val::None) => None,
                    Some(v) => Some(v.as_num(ctx).and_then(|x| parse_count_ctx(x, "faces", 4, ctx))?),
                };
                let strict = ac.get_bool("strict")?.unwrap_or(true);
                let preserve_creases = ac.get_bool("preserve_creases")?.unwrap_or(true);
                let preserve_uv = ac.get_bool("preserve_uv")?.unwrap_or(true);
                let opts = mmcad_core::ops::DecimateOptions { strict, preserve_creases, preserve_uv };
                let (out, warn) = map_err_ctx(
                    mmcad_core::ops::decimate_mesh_with_opts(&mesh, ratio, target_faces, opts, op_id),
                    ctx,
                )?;
                if let Some(w) = warn {
                    self.scene.push_warning(format!("{ctx}: {w}"));
                }
                Ok(out)
            }
            "smooth" | "crease" => {
                ac.max_pos(2)?;
                let angle = ac.opt_num(0, &["angle"])?.unwrap_or(35.0);
                let weighted = ac.opt_bool(1, &["weighted"])?.unwrap_or(true);
                mesh.set_crease_angle(Some(angle.clamp(0.0, 180.0)), weighted);
                Ok(mesh)
            }
            "flat" => {
                ac.max_pos(0)?;
                mesh.set_flat_normals();
                Ok(mesh)
            }
            "solidify" => {
                ac.max_pos(3)?;
                let t = ac.req_num(0, &["t", "thickness"], "thickness")?;
                let offset = ac.opt_num(1, &["offset"])?.unwrap_or(-1.0);
                let open_top = ac.opt_bool(2, &["open_top"])?.unwrap_or(false);
                map_err_ctx(mmcad_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id), ctx)
            }
            "deform" => {
                let mode = require_non_empty(
                    ac.req(0, &["mode"], "deform mode (bend|twist|taper|curve|lattice|pull|push|inflate|pinch|flatten)")?.as_str(ctx)?,
                    "mode",
                    ctx,
                )?;
                let mode_low = mode.to_lowercase();
                if let Some(local_mode) = mmcad_core::deform::LocalDeformMode::parse(&mode_low) {
                    ac.max_pos(4)?;
                    let at = ac.pick(1, &["at", "center"])?
                        .map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or_else(|| mesh.aabb().center());
                    let radius = ac.pick(2, &["r", "radius"])?
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.2);
                    let dir = kw.get("dir").map(|v| v.as_vec3(ctx)).transpose()?;
                    let strength = ac.pick(3, &["strength", "factor", "amount"])?
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.05);
                    let falloff = match kw.get("falloff") {
                        None => mmcad_core::deform::FalloffKind::Smooth,
                        Some(v) => map_err_ctx(
                            mmcad_core::deform::FalloffKind::parse(require_non_empty(v.as_str(ctx)?, "falloff", ctx)?),
                            ctx,
                        )?,
                    };
                    let mirror_x = ac.get_bool("mirror_x")?.unwrap_or(false);
                    let subdivs = parse_count_ctx(
                        ac.get_num("subdivs")?.unwrap_or(0.0),
                        "subdivs",
                        0,
                        ctx,
                    )?;
                    let lp = mmcad_core::deform::LocalDeformParams {
                        mode: local_mode, at, radius, dir, strength, falloff, mirror_x, subdivs,
                    };
                    return map_err_ctx(mmcad_core::deform::deform_local(&mesh, &lp, op_id), ctx);
                }
                match mode_low.as_str() {
                    "curve" => {
                        ac.max_pos(2)?;
                        let axis = match kw.get("axis") {
                            Some(v) => parse_axis_xyz(v, ctx)?,
                            None => 'z',
                        };
                        let path = ac.req(1, &["path"], "deform('curve') path=[(x,y,z),...]")?.as_vec3_list(ctx)?;
                        map_err_ctx(mmcad_core::deform::deform_curve(&mesh, &path, axis, op_id), ctx)
                    }
                    "lattice" => {
                        let has_kw_pts = kw.contains_key("points") || kw.contains_key("pts")
                            || kw.contains_key("deltas") || kw.contains_key("offsets")
                            || kw.contains_key("corners");
                        ac.max_pos(if has_kw_pts { 1 } else { 2 })?;
                        if let Some(av) = kw.get("axis") {
                            let _ = parse_axis_xyz(av, ctx)?;
                        }
                        let nx = kw.get("nx").map(|v| v.as_num(ctx).and_then(|x| parse_count_ctx(x, "nx", 2, ctx))).transpose()?.unwrap_or(2);
                        let ny = kw.get("ny").map(|v| v.as_num(ctx).and_then(|x| parse_count_ctx(x, "ny", 2, ctx))).transpose()?.unwrap_or(2);
                        let nz = kw.get("nz").map(|v| v.as_num(ctx).and_then(|x| parse_count_ctx(x, "nz", 2, ctx))).transpose()?.unwrap_or(2);
                        let adaptive = ac.get_bool("adaptive")?.unwrap_or(false);
                        let subdiv_mode = match kw.get("subdivs") {
                            Some(v) if !matches!(v, Val::None) => {
                                let n = parse_count_ctx(v.as_num(ctx)?, "subdivs", 0, ctx)?;
                                if n == 0 {
                                    mmcad_core::deform::LatticeSubdiv::None
                                } else {
                                    mmcad_core::deform::LatticeSubdiv::Fixed(n)
                                }
                            }
                            _ if adaptive => mmcad_core::deform::LatticeSubdiv::Adaptive,
                            _ => mmcad_core::deform::LatticeSubdiv::Auto,
                        };
                        if let Some(dv) = ac.kw(&["deltas", "offsets"])? {
                            let deltas = dv.as_vec3_list(ctx)?;
                            map_err_ctx(mmcad_core::deform::deform_lattice_grid_ex(&mesh, nx, ny, nz, &deltas, true, subdiv_mode, op_id), ctx)
                        } else if let Some(pv) = ac.kw(&["points", "pts"])? {
                            let pts = pv.as_vec3_list(ctx)?;
                            map_err_ctx(mmcad_core::deform::deform_lattice_grid_ex(&mesh, nx, ny, nz, &pts, false, subdiv_mode, op_id), ctx)
                        } else {
                            let pts = ac.req(1, &["corners"], "deform('lattice') corners/points/deltas")?.as_vec3_list(ctx)?;
                            map_err_ctx(mmcad_core::deform::deform_lattice_grid_ex(&mesh, nx, ny, nz, &pts, false, subdiv_mode, op_id), ctx)
                        }
                    }
                    _ => {
                        ac.max_pos(3)?;
                        let axis = match ac.pick(1, &["axis"])? {
                            Some(v) => parse_axis_xyz(v, ctx)?,
                            None => 'z',
                        };
                        let angle = if mode_low == "taper" {
                            ac.get_num("angle")?.unwrap_or(45.0)
                        } else {
                            ac.opt_num(2, &["angle"])?.unwrap_or(45.0)
                        };
                        let factor = if mode_low == "taper" {
                            ac.opt_num(2, &["factor"])?.unwrap_or(0.5)
                        } else {
                            ac.get_num("factor")?.unwrap_or(0.5)
                        };
                        let subdivs = parse_count_ctx(ac.get_num("subdivs")?.unwrap_or(0.0), "subdivs", 0, ctx)?;
                        map_err_ctx(mmcad_core::deform::deform_simple(&mesh, mode, axis, angle, factor, subdivs, op_id), ctx)
                    }
                }
            }
            "unwrap" | "uv" => {
                ac.max_pos(2)?;
                let angle = ac.opt_num(0, &["angle"])?.unwrap_or(45.0);
                let margin = ac.opt_num(1, &["margin"])?.unwrap_or(0.01) as f32;
                let stats = map_err_ctx(mmcad_core::uv::unwrap_lscm(&mut mesh, angle, margin), ctx)?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts, stats.utilization * 100.0, stats.mean_stretch, stats.inverted_tris
                ));
                Ok(mesh)
            }
            "project_uv" => {
                ac.max_pos(2)?;
                let mode_s = match ac.pick(0, &["mode"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "mode", ctx)?.to_ascii_lowercase(),
                    None => "box".to_string(),
                };
                let mode = match mode_s.as_str() {
                    "planar" => mmcad_core::uv::ProjectUvMode::Planar,
                    "cylindrical" | "cyl" => mmcad_core::uv::ProjectUvMode::Cylindrical,
                    "box" | "triplanar" => mmcad_core::uv::ProjectUvMode::Box,
                    other => return err_fmt(ctx, format_args!("mode must be planar|cylindrical|box (got '{other}')")),
                };
                let axis = match ac.pick(1, &["axis"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "axis", ctx)?,
                    None => "z",
                };
                let bounds: Option<([f64; 3], [f64; 3])> = match kw.get("bounds") {
                    None | Some(Val::None) => None,
                    Some(Val::List(v)) if v.len() == 2 => {
                        let lo = v[0].as_vec3(ctx)?;
                        let hi = v[1].as_vec3(ctx)?;
                        Some(([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]))
                    }
                    Some(Val::List(v)) if v.len() == 6 => Some((
                        [v[0].as_num(ctx)?, v[1].as_num(ctx)?, v[2].as_num(ctx)?],
                        [v[3].as_num(ctx)?, v[4].as_num(ctx)?, v[5].as_num(ctx)?],
                    )),
                    Some(_) => return err_msg(ctx, "bounds expects None, ((min_x,min_y,min_z),(max_x,max_y,max_z)), or 6-tuple"),
                };
                let uv_rect: [f32; 4] = match ac.kw(&["uv_rect", "rect"])? {
                    None | Some(Val::None) => [0.0, 0.0, 1.0, 1.0],
                    Some(Val::List(v)) if v.len() == 4 => [
                        v[0].as_num(ctx)? as f32, v[1].as_num(ctx)? as f32,
                        v[2].as_num(ctx)? as f32, v[3].as_num(ctx)? as f32,
                    ],
                    Some(_) => return err_msg(ctx, "uv_rect expects 4-tuple (u0, v0, u1, v1)"),
                };
                let channel = ac.kw(&["channel", "uv_channel"])?
                    .map(|v| v.as_num(ctx).and_then(|x| parse_count_ctx(x, "channel", 0, ctx)))
                    .transpose()?.unwrap_or(0);
                let sel_faces: Option<Vec<usize>> = match ac.kw(&["faces", "tag"])? {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                        Some(sel.select(&mesh))
                    }
                };
                map_err_ctx(mmcad_core::uv::project_uv(&mut mesh, mode, axis, bounds, uv_rect, channel, sel_faces.as_deref()), ctx)?;
                Ok(mesh)
            }
            "oct_normals" | "pack_oct_normals" => {
                ac.max_pos(2)?;
                let src: Option<&str> = match ac.pick(0, &["src", "source", "from", "attr"])? {
                    None | Some(Val::None) => None,
                    Some(v) => Some(require_non_empty(v.as_str(ctx)?, "src", ctx)?),
                };
                let range_s = match ac.pick(1, &["range"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "range", ctx)?.to_ascii_lowercase(),
                    None => "01".to_string(),
                };
                let range = match range_s.as_str() {
                    "01" | "0_1" | "unorm" | "zero_one" => mmcad_core::uv::OctNormalRange::ZeroOne,
                    "snorm" | "-11" | "signed" => mmcad_core::uv::OctNormalRange::Snorm,
                    other => return err_fmt(ctx, format_args!("range must be '01' or 'snorm' (got '{other}')")),
                };
                map_err_ctx(mmcad_core::uv::pack_oct_normals(&mut mesh, src, range), ctx)?;
                Ok(mesh)
            }
            "material_slot" | "slot" => {
                ac.max_pos(1)?;
                let slot_name = require_non_empty(
                    ac.req_str(0, &["name", "slot"], "material slot name")?,
                    "slot name",
                    ctx,
                )?;
                let sel_faces: Option<Vec<usize>> = match ac.kw(&["faces", "tag"])? {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                        Some(sel.select(&mesh))
                    }
                };
                map_err_ctx(mesh.assign_material_slot(slot_name, sel_faces.as_deref()), ctx)?;
                Ok(mesh)
            }
            "transfer_normals" => {
                ac.max_pos(2)?;
                let proxy = ac.req(0, &["proxy"], "proxy mesh")?.as_mesh(ctx)?;
                let blend = ac.opt_num(1, &["blend", "weight"])?.unwrap_or(1.0);
                let attr: Option<&str> = match ac.kw(&["attr", "name"])? {
                    None | Some(Val::None) => None,
                    Some(v) => Some(v.as_str(ctx)?),
                };
                let sel_faces: Option<Vec<usize>> = match ac.kw(&["faces", "tag"])? {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = map_err_ctx(FaceSelector::parse_simple(fv.as_str(ctx)?), ctx)?;
                        Some(sel.select(&mesh))
                    }
                };
                map_err_ctx(mesh.transfer_normals_from(&proxy, blend, attr, sel_faces.as_deref()), ctx)?;
                Ok(mesh)
            }
            "remesh" => {
                ac.max_pos(1)?;
                let vs = ac.opt_num(0, &["voxel_size", "size"])?.unwrap_or(0.0);
                map_err_ctx(mmcad_core::remesh::remesh_voxel(&mesh, vs, op_id), ctx)
            }
            "bisect" => {
                ac.max_pos(3)?;
                let n = ac.pick(0, &["normal"])?.map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::Z);
                let offset = ac.opt_num(1, &["offset"])?.unwrap_or(0.0);
                let clear_inner = ac.opt_bool(2, &["clear_inner"])?.unwrap_or(false);
                map_err_ctx(mmcad_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id), ctx)
            }
            "intent" => {
                ac.max_pos(1)?;
                let note = require_non_empty(
                    ac.req(0, &["note", "kind"], "intent string (e.g. 'press-fit')")?.as_str(ctx)?,
                    "intent note",
                    ctx,
                )?;
                let tag = if let Some(w) = ac.kw(&["with", "target"])? {
                    let ws = require_non_empty(w.as_str(ctx)?, "with", ctx)?.trim();
                    format!("{} (with {ws})", note.trim())
                } else {
                    note.trim().to_string()
                };
                mesh.add_intent(&tag);
                Ok(mesh)
            }
            "hull" | "subdivide" | "displace" | "merge" | "join" | "shade" | "paint" | "moss" | "bake" | "bake_texture" => {
                self.apply_nature_pipe_op(mesh, op_name, &pos, &kw, op_id, ctx)
            }
            _ => err_fmt(ctx, format_args!("unknown pipeline op '{op_name}'")),
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_nature_val_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        sp: Span,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        let ac = &Args { pos: &pos, kw: &kw, ctx };
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            ac.num(idx, keys, def)
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };
        match name {
            "noise" | "fbm" | "ridged" | "strata" | "waves" => {
                ac.max_pos(2)?;
                let kind = match name {
                    "ridged" => mmcad_core::nature::NoiseKind::Ridged,
                    "strata" => mmcad_core::nature::NoiseKind::Strata,
                    "waves" => mmcad_core::nature::NoiseKind::Waves,
                    _ => mmcad_core::nature::NoiseKind::Fbm,
                };
                let freq = ac.pick(0, &["freq", "scale"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.5);
                let octaves_v = ac.pick(1, &["octaves"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(4.0);
                let octaves = parse_count_ctx(octaves_v, "octaves", 1, ctx)?;
                let warp = ac.get_num("warp")?.unwrap_or(1.4);
                let lacunarity = ac.get_num("lacunarity")?.unwrap_or(2.05);
                let gain = ac.get_num("gain")?.unwrap_or(0.5);
                let seed_f = ac.get_num("seed")?.unwrap_or(1.0);
                if kw.contains_key("dir") && kw.contains_key("axis") {
                    return err_msg(ctx, "duplicate argument 'axis' (conflicts with 'dir')");
                }
                let dir = if let Some(dv) = kw.get("dir") {
                    dv.as_vec3(ctx)?
                } else if let Some(axv) = kw.get("axis") {
                    match parse_axis_xyz(axv, ctx)? {
                        'y' => Vec3::Y,
                        'z' => Vec3::Z,
                        _ => Vec3::X,
                    }
                } else {
                    Vec3::X
                };
                let mut field = mmcad_core::nature::NoiseField::new(
                    kind, freq, octaves, warp, dir, mmcad_core::nature::seed_u64(seed_f),
                );
                field.lacunarity = lacunarity;
                field.gain = gain;
                if let Some(at_v) = kw.get("at") {
                    let p = at_v.as_vec3(ctx)?;
                    return Ok(Val::Num(check_finite(field.eval(p), ctx)?));
                }
                Ok(Val::Field(Box::new(field)))
            }
            "vary" => {
                ac.max_pos(4)?;
                let base = get_num(0, "base", None)?;
                let spread = get_num(1, "spread", Some(0.1))?;
                let index = ac.pick(2, &["index", "i"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0).round() as i64;
                let seed = ac.pick(3, &["seed"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let res = mmcad_core::nature::vary(
                    base, spread, index, mmcad_core::nature::seed_u64(seed),
                );
                Ok(Val::Num(check_finite(res, ctx)?))
            }
            "phyllotaxis" => {
                ac.max_pos(4)?;
                let count_v = ac.req_num(0, &["count", "n"], "count")?;
                let count = parse_count_ctx(count_v, "count", 1, ctx)?;
                let radius = get_num_any(1, &["r", "radius"], Some(1.0))?;
                let height = get_num_any(2, &["h", "height"], Some(0.0))?;
                let z0 = ac.get_num("z0")?.unwrap_or(0.0);
                let angle = ac.get_num("angle")?
                    .unwrap_or(mmcad_core::nature::GOLDEN_ANGLE_DEG);
                let dome = ac.get_num("dome")?.unwrap_or(0.0);
                let seed = ac.pick(3, &["seed"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let frames = map_err_ctx(
                    mmcad_core::nature::phyllotaxis(
                        count, radius, height, z0, angle, dome, mmcad_core::nature::seed_u64(seed),
                    ),
                    ctx,
                )?;
                Ok(Val::Frames(frames))
            }
            "frame" => {
                ac.max_pos(3)?;
                let origin = ac.pick(0, &["origin", "at"])?
                    .map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let normal = ac.pick(1, &["normal"])?
                    .map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::Z);
                let yaw = ac.get_num("yaw")?.unwrap_or(0.0);
                let scale = ac.pick(2, &["scale"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let f = if let Some(tv) = kw.get("tangent") {
                    mmcad_core::nature::Frame::from_axes(origin, normal, tv.as_vec3(ctx)?, scale)
                } else {
                    mmcad_core::nature::Frame::from_origin_normal_yaw(
                        origin, normal, mmcad_core::det_math::to_radians(yaw), scale,
                    )
                };
                Ok(Val::Frame(Box::new(f)))
            }
            "frames" => {
                ac.max_pos(1)?;
                let src = ac.req(0, &["points", "pts", "items"], "points/frames")?;
                Ok(Val::Frames(src.as_frames(ctx)?))
            }
            "tips" => {
                ac.max_pos(1)?;
                let m = ac.req(0, &["mesh", "tree"], "branches mesh")?.as_mesh(ctx)?;
                Ok(Val::Frames(m.tip_frames))
            }
            "scatter" => {
                ac.max_pos(4)?;
                let m = ac.req(0, &["mesh", "target"], "target mesh")?.as_mesh(ctx)?;
                let cnt_v = ac.pick(1, &["count", "n"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(24.0);
                let cnt = parse_count_ctx(cnt_v, "count", 1, ctx)?;
                let min_dist = ac.pick(2, &["min_dist"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let seed = ac.pick(3, &["seed"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let frames = map_err_ctx(
                    mmcad_core::nature::scatter_mesh(&m, cnt, min_dist, mmcad_core::nature::seed_u64(seed)),
                    ctx,
                )?;
                Ok(Val::Frames(frames))
            }
            "filter" | "offset" | "jitter" => {
                let mut kw_rest = kw;
                let (base_val, rest_pos) = if kw_rest.contains_key("frames") || kw_rest.contains_key("target") {
                    if kw_rest.contains_key("frames") && kw_rest.contains_key("target") {
                        return err_msg(ctx, "duplicate argument 'target' (conflicts with 'frames')");
                    }
                    let v = kw_rest.remove("frames").or_else(|| kw_rest.remove("target")).unwrap();
                    (v, pos)
                } else if !pos.is_empty() {
                    let mut r = pos;
                    let first = r.remove(0);
                    (first, r)
                } else {
                    return err_missing(ctx, "target argument");
                };
                self.apply_pipe_val(base_val, name, rest_pos, kw_rest, sp)
            }
            "snap" => {
                if kw.contains_key("at") || kw.contains_key("pts") || kw.contains_key("points") {
                    ac.max_pos(1)?;
                    let pts_v = ac.req_kw(&["at", "pts", "points"], "points")?;
                    let target = ac.req(0, &["target"], "target mesh")?.as_mesh(ctx)?;
                    let frames = pts_v.as_frames(ctx)?;
                    let pts: Vec<Vec3> = frames.iter().map(|f| f.origin).collect();
                    let offset = ac.get_num("offset")?.unwrap_or(0.0);
                    return Ok(Val::Frames(mmcad_core::nature::snap_points_to_mesh(&target, &pts, offset)));
                }
                let mut kw_rest = kw;
                let (first, rest) = if let Some(p) = kw_rest.remove("prop") {
                    (p, pos)
                } else if !pos.is_empty() {
                    let mut r = pos;
                    let f = r.remove(0);
                    (f, r)
                } else {
                    return err_missing(ctx, "prop or points");
                };
                self.apply_pipe_val(first, "snap", rest, kw_rest, sp)
            }
            "place" => {
                let mut kw_rest = kw;
                let (prop_val, rest) = if let Some(pv) = kw_rest.remove("prop") {
                    (pv, pos)
                } else if !pos.is_empty() {
                    let mut r = pos;
                    let f = r.remove(0);
                    (f, r)
                } else {
                    return err_missing(ctx, "prop mesh");
                };
                let prop = prop_val.as_mesh(ctx)?;
                self.apply_pipe_val(Val::Mesh(Arc::new(prop)), "place", rest, kw_rest, sp)
            }
            "inst" => {
                let (proto_val, rest): (&Val, &[Val]) = if kw.contains_key("proto") || kw.contains_key("mesh") {
                    let pv = ac.req(0, &["proto", "mesh"], "prototype mesh")?;
                    if pos.len() > 1 {
                        return err_msg(ctx, "expected at most 1 positional argument(s) when proto=/mesh= is specified");
                    }
                    (pv, &[])
                } else {
                    let pv = req_opt(pos.first(), ctx, "prototype mesh")?;
                    (pv, &pos[1..])
                };
                let (proto_arc, base_tr, base_rot, base_sc, base_ex, base_sock) = match proto_val {
                    Val::Mesh(a) => (Arc::clone(a), Vec3::ZERO, Vec3::ZERO, Vec3::splat(1.0), Vec::new(), Vec::new()),
                    Val::Inst(iv) => (
                        Arc::clone(&iv.proto), iv.translation, iv.rotation_deg, iv.scale,
                        iv.node_extras.clone(), iv.extra_sockets.clone(),
                    ),
                    _ => return err_msg(ctx, "expected mesh prototype"),
                };
                self.eval_inst_val(proto_arc, base_tr, base_rot, base_sc, &base_ex, &base_sock, rest, &kw, ctx)
            }
            "join" => {
                let out = self.eval_join_meshes(None, &pos, &kw, ctx)?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            "merge" => {
                let union_all = ac.get_bool("union")?.unwrap_or(false);
                let mut meshes: Vec<PolyMesh> = Vec::new();
                if let Some(pv) = kw.get("parts") {
                    if !pos.is_empty() || kw.contains_key("other") {
                        return err_msg(ctx, "cannot combine parts= with positional meshes or other=");
                    }
                    self.mark_consumed_val(pv);
                    meshes.extend(pv.as_mesh_list(ctx)?);
                } else if pos.len() == 1 && matches!(pos[0], Val::List(_)) {
                    if kw.contains_key("other") {
                        return err_msg(ctx, "cannot combine mesh list operand with other=");
                    }
                    self.mark_consumed_val(&pos[0]);
                    meshes.extend(pos[0].as_mesh_list(ctx)?);
                } else {
                    for p in &pos {
                        self.mark_consumed_val(p);
                        meshes.push(p.as_mesh(ctx)?);
                    }
                    if let Some(ov) = kw.get("other") {
                        self.mark_consumed_val(ov);
                        if matches!(ov, Val::List(_)) {
                            meshes.extend(ov.as_mesh_list(ctx)?);
                        } else {
                            meshes.push(ov.as_mesh(ctx)?);
                        }
                    }
                }
                if meshes.is_empty() {
                    return err_msg(ctx, "merge requires at least 1 mesh");
                }
                let first = meshes.remove(0);
                if meshes.is_empty() {
                    return Ok(Val::Mesh(Arc::new(first)));
                }
                let op_id = self.scene.next_op();
                let out = if union_all {
                    let mut u = map_err_ctx(
                        mmcad_core::boolean::boolean_batch(&first, &meshes, BoolOp::Union, None, op_id),
                        ctx,
                    )?;
                    for s in &first.intents { u.add_intent(s); }
                    for m in &meshes { for s in &m.intents { u.add_intent(s); } }
                    u
                } else {
                    let mut combined = first;
                    for m in meshes {
                        combined.append_mesh(&m);
                    }
                    combined.add_intent("socket-organic");
                    combined
                };
                Ok(Val::Mesh(Arc::new(out)))
            }
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_nature_mesh_call(
        &self,
        name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let ac = &Args { pos, kw, ctx };
        match name {
            "hull" => {
                if kw.contains_key("mesh") || kw.contains_key("points") || kw.contains_key("pts") {
                    ac.max_pos(1)?;
                    let src = ac.req(0, &["mesh", "points", "pts"], "mesh or points")?;
                    if let Val::Mesh(m) = src {
                        map_err_ctx(mmcad_core::nature::convex_hull_points(&m.verts, op_id), ctx)
                    } else {
                        let pts = src.as_vec3_list(ctx)?;
                        map_err_ctx(mmcad_core::nature::convex_hull_points(&pts, op_id), ctx)
                    }
                } else if let Some(Val::Mesh(m)) = pos.first() {
                    ac.max_pos(1)?;
                    map_err_ctx(mmcad_core::nature::convex_hull_points(&m.verts, op_id), ctx)
                } else if pos.first().is_some_and(|v| matches!(v, Val::List(_))) {
                    ac.max_pos(1)?;
                    if let Val::List(items) = &pos[0] {
                        if items.first().is_some_and(|x| matches!(x, Val::Mesh(_))) {
                            let mut all_pts = Vec::new();
                            for it in items {
                                let m = it.as_mesh(ctx)?;
                                all_pts.extend_from_slice(&m.verts);
                            }
                            map_err_ctx(mmcad_core::nature::convex_hull_points(&all_pts, op_id), ctx)
                        } else {
                            let pts = pos[0].as_vec3_list(ctx)?;
                            map_err_ctx(mmcad_core::nature::convex_hull_points(&pts, op_id), ctx)
                        }
                    } else {
                        unreachable!()
                    }
                } else {
                    ac.max_pos(3)?;
                    let count_v = ac.kw(&["count", "n"])?
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(28.0);
                    let count = parse_count_ctx(count_v, "count", 8, ctx)?;
                    let r_kw = ac.kw(&["r", "radius"])?;
                    let r_vec_opt = match r_kw {
                        Some(v @ Val::List(_)) => Some(v.as_vec3(ctx)?),
                        _ => None,
                    };
                    let default_r = if r_vec_opt.is_some() {
                        1.0
                    } else {
                        r_kw.map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0)
                    };
                    let sz_opt = kw.get("size").map(|v| v.as_vec3(ctx)).transpose()?.or(r_vec_opt);
                    let rx = match ac.pick(0, &["rx"])? {
                        Some(v) => v.as_num(ctx)?,
                        None => sz_opt.map(|s| s.x).unwrap_or(default_r),
                    };
                    let ry = match ac.pick(1, &["ry"])? {
                        Some(v) => v.as_num(ctx)?,
                        None => sz_opt.map(|s| s.y).unwrap_or(rx * 0.85),
                    };
                    let rz = match ac.pick(2, &["rz"])? {
                        Some(v) => v.as_num(ctx)?,
                        None => sz_opt.map(|s| s.z).unwrap_or(rx * 0.9),
                    };
                    let jitter = ac.get_num("jitter")?.unwrap_or(0.28);
                    let flat_bottom = ac.get_bool("flat_bottom")?.unwrap_or(true);
                    let seed = ac.get_num("seed")?.unwrap_or(1.0);
                    map_err_ctx(
                        mmcad_core::nature::make_seeded_hull(
                            count, Vec3::new(rx, ry, rz), jitter, flat_bottom, mmcad_core::nature::seed_u64(seed), op_id,
                        ),
                        ctx,
                    )
                }
            }
            "branches" => {
                ac.max_pos(4)?;
                let mut bp = mmcad_core::nature::BranchParams::default();
                if let Some(v) = ac.pick(0, &["length", "len", "h"])? {
                    bp.length = v.as_num(ctx)?;
                }
                let has_d = kw.contains_key("d") || kw.contains_key("diameter");
                let has_r = kw.contains_key("r") || kw.contains_key("radius");
                if has_d && has_r {
                    return err_msg(ctx, "duplicate argument 'r' (conflicts with 'd'/'diameter')");
                }
                if has_r {
                    if pos.len() > 1 {
                        return err_msg(ctx, "duplicate argument 'r'");
                    }
                    let rv = ac.req_kw(&["r", "radius"], "radius")?;
                    bp.diameter = 2.0 * rv.as_num(ctx)?;
                } else if let Some(dv) = ac.pick(1, &["d", "diameter"])? {
                    bp.diameter = dv.as_num(ctx)?;
                }
                if let Some(lv) = ac.pick(2, &["levels"])? {
                    bp.levels = parse_count_ctx(lv.as_num(ctx)?, "levels", 1, ctx)?;
                }
                if let Some(cv) = ac.pick(3, &["children"])? {
                    bp.children = parse_count_ctx(cv.as_num(ctx)?, "children", 0, ctx)?;
                }
                if let Some(av) = kw.get("attach") {
                    if let Val::List(pair) = av {
                        if pair.len() == 2 {
                            bp.attach_min = pair[0].as_num(ctx)?;
                            bp.attach_max = pair[1].as_num(ctx)?;
                        } else {
                            return err_msg(ctx, "attach requires (min, max) 2-tuple");
                        }
                    } else {
                        return err_msg(ctx, "attach requires (min, max) 2-tuple");
                    }
                }
                if let Some(v) = kw.get("angle") { bp.angle_deg = v.as_num(ctx)?; }
                if let Some(v) = kw.get("azimuth") { bp.azimuth_deg = v.as_num(ctx)?; }
                if let Some(v) = kw.get("length_ratio") { bp.length_ratio = v.as_num(ctx)?; }
                if let Some(v) = kw.get("diameter_ratio") { bp.diameter_ratio = v.as_num(ctx)?; }
                if let Some(v) = kw.get("tip_ratio") { bp.tip_ratio = v.as_num(ctx)?; }
                if let Some(v) = ac.kw(&["min_d", "min_diameter"])? { bp.min_d = v.as_num(ctx)?; }
                if let Some(v) = kw.get("wander") { bp.wander = v.as_num(ctx)?; }
                if let Some(v) = kw.get("droop") { bp.droop = v.as_num(ctx)?; }
                if let Some(v) = kw.get("jitter") { bp.jitter = v.as_num(ctx)?; }
                // Allow matching facets=/segs=/segments= (documented in SKILL.md), reject conflicting values.
                let mut seg_choice: Option<(usize, &str)> = None;
                for &k in &["segs", "segments", "facets"] {
                    if let Some(v) = kw.get(k) {
                        let parsed = parse_count_ctx(v.as_num(ctx)?, "segs", 5, ctx)?;
                        if let Some((prev, prev_k)) = seg_choice {
                            if prev != parsed {
                                return err_fmt(ctx, format_args!("conflicting argument '{k}' ({parsed}) vs '{prev_k}' ({prev})"));
                            }
                        } else {
                            seg_choice = Some((parsed, k));
                        }
                    }
                }
                if let Some((parsed, _)) = seg_choice {
                    bp.radial_segs = parsed;
                }
                if let Some(v) = kw.get("crown_tip") { bp.crown_tip = v.as_bool(ctx)?; }
                if let Some(v) = kw.get("union") { bp.union_shells = v.as_bool(ctx)?; }
                if let Some(v) = kw.get("seed") { bp.seed = mmcad_core::nature::seed_u64(v.as_num(ctx)?); }
                map_err_ctx(mmcad_core::nature::make_branches(&bp, op_id), ctx)
            }
            "tufts" => {
                ac.max_pos(1)?;
                let shape = match ac.pick(0, &["shape", "kind", "mode"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "shape", ctx)?.to_ascii_lowercase(),
                    None => "cone".to_string(),
                };
                let seed = ac.get_num("seed")?.unwrap_or(1.0);
                let s_u64 = mmcad_core::nature::seed_u64(seed);
                match shape.as_str() {
                    "pad" | "cushion" | "cloud" | "canopy" => {
                        let lobes_v = ac.kw(&["lobes", "n", "count"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(5.0);
                        let lobes = parse_count_ctx(lobes_v, "lobes", 1, ctx)?;
                        let width = match ac.kw(&["width", "w", "r", "radius"])? {
                            Some(v) => {
                                let x = v.as_num(ctx)?;
                                if kw.contains_key("radius") { 2.0 * x } else { x }
                            }
                            None => 1.2,
                        };
                        let height = ac.kw(&["height", "h"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.45);
                        let amp = ac.get_num("amp")?.unwrap_or(0.11);
                        let detail_v = ac.kw(&["detail", "segs", "segments"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(2.0);
                        let detail = parse_count_ctx(detail_v, "detail", 1, ctx)?;
                        map_err_ctx(mmcad_core::nature::make_tufts_pad(lobes, width, height, amp, detail, s_u64, op_id), ctx)
                    }
                    "cone" | "grass" | "blades" => {
                        let blades_v = ac.kw(&["blades", "n", "count"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(7.0);
                        let blades = parse_count_ctx(blades_v, "blades", 1, ctx)?;
                        let height = ac.kw(&["height", "h"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.36);
                        let width = match ac.kw(&["width", "w", "r", "radius"])? {
                            Some(v) => {
                                let x = v.as_num(ctx)?;
                                if kw.contains_key("r") || kw.contains_key("radius") { 2.0 * x } else { x }
                            }
                            None => 0.085,
                        };
                        let spread = ac.get_num("spread")?.unwrap_or(0.07);
                        let lean = ac.kw(&["lean", "lean_deg"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(28.0);
                        let curl = ac.get_num("curl")?.unwrap_or(0.18);
                        let facets_v = ac.kw(&["facets", "segs", "segments"])?
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(4.0);
                        let facets = parse_count_ctx(facets_v, "facets", 3, ctx)?;
                        let tip_ratio = ac.get_num("tip_ratio")?.unwrap_or(0.0);
                        map_err_ctx(
                            mmcad_core::nature::make_tufts_cone_with_tip(
                                blades, height, width, spread, lean, curl, facets, tip_ratio, s_u64, op_id,
                            ),
                            ctx,
                        )
                    }
                    other => err_fmt(ctx, format_args!("unknown tufts shape '{other}' (use 'cone' or 'pad')")),
                }
            }
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn apply_nature_pipe_op(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let ac = &Args { pos, kw, ctx };
        match op_name {
            "hull" => {
                ac.max_pos(0)?;
                map_err_ctx(mmcad_core::nature::convex_hull_points(&mesh.verts, op_id), ctx)
            }
            "subdivide" => {
                ac.max_pos(1)?;
                let step = ac.req_num(0, &["step", "max_edge", "size"], "step")?;
                map_err_ctx(mmcad_core::nature::subdivide_max_edge(&mesh, step, op_id), ctx)
            }
            "displace" => {
                ac.max_pos(2)?;
                let mut field = if let Some(fv) = ac.pick(0, &["field"])? {
                    match fv {
                        Val::Field(f) => **f,
                        Val::Str(s) => {
                            let kind = map_err_ctx(mmcad_core::nature::NoiseKind::parse(s), ctx)?;
                            mmcad_core::nature::NoiseField::new(kind, 1.5, 4, 1.4, Vec3::X, 1)
                        }
                        _ => return err_msg(ctx, "displace field must be noise/fbm/ridged/strata/waves or mode string"),
                    }
                } else if let Some(ms) = kw.get("mode") {
                    let kind = map_err_ctx(mmcad_core::nature::NoiseKind::parse(ms.as_str(ctx)?), ctx)?;
                    mmcad_core::nature::NoiseField::new(kind, 1.5, 4, 1.4, Vec3::X, 1)
                } else {
                    mmcad_core::nature::NoiseField::default()
                };
                if let Some(v) = ac.kw(&["freq", "scale"])? {
                    field.freq = v.as_num(ctx)?.abs().max(1e-4);
                }
                if let Some(v) = kw.get("octaves") {
                    field.octaves = parse_count_ctx(v.as_num(ctx)?, "octaves", 1, ctx)?;
                }
                if let Some(v) = kw.get("warp") {
                    field.warp = v.as_num(ctx)?;
                }
                if let Some(v) = kw.get("seed") {
                    field.seed = mmcad_core::nature::seed_u64(v.as_num(ctx)?);
                }
                let amp = ac.pick(1, &["amp", "amplitude"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.1);
                let step_opt = ac.get_num("step")?;
                if kw.contains_key("dir") && kw.contains_key("axis") {
                    return err_msg(ctx, "duplicate argument 'axis' (conflicts with 'dir')");
                }
                let dir_opt = if let Some(dv) = kw.get("dir") {
                    Some(dv.as_vec3(ctx)?)
                } else if let Some(axv) = kw.get("axis") {
                    Some(match parse_axis_xyz(axv, ctx)? {
                        'x' => Vec3::X,
                        'y' => Vec3::Y,
                        _ => Vec3::Z,
                    })
                } else {
                    None
                };
                let mut pin_bottom = ac.get_bool("pin_bottom")?.unwrap_or(true);
                let fade_opt = if let Some(fv) = kw.get("fade") {
                    match fv {
                        Val::Bool(false) => {
                            if !kw.contains_key("pin_bottom") {
                                pin_bottom = false;
                            }
                            None
                        }
                        Val::Num(zmax) => {
                            let bb = mesh.aabb();
                            Some((bb.min.z, *zmax))
                        }
                        Val::List(pair) if pair.len() == 2 => Some((pair[0].as_num(ctx)?, pair[1].as_num(ctx)?)),
                        _ => return err_msg(ctx, "fade must be (z_min, z_max), z_max, or false"),
                    }
                } else {
                    None
                };
                map_err_ctx(
                    mmcad_core::nature::displace_mesh(&mesh, &field, amp, step_opt, dir_opt, fade_opt, pin_bottom, op_id),
                    ctx,
                )
            }
            "join" => self.eval_join_meshes(Some(mesh), pos, kw, ctx),
            "merge" => {
                let union_all = ac.get_bool("union")?.unwrap_or(false);
                let mut others = if let Some(pv) = kw.get("parts") {
                    if !pos.is_empty() || kw.contains_key("other") {
                        return err_msg(ctx, "cannot combine parts= with positional meshes or other=");
                    }
                    self.mark_consumed_val(pv);
                    pv.as_mesh_list(ctx)?
                } else {
                    let operand = ac.req(0, &["other"], "mesh or list to merge")?;
                    self.mark_consumed_val(operand);
                    if matches!(operand, Val::List(_)) {
                        if pos.len() > 1 {
                            return err_msg(ctx, "expected at most 1 positional argument(s) when merging a list");
                        }
                        operand.as_mesh_list(ctx)?
                    } else {
                        let mut v = vec![operand.as_mesh(ctx)?];
                        for extra in pos.iter().skip(1) {
                            self.mark_consumed_val(extra);
                            v.push(extra.as_mesh(ctx)?);
                        }
                        v
                    }
                };
                if union_all {
                    let mut u = map_err_ctx(
                        mmcad_core::boolean::boolean_batch(&mesh, &others, BoolOp::Union, None, op_id),
                        ctx,
                    )?;
                    for m in &others { for s in &m.intents { u.add_intent(s); } }
                    Ok(u)
                } else {
                    for m in others.drain(..) {
                        mesh.append_mesh(&m);
                    }
                    mesh.add_intent("socket-organic");
                    Ok(mesh)
                }
            }
            "shade" | "paint" => {
                ac.max_pos(3)?;
                let mode_s = match ac.pick(0, &["mode"])? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "mode", ctx)?,
                    None => "strata",
                };
                let mode = map_err_ctx(mmcad_core::bake::ShadeMode::parse(mode_s), ctx)?;
                let (def_base, def_acc, def_m, def_r) = match mode {
                    mmcad_core::bake::ShadeMode::Strata => (Vec3::new(0.34, 0.32, 0.29), Vec3::new(0.58, 0.54, 0.47), 0.0f32, 0.84f32),
                    mmcad_core::bake::ShadeMode::Bark => (Vec3::new(0.22, 0.14, 0.09), Vec3::new(0.42, 0.29, 0.18), 0.0, 0.84),
                    mmcad_core::bake::ShadeMode::Canopy => (Vec3::new(0.11, 0.28, 0.14), Vec3::new(0.28, 0.52, 0.22), 0.0, 0.84),
                    mmcad_core::bake::ShadeMode::Foliage => (Vec3::new(0.13, 0.33, 0.12), Vec3::new(0.32, 0.56, 0.19), 0.0, 0.84),
                    mmcad_core::bake::ShadeMode::Noise => (Vec3::new(0.42, 0.42, 0.42), Vec3::new(0.62, 0.62, 0.62), 0.0, 0.84),
                    mmcad_core::bake::ShadeMode::Steel => (Vec3::new(0.28, 0.31, 0.36), Vec3::new(0.55, 0.59, 0.66), 0.85, 0.22),
                    mmcad_core::bake::ShadeMode::Wood => (Vec3::new(0.30, 0.18, 0.10), Vec3::new(0.48, 0.31, 0.17), 0.0, 0.72),
                    mmcad_core::bake::ShadeMode::Bronze => (Vec3::new(0.68, 0.50, 0.24), Vec3::new(0.88, 0.71, 0.38), 0.84, 0.24),
                    mmcad_core::bake::ShadeMode::Stone => (Vec3::new(0.40, 0.39, 0.37), Vec3::new(0.58, 0.56, 0.53), 0.0, 0.82),
                };
                let c_base = if let Some(cv) = ac.pick(1, &["color"])? {
                    let c = cv.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, op_name)?;
                    c
                } else {
                    def_base
                };
                let c_acc = if let Some(av) = ac.pick(2, &["accent"])? {
                    let c = av.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, op_name)?;
                    c
                } else {
                    def_acc
                };
                let freq = ac.kw_num(&["freq", "scale"])?.unwrap_or(2.2);
                let warp = ac.get_num("warp")?.unwrap_or(1.3);
                let seed = ac.get_num("seed")?.unwrap_or(1.0);
                let tag_filter = ac.kw(&["faces", "tag"])?.map(|v| v.as_str(ctx)).transpose()?;
                let existing_mat = if tag_filter.is_none() && mesh.materials.len() == 1 {
                    Some(mesh.materials[0].clone())
                } else {
                    None
                };
                let metallic = if let Some(mv) = ac.kw(&["metallic", "m"])? {
                    mv.as_num(ctx)? as f32
                } else if let Some(ref em) = existing_mat {
                    if def_m > 0.0 && em.metallic <= 0.0 { def_m } else { em.metallic }
                } else {
                    def_m
                };
                let roughness = if let Some(rv) = ac.kw(&["roughness", "r"])? {
                    rv.as_num(ctx)? as f32
                } else if let Some(ref em) = existing_mat {
                    em.roughness
                } else {
                    def_r
                };
                let mname_owned;
                let mname = if let Some(nv) = kw.get("name") {
                    require_non_empty(nv.as_str(ctx)?, "name", ctx)?
                } else if let Some(ref em) = existing_mat {
                    mname_owned = em.name.clone();
                    mname_owned.as_str()
                } else {
                    mode_s
                };
                let mut sh = mmcad_core::bake::SpatialShader::new(
                    mode,
                    [(c_base.x as f32).clamp(0.0, 1.0), (c_base.y as f32).clamp(0.0, 1.0), (c_base.z as f32).clamp(0.0, 1.0)],
                    [(c_acc.x as f32).clamp(0.0, 1.0), (c_acc.y as f32).clamp(0.0, 1.0), (c_acc.z as f32).clamp(0.0, 1.0)],
                    freq, warp, mmcad_core::nature::seed_u64(seed),
                );
                if let Some(ev) = ac.kw(&["edge_accent", "ridge", "bevel_accent"])? {
                    sh.edge_accent = ev.as_num(ctx)?.clamp(0.0, 2.5);
                }
                if let Some(mv) = kw.get("moss") {
                    match mv {
                        Val::Bool(false) => sh.overlay_color = None,
                        Val::Bool(true) => sh.overlay_color = Some([0.22, 0.42, 0.16]),
                        _ => {
                            let mc = mv.as_vec3(ctx)?;
                            check_rgb_unit_range(self.scene, mc, op_name)?;
                            sh.overlay_color = Some([(mc.x as f32).clamp(0.0, 1.0), (mc.y as f32).clamp(0.0, 1.0), (mc.z as f32).clamp(0.0, 1.0)]);
                        }
                    }
                    if let Some(v) = kw.get("moss_nz") { sh.overlay_min_nz = v.as_num(ctx)?; }
                    if let Some(v) = kw.get("moss_blend") { sh.overlay_blend = v.as_num(ctx)?; }
                    if let Some(v) = kw.get("moss_noise") { sh.overlay_noise = v.as_num(ctx)?; }
                }
                mmcad_core::bake::apply_spatial_shader(&mut mesh, mname, sh, metallic, roughness, tag_filter);
                Ok(mesh)
            }
            "moss" => {
                ac.max_pos(2)?;
                let mc = if let Some(cv) = ac.pick(0, &["color"])? {
                    let c = cv.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, op_name)?;
                    c
                } else {
                    Vec3::new(0.22, 0.42, 0.16)
                };
                let min_nz = ac.pick(1, &["min_normal_z", "threshold"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.55);
                let blend = kw.get("blend").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.18);
                let noise = kw.get("noise").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.16);
                let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                mmcad_core::bake::apply_slope_overlay(
                    &mut mesh,
                    [(mc.x as f32).clamp(0.0, 1.0), (mc.y as f32).clamp(0.0, 1.0), (mc.z as f32).clamp(0.0, 1.0)],
                    min_nz, blend, noise, mmcad_core::nature::seed_u64(seed),
                );
                Ok(mesh)
            }
            "bake" | "bake_texture" => {
                ac.max_pos(1)?;
                let sz_v = ac.pick(0, &["size", "tex_size", "res"])?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(512.0);
                let tex_size = parse_count_ctx(sz_v, "size", 64, ctx)? as u32;
                let stats = map_err_ctx(mmcad_core::bake::bake_mesh_texture(&mut mesh, tex_size), ctx)?;
                self.scene.push_note(format!(
                    "bake: {}x{} charts={} tris={} png={}B inv={} ov={}",
                    stats.tex_size, stats.tex_size, stats.charts, stats.tris, stats.png_bytes,
                    stats.inverted_tris, stats.overlapping_charts
                ));
                Ok(mesh)
            }
            _ => unreachable!(),
        }
    }
}

fn parse_hole_query_args(
    pos_sel: Option<&Val>,
    kw: &HashMap<String, Val>,
    ctx: &Ctx<'_>,
) -> Result<(Option<String>, Option<Vec3>), String> {
    let mut sel_opt: Option<String> = None;
    let mut pt_opt: Option<Vec3> = None;
    let kw_sel = pick_arg(&[], kw, 0, &["selector", "hole", "tag"], ctx)?;
    if let Some(sv) = kw_sel {
        let s = sv.as_str(ctx)?;
        if !s.trim().is_empty() {
            sel_opt = Some(s.to_string());
        }
    }
    if let Some(av) = kw.get("at") {
        pt_opt = Some(match av {
            Val::List(v) if v.len() == 2 => Vec3::new(v[0].as_num(ctx)?, v[1].as_num(ctx)?, 0.0),
            _ => av.as_vec3(ctx)?,
        });
    }
    if let Some(pv) = pos_sel {
        match pv {
            Val::Str(s) => {
                if kw_sel.is_some() {
                    return err_msg(ctx, "duplicate argument 'selector'");
                }
                if !s.trim().is_empty() {
                    sel_opt = Some(s.to_string());
                }
            }
            Val::List(v) if v.len() == 2 => {
                if kw.contains_key("at") {
                    return err_msg(ctx, "duplicate argument 'at'");
                }
                pt_opt = Some(Vec3::new(v[0].as_num(ctx)?, v[1].as_num(ctx)?, 0.0));
            }
            Val::List(_) | Val::Frame(_) => {
                if kw.contains_key("at") {
                    return err_msg(ctx, "duplicate argument 'at'");
                }
                pt_opt = Some(pv.as_vec3(ctx)?);
            }
            _ => return err_msg(ctx, "selector must be a tag string or (x,y[,z]) point"),
        }
    }
    Ok((sel_opt, pt_opt))
}

fn eval_fillet2d_val(
    scene: &mut Scene,
    pts_v: &Val,
    r_opt: Option<&Val>,
    kw: &HashMap<String, Val>,
    ctx: &Ctx<'_>,
) -> Result<Val, String> {
    let default_r = r_opt.map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
    let closed = kw.get("closed").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(true);
    let segs_v = pick_arg(&[], kw, 0, &["segs", "segments"], ctx)?
        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(8.0);
    let segs = parse_count_ctx(segs_v, "segs", 1, ctx)?;
    warn_if_clamped(scene, "fillet2d", "segs", segs, 1, 64);

    let Val::List(items) = pts_v else {
        return err_msg(ctx, "expected list of (x, y) or (x, y, r) points");
    };
    let mut corners = Vec::with_capacity(items.len());
    for it in items {
        let Val::List(tup) = it else {
            return err_msg(ctx, "each point must be (x, y) or (x, y, r)");
        };
        match tup.len() {
            2 => corners.push((tup[0].as_num(ctx)?, tup[1].as_num(ctx)?, default_r)),
            3 => corners.push((tup[0].as_num(ctx)?, tup[1].as_num(ctx)?, tup[2].as_num(ctx)?)),
            _ => return err_msg(ctx, "each point must have 2 or 3 numbers"),
        }
    }
    let out = map_err_ctx(mmcad_core::curves::fillet_contour_2d(&corners, closed, segs), ctx)?;
    Ok(Val::List(
        out.into_iter().map(|(x, y)| Val::List(vec![Val::Num(x), Val::Num(y)])).collect(),
    ))
}

fn parse_pivot_vec3(pos: &[Val], kw: &HashMap<String, Val>, ctx: &Ctx<'_>) -> Result<Vec3, String> {
    if !pos.is_empty() && !kw.is_empty() {
        return err_msg(ctx, "cannot combine positional and keyword pivot arguments");
    }
    if let Some(av) = kw.get("at") {
        if kw.contains_key("x") || kw.contains_key("y") || kw.contains_key("z") {
            return err_msg(ctx, "cannot combine at= with x=/y=/z=");
        }
        return av.as_vec3(ctx);
    }
    if kw.contains_key("x") || kw.contains_key("y") || kw.contains_key("z") {
        let x = kw.get("x").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
        let y = kw.get("y").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
        let z = kw.get("z").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
        return Ok(Vec3::new(x, y, z));
    }
    if pos.len() == 1 {
        return pos[0].as_vec3(ctx);
    }
    if pos.len() == 3 {
        return Ok(Vec3::new(pos[0].as_num(ctx)?, pos[1].as_num(ctx)?, pos[2].as_num(ctx)?));
    }
    err_msg(ctx, "expected pivot(x, y, z) or pivot((x, y, z))")
}

fn parse_socket_anchor(
    pos: &[Val],
    kw: &HashMap<String, Val>,
    ctx: &Ctx<'_>,
) -> Result<(String, mmcad_core::mesh::SocketAnchor), String> {
    check_max_pos(pos, 3, ctx)?;
    let name = req_opt(pick_arg(pos, kw, 0, &["name"], ctx)?, ctx, "socket name")?
        .as_str(ctx)?
        .trim()
        .to_string();
    if name.is_empty() {
        return err_msg(ctx, "socket name must not be empty");
    }
    let position = pick_arg(pos, kw, 1, &["at", "pos"], ctx)?
        .map(|v| v.as_vec3(ctx))
        .transpose()?
        .unwrap_or(Vec3::ZERO);
    let rotation_deg = pick_arg(pos, kw, 2, &["rot", "rotate"], ctx)?
        .map(|v| v.as_vec3(ctx))
        .transpose()?
        .unwrap_or(Vec3::ZERO);
    if !position.is_finite() || !rotation_deg.is_finite() {
        return err_msg(ctx, "socket position/rotation must be finite");
    }
    Ok((
        name,
        mmcad_core::mesh::SocketAnchor { position, rotation_deg, extras: Vec::new() },
    ))
}

fn parse_rot_euler_deg(
    pos: &[Val],
    kw: &HashMap<String, Val>,
    ctx: &Ctx<'_>,
) -> Result<Vec3, String> {
    if pos.len() == 1 && matches!(pos[0], Val::List(_) | Val::Frame(_)) {
        for k in ["rx", "ry", "rz", "x", "y", "z"] {
            if kw.contains_key(k) {
                return err_msg(ctx, "cannot combine tuple rotation with rx=/ry=/rz=");
            }
        }
        return pos[0].as_vec3(ctx);
    }
    check_max_pos(pos, 3, ctx)?;
    let rx = pick_arg(pos, kw, 0, &["rx", "x"], ctx)?
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let ry = pick_arg(pos, kw, 1, &["ry", "y"], ctx)?
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let rz = pick_arg(pos, kw, 2, &["rz", "z"], ctx)?
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    Ok(Vec3::new(rx, ry, rz))
}

fn resolve_rot_pivot(
    mesh: &PolyMesh,
    pivot_kw: Option<&Val>,
    default_local: bool,
    ctx: &Ctx<'_>,
) -> Result<Vec3, String> {
    let bbox_center = || {
        let bb = mesh.aabb();
        if bb.is_valid() {
            bb.center()
        } else {
            Vec3::ZERO
        }
    };
    let local_piv = || mesh.pivot.unwrap_or_else(bbox_center);
    match pivot_kw {
        None => Ok(if default_local { local_piv() } else { Vec3::ZERO }),
        Some(Val::None) => Ok(Vec3::ZERO),
        Some(Val::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "center" | "mid" | "bbox" => Ok(bbox_center()),
            "centroid" => {
                if mesh.verts.is_empty() {
                    Ok(Vec3::ZERO)
                } else {
                    let sum = mesh.verts.iter().fold(Vec3::ZERO, |a, &b| a + b);
                    Ok(sum * (1.0 / mesh.verts.len() as f64))
                }
            }
            "pivot" | "local" => Ok(local_piv()),
            "origin" | "world" => Ok(Vec3::ZERO),
            other => err_fmt(
                ctx,
                format_args!(
                    "unknown pivot '{other}' (expected 'center', 'centroid', 'pivot', 'origin', or (px, py, pz))"
                ),
            ),
        },
        Some(v @ (Val::List(_) | Val::Frame(_))) => v.as_vec3(ctx),
        Some(_) => err_msg(ctx, "pivot expects 'center' or (px, py, pz)"),
    }
}

fn val_to_extra_val(v: &Val, ctx: &Ctx<'_>) -> Result<mmcad_core::mesh::ExtraVal, String> {
    match v {
        Val::None => Ok(mmcad_core::mesh::ExtraVal::Null),
        Val::Bool(b) => Ok(mmcad_core::mesh::ExtraVal::Bool(*b)),
        Val::Str(s) => Ok(mmcad_core::mesh::ExtraVal::Str(s.clone())),
        Val::Num(n) => {
            if !n.is_finite() || !(*n as f32).is_finite() {
                return err_fmt(ctx, format_args!("extras number {n} is non-finite in f32"));
            }
            Ok(mmcad_core::mesh::ExtraVal::Num(*n))
        }
        Val::List(items) => {
            let mut arr = Vec::with_capacity(items.len());
            for it in items {
                arr.push(val_to_extra_val(it, ctx)?);
            }
            Ok(mmcad_core::mesh::ExtraVal::Arr(arr))
        }
        _ => err_msg(ctx, "extras values must be bool, number, string, null, or list"),
    }
}

fn parse_extras_map(kw: &HashMap<String, Val>, ctx: &Ctx<'_>) -> Result<mmcad_core::mesh::ExtrasMap, String> {
    let mut keys: Vec<&String> = kw.keys().collect();
    keys.sort_unstable();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        out.push((k.clone(), val_to_extra_val(&kw[k], ctx)?));
    }
    Ok(out)
}

fn parse_dir_2d(v: Option<&Val>, ctx: &Ctx<'_>) -> Result<(f64, f64), String> {
    let Some(val) = v else {
        return Ok((1.0, 0.0));
    };
    match val {
        Val::List(items) if items.len() == 2 => Ok((items[0].as_num(ctx)?, items[1].as_num(ctx)?)),
        Val::List(items) if items.len() == 3 => Ok((items[0].as_num(ctx)?, items[1].as_num(ctx)?)),
        Val::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" | "right" => Ok((1.0, 0.0)),
            "-x" | "left" => Ok((-1.0, 0.0)),
            "y" | "+y" | "front" => Ok((0.0, 1.0)),
            "-y" | "back" => Ok((0.0, -1.0)),
            other => err_fmt(ctx, format_args!("unknown dir '{other}' (expected (dx, dy) or x|-x|y|-y)")),
        },
        _ => err_msg(ctx, "dir must be (dx, dy) tuple or direction keyword"),
    }
}

fn apply_optional_crease(
    mesh: &mut PolyMesh,
    v: Option<&Val>,
    default_angle: Option<f64>,
    ctx: &Ctx<'_>,
) -> Result<(), String> {
    match v {
        None => {
            if let Some(ang) = default_angle {
                mesh.set_crease_angle(Some(ang), true);
            }
        }
        Some(Val::Bool(false)) => {}
        Some(Val::Bool(true)) => {
            mesh.set_crease_angle(Some(default_angle.unwrap_or(35.0)), true);
        }
        Some(other) => {
            let ang = other.as_num(ctx)?.clamp(0.0, 180.0);
            mesh.set_crease_angle(Some(ang), true);
        }
    }
    Ok(())
}

#[inline]
fn check_rgb_unit_range(scene: &mut Scene, c: Vec3, op_name: &str) -> Result<(), String> {
    if c.is_finite()
        && c.x >= 0.0
        && c.y >= 0.0
        && c.z >= 0.0
        && c.x <= 1.0
        && c.y <= 1.0
        && c.z <= 1.0
    {
        return Ok(());
    }
    report_rgb_out_of_range(scene, c, op_name)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn report_rgb_out_of_range(scene: &mut Scene, c: Vec3, op_name: &str) -> Result<(), String> {
    scene.record_authoring_trap(
        "rgb_out_of_range",
        format!(
            "{op_name}: RGB ({:.2}, {:.2}, {:.2}) outside normalized 0.0..1.0 sRGB range (divide 0..255 by 255.0)",
            c.x, c.y, c.z
        ),
    )
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn split_variant_entries(spec: &str) -> Result<Vec<(&str, &str)>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("variant spec must not be empty (expected 'k=v;...')".into());
    }
    let bytes = trimmed.as_bytes();
    let mut entries = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut i = 0usize;
    while i <= bytes.len() {
        let is_end = i == bytes.len();
        if !is_end {
            let b = bytes[i];
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'(' | b'[' => depth += 1,
                b')' | b']' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(format!("invalid --variant '{spec}': unmatched closing delimiter"));
                    }
                }
                b';' if depth == 0 => {}
                _ => {
                    i += 1;
                    continue;
                }
            }
            if b != b';' {
                i += 1;
                continue;
            }
        }
        if quote.is_some() {
            return Err(format!("invalid --variant '{spec}': unterminated string literal"));
        }
        if depth != 0 {
            return Err(format!("invalid --variant '{spec}': unclosed delimiter"));
        }
        let seg = trimmed[start..i].trim();
        if seg.is_empty() {
            if !is_end {
                return Err(format!("invalid --variant '{spec}': empty assignment before ';'"));
            }
        } else {
            let Some((k, v)) = seg.split_once('=') else {
                return Err(format!(
                    "invalid --variant '{spec}': entry '{seg}' missing '=' (expected 'key=value')"
                ));
            };
            let key = k.trim();
            let val = v.trim();
            if key.is_empty() || val.is_empty() {
                return Err(format!(
                    "invalid --variant '{spec}': malformed entry '{seg}' (expected 'key=value')"
                ));
            }
            let valid_id = key.bytes().enumerate().all(|(idx, ch)| {
                if idx == 0 {
                    ch.is_ascii_alphabetic() || ch == b'_'
                } else {
                    ch.is_ascii_alphanumeric() || ch == b'_'
                }
            });
            if !valid_id || is_reserved_ident(key) {
                return Err(format!(
                    "invalid --variant '{spec}': invalid parameter name '{key}'"
                ));
            }
            entries.push((key, val));
        }
        start = i + 1;
        i += 1;
    }
    if entries.is_empty() {
        return Err(format!("invalid --variant '{spec}': no assignments found"));
    }
    Ok(entries)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn make_variant_slug(entries: &[(&str, &str)]) -> String {
    let mut parts = Vec::with_capacity(entries.len());
    for &(k, v) in entries {
        let mut s = String::with_capacity(k.len() + 1 + v.len());
        s.push_str(k);
        s.push('-');
        let mut last_us = false;
        for ch in v.chars() {
            if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' || ch == '_' {
                s.push(ch);
                last_us = ch == '_';
            } else if !last_us {
                s.push('_');
                last_us = true;
            }
        }
        while s.ends_with('_') {
            s.pop();
        }
        parts.push(s);
    }
    parts.join("_")
}

/// Parse an inline parametric `--variant 'k=v;...'` override specification into deterministic bindings.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn parse_variant_spec(spec: &str) -> Result<ParsedVariant, String> {
    if spec.len() > crate::MAX_SCRIPT_BYTES {
        return Err(format!(
            "variant spec exceeds maximum size ({} bytes)",
            crate::MAX_SCRIPT_BYTES
        ));
    }
    let entries = split_variant_entries(spec)?;
    let mut seen: Vec<&str> = Vec::with_capacity(entries.len());
    let mut tmp_scene = Scene::new();
    let mut globals = HashMap::new();
    let mut bindings = Vec::with_capacity(entries.len());
    for &(k, v_src) in &entries {
        if seen.contains(&k) {
            return Err(format!("invalid --variant '{spec}': duplicate parameter '{k}'"));
        }
        seen.push(k);
        let toks = tokenize(v_src).map_err(|e| format!("invalid --variant '{spec}': {e}"))?;
        let end = toks.len().saturating_sub(1);
        if end == 0 {
            return Err(format!("invalid --variant '{spec}': empty value for '{k}'"));
        }
        let mut p = Parser {
            toks,
            pos: 0,
            end,
            depth: 0,
            stmts: 0,
            eval_steps: 0,
            macro_depth: 0,
            macro_calls: 0,
            scene: &mut tmp_scene,
            globals: globals.clone(),
            local_frames: Vec::new(),
            macros: HashMap::new(),
            consumed_ptrs: Vec::new(),
            pending_overrides: Vec::new(),
            last_witness: None,
            last_cmp: None,
            in_bare_stmt_root: false,
            can_preserve_scene_here: false,
            #[cfg(feature = "mmcad-model")]
            staged_open_parts: Vec::new(),
        };
        let val = p
            .parse_expr()
            .map_err(|e| format!("invalid --variant '{spec}' ({k}={v_src}): {e}"))?;
        if p.pos != end {
            return Err(format!(
                "invalid --variant '{spec}' ({k}={v_src}): unexpected trailing token {:?}",
                p.toks[p.pos].0
            ));
        }
        globals.insert(k.to_string(), val.clone());
        bindings.push((k.to_string(), val));
    }
    Ok(ParsedVariant {
        raw: spec.trim().to_string(),
        slug: make_variant_slug(&entries),
        bindings,
    })
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn eval_pipe_inner(
    scene: &mut Scene,
    src: &str,
    variant: Option<&ParsedVariant>,
) -> Result<(), String> {
    let toks = tokenize(src)?;
    let end = toks.len().saturating_sub(1);
    let mut globals = HashMap::new();
    let mut pending_overrides = Vec::new();
    if let Some(v) = variant {
        globals.reserve(v.bindings.len());
        pending_overrides.reserve(v.bindings.len());
        for (k, val) in &v.bindings {
            globals.insert(k.clone(), val.clone());
            pending_overrides.push(k.clone());
        }
    }
    let mut p = Parser {
        toks,
        pos: 0,
        end,
        depth: 0,
        stmts: 0,
        eval_steps: 0,
        macro_depth: 0,
        macro_calls: 0,
        scene,
        globals,
        local_frames: Vec::new(),
        macros: HashMap::new(),
        consumed_ptrs: Vec::new(),
        pending_overrides,
        last_witness: None,
        last_cmp: None,
        in_bare_stmt_root: false,
        can_preserve_scene_here: false,
        #[cfg(feature = "mmcad-model")]
        staged_open_parts: Vec::new(),
    };
    p.run()
}

pub fn eval_pipe(scene: &mut Scene, src: &str) -> Result<(), String> {
    eval_pipe_inner(scene, src, None)
}

pub fn eval_pipe_with_variant(
    scene: &mut Scene,
    src: &str,
    variant: &ParsedVariant,
) -> Result<(), String> {
    eval_pipe_inner(scene, src, Some(variant))
}

#[cfg(feature = "mmcad-model")]
fn has_open_boundary_edges(mesh: &PolyMesh) -> bool {
    mmcad_core::invariants::MeshInvariants::compute(mesh).boundary_edges > 0
}

#[cfg(feature = "mmcad-model")]
fn assign_op_id(mesh: &mut PolyMesh, op_id: u32) {
    for f in &mut mesh.faces {
        f.op_id = op_id;
    }
}

#[cfg(feature = "mmcad-model")]
impl<'a> Parser<'a> {
    fn stage_open_part(&mut self, name: String, arc: Arc<PolyMesh>) {
        if let Some(slot) = self.staged_open_parts.iter_mut().find(|(k, _)| k == &name) {
            slot.1 = arc;
        } else {
            self.staged_open_parts.push((name, arc));
        }
    }

    fn flush_staged_open_parts(&mut self) -> Result<(), String> {
        let staged = std::mem::take(&mut self.staged_open_parts);
        for (name, arc) in staged {
            if self.consumed_ptrs.contains(&(Arc::as_ptr(&arc) as usize)) {
                continue;
            }
            let mesh = Arc::unwrap_or_clone(arc);
            self.scene
                .set_part(name, mesh)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn eval_station_row_call(
        &self,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        let ac = &Args { pos, kw, ctx };
        ac.max_pos(8)?;
        let s = ac.req_num(0, &["s"], "station coordinate s")?;
        let hw = ac.req_num(1, &["half_width", "hw", "w"], "half_width")?;
        let front = ac.req_num(2, &["front"], "front")?;
        let back = ac.req_num(3, &["back"], "back")?;
        let square = ac.num(4, &["square"], Some(2.0))?;
        let cx = ac.num(5, &["cx"], Some(0.0))?;
        let cy = ac.num(6, &["cy"], Some(0.0))?;
        let twist = ac.num(7, &["twist", "twist_deg"], Some(0.0))?;
        Ok(Val::List(vec![
            Val::Num(s),
            Val::Num(hw),
            Val::Num(front),
            Val::Num(back),
            Val::Num(square),
            Val::Num(cx),
            Val::Num(cy),
            Val::Num(twist),
        ]))
    }

    fn eval_station_loft_call(
        &mut self,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let ac = &Args { pos, kw, ctx };
        ac.max_pos(2)?;
        let rows_val = ac.req(0, &["rows", "stations"], "station rows")?;
        let Val::List(row_items) = rows_val else {
            return err_msg(ctx, "rows must be a list of station tuples or station(...) calls");
        };
        let mut rows = Vec::with_capacity(row_items.len());
        for (ri, item) in row_items.iter().enumerate() {
            let Val::List(cols) = item else {
                return err_fmt(ctx, format_args!("row[{ri}] must be a tuple (s, half_width, front, back[, square[, cx[, cy[, twist]]]])"));
            };
            if cols.len() < 4 || cols.len() > 8 {
                return err_fmt(
                    ctx,
                    format_args!("row[{ri}] expects 4 to 8 numbers, got {}", cols.len()),
                );
            }
            let num = |i: usize, def: f64| -> Result<f64, String> {
                match cols.get(i) {
                    Some(v) => v.as_num(ctx),
                    None => Ok(def),
                }
            };
            rows.push(mmcad_model::StationRow {
                s: num(0, 0.0)?,
                half_width: num(1, 0.0)?,
                front: num(2, 0.0)?,
                back: num(3, 0.0)?,
                square: num(4, 2.0)?,
                cx: num(5, 0.0)?,
                cy: num(6, 0.0)?,
                twist_deg: num(7, 0.0)?,
            });
        }

        let mut spec = mmcad_model::StationLoftSpec::new(rows);
        if let Some(ax_val) = ac.kw(&["axis"])? {
            if kw.contains_key("path") {
                return err_msg(ctx, "cannot specify both axis= and path=");
            }
            spec.axis = match parse_axis_xyz(ax_val, ctx)? {
                'x' => mmcad_model::LoftAxis::X,
                'y' => mmcad_model::LoftAxis::Y,
                _ => mmcad_model::LoftAxis::Z,
            };
        }
        if let Some(path_val) = ac.kw(&["path"])? {
            let pts = path_val.as_vec3_list(ctx)?;
            spec.path = Some(pts.into_iter().map(|v| [v.x, v.y, v.z]).collect());
        }
        if let Some(segs_f) = ac.pick(1, &["segs", "segments"])?.map(|v| v.as_num(ctx)).transpose()? {
            spec.segs = Some(parse_count_ctx(segs_f, "segs", 3, ctx)?);
        }
        if let Some(rings_f) = ac.kw_num(&["rings"])? {
            spec.rings = Some(parse_count_ctx(rings_f, "rings", 2, ctx)?);
        }
        if let Some(open_val) = kw.get("open") {
            spec.open = match open_val {
                Val::None => mmcad_model::LoftOpen::None,
                Val::Bool(false) => mmcad_model::LoftOpen::None,
                Val::Bool(true) => mmcad_model::LoftOpen::Both,
                Val::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "none" | "closed" => mmcad_model::LoftOpen::None,
                    "start" | "bottom" => mmcad_model::LoftOpen::Start,
                    "end" | "top" => mmcad_model::LoftOpen::End,
                    "both" => mmcad_model::LoftOpen::Both,
                    other => {
                        return err_fmt(
                            ctx,
                            format_args!("invalid open='{other}' (expected none, start, end, or both)"),
                        );
                    }
                },
                _ => return err_msg(ctx, "open must be none, start, end, both, or boolean"),
            };
        }
        if let Some(sr_val) = kw.get("start_ring") {
            let pts = sr_val.as_vec3_list(ctx)?;
            spec.start_ring = Some(pts.into_iter().map(|v| [v.x, v.y, v.z]).collect());
        }
        if let Some(er_val) = kw.get("end_ring") {
            let pts = er_val.as_vec3_list(ctx)?;
            spec.end_ring = Some(pts.into_iter().map(|v| [v.x, v.y, v.z]).collect());
        }
        if let Some(folds_val) = kw.get("folds") {
            let Val::List(items) = folds_val else {
                return err_msg(ctx, "folds must be a list of ([(s, angle), ...], width, height) tuples");
            };
            for (fi, item) in items.iter().enumerate() {
                let Val::List(tup) = item else {
                    return err_fmt(
                        ctx,
                        format_args!("folds[{fi}] must be ([(s, angle), ...], width, height)"),
                    );
                };
                if tup.len() != 3 {
                    return err_fmt(
                        ctx,
                        format_args!("folds[{fi}] expects 3 elements (points, width, height), got {}", tup.len()),
                    );
                }
                let points = tup[0].as_vec2_list(ctx)?;
                let width = tup[1].as_num(ctx)?;
                let height = tup[2].as_num(ctx)?;
                spec.folds.push(mmcad_model::FoldStroke {
                    points,
                    width,
                    height,
                });
            }
        }

        let ir = map_err_ctx(mmcad_model::build_station_loft(&spec), ctx)?;
        let mut mesh = map_err_ctx(PolyMesh::from_ir(&ir), ctx)?;
        assign_op_id(&mut mesh, op_id);
        Ok(mesh)
    }

    fn eval_ring_of_call(
        &self,
        pipe_mesh: Option<&Val>,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &Ctx<'_>,
    ) -> Result<Val, String> {
        let ac = &Args { pos, kw, ctx };
        let (mesh_val, end_val) = if let Some(pm) = pipe_mesh {
            ac.max_pos(1)?;
            let ev = ac.req(0, &["end", "which"], "ring end ('start' or 'end')")?;
            (pm, ev)
        } else {
            ac.max_pos(2)?;
            let mv = ac.req(0, &["part", "mesh"], "part")?;
            let ev = ac.req(1, &["end", "which"], "ring end ('start' or 'end')")?;
            (mv, ev)
        };
        let mesh = mesh_val.as_mesh(ctx)?;
        let end_str = end_val.as_str(ctx)?;
        let end = map_err_ctx(mmcad_model::RingEnd::parse(end_str), ctx)?;
        let ir = mesh.to_ir();
        let ring = map_err_ctx(mmcad_model::ring_of(&ir, end), ctx)?;
        Ok(Val::List(
            ring.into_iter()
                .map(|p| Val::List(vec![Val::Num(p[0]), Val::Num(p[1]), Val::Num(p[2])]))
                .collect(),
        ))
    }

    fn eval_weld_call(
        &mut self,
        pipe_mesh: Option<PolyMesh>,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let ac = &Args { pos, kw, ctx };
        let tol = ac.kw_num(&["tol"])?.unwrap_or(1e-5);
        let mut meshes = Vec::new();
        if let Some(first) = pipe_mesh {
            meshes.push(first);
        }
        if let Some(pv) = kw.get("parts").or_else(|| kw.get("items")) {
            if !pos.is_empty() || kw.contains_key("other") {
                return err_msg(ctx, "cannot combine parts= with positional arguments or other=");
            }
            self.mark_consumed_val(pv);
            meshes.extend(pv.as_mesh_list(ctx)?);
        } else if pos.len() == 1 && matches!(pos[0], Val::List(_)) {
            if kw.contains_key("other") {
                return err_msg(ctx, "cannot combine mesh list operand with other=");
            }
            self.mark_consumed_val(&pos[0]);
            meshes.extend(pos[0].as_mesh_list(ctx)?);
        } else {
            for p in pos {
                self.mark_consumed_val(p);
                meshes.push(p.as_mesh(ctx)?);
            }
            if let Some(ov) = kw.get("other") {
                self.mark_consumed_val(ov);
                if matches!(ov, Val::List(_)) {
                    meshes.extend(ov.as_mesh_list(ctx)?);
                } else {
                    meshes.push(ov.as_mesh(ctx)?);
                }
            }
        }
        let irs: Vec<mmcad_core::ir::IrMesh> = meshes.iter().map(PolyMesh::to_ir).collect();
        let out_ir = map_err_ctx(mmcad_model::weld_meshes(&irs, tol), ctx)?;
        let mut out = map_err_ctx(PolyMesh::from_ir(&out_ir), ctx)?;
        assign_op_id(&mut out, op_id);
        Ok(out)
    }

    fn eval_hem_call(
        &mut self,
        pipe_mesh: Option<PolyMesh>,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &Ctx<'_>,
    ) -> Result<PolyMesh, String> {
        let ac = &Args { pos, kw, ctx };
        let (mesh, base_idx) = if let Some(m) = pipe_mesh {
            ac.max_pos(4)?;
            (m, 0usize)
        } else {
            ac.max_pos(5)?;
            let mv = ac.req(0, &["part", "mesh"], "part")?;
            self.mark_consumed_val(mv);
            (mv.as_mesh(ctx)?, 1usize)
        };
        let end = match ac.pick(base_idx, &["end", "which"])? {
            Some(v) => map_err_ctx(mmcad_model::HemEnd::parse(v.as_str(ctx)?), ctx)?,
            None => mmcad_model::HemEnd::End,
        };
        let thickness = ac.req_num(base_idx + 1, &["thickness", "t", "wall"], "thickness")?;
        let turn = ac.opt_num(base_idx + 2, &["turn", "depth", "len", "length"])?;
        let flare = ac.num(base_idx + 3, &["flare"], Some(0.0))?;
        let spec = mmcad_model::HemSpec {
            end,
            thickness,
            turn,
            flare,
        };
        let ir = mesh.to_ir();
        let out_ir = map_err_ctx(mmcad_model::hem_mesh(&ir, &spec), ctx)?;
        let mut out = map_err_ctx(PolyMesh::from_ir(&out_ir), ctx)?;
        assign_op_id(&mut out, op_id);
        Ok(out)
    }
}
