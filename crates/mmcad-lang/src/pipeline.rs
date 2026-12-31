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

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn tokenize(src: &str) -> Result<Vec<(Tok, u32, u32)>, String> {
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
                        _,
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
                out.push((Tok::Newline, line, 1));
            }
            continue;
        }
        let tok_col = col;
        match c {
            '(' => { depth += 1; out.push((Tok::LParen, line, tok_col)); i += 1; col += 1; }
            ')' => { depth = (depth - 1).max(0); out.push((Tok::RParen, line, tok_col)); i += 1; col += 1; }
            '[' => { depth += 1; out.push((Tok::LBracket, line, tok_col)); i += 1; col += 1; }
            ']' => { depth = (depth - 1).max(0); out.push((Tok::RBracket, line, tok_col)); i += 1; col += 1; }
            ',' => { out.push((Tok::Comma, line, tok_col)); i += 1; col += 1; }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::EqEq, line, tok_col));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Eq, line, tok_col));
                    i += 1;
                    col += 1;
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Ne, line, tok_col));
                    i += 2;
                    col += 2;
                } else {
                    return Err(format!("line {line}, col {tok_col}: unexpected character '!' (use '!=')"));
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Ge, line, tok_col));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Gt, line, tok_col));
                    i += 1;
                    col += 1;
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Le, line, tok_col));
                    i += 2;
                    col += 2;
                } else {
                    out.push((Tok::Lt, line, tok_col));
                    i += 1;
                    col += 1;
                }
            }
            '|' => { out.push((Tok::Pipe, line, tok_col)); i += 1; col += 1; }
            '+' => { out.push((Tok::Plus, line, tok_col)); i += 1; col += 1; }
            '-' => { out.push((Tok::Minus, line, tok_col)); i += 1; col += 1; }
            '*' => { out.push((Tok::Star, line, tok_col)); i += 1; col += 1; }
            '/' => { out.push((Tok::Slash, line, tok_col)); i += 1; col += 1; }
            '%' => { out.push((Tok::Percent, line, tok_col)); i += 1; col += 1; }
            ';' => { out.push((Tok::Newline, line, tok_col)); i += 1; col += 1; }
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
                    return Err(format!("line {line}, col {tok_col}: unterminated string literal"));
                }
                i += 1;
                col = col.saturating_add(1);
                out.push((Tok::Str(s), line, tok_col));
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
                let v: f64 = s.parse().map_err(|_| format!("line {line}, col {tok_col}: invalid number '{s}'"))?;
                if !v.is_finite() {
                    return Err(format!("line {line}, col {tok_col}: non-finite numeric literal '{s}'"));
                }
                out.push((Tok::Num(v), line, tok_col));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                col = col.saturating_add((i - start) as u32);
                out.push((Tok::Ident(s), line, tok_col));
            }
            _ => return Err(format!("line {line}, col {tok_col}: unexpected character '{c}'")),
        }
    }
    out.push((Tok::Eof, line, col));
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
    Frame(Box<mmcad_core::nature::Frame>),
    Frames(Vec<mmcad_core::nature::Frame>),
    Field(Box<mmcad_core::nature::NoiseField>),
}

/// Pre-parsed inline parametric `--variant 'k=v;...'` binding overrides.
#[derive(Debug, Clone)]
pub struct ParsedVariant {
    pub raw: String,
    pub slug: String,
    bindings: Vec<(String, Val)>,
}

impl Val {
    fn as_num(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Val::Num(n) => {
                if n.is_finite() {
                    Ok(*n)
                } else {
                    Err(format!("{ctx}: expected finite number (got {n})"))
                }
            }
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => Err(format!("{ctx}: expected bool")),
        }
    }
    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Val::Str(s) => Ok(s.as_str()),
            _ => Err(format!("{ctx}: expected string")),
        }
    }
    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Val::Frame(f) => Ok(f.origin),
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => Err(format!("{ctx}: expected 3-tuple (x, y, z) or Frame")),
        }
    }
    fn as_vec3_list(&self, ctx: &str) -> Result<Vec<Vec3>, String> {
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
            _ => Err(format!("{ctx}: expected (x,y,z), [(x,y,z), ...], or Frames")),
        }
    }
    fn as_frames(&self, ctx: &str) -> Result<Vec<mmcad_core::nature::Frame>, String> {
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
            _ => Err(format!("{ctx}: expected Frame, Frames, or list of points")),
        }
    }
    fn as_vec2_list(&self, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return Err(format!("{ctx}: expected list of (a, b) pairs")),
                    }
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected list of (a, b) pairs")),
        }
    }
    fn as_mesh(&self, ctx: &str) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok((**m).clone()),
            Val::Inst(iv) => Ok((*iv.baked).clone()),
            _ => Err(format!("{ctx}: expected mesh")),
        }
    }
    fn as_mesh_list(&self, ctx: &str) -> Result<Vec<PolyMesh>, String> {
        let mut out = Vec::new();
        self.collect_meshes_rec(&mut out, ctx)?;
        if out.is_empty() {
            return Err(format!("{ctx}: solid list must not be empty"));
        }
        Ok(out)
    }
    fn collect_meshes_rec(&self, out: &mut Vec<PolyMesh>, ctx: &str) -> Result<(), String> {
        match self {
            Val::Mesh(m) => {
                if out.len() >= MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: solid list count exceeds limit ({MAX_BATCH_POINTS})"));
                }
                out.push((**m).clone());
                Ok(())
            }
            Val::Inst(iv) => {
                if out.len() >= MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: solid list count exceeds limit ({MAX_BATCH_POINTS})"));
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
            _ => Err(format!("{ctx}: expected list of meshes")),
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
        "def" | "assert" | "for" | "in" | "true" | "True" | "false" | "False" | "none" | "None" | "pi" | "PI"
    )
}

fn parse_range_int(val: f64, param: &str, ctx: &str) -> Result<i64, String> {
    if !val.is_finite() || (val - val.round()).abs() > 1e-9 || val.abs() > 1e12 {
        return Err(format!("{ctx}: '{param}' must be a finite integer (got {val})"));
    }
    Ok(val.round() as i64)
}

fn check_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{ctx}: non-finite numeric result ({v})"))
    }
}

#[cold]
#[inline(never)]
fn require_non_empty<'a>(s: &'a str, field: &str, ctx: &str) -> Result<&'a str, String> {
    if s.trim().is_empty() {
        Err(format!("{ctx}: {field} must not be empty"))
    } else {
        Ok(s)
    }
}

#[cold]
#[inline(never)]
fn parse_axis_xyz(val: &Val, ctx: &str) -> Result<char, String> {
    let s = val.as_str(ctx)?;
    match s {
        "x" | "X" => Ok('x'),
        "y" | "Y" => Ok('y'),
        "z" | "Z" => Ok('z'),
        _ => Err(format!(
            "{ctx}: invalid axis '{s}' (expected 'x', 'y', or 'z')"
        )),
    }
}

#[cold]
#[inline(never)]
fn check_max_pos(pos: &[Val], max: usize, ctx: &str) -> Result<(), String> {
    if pos.len() > max {
        Err(format!(
            "{ctx}: expected at most {max} positional argument(s), got {}",
            pos.len()
        ))
    } else {
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn pick_arg<'a>(
    pos: &'a [Val],
    kw: &'a HashMap<String, Val>,
    idx: usize,
    keys: &[&str],
    ctx: &str,
) -> Result<Option<&'a Val>, String> {
    let mut found: Option<(&str, &'a Val)> = None;
    for &k in keys {
        if let Some(v) = kw.get(k) {
            if let Some((prev, _)) = found {
                return Err(format!("{ctx}: duplicate argument '{k}' (conflicts with '{prev}')"));
            }
            if idx < pos.len() {
                return Err(format!("{ctx}: duplicate argument '{k}'"));
            }
            found = Some((k, v));
        }
    }
    Ok(found.map(|(_, v)| v).or_else(|| pos.get(idx)))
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

fn check_allowed_kwargs(kw: &HashMap<String, Val>, allowed: &[&str], ctx: &str) -> Result<(), String> {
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
        Err(format!("{ctx}: unknown keyword argument '{first}' (accepts positional arguments only)"))
    } else {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}'{suggestion} (valid: {})",
            allowed.join(", ")
        ))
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
        "load" | "import" => &["path", "file", "yup", "rot", "rotate", "at", "center", "z0"],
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
        "move" | "translate" | "rot" | "rotate" | "scale" | "align_z0" | "color" | "flat" => &[],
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
        _ => return None,
    })
}

struct Parser<'a> {
    toks: Vec<(Tok, u32, u32)>,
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
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(format!("line {}: expression nesting exceeds limit ({MAX_PARSE_DEPTH})", self.line()));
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
    fn line(&self) -> usize {
        let idx = self.pos.min(self.toks.len().saturating_sub(1));
        self.toks[idx].1 as usize
    }
    fn col(&self) -> usize {
        let idx = self.pos.min(self.toks.len().saturating_sub(1));
        self.toks[idx].2 as usize
    }
    fn loc(&self) -> String {
        format!("line {}, col {}", self.line(), self.col())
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_intent_call(
        &mut self,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        ctx: &str,
    ) -> Result<Val, String> {
        let mut target_part: Option<String> = kw.get("part").map(|v| v.as_str(ctx).map(str::to_string)).transpose()?;
        let mut raw_mesh: Option<PolyMesh> = None;
        let mut note_val = kw.get("note").or_else(|| kw.get("kind")).cloned();
        if target_part.is_none() {
            match pos.first() {
                Some(Val::Mesh(m)) => {
                    target_part = self.scene.part_name_for_arc(m);
                    if target_part.is_none() {
                        raw_mesh = Some((**m).clone());
                    }
                    note_val = note_val.or_else(|| pos.get(1).cloned());
                }
                Some(Val::Str(s)) => {
                    if let Some(second) = note_val.take().or_else(|| pos.get(1).cloned()) {
                        target_part = Some(s.clone());
                        note_val = Some(second);
                    } else {
                        note_val = Some(Val::Str(s.clone()));
                    }
                }
                _ => {}
            }
        } else {
            note_val = note_val.or_else(|| pos.first().cloned());
        }
        let note_str = match note_val.as_ref() {
            Some(v) => require_non_empty(v.as_str(ctx)?, "intent note", ctx)?.trim().to_string(),
            None => return Err(format!("{ctx}: missing intent note")),
        };
        let tag = if let Some(w) = kw.get("with").or_else(|| kw.get("target")) {
            let ws = require_non_empty(w.as_str(ctx)?, "with", ctx)?.trim();
            format!("{note_str} (with {ws})")
        } else {
            note_str
        };
        if let Some(pname) = target_part {
            let updated = self.scene.add_part_intent(&pname, &tag).map_err(|e| format!("{ctx}: {e}"))?;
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn resolve_predicate_meshes(&self, target_opt: Option<&Val>, ctx: &str) -> Result<Vec<PolyMesh>, String> {
        match target_opt {
            None => {
                let active = self.scene.active_assembly_parts();
                if active.is_empty() {
                    return Err(format!("{ctx}: scene has no active parts"));
                }
                Ok(active.into_iter().map(|(_, m)| m.clone()).collect())
            }
            Some(Val::Str(s)) if s.trim().eq_ignore_ascii_case("scene") => {
                let active = self.scene.active_assembly_parts();
                if active.is_empty() {
                    return Err(format!("{ctx}: scene has no active parts"));
                }
                Ok(active.into_iter().map(|(_, m)| m.clone()).collect())
            }
            Some(Val::Str(s)) if s.trim().is_empty() => {
                Err(format!("{ctx}: target must not be empty (omit or pass 'scene')"))
            }
            Some(Val::Mesh(m)) => Ok(vec![(**m).clone()]),
            Some(Val::Inst(iv)) => Ok(vec![(*iv.baked).clone()]),
            Some(v @ Val::List(_)) => v.as_mesh_list(ctx),
            Some(_) => Err(format!("{ctx}: target must be a mesh, list of meshes, or 'scene'")),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn eval_span(&mut self, start: usize, end: usize) -> Result<Val, String> {
        let saved_pos = self.pos;
        let saved_end = self.end;
        self.pos = start;
        self.end = end;
        let res = self.parse_expr();
        let final_pos = self.pos;
        let err_line = self.line();
        self.pos = saved_pos;
        self.end = saved_end;
        let val = res?;
        if final_pos != end {
            return Err(format!(
                "line {err_line}: unexpected token {:?}",
                self.toks[final_pos].0
            ));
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
                let val = self.parse_expr()?;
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
                    other => other,
                };
                self.globals.insert(name, val);
                return Ok(());
            }
        }
        let val = self.parse_expr()?;
        // If a standalone expression evaluates to a mesh and scene has no parts yet, keep it as "result"
        match val {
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
                if matches!(self.peek(), Tok::Ident(ref s) if s == "msg" || s == "label")
                    && self.pos + 1 < self.end
                    && matches!(self.toks[self.pos + 1].0, Tok::Eq)
                {
                    self.bump();
                    self.bump();
                }
                let lv = self.parse_expr()?;
                label = Some(lv.as_str(&format!("line {line}: assert"))?.to_string());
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
                label = Some(lv.as_str(&format!("line {line}: assert"))?.to_string());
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
                let line = self.line();
                let col = self.col();
                let op_name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => return Err(format!("line {line}, col {col}: expected op name after '|', got {other:?}")),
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
                            return Err(format!(
                                "line {line}, col {col}: macro '{op_name}' takes 0 parameters and cannot be invoked in pipe position"
                            ));
                        }
                        if matches!(cur, Val::List(_)) {
                            self.mark_consumed_val(&cur);
                        }
                        let mut all_pos = Vec::with_capacity(pos_args.len() + 1);
                        all_pos.push(cur);
                        all_pos.extend(pos_args);
                        cur = self.eval_macro_call(&op_name, mdef, all_pos, kw_args, line, col)?;
                        pipe_origin = None;
                        continue;
                    }
                }
                if matches!(op_name.as_str(), "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "merge" | "join") {
                    if let Some(ref orig) = pipe_origin {
                        self.scene.mark_part_consumed(orig);
                    }
                }
                cur = self.apply_pipe_val(cur, &op_name, pos_args, kw_args, line, col)?;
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
            let op_loc = self.loc();
            let op = self.bump();
            let rhs = self.parse_mul()?;
            if op == Tok::Plus {
                if let Some(joined) = Self::try_concat_vals(&lhs, &rhs) {
                    lhs = joined;
                    continue;
                }
            }
            let a = lhs.as_num(&op_loc)?;
            let b = rhs.as_num(&op_loc)?;
            let r = if op == Tok::Plus { a + b } else { a - b };
            lhs = Val::Num(check_finite(r, &format!("{op_loc}: arithmetic"))?);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Tok::Star | Tok::Slash | Tok::Percent) {
            let op_loc = self.loc();
            let op = self.bump();
            let rhs = self.parse_unary()?;
            let a = lhs.as_num(&op_loc)?;
            let b = rhs.as_num(&op_loc)?;
            let r = match op {
                Tok::Star => a * b,
                Tok::Slash => {
                    if b == 0.0 {
                        return Err(format!("{op_loc}: arithmetic: division by zero"));
                    }
                    a / b
                }
                _ => {
                    if b == 0.0 {
                        return Err(format!("{op_loc}: arithmetic: modulo by zero"));
                    }
                    a % b
                }
            };
            lhs = Val::Num(check_finite(r, &format!("{op_loc}: arithmetic"))?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            let op_loc = self.loc();
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(check_finite(-v.as_num(&op_loc)?, &format!("{op_loc}: unary '-'"))?))
        } else if matches!(self.peek(), Tok::Plus) {
            let op_loc = self.loc();
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(check_finite(v.as_num(&op_loc)?, &format!("{op_loc}: unary '+'"))?))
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
        let line = self.line();
        let col = self.col();
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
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
                    let (pos_args, kw_args) = self.parse_call_args()?;
                    return self.eval_call(&id, pos_args, kw_args, line, col);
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
                            Err(format!("line {line}, col {col}: non-finite numeric literal '{id}'"))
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
                        ) {
                            Ok(Val::Str(id))
                        } else {
                            Err(format!("line {line}: unknown identifier '{id}'"))
                        }
                    }
                }
            }
            other => Err(format!("line {line}: unexpected token {other:?}")),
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    fn eval_macro_call(
        &mut self,
        name: &str,
        mdef: MacroDef,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}, col {col}: {name}()");
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "{ctx}: maximum macro call depth ({MAX_MACRO_DEPTH}) exceeded"
            ));
        }
        self.macro_calls += 1;
        if self.macro_calls > MAX_MACRO_CALLS {
            return Err(format!(
                "{ctx}: maximum macro call budget ({MAX_MACRO_CALLS}) exceeded"
            ));
        }
        if pos.len() > mdef.params.len() {
            return Err(format!(
                "{ctx}: expected at most {} arguments, got {}",
                mdef.params.len(),
                pos.len()
            ));
        }
        let allowed: Vec<&str> = mdef.params.iter().map(|p| p.name.as_str()).collect();
        check_allowed_kwargs(&kw, &allowed, &ctx)?;
        for (i, param) in mdef.params.iter().enumerate() {
            if i < pos.len() && kw.contains_key(&param.name) {
                return Err(format!("{ctx}: duplicate argument for '{}'", param.name));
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
                    return Err(format!("{ctx}: missing required argument '{}'", param.name));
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
        line: usize,
        col: usize,
    ) -> Result<Val, String> {
        if let Some(mdef) = self.macros.get(name).cloned() {
            return self.eval_macro_call(name, mdef, pos, kw, line, col);
        }
        self.eval_builtin_call(name, pos, kw, line, col)
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_builtin_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}, col {col}: {name}()");
        if let Some(allowed) = allowed_call_kwargs(name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            if let Some(v) = pick_arg(&pos, &kw, idx, keys, &ctx)? {
                v.as_num(&ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };
        let get_1 = || -> Result<f64, String> {
            if pos.len() > 1 {
                return Err(format!("{ctx}: expected 1 argument, got {}", pos.len()));
            }
            get_num(0, "x", None)
        };

        // Math helpers, range(), & spatial inspection queries
        match name {
            "sqrt" => return Ok(Val::Num(check_finite(get_1()?.sqrt(), &ctx)?)),
            "sin" => return Ok(Val::Num(check_finite(mmcad_core::det_math::sin(get_1()?), &ctx)?)),
            "cos" => return Ok(Val::Num(check_finite(mmcad_core::det_math::cos(get_1()?), &ctx)?)),
            "tan" => return Ok(Val::Num(check_finite(mmcad_core::det_math::tan(get_1()?), &ctx)?)),
            "asin" => return Ok(Val::Num(check_finite(mmcad_core::det_math::asin(get_1()?), &ctx)?)),
            "acos" => return Ok(Val::Num(check_finite(mmcad_core::det_math::acos(get_1()?), &ctx)?)),
            "atan" => return Ok(Val::Num(check_finite(mmcad_core::det_math::atan(get_1()?), &ctx)?)),
            "abs" => return Ok(Val::Num(check_finite(get_1()?.abs(), &ctx)?)),
            "deg" => return Ok(Val::Num(check_finite(get_1()?.to_degrees(), &ctx)?)),
            "rad" => return Ok(Val::Num(check_finite(get_1()?.to_radians(), &ctx)?)),
            "floor" => return Ok(Val::Num(check_finite(get_1()?.floor(), &ctx)?)),
            "ceil" => return Ok(Val::Num(check_finite(get_1()?.ceil(), &ctx)?)),
            "round" => return Ok(Val::Num(check_finite(get_1()?.round(), &ctx)?)),
            "atan2" => {
                if pos.len() > 2 {
                    return Err(format!("{ctx}: expected 2 arguments, got {}", pos.len()));
                }
                let y = get_num(0, "y", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(check_finite(mmcad_core::det_math::atan2(y, x), &ctx)?));
            }
            "pow" => {
                if pos.len() > 2 {
                    return Err(format!("{ctx}: expected 2 arguments, got {}", pos.len()));
                }
                let base = get_num_any(0, &["base", "x"], None)?;
                let exp = get_num_any(1, &["exp", "y", "p"], None)?;
                return Ok(Val::Num(check_finite(mmcad_core::det_math::powf(base, exp), &ctx)?));
            }
            "clamp" => {
                if pos.len() > 3 {
                    return Err(format!("{ctx}: expected 3 arguments, got {}", pos.len()));
                }
                let x = get_num(0, "x", None)?;
                let lo = get_num_any(1, &["lo", "min"], None)?;
                let hi = get_num_any(2, &["hi", "max"], None)?;
                if lo > hi {
                    return Err(format!("{ctx}: clamp requires lo <= hi (got lo={lo}, hi={hi})"));
                }
                return Ok(Val::Num(check_finite(x.max(lo).min(hi), &ctx)?));
            }
            "min" | "max" => {
                let is_min = name == "min";
                let fold = |a: f64, b: f64| if is_min { a.min(b) } else { a.max(b) };
                if !kw.is_empty() {
                    check_max_pos(&pos, 2, &ctx)?;
                    let a = get_num(0, "a", None)?;
                    let b = get_num(1, "b", None)?;
                    return Ok(Val::Num(check_finite(fold(a, b), &ctx)?));
                }
                if pos.len() == 1 {
                    if let Val::List(items) = &pos[0] {
                        if items.is_empty() {
                            return Err(format!("{ctx}: list must not be empty"));
                        }
                        let mut acc = items[0].as_num(&ctx)?;
                        for it in &items[1..] {
                            acc = fold(acc, it.as_num(&ctx)?);
                        }
                        return Ok(Val::Num(check_finite(acc, &ctx)?));
                    }
                }
                if pos.len() < 2 {
                    return Err(format!(
                        "{ctx}: requires at least 2 numeric arguments (or a non-empty list)"
                    ));
                }
                let mut acc = pos[0].as_num(&ctx)?;
                for it in &pos[1..] {
                    acc = fold(acc, it.as_num(&ctx)?);
                }
                return Ok(Val::Num(check_finite(acc, &ctx)?));
            }
            "range" => {
                let (start, stop, step) = match pos.len() {
                    1 => (0i64, parse_range_int(pos[0].as_num(&ctx)?, "stop", &ctx)?, 1i64),
                    2 => (
                        parse_range_int(pos[0].as_num(&ctx)?, "start", &ctx)?,
                        parse_range_int(pos[1].as_num(&ctx)?, "stop", &ctx)?,
                        1i64,
                    ),
                    3 => (
                        parse_range_int(pos[0].as_num(&ctx)?, "start", &ctx)?,
                        parse_range_int(pos[1].as_num(&ctx)?, "stop", &ctx)?,
                        parse_range_int(pos[2].as_num(&ctx)?, "step", &ctx)?,
                    ),
                    n => return Err(format!("{ctx}: expected 1 to 3 arguments, got {n}")),
                };
                if step == 0 {
                    return Err(format!("{ctx}: step must not be zero"));
                }
                let count: i128 = if (step > 0 && start >= stop) || (step < 0 && start <= stop) {
                    0
                } else {
                    let span = ((stop as i128) - (start as i128)).abs();
                    (span - 1) / (step as i128).abs() + 1
                };
                if count > MAX_RANGE_ITERS as i128 {
                    return Err(format!(
                        "{ctx}: count {count} exceeds maximum iteration limit ({MAX_RANGE_ITERS})"
                    ));
                }
                let mut vals = Vec::with_capacity(count as usize);
                for k in 0..(count as i64) {
                    vals.push(Val::Num((start + k * step) as f64));
                }
                return Ok(Val::List(vals));
            }
            "bezier" => {
                check_max_pos(&pos, 2, &ctx)?;
                let ctrl = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let segs = crate::parse_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 1, &ctx)?;
                warn_if_clamped(self.scene, "bezier", "segs", segs, 4, 128);
                let pts = mmcad_core::curves::eval_bezier_3d(&ctrl, segs).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "nurbs" | "bspline" => {
                check_max_pos(&pos, 3, &ctx)?;
                let ctrl = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let degree = crate::parse_count(get_num_any(1, &["degree", "deg"], Some(3.0))?, "degree", 1, &ctx)?;
                let segs = crate::parse_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, "segs", 1, &ctx)?;
                warn_if_clamped(self.scene, "nurbs", "segs", segs, 4, 128);
                let weights: Option<Vec<f64>> = kw.get("weights").map(|v| match v {
                    Val::List(items) => items.iter().map(|it| it.as_num(&ctx)).collect::<Result<Vec<_>, _>>(),
                    _ => Err(format!("{ctx}: weights must be list of numbers")),
                }).transpose()?;
                let pts = mmcad_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "on_hull" => {
                if pos.len() > 7 {
                    return Err(format!("{ctx}: expected at most 7 positional arguments, got {}", pos.len()));
                }
                let az = get_num_any(0, &["az", "azimuth"], None)?;
                let el = get_num_any(1, &["el", "elevation"], None)?;
                let out = get_num_any(2, &["out", "offset"], Some(0.0))?;
                let center = if let Some(v) = kw.get("center").or_else(|| kw.get("at")) {
                    if pos.len() > 3 {
                        return Err(format!("{ctx}: duplicate argument 'center'"));
                    }
                    v.as_vec3(&ctx)?
                } else if let Some(v) = pos.get(3) {
                    v.as_vec3(&ctx)?
                } else {
                    mmcad_core::primitives::HullParams::default().center
                };
                let radius = if let Some(v) = kw.get("radius").or_else(|| kw.get("r")) {
                    if pos.len() > 4 {
                        return Err(format!("{ctx}: duplicate argument 'radius'"));
                    }
                    match v {
                        Val::Num(r) => Vec3::splat(*r),
                        _ => v.as_vec3(&ctx)?,
                    }
                } else if let Some(v) = pos.get(4) {
                    match v {
                        Val::Num(r) => Vec3::splat(*r),
                        _ => v.as_vec3(&ctx)?,
                    }
                } else {
                    mmcad_core::primitives::HullParams::default().radius
                };
                let crown_volume = get_num(5, "crown_volume", Some(0.0))?;
                let top_lift = get_num(6, "top_lift", Some(0.0))?;
                let hp = mmcad_core::primitives::HullParams {
                    center,
                    radius,
                    crown_volume,
                    top_lift,
                };
                let p = mmcad_core::primitives::on_hull_point(az, el, out, &hp)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]));
            }
            "on_hull_normal" => {
                if pos.len() > 6 {
                    return Err(format!("{ctx}: expected at most 6 positional arguments, got {}", pos.len()));
                }
                let az = get_num_any(0, &["az", "azimuth"], None)?;
                let el = get_num_any(1, &["el", "elevation"], None)?;
                let center = if let Some(v) = kw.get("center").or_else(|| kw.get("at")) {
                    if pos.len() > 2 {
                        return Err(format!("{ctx}: duplicate argument 'center'"));
                    }
                    v.as_vec3(&ctx)?
                } else if let Some(v) = pos.get(2) {
                    v.as_vec3(&ctx)?
                } else {
                    mmcad_core::primitives::HullParams::default().center
                };
                let radius = if let Some(v) = kw.get("radius").or_else(|| kw.get("r")) {
                    if pos.len() > 3 {
                        return Err(format!("{ctx}: duplicate argument 'radius'"));
                    }
                    match v {
                        Val::Num(r) => Vec3::splat(*r),
                        _ => v.as_vec3(&ctx)?,
                    }
                } else if let Some(v) = pos.get(3) {
                    match v {
                        Val::Num(r) => Vec3::splat(*r),
                        _ => v.as_vec3(&ctx)?,
                    }
                } else {
                    mmcad_core::primitives::HullParams::default().radius
                };
                let crown_volume = get_num(4, "crown_volume", Some(0.0))?;
                let top_lift = get_num(5, "top_lift", Some(0.0))?;
                let hp = mmcad_core::primitives::HullParams {
                    center,
                    radius,
                    crown_volume,
                    top_lift,
                };
                let n = mmcad_core::primitives::on_hull_normal(az, el, &hp)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]));
            }
            "clearance" => {
                check_max_pos(&pos, 2, &ctx)?;
                let va = pick_arg(&pos, &kw, 0, &["a"], &ctx)?.ok_or(format!("{ctx}: missing part a"))?;
                let vb = pick_arg(&pos, &kw, 1, &["b"], &ctx)?.ok_or(format!("{ctx}: missing part b"))?;
                let ma = va.as_mesh_list(&ctx).or_else(|_| va.as_mesh(&ctx).map(|m| vec![m]))?;
                let mb = vb.as_mesh_list(&ctx).or_else(|_| vb.as_mesh(&ctx).map(|m| vec![m]))?;
                let mut best: Option<mmcad_core::spatial::SignedClearanceReport> = None;
                for a in &ma {
                    for b in &mb {
                        let rep = mmcad_core::spatial::signed_clearance(a, b);
                        if best.as_ref().is_none_or(|cur| rep.signed_distance < cur.signed_distance) {
                            best = Some(rep);
                        }
                    }
                }
                let rep = best.ok_or(format!("{ctx}: empty mesh operand"))?;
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
                check_max_pos(&pos, 2, &ctx)?;
                let target_v = pick_arg(&pos, &kw, 0, &["target", "parts"], &ctx)?;
                let tol = get_num(1, "tol", Some(1e-3))?;
                return self.eval_connected_op(target_v, tol, &ctx);
            }
            "grounded" => {
                check_max_pos(&pos, 3, &ctx)?;
                let target_v = pick_arg(&pos, &kw, 0, &["target", "parts"], &ctx)?;
                let z_plane = get_num_any(1, &["z", "z_plane"], Some(0.0))?;
                let tol = get_num(2, "tol", Some(1e-3))?;
                return self.eval_grounded_op(target_v, z_plane, tol, &ctx);
            }
            "wall_around_hole" => {
                check_max_pos(&pos, 2, &ctx)?;
                let part_v = pick_arg(&pos, &kw, 0, &["part"], &ctx)?.ok_or(format!("{ctx}: missing part"))?;
                return self.eval_hole_wall_op(part_v, pos.get(1), &kw, &ctx);
            }
            "fillet2d" | "fillet_2d" => {
                check_max_pos(&pos, 2, &ctx)?;
                let pts_v = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing 2D points"))?;
                return eval_fillet2d_val(self.scene, pts_v, pos.get(1), &kw, &ctx);
            }
            "component" | "group" => {
                let mut meshes = Vec::new();
                if let Some(pv) = kw.get("parts").or_else(|| kw.get("items")) {
                    if !pos.is_empty() {
                        return Err(format!("{ctx}: cannot combine positional meshes with parts=/items="));
                    }
                    self.mark_consumed_val(pv);
                    pv.collect_meshes_rec(&mut meshes, &ctx)?;
                } else {
                    for p in &pos {
                        self.mark_consumed_val(p);
                        p.collect_meshes_rec(&mut meshes, &ctx)?;
                    }
                }
                if meshes.is_empty() {
                    return Err(format!("{ctx}: component requires at least one mesh"));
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
                    return Err(format!("{ctx}: missing target mesh"));
                }
                let mut rest = pos;
                let base = rest.remove(0);
                return self.apply_pipe_val(base, "pivot", rest, kw, line, col);
            }
            "socket" | "marker" => {
                let target = kw
                    .get("part")
                    .cloned()
                    .or_else(|| if !pos.is_empty() && matches!(pos[0], Val::Mesh(_) | Val::Inst(_)) { Some(pos[0].clone()) } else { None })
                    .ok_or(format!("{ctx}: missing target mesh or instance"))?;
                let rest = if kw.contains_key("part") { pos } else { pos[1..].to_vec() };
                return self.apply_pipe_val(target, "socket", rest, kw, line, col);
            }
            "extras" | "node_extras" | "mat_extras" => {
                if pos.is_empty() {
                    return Err(format!("{ctx}: missing target mesh or instance"));
                }
                let mut rest = pos;
                let base = rest.remove(0);
                return self.apply_pipe_val(base, name, rest, kw, line, col);
            }
            "section" => {
                check_max_pos(&pos, 2, &ctx)?;
                let m = pick_arg(&pos, &kw, 0, &["part"], &ctx)?.ok_or(format!("{ctx}: missing part"))?.as_mesh(&ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let rep = mmcad_core::spatial::section_z(&m, z);
                self.scene.push_note(rep.summary("part"));
                return Ok(Val::Num(rep.area));
            }
            "checkpoint" => {
                check_max_pos(&pos, 1, &ctx)?;
                let tag = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["name", "tag"], &ctx)?.ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?,
                    "tag",
                    &ctx,
                )?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                check_max_pos(&pos, 1, &ctx)?;
                let tag = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["name", "tag"], &ctx)?.ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?,
                    "tag",
                    &ctx,
                )?;
                self.scene.rollback(tag).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "undo" => {
                check_max_pos(&pos, 0, &ctx)?;
                self.scene.undo().map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "del" | "remove" => {
                check_max_pos(&pos, 1, &ctx)?;
                let target = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["name", "tag"], &ctx)?.ok_or(format!("{ctx}: missing part name"))?.as_str(&ctx)?,
                    "part name",
                    &ctx,
                )?;
                self.scene.remove_part(target).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "units" | "unit" => {
                check_max_pos(&pos, 1, &ctx)?;
                let raw = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["unit", "name"], &ctx)?.ok_or(format!("{ctx}: missing unit (mm|cm|m|in)"))?.as_str(&ctx)?,
                    "unit",
                    &ctx,
                )?;
                let u = mmcad_core::LengthUnit::parse(raw).map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.unit = u;
                return Ok(Val::Str(u.as_str().to_string()));
            }
            // Procedural Nature: Noise Fields, Variation, Frames & Placement
            "noise" | "fbm" | "ridged" | "strata" | "waves"
            | "vary" | "phyllotaxis" | "frame" | "frames" | "tips"
            | "scatter" | "filter" | "offset" | "jitter" | "snap" | "place" | "merge" | "join" | "inst" => {
                return self.eval_nature_val_call(name, pos, kw, line, col, &ctx);
            }
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), union([m1, m2, ...])
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "bevel" | "shell"
            | "extrude" | "inset" | "subsurf" | "subdiv" | "move" | "translate" | "rot"
            | "rotate" | "scale" | "align_z0" | "align" | "on" | "place_on" | "mirror"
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
                    let mut meshes = pos[0].as_mesh_list(&ctx)?;
                    let first = meshes.remove(0);
                    if meshes.is_empty() {
                        return Ok(Val::Mesh(Arc::new(first)));
                    }
                    let op_id = self.scene.next_op();
                    let mut out = mmcad_core::boolean::boolean_batch(&first, &meshes, BoolOp::Union, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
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
                    return Err(format!("{ctx}: requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let base_val = rest.remove(0);
                if matches!(name, "add" | "union" | "cut" | "sub" | "diff" | "intersect") {
                    self.mark_consumed_val(&base_val);
                }
                let base = base_val.as_mesh(&ctx)?;
                let out = self.apply_pipe_op(base, name, rest, kw, line, col)?;
                return Ok(Val::Mesh(Arc::new(out)));
            }
            "intent" => return self.eval_intent_call(pos, kw, &ctx),
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut mesh = match name {
            "box" => {
                check_max_pos(&pos, 3, &ctx)?;
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
                    return Err(format!("{ctx}: box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"));
                }
                mmcad_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                check_max_pos(&pos, 4, &ctx)?;
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                    return Err(format!("{ctx}: cyl requires positive radius and height (r={r}, h={h})"));
                }
                let segs = crate::parse_count(
                    get_num_any(2, &["segs", "segments", "sides"], Some(32.0))?,
                    "segs",
                    3,
                    &ctx,
                )?;
                warn_if_clamped(self.scene, "cyl", "segs", segs, 3, 128);
                let mut m = mmcad_core::primitives::make_cylinder(r, h, segs, op_id);
                if let Some(ax_val) = pick_arg(&pos, &kw, 3, &["axis"], &ctx)? {
                    match parse_axis_xyz(ax_val, &ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "cone" | "frustum" => {
                check_max_pos(&pos, 5, &ctx)?;
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                if !h.is_finite() || h <= 1e-9 || !r0.is_finite() || !r1.is_finite() || r0 < 0.0 || r1 < 0.0 || r0.max(r1) <= 1e-9 {
                    return Err(format!("{ctx}: cone requires positive height and at least one positive radius (r0={r0}, r1={r1}, h={h})"));
                }
                let segs = crate::parse_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "cone", "segs", segs, 3, 128);
                let mut m = mmcad_core::primitives::make_cone(r0, r1, h, segs, op_id);
                if let Some(ax_val) = pick_arg(&pos, &kw, 4, &["axis"], &ctx)? {
                    match parse_axis_xyz(ax_val, &ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "sphere" => {
                check_max_pos(&pos, 2, &ctx)?;
                let r = get_num_any(0, &["r", "radius"], None)?;
                if !r.is_finite() || r <= 1e-9 {
                    return Err(format!("{ctx}: sphere requires positive radius (r={r})"));
                }
                let segs = crate::parse_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, "segs", 4, &ctx)?;
                warn_if_clamped(self.scene, "sphere", "segs", segs, 4, 96);
                mmcad_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
            }
            "torus" => {
                check_max_pos(&pos, 3, &ctx)?;
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                if !maj.is_finite() || !min.is_finite() || maj <= 1e-9 || min <= 1e-9 {
                    return Err(format!("{ctx}: torus requires positive major and minor radii (R={maj}, r={min})"));
                }
                let segs = crate::parse_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "torus", "segs", segs, 6, 96);
                mmcad_core::primitives::make_torus(maj, min, segs, (segs / 2).max(12), op_id)
            }
            "revolve" => {
                check_max_pos(&pos, 2, &ctx)?;
                let prof_val = pick_arg(&pos, &kw, 0, &["profile", "points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing profile list"))?;
                let prof = prof_val.as_vec2_list(&ctx)?;
                let segs_raw = crate::parse_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "revolve", "segs", segs_raw, 6, 128);
                let segs_eff = segs_raw.clamp(6, 128);
                let elliptic = match kw.get("elliptic") {
                    None => (1.0, 1.0),
                    Some(Val::List(v)) if v.len() == 2 => (v[0].as_num(&ctx)?, v[1].as_num(&ctx)?),
                    Some(_) => return Err(format!("{ctx}: elliptic must be a 2-tuple (ex, ey)")),
                };
                let pleats = match kw.get("pleats") {
                    None => 0usize,
                    Some(v) => crate::parse_count(v.as_num(&ctx)?, "pleats", 0, &ctx)?,
                };
                let depth = kw.get("depth").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let phase = kw.get("phase").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                if pleats > 0 && segs_eff < 2 * pleats {
                    self.scene.push_warning(format!(
                        "revolve: segs={segs_eff} is less than 2 * pleats ({}) — increase segs to avoid aliasing",
                        2 * pleats
                    ));
                }
                mmcad_core::primitives::make_revolve_ex(&prof, segs_raw, elliptic, pleats, depth, phase, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "arc_tube" => {
                check_max_pos(&pos, 7, &ctx)?;
                let center = if let Some(v) = pick_arg(&pos, &kw, 0, &["center", "at"], &ctx)? {
                    v.as_vec3(&ctx)?
                } else {
                    Vec3::ZERO
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = crate::parse_count(
                    get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))?,
                    "segs",
                    1,
                    &ctx,
                )?;
                warn_if_clamped(self.scene, "arc_tube", "segs", segs, 4, 128);
                mmcad_core::primitives::make_arc_tube(center, rx, rz, start, end, r, segs, 12, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "tube" => {
                check_max_pos(&pos, 3, &ctx)?;
                let pts = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec3_list(&ctx)?;
                let r = get_num_any(1, &["r", "radius"], Some(0.08))?;
                let segs = crate::parse_count(get_num_any(2, &["segs", "segments"], Some(12.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "tube", "segs", segs, 6, 64);
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                mmcad_core::primitives::make_tube(&pts, r, segs, closed, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "extrude2d" => {
                check_max_pos(&pos, 3, &ctx)?;
                let pts = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec2_list(&ctx)?;
                let plane = match kw.get("plane") {
                    None => mmcad_core::primitives::SketchPlane::Xy,
                    Some(v) => mmcad_core::primitives::SketchPlane::parse(
                        require_non_empty(v.as_str(&ctx)?, "plane", &ctx)?,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?,
                };
                let (lo_keys, hi_keys): (&[&str], &[&str]) = match plane {
                    mmcad_core::primitives::SketchPlane::Xy => (&["z0"], &["z1"]),
                    mmcad_core::primitives::SketchPlane::Xz => (&["y0", "z0"], &["y1", "z1"]),
                    mmcad_core::primitives::SketchPlane::Yz => (&["x0", "z0"], &["x1", "z1"]),
                };
                let pick_bound = |idx: usize, keys: &[&str]| -> Result<Option<f64>, String> {
                    for &k in keys {
                        if let Some(v) = kw.get(k) {
                            return Ok(Some(v.as_num(&ctx)?));
                        }
                    }
                    pos.get(idx).map(|v| v.as_num(&ctx)).transpose()
                };
                let h_opt = kw
                    .get("h")
                    .or_else(|| kw.get("height"))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let center_flag = match kw.get("center") {
                    Some(Val::Bool(b)) => *b,
                    _ => false,
                };
                let lo_opt = pick_bound(1, lo_keys)?;
                let hi_opt = pick_bound(2, hi_keys)?;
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
                let bevel_req = kw.get("bevel").or_else(|| kw.get("mode"));
                let use_bevel_mode = match bevel_req {
                    None => None,
                    Some(Val::Bool(false)) => None,
                    Some(Val::Bool(true)) => Some(mmcad_core::primitives::BevelExtrudeMode::Hex),
                    Some(v) => Some(
                        mmcad_core::primitives::BevelExtrudeMode::parse(v.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    ),
                };
                if let Some(mode) = use_bevel_mode {
                    if kw.contains_key("holes") {
                        return Err(format!("{ctx}: bevel extrude does not support holes= yet"));
                    }
                    let angle_deg = kw
                        .get("angle")
                        .or_else(|| kw.get("slope"))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?;
                    let dir = parse_dir_2d(kw.get("dir"), &ctx)?;
                    let spread_deg = kw
                        .get("spread")
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(75.0);
                    let edge_thickness = kw
                        .get("edge")
                        .or_else(|| kw.get("edge_thickness"))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(0.0);
                    let params = mmcad_core::primitives::BevelExtrudeParams {
                        z0: w0,
                        z1: w1,
                        mode,
                        angle_deg,
                        dir,
                        spread_deg,
                        edge_thickness,
                    };
                    let mut m = mmcad_core::primitives::make_bevel_extrude_2d(&pts, &params, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    if plane != mmcad_core::primitives::SketchPlane::Xy {
                        mmcad_core::curves::remap_mesh_plane(&mut m, plane);
                    }
                    apply_optional_crease(&mut m, kw.get("crease"), Some(28.0), &ctx)?;
                    m
                } else {
                    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();
                    if let Some(holes_v) = kw.get("holes") {
                        if let Val::List(items) = holes_v {
                            for h in items {
                                holes.push(h.as_vec2_list(&ctx)?);
                            }
                        } else {
                            return Err(format!("{ctx}: holes must be list of 2D polygons"));
                        }
                    }
                    let mut m = mmcad_core::curves::make_extrude_2d_on_plane(&pts, &holes, w0, w1, plane, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    apply_optional_crease(&mut m, kw.get("crease"), None, &ctx)?;
                    m
                }
            }
            "bevel_extrude" | "ridge_extrude" => {
                check_max_pos(&pos, 5, &ctx)?;
                let pts = pick_arg(&pos, &kw, 0, &["points", "pts"], &ctx)?
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec2_list(&ctx)?;
                let z0 = get_num(1, "z0", Some(-0.05))?;
                let default_z1 = if kw.contains_key("z0") && !kw.contains_key("z1") && pos.get(2).is_none() {
                    z0 + 0.1
                } else {
                    0.05
                };
                let z1 = get_num(2, "z1", Some(default_z1))?;
                let mode_val = kw.get("mode").or_else(|| kw.get("bevel")).or_else(|| pos.get(3));
                let mode = if let Some(mv) = mode_val {
                    mmcad_core::primitives::BevelExtrudeMode::parse(mv.as_str(&ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    mmcad_core::primitives::BevelExtrudeMode::Diamond
                };
                let angle_deg = kw
                    .get("angle")
                    .or_else(|| kw.get("slope"))
                    .or_else(|| pos.get(4))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let dir = parse_dir_2d(kw.get("dir"), &ctx)?;
                let spread_deg = kw
                    .get("spread")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(75.0);
                let edge_thickness = kw
                    .get("edge")
                    .or_else(|| kw.get("edge_thickness"))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let params = mmcad_core::primitives::BevelExtrudeParams {
                    z0,
                    z1,
                    mode,
                    angle_deg,
                    dir,
                    spread_deg,
                    edge_thickness,
                };
                let mut m = mmcad_core::primitives::make_bevel_extrude_2d(&pts, &params, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                apply_optional_crease(&mut m, kw.get("crease"), Some(28.0), &ctx)?;
                m
            }
            "pipe" | "hollow_cyl" => {
                check_max_pos(&pos, 5, &ctx)?;
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs = crate::parse_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "pipe", "segs", segs, 6, 128);
                let mut m = mmcad_core::primitives::make_pipe(r_out, r_in, h, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(ax_val) = pick_arg(&pos, &kw, 4, &["axis"], &ctx)? {
                    match parse_axis_xyz(ax_val, &ctx)? {
                        'x' => m.rotate_deg(0.0, 90.0, 0.0),
                        'y' => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "loft" => {
                check_max_pos(&pos, 2, &ctx)?;
                let secs_val = pick_arg(&pos, &kw, 0, &["sections", "profiles"], &ctx)?
                    .ok_or(format!("{ctx}: missing sections [(z, [(x,y),...]), ...]"))?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(&ctx)?;
                                let poly = pair[1].as_vec2_list(&ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return Err(format!("{ctx}: each loft section must be (z, [(x,y), ...])"));
                    }
                } else {
                    return Err(format!("{ctx}: sections must be a list"));
                }
                let segs = crate::parse_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "loft", "segs", segs, 8, 128);
                mmcad_core::primitives::make_loft(&sections, segs, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "loft3d" => {
                check_max_pos(&pos, 6, &ctx)?;
                let secs_val = pick_arg(&pos, &kw, 0, &["sections", "profiles", "loops"], &ctx)?
                    .ok_or(format!("{ctx}: missing sections"))?;
                let Val::List(items) = secs_val else {
                    return Err(format!("{ctx}: sections must be a list"));
                };
                let mut sections = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(tup) if tup.len() == 2 && matches!(tup[0], Val::Frame(_)) => {
                            let Val::Frame(ref f) = tup[0] else { unreachable!() };
                            let poly = tup[1].as_vec2_list(&ctx)?;
                            let def_f = mmcad_core::nature::Frame::from_origin_normal_yaw(
                                f.origin, f.normal, 0.0, f.scale,
                            );
                            let explicit_roll = (f.tangent - def_f.tangent).len_sq() > 1e-12;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Framed2d {
                                frame: **f,
                                explicit_roll,
                                profile: poly,
                            });
                        }
                        Val::List(tup)
                            if tup.len() == 3
                                && matches!(tup[0], Val::List(_))
                                && matches!(tup[1], Val::List(_))
                                && matches!(tup[2], Val::List(ref p) if !p.is_empty() && matches!(p[0], Val::List(_))) =>
                        {
                            let origin = tup[0].as_vec3(&ctx)?;
                            let tangent = tup[1].as_vec3(&ctx)?;
                            let poly = tup[2].as_vec2_list(&ctx)?;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Tangent2d {
                                origin,
                                tangent,
                                profile: poly,
                            });
                        }
                        _ => {
                            let loop_pts = it.as_vec3_list(&ctx)?;
                            sections.push(mmcad_core::primitives::Loft3dSectionInput::Loop3d(loop_pts));
                        }
                    }
                }
                let segs = crate::parse_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "loft3d", "segs", segs, 3, 128);
                let closed = kw
                    .get("closed")
                    .or_else(|| pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let subdiv_v = kw
                    .get("subdiv")
                    .or_else(|| pos.get(3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let subdiv = crate::parse_count(subdiv_v, "subdiv", 0, &ctx)?;
                warn_if_clamped(self.scene, "loft3d", "subdiv", subdiv, 0, 16);
                let sharp_corners = kw
                    .get("sharp_corners")
                    .or_else(|| pos.get(4))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let crease_angle = kw
                    .get("crease_angle")
                    .or_else(|| pos.get(5))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(35.0);
                mmcad_core::primitives::make_loft3d_ex(
                    &sections,
                    segs,
                    closed,
                    subdiv,
                    sharp_corners,
                    crease_angle,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "thread" | "helix" => {
                check_max_pos(&pos, 5, &ctx)?;
                let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r"], None)?;
                let r_maj = get_num_any(1, &["r_major", "r_maj", "r_out"], Some(r_min * 1.15))?;
                let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                let turns = get_num_any(3, &["turns", "n"], Some(4.0))?;
                let segs = crate::parse_count(get_num_any(4, &["segs", "segments"], Some(28.0))?, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "thread", "segs", segs, 12, 96);
                mmcad_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "gear" => {
                if pos.len() > 6 {
                    return Err(format!(
                        "{ctx}: expected at most 6 positional arguments, got {}",
                        pos.len()
                    ));
                }
                let teeth = crate::parse_count(get_num_any(0, &["teeth", "z"], None)?, "teeth", 4, &ctx)?;
                let module = get_num_any(1, &["module", "m", "mod"], Some(1.0))?;
                let h = get_num_any(2, &["h", "height", "thickness", "width"], Some(1.0))?;
                let pa = get_num_any(3, &["pressure_angle", "alpha", "pa"], Some(20.0))?;
                let bore = get_num_any(4, &["bore", "d_bore", "hole"], Some(0.0))?;
                let backlash = get_num_any(5, &["backlash"], Some(0.0))?;
                mmcad_core::primitives::make_gear(teeth, module, h, pa, bore, backlash, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sweep" => {
                check_max_pos(&pos, 2, &ctx)?;
                let prof = pick_arg(&pos, &kw, 0, &["profile"], &ctx)?
                    .ok_or(format!("{ctx}: missing 2D profile"))?
                    .as_vec2_list(&ctx)?;
                let path = pick_arg(&pos, &kw, 1, &["path"], &ctx)?
                    .ok_or(format!("{ctx}: missing 3D path"))?
                    .as_vec3_list(&ctx)?;
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                let scale_end = kw.get("scale_end").or_else(|| kw.get("taper")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let twist_deg = kw.get("twist").or_else(|| kw.get("twist_deg")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                if (scale_end - 1.0).abs() > 1e-6 || twist_deg.abs() > 1e-6 {
                    mmcad_core::curves::make_sweep_advanced(&prof, &path, scale_end, twist_deg, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    mmcad_core::primitives::make_sweep(&prof, &path, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "strand" => {
                if pos.len() > 8 {
                    return Err(format!("{ctx}: expected at most 8 positional arguments, got {}", pos.len()));
                }
                let path_val = {
                    let mut found = None;
                    for k in ["path", "points", "pts"] {
                        if let Some(v) = kw.get(k) {
                            if !pos.is_empty() {
                                return Err(format!("{ctx}: duplicate argument '{k}'"));
                            }
                            found = Some(v);
                            break;
                        }
                    }
                    found.or_else(|| pos.first()).ok_or(format!("{ctx}: missing path"))?
                };
                let path = path_val.as_vec3_list(&ctx)?;
                let n = path.len();
                if n < 2 {
                    return Err(format!("{ctx}: strand requires at least 2 path points"));
                }
                let pick_opt = |idx: usize, keys: &[&str]| -> Result<Option<&Val>, String> {
                    for &k in keys {
                        if let Some(v) = kw.get(k) {
                            if idx < pos.len() {
                                return Err(format!("{ctx}: duplicate argument '{k}'"));
                            }
                            return Ok(Some(v));
                        }
                    }
                    Ok(pos.get(idx))
                };
                let parse_scalar_or_vec = |v: &Val, label: &str| -> Result<(Option<f64>, Vec<f64>), String> {
                    match v {
                        Val::Num(x) => {
                            if !x.is_finite() {
                                return Err(format!("{ctx}: {label} must be finite"));
                            }
                            Ok((Some(*x), vec![*x; n]))
                        }
                        Val::List(items) => {
                            let mut out = Vec::with_capacity(items.len());
                            for it in items {
                                out.push(it.as_num(&ctx)?);
                            }
                            if out.len() != n {
                                return Err(format!(
                                    "{ctx}: strand {label} length ({}) must match path length ({n})",
                                    out.len()
                                ));
                            }
                            Ok((None, out))
                        }
                        _ => Err(format!("{ctx}: {label} must be a number or list of numbers")),
                    }
                };
                let width_opt = pick_opt(1, &["width", "w"])?;
                let thick_opt = pick_opt(2, &["thick", "t", "thickness"])?;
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
                            if w_scalar.is_some() && (ts[0] <= 1e-7 || ts[n - 1] <= 1e-7) {
                                let w0 = w_scalar.unwrap();
                                let t_max = ts.iter().copied().fold(0.0f64, f64::max);
                                if t_max > 1e-7 {
                                    widths = ts.iter().map(|&t| w0 * (t / t_max)).collect();
                                }
                            }
                            ts
                        }
                    }
                };
                let normal_opt: Option<Vec<Vec3>> = match pick_opt(3, &["normal"])? {
                    None => None,
                    Some(Val::Frame(f)) => Some(vec![f.normal; n]),
                    Some(Val::Frames(fs)) => {
                        if fs.len() != n {
                            return Err(format!(
                                "{ctx}: strand normal length ({}) must match path length ({n})",
                                fs.len()
                            ));
                        }
                        Some(fs.iter().map(|f| f.normal).collect())
                    }
                    Some(Val::List(items)) if items.len() == 3 && matches!(items[0], Val::Num(_)) => {
                        let v = Val::List(items.clone()).as_vec3(&ctx)?;
                        Some(vec![v; n])
                    }
                    Some(v) => {
                        let ns = v.as_vec3_list(&ctx)?;
                        if ns.len() != n {
                            return Err(format!(
                                "{ctx}: strand normal length ({}) must match path length ({n})",
                                ns.len()
                            ));
                        }
                        Some(ns)
                    }
                };
                let twists = match pick_opt(4, &["twist", "twist_deg"])? {
                    None => vec![0.0; n],
                    Some(Val::Num(deg)) => {
                        if !deg.is_finite() {
                            return Err(format!("{ctx}: twist must be finite"));
                        }
                        let denom = (n - 1) as f64;
                        (0..n).map(|i| *deg * (i as f64) / denom).collect()
                    }
                    Some(v) => parse_scalar_or_vec(v, "twist")?.1,
                };
                let segs_v = match pick_opt(5, &["segs", "segments"])? {
                    Some(v) => v.as_num(&ctx)?,
                    None => 8.0,
                };
                let segs = crate::parse_count(segs_v, "segs", 3, &ctx)?;
                warn_if_clamped(self.scene, "strand", "segs", segs, 3, 64);
                let blunt = match pick_opt(6, &["blunt"])? {
                    Some(v) => v.as_bool(&ctx)?,
                    None => false,
                };
                let subdiv_v = match pick_opt(7, &["subdiv"])? {
                    Some(v) => v.as_num(&ctx)?,
                    None => 2.0,
                };
                let subdiv = crate::parse_count(subdiv_v, "subdiv", 0, &ctx)?;
                warn_if_clamped(self.scene, "strand", "subdiv", subdiv, 0, 16);
                let band_attr = kw
                    .get("band_attr")
                    .or_else(|| kw.get("attr"))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                let band_id = kw
                    .get("band_id")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0) as f32;
                let sp = mmcad_core::primitives::StrandParams {
                    path: &path,
                    width: &widths,
                    thick: &thicks,
                    normal: normal_opt.as_deref(),
                    twist_deg: &twists,
                    segs,
                    blunt,
                    subdiv,
                };
                mmcad_core::primitives::make_strand_with_band(&sp, band_attr, band_id, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "text3d" | "text" => {
                check_max_pos(&pos, 3, &ctx)?;
                let txt = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["text"], &ctx)?
                        .ok_or(format!("{ctx}: missing text string"))?
                        .as_str(&ctx)?,
                    "text",
                    &ctx,
                )?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                mmcad_core::primitives::make_text_3d(txt, h, d, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "load" | "import" => {
                check_max_pos(&pos, 2, &ctx)?;
                let path_or_key = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["path", "file"], &ctx)?
                        .ok_or(format!("{ctx}: missing path/asset string"))?
                        .as_str(&ctx)?,
                    "path",
                    &ctx,
                )?;
                let yup = pick_arg(&pos, &kw, 1, &["yup"], &ctx)?
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?;
                self.scene
                    .load_asset_mesh_with_opts(path_or_key, yup)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "hull" | "branches" | "tufts" => self.eval_nature_mesh_call(name, &pos, &kw, op_id, &ctx)?,
            _ => return Err(format!("{ctx}: unknown function '{name}'")),
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = kw.get("rot").or_else(|| kw.get("rotate")) {
            let rv = rot.as_vec3(&ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
        }
        if name != "arc_tube" {
            let at_val = kw.get("at").or_else(|| {
                kw.get("center").filter(|v| !(name == "extrude2d" && matches!(v, Val::Bool(_))))
            });
            if let Some(at) = at_val {
                let pts = at.as_vec3_list(&ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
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
                            combined = mmcad_core::boolean::boolean_op(&combined, &inst, BoolOp::Union, None, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))?;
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
                let z0 = z0v.as_num(&ctx)?;
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
                }
            }
        }
        Ok(Val::Mesh(Arc::new(mesh)))
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn apply_pipe_val(
        &mut self,
        cur: Val,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}, col {col}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        let op_id = self.scene.next_op();
        match op_name {
            "fillet2d" | "fillet_2d" => {
                check_max_pos(&pos, 1, &ctx)?;
                return eval_fillet2d_val(self.scene, &cur, pos.first(), &kw, &ctx);
            }
            "connected" => {
                check_max_pos(&pos, 1, &ctx)?;
                let tol = pick_arg(&pos, &kw, 0, &["tol"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1e-3);
                return self.eval_connected_op(Some(&cur), tol, &ctx);
            }
            "grounded" => {
                check_max_pos(&pos, 2, &ctx)?;
                let z_plane = pick_arg(&pos, &kw, 0, &["z", "z_plane"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let tol = pick_arg(&pos, &kw, 1, &["tol"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1e-3);
                return self.eval_grounded_op(Some(&cur), z_plane, tol, &ctx);
            }
            "wall_around_hole" => {
                check_max_pos(&pos, 1, &ctx)?;
                return self.eval_hole_wall_op(&cur, pos.first(), &kw, &ctx);
            }
            "pivot" => {
                let p = parse_pivot_vec3(&pos, &kw, &ctx)?;
                let mut m = cur.as_mesh(&ctx)?;
                m.pivot = Some(p);
                return Ok(Val::Mesh(Arc::new(m)));
            }
            "socket" | "marker" => {
                let (sname, anchor) = parse_socket_anchor(&pos, &kw, &ctx)?;
                return match cur {
                    Val::Inst(mut iv) => {
                        mmcad_core::mesh::sockets_insert(&mut iv.extra_sockets, sname, anchor);
                        Ok(Val::Inst(iv))
                    }
                    other => {
                        let mut m = other.as_mesh(&ctx)?;
                        mmcad_core::mesh::sockets_insert(&mut m.sockets, sname, anchor);
                        Ok(Val::Mesh(Arc::new(m)))
                    }
                };
            }
            "extras" | "node_extras" => {
                let kv_json = parse_extras_map(&kw, &ctx)?;
                return match cur {
                    Val::Inst(mut iv) => {
                        mmcad_core::mesh::extras_extend(&mut iv.node_extras, &kv_json);
                        Ok(Val::Inst(iv))
                    }
                    other => {
                        let mut m = other.as_mesh(&ctx)?;
                        mmcad_core::mesh::extras_extend(&mut m.node_extras, &kv_json);
                        Ok(Val::Mesh(Arc::new(m)))
                    }
                };
            }
            "mat_extras" => {
                let kv_json = parse_extras_map(&kw, &ctx)?;
                let mut m = cur.as_mesh(&ctx)?;
                if m.materials.is_empty() {
                    m.materials.push(mmcad_core::Material::default());
                }
                for mat in &mut m.materials {
                    mmcad_core::mesh::extras_extend(&mut mat.extras, &kv_json);
                }
                return Ok(Val::Mesh(Arc::new(m)));
            }
            "move" | "translate" if matches!(cur, Val::Inst(_)) => {
                let Val::Inst(mut iv) = cur else { unreachable!() };
                let d = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                iv.translation += d;
                let mut baked = (*iv.baked).clone();
                baked.translate(d);
                iv.baked = Arc::new(baked);
                return Ok(Val::Inst(iv));
            }
            "rot" | "rotate" if matches!(cur, Val::Inst(_)) => {
                let Val::Inst(mut iv) = cur else { unreachable!() };
                let rv = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                iv.rotation_deg += rv;
                let mut baked = (*iv.proto).clone();
                baked.scale(iv.scale);
                baked.rotate_deg(iv.rotation_deg.x, iv.rotation_deg.y, iv.rotation_deg.z);
                baked.translate(iv.translation);
                iv.baked = Arc::new(baked);
                return Ok(Val::Inst(iv));
            }
            "scale" if matches!(cur, Val::Inst(_)) => {
                let Val::Inst(mut iv) = cur else { unreachable!() };
                let sv = if pos.len() == 1 {
                    match &pos[0] {
                        Val::Num(n) => Vec3::splat(*n),
                        _ => pos[0].as_vec3(&ctx)?,
                    }
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0),
                    )
                };
                iv.scale = Vec3::new(iv.scale.x * sv.x, iv.scale.y * sv.y, iv.scale.z * sv.z);
                let mut baked = (*iv.proto).clone();
                baked.scale(iv.scale);
                baked.rotate_deg(iv.rotation_deg.x, iv.rotation_deg.y, iv.rotation_deg.z);
                baked.translate(iv.translation);
                iv.baked = Arc::new(baked);
                return Ok(Val::Inst(iv));
            }
            "tips" => {
                check_max_pos(&pos, 0, &ctx)?;
                let m = cur.as_mesh(&ctx)?;
                Ok(Val::Frames(m.tip_frames))
            }
            "scatter" => {
                check_max_pos(&pos, 3, &ctx)?;
                let m = cur.as_mesh(&ctx)?;
                let cnt_v = pick_arg(&pos, &kw, 0, &["count", "n"], &ctx)?
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(24.0);
                let cnt = crate::parse_count(cnt_v, "count", 1, &ctx)?;
                let min_dist = pick_arg(&pos, &kw, 1, &["min_dist"], &ctx)?
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let seed = pick_arg(&pos, &kw, 2, &["seed"], &ctx)?
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let frames = mmcad_core::nature::scatter_mesh(
                    &m,
                    cnt,
                    min_dist,
                    mmcad_core::nature::seed_u64(seed),
                ).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(Val::Frames(frames))
            }
            "filter" => {
                check_max_pos(&pos, 0, &ctx)?;
                let frames = cur.as_frames(&ctx)?;
                let min_nz_slope = kw.get("max_slope")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .map(|deg| mmcad_core::det_math::cos(mmcad_core::det_math::to_radians(deg.clamp(0.0, 180.0))));
                let min_nz = kw.get("min_normal_z")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .or(min_nz_slope);
                let max_nz = kw.get("max_normal_z").map(|v| v.as_num(&ctx)).transpose()?;
                let min_z = kw.get("min_z").map(|v| v.as_num(&ctx)).transpose()?;
                let max_z = kw.get("max_z").map(|v| v.as_num(&ctx)).transpose()?;
                let limit = kw.get("limit")
                    .map(|v| v.as_num(&ctx).and_then(|x| crate::parse_count(x, "limit", 0, &ctx)))
                    .transpose()?;
                Ok(Val::Frames(mmcad_core::nature::filter_frames(
                    &frames, min_nz, max_nz, min_z, max_z, limit,
                )))
            }
            "offset" => {
                check_max_pos(&pos, 1, &ctx)?;
                let frames = cur.as_frames(&ctx)?;
                let (dist, delta) = if let Some(dv) = kw.get("delta") {
                    (kw.get("dist").or_else(|| kw.get("d")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0), Some(dv.as_vec3(&ctx)?))
                } else if let Some(Val::List(_)) = pos.first() {
                    (0.0, Some(pos[0].as_vec3(&ctx)?))
                } else {
                    let d = kw.get("dist").or_else(|| kw.get("d")).or_else(|| pos.first())
                        .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                    (d, None)
                };
                Ok(Val::Frames(mmcad_core::nature::offset_frames(&frames, dist, delta)))
            }
            "jitter" => {
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let s_u64 = mmcad_core::nature::seed_u64(seed);
                match cur {
                    Val::Frames(_) | Val::Frame(_) => {
                        let frames = cur.as_frames(&ctx)?;
                        let pos_v = match kw.get("pos").or_else(|| kw.get("spread")).or_else(|| pos.first()) {
                            Some(Val::List(_)) => kw.get("pos").or_else(|| kw.get("spread")).or_else(|| pos.first()).unwrap().as_vec3(&ctx)?,
                            Some(v) => Vec3::splat(v.as_num(&ctx)?),
                            None => Vec3::ZERO,
                        };
                        let angle = kw.get("angle").or_else(|| kw.get("yaw")).or_else(|| pos.get(1))
                            .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                        let scale_sp = kw.get("scale").or_else(|| pos.get(2))
                            .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                        Ok(Val::Frames(mmcad_core::nature::jitter_frames(&frames, pos_v, angle, scale_sp, s_u64)))
                    }
                    Val::Num(base) => {
                        let spread = kw.get("spread").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.1);
                        let idx = kw.get("index").or_else(|| kw.get("i")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0).round() as i64;
                        Ok(Val::Num(mmcad_core::nature::vary(base, spread, idx, s_u64)))
                    }
                    Val::List(ref items) if items.len() == 3 && matches!(items[0], Val::Num(_)) => {
                        let p = cur.as_vec3(&ctx)?;
                        let spread = match kw.get("spread").or_else(|| kw.get("pos")).or_else(|| pos.first()) {
                            Some(Val::List(_)) => kw.get("spread").or_else(|| kw.get("pos")).or_else(|| pos.first()).unwrap().as_vec3(&ctx)?,
                            Some(v) => Vec3::splat(v.as_num(&ctx)?),
                            None => Vec3::splat(0.1),
                        };
                        let idx = kw.get("index").or_else(|| kw.get("i")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0).round() as i64;
                        let j = mmcad_core::nature::jitter_vec3(p, spread, idx, s_u64);
                        Ok(Val::List(vec![Val::Num(j.x), Val::Num(j.y), Val::Num(j.z)]))
                    }
                    Val::List(_) => {
                        let pts = cur.as_vec3_list(&ctx)?;
                        let spread = match kw.get("spread").or_else(|| kw.get("pos")).or_else(|| pos.first()) {
                            Some(Val::List(_)) => kw.get("spread").or_else(|| kw.get("pos")).or_else(|| pos.first()).unwrap().as_vec3(&ctx)?,
                            Some(v) => Vec3::splat(v.as_num(&ctx)?),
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
                        let spread = kw.get("spread").or_else(|| kw.get("pos")).or_else(|| pos.first())
                            .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.05);
                        let pin_bottom = kw.get("pin_bottom").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                        let field = mmcad_core::nature::NoiseField::new(
                            mmcad_core::nature::NoiseKind::Fbm,
                            2.4,
                            3,
                            1.0,
                            Vec3::X,
                            s_u64,
                        );
                        let out = mmcad_core::nature::displace_mesh(&m, &field, spread, None, None, None, pin_bottom, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        Ok(Val::Mesh(Arc::new(out)))
                    }
                    _ => Err(format!("{ctx}: jitter requires number, point(s), Frame(s), or mesh")),
                }
            }
            "snap" => {
                check_max_pos(&pos, 3, &ctx)?;
                let target = pick_arg(&pos, &kw, 0, &["target"], &ctx)?
                    .ok_or(format!("{ctx}: missing target mesh"))?.as_mesh(&ctx)?;
                let offset = pick_arg(&pos, &kw, 1, &["offset"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                match cur {
                    Val::Mesh(prop) => {
                        let upright = kw.get("upright").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                        let z_min = kw.get("z_min").map(|v| v.as_num(&ctx)).transpose()?;
                        let xy = match kw.get("at") {
                            Some(Val::List(v)) if v.len() >= 2 => {
                                Some((v[0].as_num(&ctx)?, v[1].as_num(&ctx)?))
                            }
                            Some(Val::Frame(f)) => Some((f.origin.x, f.origin.y)),
                            Some(_) => {
                                return Err(format!("{ctx}: at expects (x, y), (x, y, z), or Frame"));
                            }
                            None => None,
                        };
                        let out = mmcad_core::nature::snap_mesh_to_target(&prop, &target, xy, offset, upright, z_min)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        Ok(Val::Mesh(Arc::new(out)))
                    }
                    _ => {
                        let frames = cur.as_frames(&ctx)?;
                        let pts: Vec<Vec3> = frames.iter().map(|f| f.origin).collect();
                        Ok(Val::Frames(mmcad_core::nature::snap_points_to_mesh(&target, &pts, offset)))
                    }
                }
            }
            "inst" => {
                match cur {
                    Val::Mesh(a) => self.eval_inst_val(a, Vec3::ZERO, Vec3::ZERO, Vec3::splat(1.0), &[], &[], &pos, &kw, &ctx),
                    Val::Inst(iv) => self.eval_inst_val(iv.proto, iv.translation, iv.rotation_deg, iv.scale, &iv.node_extras, &iv.extra_sockets, &pos, &kw, &ctx),
                    _ => Err(format!("{ctx}: expected mesh prototype")),
                }
            }
            "place" => {
                let (prop, frames) = match cur {
                    Val::Mesh(m) => {
                        let fr_v = kw.get("frames").or_else(|| kw.get("at")).or_else(|| pos.first())
                            .ok_or(format!("{ctx}: missing frames or points"))?;
                        ((*m).clone(), fr_v.as_frames(&ctx)?)
                    }
                    _ => {
                        let fr = cur.as_frames(&ctx)?;
                        let pr = kw.get("prop").or_else(|| pos.first())
                            .ok_or(format!("{ctx}: missing prop mesh"))?.as_mesh(&ctx)?;
                        (pr, fr)
                    }
                };
                let offset = kw.get("offset").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let upright = kw.get("upright").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let scale_var = kw.get("scale_var").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let scale_by_frame = kw.get("scale_by_frame").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                let yaw_jitter = kw.get("yaw_jitter").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                let z_min = kw.get("z_min").map(|v| v.as_num(&ctx)).transpose()?;
                let union_all = kw.get("union").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let out = mmcad_core::nature::place_on_frames(
                    &prop,
                    &frames,
                    offset,
                    upright,
                    scale_var,
                    scale_by_frame,
                    yaw_jitter,
                    z_min,
                    union_all,
                    mmcad_core::nature::seed_u64(seed),
                    op_id,
                ).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            _ => {
                let base = cur.as_mesh(&format!("line {line}, col {col}: pipe into '{op_name}'"))?;
                let next_mesh = self.apply_pipe_op(base, op_name, pos, kw, line, col)?;
                Ok(Val::Mesh(Arc::new(next_mesh)))
            }
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_connected_op(&mut self, target: Option<&Val>, tol: f64, ctx: &str) -> Result<Val, String> {
        let meshes = self.resolve_predicate_meshes(target, ctx)?;
        let rep = mmcad_core::spatial::check_connected(&meshes, tol).map_err(|e| format!("{ctx}: {e}"))?;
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_grounded_op(&mut self, target: Option<&Val>, z_plane: f64, tol: f64, ctx: &str) -> Result<Val, String> {
        let meshes = self.resolve_predicate_meshes(target, ctx)?;
        let rep = mmcad_core::spatial::check_grounded(&meshes, z_plane, tol).map_err(|e| format!("{ctx}: {e}"))?;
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_hole_wall_op(
        &mut self,
        part_v: &Val,
        sel_pos: Option<&Val>,
        kw: &HashMap<String, Val>,
        ctx: &str,
    ) -> Result<Val, String> {
        let mesh = part_v.as_mesh(ctx)?;
        let (sel_opt, pt_opt) = parse_hole_query_args(sel_pos, kw, ctx)?;
        let rep = mmcad_core::spatial::wall_around_hole(&mesh, sel_opt.as_deref(), pt_opt)
            .map_err(|e| format!("{ctx}: {e}"))?;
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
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
        ctx: &str,
    ) -> Result<Val, String> {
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
            return Err(format!(
                "{ctx}: scale requires finite non-zero axes (sx={}, sy={}, sz={})",
                scale.x, scale.y, scale.z
            ));
        }
        let rot = if let Some(rv) = kw.get("rot").or_else(|| kw.get("rotate")) {
            base_rotation_deg + rv.as_vec3(ctx)?
        } else {
            base_rotation_deg
        };
        let z0_opt = kw.get("z0").map(|v| v.as_num(ctx)).transpose()?;

        let mut base_scaled_rot = (*proto).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            base_scaled_rot.scale(scale);
        }
        if rot.len_sq() > 1e-12 {
            base_scaled_rot.rotate_deg(rot.x, rot.y, rot.z);
        }
        let base_bb = base_scaled_rot.aabb();
        let z0_shift = match z0_opt {
            Some(z0) if base_bb.is_valid() => Some(z0 - base_bb.min.z),
            _ => None,
        };

        let at_val = kw.get("at").or_else(|| kw.get("center")).or_else(|| kw.get("frames")).or_else(|| pos.first());
        let translations = match at_val {
            Some(v) => v.as_vec3_list(ctx)?,
            None => vec![Vec3::ZERO],
        };
        if translations.is_empty() {
            return Err(format!("{ctx}: empty placement list"));
        }
        if translations.len() > MAX_BATCH_POINTS {
            return Err(format!(
                "{ctx}: placement count {} exceeds limit ({MAX_BATCH_POINTS})",
                translations.len()
            ));
        }

        let make_one = |tr_delta: Vec3| -> InstVal {
            let mut tr = base_translation + tr_delta;
            if let Some(dz) = z0_shift {
                tr.z = dz;
            }
            let mut baked = base_scaled_rot.clone();
            if tr.len_sq() > 1e-12 {
                baked.translate(tr);
            }
            InstVal {
                proto: Arc::clone(&proto),
                translation: tr,
                rotation_deg: rot,
                scale,
                baked: Arc::new(baked),
                node_extras: base_extras.to_vec(),
                extra_sockets: base_sockets.to_vec(),
            }
        };

        if translations.len() == 1 {
            Ok(Val::Inst(Box::new(make_one(translations[0]))))
        } else {
            Ok(Val::List(
                translations
                    .into_iter()
                    .map(|tr| Val::Inst(Box::new(make_one(tr))))
                    .collect(),
            ))
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_join_meshes(
        &mut self,
        first: Option<PolyMesh>,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &str,
    ) -> Result<PolyMesh, String> {
        let mut others: Vec<PolyMesh> = Vec::new();
        if let Some(pv) = kw.get("parts") {
            self.mark_consumed_val(pv);
            others.extend(pv.as_mesh_list(ctx)?);
        } else if pos.len() == 1 && matches!(pos[0], Val::List(_)) {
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
            return Err(format!("{ctx}: missing mesh or list to join"));
        }
        let mut all = Vec::with_capacity(usize::from(first.is_some()) + others.len());
        if let Some(base) = first {
            all.push(base);
        }
        if let Some(at_v) = kw.get("at") {
            let pts = at_v.as_vec3_list(ctx)?;
            if pts.len() > MAX_BATCH_POINTS {
                return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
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
        PolyMesh::join_meshes(&all).map_err(|e| format!("{ctx}: {e}"))
    }

    #[inline(never)]
    fn apply_pipe_op(
        &mut self,
        mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
    ) -> Result<PolyMesh, String> {
        let intents = mesh.intents.clone();
        let allow_overlap = mesh.allow_overlap;
        let inverted_shell = mesh.inverted_shell;
        let mut out = self.apply_pipe_op_inner(mesh, op_name, pos, kw, line, col)?;
        if op_name != "remesh" {
            out.allow_overlap |= allow_overlap;
            out.inverted_shell |= inverted_shell;
        }
        for s in &intents {
            out.add_intent(s);
        }
        Ok(out)
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn apply_pipe_op_inner(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
    ) -> Result<PolyMesh, String> {
        let ctx = format!("line {line}, col {col}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        let op_id = self.scene.next_op();
        match op_name {
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" => {
                let kind = match op_name {
                    "add" | "union" => BoolOp::Union,
                    "intersect" => BoolOp::Intersect,
                    _ => BoolOp::Difference,
                };
                let operand = pos
                    .first()
                    .or_else(|| kw.get("other"))
                    .ok_or(format!("{ctx}: missing operand"))?;
                self.mark_consumed_val(operand);
                let b_tag = if kind == BoolOp::Difference {
                    match kw.get("tag") {
                        Some(v) => Some(require_non_empty(v.as_str(&ctx)?, "tag", &ctx)?),
                        None => None,
                    }
                } else {
                    None
                };
                if matches!(operand, Val::List(_)) {
                    if kw.contains_key("at") {
                        return Err(format!("{ctx}: solid list operand cannot be combined with at="));
                    }
                    let tools = operand.as_mesh_list(&ctx)?;
                    mesh = if kind == BoolOp::Intersect {
                        for t in &tools {
                            mesh = mmcad_core::boolean::boolean_op(&mesh, t, kind, b_tag, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                        }
                        mesh
                    } else {
                        mmcad_core::boolean::boolean_batch(&mesh, &tools, kind, b_tag, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))?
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
                let other_mesh = operand.as_mesh(&ctx)?;
                let union_intents = if kind == BoolOp::Union {
                    other_mesh.intents.clone()
                } else {
                    Vec::new()
                };
                let placements = if let Some(at) = kw.get("at") {
                    let pts = at.as_vec3_list(&ctx)?;
                    if pts.len() > MAX_BATCH_POINTS {
                        return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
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
                    mesh = mmcad_core::boolean::boolean_batch(&mesh, &tools, kind, b_tag, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                } else if let Some(&p) = placements.first() {
                    let mut inst = other_mesh;
                    if p.len_sq() > 1e-12 {
                        inst.translate(p);
                    }
                    mesh = mmcad_core::boolean::boolean_op(&mesh, &inst, kind, b_tag, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
                for s in &union_intents {
                    mesh.add_intent(s);
                }
                Ok(mesh)
            }
            "bevel" => {
                check_max_pos(&pos, 3, &ctx)?;
                let sel_s = pick_arg(&pos, &kw, 0, &["edges"], &ctx)?.ok_or(format!("{ctx}: missing edges selector"))?.as_str(&ctx)?;
                let sel = EdgeSelector::parse_simple(require_non_empty(sel_s, "edges", &ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
                let w = pick_arg(&pos, &kw, 1, &["w", "width", "r", "radius"], &ctx)?
                    .ok_or(format!("{ctx}: missing width"))?
                    .as_num(&ctx)?;
                let segs_v = pick_arg(&pos, &kw, 2, &["segs", "segments"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let segs = crate::parse_count(segs_v, "segs", 1, &ctx)?;
                warn_if_clamped(self.scene, "bevel", "segs", segs, 1, 8);
                let angle_deg = kw.get("angle").or_else(|| kw.get("slope")).map(|v| v.as_num(&ctx)).transpose()?;
                mmcad_core::ops::bevel_edges_with_angle(&mesh, &sel, w, segs, angle_deg, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "shell" => {
                check_max_pos(&pos, 2, &ctx)?;
                let t = pick_arg(&pos, &kw, 0, &["t", "thickness", "wall"], &ctx)?
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let open_top = pick_arg(&pos, &kw, 1, &["open_top"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mmcad_core::ops::shell_solid(&mesh, t, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "extrude" => {
                check_max_pos(&pos, 2, &ctx)?;
                let sel_s = pick_arg(&pos, &kw, 0, &["faces"], &ctx)?.ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(require_non_empty(sel_s, "faces", &ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
                let dist = pick_arg(&pos, &kw, 1, &["dist", "d"], &ctx)?.ok_or(format!("{ctx}: missing dist"))?.as_num(&ctx)?;
                mmcad_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "inset" => {
                check_max_pos(&pos, 3, &ctx)?;
                let sel_s = pick_arg(&pos, &kw, 0, &["faces"], &ctx)?.ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(require_non_empty(sel_s, "faces", &ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
                let amt = pick_arg(&pos, &kw, 1, &["amt", "amount"], &ctx)?.ok_or(format!("{ctx}: missing amount"))?.as_num(&ctx)?;
                let depth = pick_arg(&pos, &kw, 2, &["depth"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                mmcad_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "subsurf" | "subdiv" => {
                check_max_pos(&pos, 2, &ctx)?;
                let lv_v = pick_arg(&pos, &kw, 0, &["levels", "level", "n"], &ctx)?
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let lv = crate::parse_count(lv_v, "levels", 0, &ctx)?;
                warn_if_clamped(self.scene, "subsurf", "levels", lv, 0, 4);
                let crease_deg = if let Some(cv) = pick_arg(&pos, &kw, 1, &["crease"], &ctx)? {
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
                check_max_pos(&pos, 3, &ctx)?;
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" => {
                check_max_pos(&pos, 3, &ctx)?;
                let rx = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let ry = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let rz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                mesh.rotate_deg(rx, ry, rz);
                Ok(mesh)
            }
            "scale" => {
                check_max_pos(&pos, 3, &ctx)?;
                let sx = pos.first().ok_or(format!("{ctx}: missing scale"))?.as_num(&ctx)?;
                let sy = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sx);
                let sz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sy);
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite()
                    || sx.abs() <= 1e-9 || sy.abs() <= 1e-9 || sz.abs() <= 1e-9
                {
                    return Err(format!("{ctx}: scale requires non-zero finite axes (sx={sx}, sy={sy}, sz={sz})"));
                }
                mesh.scale(Vec3::new(sx, sy, sz));
                Ok(mesh)
            }
            "align_z0" => {
                check_max_pos(&pos, 1, &ctx)?;
                let z = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                check_max_pos(&pos, 3, &ctx)?;
                let ax_val = pick_arg(&pos, &kw, 0, &["axis"], &ctx)?.ok_or(format!("{ctx}: missing axis"))?;
                let ax = parse_axis_xyz(ax_val, &ctx)?;
                let mode = match pick_arg(&pos, &kw, 1, &["mode"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "mode", &ctx)?,
                    None => "min",
                };
                let val = pick_arg(&pos, &kw, 2, &["val", "to"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                mmcad_core::spatial::align_mesh(&mut mesh, ax, mode, val).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                check_max_pos(&pos, 2, &ctx)?;
                let base = pick_arg(&pos, &kw, 0, &["base"], &ctx)?.ok_or(format!("{ctx}: missing base part"))?.as_mesh(&ctx)?;
                let gap = pick_arg(&pos, &kw, 1, &["gap"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                mmcad_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "mat" | "material" => {
                check_max_pos(&pos, 4, &ctx)?;
                let mname = match pick_arg(&pos, &kw, 0, &["name"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "material name", &ctx)?.to_string(),
                    None => "mat".to_string(),
                };
                let (col_v, col_a) = if let Some(cv) = pick_arg(&pos, &kw, 1, &["color"], &ctx)? {
                    match cv {
                        Val::List(v) if v.len() == 4 => {
                            let c = Vec3::new(v[0].as_num(&ctx)?, v[1].as_num(&ctx)?, v[2].as_num(&ctx)?);
                            check_rgb_unit_range(self.scene, c, &ctx)?;
                            (c, v[3].as_num(&ctx)?)
                        }
                        _ => {
                            let c = cv.as_vec3(&ctx)?;
                            check_rgb_unit_range(self.scene, c, &ctx)?;
                            (c, 1.0)
                        }
                    }
                } else {
                    (Vec3::new(0.78, 0.80, 0.84), 1.0)
                };
                let alpha = kw
                    .get("alpha")
                    .or_else(|| kw.get("a"))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(col_a) as f32;
                let metallic = kw.get("metallic").or_else(|| kw.get("m")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.1) as f32;
                let roughness = kw.get("roughness").or_else(|| kw.get("r")).or_else(|| pos.get(3)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5) as f32;
                let sel_faces: Option<Vec<usize>> = match kw.get("faces").or_else(|| kw.get("tag")) {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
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
                check_max_pos(&pos, 3, &ctx)?;
                let col_v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().ok_or(format!("{ctx}: missing r"))?.as_num(&ctx)?,
                        pos.get(1).ok_or(format!("{ctx}: missing g"))?.as_num(&ctx)?,
                        pos.get(2).ok_or(format!("{ctx}: missing b"))?.as_num(&ctx)?,
                    )
                };
                check_rgb_unit_range(self.scene, col_v, &ctx)?;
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
                check_max_pos(&pos, 4, &ctx)?;
                // Store exact linear RGBA values WITHOUT sRGB gamma conversion for shader masks/data.
                let rgba: [f32; 4] = if let Some(cv) = kw.get("rgba").or_else(|| kw.get("color")) {
                    match cv {
                        Val::List(v) if v.len() == 4 => [
                            v[0].as_num(&ctx)? as f32,
                            v[1].as_num(&ctx)? as f32,
                            v[2].as_num(&ctx)? as f32,
                            v[3].as_num(&ctx)? as f32,
                        ],
                        Val::List(v) if v.len() == 3 => [
                            v[0].as_num(&ctx)? as f32,
                            v[1].as_num(&ctx)? as f32,
                            v[2].as_num(&ctx)? as f32,
                            kw.get("a").or_else(|| kw.get("alpha")).map(|x| x.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32,
                        ],
                        _ => return Err(format!("{ctx}: color/rgba expects (r, g, b) or (r, g, b, a)")),
                    }
                } else if pos.len() == 1 {
                    match &pos[0] {
                        Val::List(v) if v.len() == 4 => [
                            v[0].as_num(&ctx)? as f32,
                            v[1].as_num(&ctx)? as f32,
                            v[2].as_num(&ctx)? as f32,
                            v[3].as_num(&ctx)? as f32,
                        ],
                        _ => {
                            let c = pos[0].as_vec3(&ctx)?;
                            [
                                c.x as f32,
                                c.y as f32,
                                c.z as f32,
                                kw.get("a").or_else(|| kw.get("alpha")).map(|x| x.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32,
                            ]
                        }
                    }
                } else {
                    let r = kw.get("r").or_else(|| pos.first()).ok_or(format!("{ctx}: missing r"))?.as_num(&ctx)?;
                    let g = kw.get("g").or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing g"))?.as_num(&ctx)?;
                    let b = kw.get("b").or_else(|| pos.get(2)).ok_or(format!("{ctx}: missing b"))?.as_num(&ctx)?;
                    let a = kw.get("a").or_else(|| kw.get("alpha")).or_else(|| pos.get(3)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                    [r as f32, g as f32, b as f32, a as f32]
                };
                if rgba.iter().any(|c| !c.is_finite()) {
                    return Err(format!("{ctx}: COLOR_0 components must be finite"));
                }
                let sel_faces: Option<Vec<usize>> = if let Some(fv) = kw.get("faces").or_else(|| kw.get("tag")) {
                    let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
                    Some(sel.select(&mesh))
                } else {
                    None
                };
                mesh.assign_vertex_color(rgba, sel_faces.as_deref());
                Ok(mesh)
            }
            "vattr" => {
                check_max_pos(&pos, 2, &ctx)?;
                let attr_name = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["name", "attr"], &ctx)?
                        .ok_or(format!("{ctx}: missing custom attribute name (e.g. '_MASK')"))?
                        .as_str(&ctx)?,
                    "attr name",
                    &ctx,
                )?;
                let val_v = kw
                    .get("val")
                    .or_else(|| kw.get("value"))
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing attribute value tuple"))?;
                let (mut kind, val) = match val_v {
                    Val::List(v) if v.len() == 3 => (
                        mmcad_core::CustomAttrKind::Vec3,
                        [
                            v[0].as_num(&ctx)? as f32,
                            v[1].as_num(&ctx)? as f32,
                            v[2].as_num(&ctx)? as f32,
                            0.0,
                        ],
                    ),
                    Val::List(v) if v.len() == 4 => (
                        mmcad_core::CustomAttrKind::Vec4,
                        [
                            v[0].as_num(&ctx)? as f32,
                            v[1].as_num(&ctx)? as f32,
                            v[2].as_num(&ctx)? as f32,
                            v[3].as_num(&ctx)? as f32,
                        ],
                    ),
                    _ => return Err(format!("{ctx}: val must be a 3-tuple or 4-tuple")),
                };
                if let Some(kv) = kw.get("kind") {
                    match kv.as_str(&ctx)?.to_ascii_lowercase().as_str() {
                        "normal" | "normal3" => kind = mmcad_core::CustomAttrKind::Normal3,
                        "vec3" => kind = mmcad_core::CustomAttrKind::Vec3,
                        "vec4" => kind = mmcad_core::CustomAttrKind::Vec4,
                        other => return Err(format!("{ctx}: unknown kind '{other}' (expected vec3|vec4|normal)")),
                    }
                }
                if val.iter().any(|x| !x.is_finite()) {
                    return Err(format!("{ctx}: attribute components must be finite"));
                }
                let sel_faces: Option<Vec<usize>> = if let Some(fv) = kw.get("faces").or_else(|| kw.get("tag")) {
                    let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?).map_err(|e| format!("{ctx}: {e}"))?;
                    Some(sel.select(&mesh))
                } else {
                    None
                };
                mesh.assign_custom_attr(attr_name, kind, val, sel_faces.as_deref())
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "smooth_normals" => {
                check_max_pos(&pos, 1, &ctx)?;
                let attr_name = match pick_arg(&pos, &kw, 0, &["attr", "name"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "attr name", &ctx)?,
                    None => "_OUTLINE_NORMAL",
                };
                mesh.compute_smooth_normals_attr(attr_name)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "volume_normals" => {
                check_max_pos(&pos, 3, &ctx)?;
                let center = pick_arg(&pos, &kw, 0, &["center", "at"], &ctx)?
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let radius = match pick_arg(&pos, &kw, 1, &["radius", "r"], &ctx)? {
                    None => Vec3::splat(1.0),
                    Some(Val::Num(r)) => Vec3::splat(*r),
                    Some(v) => v.as_vec3(&ctx)?,
                };
                let attr_name = match pick_arg(&pos, &kw, 2, &["attr", "name"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "attr name", &ctx)?,
                    None => "_VOLUME_NORMAL",
                };
                mesh.compute_volume_normals_attr(center, radius, attr_name)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "mirror" => {
                check_max_pos(&pos, 2, &ctx)?;
                let ax_val = pick_arg(&pos, &kw, 0, &["axis"], &ctx)?.ok_or(format!("{ctx}: missing axis"))?;
                let ax = parse_axis_xyz(ax_val, &ctx)?;
                let u = pick_arg(&pos, &kw, 1, &["union"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mmcad_core::ops::mirror_mesh(&mesh, ax, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_linear" | "array" => {
                check_max_pos(&pos, 3, &ctx)?;
                let cnt_v = pick_arg(&pos, &kw, 0, &["count", "n"], &ctx)?.ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)?;
                let cnt = crate::parse_count(cnt_v, "count", 1, &ctx)?;
                let step = pick_arg(&pos, &kw, 1, &["step"], &ctx)?.ok_or(format!("{ctx}: missing step (dx,dy,dz)"))?.as_vec3(&ctx)?;
                let u = pick_arg(&pos, &kw, 2, &["union"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mmcad_core::ops::array_linear(&mesh, cnt, step, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_radial" | "radial" => {
                let cnt_v = pick_arg(&pos, &kw, 0, &["count", "n"], &ctx)?.ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)?;
                let cnt = crate::parse_count(cnt_v, "count", 1, &ctx)?;
                let (radius, u) = if matches!(pos.get(1), Some(Val::Bool(_))) {
                    check_max_pos(&pos, 2, &ctx)?;
                    let r = pick_arg(&pos, &kw, usize::MAX, &["r", "radius"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                    let u = pick_arg(&pos, &kw, 1, &["union"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                    (r, u)
                } else {
                    check_max_pos(&pos, 3, &ctx)?;
                    let r = pick_arg(&pos, &kw, 1, &["r", "radius"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                    let u = pick_arg(&pos, &kw, 2, &["union"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                    (r, u)
                };
                let axis = match kw.get("axis") {
                    Some(v) => parse_axis_xyz(v, &ctx)?,
                    None => 'z',
                };
                mmcad_core::ops::array_radial_ex(&mesh, cnt, radius, axis, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "decimate" | "lod" => {
                check_max_pos(&pos, 1, &ctx)?;
                let ratio = pick_arg(&pos, &kw, 0, &["ratio"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                let target_faces = match kw.get("faces").or_else(|| kw.get("target_faces")) {
                    None | Some(Val::None) => None,
                    Some(v) => Some(v.as_num(&ctx).and_then(|x| crate::parse_count(x, "faces", 4, &ctx))?),
                };
                let strict = kw.get("strict").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                let preserve_creases = kw.get("preserve_creases").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                let preserve_uv = kw.get("preserve_uv").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                let opts = mmcad_core::ops::DecimateOptions {
                    strict,
                    preserve_creases,
                    preserve_uv,
                };
                let (out, warn) = mmcad_core::ops::decimate_mesh_with_opts(
                    &mesh,
                    ratio,
                    target_faces,
                    opts,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(w) = warn {
                    self.scene.push_warning(format!("{ctx}: {w}"));
                }
                Ok(out)
            }
            "smooth" | "crease" => {
                check_max_pos(&pos, 2, &ctx)?;
                let angle = pick_arg(&pos, &kw, 0, &["angle"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(35.0);
                let weighted = pick_arg(&pos, &kw, 1, &["weighted"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mesh.set_crease_angle(Some(angle.clamp(0.0, 180.0)), weighted);
                Ok(mesh)
            }
            "flat" => {
                check_max_pos(&pos, 0, &ctx)?;
                mesh.set_flat_normals();
                Ok(mesh)
            }
            "solidify" => {
                check_max_pos(&pos, 3, &ctx)?;
                let t = pick_arg(&pos, &kw, 0, &["t", "thickness"], &ctx)?
                    .ok_or(format!("{ctx}: missing thickness"))?.as_num(&ctx)?;
                let offset = pick_arg(&pos, &kw, 1, &["offset"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(-1.0);
                let open_top = pick_arg(&pos, &kw, 2, &["open_top"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                mmcad_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "deform" => {
                let mode = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["mode"], &ctx)?
                        .ok_or(format!("{ctx}: missing deform mode (bend|twist|taper|curve|lattice|pull|push|inflate|pinch|flatten)"))?
                        .as_str(&ctx)?,
                    "mode",
                    &ctx,
                )?;
                let mode_low = mode.to_lowercase();
                if let Some(local_mode) = mmcad_core::deform::LocalDeformMode::parse(&mode_low) {
                    check_max_pos(&pos, 4, &ctx)?;
                    let at = pick_arg(&pos, &kw, 1, &["at", "center"], &ctx)?
                        .map(|v| v.as_vec3(&ctx))
                        .transpose()?
                        .unwrap_or_else(|| mesh.aabb().center());
                    let radius = pick_arg(&pos, &kw, 2, &["r", "radius"], &ctx)?
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(0.2);
                    let dir = kw
                        .get("dir")
                        .map(|v| v.as_vec3(&ctx))
                        .transpose()?;
                    let strength = pick_arg(&pos, &kw, 3, &["strength", "factor", "amount"], &ctx)?
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(0.05);
                    let falloff = match kw.get("falloff") {
                        None => mmcad_core::deform::FalloffKind::Smooth,
                        Some(v) => mmcad_core::deform::FalloffKind::parse(
                            require_non_empty(v.as_str(&ctx)?, "falloff", &ctx)?,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))?,
                    };
                    let mirror_x = kw
                        .get("mirror_x")
                        .map(|v| v.as_bool(&ctx))
                        .transpose()?
                        .unwrap_or(false);
                    let subdivs_v = kw
                        .get("subdivs")
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(0.0);
                    let subdivs = crate::parse_count(subdivs_v, "subdivs", 0, &ctx)?;
                    let lp = mmcad_core::deform::LocalDeformParams {
                        mode: local_mode,
                        at,
                        radius,
                        dir,
                        strength,
                        falloff,
                        mirror_x,
                        subdivs,
                    };
                    return mmcad_core::deform::deform_local(&mesh, &lp, op_id)
                        .map_err(|e| format!("{ctx}: {e}"));
                }
                match mode_low.as_str() {
                    "curve" => {
                        check_max_pos(&pos, 2, &ctx)?;
                        let axis = match kw.get("axis") {
                            Some(v) => parse_axis_xyz(v, &ctx)?,
                            None => 'z',
                        };
                        let path = pick_arg(&pos, &kw, 1, &["path"], &ctx)?
                            .ok_or(format!("{ctx}: deform('curve') missing path=[(x,y,z),...]"))?.as_vec3_list(&ctx)?;
                        mmcad_core::deform::deform_curve(&mesh, &path, axis, op_id).map_err(|e| format!("{ctx}: {e}"))
                    }
                    "lattice" => {
                        let has_kw_pts = kw.contains_key("points") || kw.contains_key("pts")
                            || kw.contains_key("deltas") || kw.contains_key("offsets")
                            || kw.contains_key("corners");
                        check_max_pos(&pos, if has_kw_pts { 1 } else { 2 }, &ctx)?;
                        if let Some(av) = kw.get("axis") {
                            let _ = parse_axis_xyz(av, &ctx)?;
                        }
                        let nx = kw.get("nx").map(|v| v.as_num(&ctx).and_then(|x| crate::parse_count(x, "nx", 2, &ctx))).transpose()?.unwrap_or(2);
                        let ny = kw.get("ny").map(|v| v.as_num(&ctx).and_then(|x| crate::parse_count(x, "ny", 2, &ctx))).transpose()?.unwrap_or(2);
                        let nz = kw.get("nz").map(|v| v.as_num(&ctx).and_then(|x| crate::parse_count(x, "nz", 2, &ctx))).transpose()?.unwrap_or(2);
                        let adaptive = kw.get("adaptive").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                        let subdiv_mode = match kw.get("subdivs") {
                            Some(v) if !matches!(v, Val::None) => {
                                let n = crate::parse_count(v.as_num(&ctx)?, "subdivs", 0, &ctx)?;
                                if n == 0 {
                                    mmcad_core::deform::LatticeSubdiv::None
                                } else {
                                    mmcad_core::deform::LatticeSubdiv::Fixed(n)
                                }
                            }
                            _ if adaptive => mmcad_core::deform::LatticeSubdiv::Adaptive,
                            _ => mmcad_core::deform::LatticeSubdiv::Auto,
                        };
                        if let Some(dv) = kw.get("deltas").or_else(|| kw.get("offsets")) {
                            let deltas = dv.as_vec3_list(&ctx)?;
                            mmcad_core::deform::deform_lattice_grid_ex(
                                &mesh, nx, ny, nz, &deltas, true, subdiv_mode, op_id,
                            )
                            .map_err(|e| format!("{ctx}: {e}"))
                        } else if let Some(pv) = kw.get("points").or_else(|| kw.get("pts")) {
                            let pts = pv.as_vec3_list(&ctx)?;
                            mmcad_core::deform::deform_lattice_grid_ex(
                                &mesh, nx, ny, nz, &pts, false, subdiv_mode, op_id,
                            )
                            .map_err(|e| format!("{ctx}: {e}"))
                        } else {
                            let pts = kw.get("corners").or_else(|| pos.get(1))
                                .ok_or(format!("{ctx}: deform('lattice') missing corners/points/deltas"))?.as_vec3_list(&ctx)?;
                            mmcad_core::deform::deform_lattice_grid_ex(
                                &mesh, nx, ny, nz, &pts, false, subdiv_mode, op_id,
                            )
                            .map_err(|e| format!("{ctx}: {e}"))
                        }
                    }
                    _ => {
                        check_max_pos(&pos, 3, &ctx)?;
                        let axis = match pick_arg(&pos, &kw, 1, &["axis"], &ctx)? {
                            Some(v) => parse_axis_xyz(v, &ctx)?,
                            None => 'z',
                        };
                        let angle = if mode_low == "taper" {
                            kw.get("angle").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0)
                        } else {
                            pick_arg(&pos, &kw, 2, &["angle"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0)
                        };
                        let factor = if mode_low == "taper" {
                            pick_arg(&pos, &kw, 2, &["factor"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5)
                        } else {
                            kw.get("factor").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5)
                        };
                        let subdivs_v = kw.get("subdivs").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                        let subdivs = crate::parse_count(subdivs_v, "subdivs", 0, &ctx)?;
                        mmcad_core::deform::deform_simple(&mesh, mode, axis, angle, factor, subdivs, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))
                    }
                }
            }
            "unwrap" | "uv" => {
                check_max_pos(&pos, 2, &ctx)?;
                let angle = pick_arg(&pos, &kw, 0, &["angle"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0);
                let margin = pick_arg(&pos, &kw, 1, &["margin"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.01) as f32;
                let stats = mmcad_core::uv::unwrap_lscm(&mut mesh, angle, margin).map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts, stats.utilization * 100.0, stats.mean_stretch, stats.inverted_tris
                ));
                Ok(mesh)
            }
            "project_uv" => {
                check_max_pos(&pos, 2, &ctx)?;
                let mode_s = match pick_arg(&pos, &kw, 0, &["mode"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "mode", &ctx)?.to_ascii_lowercase(),
                    None => "box".to_string(),
                };
                let mode = match mode_s.as_str() {
                    "planar" => mmcad_core::uv::ProjectUvMode::Planar,
                    "cylindrical" | "cyl" => mmcad_core::uv::ProjectUvMode::Cylindrical,
                    "box" | "triplanar" => mmcad_core::uv::ProjectUvMode::Box,
                    other => {
                        return Err(format!(
                            "{ctx}: mode must be planar|cylindrical|box (got '{other}')"
                        ));
                    }
                };
                let axis = match pick_arg(&pos, &kw, 1, &["axis"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "axis", &ctx)?,
                    None => "z",
                };
                let bounds: Option<([f64; 3], [f64; 3])> = match kw.get("bounds") {
                    None | Some(Val::None) => None,
                    Some(Val::List(v)) if v.len() == 2 => {
                        let lo = v[0].as_vec3(&ctx)?;
                        let hi = v[1].as_vec3(&ctx)?;
                        Some(([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]))
                    }
                    Some(Val::List(v)) if v.len() == 6 => Some((
                        [v[0].as_num(&ctx)?, v[1].as_num(&ctx)?, v[2].as_num(&ctx)?],
                        [v[3].as_num(&ctx)?, v[4].as_num(&ctx)?, v[5].as_num(&ctx)?],
                    )),
                    Some(_) => {
                        return Err(format!(
                            "{ctx}: bounds expects None, ((min_x,min_y,min_z),(max_x,max_y,max_z)), or 6-tuple"
                        ));
                    }
                };
                let uv_rect: [f32; 4] = match kw.get("uv_rect").or_else(|| kw.get("rect")) {
                    None | Some(Val::None) => [0.0, 0.0, 1.0, 1.0],
                    Some(Val::List(v)) if v.len() == 4 => [
                        v[0].as_num(&ctx)? as f32,
                        v[1].as_num(&ctx)? as f32,
                        v[2].as_num(&ctx)? as f32,
                        v[3].as_num(&ctx)? as f32,
                    ],
                    Some(_) => {
                        return Err(format!("{ctx}: uv_rect expects 4-tuple (u0, v0, u1, v1)"));
                    }
                };
                let channel = kw
                    .get("channel")
                    .or_else(|| kw.get("uv_channel"))
                    .map(|v| v.as_num(&ctx).and_then(|x| crate::parse_count(x, "channel", 0, &ctx)))
                    .transpose()?
                    .unwrap_or(0);
                let sel_faces: Option<Vec<usize>> = match kw.get("faces").or_else(|| kw.get("tag")) {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        Some(sel.select(&mesh))
                    }
                };
                mmcad_core::uv::project_uv(
                    &mut mesh,
                    mode,
                    axis,
                    bounds,
                    uv_rect,
                    channel,
                    sel_faces.as_deref(),
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "oct_normals" | "pack_oct_normals" => {
                check_max_pos(&pos, 2, &ctx)?;
                let src: Option<&str> = match pick_arg(&pos, &kw, 0, &["src", "source", "from", "attr"], &ctx)?
                {
                    None | Some(Val::None) => None,
                    Some(v) => Some(require_non_empty(v.as_str(&ctx)?, "src", &ctx)?),
                };
                let range_s = match pick_arg(&pos, &kw, 1, &["range"], &ctx)? {
                    Some(v) => require_non_empty(v.as_str(&ctx)?, "range", &ctx)?.to_ascii_lowercase(),
                    None => "01".to_string(),
                };
                let range = match range_s.as_str() {
                    "01" | "0_1" | "unorm" | "zero_one" => mmcad_core::uv::OctNormalRange::ZeroOne,
                    "snorm" | "-11" | "signed" => mmcad_core::uv::OctNormalRange::Snorm,
                    other => {
                        return Err(format!("{ctx}: range must be '01' or 'snorm' (got '{other}')"));
                    }
                };
                mmcad_core::uv::pack_oct_normals(&mut mesh, src, range)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "material_slot" | "slot" => {
                check_max_pos(&pos, 1, &ctx)?;
                let slot_name = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["name", "slot"], &ctx)?
                        .ok_or(format!("{ctx}: missing material slot name"))?
                        .as_str(&ctx)?,
                    "slot name",
                    &ctx,
                )?;
                let sel_faces: Option<Vec<usize>> = match kw.get("faces").or_else(|| kw.get("tag")) {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        Some(sel.select(&mesh))
                    }
                };
                mesh.assign_material_slot(slot_name, sel_faces.as_deref())
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "transfer_normals" => {
                check_max_pos(&pos, 2, &ctx)?;
                let proxy = pick_arg(&pos, &kw, 0, &["proxy"], &ctx)?
                    .ok_or(format!("{ctx}: missing proxy mesh"))?
                    .as_mesh(&ctx)?;
                let blend = pick_arg(&pos, &kw, 1, &["blend", "weight"], &ctx)?
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let attr: Option<&str> = match kw.get("attr").or_else(|| kw.get("name")) {
                    None | Some(Val::None) => None,
                    Some(v) => Some(v.as_str(&ctx)?),
                };
                let sel_faces: Option<Vec<usize>> = match kw.get("faces").or_else(|| kw.get("tag")) {
                    None | Some(Val::None) => None,
                    Some(fv) => {
                        let sel = FaceSelector::parse_simple(fv.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        Some(sel.select(&mesh))
                    }
                };
                mesh.transfer_normals_from(&proxy, blend, attr, sel_faces.as_deref())
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "remesh" => {
                check_max_pos(&pos, 1, &ctx)?;
                let vs = pick_arg(&pos, &kw, 0, &["voxel_size", "size"], &ctx)?
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                mmcad_core::remesh::remesh_voxel(&mesh, vs, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "bisect" => {
                check_max_pos(&pos, 3, &ctx)?;
                let n = pick_arg(&pos, &kw, 0, &["normal"], &ctx)?
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::Z);
                let offset = pick_arg(&pos, &kw, 1, &["offset"], &ctx)?.map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let clear_inner = pick_arg(&pos, &kw, 2, &["clear_inner"], &ctx)?.map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                mmcad_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "intent" => {
                check_max_pos(&pos, 1, &ctx)?;
                let note = require_non_empty(
                    pick_arg(&pos, &kw, 0, &["note", "kind"], &ctx)?
                        .ok_or(format!("{ctx}: missing intent string (e.g. 'press-fit')"))?
                        .as_str(&ctx)?,
                    "intent note",
                    &ctx,
                )?;
                let tag = if let Some(w) = kw.get("with").or_else(|| kw.get("target")) {
                    let ws = require_non_empty(w.as_str(&ctx)?, "with", &ctx)?.trim();
                    format!("{} (with {ws})", note.trim())
                } else {
                    note.trim().to_string()
                };
                mesh.add_intent(&tag);
                Ok(mesh)
            }
            "hull" | "subdivide" | "displace" | "merge" | "join" | "shade" | "paint" | "moss" | "bake" | "bake_texture" => {
                self.apply_nature_pipe_op(mesh, op_name, &pos, &kw, op_id, &ctx)
            }
            _ => Err(format!("{ctx}: unknown pipeline op '{op_name}'")),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_nature_val_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        col: usize,
        ctx: &str,
    ) -> Result<Val, String> {
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for &k in keys {
                if let Some(v) = kw.get(k) {
                    if idx < pos.len() {
                        return Err(format!("{ctx}: duplicate argument '{k}'"));
                    }
                    return v.as_num(ctx);
                }
            }
            if idx < pos.len() {
                pos[idx].as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };
        match name {
            "noise" | "fbm" | "ridged" | "strata" | "waves" => {
                let kind = match name {
                    "ridged" => mmcad_core::nature::NoiseKind::Ridged,
                    "strata" => mmcad_core::nature::NoiseKind::Strata,
                    "waves" => mmcad_core::nature::NoiseKind::Waves,
                    _ => mmcad_core::nature::NoiseKind::Fbm,
                };
                let freq = kw
                    .get("freq")
                    .or_else(|| kw.get("scale"))
                    .or_else(|| pos.first())
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .unwrap_or(1.5);
                let octaves_v = kw
                    .get("octaves")
                    .or_else(|| pos.get(1))
                    .map(|v| v.as_num(ctx))
                    .transpose()?
                    .unwrap_or(4.0);
                let octaves = crate::parse_count(octaves_v, "octaves", 1, ctx)?;
                let warp = kw.get("warp").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.4);
                let lacunarity = kw.get("lacunarity").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(2.05);
                let gain = kw.get("gain").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.5);
                let seed_f = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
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
                    kind,
                    freq,
                    octaves,
                    warp,
                    dir,
                    mmcad_core::nature::seed_u64(seed_f),
                );
                field.lacunarity = lacunarity;
                field.gain = gain;
                if let Some(at_v) = kw.get("at") {
                    let p = at_v.as_vec3(ctx)?;
                    return Ok(Val::Num(check_finite(field.eval(p), name)?));
                }
                Ok(Val::Field(Box::new(field)))
            }
            "vary" => {
                let base = get_num(0, "base", None)?;
                let spread = get_num(1, "spread", Some(0.1))?;
                let index = kw.get("index").or_else(|| kw.get("i")).or_else(|| pos.get(2))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0).round() as i64;
                let seed = kw.get("seed").or_else(|| pos.get(3))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let res = mmcad_core::nature::vary(
                    base,
                    spread,
                    index,
                    mmcad_core::nature::seed_u64(seed),
                );
                Ok(Val::Num(check_finite(res, "vary")?))
            }
            "phyllotaxis" => {
                let count_v = kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing count"))?.as_num(ctx)?;
                let count = crate::parse_count(count_v, "count", 1, ctx)?;
                let radius = get_num_any(1, &["r", "radius"], Some(1.0))?;
                let height = get_num_any(2, &["h", "height"], Some(0.0))?;
                let z0 = kw.get("z0").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let angle = kw.get("angle").map(|v| v.as_num(ctx)).transpose()?
                    .unwrap_or(mmcad_core::nature::GOLDEN_ANGLE_DEG);
                let dome = kw.get("dome").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let seed = kw.get("seed").or_else(|| pos.get(3))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let frames = mmcad_core::nature::phyllotaxis(
                    count,
                    radius,
                    height,
                    z0,
                    angle,
                    dome,
                    mmcad_core::nature::seed_u64(seed),
                ).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(Val::Frames(frames))
            }
            "frame" => {
                let origin = kw.get("origin").or_else(|| kw.get("at")).or_else(|| pos.first())
                    .map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let normal = kw.get("normal").or_else(|| pos.get(1))
                    .map(|v| v.as_vec3(ctx)).transpose()?.unwrap_or(Vec3::Z);
                let yaw = kw.get("yaw").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let scale = kw.get("scale").or_else(|| pos.get(2))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let f = if let Some(tv) = kw.get("tangent") {
                    mmcad_core::nature::Frame::from_axes(origin, normal, tv.as_vec3(ctx)?, scale)
                } else {
                    mmcad_core::nature::Frame::from_origin_normal_yaw(
                        origin,
                        normal,
                        mmcad_core::det_math::to_radians(yaw),
                        scale,
                    )
                };
                Ok(Val::Frame(Box::new(f)))
            }
            "frames" => {
                let src = kw.get("points").or_else(|| kw.get("pts")).or_else(|| kw.get("items"))
                    .or_else(|| pos.first()).ok_or(format!("{ctx}: missing points/frames"))?;
                Ok(Val::Frames(src.as_frames(ctx)?))
            }
            "tips" => {
                let m = pos.first().or_else(|| kw.get("mesh")).or_else(|| kw.get("tree"))
                    .ok_or(format!("{ctx}: missing branches mesh"))?.as_mesh(ctx)?;
                Ok(Val::Frames(m.tip_frames))
            }
            "scatter" => {
                let m = pos.first().or_else(|| kw.get("mesh")).or_else(|| kw.get("target"))
                    .ok_or(format!("{ctx}: missing target mesh"))?.as_mesh(ctx)?;
                let cnt_v = kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.get(1))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(24.0);
                let cnt = crate::parse_count(cnt_v, "count", 1, ctx)?;
                let min_dist = kw.get("min_dist").or_else(|| pos.get(2))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                let seed = kw.get("seed").or_else(|| pos.get(3))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let frames = mmcad_core::nature::scatter_mesh(
                    &m,
                    cnt,
                    min_dist,
                    mmcad_core::nature::seed_u64(seed),
                ).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(Val::Frames(frames))
            }
            "filter" | "offset" | "jitter" => {
                if pos.is_empty() && kw.is_empty() {
                    return Err(format!("{ctx}: missing target argument"));
                }
                let (base_val, rest_pos) = if let Some(v) = kw.get("frames").or_else(|| kw.get("target")) {
                    (v.clone(), pos)
                } else {
                    let mut r = pos;
                    let first = r.remove(0);
                    (first, r)
                };
                self.apply_pipe_val(base_val, name, rest_pos, kw, line, col)
            }
            "snap" => {
                if let Some(pts_v) = kw.get("at").or_else(|| kw.get("pts")).or_else(|| kw.get("points")) {
                    let target = pos.first().or_else(|| kw.get("target"))
                        .ok_or(format!("{ctx}: missing target mesh"))?.as_mesh(ctx)?;
                    let frames = pts_v.as_frames(ctx)?;
                    let pts: Vec<Vec3> = frames.iter().map(|f| f.origin).collect();
                    let offset = kw.get("offset").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                    return Ok(Val::Frames(mmcad_core::nature::snap_points_to_mesh(&target, &pts, offset)));
                }
                if pos.is_empty() {
                    return Err(format!("{ctx}: missing prop or points"));
                }
                let mut r = pos;
                let first = r.remove(0);
                self.apply_pipe_val(first, "snap", r, kw, line, col)
            }
            "place" => {
                let prop = kw.get("prop").or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing prop mesh"))?.as_mesh(ctx)?;
                let rest = if kw.contains_key("prop") { pos } else { pos.into_iter().skip(1).collect() };
                self.apply_pipe_val(Val::Mesh(Arc::new(prop)), "place", rest, kw, line, col)
            }
            "inst" => {
                let proto_val = kw.get("proto").or_else(|| kw.get("mesh")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing prototype mesh"))?;
                let (proto_arc, base_tr, base_rot, base_sc, base_ex, base_sock) = match proto_val {
                    Val::Mesh(a) => (
                        Arc::clone(a),
                        Vec3::ZERO,
                        Vec3::ZERO,
                        Vec3::splat(1.0),
                        Vec::new(),
                        Vec::new(),
                    ),
                    Val::Inst(iv) => (
                        Arc::clone(&iv.proto),
                        iv.translation,
                        iv.rotation_deg,
                        iv.scale,
                        iv.node_extras.clone(),
                        iv.extra_sockets.clone(),
                    ),
                    _ => return Err(format!("{ctx}: expected mesh prototype")),
                };
                let rest = if kw.contains_key("proto") || kw.contains_key("mesh") {
                    pos
                } else {
                    pos.into_iter().skip(1).collect()
                };
                self.eval_inst_val(
                    proto_arc,
                    base_tr,
                    base_rot,
                    base_sc,
                    &base_ex,
                    &base_sock,
                    &rest,
                    &kw,
                    ctx,
                )
            }
            "join" => {
                let out = self.eval_join_meshes(None, &pos, &kw, ctx)?;
                Ok(Val::Mesh(Arc::new(out)))
            }
            "merge" => {
                let union_all = kw.get("union").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(false);
                let mut meshes: Vec<PolyMesh> = Vec::new();
                if let Some(pv) = kw.get("parts") {
                    self.mark_consumed_val(pv);
                    meshes.extend(pv.as_mesh_list(ctx)?);
                } else if pos.len() == 1 && matches!(pos[0], Val::List(_)) {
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
                    return Err(format!("{ctx}: merge requires at least 1 mesh"));
                }
                let first = meshes.remove(0);
                if meshes.is_empty() {
                    return Ok(Val::Mesh(Arc::new(first)));
                }
                let op_id = self.scene.next_op();
                let out = if union_all {
                    let mut u = mmcad_core::boolean::boolean_batch(&first, &meshes, BoolOp::Union, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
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

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn eval_nature_mesh_call(
        &self,
        name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &str,
    ) -> Result<PolyMesh, String> {
        match name {
            "hull" => {
                if let Some(Val::Mesh(m)) = kw.get("mesh").or_else(|| pos.first()) {
                    mmcad_core::nature::convex_hull_points(&m.verts, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))
                } else if let Some(pv) = kw.get("points").or_else(|| kw.get("pts")) {
                    let pts = pv.as_vec3_list(ctx)?;
                    mmcad_core::nature::convex_hull_points(&pts, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))
                } else if pos.first().is_some_and(|v| matches!(v, Val::List(_))) {
                    if let Val::List(items) = &pos[0] {
                        if items.first().is_some_and(|x| matches!(x, Val::Mesh(_))) {
                            let mut all_pts = Vec::new();
                            for it in items {
                                let m = it.as_mesh(ctx)?;
                                all_pts.extend_from_slice(&m.verts);
                            }
                            mmcad_core::nature::convex_hull_points(&all_pts, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))
                        } else {
                            let pts = pos[0].as_vec3_list(ctx)?;
                            mmcad_core::nature::convex_hull_points(&pts, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))
                        }
                    } else {
                        unreachable!()
                    }
                } else {
                    let count_v = kw.get("count").or_else(|| kw.get("n"))
                        .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(28.0);
                    let count = crate::parse_count(count_v, "count", 8, ctx)?;
                    let r_vec_opt = match kw.get("r").or_else(|| kw.get("radius")) {
                        Some(v @ Val::List(_)) => Some(v.as_vec3(ctx)?),
                        _ => None,
                    };
                    let default_r = if r_vec_opt.is_some() {
                        1.0
                    } else {
                        kw.get("r").or_else(|| kw.get("radius"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0)
                    };
                    let sz_opt = kw.get("size").map(|v| v.as_vec3(ctx)).transpose()?.or(r_vec_opt);
                    let rx = kw.get("rx").map(|v| v.as_num(ctx)).transpose()?
                        .or_else(|| sz_opt.map(|s| s.x))
                        .or_else(|| pos.first().and_then(|v| v.as_num(ctx).ok()))
                        .unwrap_or(default_r);
                    let ry = kw.get("ry").map(|v| v.as_num(ctx)).transpose()?
                        .or_else(|| sz_opt.map(|s| s.y))
                        .or_else(|| pos.get(1).and_then(|v| v.as_num(ctx).ok()))
                        .unwrap_or(rx * 0.85);
                    let rz = kw.get("rz").map(|v| v.as_num(ctx)).transpose()?
                        .or_else(|| sz_opt.map(|s| s.z))
                        .or_else(|| pos.get(2).and_then(|v| v.as_num(ctx).ok()))
                        .unwrap_or(rx * 0.9);
                    let jitter = kw.get("jitter").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.28);
                    let flat_bottom = kw.get("flat_bottom").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(true);
                    let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                    mmcad_core::nature::make_seeded_hull(
                        count,
                        Vec3::new(rx, ry, rz),
                        jitter,
                        flat_bottom,
                        mmcad_core::nature::seed_u64(seed),
                        op_id,
                    ).map_err(|e| format!("{ctx}: {e}"))
                }
            }
            "branches" => {
                let mut bp = mmcad_core::nature::BranchParams::default();
                bp.length = kw.get("length").or_else(|| kw.get("len")).or_else(|| kw.get("h"))
                    .or_else(|| pos.first()).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(bp.length);
                if let Some(dv) = kw.get("d").or_else(|| kw.get("diameter")).or_else(|| pos.get(1)) {
                    bp.diameter = dv.as_num(ctx)?;
                } else if let Some(rv) = kw.get("r").or_else(|| kw.get("radius")) {
                    bp.diameter = 2.0 * rv.as_num(ctx)?;
                }
                if let Some(lv) = kw.get("levels").or_else(|| pos.get(2)) {
                    bp.levels = crate::parse_count(lv.as_num(ctx)?, "levels", 1, ctx)?;
                }
                if let Some(cv) = kw.get("children").or_else(|| pos.get(3)) {
                    bp.children = crate::parse_count(cv.as_num(ctx)?, "children", 0, ctx)?;
                }
                if let Some(av) = kw.get("attach") {
                    if let Val::List(pair) = av {
                        if pair.len() == 2 {
                            bp.attach_min = pair[0].as_num(ctx)?;
                            bp.attach_max = pair[1].as_num(ctx)?;
                        } else {
                            return Err(format!("{ctx}: attach requires (min, max) 2-tuple"));
                        }
                    } else {
                        return Err(format!("{ctx}: attach requires (min, max) 2-tuple"));
                    }
                }
                if let Some(v) = kw.get("angle") { bp.angle_deg = v.as_num(ctx)?; }
                if let Some(v) = kw.get("azimuth") { bp.azimuth_deg = v.as_num(ctx)?; }
                if let Some(v) = kw.get("length_ratio") { bp.length_ratio = v.as_num(ctx)?; }
                if let Some(v) = kw.get("diameter_ratio") { bp.diameter_ratio = v.as_num(ctx)?; }
                if let Some(v) = kw.get("tip_ratio") { bp.tip_ratio = v.as_num(ctx)?; }
                if let Some(v) = kw.get("min_d").or_else(|| kw.get("min_diameter")) { bp.min_d = v.as_num(ctx)?; }
                if let Some(v) = kw.get("wander") { bp.wander = v.as_num(ctx)?; }
                if let Some(v) = kw.get("droop") { bp.droop = v.as_num(ctx)?; }
                if let Some(v) = kw.get("jitter") { bp.jitter = v.as_num(ctx)?; }
                if let Some(v) = kw.get("segs").or_else(|| kw.get("segments")).or_else(|| kw.get("facets")) {
                    bp.radial_segs = crate::parse_count(v.as_num(ctx)?, "segs", 5, ctx)?;
                }
                if let Some(v) = kw.get("crown_tip") { bp.crown_tip = v.as_bool(ctx)?; }
                if let Some(v) = kw.get("union") { bp.union_shells = v.as_bool(ctx)?; }
                if let Some(v) = kw.get("seed") { bp.seed = mmcad_core::nature::seed_u64(v.as_num(ctx)?); }
                mmcad_core::nature::make_branches(&bp, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "tufts" => {
                check_max_pos(pos, 1, ctx)?;
                let shape = match pick_arg(pos, kw, 0, &["shape", "kind", "mode"], ctx)? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "shape", ctx)?.to_ascii_lowercase(),
                    None => "cone".to_string(),
                };
                let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let s_u64 = mmcad_core::nature::seed_u64(seed);
                match shape.as_str() {
                    "pad" | "cushion" | "cloud" | "canopy" => {
                        let lobes_v = kw.get("lobes").or_else(|| kw.get("n")).or_else(|| kw.get("count"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(5.0);
                        let lobes = crate::parse_count(lobes_v, "lobes", 1, ctx)?;
                        let width = kw.get("width").or_else(|| kw.get("w")).or_else(|| kw.get("r"))
                            .map(|v| v.as_num(ctx)).transpose()?
                            .or_else(|| kw.get("radius").and_then(|v| v.as_num(ctx).ok()).map(|r| 2.0 * r))
                            .unwrap_or(1.2);
                        let height = kw.get("height").or_else(|| kw.get("h"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.45);
                        let amp = kw.get("amp").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.11);
                        let detail_v = kw.get("detail").or_else(|| kw.get("segs")).or_else(|| kw.get("segments"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(2.0);
                        let detail = crate::parse_count(detail_v, "detail", 1, ctx)?;
                        mmcad_core::nature::make_tufts_pad(lobes, width, height, amp, detail, s_u64, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))
                    }
                    "cone" | "grass" | "blades" => {
                        let blades_v = kw.get("blades").or_else(|| kw.get("n")).or_else(|| kw.get("count"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(7.0);
                        let blades = crate::parse_count(blades_v, "blades", 1, ctx)?;
                        let height = kw.get("height").or_else(|| kw.get("h"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.36);
                        let width = kw.get("width").or_else(|| kw.get("w"))
                            .map(|v| v.as_num(ctx)).transpose()?
                            .or_else(|| kw.get("r").or_else(|| kw.get("radius")).and_then(|v| v.as_num(ctx).ok()).map(|r| 2.0 * r))
                            .unwrap_or(0.085);
                        let spread = kw.get("spread").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.07);
                        let lean = kw.get("lean").or_else(|| kw.get("lean_deg"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(28.0);
                        let curl = kw.get("curl").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.18);
                        let facets_v = kw.get("facets").or_else(|| kw.get("segs")).or_else(|| kw.get("segments"))
                            .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(4.0);
                        let facets = crate::parse_count(facets_v, "facets", 3, ctx)?;
                        let tip_ratio = kw.get("tip_ratio").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.0);
                        mmcad_core::nature::make_tufts_cone_with_tip(
                            blades, height, width, spread, lean, curl, facets, tip_ratio, s_u64, op_id,
                        ).map_err(|e| format!("{ctx}: {e}"))
                    }
                    other => Err(format!("{ctx}: unknown tufts shape '{other}' (use 'cone' or 'pad')")),
                }
            }
            _ => unreachable!(),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn apply_nature_pipe_op(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        op_id: u32,
        ctx: &str,
    ) -> Result<PolyMesh, String> {
        match op_name {
            "hull" => {
                mmcad_core::nature::convex_hull_points(&mesh.verts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "subdivide" => {
                check_max_pos(pos, 1, ctx)?;
                let step = pick_arg(pos, kw, 0, &["step", "max_edge", "size"], ctx)?
                    .ok_or(format!("{ctx}: missing step"))?.as_num(ctx)?;
                mmcad_core::nature::subdivide_max_edge(&mesh, step, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "displace" => {
                check_max_pos(pos, 2, ctx)?;
                let mut field = if let Some(fv) = kw.get("field").or_else(|| pos.first()) {
                    match fv {
                        Val::Field(f) => **f,
                        Val::Str(s) => {
                            let kind = mmcad_core::nature::NoiseKind::parse(s)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                            mmcad_core::nature::NoiseField::new(kind, 1.5, 4, 1.4, Vec3::X, 1)
                        }
                        _ => return Err(format!("{ctx}: displace field must be noise/fbm/ridged/strata/waves or mode string")),
                    }
                } else if let Some(ms) = kw.get("mode") {
                    let kind = mmcad_core::nature::NoiseKind::parse(ms.as_str(ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    mmcad_core::nature::NoiseField::new(kind, 1.5, 4, 1.4, Vec3::X, 1)
                } else {
                    mmcad_core::nature::NoiseField::default()
                };
                if let Some(v) = kw.get("freq").or_else(|| kw.get("scale")) {
                    field.freq = v.as_num(ctx)?.abs().max(1e-4);
                }
                if let Some(v) = kw.get("octaves") {
                    field.octaves = crate::parse_count(v.as_num(ctx)?, "octaves", 1, ctx)?;
                }
                if let Some(v) = kw.get("warp") {
                    field.warp = v.as_num(ctx)?;
                }
                if let Some(v) = kw.get("seed") {
                    field.seed = mmcad_core::nature::seed_u64(v.as_num(ctx)?);
                }
                let amp = kw.get("amp").or_else(|| kw.get("amplitude")).or_else(|| pos.get(1))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.1);
                let step_opt = kw.get("step").map(|v| v.as_num(ctx)).transpose()?;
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
                let mut pin_bottom = kw.get("pin_bottom").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(true);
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
                        Val::List(pair) if pair.len() == 2 => {
                            Some((pair[0].as_num(ctx)?, pair[1].as_num(ctx)?))
                        }
                        _ => return Err(format!("{ctx}: fade must be (z_min, z_max), z_max, or false")),
                    }
                } else {
                    None
                };
                mmcad_core::nature::displace_mesh(&mesh, &field, amp, step_opt, dir_opt, fade_opt, pin_bottom, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "join" => self.eval_join_meshes(Some(mesh), pos, kw, ctx),
            "merge" => {
                let union_all = kw.get("union").map(|v| v.as_bool(ctx)).transpose()?.unwrap_or(false);
                let operand = pos.first().or_else(|| kw.get("other")).or_else(|| kw.get("parts"))
                    .ok_or(format!("{ctx}: missing mesh or list to merge"))?;
                self.mark_consumed_val(operand);
                let mut others = if matches!(operand, Val::List(_)) {
                    operand.as_mesh_list(ctx)?
                } else {
                    let mut v = vec![operand.as_mesh(ctx)?];
                    for extra in pos.iter().skip(1) {
                        self.mark_consumed_val(extra);
                        v.push(extra.as_mesh(ctx)?);
                    }
                    v
                };
                if union_all {
                    let mut u = mmcad_core::boolean::boolean_batch(&mesh, &others, BoolOp::Union, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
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
                check_max_pos(pos, 3, ctx)?;
                let mode_s = match pick_arg(pos, kw, 0, &["mode"], ctx)? {
                    Some(v) => require_non_empty(v.as_str(ctx)?, "mode", ctx)?,
                    None => "strata",
                };
                let mode = mmcad_core::bake::ShadeMode::parse(mode_s).map_err(|e| format!("{ctx}: {e}"))?;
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
                let c_base = if let Some(cv) = kw.get("color").or_else(|| pos.get(1)) {
                    let c = cv.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, ctx)?;
                    c
                } else {
                    def_base
                };
                let c_acc = if let Some(av) = kw.get("accent").or_else(|| pos.get(2)) {
                    let c = av.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, ctx)?;
                    c
                } else {
                    def_acc
                };
                let freq = kw.get("freq").or_else(|| kw.get("scale")).map(|v| v.as_num(ctx)).transpose()?.unwrap_or(2.2);
                let warp = kw.get("warp").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.3);
                let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                let tag_filter = kw.get("faces").or_else(|| kw.get("tag")).map(|v| v.as_str(ctx)).transpose()?;
                let existing_mat = if tag_filter.is_none() && mesh.materials.len() == 1 {
                    Some(mesh.materials[0].clone())
                } else {
                    None
                };
                let metallic = if let Some(mv) = kw.get("metallic").or_else(|| kw.get("m")) {
                    mv.as_num(ctx)? as f32
                } else if let Some(ref em) = existing_mat {
                    if def_m > 0.0 && em.metallic <= 0.0 { def_m } else { em.metallic }
                } else {
                    def_m
                };
                let roughness = if let Some(rv) = kw.get("roughness").or_else(|| kw.get("r")) {
                    rv.as_num(ctx)? as f32
                } else if let Some(ref em) = existing_mat {
                    em.roughness
                } else {
                    def_r
                };
                let mname_owned;
                let mname = if let Some(nv) = kw.get("name") {
                    nv.as_str(ctx)?
                } else if let Some(ref em) = existing_mat {
                    mname_owned = em.name.clone();
                    mname_owned.as_str()
                } else {
                    mode_s
                };

                let mut sh = mmcad_core::bake::SpatialShader::new(
                    mode,
                    [
                        (c_base.x as f32).clamp(0.0, 1.0),
                        (c_base.y as f32).clamp(0.0, 1.0),
                        (c_base.z as f32).clamp(0.0, 1.0),
                    ],
                    [
                        (c_acc.x as f32).clamp(0.0, 1.0),
                        (c_acc.y as f32).clamp(0.0, 1.0),
                        (c_acc.z as f32).clamp(0.0, 1.0),
                    ],
                    freq,
                    warp,
                    mmcad_core::nature::seed_u64(seed),
                );
                if let Some(ev) = kw.get("edge_accent").or_else(|| kw.get("ridge")).or_else(|| kw.get("bevel_accent")) {
                    sh.edge_accent = ev.as_num(ctx)?.clamp(0.0, 2.5);
                }
                if let Some(mv) = kw.get("moss") {
                    match mv {
                        Val::Bool(false) => sh.overlay_color = None,
                        Val::Bool(true) => sh.overlay_color = Some([0.22, 0.42, 0.16]),
                        _ => {
                            let mc = mv.as_vec3(ctx)?;
                            check_rgb_unit_range(self.scene, mc, ctx)?;
                            sh.overlay_color = Some([
                                (mc.x as f32).clamp(0.0, 1.0),
                                (mc.y as f32).clamp(0.0, 1.0),
                                (mc.z as f32).clamp(0.0, 1.0),
                            ]);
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
                check_max_pos(pos, 2, ctx)?;
                let mc = if let Some(cv) = kw.get("color").or_else(|| pos.first()) {
                    let c = cv.as_vec3(ctx)?;
                    check_rgb_unit_range(self.scene, c, ctx)?;
                    c
                } else {
                    Vec3::new(0.22, 0.42, 0.16)
                };
                let min_nz = kw.get("min_normal_z").or_else(|| kw.get("threshold")).or_else(|| pos.get(1))
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.55);
                let blend = kw.get("blend").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.18);
                let noise = kw.get("noise").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(0.16);
                let seed = kw.get("seed").map(|v| v.as_num(ctx)).transpose()?.unwrap_or(1.0);
                mmcad_core::bake::apply_slope_overlay(
                    &mut mesh,
                    [
                        (mc.x as f32).clamp(0.0, 1.0),
                        (mc.y as f32).clamp(0.0, 1.0),
                        (mc.z as f32).clamp(0.0, 1.0),
                    ],
                    min_nz,
                    blend,
                    noise,
                    mmcad_core::nature::seed_u64(seed),
                );
                Ok(mesh)
            }
            "bake" | "bake_texture" => {
                check_max_pos(pos, 1, ctx)?;
                let sz_v = pick_arg(pos, kw, 0, &["size", "tex_size", "res"], ctx)?
                    .map(|v| v.as_num(ctx)).transpose()?.unwrap_or(512.0);
                let tex_size = crate::parse_count(sz_v, "size", 64, ctx)? as u32;
                let stats = mmcad_core::bake::bake_mesh_texture(&mut mesh, tex_size)
                    .map_err(|e| format!("{ctx}: {e}"))?;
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
    ctx: &str,
) -> Result<(Option<String>, Option<Vec3>), String> {
    let mut sel_opt: Option<String> = None;
    let mut pt_opt: Option<Vec3> = None;
    if let Some(sv) = kw.get("selector").or_else(|| kw.get("hole")).or_else(|| kw.get("tag")) {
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
                if sel_opt.is_none() && !s.trim().is_empty() {
                    sel_opt = Some(s.to_string());
                }
            }
            Val::List(v) if v.len() == 2 && pt_opt.is_none() => {
                pt_opt = Some(Vec3::new(v[0].as_num(ctx)?, v[1].as_num(ctx)?, 0.0));
            }
            Val::List(_) | Val::Frame(_) if pt_opt.is_none() => {
                pt_opt = Some(pv.as_vec3(ctx)?);
            }
            _ => return Err(format!("{ctx}: selector must be a tag string or (x,y[,z]) point")),
        }
    }
    Ok((sel_opt, pt_opt))
}

fn eval_fillet2d_val(
    scene: &mut Scene,
    pts_v: &Val,
    pos_r: Option<&Val>,
    kw: &HashMap<String, Val>,
    ctx: &str,
) -> Result<Val, String> {
    let default_r = kw
        .get("r")
        .or_else(|| kw.get("radius"))
        .or(pos_r)
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(0.0);
    let closed = kw
        .get("closed")
        .map(|v| v.as_bool(ctx))
        .transpose()?
        .unwrap_or(true);
    let segs_v = kw
        .get("segs")
        .or_else(|| kw.get("segments"))
        .map(|v| v.as_num(ctx))
        .transpose()?
        .unwrap_or(8.0);
    let segs = crate::parse_count(segs_v, "segs", 1, ctx)?;
    warn_if_clamped(scene, "fillet2d", "segs", segs, 1, 64);

    let Val::List(items) = pts_v else {
        return Err(format!("{ctx}: expected list of (x, y) or (x, y, r) points"));
    };
    let mut corners = Vec::with_capacity(items.len());
    for it in items {
        let Val::List(tup) = it else {
            return Err(format!("{ctx}: each point must be (x, y) or (x, y, r)"));
        };
        match tup.len() {
            2 => corners.push((tup[0].as_num(ctx)?, tup[1].as_num(ctx)?, default_r)),
            3 => corners.push((tup[0].as_num(ctx)?, tup[1].as_num(ctx)?, tup[2].as_num(ctx)?)),
            _ => return Err(format!("{ctx}: each point must have 2 or 3 numbers")),
        }
    }
    let out = mmcad_core::curves::fillet_contour_2d(&corners, closed, segs)
        .map_err(|e| format!("{ctx}: {e}"))?;
    Ok(Val::List(
        out.into_iter()
            .map(|(x, y)| Val::List(vec![Val::Num(x), Val::Num(y)]))
            .collect(),
    ))
}

fn parse_pivot_vec3(pos: &[Val], kw: &HashMap<String, Val>, ctx: &str) -> Result<Vec3, String> {
    if !pos.is_empty() && !kw.is_empty() {
        return Err(format!(
            "{ctx}: cannot combine positional and keyword pivot arguments"
        ));
    }
    if let Some(av) = kw.get("at") {
        if kw.contains_key("x") || kw.contains_key("y") || kw.contains_key("z") {
            return Err(format!("{ctx}: cannot combine at= with x=/y=/z="));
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
        return Ok(Vec3::new(
            pos[0].as_num(ctx)?,
            pos[1].as_num(ctx)?,
            pos[2].as_num(ctx)?,
        ));
    }
    Err(format!("{ctx}: expected pivot(x, y, z) or pivot((x, y, z))"))
}

fn parse_socket_anchor(
    pos: &[Val],
    kw: &HashMap<String, Val>,
    ctx: &str,
) -> Result<(String, mmcad_core::mesh::SocketAnchor), String> {
    let name = kw
        .get("name")
        .or_else(|| pos.first())
        .ok_or(format!("{ctx}: missing socket name"))?
        .as_str(ctx)?
        .trim()
        .to_string();
    if name.is_empty() {
        return Err(format!("{ctx}: socket name must not be empty"));
    }
    let position = kw
        .get("at")
        .or_else(|| kw.get("pos"))
        .or_else(|| pos.get(1))
        .map(|v| v.as_vec3(ctx))
        .transpose()?
        .unwrap_or(Vec3::ZERO);
    let rotation_deg = kw
        .get("rot")
        .or_else(|| kw.get("rotate"))
        .or_else(|| pos.get(2))
        .map(|v| v.as_vec3(ctx))
        .transpose()?
        .unwrap_or(Vec3::ZERO);
    if !position.is_finite() || !rotation_deg.is_finite() {
        return Err(format!("{ctx}: socket position/rotation must be finite"));
    }
    Ok((
        name,
        mmcad_core::mesh::SocketAnchor {
            position,
            rotation_deg,
            extras: Vec::new(),
        },
    ))
}

fn val_to_extra_val(v: &Val, ctx: &str) -> Result<mmcad_core::mesh::ExtraVal, String> {
    match v {
        Val::None => Ok(mmcad_core::mesh::ExtraVal::Null),
        Val::Bool(b) => Ok(mmcad_core::mesh::ExtraVal::Bool(*b)),
        Val::Str(s) => Ok(mmcad_core::mesh::ExtraVal::Str(s.clone())),
        Val::Num(n) => {
            if !n.is_finite() || !(*n as f32).is_finite() {
                return Err(format!("{ctx}: extras number {n} is non-finite in f32"));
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
        _ => Err(format!("{ctx}: extras values must be bool, number, string, null, or list")),
    }
}

fn parse_extras_map(
    kw: &HashMap<String, Val>,
    ctx: &str,
) -> Result<mmcad_core::mesh::ExtrasMap, String> {
    let mut keys: Vec<&String> = kw.keys().collect();
    keys.sort_unstable();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        out.push((k.clone(), val_to_extra_val(&kw[k], ctx)?));
    }
    Ok(out)
}

fn parse_dir_2d(v: Option<&Val>, ctx: &str) -> Result<(f64, f64), String> {
    let Some(val) = v else {
        return Ok((1.0, 0.0));
    };
    match val {
        Val::List(items) if items.len() == 2 => {
            Ok((items[0].as_num(ctx)?, items[1].as_num(ctx)?))
        }
        Val::List(items) if items.len() == 3 => {
            Ok((items[0].as_num(ctx)?, items[1].as_num(ctx)?))
        }
        Val::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" | "right" => Ok((1.0, 0.0)),
            "-x" | "left" => Ok((-1.0, 0.0)),
            "y" | "+y" | "front" => Ok((0.0, 1.0)),
            "-y" | "back" => Ok((0.0, -1.0)),
            other => Err(format!(
                "{ctx}: unknown dir '{other}' (expected (dx, dy) or x|-x|y|-y)"
            )),
        },
        _ => Err(format!("{ctx}: dir must be (dx, dy) tuple or direction keyword")),
    }
}

fn apply_optional_crease(
    mesh: &mut PolyMesh,
    v: Option<&Val>,
    default_angle: Option<f64>,
    ctx: &str,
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
