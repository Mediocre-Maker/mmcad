//! Candidate B (Mmcad-DSL): Compact EBNF-specified positional line-oriented DSL.

use mmcad_core::boolean::BoolOp;
use mmcad_core::math::Vec3;
use mmcad_core::selector::{EdgeSelector, FaceSelector};
use mmcad_core::{PolyMesh, Scene};

#[cold]
#[inline(never)]
fn fmt_lc(line: usize, col: usize, args: std::fmt::Arguments<'_>) -> String {
    format!("line {line}, col {col}: {args}")
}

#[cold]
#[inline(never)]
fn fmt_lc_disp(line: usize, col: usize, err: &dyn std::fmt::Display) -> String {
    format!("line {line}, col {col}: {err}")
}

#[inline(always)]
fn err_lc<T>(line: usize, col: usize, args: std::fmt::Arguments<'_>) -> Result<T, String> {
    Err(fmt_lc(line, col, args))
}

#[inline(always)]
fn map_err_lc<T, E: std::fmt::Display>(res: Result<T, E>, line: usize, col: usize) -> Result<T, String> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(fmt_lc_disp(line, col, &e)),
    }
}

#[inline(never)]
fn parse_finite_atom(s: &str, full: &str, line: usize, col: usize) -> Result<f64, String> {
    let low = s.to_ascii_lowercase();
    if matches!(low.as_str(), "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf" | "infinity" | "+infinity" | "-infinity") {
        return err_lc(line, col, format_args!("non-finite numeric literal '{s}'"));
    }
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("line {line}, col {col}: expected number, got '{full}'"))?;
    if !v.is_finite() {
        return err_lc(line, col, format_args!("non-finite numeric literal '{s}'"));
    }
    Ok(v)
}

#[cold]
#[inline(never)]
fn parse_f(s: &str, line: usize, col: usize) -> Result<f64, String> {
    if let Some((a, b)) = s.split_once('/') {
        let x = parse_finite_atom(a, s, line, col)?;
        let y = parse_finite_atom(b, s, line, col)?;
        if y == 0.0 {
            return err_lc(line, col, format_args!("division by zero in '{s}'"));
        }
        let r = x / y;
        if !r.is_finite() {
            return err_lc(line, col, format_args!("non-finite numeric result in '{s}'"));
        }
        return Ok(r);
    }
    if let Some((a, b)) = s.split_once('%') {
        let x = parse_finite_atom(a, s, line, col)?;
        let y = parse_finite_atom(b, s, line, col)?;
        if y == 0.0 {
            return err_lc(line, col, format_args!("modulo by zero in '{s}'"));
        }
        let r = x % y;
        if !r.is_finite() {
            return err_lc(line, col, format_args!("non-finite numeric result in '{s}'"));
        }
        return Ok(r);
    }
    if let Some((a, b)) = s.split_once('*') {
        let x = parse_finite_atom(a, s, line, col)?;
        let y = parse_finite_atom(b, s, line, col)?;
        let r = x * y;
        if !r.is_finite() {
            return err_lc(line, col, format_args!("non-finite numeric result in '{s}'"));
        }
        return Ok(r);
    }
    parse_finite_atom(s, s, line, col)
}

#[inline(never)]
fn parse_axis_tok(s: &str, line: usize, col: usize) -> Result<char, String> {
    match s {
        "x" | "X" => Ok('x'),
        "y" | "Y" => Ok('y'),
        "z" | "Z" => Ok('z'),
        _ => err_lc(line, col, format_args!("invalid axis '{s}' (expected x, y, or z)")),
    }
}

#[inline(never)]
fn parse_pair(s: &str, line: usize, col: usize) -> Result<(f64, f64), String> {
    let Some((a, b)) = s.split_once(',') else {
        return err_lc(line, col, format_args!("expected 'r,z' pair, got '{s}'"));
    };
    Ok((parse_f(a, line, col)?, parse_f(b, line, col + a.len() + 1)?))
}

#[inline(never)]
fn parse_triple(s: &str, line: usize, col: usize) -> Result<Vec3, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return err_lc(line, col, format_args!("expected 'x,y,z' triple, got '{s}'"));
    }
    let c1 = col + parts[0].len() + 1;
    let c2 = c1 + parts[1].len() + 1;
    Ok(Vec3::new(
        parse_f(parts[0], line, col)?,
        parse_f(parts[1], line, c1)?,
        parse_f(parts[2], line, c2)?,
    ))
}

fn is_opt_kw(tok: &str) -> bool {
    matches!(tok, "@" | "z0" | "ax" | "rot")
}

fn is_axis_tok(tok: &str) -> bool {
    matches!(tok, "x" | "y" | "z" | "X" | "Y" | "Z")
}

fn is_prim_kw(tok: &str) -> bool {
    matches!(
        tok,
        "box" | "cyl" | "cone" | "sph" | "sphere" | "tor" | "torus" | "rev" | "arc" | "tube" | "ext2"
    )
}

#[cold]
fn tokenize_line(raw: &str) -> Vec<(String, usize)> {
    let chars: Vec<char> = raw.chars().collect();
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let start = i;
        let col = start + 1;
        if chars[i] == ',' {
            out.push((",".to_string(), col));
            i += 1;
            continue;
        }
        while i < chars.len() && !chars[i].is_whitespace() {
            if chars[i] == ',' {
                let next_ws = i + 1 >= chars.len() || chars[i + 1].is_whitespace();
                if next_ws {
                    break;
                }
            }
            i += 1;
        }
        let tok: String = chars[start..i].iter().collect();
        out.push((tok, col));
    }
    out
}

fn validate_compact_part_id(id: &str, line: usize, col: usize) -> Result<(), String> {
    if matches!(
        id,
        "pi" | "PI"
            | "all"
            | "def"
            | "assert"
            | "for"
            | "in"
            | "true"
            | "True"
            | "false"
            | "False"
            | "none"
            | "None"
            | "@"
            | "z0"
            | "rot"
    ) {
        return Err(format!(
            "line {line}, col {col}: cannot assign to reserved keyword '{id}'"
        ));
    }
    Ok(())
}

/// Parse a primitive expression starting at `tokens[idx]`, returning `(mesh, next_idx, multi_at)`.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn parse_prim(
    scene: &mut Scene,
    tokens: &[(String, usize)],
    mut idx: usize,
    line: usize,
) -> Result<(PolyMesh, usize, Vec<Vec3>), String> {
    if idx >= tokens.len() {
        return Err(format!("line {line}, col 1: expected primitive"));
    }
    let kind = tokens[idx].0.as_str();
    let kind_col = tokens[idx].1;
    idx += 1;
    let op_id = scene.next_op();
    let mut axis_opt: Option<char> = None;
    let mut mesh = match kind {
        "box" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}, col {kind_col}: box requires sx sy sz"));
            }
            let sx = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            let sy = parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?;
            let sz = parse_f(&tokens[idx + 2].0, line, tokens[idx + 2].1)?;
            idx += 3;
            if sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
                return Err(format!(
                    "line {line}, col {kind_col}: box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"
                ));
            }
            mmcad_core::primitives::make_box(sx, sy, sz, op_id)
        }
        "cyl" => {
            if idx + 2 > tokens.len() {
                return Err(format!("line {line}, col {kind_col}: cyl requires r h [segs] [ax]"));
            }
            let r = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            let h = parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?;
            idx += 2;
            if r <= 1e-9 || h <= 1e-9 {
                return Err(format!(
                    "line {line}, col {kind_col}: cyl requires positive radius and height (r={r}, h={h})"
                ));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(&tokens[idx].0) && !is_axis_tok(&tokens[idx].0) {
                let ctx = format!("line {line}, col {}: cyl", tokens[idx].1);
                segs = crate::parse_count(parse_f(&tokens[idx].0, line, tokens[idx].1)?, "segs", 3, &ctx)?;
                idx += 1;
            }
            if idx < tokens.len() && is_axis_tok(&tokens[idx].0) {
                axis_opt = Some(parse_axis_tok(&tokens[idx].0, line, tokens[idx].1)?);
                idx += 1;
            }
            mmcad_core::primitives::make_cylinder(r, h, segs, op_id)
        }
        "cone" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}, col {kind_col}: cone requires r0 r1 h [segs] [ax]"));
            }
            let r0 = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            let r1 = parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?;
            let h = parse_f(&tokens[idx + 2].0, line, tokens[idx + 2].1)?;
            idx += 3;
            if h <= 1e-9 || r0 < 0.0 || r1 < 0.0 || r0.max(r1) <= 1e-9 {
                return Err(format!(
                    "line {line}, col {kind_col}: cone requires positive height and at least one positive radius"
                ));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(&tokens[idx].0) && !is_axis_tok(&tokens[idx].0) {
                let ctx = format!("line {line}, col {}: cone", tokens[idx].1);
                segs = crate::parse_count(parse_f(&tokens[idx].0, line, tokens[idx].1)?, "segs", 3, &ctx)?;
                idx += 1;
            }
            if idx < tokens.len() && is_axis_tok(&tokens[idx].0) {
                axis_opt = Some(parse_axis_tok(&tokens[idx].0, line, tokens[idx].1)?);
                idx += 1;
            }
            mmcad_core::primitives::make_cone(r0, r1, h, segs, op_id)
        }
        "sph" | "sphere" => {
            if idx >= tokens.len() {
                return Err(format!("line {line}, col {kind_col}: sph requires r"));
            }
            let r = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            idx += 1;
            if r <= 1e-9 {
                return Err(format!("line {line}, col {kind_col}: sphere requires positive radius (r={r})"));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(&tokens[idx].0) {
                let ctx = format!("line {line}, col {}: sph", tokens[idx].1);
                segs = crate::parse_count(parse_f(&tokens[idx].0, line, tokens[idx].1)?, "segs", 4, &ctx)?;
                idx += 1;
            }
            mmcad_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
        }
        "tor" | "torus" => {
            if idx + 2 > tokens.len() {
                return Err(format!("line {line}, col {kind_col}: tor requires R r"));
            }
            let maj = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            let min = parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?;
            idx += 2;
            if maj <= 1e-9 || min <= 1e-9 {
                return Err(format!(
                    "line {line}, col {kind_col}: torus requires positive major and minor radii"
                ));
            }
            mmcad_core::primitives::make_torus(maj, min, 32, 16, op_id)
        }
        "rev" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}, col {kind_col}: rev requires segs r0,z0 r1,z1 ..."));
            }
            let ctx = format!("line {line}, col {}: rev", tokens[idx].1);
            let segs = crate::parse_count(parse_f(&tokens[idx].0, line, tokens[idx].1)?, "segs", 3, &ctx)?;
            idx += 1;
            let mut prof = Vec::new();
            while idx < tokens.len() && !is_opt_kw(&tokens[idx].0) {
                prof.push(parse_pair(&tokens[idx].0, line, tokens[idx].1)?);
                idx += 1;
            }
            mmcad_core::primitives::make_revolve(&prof, segs, op_id)
                .map_err(|e| format!("line {line}, col {kind_col}: {e}"))?
        }
        "arc" => {
            if idx + 8 > tokens.len() {
                return Err(format!(
                    "line {line}, col {kind_col}: arc requires cx cy cz rx rz a0 a1 r [segs]"
                ));
            }
            let c = Vec3::new(
                parse_f(&tokens[idx].0, line, tokens[idx].1)?,
                parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?,
                parse_f(&tokens[idx + 2].0, line, tokens[idx + 2].1)?,
            );
            let rx = parse_f(&tokens[idx + 3].0, line, tokens[idx + 3].1)?;
            let rz = parse_f(&tokens[idx + 4].0, line, tokens[idx + 4].1)?;
            let a0 = parse_f(&tokens[idx + 5].0, line, tokens[idx + 5].1)?;
            let a1 = parse_f(&tokens[idx + 6].0, line, tokens[idx + 6].1)?;
            let r = parse_f(&tokens[idx + 7].0, line, tokens[idx + 7].1)?;
            idx += 8;
            let mut segs = 16usize;
            if idx < tokens.len() && !is_opt_kw(&tokens[idx].0) {
                let ctx = format!("line {line}, col {}: arc", tokens[idx].1);
                segs = crate::parse_count(parse_f(&tokens[idx].0, line, tokens[idx].1)?, "segs", 1, &ctx)?;
                idx += 1;
            }
            mmcad_core::primitives::make_arc_tube(c, rx, rz, a0, a1, r, segs, 12, op_id)
                .map_err(|e| format!("line {line}, col {kind_col}: {e}"))?
        }
        "tube" => {
            if idx + 3 > tokens.len() {
                return Err(format!(
                    "line {line}, col {kind_col}: tube requires r x0,y0,z0 x1,y1,z1 ..."
                ));
            }
            let r = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            idx += 1;
            let mut pts = Vec::new();
            while idx < tokens.len() && !is_opt_kw(&tokens[idx].0) {
                pts.push(parse_triple(&tokens[idx].0, line, tokens[idx].1)?);
                idx += 1;
            }
            mmcad_core::primitives::make_tube(&pts, r, 12, false, op_id)
                .map_err(|e| format!("line {line}, col {kind_col}: {e}"))?
        }
        "ext2" => {
            if idx + 5 > tokens.len() {
                return Err(format!(
                    "line {line}, col {kind_col}: ext2 requires z0 z1 x0,y0 x1,y1 x2,y2 ..."
                ));
            }
            let z0 = parse_f(&tokens[idx].0, line, tokens[idx].1)?;
            let z1 = parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?;
            idx += 2;
            let mut pts = Vec::new();
            while idx < tokens.len() && !is_opt_kw(&tokens[idx].0) {
                pts.push(parse_pair(&tokens[idx].0, line, tokens[idx].1)?);
                idx += 1;
            }
            mmcad_core::primitives::make_extrude_2d(&pts, z0, z1, op_id)
                .map_err(|e| format!("line {line}, col {kind_col}: {e}"))?
        }
        _ => return Err(format!("line {line}, col {kind_col}: unknown primitive '{kind}'")),
    };

    // Parse trailing opts: ax, rot, z0, @ x y z [, x y z ...]
    let mut placements: Vec<Vec3> = Vec::new();
    let mut seen_at = false;
    let mut z0_opt: Option<f64> = None;
    let mut rot_opt: Option<Vec3> = None;

    while idx < tokens.len() {
        let opt = tokens[idx].0.as_str();
        let col = tokens[idx].1;
        match opt {
            "ax" => {
                if axis_opt.is_some() {
                    return Err(format!("line {line}, col {col}: duplicate axis option 'ax'"));
                }
                if idx + 1 >= tokens.len() {
                    return Err(format!("line {line}, col {col}: ax requires x, y, or z"));
                }
                axis_opt = Some(parse_axis_tok(&tokens[idx + 1].0, line, tokens[idx + 1].1)?);
                idx += 2;
            }
            "rot" => {
                if rot_opt.is_some() {
                    return Err(format!("line {line}, col {col}: duplicate option 'rot'"));
                }
                if idx + 4 > tokens.len() {
                    return Err(format!("line {line}, col {col}: rot requires rx ry rz"));
                }
                rot_opt = Some(Vec3::new(
                    parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?,
                    parse_f(&tokens[idx + 2].0, line, tokens[idx + 2].1)?,
                    parse_f(&tokens[idx + 3].0, line, tokens[idx + 3].1)?,
                ));
                idx += 4;
            }
            "z0" => {
                if z0_opt.is_some() {
                    return Err(format!("line {line}, col {col}: duplicate option 'z0'"));
                }
                if idx + 2 > tokens.len() {
                    return Err(format!("line {line}, col {col}: z0 requires value"));
                }
                z0_opt = Some(parse_f(&tokens[idx + 1].0, line, tokens[idx + 1].1)?);
                idx += 2;
            }
            "@" => {
                if seen_at {
                    return Err(format!("line {line}, col {col}: duplicate option '@'"));
                }
                seen_at = true;
                idx += 1;
                let mut group: Vec<&(String, usize)> = Vec::new();
                while idx < tokens.len() {
                    if tokens[idx].0 == "," {
                        if !group.is_empty() {
                            if group.len() != 3 {
                                return Err(format!(
                                    "line {line}, col {}: '@' placement expects 'x y z'",
                                    group[0].1
                                ));
                            }
                            placements.push(Vec3::new(
                                parse_f(&group[0].0, line, group[0].1)?,
                                parse_f(&group[1].0, line, group[1].1)?,
                                parse_f(&group[2].0, line, group[2].1)?,
                            ));
                            group.clear();
                        }
                        idx += 1;
                        continue;
                    }
                    if is_opt_kw(&tokens[idx].0) {
                        break;
                    }
                    group.push(&tokens[idx]);
                    idx += 1;
                }
                if !group.is_empty() {
                    if group.len() != 3 {
                        return Err(format!(
                            "line {line}, col {}: '@' placement expects 'x y z'",
                            group[0].1
                        ));
                    }
                    placements.push(Vec3::new(
                        parse_f(&group[0].0, line, group[0].1)?,
                        parse_f(&group[1].0, line, group[1].1)?,
                        parse_f(&group[2].0, line, group[2].1)?,
                    ));
                }
                if placements.is_empty() {
                    return Err(format!("line {line}, col {col}: '@' requires 'x y z'"));
                }
            }
            other => {
                return Err(format!(
                    "line {line}, col {col}: unexpected trailing token '{other}'"
                ));
            }
        }
    }

    match axis_opt.unwrap_or('z') {
        'x' => mesh.rotate_deg(0.0, 90.0, 0.0),
        'y' => mesh.rotate_deg(90.0, 0.0, 0.0),
        _ => {}
    }
    if let Some(r) = rot_opt {
        mesh.rotate_deg(r.x, r.y, r.z);
    }
    if let Some(z0) = z0_opt {
        let bb = mesh.aabb();
        if bb.is_valid() {
            mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
        }
    }
    if placements.is_empty() {
        placements.push(Vec3::ZERO);
    }
    Ok((mesh, idx, placements))
}

#[cold]
fn check_exact_args(
    tokens: &[(String, usize)],
    expected: usize,
    cmd: &str,
    line: usize,
) -> Result<(), String> {
    if tokens.len() != expected {
        let col = tokens.get(expected).map_or(tokens[0].1, |t| t.1);
        return Err(format!(
            "line {line}, col {col}: {cmd} expects {} argument(s), got {}",
            expected.saturating_sub(1),
            tokens.len().saturating_sub(1)
        ));
    }
    Ok(())
}

#[cold]
fn check_max_args(
    tokens: &[(String, usize)],
    max: usize,
    cmd: &str,
    line: usize,
) -> Result<(), String> {
    if tokens.len() > max {
        let col = tokens[max].1;
        return Err(format!(
            "line {line}, col {col}: unexpected extra argument '{}'",
            tokens[max].0
        ));
    }
    let _ = cmd;
    Ok(())
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn eval_compact(scene: &mut Scene, src: &str) -> Result<(), String> {
    let mut logical_lines: Vec<(usize, String)> = Vec::new();
    let mut cur_start = 1usize;
    let mut cur_buf = String::new();
    let mut continuing = false;
    for (li, raw_line) in src.split('\n').enumerate() {
        let line_no = li + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let code_part = line.split('#').next().unwrap_or("");
        let trimmed_end = code_part.trim_end_matches([' ', '\t']);
        if !continuing {
            cur_start = line_no;
            cur_buf.clear();
        }
        if let Some(prefix) = trimmed_end.strip_suffix('\\') {
            cur_buf.push_str(prefix);
            cur_buf.push(' ');
            continuing = true;
        } else {
            cur_buf.push_str(code_part);
            logical_lines.push((cur_start, std::mem::take(&mut cur_buf)));
            continuing = false;
        }
    }
    if continuing && !cur_buf.trim().is_empty() {
        logical_lines.push((cur_start, cur_buf));
    }
    let mut stmts = 0usize;
    for (line, raw_line) in logical_lines {
        if raw_line.trim().is_empty() {
            continue;
        }
        stmts += 1;
        if scene.max_statements > 0 && stmts > scene.max_statements {
            return Err(format!(
                "script exceeds maximum statement limit ({})",
                scene.max_statements
            ));
        }
        let tokens = tokenize_line(&raw_line);
        if tokens.is_empty() {
            continue;
        }
        let cmd = tokens[0].0.as_str();
        let cmd_col = tokens[0].1;
        match cmd {
            "new" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}, col {cmd_col}: new requires ID prim..."));
                }
                let id = tokens[1].0.as_str();
                validate_compact_part_id(id, line, tokens[1].1)?;
                let (mut mesh, _, placements) = parse_prim(scene, &tokens, 2, line)?;
                if placements.len() > 1 {
                    return err_lc(
                        line,
                        cmd_col,
                        format_args!("multiple '@' placements are only valid on add/sub/int"),
                    );
                }
                if placements[0].len_sq() > 1e-12 {
                    mesh.translate(placements[0]);
                }
                if mesh.verts.iter().any(|v| !v.is_finite()) {
                    return err_lc(
                        line,
                        cmd_col,
                        format_args!("non-finite vertex coordinates after transform"),
                    );
                }
                map_err_lc(scene.set_part(id, mesh), line, cmd_col)?;
            }
            "add" | "sub" | "int" => {
                if tokens.len() < 3 {
                    return Err(format!(
                        "line {line}, col {cmd_col}: {cmd} requires TARGET (PART | prim...)"
                    ));
                }
                let target = tokens[1].0.as_str();
                let op_kind = match cmd {
                    "add" => BoolOp::Union,
                    "sub" => BoolOp::Difference,
                    _ => BoolOp::Intersect,
                };
                if is_prim_kw(&tokens[2].0) {
                    let (prim_mesh, _, placements) = parse_prim(scene, &tokens, 2, line)?;
                    let mut cur = (**scene
                        .get_part(target)
                        .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?)
                    .clone();
                    for p in placements {
                        let mut inst = prim_mesh.clone();
                        if p.len_sq() > 1e-12 {
                            inst.translate(p);
                        }
                        let op_id = scene.next_op();
                        cur = mmcad_core::boolean::boolean_op(&cur, &inst, op_kind, None, op_id)
                            .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
                    }
                    scene
                        .set_part(target, cur)
                        .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
                } else {
                    check_exact_args(&tokens, 3, cmd, line)?;
                    let other = tokens[2].0.as_str();
                    scene
                        .boolean_parts(target, other, op_kind, false)
                        .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
                }
            }
            "bev" => {
                if tokens.len() < 4 {
                    return Err(format!(
                        "line {line}, col {cmd_col}: bev requires ID edge_sel width [segs]"
                    ));
                }
                check_max_args(&tokens, 5, "bev", line)?;
                let sel = EdgeSelector::parse_simple(&tokens[2].0)
                    .map_err(|e| format!("line {line}, col {}: {e}", tokens[2].1))?;
                let w = parse_f(&tokens[3].0, line, tokens[3].1)?;
                let segs = if tokens.len() > 4 {
                    let ctx = format!("line {line}, col {}: bev", tokens[4].1);
                    crate::parse_count(parse_f(&tokens[4].0, line, tokens[4].1)?, "segs", 1, &ctx)?
                } else {
                    1
                };
                scene
                    .bevel(&tokens[1].0, &sel, w, segs)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "shl" => {
                if tokens.len() < 3 {
                    return Err(format!(
                        "line {line}, col {cmd_col}: shl requires ID thickness [open|closed]"
                    ));
                }
                check_max_args(&tokens, 4, "shl", line)?;
                let t = parse_f(&tokens[2].0, line, tokens[2].1)?;
                let open_top = match tokens.get(3) {
                    None => true,
                    Some((s, _)) if s == "open" => true,
                    Some((s, _)) if s == "closed" => false,
                    Some((s, c)) => {
                        return Err(format!(
                            "line {line}, col {c}: invalid shl mode '{s}' (expected open or closed)"
                        ));
                    }
                };
                scene
                    .shell(&tokens[1].0, t, open_top)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "ext" => {
                check_exact_args(&tokens, 4, "ext", line)?;
                let sel = FaceSelector::parse_simple(&tokens[2].0)
                    .map_err(|e| format!("line {line}, col {}: {e}", tokens[2].1))?;
                let dist = parse_f(&tokens[3].0, line, tokens[3].1)?;
                scene
                    .extrude(&tokens[1].0, &sel, dist, None)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "ins" => {
                if tokens.len() < 4 {
                    return Err(format!(
                        "line {line}, col {cmd_col}: ins requires ID face_sel amt [depth]"
                    ));
                }
                check_max_args(&tokens, 5, "ins", line)?;
                let sel = FaceSelector::parse_simple(&tokens[2].0)
                    .map_err(|e| format!("line {line}, col {}: {e}", tokens[2].1))?;
                let amt = parse_f(&tokens[3].0, line, tokens[3].1)?;
                let depth = if tokens.len() > 4 {
                    parse_f(&tokens[4].0, line, tokens[4].1)?
                } else {
                    0.0
                };
                scene
                    .inset(&tokens[1].0, &sel, amt, depth)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "subdiv" => {
                check_exact_args(&tokens, 3, "subdiv", line)?;
                let ctx = format!("line {line}, col {}: subdiv", tokens[2].1);
                let lv = crate::parse_count(parse_f(&tokens[2].0, line, tokens[2].1)?, "levels", 0, &ctx)?;
                scene
                    .subsurf(&tokens[1].0, lv)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "mov" => {
                check_exact_args(&tokens, 5, "mov", line)?;
                let v = Vec3::new(
                    parse_f(&tokens[2].0, line, tokens[2].1)?,
                    parse_f(&tokens[3].0, line, tokens[3].1)?,
                    parse_f(&tokens[4].0, line, tokens[4].1)?,
                );
                scene
                    .transform(&tokens[1].0, v, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0))
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "rot" => {
                check_exact_args(&tokens, 5, "rot", line)?;
                let r = Vec3::new(
                    parse_f(&tokens[2].0, line, tokens[2].1)?,
                    parse_f(&tokens[3].0, line, tokens[3].1)?,
                    parse_f(&tokens[4].0, line, tokens[4].1)?,
                );
                scene
                    .transform(&tokens[1].0, Vec3::ZERO, r, Vec3::new(1.0, 1.0, 1.0))
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "scl" => {
                check_exact_args(&tokens, 5, "scl", line)?;
                let s = Vec3::new(
                    parse_f(&tokens[2].0, line, tokens[2].1)?,
                    parse_f(&tokens[3].0, line, tokens[3].1)?,
                    parse_f(&tokens[4].0, line, tokens[4].1)?,
                );
                scene
                    .transform(&tokens[1].0, Vec3::ZERO, Vec3::ZERO, s)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "z0" => {
                check_exact_args(&tokens, 3, "z0", line)?;
                scene
                    .align_bottom_z(&tokens[1].0, parse_f(&tokens[2].0, line, tokens[2].1)?)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "mir" => {
                check_exact_args(&tokens, 3, "mir", line)?;
                let ax = parse_axis_tok(&tokens[2].0, line, tokens[2].1)?;
                scene
                    .mirror(&tokens[1].0, ax, true)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "del" => {
                check_exact_args(&tokens, 2, "del", line)?;
                scene
                    .remove_part(&tokens[1].0)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "ckpt" => {
                check_exact_args(&tokens, 2, "ckpt", line)?;
                scene.checkpoint(&tokens[1].0);
            }
            "rb" => {
                check_exact_args(&tokens, 2, "rb", line)?;
                scene
                    .rollback(&tokens[1].0)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "undo" => {
                check_exact_args(&tokens, 1, "undo", line)?;
                scene
                    .undo()
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "unit" | "units" => {
                check_exact_args(&tokens, 2, cmd, line)?;
                scene.unit = mmcad_core::LengthUnit::parse(&tokens[1].0)
                    .map_err(|e| format!("line {line}, col {}: {e}", tokens[1].1))?;
            }
            "join" => {
                if tokens.len() < 3 {
                    return Err(format!(
                        "line {line}, col {cmd_col}: join requires TARGET PART [PART...]"
                    ));
                }
                let target = tokens[1].0.as_str();
                let others: Vec<&str> = tokens[2..].iter().map(|(s, _)| s.as_str()).collect();
                scene
                    .join_parts(target, &others, false)
                    .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
            }
            "intent" => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}, col {cmd_col}: intent requires [ID] NOTE"));
                }
                if tokens.len() >= 3 && scene.get_part(&tokens[1].0).is_ok() {
                    let note = tokens[2..]
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                        .trim_matches('"')
                        .trim_matches('\'')
                        .to_string();
                    if note.trim().is_empty() {
                        return Err(format!("line {line}, col {}: intent note must not be empty", tokens[2].1));
                    }
                    scene
                        .add_part_intent(&tokens[1].0, &note)
                        .map_err(|e| format!("line {line}, col {cmd_col}: {e}"))?;
                } else {
                    let note = tokens[1..]
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                        .trim_matches('"')
                        .trim_matches('\'')
                        .to_string();
                    if note.trim().is_empty() {
                        return Err(format!("line {line}, col {}: intent note must not be empty", tokens[1].1));
                    }
                    scene.add_scene_intent(&note);
                }
            }
            // Allow omitting 'new' shorthand: `box ID sx sy sz`
            other if is_prim_kw(other) => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}, col {cmd_col}: {other} requires ID ..."));
                }
                let id = tokens[1].0.as_str();
                validate_compact_part_id(id, line, tokens[1].1)?;
                let mut reordered = Vec::with_capacity(tokens.len() - 1);
                reordered.push(tokens[0].clone());
                reordered.extend(tokens[2..].iter().cloned());
                let (mut mesh, _, placements) = parse_prim(scene, &reordered, 0, line)?;
                if placements.len() > 1 {
                    return err_lc(
                        line,
                        cmd_col,
                        format_args!("multiple '@' placements are only valid on add/sub/int"),
                    );
                }
                if placements[0].len_sq() > 1e-12 {
                    mesh.translate(placements[0]);
                }
                if mesh.verts.iter().any(|v| !v.is_finite()) {
                    return err_lc(
                        line,
                        cmd_col,
                        format_args!("non-finite vertex coordinates after transform"),
                    );
                }
                map_err_lc(scene.set_part(id, mesh), line, cmd_col)?;
            }
            other => {
                return Err(format!(
                    "line {line}, col {cmd_col}: unknown command '{other}'"
                ));
            }
        }
    }
    Ok(())
}
