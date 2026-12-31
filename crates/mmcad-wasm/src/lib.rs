//! Zero-dependency WebAssembly C-ABI bridge for `mmcad` (runs in Node.js, Deno, Bun, and browsers).
//! Build with:
//!   cargo build --release --target wasm32-unknown-unknown --manifest-path crates/mmcad-wasm/Cargo.toml

use mmcad_core::{LengthUnit, MeshInvariants, PrintCheckConfig, RenderView, Scene};
use mmcad_lang::{eval_script, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::cell::RefCell;

struct WasmState {
    next_id: u32,
    sessions: Vec<(u32, Scene)>,
    result_buf: Vec<u8>,
    result_is_err: u32,
}

impl WasmState {
    fn new() -> Self {
        Self {
            next_id: 1,
            sessions: Vec::new(),
            result_buf: Vec::new(),
            result_is_err: 0,
        }
    }

    fn get(&self, id: u32) -> Option<&Scene> {
        self.sessions.iter().find(|(k, _)| *k == id).map(|(_, s)| s)
    }

    fn get_mut(&mut self, id: u32) -> Option<&mut Scene> {
        self.sessions.iter_mut().find(|(k, _)| *k == id).map(|(_, s)| s)
    }

    fn set_ok_bytes(&mut self, bytes: Vec<u8>) -> u32 {
        self.result_buf = bytes;
        self.result_is_err = 0;
        self.result_buf.len() as u32
    }

    fn set_ok_str(&mut self, s: impl Into<String>) -> u32 {
        self.set_ok_bytes(s.into().into_bytes())
    }

    fn set_err(&mut self, msg: impl Into<String>) -> u32 {
        self.result_buf = msg.into().into_bytes();
        self.result_is_err = 1;
        self.result_buf.len() as u32
    }
}

thread_local! {
    static STATE: RefCell<WasmState> = RefCell::new(WasmState::new());
}

unsafe fn read_utf8(ptr: *const u8, len: usize) -> Result<String, String> {
    if len == 0 {
        return Ok(String::new());
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    std::str::from_utf8(slice)
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid utf-8: {e}"))
}

#[no_mangle]
pub extern "C" fn mmcad_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len.max(1));
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len.max(1));
        }
    }
}

#[no_mangle]
pub extern "C" fn mmcad_result_ptr() -> *const u8 {
    STATE.with(|st| st.borrow().result_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn mmcad_result_len() -> u32 {
    STATE.with(|st| st.borrow().result_buf.len() as u32)
}

#[no_mangle]
pub extern "C" fn mmcad_result_is_err() -> u32 {
    STATE.with(|st| st.borrow().result_is_err)
}

/// Return language spec (dialect: 0=pipe, 1=compact) or GBNF grammar (gbnf != 0).
#[no_mangle]
pub extern "C" fn mmcad_spec(dialect: u32, gbnf: u32) -> u32 {
    let text = if gbnf != 0 {
        SPEC_PIPE_GBNF
    } else if dialect == 1 {
        SPEC_COMPACT
    } else {
        SPEC_PIPE
    };
    STATE.with(|st| st.borrow_mut().set_ok_str(text))
}

/// Look up a single symbol or topic spec string.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_spec_lookup(ptr: *const u8, len: usize, prefer_symbol: u32) -> u32 {
    let query = match unsafe { read_utf8(ptr, len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let res = if prefer_symbol != 0 {
        if let Some(sym) = mmcad_lang::spec_symbol(&query) {
            Ok(sym)
        } else {
            mmcad_lang::spec_topic(&query)
        }
    } else {
        mmcad_lang::spec_topic(&query)
    };
    STATE.with(|st| match res {
        Ok(s) => st.borrow_mut().set_ok_str(s),
        Err(e) => st.borrow_mut().set_err(e),
    })
}

#[no_mangle]
pub extern "C" fn mmcad_session_new() -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let id = s.next_id;
        s.next_id = s.next_id.wrapping_add(1).max(1);
        s.sessions.push((id, Scene::new()));
        id
    })
}

#[no_mangle]
pub extern "C" fn mmcad_session_free(id: u32) {
    STATE.with(|st| {
        st.borrow_mut().sessions.retain(|(k, _)| *k != id);
    });
}

fn splice_json_fields(base: &str, fields: &[(&str, &str)]) -> String {
    if !base.starts_with('{') {
        return base.to_string();
    }
    let mut out = String::with_capacity(base.len() + 64);
    out.push('{');
    for &(k, v) in fields {
        let vs = serde_json::to_string(v).unwrap_or_else(|_| "\"\"".to_string());
        out.push('"');
        out.push_str(k);
        out.push_str("\":");
        out.push_str(&vs);
        out.push(',');
    }
    out.push_str(&base[1..]);
    out
}

fn err_json(msg: &str) -> String {
    let ms = serde_json::to_string(msg).unwrap_or_else(|_| "\"err\"".to_string());
    format!("{{\"ok\":false,\"error\":{ms}}}")
}

/// Evaluate script in session; sets result buffer to JSON Observation (or error string).
/// dialect: 0 = pipe, 1 = compact.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_eval(
    id: u32,
    code_ptr: *const u8,
    code_len: usize,
    dialect: u32,
    strict: u32,
) -> u32 {
    let code = match unsafe { read_utf8(code_ptr, code_len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let d = if dialect == 1 { Dialect::Compact } else { Dialect::Pipe };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        scene.strict_manifold = strict != 0;
        match eval_script(scene, d, &code) {
            Ok(obs) => {
                let payload = serde_json::to_string(&obs).unwrap_or_else(|e| err_json(&e.to_string()));
                s.set_ok_str(payload)
            }
            Err(e) => s.set_err(e),
        }
    })
}

/// Evaluate script in session with an inline `--variant 'k=v;...'` binding override.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_eval_variant(
    id: u32,
    code_ptr: *const u8,
    code_len: usize,
    var_ptr: *const u8,
    var_len: usize,
    strict: u32,
) -> u32 {
    let code = match unsafe { read_utf8(code_ptr, code_len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let var_spec = match unsafe { read_utf8(var_ptr, var_len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let variant = match mmcad_lang::parse_variant_spec(&var_spec) {
        Ok(v) => v,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        scene.strict_manifold = strict != 0;
        match mmcad_lang::eval_script_with_variant(scene, Dialect::Pipe, &code, &variant) {
            Ok(obs) => {
                let payload = match serde_json::to_string(&obs) {
                    Ok(base) => splice_json_fields(
                        &base,
                        &[("variant", &variant.raw), ("slug", &variant.slug)],
                    ),
                    Err(e) => err_json(&e.to_string()),
                };
                s.set_ok_str(payload)
            }
            Err(e) => s.set_err(e),
        }
    })
}

/// Inspect current scene state without mutating it.
#[no_mangle]
pub extern "C" fn mmcad_session_inspect(id: u32) -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let obs = scene.observe(0.0, None);
        let payload = serde_json::to_string(&obs).unwrap_or_else(|e| err_json(&e.to_string()));
        s.set_ok_str(payload)
    })
}

/// Transactional control: action = checkpoint|rollback|undo|reset.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_tx(
    id: u32,
    action_ptr: *const u8,
    action_len: usize,
    tag_ptr: *const u8,
    tag_len: usize,
) -> u32 {
    let action = match unsafe { read_utf8(action_ptr, action_len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let tag = match unsafe { read_utf8(tag_ptr, tag_len) } {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => "default".to_string(),
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let res: Result<String, String> = match action.as_str() {
            "checkpoint" => {
                scene.checkpoint(&tag);
                Ok(format!("OK checkpoint '{tag}' saved (parts={})", scene.part_names().len()))
            }
            "rollback" => scene
                .rollback(&tag)
                .map(|_| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                .map_err(|e| e.to_string()),
            "undo" => scene
                .undo()
                .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                .map_err(|e| e.to_string()),
            "reset" => {
                *scene = Scene::new();
                Ok("OK scene reset".into())
            }
            other => Err(format!("unknown tx action '{other}'")),
        };
        match res {
            Ok(msg) => s.set_ok_str(msg),
            Err(e) => s.set_err(e),
        }
    })
}

/// Export mesh bytes for format (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`, `svg`, `png`).
/// `part_len == 0` exports the default merged/latest part.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_export(
    id: u32,
    ext_ptr: *const u8,
    ext_len: usize,
    part_ptr: *const u8,
    part_len: usize,
    size: u32,
) -> u32 {
    mmcad_session_export_opts(id, ext_ptr, ext_len, part_ptr, part_len, size, 0, std::ptr::null(), 0)
}

/// Export mesh or full scene bytes with explicit `is_scene` and PNG `view` options.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_export_opts(
    id: u32,
    ext_ptr: *const u8,
    ext_len: usize,
    part_ptr: *const u8,
    part_len: usize,
    size: u32,
    is_scene: u32,
    view_ptr: *const u8,
    view_len: usize,
) -> u32 {
    let ext = match unsafe { read_utf8(ext_ptr, ext_len) } {
        Ok(s) => s.trim_start_matches('.').to_lowercase(),
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let part_opt = match unsafe { read_utf8(part_ptr, part_len) } {
        Ok(s) if !s.is_empty() => Some(s),
        Ok(_) => None,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let view = match unsafe { read_utf8(view_ptr, view_len) } {
        Ok(s) if !s.trim().is_empty() => match RenderView::parse(&s) {
            Ok(v) => v,
            Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
        },
        Ok(_) => RenderView::Quad,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let scene_flag = (is_scene & 1) != 0;
    let quantize_flag = (is_scene & 2) != 0;
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let bytes_res = if scene_flag {
            match ext.as_str() {
                "png" => {
                    let sz = if size == 0 { 512 } else { size as usize };
                    scene.render_scene_preview_bytes(sz, view).map_err(|e| e.to_string())
                }
                "svg" => match scene.all_parts_merged() {
                    Ok(mesh) => mmcad_core::render::render_blueprint_svg_string(&mesh, "mmcad_scene")
                        .map(|svg| svg.into_bytes()),
                    Err(e) => Err(e.to_string()),
                },
                "glb" | "" => scene
                    .export_scene_glb_with_opts(true, scene.unit, quantize_flag)
                    .map(|(bytes, _)| bytes)
                    .map_err(|e| e.to_string()),
                other => match scene.all_parts_merged() {
                    Ok(mesh) => mmcad_core::export::export_mesh_bytes_with_opts(&mesh, other, scene.unit, quantize_flag),
                    Err(e) => Err(e.to_string()),
                },
            }
        } else {
            match ext.as_str() {
                "png" => {
                    let mesh = match scene.merged_mesh(part_opt.as_deref()) {
                        Ok(m) => m,
                        Err(e) => return s.set_err(e.to_string()),
                    };
                    let sz = if size == 0 { 512 } else { size as usize };
                    mmcad_core::render::render_view_png_bytes(&mesh, sz, view)
                }
                "svg" => {
                    let mesh = match scene.merged_mesh(part_opt.as_deref()) {
                        Ok(m) => m,
                        Err(e) => return s.set_err(e.to_string()),
                    };
                    let title = part_opt.as_deref().unwrap_or("MMCAD PART");
                    mmcad_core::render::render_blueprint_svg_string(&mesh, title)
                        .map(|svg| svg.into_bytes())
                }
                other => scene
                    .export_part_bytes_with_opts(other, part_opt.as_deref(), scene.unit, quantize_flag)
                    .map(|(b, _)| b)
                    .map_err(|e| e.to_string()),
            }
        };
        match bytes_res {
            Ok(bytes) => s.set_ok_bytes(bytes),
            Err(e) => s.set_err(e),
        }
    })
}

/// Attach an in-memory binary asset (e.g. `.glb`, `.3mf`, `.obj`, `.stl`) to a session
/// for zero-disk `load("name")` / `load("name", preserve_scene=true)` in WASM.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_insert_asset(
    id: u32,
    name_ptr: *const u8,
    name_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> u32 {
    let name = match unsafe { read_utf8(name_ptr, name_len) } {
        Ok(s) if !s.trim().is_empty() => s,
        Ok(_) => return STATE.with(|st| st.borrow_mut().set_err("asset name must not be empty")),
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let data = if data_len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data_ptr, data_len) }.to_vec()
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        scene.insert_asset(name, data);
        s.set_ok_str("ok")
    })
}

/// Set the scene's modeling length unit (`mm`, `cm`, `m`, `in`).
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_set_unit(id: u32, unit_ptr: *const u8, unit_len: usize) -> u32 {
    let unit_str = match unsafe { read_utf8(unit_ptr, unit_len) } {
        Ok(s) => s,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    let unit = match LengthUnit::parse(&unit_str) {
        Ok(u) => u,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        scene.unit = unit;
        s.set_ok_str(unit.as_str())
    })
}

/// Run 3D-printing DFM checks on the current (or named) part and return JSON PrintCheckReport
/// (with `summary` string included). Non-positive bed dimensions disable the build-volume check.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_print_check(
    id: u32,
    part_ptr: *const u8,
    part_len: usize,
    min_wall_mm: f64,
    max_overhang_deg: f64,
    bed_w: f64,
    bed_d: f64,
    bed_h: f64,
) -> u32 {
    let part_opt = match unsafe { read_utf8(part_ptr, part_len) } {
        Ok(s) if !s.is_empty() => Some(s),
        Ok(_) => None,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
        return STATE.with(|st| st.borrow_mut().set_err("min_wall must be finite and positive"));
    }
    if !max_overhang_deg.is_finite() || max_overhang_deg <= 0.0 || max_overhang_deg >= 90.0 {
        return STATE.with(|st| st.borrow_mut().set_err("max_overhang must be between 0 and 90 degrees"));
    }
    let bed_mm = if bed_w == 0.0 && bed_d == 0.0 && bed_h == 0.0 {
        None
    } else if bed_w.is_finite() && bed_d.is_finite() && bed_h.is_finite() && bed_w > 0.0 && bed_d > 0.0 && bed_h > 0.0 {
        Some([bed_w, bed_d, bed_h])
    } else {
        return STATE.with(|st| st.borrow_mut().set_err("bed dimensions must all be positive (or all 0 to disable)"));
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let cfg = PrintCheckConfig {
            unit: scene.unit,
            min_wall_mm,
            max_overhang_deg,
            bed_mm,
        };
        match scene.check_printability(part_opt.as_deref(), &cfg) {
            Ok(report) => {
                let summary = report.summary_text();
                let payload = match serde_json::to_string(&report) {
                    Ok(base) => splice_json_fields(&base, &[("summary", &summary)]),
                    Err(e) => err_json(&e.to_string()),
                };
                s.set_ok_str(payload)
            }
            Err(e) => s.set_err(e.to_string()),
        }
    })
}

/// Clear any attached in-memory assets on the session so stale bytes cannot survive across calls.
#[no_mangle]
pub extern "C" fn mmcad_session_clear_assets(id: u32) -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        scene.assets.clear();
        s.set_ok_str("ok")
    })
}

/// Enable or disable `--no-fs` behavior for `load()` inside the WASM session.
#[no_mangle]
pub extern "C" fn mmcad_session_set_no_fs(id: u32, no_fs: u32) -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get_mut(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        if no_fs != 0 {
            scene.allow_fs_import = false;
            scene.fs_disabled_reason = Some("--no-fs");
        } else {
            scene.allow_fs_import = true;
            scene.fs_disabled_reason = None;
        }
        s.set_ok_str("ok")
    })
}

/// Return deterministic 64-bit FNV-1a hex fingerprints for scene metadata and each part.
#[no_mangle]
pub extern "C" fn mmcad_session_fingerprints(id: u32) -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let (scene_hash, part_hashes) = scene.content_fingerprints();
        let mut payload = String::with_capacity(48 + part_hashes.len() * 32);
        payload.push_str("{\"scene\":\"");
        payload.push_str(&scene_hash);
        payload.push_str("\",\"parts\":{");
        for (i, (k, v)) in part_hashes.iter().enumerate() {
            if i > 0 {
                payload.push(',');
            }
            let ks = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string());
            payload.push_str(&ks);
            payload.push_str(":\"");
            payload.push_str(v);
            payload.push('"');
        }
        payload.push_str("}}");
        s.set_ok_str(payload)
    })
}

/// Return JSON invariants for the current, named, or merged-scene mesh (`is_scene != 0`).
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_invariants_opts(
    id: u32,
    part_ptr: *const u8,
    part_len: usize,
    is_scene: u32,
) -> u32 {
    let part_opt = match unsafe { read_utf8(part_ptr, part_len) } {
        Ok(s) if !s.is_empty() => Some(s),
        Ok(_) => None,
        Err(e) => return STATE.with(|st| st.borrow_mut().set_err(e)),
    };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(scene) = s.get(id) else {
            return s.set_err(format!("invalid session id {id}"));
        };
        let mesh = if is_scene != 0 && part_opt.is_none() {
            match scene.all_parts_merged() {
                Ok(m) => m,
                Err(e) => return s.set_err(e.to_string()),
            }
        } else {
            match scene.merged_mesh(part_opt.as_deref()) {
                Ok(m) => m,
                Err(e) => return s.set_err(e.to_string()),
            }
        };
        let inv = MeshInvariants::compute(&mesh);
        let payload = serde_json::to_string(&inv).unwrap_or_else(|e| err_json(&e.to_string()));
        s.set_ok_str(payload)
    })
}

/// Return JSON invariants for the current (or named) part — useful for MCP `export` summaries.
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_session_invariants(id: u32, part_ptr: *const u8, part_len: usize) -> u32 {
    mmcad_session_invariants_opts(id, part_ptr, part_len, 0)
}

#[cfg(feature = "compare")]
thread_local! {
    static OVERLAYS: RefCell<Vec<(String, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
    static PICTURES: RefCell<Vec<(String, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
}

/// Hand over a label picture for the next `mmcad_compare`, under the name the views file uses.
#[cfg(feature = "compare")]
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_compare_picture(name_ptr: *const u8, name_len: usize, ptr: *const u8, len: usize) -> u32 {
    let name = unsafe { read_utf8(name_ptr, name_len) };
    let data = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec() };
    let name = name.map(|name| PICTURES.with(|p| p.borrow_mut().push((name, data))));
    STATE.with(|st| match name {
        Ok(()) => st.borrow_mut().set_ok_str(String::new()),
        Err(e) => st.borrow_mut().set_err(e),
    })
}

/// Compare a `.glb` buffer with a reference (`mmcad compare`); sets the result buffer to the JSON
/// report. `ref_len == 0` means no reference model and `limits_len == 0` no limits. The pictures
/// handed over before are used up. Overlay PNGs are then read with `mmcad_compare_overlay`.
#[cfg(feature = "compare")]
#[no_mangle]
// C-ABI WebAssembly export: caller passes valid WASM linear-memory offset/length.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn mmcad_compare(
    model_ptr: *const u8,
    model_len: usize,
    ref_ptr: *const u8,
    ref_len: usize,
    views_ptr: *const u8,
    views_len: usize,
    limits_ptr: *const u8,
    limits_len: usize,
) -> u32 {
    let run = || {
        let (views, limits) = unsafe { (read_utf8(views_ptr, views_len)?, read_utf8(limits_ptr, limits_len)?) };
        let bytes = |ptr: *const u8, len: usize| match len {
            0 => &[][..],
            _ => unsafe { std::slice::from_raw_parts(ptr, len) },
        };
        let limits = (!limits.is_empty()).then_some(limits.as_str());
        mmcad_render::compare(&mmcad_render::Job {
            model: bytes(model_ptr, model_len),
            reference: (ref_len > 0).then(|| bytes(ref_ptr, ref_len)),
            pictures: &PICTURES.with(|p| p.take()),
            views: &views,
            limits,
            overlays: true,
            labels: false,
        })
    };
    let result = run();
    STATE.with(|st| match result {
        Ok(report) => {
            OVERLAYS.with(|o| *o.borrow_mut() = report.overlays);
            st.borrow_mut().set_ok_str(report.json.to_string())
        }
        Err(e) => st.borrow_mut().set_err(e),
    })
}

/// Set the result buffer to the overlay PNG of view `i` (in the order of the views file).
#[cfg(feature = "compare")]
#[no_mangle]
pub extern "C" fn mmcad_compare_overlay(i: u32) -> u32 {
    let png = OVERLAYS.with(|o| o.borrow().get(i as usize).map(|(_, png)| png.clone()));
    STATE.with(|st| match png {
        Some(png) => st.borrow_mut().set_ok_bytes(png),
        None => st.borrow_mut().set_err(format!("no overlay {i}")),
    })
}
