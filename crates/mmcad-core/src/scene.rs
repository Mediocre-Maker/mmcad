//! Transactional multi-part modeling scene with O(1) copy-on-write snapshots,
//! automatic topological invariant checks, and a compact (~100-token) LLM observation channel.

use crate::boolean::{boolean_op, BoolOp};
use crate::dfm::{check_printability, PrintCheckConfig, PrintCheckReport};
use crate::export::LengthUnit;
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::ops;
use crate::primitives;
use crate::selector::{EdgeSelector, FaceSelector};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("unknown part '{0}' (existing parts: {1})")]
    UnknownPart(String, String),
    #[error("unknown checkpoint '{0}'")]
    UnknownCheckpoint(String),
    #[error("nothing to undo")]
    NothingToUndo,
    #[error("scene has no parts to export")]
    EmptyScene,
    #[error("operation failed: {0}")]
    OpFailed(String),
    #[error("invariant violation on '{part}': {reason} (auto-rolled back)")]
    InvariantViolation { part: String, reason: String },
}

/// Lightweight instance transform specification referencing a shared prototype mesh.
#[derive(Debug, Clone)]
pub struct InstanceSpec {
    pub proto: Arc<PolyMesh>,
    pub translation: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    pub node_extras: crate::mesh::ExtrasMap,
    pub extra_sockets: crate::mesh::SocketMap,
}

#[derive(Debug, Clone)]
struct PartEntry {
    mesh: Arc<PolyMesh>,
    inv: MeshInvariants,
    checked_overlap: Option<bool>,
    checked_self_isect: Option<bool>,
    instance: Option<InstanceSpec>,
}

#[derive(Debug, Clone)]
struct SceneSnapshot {
    parts: BTreeMap<String, Arc<PartEntry>>,
    part_order: Vec<String>,
    last_modified: Option<String>,
    consumed_in_bool: Vec<String>,
    scene_intents: Vec<String>,
    scene_sockets: crate::mesh::SocketMap,
    op_counter: u32,
    unit: LengthUnit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub ok: bool,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub unit: LengthUnit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_part: Option<String>,
    pub parts: BTreeMap<String, MeshInvariants>,
    pub diff: String,
    pub warnings: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Scene {
    parts: BTreeMap<String, Arc<PartEntry>>,
    part_order: Vec<String>,
    last_modified: Option<String>,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
    op_counter: u32,
    pub unit: LengthUnit,
    pub strict_manifold: bool,
    pub allow_fs_import: bool,
    pub fs_disabled_reason: Option<&'static str>,
    #[cfg(not(target_arch = "wasm32"))]
    pub fs_import_root: Option<std::path::PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    pub fs_root_strict_relative: bool,
    pub max_faces_per_part: usize,
    pub max_statements: usize,
    pub assets: Vec<(String, Vec<u8>)>,
    pub query_notes: Vec<String>,
    pub eval_warnings: Vec<String>,
    consumed_in_bool: Vec<String>,
    pub scene_intents: Vec<String>,
    pub scene_sockets: crate::mesh::SocketMap,
    pub authoring_traps: Vec<(&'static str, String)>,
    pub defer_trap_errors: bool,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            part_order: Vec::new(),
            last_modified: None,
            snapshots: BTreeMap::new(),
            undo_stack: Vec::new(),
            op_counter: 0,
            unit: LengthUnit::Mm,
            strict_manifold: false,
            allow_fs_import: true,
            fs_disabled_reason: None,
            #[cfg(not(target_arch = "wasm32"))]
            fs_import_root: None,
            #[cfg(not(target_arch = "wasm32"))]
            fs_root_strict_relative: false,
            max_faces_per_part: 200_000,
            max_statements: 4_096,
            assets: Vec::new(),
            query_notes: Vec::new(),
            eval_warnings: Vec::new(),
            consumed_in_bool: Vec::new(),
            scene_intents: Vec::new(),
            scene_sockets: Vec::new(),
            authoring_traps: Vec::new(),
            defer_trap_errors: false,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    pub fn record_authoring_trap(&mut self, code: &'static str, msg: String) -> Result<(), String> {
        if !self.authoring_traps.iter().any(|(c, m)| *c == code && m == &msg) {
            self.authoring_traps.push((code, msg.clone()));
        }
        if !self.eval_warnings.iter().any(|w| w == &msg) {
            self.eval_warnings.push(msg.clone());
        }
        if self.strict_manifold && !self.defer_trap_errors {
            Err(format!("authoring trap [{code}]: {msg}"))
        } else {
            Ok(())
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    pub fn take_authoring_traps(&mut self) -> Vec<(&'static str, String)> {
        std::mem::take(&mut self.authoring_traps)
    }

    pub fn mark_part_consumed(&mut self, name: &str) {
        if self.parts.contains_key(name) && !self.consumed_in_bool.iter().any(|s| s == name) {
            self.consumed_in_bool.push(name.to_string());
        }
    }

    pub fn part_name_for_arc(&self, arc: &Arc<PolyMesh>) -> Option<String> {
        self.parts
            .iter()
            .find(|(_, e)| Arc::ptr_eq(&e.mesh, arc))
            .map(|(k, _)| k.clone())
    }

    pub fn mark_part_consumed_arc(&mut self, arc: &Arc<PolyMesh>) {
        if let Some(name) = self.part_name_for_arc(arc) {
            self.mark_part_consumed(&name);
        }
    }

    pub fn add_part_intent(&mut self, part: &str, note: &str) -> Result<Arc<PolyMesh>, SceneError> {
        if !self.parts.contains_key(part) {
            return Err(SceneError::UnknownPart(part.to_string(), self.part_list_str()));
        }
        let entry = self.parts.get_mut(part).unwrap();
        let entry_mut = Arc::make_mut(entry);
        Arc::make_mut(&mut entry_mut.mesh).add_intent(note);
        Ok(Arc::clone(&entry_mut.mesh))
    }

    pub fn add_scene_intent(&mut self, note: &str) {
        let trimmed = note.trim();
        if !trimmed.is_empty() && !self.scene_intents.iter().any(|s| s == trimmed) {
            self.scene_intents.push(trimmed.to_string());
        }
    }

    pub fn active_assembly_parts(&self) -> Vec<(&str, &PolyMesh)> {
        self.part_order
            .iter()
            .filter(|n| !n.starts_with('_') && !self.consumed_in_bool.iter().any(|c| c == *n))
            .filter_map(|n| self.parts.get(n).map(|e| (n.as_str(), e.mesh.as_ref())))
            .collect()
    }

    /// Attach an in-memory binary asset (e.g. `.glb`, `.obj`, `.stl`) for zero-disk `load("name")` in servers/WASM.
    pub fn insert_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        let key = name.into();
        if let Some(slot) = self.assets.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = bytes;
            return;
        }
        if self.assets.len() >= 32 {
            self.assets.remove(0);
        }
        self.assets.push((key, bytes));
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk,
    /// with an optional explicit `yup` override for `.glb` imports.
    pub fn load_asset_mesh_with_opts(&self, path_or_key: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
        let (mut mesh, detected_unit) = if let Some((_, bytes)) = self.assets.iter().find(|(k, _)| k == path_or_key) {
            let ext = Path::new(path_or_key)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("glb");
            crate::import::import_mesh_bytes_with_meta(bytes, ext, yup)?
        } else {
            if !self.allow_fs_import {
                if self.fs_disabled_reason == Some("--no-fs") {
                    return Err(format!(
                        "filesystem access disabled by --no-fs: cannot load '{path_or_key}'"
                    ));
                }
                return Err(format!(
                    "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref root) = self.fs_import_root {
                let resolved = crate::sandbox::resolve_confined_path(
                    root,
                    path_or_key,
                    false,
                    !self.fs_root_strict_relative,
                    true,
                )?;
                return crate::import::import_mesh_with_meta(&resolved, yup).map(
                    |(mut mesh, detected_unit)| {
                        if let Some(src_unit) = detected_unit {
                            let factor = src_unit.to_mm() / self.unit.to_mm();
                            if factor.is_finite() && (factor - 1.0).abs() > 1e-12 {
                                mesh.scale(Vec3::splat(factor));
                            }
                        }
                        mesh
                    },
                );
            }
            crate::import::import_mesh_with_meta(Path::new(path_or_key), yup)?
        };
        if let Some(src_unit) = detected_unit {
            let factor = src_unit.to_mm() / self.unit.to_mm();
            if factor.is_finite() && (factor - 1.0).abs() > 1e-12 {
                mesh.scale(Vec3::splat(factor));
            }
        }
        Ok(mesh)
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk.
    pub fn load_asset_mesh(&self, path_or_key: &str) -> Result<PolyMesh, String> {
        self.load_asset_mesh_with_opts(path_or_key, None)
    }

    /// Load a multi-node `.glb` asset while preserving per-node boundaries, transforms,
    /// sanitized/disambiguated names, PBR materials, `node.extras`, `material.extras`,
    /// and empty socket nodes into `self.parts` and `self.scene_sockets`.
    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    pub fn load_asset_scene_with_opts(
        &mut self,
        path_or_key: &str,
        yup: Option<bool>,
    ) -> Result<(Vec<String>, Vec<String>), String> {
        if let Some(ext) = Path::new(path_or_key).extension().and_then(|s| s.to_str()) {
            if !ext.eq_ignore_ascii_case("glb") {
                return Err(format!(
                    "load(preserve_scene=true) requires a .glb scene asset (got '.{ext}')"
                ));
            }
        }
        let bytes = if let Some((_, b)) = self.assets.iter().find(|(k, _)| k == path_or_key) {
            b.clone()
        } else {
            if !self.allow_fs_import {
                if self.fs_disabled_reason == Some("--no-fs") {
                    return Err(format!(
                        "filesystem access disabled by --no-fs: cannot load '{path_or_key}'"
                    ));
                }
                return Err(format!(
                    "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref root) = self.fs_import_root {
                let resolved = crate::sandbox::resolve_confined_path(
                    root,
                    path_or_key,
                    false,
                    !self.fs_root_strict_relative,
                    true,
                )?;
                crate::import::read_file_bounded(
                    &resolved,
                    crate::import::MAX_IMPORT_BYTES,
                    "mesh file",
                )?
            } else {
                crate::import::read_file_bounded(
                    Path::new(path_or_key),
                    crate::import::MAX_IMPORT_BYTES,
                    "mesh file",
                )?
            }
            #[cfg(target_arch = "wasm32")]
            crate::import::read_file_bounded(
                Path::new(path_or_key),
                crate::import::MAX_IMPORT_BYTES,
                "mesh file",
            )?
        };
        let imported = crate::import::read_glb_scene_bytes_with_opts(&bytes, yup)?;
        let factor = LengthUnit::M.to_mm() / self.unit.to_mm();
        let scale_needed = factor.is_finite() && (factor - 1.0).abs() > 1e-12;

        let mut used: std::collections::BTreeSet<String> = self.parts.keys().cloned().collect();
        for (k, _) in &self.scene_sockets {
            used.insert(k.clone());
        }
        let disambiguate = |base: &str, used: &mut std::collections::BTreeSet<String>| -> String {
            if used.insert(base.to_string()) {
                return base.to_string();
            }
            let mut n = 2usize;
            loop {
                let cand = format!("{base}_{n}");
                if used.insert(cand.clone()) {
                    return cand;
                }
                n += 1;
            }
        };

        let mut loaded_parts = Vec::with_capacity(imported.parts.len());
        for (base_name, mut mesh) in imported.parts {
            if scale_needed {
                mesh.scale(Vec3::splat(factor));
            }
            let name = disambiguate(&base_name, &mut used);
            self.set_part(name.clone(), mesh).map_err(|e| e.to_string())?;
            loaded_parts.push(name);
        }
        let mut loaded_sockets = Vec::with_capacity(imported.sockets.len());
        for (base_sname, mut sock) in imported.sockets {
            if scale_needed {
                sock.position = sock.position * factor;
            }
            let sname = disambiguate(&base_sname, &mut used);
            self.set_scene_socket(sname.clone(), sock)
                .map_err(|e| e.to_string())?;
            loaded_sockets.push(sname);
        }
        Ok((loaded_parts, loaded_sockets))
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.query_notes.push(note.into());
    }

    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.query_notes)
    }

    pub fn push_warning(&mut self, warn: impl Into<String>) {
        self.eval_warnings.push(warn.into());
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.eval_warnings)
    }

    pub fn clearance(&self, a: &str, b: &str) -> Result<crate::spatial::ClearanceReport, SceneError> {
        let ma = self.get_part(a)?;
        let mb = self.get_part(b)?;
        Ok(crate::spatial::clearance(ma, mb))
    }

    pub fn section_z(&self, part: &str, z: f64) -> Result<crate::spatial::SectionReport, SceneError> {
        let m = self.get_part(part)?;
        Ok(crate::spatial::section_z(m, z))
    }

    pub fn render_preview(&self, path: &Path, part_opt: Option<&str>, size: usize) -> Result<(), SceneError> {
        self.render_preview_view(path, part_opt, size, crate::render::RenderView::Quad)
    }

    pub fn render_preview_view(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
        view: crate::render::RenderView,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    pub fn render_preview_with_opts(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
        opts: crate::render::RenderOpts,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png_with_opts(&mesh, path, size, opts).map_err(SceneError::OpFailed)
    }

    pub fn render_preview_bytes_with_opts(
        &self,
        part_opt: Option<&str>,
        size: usize,
        opts: crate::render::RenderOpts,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png_bytes_with_opts(&mesh, size, opts).map_err(SceneError::OpFailed)
    }

    /// Render ALL live public scene parts composited together into PNG bytes.
    pub fn render_scene_preview_bytes(
        &self,
        size: usize,
        view: crate::render::RenderView,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.all_parts_merged()?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    /// Render ALL live public scene parts composited together with camera `RenderOpts` into PNG bytes.
    pub fn render_scene_preview_bytes_with_opts(
        &self,
        size: usize,
        opts: crate::render::RenderOpts,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.all_parts_merged()?;
        crate::render::render_view_png_bytes_with_opts(&mesh, size, opts).map_err(SceneError::OpFailed)
    }

    /// Render ALL live public scene parts composited together into a PNG file.
    pub fn render_scene_preview(
        &self,
        path: &Path,
        size: usize,
        view: crate::render::RenderView,
    ) -> Result<(), SceneError> {
        let mesh = self.all_parts_merged()?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render ALL live public scene parts composited together with camera `RenderOpts` into a PNG file.
    pub fn render_scene_preview_with_opts(
        &self,
        path: &Path,
        size: usize,
        opts: crate::render::RenderOpts,
    ) -> Result<(), SceneError> {
        let mesh = self.all_parts_merged()?;
        crate::render::render_view_png_with_opts(&mesh, path, size, opts).map_err(SceneError::OpFailed)
    }

    pub fn export_blueprint_svg(&self, path: &Path, part_opt: Option<&str>) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        let title = part_opt.or_else(|| self.last_part_name()).unwrap_or("mmcad_part");
        crate::render::write_blueprint_svg(&mesh, title, path).map_err(SceneError::OpFailed)
    }

    /// Export ALL live public scene parts composited together into a 1200x900 SVG blueprint.
    pub fn export_scene_blueprint_svg(&self, path: &Path) -> Result<(), SceneError> {
        let mesh = self.all_parts_merged()?;
        crate::render::write_blueprint_svg(&mesh, "mmcad_scene", path).map_err(SceneError::OpFailed)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing),
    /// optional `KHR_mesh_quantization`, and material disambiguation warnings.
    pub fn export_scene_glb_with_opts(
        &self,
        yup: bool,
        unit: LengthUnit,
        quantize: bool,
    ) -> Result<(Vec<u8>, Vec<String>), SceneError> {
        let nodes: Vec<crate::export::SceneGlbNode<'_>> = self
            .part_order
            .iter()
            .filter_map(|name| self.parts.get(name).map(|entry| (name, entry)))
            .map(|(name, entry)| {
                if let Some(ref spec) = entry.instance {
                    crate::export::SceneGlbNode {
                        name: name.as_str(),
                        mesh: spec.proto.as_ref(),
                        mesh_id: Arc::as_ptr(&spec.proto) as usize,
                        translation: spec.translation.to_array(),
                        rotation_deg: spec.rotation_deg.to_array(),
                        scale: spec.scale.to_array(),
                        node_extras: if spec.node_extras.is_empty() {
                            None
                        } else {
                            Some(&spec.node_extras)
                        },
                        extra_sockets: if spec.extra_sockets.is_empty() {
                            None
                        } else {
                            Some(&spec.extra_sockets)
                        },
                    }
                } else {
                    crate::export::SceneGlbNode {
                        name: name.as_str(),
                        mesh: entry.mesh.as_ref(),
                        mesh_id: Arc::as_ptr(&entry.mesh) as usize,
                        translation: [0.0, 0.0, 0.0],
                        rotation_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        node_extras: None,
                        extra_sockets: None,
                    }
                }
            })
            .collect();
        crate::export::write_scene_instanced_glb_with_sockets(
            &nodes,
            &self.scene_sockets,
            yup,
            unit,
            quantize,
        )
        .map_err(SceneError::OpFailed)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing)
    /// scaled from `unit` into meters, returning any material disambiguation warnings.
    pub fn export_scene_glb_with_warnings(
        &self,
        yup: bool,
        unit: LengthUnit,
    ) -> Result<(Vec<u8>, Vec<String>), SceneError> {
        self.export_scene_glb_with_opts(yup, unit, false)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing)
    /// scaled from `unit` into meters.
    pub fn export_scene_glb_bytes_with_unit(&self, yup: bool, unit: LengthUnit) -> Result<Vec<u8>, SceneError> {
        self.export_scene_glb_with_warnings(yup, unit).map(|(bytes, _)| bytes)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing).
    pub fn export_scene_glb_bytes(&self, yup: bool) -> Result<Vec<u8>, SceneError> {
        self.export_scene_glb_bytes_with_unit(yup, self.unit)
    }

    pub fn part_names(&self) -> Vec<String> {
        self.part_order
            .iter()
            .filter(|n| self.parts.contains_key(*n))
            .cloned()
            .collect()
    }

    fn part_list_str(&self) -> String {
        if self.parts.is_empty() {
            "none".into()
        } else {
            self.part_names().join(", ")
        }
    }

    pub fn get_part(&self, name: &str) -> Result<&Arc<PolyMesh>, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.mesh)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Return the optional [`InstanceSpec`] metadata for a named scene part.
    pub fn part_instance(&self, name: &str) -> Option<&InstanceSpec> {
        self.parts.get(name).and_then(|entry| entry.instance.as_ref())
    }

    pub fn push_undo(&mut self) {
        self.undo_stack.push(SceneSnapshot {
            parts: self.parts.clone(),
            part_order: self.part_order.clone(),
            last_modified: self.last_modified.clone(),
            consumed_in_bool: self.consumed_in_bool.clone(),
            scene_intents: self.scene_intents.clone(),
            scene_sockets: self.scene_sockets.clone(),
            op_counter: self.op_counter,
            unit: self.unit,
        });
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
    }

    pub fn checkpoint(&mut self, name: &str) {
        if !self.snapshots.contains_key(name) && self.snapshots.len() >= 64 {
            if let Some(oldest) = self.snapshots.keys().next().cloned() {
                self.snapshots.remove(&oldest);
            }
        }
        self.snapshots.insert(
            name.to_string(),
            SceneSnapshot {
                parts: self.parts.clone(),
                part_order: self.part_order.clone(),
                last_modified: self.last_modified.clone(),
                consumed_in_bool: self.consumed_in_bool.clone(),
                scene_intents: self.scene_intents.clone(),
                scene_sockets: self.scene_sockets.clone(),
                op_counter: self.op_counter,
                unit: self.unit,
            },
        );
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), SceneError> {
        let snap = self
            .snapshots
            .get(name)
            .cloned()
            .ok_or_else(|| SceneError::UnknownCheckpoint(name.to_string()))?;
        self.push_undo();
        self.parts = snap.parts;
        self.part_order = snap.part_order;
        self.last_modified = snap.last_modified;
        self.consumed_in_bool = snap.consumed_in_bool;
        self.scene_intents = snap.scene_intents;
        self.scene_sockets = snap.scene_sockets;
        self.op_counter = snap.op_counter;
        self.unit = snap.unit;
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), SceneError> {
        let snap = self.undo_stack.pop().ok_or(SceneError::NothingToUndo)?;
        self.parts = snap.parts;
        self.part_order = snap.part_order;
        self.last_modified = snap.last_modified;
        self.consumed_in_bool = snap.consumed_in_bool;
        self.scene_intents = snap.scene_intents;
        self.scene_sockets = snap.scene_sockets;
        self.op_counter = snap.op_counter;
        self.unit = snap.unit;
        Ok(())
    }

    pub fn next_op(&mut self) -> u32 {
        self.op_counter += 1;
        self.op_counter
    }

    pub fn set_part(&mut self, name: impl Into<String>, mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        self.set_part_with_instance(name.into(), mesh, None)
    }

    /// Register a named instance referencing `spec.proto` with rigid/scale transform metadata
    /// preserved for `--scene` `.glb` instancing and world-space mesh cached for verification/queries.
    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    pub fn set_instance(
        &mut self,
        name: &str,
        spec: InstanceSpec,
    ) -> Result<MeshInvariants, SceneError> {
        let s = spec.scale;
        if !s.x.is_finite() || !s.y.is_finite() || !s.z.is_finite()
            || s.x.abs() <= 1e-9 || s.y.abs() <= 1e-9 || s.z.abs() <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "inst scale requires finite non-zero axes (sx={}, sy={}, sz={})",
                s.x, s.y, s.z
            )));
        }
        if !spec.translation.is_finite() || !spec.rotation_deg.is_finite() {
            return Err(SceneError::OpFailed("inst transform must be finite".into()));
        }
        let mut world = (*spec.proto).clone();
        crate::mesh::extras_extend(&mut world.node_extras, &spec.node_extras);
        for (k, v) in &spec.extra_sockets {
            crate::mesh::sockets_insert(&mut world.sockets, k.clone(), v.clone());
        }
        let piv = world.pivot.unwrap_or(Vec3::ZERO);
        let has_piv = world.pivot.is_some() && piv.len_sq() > 1e-24;
        if has_piv {
            world.translate(-piv);
        }
        if (s.x - 1.0).abs() > 1e-12 || (s.y - 1.0).abs() > 1e-12 || (s.z - 1.0).abs() > 1e-12 {
            world.scale(s);
        }
        if spec.rotation_deg.len_sq() > 1e-12 {
            world.rotate_deg(spec.rotation_deg.x, spec.rotation_deg.y, spec.rotation_deg.z);
        }
        if has_piv {
            world.translate(piv + spec.translation);
            world.pivot = Some(piv + spec.translation);
        } else if spec.translation.len_sq() > 1e-12 {
            world.translate(spec.translation);
        }
        self.set_part_with_instance(name.to_string(), world, Some(spec))
    }

    /// Fast non-boolean join merging named scene parts without CSG overhead.
    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    pub fn join_parts(
        &mut self,
        target: &str,
        others: &[&str],
        keep_others: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let mut list = Vec::with_capacity(others.len() + 1);
        list.push((**self.get_part(target)?).clone());
        for &o in others {
            list.push((**self.get_part(o)?).clone());
        }
        let joined = PolyMesh::join_meshes(&list).map_err(SceneError::OpFailed)?;
        let inv = self.set_part(target, joined)?;
        for &o in others {
            if o != target {
                if !keep_others {
                    self.parts.remove(o);
                    self.part_order.retain(|s| s != o);
                    self.consumed_in_bool.retain(|s| s != o);
                } else {
                    self.mark_part_consumed(o);
                }
            }
        }
        Ok(inv)
    }

    #[inline(never)]
    fn set_part_inner(&mut self, name: String, mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        self.set_part_with_instance(name, mesh, None)
    }

    #[inline(never)]
    fn set_part_with_instance(
        &mut self,
        name: String,
        mut mesh: PolyMesh,
        instance: Option<InstanceSpec>,
    ) -> Result<MeshInvariants, SceneError> {
        if self.max_faces_per_part > 0 && mesh.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has {} faces, exceeding safety budget ({})",
                mesh.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut inv = MeshInvariants::compute(&mesh);
        if !mesh.inverted_shell
            && inv.components == 1
            && inv.boundary_edges == 0
            && inv.non_manifold_edges == 0
            && inv.signed_volume < 0.0
        {
            mesh.flip_winding();
            inv = MeshInvariants::compute(&mesh);
        }
        let mut checked_overlap = None;
        let mut checked_self_isect = None;
        if self.strict_manifold {
            if mesh.inverted_shell {
                let open_str = inv
                    .open_at
                    .map(|p| format!(" open_at=[{},{},{}]", p[0], p[1], p[2]))
                    .unwrap_or_default();
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "inverted shell orientation (negative signed volume / inside-out normals){open_str}"
                    ),
                });
            }
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 {
                let open_str = inv
                    .open_at
                    .map(|p| format!(" open_at=[{},{},{}]", p[0], p[1], p[2]))
                    .unwrap_or_default();
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "non-manifold result (WT={}, CW={}, NM={}, B={}, NaN={}){open_str}",
                        inv.watertight,
                        inv.consistent_winding,
                        inv.non_manifold_edges,
                        inv.boundary_edges,
                        inv.nan_verts
                    ),
                });
            }
            if inv.has_negligible_volume() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!("zero or negligible volume solid (vol={:.3e})", inv.signed_volume),
                });
            }
            let allow_socket = mesh.allow_overlap
                || mesh
                    .intents
                    .iter()
                    .any(|s| crate::dfm::intent_allows_interference(s, &name, ""));
            let (has_overlap, has_self_isect) = if allow_socket {
                (false, crate::boolean::has_intra_component_self_intersections(&mesh))
            } else {
                crate::boolean::check_overlap_and_self(&mesh, inv.components)
            };
            checked_overlap = Some(has_overlap);
            checked_self_isect = Some(has_self_isect);
            if has_overlap {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "overlapping/self-intersecting multi-shell mesh ({} components overlap; use union=true or separate instances)",
                        inv.components
                    ),
                });
            }
            if has_self_isect {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: "self-intersecting mesh geometry detected".into(),
                });
            }
        }
        self.consumed_in_bool.retain(|s| s != &name);
        self.last_modified = Some(name.clone());
        if !self.parts.contains_key(&name) {
            self.part_order.push(name.clone());
        }
        self.parts.insert(
            name,
            Arc::new(PartEntry {
                mesh: Arc::new(mesh),
                inv: inv.clone(),
                checked_overlap,
                checked_self_isect,
                instance,
            }),
        );
        Ok(inv)
    }

    pub fn last_part_name(&self) -> Option<&str> {
        self.last_modified.as_deref().filter(|n| self.parts.contains_key(*n))
    }

    /// Register or update a standalone root-level empty transform socket in this scene.
    pub fn set_scene_socket(
        &mut self,
        name: impl Into<String>,
        anchor: crate::mesh::SocketAnchor,
    ) -> Result<(), SceneError> {
        let raw = name.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(SceneError::OpFailed("socket name must not be empty".into()));
        }
        if !anchor.position.is_finite() || !anchor.rotation_deg.is_finite() {
            return Err(SceneError::OpFailed(
                "socket position/rotation must be finite".into(),
            ));
        }
        crate::mesh::sockets_insert(&mut self.scene_sockets, trimmed.to_string(), anchor);
        Ok(())
    }

    pub fn remove_part(&mut self, name: &str) -> Result<(), SceneError> {
        self.consumed_in_bool.retain(|s| s != name);
        self.part_order.retain(|s| s != name);
        let removed_part = self.parts.remove(name).is_some();
        let removed_sock = match self
            .scene_sockets
            .binary_search_by(|(k, _)| k.as_str().cmp(name))
        {
            Ok(idx) => {
                self.scene_sockets.remove(idx);
                true
            }
            Err(_) => false,
        };
        if removed_part || removed_sock {
            Ok(())
        } else {
            Err(SceneError::UnknownPart(name.to_string(), self.part_list_str()))
        }
    }

    // --- High-level modeling commands ---

    pub fn add_box(&mut self, name: &str, sx: f64, sy: f64, sz: f64, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_box(sx, sy, sz, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cyl(&mut self, name: &str, r: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cyl requires positive radius and height (r={r}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cylinder(r, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cone(&mut self, name: &str, r_bot: f64, r_top: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !h.is_finite() || h <= 1e-9 || !r_bot.is_finite() || !r_top.is_finite() || r_bot < 0.0 || r_top < 0.0 || r_bot.max(r_top) <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cone requires positive height and at least one positive radius (r0={r_bot}, r1={r_top}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cone(r_bot, r_top, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_sphere(&mut self, name: &str, r: f64, u: usize, v: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || r <= 1e-9 {
            return Err(SceneError::OpFailed(format!("sphere requires positive radius (r={r})")));
        }
        let op = self.next_op();
        let mut m = primitives::make_sphere(r, u, v, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_torus(&mut self, name: &str, major: f64, minor: f64, maj_s: usize, min_s: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !major.is_finite() || !minor.is_finite() || major <= 1e-9 || minor <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "torus requires positive major and minor radii (R={major}, r={minor})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_torus(major, minor, maj_s, min_s, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_revolve(&mut self, name: &str, profile: &[(f64, f64)], segs: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_revolve(profile, segs, op).map_err(SceneError::OpFailed)?;
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_arc_tube(
        &mut self,
        name: &str,
        center: Vec3,
        rx: f64,
        rz: f64,
        start_deg: f64,
        end_deg: f64,
        tube_r: f64,
        arc_segs: usize,
        ring_segs: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_arc_tube(center, rx, rz, start_deg, end_deg, tube_r, arc_segs, ring_segs, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_tube(&mut self, name: &str, pts: &[Vec3], r: f64, ring_segs: usize, closed: bool) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_tube(pts, r, ring_segs, closed, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_extrude_2d(&mut self, name: &str, pts: &[(f64, f64)], z0: f64, z1: f64) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_extrude_2d(pts, z0, z1, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn boolean_parts(&mut self, target: &str, other: &str, op_kind: BoolOp, keep_other: bool) -> Result<MeshInvariants, SceneError> {
        let a = Arc::clone(self.get_part(target)?);
        let b = Arc::clone(self.get_part(other)?);
        let op = self.next_op();
        let mut res = boolean_op(&a, &b, op_kind, Some(other), op).map_err(SceneError::OpFailed)?;
        for s in &a.intents {
            res.add_intent(s);
        }
        if op_kind == BoolOp::Union {
            for s in &b.intents {
                res.add_intent(s);
            }
        }
        let inv = self.set_part(target, res)?;
        if target != other {
            if !keep_other {
                self.parts.remove(other);
                self.part_order.retain(|s| s != other);
                self.consumed_in_bool.retain(|s| s != other);
            } else {
                self.mark_part_consumed(other);
            }
        }
        Ok(inv)
    }

    #[inline(never)]
    fn set_part_preserving(&mut self, target: &str, mut res: PolyMesh, from: &PolyMesh) -> Result<MeshInvariants, SceneError> {
        for s in &from.intents {
            res.add_intent(s);
        }
        self.set_part_inner(target.to_string(), res)
    }

    pub fn extrude(&mut self, target: &str, sel: &FaceSelector, dist: f64, dir: Option<Vec3>) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::extrude_faces(&m, sel, dist, dir, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn inset(&mut self, target: &str, sel: &FaceSelector, amount: f64, depth: f64) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::inset_faces(&m, sel, amount, depth, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn bevel(&mut self, target: &str, sel: &EdgeSelector, width: f64, segments: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::bevel_edges(&m, sel, width, segments, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn subsurf(&mut self, target: &str, levels: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::subsurf_catmull_clark(&m, levels, op);
        self.set_part_preserving(target, res, &m)
    }

    pub fn shell(&mut self, target: &str, thickness: f64, open_top: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::shell_solid(&m, thickness, open_top, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn transform(&mut self, target: &str, translate: Vec3, rotate_deg: Vec3, scale: Vec3) -> Result<MeshInvariants, SceneError> {
        if !scale.x.is_finite() || !scale.y.is_finite() || !scale.z.is_finite()
            || scale.x.abs() <= 1e-9 || scale.y.abs() <= 1e-9 || scale.z.abs() <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "scale requires non-zero finite axes (sx={}, sy={}, sz={})",
                scale.x, scale.y, scale.z
            )));
        }
        let mut m = (**self.get_part(target)?).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            m.scale(scale);
        }
        if rotate_deg.len_sq() > 1e-12 {
            m.rotate_deg(rotate_deg.x, rotate_deg.y, rotate_deg.z);
        }
        if translate.len_sq() > 1e-12 {
            m.translate(translate);
        }
        if m.verts.iter().any(|v| !v.is_finite()) {
            return Err(SceneError::OpFailed(
                "non-finite vertex coordinates after transform".into(),
            ));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` resting on `z = z_val` (min_z aligned).
    pub fn align_bottom_z(&mut self, target: &str, z_val: f64) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        let bb = m.aabb();
        if bb.is_valid() {
            m.translate(Vec3::new(0.0, 0.0, z_val - bb.min.z));
        }
        if m.verts.iter().any(|v| !v.is_finite()) {
            return Err(SceneError::OpFailed(
                "non-finite vertex coordinates after transform".into(),
            ));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` directly on top of `base` (flush in Z).
    pub fn place_on(&mut self, target: &str, base: &str) -> Result<MeshInvariants, SceneError> {
        let base_bb = self.get_part(base)?.aabb();
        self.align_bottom_z(target, base_bb.max.z)
    }

    pub fn mirror(&mut self, target: &str, axis: char, union_with_orig: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::mirror_mesh(&m, axis, union_with_orig, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn array_linear(&mut self, target: &str, count: usize, step: Vec3, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_linear(&m, count, step, union_all, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    pub fn array_radial(&mut self, target: &str, count: usize, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_radial(&m, count, union_all, op).map_err(SceneError::OpFailed)?;
        self.set_part_preserving(target, res, &m)
    }

    /// Return the requested part, or the last modified part (avoiding exporting leaked temp operands).
    pub fn merged_mesh(&self, part_opt: Option<&str>) -> Result<PolyMesh, SceneError> {
        if let Some(p) = part_opt {
            return Ok((**self.get_part(p)?).clone());
        }
        if let Some(last) = self.last_part_name() {
            return Ok((*self.parts.get(last).unwrap().mesh).clone());
        }
        if self.parts.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut iter = self.parts.values();
        let mut out = (*iter.next().unwrap().mesh).clone();
        for p in iter {
            out.append_mesh(&p.mesh);
        }
        Ok(out)
    }

    /// Merge all named parts in the scene into one PolyMesh in deterministic script creation order.
    pub fn all_parts_merged(&self) -> Result<PolyMesh, SceneError> {
        let mut iter = self.part_order.iter().filter_map(|n| self.parts.get(n));
        let Some(first) = iter.next() else {
            return Err(SceneError::EmptyScene);
        };
        let mut out = (*first.mesh).clone();
        for p in iter {
            out.append_mesh(&p.mesh);
        }
        Ok(out)
    }

    pub fn export_part_bytes_with_opts(
        &self,
        ext: &str,
        part_opt: Option<&str>,
        unit: LengthUnit,
        quantize: bool,
    ) -> Result<(Vec<u8>, MeshInvariants), SceneError> {
        let norm_ext = ext.trim_start_matches('.').to_ascii_lowercase();
        if norm_ext == "glb" {
            let target_name = part_opt.or_else(|| self.last_part_name());
            if let Some(name) = target_name {
                if let Some(entry) = self.parts.get(name) {
                    if entry.instance.is_some()
                        || entry.mesh.pivot.is_some()
                        || !entry.mesh.node_extras.is_empty()
                        || !entry.mesh.sockets.is_empty()
                    {
                        let node = if let Some(ref spec) = entry.instance {
                            crate::export::SceneGlbNode {
                                name,
                                mesh: spec.proto.as_ref(),
                                mesh_id: Arc::as_ptr(&spec.proto) as usize,
                                translation: spec.translation.to_array(),
                                rotation_deg: spec.rotation_deg.to_array(),
                                scale: spec.scale.to_array(),
                                node_extras: if spec.node_extras.is_empty() {
                                    None
                                } else {
                                    Some(&spec.node_extras)
                                },
                                extra_sockets: if spec.extra_sockets.is_empty() {
                                    None
                                } else {
                                    Some(&spec.extra_sockets)
                                },
                            }
                        } else {
                            crate::export::SceneGlbNode {
                                name,
                                mesh: entry.mesh.as_ref(),
                                mesh_id: Arc::as_ptr(&entry.mesh) as usize,
                                translation: [0.0, 0.0, 0.0],
                                rotation_deg: [0.0, 0.0, 0.0],
                                scale: [1.0, 1.0, 1.0],
                                node_extras: None,
                                extra_sockets: None,
                            }
                        };
                        let (bytes, _) = crate::export::write_scene_instanced_glb_bytes_with_opts(
                            &[node],
                            true,
                            unit,
                            quantize,
                        )
                        .map_err(SceneError::OpFailed)?;
                        return Ok((bytes, MeshInvariants::compute(&entry.mesh)));
                    }
                }
            }
        }
        let mesh = self.merged_mesh(part_opt)?;
        let bytes = crate::export::export_mesh_bytes_with_opts(&mesh, &norm_ext, unit, quantize)
            .map_err(SceneError::OpFailed)?;
        Ok((bytes, MeshInvariants::compute(&mesh)))
    }

    pub fn export_with_opts(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        unit: LengthUnit,
        quantize: bool,
    ) -> Result<MeshInvariants, SceneError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let (bytes, inv) = self.export_part_bytes_with_opts(&ext, part_opt, unit, quantize)?;
        std::fs::write(path, bytes).map_err(|e| SceneError::OpFailed(e.to_string()))?;
        Ok(inv)
    }

    pub fn export_with_unit(&self, path: &Path, part_opt: Option<&str>, unit: LengthUnit) -> Result<MeshInvariants, SceneError> {
        self.export_with_opts(path, part_opt, unit, false)
    }

    pub fn export(&self, path: &Path, part_opt: Option<&str>) -> Result<MeshInvariants, SceneError> {
        self.export_with_unit(path, part_opt, self.unit)
    }

    /// Run 3D-printing DFM checks on the specified part or latest scene part.
    pub fn check_printability(&self, part_opt: Option<&str>, config: &PrintCheckConfig) -> Result<PrintCheckReport, SceneError> {
        let label = part_opt.or_else(|| self.last_part_name()).unwrap_or("part");
        let mesh = self.merged_mesh(part_opt)?;
        let mut rep = check_printability(&mesh, config);
        crate::dfm::apply_mesh_intent_suppression(&mut rep, &mesh, &self.scene_intents, label);
        Ok(rep)
    }

    /// Run DFM checks across the active assembly (respecting `consumed_in_bool` and `intent(...)` tags).
    pub fn check_scene_printability(
        &self,
        export_scene: bool,
        part_opt: Option<&str>,
        config: &PrintCheckConfig,
    ) -> Result<PrintCheckReport, SceneError> {
        if part_opt.is_some() {
            return self.check_printability(part_opt, config);
        }
        let active = self.active_assembly_parts();
        if active.is_empty() {
            return self.check_printability(None, config);
        }
        if !export_scene && active.len() == 1 {
            return self.check_printability(Some(active[0].0), config);
        }
        Ok(crate::dfm::check_assembly_printability(&active, &self.scene_intents, config))
    }

    /// Return cached invariants for every part currently in the scene (for diff reporting).
    pub fn current_invariants(&self) -> BTreeMap<String, MeshInvariants> {
        let mut map = BTreeMap::new();
        for (name, entry) in &self.parts {
            map.insert(name.clone(), entry.inv.clone());
        }
        map
    }

    /// Compute deterministic 64-bit FNV-1a hex fingerprints for scene metadata and each part.
    pub fn content_fingerprints(&self) -> (String, BTreeMap<String, String>) {
        let mut sh = Fnv64::new();
        sh.str(self.unit.as_str());
        sh.socket_map(&self.scene_sockets);
        sh.usize(self.scene_intents.len());
        for s in &self.scene_intents {
            sh.str(s);
        }
        let mut part_hashes = BTreeMap::new();
        for (name, entry) in &self.parts {
            part_hashes.insert(name.clone(), format!("{:016x}", part_fingerprint(entry)));
        }
        (format!("{:016x}", sh.finish()), part_hashes)
    }

    /// Build a compact (~80-150 token) spatial & topological observation of the scene.
    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    pub fn observe(&self, elapsed_ms: f64, prev: Option<&BTreeMap<String, MeshInvariants>>) -> Observation {
        let mut invs = BTreeMap::new();
        let mut warnings = self.eval_warnings.clone();
        let mut lines = Vec::new();
        lines.push(format!("OK [{elapsed_ms:.2}ms] parts={} unit={}", self.parts.len(), self.unit));

        let mut all_manifold = true;
        for (name, entry) in &self.parts {
            let inv = entry.inv.clone();
            let mesh = &entry.mesh;
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 || inv.has_negligible_volume() {
                all_manifold = false;
                warnings.push(format!(
                    "part '{name}' invalid solid (WT={} CW={} NM={} B={} vol={:.3e}{})",
                    inv.watertight,
                    inv.consistent_winding,
                    inv.non_manifold_edges,
                    inv.boundary_edges,
                    inv.volume,
                    inv.open_at
                        .map(|p| format!(" open_at=[{:.3},{:.3},{:.3}]", p[0], p[1], p[2]))
                        .unwrap_or_default()
                ));
            }
            let allow_socket = mesh.allow_overlap
                || mesh
                    .intents
                    .iter()
                    .any(|s| crate::dfm::intent_allows_interference(s, name, ""));
            let (has_overlap, has_self_isect) = match (entry.checked_overlap, entry.checked_self_isect) {
                (Some(ov), Some(si)) => (ov && !allow_socket, si),
                _ if allow_socket => (false, crate::boolean::has_intra_component_self_intersections(mesh)),
                _ => crate::boolean::check_overlap_and_self(mesh, inv.components),
            };
            if has_overlap {
                all_manifold = false;
                warnings.push(format!(
                    "part '{name}' has overlapping/self-intersecting shells ({} components; use union=true)",
                    inv.components
                ));
            } else if has_self_isect {
                all_manifold = false;
                warnings.push(format!("part '{name}' has self-intersecting geometry"));
            }
            if inv.degenerate_faces > 0 {
                warnings.push(format!("part '{name}' has {} micro-sliver faces", inv.degenerate_faces));
            }
            lines.push(inv.summary_line(name));
            invs.insert(name.clone(), inv);
        }

        for mat_warn in crate::export::collect_scene_material_warnings(
            self.part_order
                .iter()
                .filter_map(|n| self.parts.get(n).map(|entry| entry.mesh.as_ref())),
        ) {
            if !warnings.iter().any(|w| w == &mat_warn) {
                warnings.push(mat_warn);
            }
        }

        let mut diff_parts = Vec::new();
        if let Some(prev_map) = prev {
            for (name, cur) in &invs {
                if let Some(old) = prev_map.get(name) {
                    let dv = cur.volume - old.volume;
                    let df = cur.faces as i64 - old.faces as i64;
                    if dv.abs() > 1e-4 || df != 0 {
                        diff_parts.push(format!("{name}: vol {dv:+.3} -> {:.3} | F {df:+}", cur.volume));
                    }
                } else {
                    diff_parts.push(format!("+{name} (vol={:.3})", cur.volume));
                }
            }
            for old_name in prev_map.keys() {
                if !invs.contains_key(old_name) {
                    diff_parts.push(format!("-{old_name}"));
                }
            }
        }
        let diff = diff_parts.join("; ");
        if !diff.is_empty() {
            lines.push(format!("diff: {diff}"));
        }
        if !warnings.is_empty() {
            lines.push(format!("WARN: {}", warnings.join(" | ")));
        }
        for note in &self.query_notes {
            lines.push(format!("query: {note}"));
        }

        Observation {
            ok: all_manifold,
            elapsed_ms,
            unit: self.unit,
            last_part: self.last_part_name().map(str::to_string),
            parts: invs,
            diff,
            warnings,
            text: lines.join("\n"),
        }
    }
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    #[inline]
    fn bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    #[inline]
    fn str(&mut self, s: &str) {
        self.usize(s.len());
        self.bytes(s.as_bytes());
    }

    #[inline]
    fn f32_canon(&mut self, v: f32) {
        let bits = if v == 0.0 {
            0u32
        } else if v.is_nan() {
            0x7fc0_0000
        } else {
            v.to_bits()
        };
        self.u32(bits);
    }

    #[inline]
    fn f64_canon(&mut self, v: f64) {
        let bits = if v == 0.0 {
            0u64
        } else if v.is_nan() {
            0x7ff8_0000_0000_0000
        } else {
            v.to_bits()
        };
        self.u64(bits);
    }

    #[inline]
    fn vec3(&mut self, v: Vec3) {
        self.f64_canon(v.x);
        self.f64_canon(v.y);
        self.f64_canon(v.z);
    }

    fn extra_val(&mut self, v: &crate::mesh::ExtraVal) {
        match v {
            crate::mesh::ExtraVal::Null => self.u8(0),
            crate::mesh::ExtraVal::Bool(b) => {
                self.u8(1);
                self.bool(*b);
            }
            crate::mesh::ExtraVal::Num(n) => {
                self.u8(2);
                self.f64_canon(*n);
            }
            crate::mesh::ExtraVal::Str(s) => {
                self.u8(3);
                self.str(s);
            }
            crate::mesh::ExtraVal::Arr(arr) => {
                self.u8(4);
                self.usize(arr.len());
                for item in arr {
                    self.extra_val(item);
                }
            }
        }
    }

    fn extras_map(&mut self, map: &crate::mesh::ExtrasMap) {
        self.usize(map.len());
        for (k, v) in map {
            self.str(k);
            self.extra_val(v);
        }
    }

    fn socket_map(&mut self, map: &crate::mesh::SocketMap) {
        self.usize(map.len());
        for (k, sock) in map {
            self.str(k);
            self.vec3(sock.position);
            self.vec3(sock.rotation_deg);
            self.extras_map(&sock.extras);
        }
    }

    #[inline]
    fn finish(self) -> u64 {
        self.0
    }
}

fn part_fingerprint(entry: &PartEntry) -> u64 {
    let mut h = Fnv64::new();
    let m = &entry.mesh;
    h.usize(m.verts.len());
    for &v in &m.verts {
        h.vec3(v);
    }
    h.usize(m.faces.len());
    for f in &m.faces {
        h.usize(f.verts.len());
        for &vi in &f.verts {
            h.usize(vi);
        }
        h.usize(f.tags.len());
        for t in &f.tags {
            h.str(t);
        }
        h.u16(f.mat_id);
        h.u16(f.crease_encode);
        h.u8(f.weighted_flag);
        h.u16(f.part_group);
        match &f.slot {
            Some(s) => {
                h.u8(1);
                h.str(s);
            }
            None => h.u8(0),
        }
        h.usize(f.uvs.len());
        for uv in &f.uvs {
            h.f32_canon(uv[0]);
            h.f32_canon(uv[1]);
        }
        h.usize(f.uvs2.len());
        for uv in &f.uvs2 {
            h.f32_canon(uv[0]);
            h.f32_canon(uv[1]);
        }
        h.usize(f.normals.len());
        for n in &f.normals {
            h.f32_canon(n[0]);
            h.f32_canon(n[1]);
            h.f32_canon(n[2]);
        }
        h.usize(f.colors.len());
        for c in &f.colors {
            h.f32_canon(c[0]);
            h.f32_canon(c[1]);
            h.f32_canon(c[2]);
            h.f32_canon(c[3]);
        }
    }
    h.usize(m.materials.len());
    for mat in &m.materials {
        h.str(&mat.name);
        for c in mat.color {
            h.f32_canon(c);
        }
        h.f32_canon(mat.metallic);
        h.f32_canon(mat.roughness);
        match &mat.shader {
            Some(sh) => {
                h.u8(1);
                h.u8(sh.mode as u8);
                for c in sh.base_color {
                    h.f32_canon(c);
                }
                for c in sh.accent_color {
                    h.f32_canon(c);
                }
                h.f64_canon(sh.freq);
                h.f64_canon(sh.warp);
                h.u64(sh.seed);
                h.f64_canon(sh.z_range[0]);
                h.f64_canon(sh.z_range[1]);
                match sh.overlay_color {
                    Some(oc) => {
                        h.u8(1);
                        for c in oc {
                            h.f32_canon(c);
                        }
                    }
                    None => h.u8(0),
                }
                h.f64_canon(sh.overlay_min_nz);
                h.f64_canon(sh.overlay_blend);
                h.f64_canon(sh.overlay_noise);
                h.f64_canon(sh.edge_accent);
            }
            None => h.u8(0),
        }
        h.extras_map(&mat.extras);
    }
    h.usize(m.custom_attrs.len());
    for (k, attr) in &m.custom_attrs {
        h.str(k);
        h.u8(attr.kind as u8);
        h.usize(attr.corners.len());
        for row in &attr.corners {
            h.usize(row.len());
            for v in row {
                for c in *v {
                    h.f32_canon(c);
                }
            }
        }
    }
    match m.smooth_angle_deg {
        Some(a) => {
            h.u8(1);
            h.f64_canon(a);
        }
        None => h.u8(0),
    }
    h.bool(m.weighted_normals);
    h.usize(m.sharp_edges.len());
    for &(a, b) in &m.sharp_edges {
        h.usize(a);
        h.usize(b);
    }
    h.bool(m.inverted_shell);
    h.bool(m.allow_overlap);
    h.usize(m.intents.len());
    for s in &m.intents {
        h.str(s);
    }
    match m.pivot {
        Some(p) => {
            h.u8(1);
            h.vec3(p);
        }
        None => h.u8(0),
    }
    h.extras_map(&m.node_extras);
    h.socket_map(&m.sockets);
    match &m.baked_texture {
        Some(bt) => {
            h.u8(1);
            h.u32(bt.width);
            h.u32(bt.height);
            h.f32_canon(bt.metallic);
            h.f32_canon(bt.roughness);
            h.usize(bt.png_bytes.len());
            h.bytes(&bt.png_bytes);
        }
        None => h.u8(0),
    }
    match &entry.instance {
        Some(inst) => {
            h.u8(1);
            h.vec3(inst.translation);
            h.vec3(inst.rotation_deg);
            h.vec3(inst.scale);
            h.extras_map(&inst.node_extras);
            h.socket_map(&inst.extra_sockets);
        }
        None => h.u8(0),
    }
    h.finish()
}
