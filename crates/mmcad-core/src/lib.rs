//! mmcad-core: Headless, transactional, agent-native 3D polyhedral modeling kernel.
//!
//! Designed around:
//! - Double-precision polyhedral meshes with persistent topological lineage/tags
//! - Semantic & geometric selectors (zero reliance on fragile integer indices)
//! - Tolerance-guided BVH-localized CSG booleans with coplanar tie-breaking, repair, and perturbation retry
//! - Catmull-Clark subdivision, polyhedral bevel, extrude, inset, revolve, sweep, shell, solidify, deformers
//! - Copy-on-write (Arc) transactional snapshots/rollback and automatic topological invariants
//! - Compact (~100-token) spatial/topological observation & delta channel
//! - Native binary GLB (glTF 2.0 Y-up), faceted STEP AP214, 3MF, OBJ, and binary STL export

pub mod bake;
pub mod boolean;
pub mod curves;
pub mod deform;
pub mod det_math;
pub mod dfm;
pub mod export;
pub mod import;
pub mod invariants;
pub mod ir;
pub mod math;
pub mod mesh;
pub mod nature;
pub mod ops;
pub mod primitives;
pub mod remesh;
pub mod render;
#[cfg(not(target_arch = "wasm32"))]
pub mod sandbox;
pub mod scene;
pub mod selector;
pub mod spatial;
pub mod uv;

pub use bake::{BakedTexture, BakeStats, ShadeMode, SpatialShader};
pub use dfm::{check_printability, parse_bed_mm, DfmIssue, PrintCheckConfig, PrintCheckReport};
pub use export::LengthUnit;
pub use invariants::MeshInvariants;
pub use mesh::{
    extras_extend, extras_get, extras_insert, sockets_insert, validate_custom_attr_name,
    CustomAttr, CustomAttrKind, ExtraVal, ExtrasMap, Face, LineageId, Material, PolyMesh,
    SocketAnchor, SocketMap,
};
pub use nature::{Frame, NoiseField, NoiseKind};
pub use render::{RenderOpts, RenderView};
pub use scene::{Observation, Scene, SceneError};
pub use selector::{EdgeSelector, FaceSelector};
pub use spatial::{ClearanceReport, SectionReport};
