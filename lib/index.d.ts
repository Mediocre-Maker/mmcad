export type LengthUnit = "mm" | "cm" | "m" | "in";

export interface FormaObservation {
  ok: boolean;
  elapsed_ms: number;
  unit?: LengthUnit;
  last_part?: string;
  text: string;
  parts: Record<string, unknown>;
}

export interface DfmIssue {
  severity: "error" | "warning" | string;
  code: string;
  message: string;
}

export interface FormaPrintCheckReport {
  pass: boolean;
  unit: LengthUnit;
  watertight: boolean;
  manifold: boolean;
  consistent_winding: boolean;
  finite_verts: boolean;
  positive_volume: boolean;
  non_manifold_edges: number;
  boundary_edges: number;
  nan_verts: number;
  components: number;
  solid_shells: number;
  bbox_min_mm: [number, number, number];
  bbox_max_mm: [number, number, number];
  size_mm: [number, number, number];
  volume_mm3: number;
  surface_area_mm2: number;
  bed_mm: [number, number, number] | null;
  bed_fit: boolean | null;
  min_wall_threshold_mm: number;
  min_wall_mm: number | null;
  min_wall_location_mm: [number, number, number] | null;
  min_wall_ok: boolean;
  thin_wall_samples: number;
  wall_samples: number;
  max_overhang_threshold_deg: number;
  max_overhang_deg: number;
  overhang_area_mm2: number;
  overhang_area_pct: number;
  overhang_faces: number;
  overhang_warning: boolean;
  overlapping_shells: boolean;
  floating_shells: number;
  max_floating_gap_mm: number;
  elapsed_ms: number;
  errors: DfmIssue[];
  warnings: DfmIssue[];
  summary?: string;
}

export interface PrintCheckOptions {
  part?: string;
  minWall?: number;
  maxOverhang?: number;
  bed?: string | [number, number, number] | null;
}

export interface FormaInvariants {
  verts: number;
  faces: number;
  watertight: boolean;
  non_manifold_edges: number;
  boundary_edges: number;
  genus: number;
  volume: number;
}

export interface EvalOptions {
  dialect?: "pipe" | "compact";
  strict?: boolean;
  unit?: LengthUnit;
}

export type RenderView = "quad" | "iso" | "front" | "right" | "top" | "back" | "left" | "bottom";

export interface ExportOptions extends EvalOptions {
  part?: string;
  size?: number;
  scene?: boolean;
  view?: RenderView;
  quantize?: boolean;
}

export interface SpecOptions {
  dialect?: "pipe" | "compact";
  gbnf?: boolean;
  topic?: string;
  symbol?: string;
}

export class FormaSession {
  eval(code: string, opts?: EvalOptions): FormaObservation;
  inspect(): FormaObservation;
  setUnit(unit: LengthUnit): LengthUnit;
  tx(action: "checkpoint" | "rollback" | "undo" | "reset", tag?: string): string;
  exportBytes(
    format: "glb" | "step" | "stp" | "3mf" | "stl" | "obj" | "svg" | "png",
    opts?: { part?: string; size?: number; scene?: boolean; view?: RenderView; quantize?: boolean }
  ): Uint8Array;
  printCheck(opts?: PrintCheckOptions): FormaPrintCheckReport;
  invariants(part?: string): FormaInvariants;
  free(): void;
}

export interface FormaEngine {
  spec(opts?: SpecOptions): string;
  createSession(): FormaSession;
}

export function loadForma(wasmSource?: string | URL | Uint8Array | ArrayBuffer): Promise<FormaEngine>;
export function evalPipe(code: string, opts?: EvalOptions): Promise<FormaObservation>;
export function exportMesh(
  code: string,
  format?: "glb" | "step" | "stp" | "3mf" | "stl" | "obj" | "svg" | "png",
  opts?: ExportOptions
): Promise<Uint8Array>;
export function printCheck(code: string, opts?: EvalOptions & PrintCheckOptions): Promise<FormaPrintCheckReport>;
export function renderPng(code: string, size?: number, opts?: EvalOptions): Promise<Uint8Array>;
export function drawSvg(code: string, opts?: EvalOptions): Promise<string>;
export function getSpec(opts?: SpecOptions): Promise<string>;
