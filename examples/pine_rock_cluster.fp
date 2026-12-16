# Parameterized Stratified Mossy Rock Crag + Gnarled Pine Tree + Cloud-Pad Canopy + Basal Tufts
# Uses all 6 procedural nature principles in pure Forma-Pipe.

units(m)

def _main_crag(seed=301) =
  hull(count=34, rx=vary(1.26, 0.12, 1, seed=seed), ry=vary(0.98, 0.10, 2, seed=seed), rz=vary(1.18, 0.09, 3, seed=seed), jitter=0.30, flat_bottom=true, seed=seed)
  | subdivide(0.40)
  | displace(strata(freq=3.4, octaves=3, warp=0.55, seed=seed), amp=0.075, fade=(0.08, 0.45), pin_bottom=true)
  | displace(ridged(freq=1.6, octaves=3, warp=0.80, seed=seed + 17), amp=0.085, fade=(0.10, 0.55), pin_bottom=true)
  | align_z0(0)

def _shoulder_crag(seed=301) =
  hull(count=24, rx=vary(0.88, 0.10, 4, seed=seed), ry=vary(0.75, 0.08, 5, seed=seed), rz=vary(0.82, 0.08, 6, seed=seed), jitter=0.28, flat_bottom=true, seed=seed + 31)
  | subdivide(0.40)
  | displace(strata(freq=3.8, octaves=3, warp=0.45, seed=seed + 31), amp=0.055, fade=(0.08, 0.35), pin_bottom=true)
  | align_z0(0)
  | move(vary(-0.74, 0.14, 7, seed=seed), vary(0.24, 0.12, 8, seed=seed), 0)

def _mossy_crag(seed=301) =
  merge([_main_crag(seed), _shoulder_crag(seed)])
  | align_z0(0)
  | shade("strata", name="mossy_crag", color=(0.28, 0.27, 0.25), accent=(0.58, 0.54, 0.47), freq=3.6, warp=0.48, moss=(0.26, 0.46, 0.18), moss_nz=0.56, moss_blend=0.18, moss_noise=0.16, roughness=0.88, seed=seed)

def _pine_trunk(seed=301) =
  branches(length=vary(3.48, 0.08, 9, seed=seed), d=vary(0.42, 0.03, 10, seed=seed), levels=2, children=6, attach=(0.40, 0.90), angle=vary(56.0, 4.0, 11, seed=seed), azimuth=137.507764, length_ratio=0.50, diameter_ratio=0.58, tip_ratio=0.22, wander=0.28, droop=0.08, jitter=0.12, facets=7, crown_tip=true, seed=seed + 73)
  | rot(vary(4.0, 3.0, 12, seed=seed), vary(-5.0, 3.0, 13, seed=seed), vary(0.0, 35.0, 14, seed=seed))
  | move(vary(0.20, 0.08, 15, seed=seed), vary(-0.06, 0.08, 16, seed=seed), 0.68)
  | shade("bark", name="pine_bark", color=(0.26, 0.17, 0.11), accent=(0.46, 0.32, 0.21), freq=5.2, warp=0.60, roughness=0.90, seed=seed + 73)

def _cloud_pad(seed=301) =
  tufts(shape="pad", lobes=5, w=vary(1.38, 0.09, 17, seed=seed), h=vary(0.46, 0.04, 18, seed=seed), amp=0.14, detail=2, seed=seed + 109)
  | shade("canopy", name="pine_canopy", color=(0.13, 0.31, 0.14), accent=(0.33, 0.56, 0.24), freq=2.8, warp=1.2, roughness=0.82, seed=seed + 109)

def _tree_with_canopy(tree, seed=301) =
  tree
  | merge(place(_cloud_pad(seed), tree | tips(), offset=-0.06, upright=0.88, scale_var=0.20, scale_by_frame=false, yaw_jitter=true, z_min=1.9, seed=seed + 149))

def _tuft_proto(seed=301) =
  tufts(shape="cone", blades=7, h=vary(0.44, 0.05, 19, seed=seed), w=0.11, spread=0.10, lean=26.0, curl=0.22, facets=4, seed=seed + 211)
  | shade("foliage", name="grass_tufts", color=(0.20, 0.41, 0.16), accent=(0.45, 0.66, 0.25), freq=3.0, roughness=0.80, seed=seed + 211)

def _crag_with_ledge_tufts(crag, seed=301) =
  crag
  | merge(place(_tuft_proto(seed), crag | scatter(count=36, min_dist=0.35, seed=seed + 241) | filter(min_normal_z=0.56, min_z=0.26, limit=6) | offset(-0.04), offset=-0.03, upright=0.72, scale_var=0.22, yaw_jitter=true, z_min=0.05, seed=seed + 257))

def _basal_tufts(seed=301) =
  place(_tuft_proto(seed), [frame(at=(vary(0.92, 0.14, i, seed=seed + 271) * cos(2 * pi * i / 7 + seed * 0.13), vary(0.76, 0.12, i + 20, seed=seed + 271) * sin(2 * pi * i / 7 + seed * 0.13), 0.0), normal=(0.0, 0.0, 1.0), yaw=360.0 * i / 7.0) for i in range(7)], offset=0.0, upright=1.0, scale_var=0.22, yaw_jitter=true, z_min=0.0, seed=seed + 293)

def build_pine_rock_cluster(seed=301) =
  merge([_crag_with_ledge_tufts(_mossy_crag(seed), seed), _tree_with_canopy(_pine_trunk(seed), seed), _basal_tufts(seed)])
  | align_z0(0)
  | intent("organic_socket_assembly")
  | bake(512)

pine_rock = build_pine_rock_cluster(301)
