# Parameterized Stratified Mossy Rock Crag + Companion Boulders + Stout Pine Tree + Cloud-Pad Canopy + Blunt-Tip Basal Tufts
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

def _companion_crag_a(seed=301) =
  hull(count=20, rx=vary(0.62, 0.07, 21, seed=seed), ry=vary(0.52, 0.06, 22, seed=seed), rz=vary(0.50, 0.06, 23, seed=seed), jitter=0.26, flat_bottom=true, seed=seed + 47)
  | subdivide(0.36)
  | displace(strata(freq=4.0, octaves=3, warp=0.45, seed=seed + 47), amp=0.04, fade=(0.06, 0.26), pin_bottom=true)
  | align_z0(0)
  | move(vary(0.88, 0.10, 24, seed=seed), vary(-0.36, 0.10, 25, seed=seed), 0)

def _companion_crag_b(seed=301) =
  hull(count=18, rx=vary(0.48, 0.06, 26, seed=seed), ry=vary(0.44, 0.05, 27, seed=seed), rz=vary(0.38, 0.05, 28, seed=seed), jitter=0.25, flat_bottom=true, seed=seed + 61)
  | subdivide(0.34)
  | displace(strata(freq=4.2, octaves=3, warp=0.42, seed=seed + 61), amp=0.032, fade=(0.05, 0.22), pin_bottom=true)
  | align_z0(0)
  | move(vary(0.18, 0.12, 29, seed=seed), vary(0.82, 0.09, 30, seed=seed), 0)

def _mossy_crag(seed=301) =
  merge([_main_crag(seed), _shoulder_crag(seed), _companion_crag_a(seed), _companion_crag_b(seed)])
  | align_z0(0)
  | shade("strata", name="mossy_crag", color=(0.28, 0.27, 0.25), accent=(0.58, 0.54, 0.47), freq=3.6, warp=0.48, moss=(0.26, 0.46, 0.18), moss_nz=0.56, moss_blend=0.18, moss_noise=0.16, roughness=0.88, seed=seed)

def _pine_trunk(seed=301) =
  branches(length=vary(3.64, 0.08, 9, seed=seed), d=vary(0.45, 0.03, 10, seed=seed), levels=2, children=6, attach=(0.40, 0.88), angle=vary(54.0, 4.0, 11, seed=seed), azimuth=137.507764, length_ratio=0.48, diameter_ratio=0.60, tip_ratio=0.52, min_d=0.115, wander=0.26, droop=0.08, jitter=0.12, facets=12, crown_tip=true, seed=seed + 73)
  | rot(vary(4.0, 3.0, 12, seed=seed), vary(-5.0, 3.0, 13, seed=seed), vary(0.0, 35.0, 14, seed=seed))
  | move(vary(0.20, 0.08, 15, seed=seed), vary(-0.06, 0.08, 16, seed=seed), 0.68)
  | shade("bark", name="pine_bark", color=(0.26, 0.17, 0.11), accent=(0.46, 0.32, 0.21), freq=5.2, warp=0.60, roughness=0.90, seed=seed + 73)

def _cloud_pad(seed=301) =
  tufts(shape="pad", lobes=5, w=vary(1.42, 0.08, 17, seed=seed), h=vary(0.48, 0.04, 18, seed=seed), amp=0.13, detail=2, seed=seed + 109)
  | shade("canopy", name="pine_canopy", color=(0.13, 0.31, 0.14), accent=(0.33, 0.56, 0.24), freq=2.8, warp=1.2, roughness=0.82, seed=seed + 109)

def _tree_with_canopy(tree, seed=301) =
  tree
  | merge(place(_cloud_pad(seed), tree | tips(), offset=-0.17, upright=0.88, scale_var=0.14, scale_by_frame=false, yaw_jitter=true, z_min=1.9, seed=seed + 149))

def _tuft_proto(seed=301) =
  tufts(shape="cone", blades=6, h=vary(0.40, 0.04, 19, seed=seed), w=0.135, spread=0.08, lean=19.0, curl=0.14, facets=5, tip_ratio=0.25, seed=seed + 211)
  | shade("foliage", name="grass_tufts", color=(0.20, 0.41, 0.16), accent=(0.45, 0.66, 0.25), freq=3.0, roughness=0.80, seed=seed + 211)

def _crag_with_ledge_tufts(crag, seed=301) =
  crag
  | merge(place(_tuft_proto(seed), crag | scatter(count=42, min_dist=0.34, seed=seed + 241) | filter(min_normal_z=0.72, min_z=0.30, max_z=1.18, limit=5) | offset(-0.05), offset=-0.04, upright=0.86, scale_var=0.18, yaw_jitter=true, z_min=0.05, seed=seed + 257))

def _basal_tufts(seed=301) =
  place(_tuft_proto(seed), [frame(at=(vary(0.84, 0.10, i, seed=seed + 271) * cos(2 * pi * i / 7 + seed * 0.13), vary(0.70, 0.10, i + 20, seed=seed + 271) * sin(2 * pi * i / 7 + seed * 0.13), 0.0), normal=(0.0, 0.0, 1.0), yaw=360.0 * i / 7.0) for i in range(7)], offset=0.0, upright=1.0, scale_var=0.18, yaw_jitter=true, z_min=0.0, seed=seed + 293)

def build_pine_rock_cluster(seed=301) =
  merge([_crag_with_ledge_tufts(_mossy_crag(seed), seed), _tree_with_canopy(_pine_trunk(seed), seed), _basal_tufts(seed)])
  | align_z0(0)
  | intent("organic_socket_assembly")
  | bake(512)

pine_rock = build_pine_rock_cluster(301)
