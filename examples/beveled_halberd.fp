# Hard-Surface Multi-PBR Beveled Halberd (6.30 m, 70/30 shaft-to-head ratio, +Y-up in GLB)
units(m)

# 1. Hardwood Polearm Shaft (0.00..4.41 m band, steady r = 0.115 m >= 0.112 m)
_shaft = cyl(0.115, 4.02, segs=24, z0=0.40)
  | crease(45)
  | shade("wood", name="hardwood_shaft", color=(0.31, 0.18, 0.09), accent=(0.52, 0.33, 0.18), freq=3.6, warp=1.1, metallic=0.0, roughness=0.72, edge_accent=0.35, seed=11)

# 2. Ornate Cast Bronze Trim: Smooth Tapered Pommel Collar (z=0.00..0.46), Ferrules, & Socket (z=4.41..4.97)
_pommel = revolve([
    (0.0, 0.00),
    (0.118, 0.00),
    (0.156, 0.045),
    (0.156, 0.185),
    (0.138, 0.225),
    (0.138, 0.285),
    (0.125, 0.350),
    (0.1165, 0.460),
    (0.0, 0.460)
], segs=24)

_ferrule_low = cyl(0.135, 0.15, segs=24, z0=1.45)
  | bevel(top_rim, 0.018, angle=38)
  | bevel(bottom_rim, 0.018, angle=38)
_ferrule_mid = cyl(0.135, 0.15, segs=24, z0=2.95)
  | bevel(top_rim, 0.018, angle=38)
  | bevel(bottom_rim, 0.018, angle=38)
_ferrule_neck = cyl(0.145, 0.17, segs=24, z0=4.25)
  | bevel(top_rim, 0.024, angle=38)
  | bevel(bottom_rim, 0.024, angle=38)

_socket_core = cyl(0.158, 0.56, segs=16, z0=4.41)
  | bevel(top_rim, 0.038, angle=38)
  | bevel(bottom_rim, 0.038, angle=38)

# Chamfered hexagonal lug bolster framing the halberd socket
_bolster_pts = [
    (-0.22, -0.14), (0.22, -0.14), (0.26, 0.0), (0.22, 0.14),
    (-0.22, 0.14), (-0.26, 0.0)
]
_socket_bolster = bevel_extrude(_bolster_pts, z0=-0.165, z1=0.165, mode="hex", angle=38, crease=32)
  | rot(90, 0, 0)
  | move(0, 0, 4.69)

_socket = _socket_core | add(_socket_bolster)
_bronze_trim = merge([_pommel, _ferrule_low, _ferrule_mid, _ferrule_neck, _socket])
  | crease(32)
  | shade("bronze", name="cast_bronze", color=(0.68, 0.49, 0.22), accent=(0.90, 0.72, 0.36), freq=2.8, warp=1.0, metallic=0.84, roughness=0.24, edge_accent=0.72, seed=22)

# 3. Forged Dark Gunmetal Steel Head: 37-deg Spear & Fluke + Deep ~50%-Chord 38-deg Dual-Slope Diamond Axe Wing
_spear_pts = [
    (-0.11, -0.16),
    (0.11, -0.16),
    (0.14, 0.10),
    (0.19, 0.42),
    (0.14, 0.84),
    (0.06, 1.24),
    (0.0, 1.56)
]
_spear = bevel_extrude(_spear_pts, z0=-0.06, z1=0.06, mode="diamond", angle=37, crease=28)
  | rot(90, 0, 0)
  | move(0, 0, 4.74)

# Broad crescent axe wing (+X cutting edge, ~50% chord central 38-deg dual-slope diamond ridge)
_crescent_pts = [
    (0.15, -0.33),
    (0.36, -0.48),
    (0.56, -0.59),
    (0.76, -0.65),
    (0.84, -0.44),
    (0.79, -0.14),
    (0.76, 0.10),
    (0.81, 0.36),
    (0.86, 0.56),
    (0.64, 0.52),
    (0.42, 0.40),
    (0.24, 0.27),
    (0.15, 0.20)
]
_crescent = bevel_extrude(_crescent_pts, z0=-0.08, z1=0.08, mode="diamond", angle=38, crease=28)
  | rot(90, 0, 0)
  | move(0, 0, 4.76)

# Rear armor-piercing fluke (-X hooked spike with clean 37-deg symmetric diamond ridge bevel)
_fluke_pts = [
    (-0.14, 0.14),
    (-0.36, 0.10),
    (-0.56, 0.03),
    (-0.70, -0.05),
    (-0.48, -0.08),
    (-0.28, -0.11),
    (-0.14, -0.13)
]
_fluke = bevel_extrude(_fluke_pts, z0=-0.055, z1=0.055, mode="diamond", angle=37, crease=28)
  | rot(90, 0, 0)
  | move(0, 0, 4.71)

_steel_head = merge([_spear, _crescent, _fluke])
  | crease(28)
  | shade("steel", name="forged_steel", color=(0.27, 0.30, 0.35), accent=(0.54, 0.58, 0.65), freq=3.6, warp=1.4, metallic=0.85, roughness=0.22, edge_accent=0.72, seed=33)

beveled_halberd = merge([_shaft, _bronze_trim, _steel_head])
  | align_z0(0)
  | bake(512)
