# Hard-Surface Multi-PBR Beveled Halberd (6.30 m, 70/30 shaft-to-head ratio, +Y-up in GLB)
units(m)

# 1. Hardwood Polearm Shaft (0.00..4.41 m band, r = 0.11 m >= 0.095 m)
_shaft = cyl(0.11, 4.18, segs=24, z0=0.22)
  | crease(45)
  | shade("wood", name="hardwood_shaft", color=(0.31, 0.18, 0.09), accent=(0.52, 0.33, 0.18), freq=3.6, warp=1.1, metallic=0.0, roughness=0.72, edge_accent=0.35, seed=11)

# 2. Ornate Cast Bronze Trim: Pommel (z=0.00..0.24), Ferrules, & Beveled Socket Collar (z=4.41..4.95)
_pommel_base = cyl(0.155, 0.22, segs=12, z0=0.02)
  | bevel(top_rim, 0.055, angle=38)
  | bevel(bottom_rim, 0.035, angle=40)
_pommel_finial = cone(0.11, 0.03, 0.08, segs=12) | align_z0(0.0)
_pommel = _pommel_base | add(_pommel_finial) | align_z0(0.0)

_ferrule_low = cyl(0.132, 0.14, segs=16, z0=1.45)
  | bevel(top_rim, 0.025, angle=38)
  | bevel(bottom_rim, 0.025, angle=38)
_ferrule_mid = cyl(0.132, 0.14, segs=16, z0=2.95)
  | bevel(top_rim, 0.025, angle=38)
  | bevel(bottom_rim, 0.025, angle=38)
_ferrule_neck = cyl(0.142, 0.16, segs=16, z0=4.26)
  | bevel(top_rim, 0.03, angle=38)
  | bevel(bottom_rim, 0.03, angle=38)

_socket_core = cyl(0.156, 0.56, segs=12, z0=4.41)
  | bevel(top_rim, 0.045, angle=38)
  | bevel(bottom_rim, 0.045, angle=38)

# Chamfered hexagonal lug bolster framing the halberd socket
_bolster_pts = [
    (-0.20, -0.14), (0.20, -0.14), (0.24, 0.0), (0.20, 0.14),
    (-0.20, 0.14), (-0.24, 0.0)
]
_socket_bolster = bevel_extrude(_bolster_pts, z0=-0.165, z1=0.165, mode="hex", angle=38, crease=32)
  | rot(90, 0, 0)
  | move(0, 0, 4.69)

_socket = _socket_core | add(_socket_bolster)
_bronze_trim = merge([_pommel, _ferrule_low, _ferrule_mid, _ferrule_neck, _socket])
  | crease(32)
  | shade("bronze", name="cast_bronze", color=(0.68, 0.49, 0.22), accent=(0.90, 0.72, 0.36), freq=2.8, warp=1.0, metallic=0.84, roughness=0.24, edge_accent=0.72, seed=22)

# 3. Forged Steel Weapon Head: 36-deg Double-Sided Diamond Spearhead + 35-deg Wedge Crescent & Diamond Fluke
_spear_pts = [
    (-0.11, -0.16),
    (0.11, -0.16),
    (0.14, 0.10),
    (0.19, 0.42),
    (0.14, 0.84),
    (0.06, 1.24),
    (0.0, 1.56)
]
_spear = bevel_extrude(_spear_pts, z0=-0.06, z1=0.06, mode="diamond", angle=36, crease=32)
  | rot(90, 0, 0)
  | move(0, 0, 4.74)

# Curved crescent axe blade (+X cutting edge, 35-deg V-grind wedge bevel on sweeping outer arc)
_crescent_pts = [
    (0.13, -0.34),
    (0.32, -0.44),
    (0.54, -0.57),
    (0.74, -0.65),
    (0.84, -0.44),
    (0.80, -0.14),
    (0.77, 0.10),
    (0.82, 0.36),
    (0.86, 0.56),
    (0.64, 0.52),
    (0.42, 0.40),
    (0.24, 0.28),
    (0.13, 0.22)
]
_crescent = bevel_extrude(_crescent_pts, z0=-0.075, z1=0.075, mode="wedge", angle=35, dir=(1, 0), spread=60, crease=32)
  | rot(90, 0, 0)
  | move(0, 0, 4.76)

# Rear armor-piercing fluke (-X hooked spike with clean 35-deg symmetric diamond ridge bevel)
_fluke_pts = [
    (-0.12, 0.14),
    (-0.36, 0.10),
    (-0.56, 0.03),
    (-0.70, -0.05),
    (-0.48, -0.08),
    (-0.28, -0.11),
    (-0.12, -0.13)
]
_fluke = bevel_extrude(_fluke_pts, z0=-0.055, z1=0.055, mode="diamond", angle=35, crease=32)
  | rot(90, 0, 0)
  | move(0, 0, 4.71)

_steel_head = merge([_spear, _crescent, _fluke])
  | crease(30)
  | shade("steel", name="forged_steel", color=(0.66, 0.70, 0.75), accent=(0.90, 0.93, 0.96), freq=3.4, warp=1.4, metallic=0.85, roughness=0.22, edge_accent=0.85, seed=33)

beveled_halberd = merge([_shaft, _bronze_trim, _steel_head])
  | align_z0(0)
  | bake(512)
