# Ornate Beveled Bronze Brazier on Chamfered Stone Plinth (~2.05 m tall, +Y-up in GLB)
units(m)

# 1. Multi-Tiered Chamfered Carved Stone Plinth (z = 0.00..1.14 m)
_plinth_base = box(1.36, 1.36, 0.28, z0=0.0)
  | bevel(vertical, 0.14, segs=1)
  | bevel(top_rim, 0.08, angle=38)
  | bevel(bottom_rim, 0.04, angle=45)

_plinth_step = box(1.06, 1.06, 0.18, z0=0.26)
  | bevel(vertical, 0.12, segs=1)
  | bevel(top_rim, 0.06, angle=38)

_pedestal_shaft = cyl(0.40, 0.56, segs=8, z0=0.42)
  | bevel(top_rim, 0.045, angle=36)
  | bevel(bottom_rim, 0.045, angle=36)

_plinth_cap = box(0.96, 0.96, 0.20, z0=0.94)
  | bevel(vertical, 0.12, segs=1)
  | bevel(top_rim, 0.065, angle=38)
  | bevel(bottom_rim, 0.045, angle=38)

_stone_plinth = _plinth_base | add(_plinth_step) | add(_pedestal_shaft) | add(_plinth_cap)
  | crease(32)
  | shade("stone", name="carved_stone", color=(0.40, 0.39, 0.36), accent=(0.60, 0.58, 0.54), freq=3.2, warp=1.1, metallic=0.0, roughness=0.82, edge_accent=0.60, seed=41)

# 2. Ornate Beveled Bronze Fire Bowl + Chamfered Rim + Side Lugs (z = 1.12..2.05 m)
# Revolved closed cross-section with crisp 36-38 deg beveled outer & inner rim lips
_bowl = revolve([
    (0.0, 1.12),
    (0.36, 1.12),
    (0.40, 1.18),
    (0.33, 1.25),
    (0.44, 1.34),
    (0.68, 1.56),
    (0.84, 1.82),
    (0.92, 1.94),
    (0.84, 2.02),
    (0.72, 2.02),
    (0.64, 1.95),
    (0.56, 1.72),
    (0.32, 1.54),
    (0.0, 1.50)
], segs=16)

# Decorative ring band below bowl rim with 38-deg chamfers
_rim_band = cyl(0.88, 0.12, segs=16, z0=1.78)
  | bevel(top_rim, 0.035, angle=38)
  | bevel(bottom_rim, 0.035, angle=38)

# 4 ornate hex-beveled bronze lugs around the bowl rim (reaching z = 2.05 m)
_lug_pts = [
    (0.0, -0.14),
    (0.18, -0.10),
    (0.24, 0.06),
    (0.18, 0.22),
    (0.02, 0.24)
]
_lug_one = bevel_extrude(_lug_pts, z0=-0.065, z1=0.065, mode="hex", angle=38, crease=32)
  | rot(90, 0, 0)
  | move(0.80, 0.0, 1.81)
_lugs = _lug_one | radial(4, axis=z, union=false)

_bronze_bowl = _bowl | add(_rim_band)
_bronze_all = merge([_bronze_bowl, _lugs])
  | crease(32)
  | shade("bronze", name="ornate_bronze", color=(0.70, 0.50, 0.23), accent=(0.92, 0.74, 0.38), freq=3.0, warp=1.0, metallic=0.84, roughness=0.23, edge_accent=0.72, seed=52)

bronze_brazier = merge([_stone_plinth, _bronze_all])
  | align_z0(0)
  | bake(512)
