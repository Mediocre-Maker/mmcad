# Flat Baseline Halberd (matching 6.30 m silhouette, 70/30 ratio, smooth unsplit normals, single matte swatch)
units(m)

_shaft = cyl(0.11, 4.20, segs=24, z0=0.22)
_pommel = cyl(0.155, 0.24, segs=12, z0=0.0)
_ferrule_low = cyl(0.132, 0.14, segs=16, z0=1.45)
_ferrule_mid = cyl(0.132, 0.14, segs=16, z0=2.95)
_ferrule_neck = cyl(0.142, 0.16, segs=16, z0=4.26)
_socket = cyl(0.156, 0.56, segs=12, z0=4.41)

_spear_pts = [
    (-0.11, -0.16),
    (0.11, -0.16),
    (0.14, 0.10),
    (0.19, 0.42),
    (0.14, 0.84),
    (0.06, 1.24),
    (0.0, 1.56)
]
_spear = extrude2d(_spear_pts, z0=-0.06, z1=0.06)
  | rot(90, 0, 0)
  | move(0, 0, 4.74)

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
_crescent = extrude2d(_crescent_pts, z0=-0.075, z1=0.075)
  | rot(90, 0, 0)
  | move(0, 0, 4.76)

_fluke_pts = [
    (-0.12, 0.14),
    (-0.36, 0.10),
    (-0.56, 0.03),
    (-0.70, -0.05),
    (-0.48, -0.08),
    (-0.28, -0.11),
    (-0.12, -0.13)
]
_fluke = extrude2d(_fluke_pts, z0=-0.055, z1=0.055)
  | rot(90, 0, 0)
  | move(0, 0, 4.71)

beveled_halberd_flat = merge([
    _shaft, _pommel, _ferrule_low, _ferrule_mid, _ferrule_neck, _socket,
    _spear, _crescent, _fluke
])
  | smooth(180)
  | mat("flat_matte", color=(0.58, 0.58, 0.60), metallic=0.0, roughness=1.0)
  | align_z0(0)
