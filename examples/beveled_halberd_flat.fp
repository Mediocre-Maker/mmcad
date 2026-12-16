# Flat Baseline Halberd (matching 6.30 m silhouette, 70/30 ratio, smooth unsplit normals, single matte swatch)
units(m)

_shaft = cyl(0.115, 4.02, segs=24, z0=0.40)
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
_ferrule_mid = cyl(0.135, 0.15, segs=24, z0=2.95)
_ferrule_neck = cyl(0.145, 0.17, segs=24, z0=4.25)
_socket = cyl(0.158, 0.56, segs=16, z0=4.41)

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
_crescent = extrude2d(_crescent_pts, z0=-0.08, z1=0.08)
  | rot(90, 0, 0)
  | move(0, 0, 4.76)

_fluke_pts = [
    (-0.14, 0.14),
    (-0.36, 0.10),
    (-0.56, 0.03),
    (-0.70, -0.05),
    (-0.48, -0.08),
    (-0.28, -0.11),
    (-0.14, -0.13)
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
