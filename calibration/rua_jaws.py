"""Public X5 jaw geometry projected into a calibrated RGB frame, in NumPy.

All XYZ are in millimetres relative to the table, angles in degrees as in X5.
Use on_plane(cal, uv, z_mm) with a *hypothesised* height, or from_pixels(cal,
uv_a, uv_b, z_mm) for two opposing marks on the same horizontal cross-section.
Pass the intended TCP, not the link6 origin, to project(cal, center_mm, yaw_deg,
opening_mm). The opening is the sum of the two prismatic joint displacements.

Projections are overlays in the supplied frame. A wrist camera moves with the
arm, so this is not a prediction of the image after moving. There is no depth,
visibility, collision, compliance or contact inference. Only the inner flat
pad faces are drawn, not the complete silhouettes of the links.
"""

from dataclasses import dataclass

import numpy as np

# X5A.urdf, joint7 and joint8, relative to link6. Axes are +Y and -Y.
_JOINTS = np.array([[86.57, 24.896, -0.24360], [86.57, -24.900, -0.24366]])
_SIGNS = np.array([1.0, -1.0])
_TCP = np.array([145.0, 0, 0])  # X5 robot_config.yml gripper_bias
# Inner quadrilateral of each public link7/8 visual mesh (local x,z).
# The distal edge is 12.57 mm beyond TCP along link6 +X.
_PAD_XZ = np.array([[56, -10.360769], [71, -4.896482], [71, 5.103517], [56, 7.967154]])
_INNER_Y = _JOINTS[:, 1] - _SIGNS * 24.494417
_CLOSED_GAP = float(_INNER_Y[0] - _INNER_Y[1])
_MAX_OPENING = 2 * 44.0


@dataclass(frozen=True)
class Grasp:
    center_mm: tuple[float, float, float]  # midpoint of the two unprojected marks
    yaw_deg: float  # closing line, modulo 180, in [-90, 90)
    width_mm: float  # distance between the two marks
    opening_mm: float  # nominal joint sum to reach this gap, not clamped to travel
    fits: bool  # gap lies within static limits, independent of reach or clearance


@dataclass(frozen=True, eq=False)
class Projection:
    center_px: np.ndarray  # (2,) projected TCP
    contact_px: np.ndarray  # (2,2) endpoints of the closing line at TCP level
    tips_px: np.ndarray  # (2,2) centres of the distal inner edges
    pads_px: np.ndarray  # (2,4,2) inner pad polygons, link7 then link8
    gap_mm: float  # predicted geometric inner spacing, not measured contact
    in_frame: bool  # all projected geometry within the image rectangle


def _camera(cal):
    k = np.asarray(cal["K"], dtype=float)
    t = np.asarray(cal["T_world_from_opencv_mm"], dtype=float)
    size = np.asarray(cal["resolution"], dtype=float)
    height = float(cal["table_z_world_mm"])
    if (
        k.shape != (3, 3)
        or t.shape != (4, 4)
        or size.shape != (2,)
        or not np.isfinite(height)
        or not np.isfinite(k).all()
        or not np.isfinite(t).all()
        or not np.isfinite(size).all()
        or not (size > 0).all()
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(k) <= 0
        or np.linalg.det(t[:3, :3]) <= 0
    ):
        raise ValueError("invalid pinhole calibration")
    return k, t[:3, :3], t[:3, 3] - [0, 0, height], size


def on_plane(cal, uv, z_mm):
    """Intersect a native RGB pixel ray with a supplied horizontal plane."""
    k, r, origin, size = _camera(cal)
    uv = np.asarray(uv, dtype=float)
    if uv.shape != (2,) or not np.all((uv >= 0) & (uv < size)) or not np.isfinite(z_mm):
        raise ValueError("expected native pixel and finite height")
    d = r @ np.linalg.solve(k, [*uv, 1])
    if abs(d[2]) < 1e-8:
        raise ValueError("ray parallel to plane")
    scale = (z_mm - origin[2]) / d[2]
    if scale <= 0:
        raise ValueError("plane behind camera")
    return tuple(map(float, origin + scale * d))


def from_pixels(cal, uv_a, uv_b, z_mm):
    """Infer a top-down grasp from opposing face pixels at an assumed height.

    The selected line is the closing direction, not the longitudinal axis.
    Width is a geometric estimate. A false 'fits' never silently clamps it.
    """
    a = np.array(on_plane(cal, uv_a, z_mm))
    b = np.array(on_plane(cal, uv_b, z_mm))
    dx, dy = (b - a)[:2]
    width = float(np.hypot(dx, dy))
    if width < 1e-8:
        raise ValueError("two distinct face pixels required")
    yaw = float((np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90)
    if abs(abs(yaw) - 90) < 1e-9:
        yaw = -90.0  # keep swapped endpoints equivalent at the branch cut
    opening = width - _CLOSED_GAP
    if abs(opening) < 1e-8:
        opening = 0.0
    if abs(opening - _MAX_OPENING) < 1e-8:
        opening = _MAX_OPENING
    return Grasp(
        tuple(map(float, (a + b) / 2)),
        yaw,
        width,
        opening,
        0 <= opening <= _MAX_OPENING,
    )


def _rotation(roll, pitch, yaw):
    """x5.orientation([r,p,y]) = Rz(90+y) Ry(p) Rx(r), link6 to world."""
    r, p, a = np.deg2rad([roll, pitch, 90 + yaw])
    cr, cp, ca = np.cos([r, p, a])
    sr, sp, sa = np.sin([r, p, a])
    return (
        np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )


def project(cal, center_mm, yaw_deg, opening_mm, pitch_deg=90, roll_deg=0):
    """Project an X5 TCP and symmetric jaw opening onto a head or wrist view.

    Draw the segment between contact_px, and each pads_px polygon closed.
    pads_px[:, 1:3] gives the individual distal edges. Coordinates are left
    unclipped for correct line clipping by the renderer. A point at or behind
    the camera plane raises ValueError instead of mirroring the geometry.
    """
    k, r, camera, size = _camera(cal)
    tcp = np.asarray(center_mm, dtype=float)
    if (
        tcp.shape != (3,)
        or not np.isfinite(tcp).all()
        or not np.isfinite([yaw_deg, pitch_deg, roll_deg]).all()
        or not 0 <= opening_mm <= _MAX_OPENING
    ):
        raise ValueError("expected finite TCP, angles and 0–88 mm opening")
    rot = _rotation(roll_deg, pitch_deg, yaw_deg)
    contact = np.zeros((2, 3))
    contact[:, 1] = _INNER_Y + _SIGNS * (opening_mm / 2)
    pads = np.empty((2, 4, 3))
    pads[:, :, 1] = contact[:, 1, None]
    pads[:, :, (0, 2)] = _PAD_XZ + (_JOINTS - _TCP)[:, None, (0, 2)]
    tips = pads[:, 1:3].mean(axis=1)
    local = np.vstack([[0, 0, 0], contact, tips, pads.reshape(-1, 3)])
    homogeneous = (local @ rot.T + tcp - camera) @ r @ k.T
    if np.any(homogeneous[:, 2] <= 1e-8):
        raise ValueError("jaw geometry crosses the camera plane")
    uv = homogeneous[:, :2] / homogeneous[:, 2:]
    uv.setflags(write=False)
    return Projection(
        uv[0],
        uv[1:3],
        uv[3:5],
        uv[5:].reshape(2, 4, 2),
        float(opening_mm + _CLOSED_GAP),
        bool(np.all((uv >= 0) & (uv < size))),
    )
