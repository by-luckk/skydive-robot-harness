"""RoboDojo X5 camera geometry from calibration constants and proprioception.

Pixels use the original 640 x 480 frame (u right, v down). Table coordinates
use world X/Y in mm and Z above the tabletop in mm. Heights passed to the
inverse are assumptions made by the caller; RGB alone provides no depth.

Sources in RoboDojo: env_cfg/camera/{camera_config.yml,template.py},
env/camera_manager/camera_manager.py, env_cfg/scene/default.yml, X5A.urdf
and the x5 robot_config.yml. ee_pose is the raw left_ee_pose or right_ee_pose
from the same observation as the image: [x_m, y_m, z_m, qw, qx, qy, qz].
"""

from math import cos, isfinite, pi, radians, sin, sqrt

import numpy as np

WIDTH, HEIGHT = 640, 480
CX, CY = WIDTH / 2, HEIGHT / 2
# CameraManager.get_camera_intrinsics uses square pixels and horizontal aperture.
FOCAL_PX = WIDTH * 10.0 / 22.212
TABLE_Z_MM = 740.0 + 50.0 / 2
CAM_Y_MM = -410.0
CAM_Z_MM = 1308.0
_C, _S = sqrt(3) / 2, 0.5  # USD Rx(30 deg)


def calibration():
    """Return JSON-compatible public camera parameters. World translation in mm."""
    return {
        "resolution": [WIDTH, HEIGHT],
        "K": [[FOCAL_PX, 0, CX], [0, FOCAL_PX, CY], [0, 0, 1]],
        # Image rays use OpenCV axes (right, down, forward). Convert from USD
        # by flipping both local Y and local Z before applying the camera pose.
        "T_world_from_opencv_mm": [
            [1, 0, 0, 0],
            [0, -_C, _S, CAM_Y_MM],
            [0, -_S, -_C, CAM_Z_MM],
            [0, 0, 0, 1],
        ],
        "table_z_world_mm": TABLE_Z_MM,
    }


def pixel_to_xy(u, v, z_mm=0):
    """Intersect the ray through (u,v) with a specified horizontal plane."""
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT and isfinite(z_mm)):
        raise ValueError("expected native image coordinates and finite height")
    dy = (v - CY) / FOCAL_PX
    depth = (CAM_Z_MM - TABLE_Z_MM - z_mm) / (_C + _S * dy)
    if depth <= 0:
        raise ValueError("plane does not intersect the forward ray")
    return (u - CX) * depth / FOCAL_PX, CAM_Y_MM + (_S - _C * dy) * depth


def xy_to_pixel(x_mm, y_mm, z_mm=0):
    """Project a table-frame point, returning unclipped (u, v) for overlays."""
    if not all(map(isfinite, (x_mm, y_mm, z_mm))):
        raise ValueError("expected finite coordinates")
    forward = y_mm - CAM_Y_MM
    below = CAM_Z_MM - TABLE_Z_MM - z_mm
    depth = _S * forward + _C * below
    if depth <= 0:
        raise ValueError("point is behind the camera")
    return (
        CX + FOCAL_PX * x_mm / depth,
        CY + FOCAL_PX * (_S * below - _C * forward) / depth,
    )


WRIST_FOCAL_PX = WIDTH * 13.0 / 20.955


def _ry(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def _rz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


# X5A.urdf hand_to_camera_mount, camera_joint (extrinsic XYZ), followed by
# the wrist sensor's local offset and intrinsic XYZ rotation (USD axes).
_MOUNT = _rz(-3.1416)
_CAM_LINK = _MOUNT @ _rz(pi) @ _ry(0.3491)
_WRIST_POSITION = [57, 0, 0] + _MOUNT @ [-27.5, 0, 50] + _CAM_LINK @ [0, 0, 1]
_WRIST_ROTATION = _CAM_LINK @ _ry(radians(-80)) @ _rz(-pi / 2) @ np.diag([1, -1, -1])


def _link6(ee_pose):
    pose = np.asarray(ee_pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("expected a 7-element link6 pose")
    norm = np.linalg.norm(pose[3:])
    if not 0.99 < norm < 1.01:
        raise ValueError("expected a unit wxyz quaternion")
    w, x, y, z = pose[3:] / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + 2 * (w * cross + cross @ cross)
    return pose[:3] * 1000, rotation


def tcp_xyz(ee_pose):
    """Grasp center in table coordinates (mm), 145 mm along link6 local X."""
    p, r = _link6(ee_pose)
    return tuple(map(float, p + 145 * r[:, 0] - [0, 0, TABLE_Z_MM]))


def _wrist(ee_pose):
    p, r = _link6(ee_pose)
    return p + r @ _WRIST_POSITION, r @ _WRIST_ROTATION


def wrist_calibration(ee_pose):
    """Public intrinsics and world pose of the D435 at this observation."""
    p, r = _wrist(ee_pose)
    transform = np.eye(4)
    transform[:3, :3] = r
    transform[:3, 3] = p
    f = WRIST_FOCAL_PX
    return {
        "resolution": [WIDTH, HEIGHT],
        "K": [[f, 0, CX], [0, f, CY], [0, 0, 1]],
        "T_world_from_opencv_mm": transform.tolist(),
        "table_z_world_mm": TABLE_Z_MM,
    }


def wrist_pixel_to_xy(ee_pose, u, v, z_mm=0):
    """Backproject a wrist pixel to an assumed horizontal plane above the table."""
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT and isfinite(z_mm)):
        raise ValueError("expected native image coordinates and finite height")
    p, r = _wrist(ee_pose)
    ray = r @ [(u - CX) / WRIST_FOCAL_PX, (v - CY) / WRIST_FOCAL_PX, 1]
    if abs(ray[2]) < 1e-9:
        raise ValueError("ray is parallel to the plane")
    depth = (TABLE_Z_MM + z_mm - p[2]) / ray[2]
    if depth <= 0:
        raise ValueError("plane does not intersect the forward ray")
    return tuple(map(float, (p + depth * ray)[:2]))


def xy_to_wrist_pixel(ee_pose, x_mm, y_mm, z_mm=0):
    """Project a table-frame point to the matching wrist frame, without clipping."""
    if not all(map(isfinite, (x_mm, y_mm, z_mm))):
        raise ValueError("expected finite coordinates")
    p, r = _wrist(ee_pose)
    x, y, depth = r.T @ ([x_mm, y_mm, z_mm + TABLE_Z_MM] - p)
    if depth <= 0:
        raise ValueError("point is behind the camera")
    return float(CX + WRIST_FOCAL_PX * x / depth), float(
        CY + WRIST_FOCAL_PX * y / depth
    )
