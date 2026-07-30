"""Rotation representations and camera projection.

Rotation conversions delegate to pytorch3d, which handles the degenerate cases
(theta near 0 and near pi) that a naive Rodrigues inverse gets wrong. The model's
6D head can emit a near-pi rotation at any point during training, so this matters.
"""

import math

import torch
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

# consistent aliases (pytorch3d's 6D convention is first-two-rows; use it on both sides)
rot6d_to_matrix = rotation_6d_to_matrix
matrix_to_rot6d = matrix_to_rotation_6d

__all__ = [
    "axis_angle_to_matrix", "matrix_to_axis_angle",
    "rot6d_to_matrix", "matrix_to_rot6d",
    "axis_angle_to_rot6d", "rot6d_to_axis_angle",
    "geodesic_error",
]


def axis_angle_to_rot6d(aa):
    """(..., 3) -> (..., 6)"""
    return matrix_to_rot6d(axis_angle_to_matrix(aa))


def rot6d_to_axis_angle(x):
    """(..., 6) -> (..., 3)"""
    return matrix_to_axis_angle(rot6d_to_matrix(x))


def geodesic_error(R_pred, R_gt):
    """Angle (radians) of the residual rotation. (..., 3, 3) -> (...,)

    Uses theta = 2 asin(||R_pred - R_gt||_F / (2 sqrt 2)) rather than the usual
    acos((tr - 1) / 2). The acos form is ill-conditioned exactly where we care most
    — a correct prediction — because its derivative blows up as the residual goes to
    zero; pytorch3d's so3_relative_angle guards that with a clamp, which leaves a
    ~7e-3 rad floor and reports a nonzero angle for two *identical* rotations. The
    chordal form is exact at zero and needs no epsilon.
    """
    chordal = (R_pred - R_gt).flatten(-2).norm(dim=-1)          # 2 sqrt(2) sin(theta/2)
    return 2 * torch.asin((chordal / (2 * math.sqrt(2))).clamp(max=1.0))


# Camera projection lives in fvt/utils/camera.py, which is the single source of
# truth for anything involving K/Rt (projection, triangulation, epipolar geometry).
# Keeping a second projection here is how the two silently drift apart.
