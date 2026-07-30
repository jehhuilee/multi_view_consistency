"""Multi-view camera geometry.

Convention (matches H36M `cam_Rt` / `cam_K` in hmr4d_support):
    cam_Rt : (4, 4) world-to-camera.  X_cam = Rt[:3, :3] @ X_world + Rt[:3, 3]
    cam_K  : (3, 3) pinhole intrinsics in full-image pixels.
    P = K @ Rt[:3, :]  -> (3, 4) projection matrix, x_hom = P @ [X_world; 1]

Every function is batched and differentiable so it can sit inside a training graph.
Shapes use V for views, T for time, J for joints.
"""

from __future__ import annotations

import torch
from torch import Tensor


def projection_matrix(K: Tensor, Rt: Tensor) -> Tensor:
    """(..., 3, 3), (..., 4, 4) -> (..., 3, 4)."""
    return K @ Rt[..., :3, :]


def project(X_world: Tensor, P: Tensor, eps: float = 1e-6) -> Tensor:
    """Project world points to pixels.

    X_world: (..., N, 3)   P: (..., 3, 4)   ->   (..., N, 2)
    """
    X_h = torch.cat([X_world, torch.ones_like(X_world[..., :1])], dim=-1)  # (..., N, 4)
    x_h = X_h @ P.transpose(-1, -2)  # (..., N, 3)
    z = x_h[..., 2:3]
    # Points behind the camera give a negative z; clamping the magnitude keeps the
    # gradient finite without silently flipping them in front of the camera.
    z = torch.where(z.abs() < eps, torch.full_like(z, eps).copysign(z), z)
    return x_h[..., :2] / z


def world_to_cam(X_world: Tensor, Rt: Tensor) -> Tensor:
    """(..., N, 3) world -> camera coords.  Rt: (..., 4, 4) world-to-cam."""
    R, t = Rt[..., :3, :3], Rt[..., :3, 3]
    return X_world @ R.transpose(-1, -2) + t[..., None, :]


def project_world(X_world: Tensor, K: Tensor, Rt: Tensor) -> Tensor:
    """(..., N, 3) world -> (..., N, 2) pixels.  Convenience over K/Rt directly."""
    return project(X_world, projection_matrix(K, Rt))


def triangulate_dlt(
    points_2d: Tensor,
    P: Tensor,
    weights: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Weighted linear-least-squares (DLT) triangulation, differentiable.

    Solves for the X minimising sum_v w_v * || [x_v]_x (P_v X) ||, i.e. the
    homogeneous system A X = 0 built from the two independent rows per view:
        (x * P[2] - P[0]) . X = 0
        (y * P[2] - P[1]) . X = 0
    each scaled by its view weight.  This is exactly the algebraic triangulation
    of Iskakov et al. (ICCV'19); with `weights` predicted by a network it becomes
    their learnable variant.

    points_2d: (..., V, 2)   pixel coords
    P:         (..., V, 3, 4)
    weights:   (..., V) non-negative per-view confidence, or None for uniform
    returns:   (..., 3)
    """
    V = points_2d.shape[-2]
    if V < 2:
        raise ValueError(f"triangulation needs >= 2 views, got {V}")

    x = points_2d[..., 0:1]  # (..., V, 1)
    y = points_2d[..., 1:2]
    # (..., V, 4) each
    row_x = x * P[..., 2, :] - P[..., 0, :]
    row_y = y * P[..., 2, :] - P[..., 1, :]

    if weights is not None:
        w = weights.clamp_min(0).unsqueeze(-1)  # (..., V, 1)
        row_x = row_x * w
        row_y = row_y * w

    A = torch.cat([row_x, row_y], dim=-2)  # (..., 2V, 4)

    # Null-space of A via SVD.  Smallest right-singular vector.
    # `torch.linalg.svd` backward is unstable when singular values collide, which
    # happens for degenerate (near-collinear) camera configurations; the eigh route
    # on the 4x4 normal matrix is better conditioned and much cheaper here.
    AtA = A.transpose(-1, -2) @ A  # (..., 4, 4) symmetric PSD
    eigvals, eigvecs = torch.linalg.eigh(AtA)
    X_h = eigvecs[..., 0]  # eigenvector of the smallest eigenvalue -> (..., 4)

    w_h = X_h[..., 3:4]
    w_h = torch.where(w_h.abs() < eps, torch.full_like(w_h, eps).copysign(w_h), w_h)
    return X_h[..., :3] / w_h


def reprojection_error(
    X_world: Tensor, points_2d: Tensor, P: Tensor, reduce: str = "mean"
) -> Tensor:
    """Per-view L2 pixel error of a 3D point against its 2D observations.

    X_world: (..., 3)   points_2d: (..., V, 2)   P: (..., V, 3, 4)
    returns: (..., V) if reduce='none', else (...)
    """
    # Insert a view axis and a singleton point axis so the point broadcasts against
    # the V projection matrices: (..., 1, 1, 3) x (..., V, 3, 4) -> (..., V, 1, 2).
    proj = project(X_world[..., None, None, :], P).squeeze(-2)  # (..., V, 2)
    err = (proj - points_2d).norm(dim=-1)  # (..., V)
    if reduce == "none":
        return err
    if reduce == "mean":
        return err.mean(dim=-1)
    if reduce == "sum":
        return err.sum(dim=-1)
    raise ValueError(reduce)


def relative_pose(Rt_i: Tensor, Rt_j: Tensor) -> Tensor:
    """Transform from camera i to camera j.  (..., 4, 4) x (..., 4, 4) -> (..., 4, 4)."""
    return Rt_j @ torch.linalg.inv(Rt_i)


def fundamental_matrix(K_i: Tensor, Rt_i: Tensor, K_j: Tensor, Rt_j: Tensor) -> Tensor:
    """Fundamental matrix F mapping a point in view i to its epipolar line in view j.

    l_j = F @ x_i   (x_i homogeneous pixel coords in view i)
    Satisfies x_j^T F x_i = 0.
    """
    Rt_ij = relative_pose(Rt_i, Rt_j)
    R, t = Rt_ij[..., :3, :3], Rt_ij[..., :3, 3]
    t_x = skew(t)
    E = t_x @ R  # essential matrix
    K_j_invT = torch.linalg.inv(K_j).transpose(-1, -2)
    return K_j_invT @ E @ torch.linalg.inv(K_i)


def skew(v: Tensor) -> Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix."""
    zero = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([zero, -v[..., 2], v[..., 1]], dim=-1),
            torch.stack([v[..., 2], zero, -v[..., 0]], dim=-1),
            torch.stack([-v[..., 1], v[..., 0], zero], dim=-1),
        ],
        dim=-2,
    )


def epipolar_line(points_2d: Tensor, F: Tensor) -> Tensor:
    """Epipolar lines (a, b, c) in the target view for points in the source view.

    points_2d: (..., N, 2) in source view.  F: (..., 3, 3).  -> (..., N, 3)
    Lines are normalised so that a^2 + b^2 = 1, i.e. |a*x + b*y + c| is the
    point-to-line distance in pixels.
    """
    x_h = torch.cat([points_2d, torch.ones_like(points_2d[..., :1])], dim=-1)
    lines = x_h @ F.transpose(-1, -2)  # (..., N, 3)
    nrm = lines[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return lines / nrm


def symmetric_epipolar_distance(pts_i: Tensor, pts_j: Tensor, F: Tensor) -> Tensor:
    """Symmetric point-to-epipolar-line distance, in pixels.

    A geometry-only measure of cross-view consistency between two 2D detections:
    it is zero iff the two rays intersect.  Usable directly as a view-consistency
    loss without ever forming the 3D point.

    pts_i, pts_j: (..., N, 2)   F: (..., 3, 3) mapping i -> j
    returns: (..., N)
    """
    l_j = epipolar_line(pts_i, F)  # lines in view j
    l_i = epipolar_line(pts_j, F.transpose(-1, -2))  # lines in view i
    xj = torch.cat([pts_j, torch.ones_like(pts_j[..., :1])], dim=-1)
    xi = torch.cat([pts_i, torch.ones_like(pts_i[..., :1])], dim=-1)
    d_j = (xj * l_j).sum(-1).abs()
    d_i = (xi * l_i).sum(-1).abs()
    return 0.5 * (d_i + d_j)


def camera_center(Rt: Tensor) -> Tensor:
    """Camera centre in world coords.  (..., 4, 4) -> (..., 3)."""
    R, t = Rt[..., :3, :3], Rt[..., :3, 3]
    return -(R.transpose(-1, -2) @ t.unsqueeze(-1)).squeeze(-1)
