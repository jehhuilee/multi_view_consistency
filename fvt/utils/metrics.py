"""Pose metrics. All inputs (N, J, 3) in metres; all outputs in millimetres."""

import torch

from .body_model import root_relative


def mpjpe(pred, gt):
    """Root-relative MPJPE (mm). The standard H36M Protocol-1 number."""
    return (root_relative(pred) - root_relative(gt)).norm(dim=-1).mean() * 1000


def pa_mpjpe(pred, gt):
    """Procrustes-aligned MPJPE (mm). Protocol-2: similarity transform per frame."""
    return (procrustes_align(root_relative(pred), root_relative(gt)) - root_relative(gt)).norm(dim=-1).mean() * 1000


def g_mpjpe(pred, gt):
    """Global (world) MPJPE (mm) — keeps absolute translation. Multi-view methods
    are expected to win here; monocular ones cannot recover absolute scale/position."""
    return (pred - gt).norm(dim=-1).mean() * 1000


def procrustes_align(S, T):
    """Similarity transform (scale + rotation + translation) aligning S to T.

    S, T: (N, J, 3). Returns S transformed, same shape. Umeyama / Kabsch.
    """
    mu_s, mu_t = S.mean(1, keepdim=True), T.mean(1, keepdim=True)
    S0, T0 = S - mu_s, T - mu_t

    # cross-covariance, then rotation via SVD
    H = S0.transpose(1, 2) @ T0                       # (N, 3, 3)
    U, D, Vt = torch.linalg.svd(H.float())
    V = Vt.transpose(1, 2)

    # reflection fix: force det(R) = +1
    sign = torch.sign(torch.linalg.det(V @ U.transpose(1, 2)))
    E = torch.eye(3, device=S.device).expand(S.shape[0], 3, 3).clone()
    E[:, 2, 2] = sign
    R = V @ E @ U.transpose(1, 2)                     # (N, 3, 3)

    # scale = tr(D E) / var(S0)
    var_s = (S0**2).sum(dim=(1, 2))
    scale = (D * E.diagonal(dim1=1, dim2=2)).sum(1) / var_s.clamp(min=1e-8)

    return scale[:, None, None] * (S0 @ R.transpose(1, 2)) + mu_t


def accel_error(pred, gt, fps=50.0):
    """Acceleration error (mm/s^2) over a *time-ordered* sequence (T, J, 3).

    Reported by video methods as a jitter proxy: low MPJPE with high accel error
    means the pose is right on average but flickers frame to frame.
    """
    dt = 1.0 / fps
    a_p = (pred[:-2] - 2 * pred[1:-1] + pred[2:]) / (dt**2)
    a_g = (gt[:-2] - 2 * gt[1:-1] + gt[2:]) / (dt**2)
    return (a_p - a_g).norm(dim=-1).mean() * 1000


def cross_view_disagreement(per_view_joints):
    """Mean pairwise disagreement between per-view world-space predictions (mm).

    per_view_joints: (V, N, J, 3). This is the metric the research question is
    actually about — it needs no ground truth, so it can also be measured on
    unlabelled multi-view video.
    """
    V = per_view_joints.shape[0]
    if V < 2:
        return torch.zeros((), device=per_view_joints.device)
    d, n = 0.0, 0
    for i in range(V):
        for j in range(i + 1, V):
            d = d + (per_view_joints[i] - per_view_joints[j]).norm(dim=-1).mean()
            n += 1
    return d / n * 1000
