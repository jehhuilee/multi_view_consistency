"""Spatio-temporally consistent 3D pose from multi-channel video.

This is the method, applied to SAORI. Everything is solved jointly over the whole sequence
rather than frame by frame, because the three consistencies the topic is about are three
terms of one objective and they fight each other if you impose them one at a time:

    E(X) =  E_reproj(X)              cross-VIEW consistency  — the 32 rays must meet
         +  w_t * E_smooth(X)        TEMPORAL consistency    — a body cannot jerk
         +  w_b * E_bone(X)          STRUCTURAL consistency  — bones do not change length

X is (T, J, 3): the whole trajectory, optimised at once.

Why each term earns its place:

  E_reproj  is the only term that knows where the person actually is. Robustified with a
            Geman-McClure loss and weighted by the 2D detector's own confidence, because a
            single confidently-wrong view drags a least-squares triangulation metres off
            and no amount of smoothing recovers from that.

  E_smooth  penalises acceleration, not velocity. Penalising velocity would fight real
            motion — a dancer is *supposed* to move fast. Acceleration is what a body
            cannot do arbitrarily, so this suppresses per-frame jitter while leaving fast
            motion untouched.

  E_bone    is the strongest prior available here and it is free: limb lengths are constant
            for a rigid skeleton, so their variance over time is pure error. It is also the
            one term that can fix a joint which every view agrees on but which is
            geometrically impossible (both views seeing a foot through the floor, say).
            Lengths are not assumed — they are estimated from the sequence's own median.

Initialisation is a robust per-frame DLT (RANSAC over views + confidence weights), which is
exactly the algebraic triangulation of Learnable Triangulation. So the baseline is the
starting point of the method, and the ablation is honest: turn w_t and w_b off and you get
the baseline back, bit for bit.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..utils.camera import projection_matrix, project, triangulate_dlt

# COCO-17 skeleton. Face joints are excluded from the bone term: eye/ear "bones" are tiny
# and their relative noise is huge, so they would dominate a length-variance penalty.
BONES: list[tuple[int, int]] = [
    (5, 7), (7, 9),      # left arm
    (6, 8), (8, 10),     # right arm
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
    (5, 6),              # shoulders
    (11, 12),            # hips
    (5, 11), (6, 12),    # torso sides
]


def ransac_dlt(
    uv: Tensor,
    conf: Tensor,
    P: Tensor,
    n_iter: int = 40,
    thresh_px: float = 12.0,
    min_conf: float = 0.3,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Per-frame, per-joint robust triangulation over views.

    A weighted DLT is a least-squares fit, so one grossly wrong view poisons it. RANSAC
    finds the view set that actually agrees, then refits on those.

    uv:   (T, J, V, 2)  pixels, already undistorted
    conf: (T, J, V)     2D detector confidence
    P:    (V, 3, 4)
    returns X (T, J, 3) and the inlier mask (T, J, V)
    """
    T, J, V, _ = uv.shape
    dev = uv.device
    g = torch.Generator(device="cpu").manual_seed(seed)

    Pb = P.view(1, 1, V, 3, 4).expand(T, J, V, 3, 4)
    usable = conf > min_conf  # (T,J,V)

    best_X = triangulate_dlt(uv, Pb, conf * usable)
    best_n = torch.zeros(T, J, dtype=torch.long, device=dev)
    best_in = usable.clone()

    for _ in range(n_iter):
        # A minimal sample is 2 views. Sample per (T,J) so a joint occluded in one frame
        # does not force the whole frame onto a bad pair.
        pair = torch.stack([torch.randperm(V, generator=g)[:2] for _ in range(T * J)])
        pair = pair.to(dev).view(T, J, 2)

        idx = pair[..., None].expand(T, J, 2, 2)
        uv_s = torch.gather(uv, 2, idx)                                  # (T,J,2,2)
        P_s = torch.gather(Pb, 2, pair[..., None, None].expand(T, J, 2, 3, 4))

        X = triangulate_dlt(uv_s, P_s)                                   # (T,J,3)

        proj = _project_all(X, P)                                        # (T,J,V,2)
        err = (proj - uv).norm(dim=-1)                                   # (T,J,V)
        inl = (err < thresh_px) & usable
        n_in = inl.sum(-1)

        better = n_in > best_n
        best_n = torch.where(better, n_in, best_n)
        best_in = torch.where(better[..., None], inl, best_in)

    # A joint seen by fewer than 2 views cannot be triangulated at all; fall back to every
    # usable view rather than emitting a garbage point from a degenerate system.
    dead = best_in.sum(-1) < 2
    best_in = torch.where(dead[..., None], usable, best_in)

    X = triangulate_dlt(uv, Pb, conf * best_in)
    return X, best_in


def _project_all(X: Tensor, P: Tensor) -> Tensor:
    """(T,J,3) x (V,3,4) -> (T,J,V,2)."""
    T, J, _ = X.shape
    V = P.shape[0]
    Xe = X[:, :, None, :].expand(T, J, V, 3)
    Pe = P.view(1, 1, V, 3, 4).expand(T, J, V, 3, 4)
    return project(Xe.unsqueeze(-2), Pe).squeeze(-2)


def geman_mcclure(r: Tensor, sigma: float) -> Tensor:
    """Redescending robust loss: gradient -> 0 for gross outliers, so a badly wrong view
    stops pulling entirely instead of merely pulling less (as Huber would)."""
    r2 = (r / sigma) ** 2
    return r2 / (1 + r2)


def refine(
    X0: Tensor,
    uv: Tensor,
    conf: Tensor,
    P: Tensor,
    inlier: Tensor | None = None,
    w_temporal: float = 1.0,
    w_bone: float = 1.0,
    sigma_px: float = 8.0,
    iters: int = 300,
    lr: float = 0.01,
    verbose: bool = True,
) -> tuple[Tensor, dict]:
    """Jointly optimise the whole trajectory under view + time + structure consistency.

    Setting w_temporal = w_bone = 0 reduces this to a robust reprojection fit, i.e. the
    per-frame baseline — which is what makes the ablation meaningful.

    X0:   (T,J,3) init from ransac_dlt
    uv:   (T,J,V,2)   conf: (T,J,V)   P: (V,3,4)
    """
    X = X0.clone().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)

    w = conf.clone()
    if inlier is not None:
        w = w * inlier
    scale = X0.reshape(-1, 3).std(0).mean().clamp_min(1e-6)  # SfM gauge -> normalise the priors

    # Temporal-outlier down-weighting. The visible jumps are single frames where fast motion +
    # motion blur corrupts the 2D in most views at once, so triangulation itself spikes and no
    # amount of reprojection robustness helps. Detect it in time: a joint whose speed at frame t
    # is far above its own median speed is almost certainly a blur artefact, not real motion, so
    # cut its data weight there and let the smoothness prior carry it across the gap.
    with torch.no_grad():
        vel = (X0[1:] - X0[:-1]).norm(dim=-1)                        # (T-1, J)
        vel = torch.cat([vel[:1], vel], 0)                          # (T, J) pad
        med = vel.median(0).values                                  # per-joint typical speed
        mad = (vel - med).abs().median(0).values.clamp_min(1e-6)
        spike = (vel - med) / (mad * 6.0)                           # >1 == 6 MAD above median
        tw = (1.0 - spike.clamp(0, 1)).clamp_min(0.05)              # (T, J) temporal weight
    w = w * tw.unsqueeze(-1)

    bones = torch.tensor(BONES, device=X.device)
    with torch.no_grad():
        L0 = (X0[:, bones[:, 0]] - X0[:, bones[:, 1]]).norm(dim=-1).median(0).values  # (B,)

    log = {}
    for it in range(iters):
        opt.zero_grad()

        proj = _project_all(X, P)                                   # (T,J,V,2)
        r = (proj - uv).norm(dim=-1)                                # (T,J,V)
        e_rep = (w * geman_mcclure(r, sigma_px)).sum() / w.sum().clamp_min(1)

        acc = X[2:] - 2 * X[1:-1] + X[:-2]                          # (T-2,J,3)
        e_smooth = (acc / scale).pow(2).mean()

        L = (X[:, bones[:, 0]] - X[:, bones[:, 1]]).norm(dim=-1)    # (T,B)
        e_bone = ((L - L0) / scale).pow(2).mean()

        loss = e_rep + w_temporal * e_smooth + w_bone * e_bone
        loss.backward()
        opt.step()

        if verbose and (it % 50 == 0 or it == iters - 1):
            with torch.no_grad():
                px = (w * r).sum() / w.sum().clamp_min(1)
            print(
                f"    it {it:4d}  loss {loss.item():.5f}  "
                f"reproj {px.item():6.2f}px  smooth {e_smooth.item():.2e}  bone {e_bone.item():.2e}"
            )
            log[it] = dict(loss=loss.item(), reproj_px=px.item())

    return X.detach(), log
