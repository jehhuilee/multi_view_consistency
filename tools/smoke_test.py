#!/usr/bin/env python
"""End-to-end sanity check: real data -> model -> loss -> backward -> metrics.

Run this before any long training job.  python tools/smoke_test.py
"""

import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.data.h36m_mv import H36MMultiView
from fvt.losses import FVTCriterion
from fvt.models.fvt import FVT
from fvt.utils.body_model import BodyModel
from fvt.utils.geometry import (
    axis_angle_to_matrix,
    geodesic_error,
    matrix_to_axis_angle,
    matrix_to_rot6d,
    rot6d_to_matrix,
)
from fvt.utils.metrics import cross_view_disagreement, g_mpjpe, mpjpe, pa_mpjpe

ROOT = "/home/imlab/gvhmr/inputs/H36M/hmr4d_support"
BM_PATH = "/home/imlab/gvhmr/inputs/checkpoints/body_models"
dev = torch.device("cuda")
ok = lambda name: print(f"  \033[32mPASS\033[0m {name}")


def check_geometry():
    print("\n[1] geometry round-trips")
    # axis-angle is only unique for |theta| < pi, so compare raw values there...
    aa = torch.nn.functional.normalize(torch.randn(2000, 3), dim=-1) * torch.rand(2000, 1) * 3.0
    err = (matrix_to_axis_angle(axis_angle_to_matrix(aa)) - aa).abs().max()
    assert err < 1e-4, f"axis_angle round-trip error {err}"
    ok(f"axis_angle <-> matrix, |theta| < pi  (max err {err:.2e})")

    # ...and compare rotations for arbitrary theta, where the round-trip returns an
    # equivalent-but-different axis-angle (theta wrapped into [0, pi])
    aa_big = torch.randn(2000, 3) * 3.0
    R = axis_angle_to_matrix(aa_big)
    ang = geodesic_error(axis_angle_to_matrix(matrix_to_axis_angle(R)), R).max()
    assert ang < 1e-3, f"rotation not preserved through round-trip: {ang} rad"
    ok(f"rotation preserved for any theta  (max geodesic err {ang:.2e} rad)")

    I = R @ R.transpose(-1, -2) - torch.eye(3)
    assert I.abs().max() < 1e-5, "rotation matrices are not orthonormal"
    ok("axis_angle_to_matrix gives orthonormal R")

    R6 = rot6d_to_matrix(torch.randn(2000, 6))
    det = torch.linalg.det(R6)
    assert (det - 1).abs().max() < 1e-4, f"rot6d det != 1 (max dev {(det - 1).abs().max()})"
    ok(f"rot6d -> valid SO(3)  (det = 1 +- {(det - 1).abs().max():.2e})")

    # the 6D encode/decode pair must be mutually consistent, or the pose loss is
    # comparing predictions against a differently-encoded ground truth
    err6 = geodesic_error(rot6d_to_matrix(matrix_to_rot6d(R)), R).max()
    assert err6 < 1e-4, f"rot6d round-trip broken: {err6} rad"
    ok(f"matrix <-> rot6d conventions agree  (max err {err6:.2e} rad)")


def check_projection(batch):
    """The single most important correctness check: if cam_K/cam_Rt are right, the
    GT world joints must land on the person in every view — i.e. inside the bbox."""
    print("\n[2] camera calibration vs. GT (do world joints reproject into the bbox?)")
    from fvt.utils.camera import project_world

    bm = BodyModel(BM_PATH)
    j = bm(batch["global_orient"], batch["body_pose"], batch["betas"], batch["transl"])  # (B,W,22,3)

    for v in range(batch["cam_K"].shape[1]):
        K, Rt = batch["cam_K"][:, v], batch["cam_Rt"][:, v]                # (B,3,3) (B,4,4)
        uv = project_world(j, K[:, None], Rt[:, None])                     # (B,W,22,2)
        bb = batch["bbx_xys"][:, v]                                        # (B,W,3)

        centre_err = (uv.mean(-2) - bb[..., :2]).norm(dim=-1)              # joint centroid vs bbox centre
        half = bb[..., 2:3] / 2
        inside = ((uv - bb[..., None, :2]).abs() <= half[..., None, :] * 1.2).all(-1).float().mean()

        print(f"   view {v}: centroid-to-bbox-centre {centre_err.mean():6.1f} px | "
              f"joints inside bbox {inside * 100:5.1f}%")
        assert inside > 0.8, f"view {v}: only {inside:.1%} of joints project inside the bbox — calibration is off"
    ok("GT reprojects into all 4 views (calibration + world GT are consistent)")


def check_camera(batch):
    """Round-trip the camera module against the real H36M rig.

    Project GT world joints into all 4 views, then triangulate them back. If K/Rt and
    the projection/DLT conventions all agree, the recovered 3D must be the original
    3D. Any convention mismatch (row/column major, cam-to-world vs world-to-cam)
    shows up here as metres of error, so this pins the geometry down end to end.
    """
    print("\n[2b] camera module: project -> triangulate -> recover?")
    from fvt.utils.camera import (
        projection_matrix,
        project_world,
        symmetric_epipolar_distance,
        fundamental_matrix,
        triangulate_dlt,
        reprojection_error,
    )

    bm = BodyModel(BM_PATH)
    X = bm(batch["global_orient"], batch["body_pose"], batch["betas"], batch["transl"])  # (B,W,22,3)
    K, Rt = batch["cam_K"], batch["cam_Rt"]                       # (B,V,3,3) (B,V,4,4)
    B, V = K.shape[:2]

    # world -> pixels, in every view
    uv = project_world(X[:, None], K[:, :, None], Rt[:, :, None])  # (B,V,W,22,2)

    # pixels -> world, from all 4 views at once
    P = projection_matrix(K, Rt)                                   # (B,V,3,4)
    uv_t = uv.permute(0, 2, 3, 1, 4)                               # (B,W,22,V,2)
    P_t = P[:, None, None].expand(B, uv_t.shape[1], 22, V, 3, 4)
    X_hat = triangulate_dlt(uv_t, P_t)                             # (B,W,22,3)

    err = (X_hat - X).norm(dim=-1)
    print(f"   triangulation recovers GT to {err.mean() * 1000:.4f} mm (max {err.max() * 1000:.4f} mm)")
    assert err.max() < 1e-3, f"triangulation is off by {err.max() * 1000:.1f} mm — a convention is wrong"
    ok("project -> triangulate is an identity on the real rig")

    rp = reprojection_error(X_hat, uv_t, P_t, reduce="none")
    print(f"   reprojection error of the triangulated point: {rp.mean():.5f} px")
    assert rp.mean() < 1e-2

    # epipolar: a point and its true correspondence must lie on each other's epipolar line
    F = fundamental_matrix(K[:, 0], Rt[:, 0], K[:, 1], Rt[:, 1])   # (B,3,3) view0 -> view1
    # F stays (B,3,3) against points (B,N,2): batch dims must align exactly. Adding a
    # singleton axis here broadcasts B against B and silently mixes samples.
    d = symmetric_epipolar_distance(uv[:, 0].flatten(1, 2), uv[:, 1].flatten(1, 2), F)
    print(f"   symmetric epipolar distance, true correspondences: {d.mean():.5f} px")
    assert d.mean() < 1e-1, f"epipolar geometry is inconsistent ({d.mean():.2f} px)"

    # and a *wrong* correspondence must be penalised, or the measure is vacuous
    shuffled = uv[:, 1].flatten(1, 2).roll(7, dims=1)
    d_bad = symmetric_epipolar_distance(uv[:, 0].flatten(1, 2), shuffled, F)
    print(f"   ...and for shuffled (wrong) correspondences:      {d_bad.mean():.1f} px")
    assert d_bad.mean() > 10 * d.mean() + 1, "epipolar distance does not discriminate"
    ok("epipolar geometry: ~0 px for true matches, large for wrong ones")


def main():
    print("=" * 72)
    print("FVT smoke test")
    print("=" * 72)
    check_geometry()

    print("\n[3] dataset")
    t = time.time()
    ds = H36MMultiView(ROOT, "train", window=16, stride=8)
    ts = H36MMultiView(ROOT, "test", window=16, stride=16)
    print(f"   loaded in {time.time() - t:.0f}s | train {len(ds)} windows | test {len(ts)} windows")
    assert len(ds) > 0 and len(ts) > 0

    b = next(iter(DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)))
    for k, v in b.items():
        if torch.is_tensor(v):
            print(f"   {k:15s} {tuple(v.shape)}")
    assert b["features"].shape[1] == 4, "expected 4 views"
    ok("batch shapes")

    check_projection(b)
    check_camera(b)

    print("\n[4] model forward / backward")
    t_mean, t_std = ds.transl_stats()
    print(f"   transl mean {t_mean.numpy().round(2)} std {t_std.numpy().round(2)}")

    model = FVT(d_model=256, view_depth=2, fuse_depth=2, transl_mean=t_mean, transl_std=t_std).to(dev)
    bm = BodyModel(BM_PATH).to(dev)
    crit = FVTCriterion(bm).to(dev)
    print(f"   params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    out = model(b)
    print(f"   fused.transl   {tuple(out['fused']['transl'].shape)}")
    print(f"   per_view.transl{tuple(out['per_view']['transl'].shape)}")
    print(f"   view_weights   {tuple(out['view_weights'].shape)}  (softmax over views)")
    assert out["per_view"]["transl"].shape[1] == 4

    loss, logs = crit(out, b)
    print(f"   loss {loss.item():.4f}")
    for k, v in logs.items():
        print(f"     {k:20s} {v.item():.4f}")
    assert torch.isfinite(loss), "loss is not finite"

    loss.backward()
    gnorm = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).norm()
    n_nograd = [n for n, p in model.named_parameters() if p.grad is None]
    print(f"   grad norm {gnorm:.3f} | params without grad: {n_nograd or 'none'}")
    assert torch.isfinite(gnorm) and gnorm > 0
    ok("forward + backward, finite gradients everywhere")

    print("\n[4b] view privacy — is the per-view prediction actually from ONE view?")
    # Perturb view 1's features. View 0's per-view prediction must not move a micron:
    # if it does, the per-view head is reading a cross-view-mixed representation, the
    # V predictions agree for free, and the consistency loss is measuring nothing.
    # The fused prediction, by contrast, MUST move — that is what fusion means.
    model.eval()
    with torch.no_grad():
        o1 = model(b)
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        b2["features"][:, 1] += torch.randn_like(b2["features"][:, 1]) * 5.0
        o2 = model(b2)

    d_v0 = (o2["per_view"]["transl"][:, 0] - o1["per_view"]["transl"][:, 0]).abs().max()
    d_v1 = (o2["per_view"]["transl"][:, 1] - o1["per_view"]["transl"][:, 1]).abs().max()
    d_fused = (o2["fused"]["transl"] - o1["fused"]["transl"]).abs().max()
    print(f"   perturb view 1 -> view 0's own prediction moves {d_v0:.2e} m  (must be ~0)")
    print(f"                  -> view 1's own prediction moves {d_v1:.2e} m  (must be > 0)")
    print(f"                  -> the fused  prediction moves   {d_fused:.2e} m  (must be > 0)")
    assert d_v0 < 1e-6, f"view 0 saw view 1! per-view head is not view-private ({d_v0:.2e})"
    assert d_v1 > 1e-4, "view 1 ignored its own features — the head is dead"
    assert d_fused > 1e-4, "fusion ignored view 1 — cross-view attention is not connected"
    ok("per-view heads are view-private; fusion genuinely mixes views")
    model.train()

    print("\n[5] metrics")
    gt = crit.joints({k: b[k] for k in ("global_orient", "body_pose", "betas", "transl")})
    B, W, J, _ = gt.shape
    g = gt.reshape(B * W, J, 3)

    # a perfect prediction must score ~0 on every metric
    assert mpjpe(g, g) < 1e-3 and pa_mpjpe(g, g) < 1e-2 and g_mpjpe(g, g) < 1e-3
    ok("MPJPE / PA-MPJPE / G-MPJPE are 0 for a perfect prediction")

    # a 10 cm rigid shift: MPJPE (root-relative) and PA-MPJPE ignore it, G-MPJPE sees it
    shift = g + torch.tensor([0.1, 0, 0], device=dev)
    print(f"   +10cm rigid shift -> MPJPE {mpjpe(shift, g):.2f}  PA {pa_mpjpe(shift, g):.2f}  "
          f"G-MPJPE {g_mpjpe(shift, g):.1f} mm")
    assert mpjpe(shift, g) < 1e-3, "root-relative MPJPE should be blind to a rigid shift"
    assert abs(g_mpjpe(shift, g) - 100) < 1e-1, "G-MPJPE should report exactly 100 mm"
    ok("metrics behave correctly under a known perturbation")

    pv = crit.joints(out["per_view"]).permute(1, 0, 2, 3, 4).reshape(4, -1, J, 3)
    print(f"   cross-view disagreement (untrained) {cross_view_disagreement(pv):.1f} mm")
    ok("cross-view disagreement computes")

    print("\n" + "=" * 72)
    print("all checks passed — ready to train")
    print("=" * 72)


if __name__ == "__main__":
    main()
