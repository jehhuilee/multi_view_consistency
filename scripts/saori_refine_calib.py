"""Refine the SAORI calibration by bundle-adjusting on the dancer.

The COLMAP calibration is directionally right but only ~1.3 degrees accurate on camera
rotation (verified in saori_diagnose.py), because every SfM feature sits on the textureless
curtain and floor, at nearly constant depth — so the cameras are weakly constrained. At
focal length 1811px, 1.3 deg reprojects to ~41px, which is exactly the green-vs-red gap
seen in the overlays.

The dancer is the fix. She sweeps the whole capture volume across a range of depths, and we
have her 2D in all 32 views for ~1621 synchronised frames. Bundle-adjusting the cameras so
that every view's rays meet on one moving 3D skeleton is a far stronger constraint than the
static curtain, and it needs no 3D ground truth — the objective is pure multi-view
reprojection consistency, which is what "cross-view consistency" means operationally.

What is optimised, and what is held:
    extrinsics (R, t) per camera   — REFINED. This is where the 1.3 deg error lives.
    focal length (shared)          — REFINED, one scalar for the whole same-model rig.
    principal point, distortion    — HELD. Poorly observed by a single subject; letting them
                                     float invites overfitting to 2D noise. COLMAP's curtain
                                     estimate of these is actually fine.
    3D joints per frame            — REFINED jointly (structure), initialised by triangulation.
    camera 0                       — its pose is FIXED to remove the gauge freedom (the whole
                                     solution is otherwise free to rotate/translate/scale).

Rotations are optimised in the tangent space (so(3) via matrix_exp of a skew matrix), which
keeps them on SO(3) without re-orthonormalising each step.

Output: outputs/saori/calib_refined.pt  (same schema as calib.pt)

Run:  python scripts/saori_refine_calib.py
      python scripts/saori_refine_calib.py --iters 800 --lr 3e-3
"""

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.utils.camera import projection_matrix, project, triangulate_dlt, camera_center  # noqa: E402
from fvt.utils.geometry import axis_angle_to_matrix  # noqa: E402
from fvt.saori.reconstruct import _project_all, geman_mcclure, ransac_dlt  # noqa: E402
from fvt.saori.data import load_aligned  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")


def skew(w: Tensor) -> Tensor:
    O = torch.zeros_like(w[..., 0])
    return torch.stack([
        torch.stack([O, -w[..., 2], w[..., 1]], -1),
        torch.stack([w[..., 2], O, -w[..., 0]], -1),
        torch.stack([-w[..., 1], w[..., 0], O], -1),
    ], -2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sigma", type=float, default=15.0, help="robust loss scale (px)")
    ap.add_argument("--stride", type=int, default=2, help="subsample frames for speed")
    ap.add_argument("--min_conf", type=float, default=0.5)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_aligned("pose2d.pt", "calib.pt", min_views=3)
    have = d["cams"]
    V = len(have)

    K0 = d["cam_K"].to(dev)
    Rt0 = d["cam_Rt"].to(dev)
    dist = d["dist"].to(dev)

    sl = slice(0, d["uv"].shape[0], args.stride)
    uv_raw = d["uv"][sl].to(dev)
    conf = d["conf"][sl].to(dev)
    uv = undistort_points(uv_raw, K0, dist)
    Tn = uv.shape[0]
    print(f"refining {V} frame-aligned cameras on {Tn} frames (stride {args.stride})")

    # --- initialise 3D by robust triangulation with the current cameras -----------
    P0 = projection_matrix(K0, Rt0)
    X0, _ = ransac_dlt(uv, conf, P0)
    print(f"init reprojection: {reproj(X0, uv, conf, P0):.1f}px median")

    # --- parameters ---------------------------------------------------------------
    R0 = Rt0[:, :3, :3].clone()
    t0 = Rt0[:, :3, 3].clone()
    f0 = K0[:, 0, 0].mean().clone()

    dw = torch.zeros(V, 3, device=dev, requires_grad=True)   # so(3) increment per cam
    dt = torch.zeros(V, 3, device=dev, requires_grad=True)   # translation increment
    dlog_f = torch.zeros((), device=dev, requires_grad=True)  # log focal scale (shared)
    X = X0.clone().requires_grad_(True)

    opt = torch.optim.Adam([
        {"params": [dw, dt], "lr": args.lr},
        {"params": [dlog_f], "lr": args.lr * 0.5},
        {"params": [X], "lr": args.lr * 5},
    ])

    cxcy = K0[:, :2, 2]
    fixed = torch.zeros(V, dtype=torch.bool, device=dev)
    # Gauge: freeze the pose of the BEST-initialised camera, not an arbitrary one. Fixing a
    # miscalibrated camera (COLMAP got a few rig poses wrong) would nail the whole solution to
    # that error — everything else bends to fit a wrong anchor. Pick the camera whose initial
    # reprojection is lowest; its rays already agree with the crowd, so it is the safe anchor.
    with torch.no_grad():
        r0 = (_project_all(X0, P0) - uv).norm(dim=-1)          # (T,J,V)
        wv = conf > args.min_conf
        per_view = torch.stack([r0[:, :, i][wv[:, :, i]].median() if wv[:, :, i].any()
                                else torch.tensor(float("inf"), device=dev) for i in range(V)])
    anchor = int(per_view.argmin())
    fixed[anchor] = True
    print(f"gauge anchor: cam{have[anchor]:03d} (init reproj {per_view[anchor]:.1f}px)")

    def current():
        dR = torch.matrix_exp(skew(dw.masked_fill(fixed[:, None], 0.0)))
        R = dR @ R0
        t = t0 + dt.masked_fill(fixed[:, None], 0.0)
        Rt = torch.eye(4, device=dev).repeat(V, 1, 1)
        Rt[:, :3, :3], Rt[:, :3, 3] = R, t
        f = f0 * torch.exp(dlog_f)
        K = K0.clone()
        K[:, 0, 0], K[:, 1, 1] = f, f
        return projection_matrix(K, Rt), K, Rt, f

    w = conf.clamp_min(0) * (conf > args.min_conf)
    for it in range(args.iters):
        opt.zero_grad()
        P, K, Rt, f = current()
        proj = _project_all(X, P)                        # (T,J,V,2)
        r = (proj - uv).norm(dim=-1)                     # (T,J,V)
        loss = (w * geman_mcclure(r, args.sigma)).sum() / w.sum().clamp_min(1)
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == args.iters - 1:
            with torch.no_grad():
                px = (w * r).sum() / w.sum().clamp_min(1)
            print(f"  it {it:4d}  loss {loss.item():.5f}  reproj {px.item():6.2f}px  f {f.item():.0f}")

    with torch.no_grad():
        P, K, Rt, f = current()
        final = reproj(X.detach(), uv, conf, P)
        # how far did each camera rotate? a sanity check that BA did real work, not drift.
        dR = torch.matrix_exp(skew(dw)).detach()
        ang = torch.stack([
            torch.arccos(((dR[i].diagonal().sum() - 1) / 2).clamp(-1, 1)) for i in range(V)
        ])
    import math
    print(f"\nfinal reprojection: {final:.1f}px median (was {reproj(X0, uv, conf, P0):.1f})")
    print(f"focal length: {f0.item():.0f} -> {f.item():.0f}")
    print(f"camera rotation adjustments: median {math.degrees(ang.median()):.2f} deg, "
          f"max {math.degrees(ang.max()):.2f} deg")

    out = {
        "cam_K": K.cpu(),
        "cam_Rt": Rt.cpu(),
        "dist": dist.cpu(),
        "cam_ids": torch.tensor(have),
    }
    torch.save(out, OUT / "calib_refined.pt")
    print(f"\nsaved -> {OUT / 'calib_refined.pt'}")
    print("re-run saori_visualize.py / saori_diagnose.py against calib_refined.pt to confirm.")
    return 0


def reproj(X, uv, conf, P):
    r = (_project_all(X, P) - uv).norm(dim=-1)
    w = conf > 0.5
    return r[w].median().item()


if __name__ == "__main__":
    raise SystemExit(main())
