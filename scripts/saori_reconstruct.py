"""SAORI: the full spatio-temporal reconstruction, end to end.

Pipeline:
    frame-aligned 32-view 2D  (fvt.saori.data.load_aligned)
      -> robust per-frame triangulation  (RANSAC over views + confidence)   [baseline]
      -> joint spatio-temporal refinement (view + time + bone consistency)   [the method]
      -> save 3D + reproject for the qualitative overlay

`--baseline_only` stops after triangulation, which is exactly the per-frame Learnable-
Triangulation-style result, so the two runs are directly comparable and the temporal/bone
terms' effect is visible in isolation.

Run:  python scripts/saori_reconstruct.py --calib calib_refined.pt
      python scripts/saori_reconstruct.py --calib calib_refined.pt --baseline_only
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.data import load_aligned  # noqa: E402
from fvt.saori.reconstruct import ransac_dlt, refine, _project_all  # noqa: E402
from fvt.utils.camera import projection_matrix  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")


def reproj_median(X, uv, conf, P):
    r = (_project_all(X, P) - uv).norm(dim=-1)
    w = conf > 0.5
    return r[w].median().item()


def jitter(X, fps=29.97):
    """Mean joint acceleration magnitude (world units/s^2) — a temporal-smoothness readout
    that needs no ground truth. Reported for baseline vs refined to show what time buys."""
    acc = (X[2:] - 2 * X[1:-1] + X[:-2]) * (fps ** 2)
    return acc.norm(dim=-1).mean().item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calib_refined.pt")
    ap.add_argument("--baseline_only", action="store_true")
    ap.add_argument("--w_temporal", type=float, default=8.0)
    ap.add_argument("--w_bone", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=400)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_aligned("pose2d.pt", args.calib)
    cams = d["cams"]
    print(f"{len(cams)} views, {d['uv'].shape[0]} frames, calib={args.calib}")

    K, Rt, dist = d["cam_K"].to(dev), d["cam_Rt"].to(dev), d["dist"].to(dev)
    uv = undistort_points(d["uv"].to(dev), K, dist)
    conf = d["conf"].to(dev)
    P = projection_matrix(K, Rt)

    print("\n[1] robust per-frame triangulation (baseline)")
    X0, inl = ransac_dlt(uv, conf, P)
    print(f"    reproj {reproj_median(X0, uv, conf, P):.1f}px | jitter {jitter(X0):.3f}")

    tag = "baseline"
    X = X0
    if not args.baseline_only:
        print("\n[2] spatio-temporal refinement (view + time + bone)")
        X, _ = refine(X0, uv, conf, P, inlier=inl,
                      w_temporal=args.w_temporal, w_bone=args.w_bone, iters=args.iters)
        tag = "refined"
        print(f"    reproj {reproj_median(X, uv, conf, P):.1f}px | jitter {jitter(X):.3f}")

    save = {"X": X.cpu(), "cams": cams, "frames": d["frames"], "calib": args.calib, "tag": tag}
    torch.save(save, OUT / f"pose3d_{tag}.pt")
    print(f"\nsaved -> {OUT / f'pose3d_{tag}.pt'}  ({tag}, {X.shape[0]} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
