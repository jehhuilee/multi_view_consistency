"""Why is the green-vs-red reprojection error large? Split the causes apart.

Three things can push a triangulated joint off its 2D detection, and they need different
fixes, so guessing is not allowed:

  A. Calibration is wrong        -> the two rays don't meet; error is SYMMETRIC across views
                                    and grows with the triangulated depth.
  B. One view's 2D is wrong      -> error is ASYMMETRIC; the bad view carries it, and a
                                    per-joint pattern (legs worse than torso) points at the
                                    detector, not the cameras.
  C. Wide baseline amplifies     -> even small 2D noise blows up when the two rays are near
                                    90 degrees; visible as high error that a third view fixes.

Only two views have 2D right now, so this cannot be fully resolved until 32-view extraction
finishes — but it CAN say whether the residual is symmetric (calibration) or lands on one
view (2D). Run again with more views to confirm.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.utils.camera import projection_matrix, triangulate_dlt, camera_center  # noqa: E402
from fvt.saori.reconstruct import _project_all  # noqa: E402
from fvt.saori.data import load_aligned  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]


def main() -> int:
    pose_file = sys.argv[1] if len(sys.argv) > 1 else "pose2d.pt"
    calib_file = sys.argv[2] if len(sys.argv) > 2 else "calib.pt"
    d = load_aligned(pose_file, calib_file)
    have, K, Rt, k = d["cams"], d["cam_K"], d["cam_Rt"], d["dist"]
    uv_raw, conf = d["uv"], d["conf"]
    V = len(have)
    print(f"(frame-aligned on {uv_raw.shape[0]} common frames)")
    print(f"views: {have}  ({V})\n")

    uv = undistort_points(uv_raw, K, k)
    P = projection_matrix(K, Rt)
    T = uv.shape[0]
    Pb = P.view(1, 1, V, 3, 4).expand(T, 17, V, 3, 4)

    X = triangulate_dlt(uv, Pb, conf)
    proj = _project_all(X, P)                       # (T,17,V,2)
    err = (proj - uv).norm(dim=-1)                  # (T,17,V)
    w = conf > 0.5

    # --- A vs B: is the residual symmetric across views, or on one view? ----------
    print("[A/B] per-view reprojection error (symmetric => calibration, lopsided => 2D)")
    for i, c in enumerate(have):
        m = err[:, :, i][w[:, :, i]].median()
        print(f"    cam{c:03d}: median {m:5.1f}px")
    per_view = torch.stack([err[:, :, i][w[:, :, i]].median() for i in range(V)])
    asym = (per_view.max() - per_view.min()).item()
    print(f"    spread across views: {asym:.1f}px  "
          f"-> {'ASYMMETRIC (a 2D view is bad)' if asym > 10 else 'symmetric (calibration-limited)'}\n")

    # --- B detail: which joints? legs >> torso means the detector, not the rig ------
    print("[B] per-joint error, sorted worst-first")
    j_err = torch.stack([err[:, j][w[:, j]].median() if w[:, j].any() else torch.tensor(float('nan')) for j in range(17)])
    order = torch.argsort(torch.nan_to_num(j_err, nan=-1), descending=True)
    for j in order[:8]:
        print(f"    {NAMES[j]:12s} {j_err[j]:5.1f}px  conf {conf[:, j].mean():.2f}")
    torso = torch.tensor([j_err[i] for i in (5, 6, 11, 12)]).nanmean()
    limbs = torch.tensor([j_err[i] for i in (9, 10, 15, 16)]).nanmean()
    print(f"    torso avg {torso:.1f}px  vs  wrists+ankles avg {limbs:.1f}px  "
          f"-> {'extremities much worse: detector on loose clothing' if limbs > torso * 1.5 else 'uniform'}\n")

    # --- C: baseline geometry -----------------------------------------------------
    C = camera_center(Rt)
    print("[C] triangulation geometry")
    if V == 2:
        import math
        cosang = (C[0] @ C[1] / (C[0].norm() * C[1].norm())).clamp(-1, 1)
        print(f"    only 2 views, subtended angle ~{math.degrees(math.acos(cosang)):.0f} deg")
        print("    2 views cannot reject a bad detection — RANSAC over many views will.")
    else:
        # how much does adding robust RANSAC over all views help vs naive all-view DLT?
        from fvt.saori.reconstruct import ransac_dlt
        Xr, inl = ransac_dlt(uv, conf, P)
        er = (_project_all(Xr, P) - uv).norm(dim=-1)
        print(f"    naive all-view DLT median: {err[w].median():.1f}px")
        print(f"    robust RANSAC median:      {er[w].median():.1f}px  "
              f"(rejects {(~inl & w).sum()} outlier obs)")

    print(f"\noverall: mean {err[w].mean():.1f}px  median {err[w].median():.1f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
