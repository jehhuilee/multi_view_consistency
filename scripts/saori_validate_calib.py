"""Is the SfM calibration actually correct? Decide it from the skeleton itself.

A low SfM reprojection error (0.84 px here) only says the reconstruction is self-consistent
on the curtain's own feature points. It does NOT say the cameras are right — a degenerate or
mirrored solution can also be self-consistent. The honest test is whether the calibration,
applied to something SfM never saw, produces something physically possible.

The dancer is that something. Triangulate her 2D keypoints and ask three questions that
need no ground truth at all:

  1. Are her bones a constant length over time?  A real skeleton is rigid. If the cameras
     are wrong, the triangulated limbs will breathe as she moves. This is the sharpest test
     available and it costs nothing.
  2. Are the bones *plausibly proportioned*?  Up to the unknown SfM scale, the ratio of, say,
     upper arm to lower arm is fixed by human anatomy (~1.1). Ratios are scale-free, so they
     can be checked even though metres cannot.
  3. Does she reproject back onto herself?  Round-trip the 3D through the cameras and compare
     to the 2D we started from.

Runs on CPU. Uses whatever views are already in pose2d.pt — two is enough to triangulate.

Run:  python scripts/saori_validate_calib.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.reconstruct import BONES, _project_all  # noqa: E402
from fvt.utils.camera import projection_matrix, triangulate_dlt  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
COCO17 = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]
BONE_NAMES = {
    (5, 7): "L upper arm", (7, 9): "L forearm", (6, 8): "R upper arm", (8, 10): "R forearm",
    (11, 13): "L thigh", (13, 15): "L shin", (12, 14): "R thigh", (14, 16): "R shin",
    (5, 6): "shoulders", (11, 12): "hips", (5, 11): "L torso", (6, 12): "R torso",
}


def main() -> int:
    calib = torch.load(OUT / "calib.pt", map_location="cpu")
    pose = torch.load(OUT / "pose2d.pt", map_location="cpu")
    views = pose["views"]

    cam_ids = calib["cam_ids"].tolist()
    have = sorted(c for c in views if c in cam_ids)
    if len(have) < 2:
        print(f"need >=2 views with 2D, have {have}")
        return 1
    print(f"views with 2D: {have}   (triangulating from {len(have)})\n")

    rows = [cam_ids.index(c) for c in have]
    K = calib["cam_K"][rows]        # (V,3,3)
    Rt = calib["cam_Rt"][rows]      # (V,4,4)
    k = calib["dist"][rows]         # (V,)

    T = min(views[c]["kp2d"].shape[0] for c in have)
    uv_raw = torch.stack([views[c]["kp2d"][:T, :, :2] for c in have], dim=2)   # (T,J,V,2)
    conf = torch.stack([views[c]["kp2d"][:T, :, 2] for c in have], dim=2)      # (T,J,V)

    # SIMPLE_RADIAL is a real distortion (k up to -0.33 here); triangulating the raw pixels
    # against a pinhole P would bend every ray and quietly ruin the reconstruction.
    uv = undistort_points(uv_raw, K, k)
    print(f"undistortion moved points by {(uv - uv_raw).norm(dim=-1).mean():.1f} px on average\n")

    P = projection_matrix(K, Rt)                                    # (V,3,4)
    V = len(have)
    Pb = P.view(1, 1, V, 3, 4).expand(T, 17, V, 3, 4)
    X = triangulate_dlt(uv, Pb, conf)                               # (T,J,3)

    # --- 1. bone length constancy (the sharp test) --------------------------------
    print("[1] bone length over time — a real skeleton is rigid, so std/mean must be small")
    good = 0
    lens = {}
    for (a, b) in BONES:
        L = (X[:, a] - X[:, b]).norm(dim=-1)
        cv = (L.std() / L.mean().clamp_min(1e-9)).item()
        lens[(a, b)] = L.median().item()
        flag = "ok" if cv < 0.15 else "UNSTABLE"
        good += cv < 0.15
        print(f"    {BONE_NAMES[(a, b)]:12s} len {L.median():.3f}  std/mean {cv * 100:5.1f}%  {flag}")
    print(f"    -> {good}/{len(BONES)} bones stable\n")

    # --- 2. anatomical ratios (scale-free, so SfM gauge does not matter) -----------
    print("[2] anatomical ratios — scale-free, so the SfM gauge cannot hide an error")
    checks = [
        ("upper arm / forearm", (5, 7), (7, 9), 0.9, 1.4),
        ("thigh / shin", (11, 13), (13, 15), 0.9, 1.4),
        ("thigh / upper arm", (11, 13), (5, 7), 1.2, 2.2),
        ("shoulders / hips", (5, 6), (11, 12), 1.1, 2.0),
    ]
    ok2 = 0
    for name, b1, b2, lo, hi in checks:
        r = lens[b1] / max(lens[b2], 1e-9)
        good_r = lo <= r <= hi
        ok2 += good_r
        print(f"    {name:22s} {r:5.2f}   expect {lo}-{hi}   {'ok' if good_r else 'OFF'}")
    print(f"    -> {ok2}/{len(checks)} ratios anatomically plausible\n")

    # --- 3. reprojection round-trip ------------------------------------------------
    proj = _project_all(X, P)
    err = (proj - uv).norm(dim=-1)
    w = conf > 0.5
    print("[3] reprojection of the triangulated 3D back into the views")
    print(f"    mean {err[w].mean():.2f} px   median {err[w].median():.2f} px "
          f"(over {w.sum()} confident observations)\n")

    torch.save({"X": X, "cams": have, "joint_names": COCO17}, OUT / "pose3d_2view.pt")

    verdict = good >= 10 and ok2 >= 3 and err[w].median() < 20
    print("=" * 64)
    print(f"calibration verdict: {'USABLE' if verdict else 'SUSPECT — do not build on it'}")
    if not verdict:
        print("  A wrong camera solution triangulates to a skeleton whose bones stretch.")
        print("  Check: mirrored reconstruction, wrong distortion sign, view/frame mis-alignment.")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
