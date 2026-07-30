"""Ground-truth validation of the multi-view geometry stack on the real H36M data.

This answers three questions that decide the whole project, using GT only — no model:

  1. Is the camera convention right?  Project the GT world joints into each of the
     4 cameras and check they land inside the image and on the person (the bbox
     centre that GVHMR detected independently).  If the convention is wrong, this
     fails loudly instead of silently poisoning training.

  2. Does triangulation recover the GT?  Feed those projections back through the
     DLT and compare to the GT 3D.  Round-trip error should be ~0.

  3. How much does it degrade with noisy 2D?  A real 2D detector has ~5 px error.
     This tells us the error floor a triangulation-based method would have here,
     which is the number any learned method has to beat.

Run:  python scripts/validate_geometry.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.utils.camera import (  # noqa: E402
    projection_matrix,
    project,
    triangulate_dlt,
    symmetric_epipolar_distance,
    fundamental_matrix,
    camera_center,
)

H36M_ROOT = Path("/home/imlab/gvhmr/inputs/H36M/hmr4d_support")
BODY_MODELS = Path("/home/imlab/gvhmr/inputs/checkpoints/body_models")
CAMERAS = ["54138969", "55011271", "58860488", "60457274"]
IMG_W, IMG_H = 1000, 1002  # H36M full-image resolution
SEQ = "S1@Posing"
NFRAMES = 60


def main() -> int:
    torch.manual_seed(0)
    print(f"sequence: {SEQ}  frames: {NFRAMES}  views: {len(CAMERAS)}\n")

    pose = torch.load(H36M_ROOT / "smplxpose_v1.pt", map_location="cpu")
    feat = torch.load(H36M_ROOT / "vitfeat_h36m.pt", map_location="cpu")

    # --- GT world joints (shared by all views) --------------------------------
    import smplx

    bm = smplx.create(
        str(BODY_MODELS), model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True, num_betas=10, batch_size=NFRAMES,
    )
    g = pose[f"{SEQ}@{CAMERAS[0]}"]["smpl_params_glob"]
    sl = slice(0, NFRAMES)
    with torch.no_grad():
        out = bm(
            global_orient=g["global_orient"][sl], body_pose=g["body_pose"][sl],
            betas=g["betas"][sl], transl=g["transl"][sl], pose2rot=True,
        )
    J = out.joints[:, :22]  # (T, 22, 3) world metres
    print(f"[GT] world joints {tuple(J.shape)}  "
          f"pelvis range x/y/z = "
          f"{J[:,0,0].min():.2f}..{J[:,0,0].max():.2f} / "
          f"{J[:,0,1].min():.2f}..{J[:,0,1].max():.2f} / "
          f"{J[:,0,2].min():.2f}..{J[:,0,2].max():.2f} (m)")

    K = torch.stack([pose[f"{SEQ}@{c}"]["cam_K"] for c in CAMERAS])    # (V,3,3)
    Rt = torch.stack([pose[f"{SEQ}@{c}"]["cam_Rt"] for c in CAMERAS])  # (V,4,4)
    bbx = torch.stack([feat[f"{SEQ}@{c}"]["bbx_xys"][sl] for c in CAMERAS])  # (V,T,3)

    C = camera_center(Rt)
    print(f"[rig] camera centres (m):\n{C.numpy().round(2)}")
    print(f"[rig] baselines: "
          f"{[round((C[i]-C[j]).norm().item(), 2) for i in range(4) for j in range(i+1,4)]} m\n")

    # --- 1. camera convention -------------------------------------------------
    P = projection_matrix(K, Rt)                     # (V,3,4)
    uv = project(J.unsqueeze(0), P.unsqueeze(1))     # (V,T,22,2)

    inside = ((uv[..., 0] >= 0) & (uv[..., 0] < IMG_W)
              & (uv[..., 1] >= 0) & (uv[..., 1] < IMG_H)).float().mean()
    # GVHMR's bbox centre was found by a 2D detector, entirely independently of
    # these cameras — so agreeing with it is a real, external check.
    pelvis_uv = uv[:, :, 0, :]                       # (V,T,2)
    bbx_err = (pelvis_uv - bbx[..., :2]).norm(dim=-1)   # (V,T)
    bbx_size = bbx[..., 2]

    print("[1] camera convention  (project GT world joints -> pixels)")
    print(f"    joints inside image : {inside * 100:.1f}%   (expect ~100%)")
    for v, c in enumerate(CAMERAS):
        print(f"    {c}: pelvis vs detected bbox centre = "
              f"{bbx_err[v].mean():7.1f} px  ({bbx_err[v].mean() / bbx_size[v].mean() * 100:4.1f}% of bbox)")
    ok1 = inside > 0.98 and (bbx_err.mean() / bbx_size.mean()) < 0.25
    print(f"    -> {'PASS' if ok1 else 'FAIL'}\n")

    # --- 2. triangulation round-trip -----------------------------------------
    pts = uv.permute(1, 2, 0, 3)                              # (T,22,V,2)
    P_b = P.view(1, 1, 4, 3, 4).expand(NFRAMES, 22, 4, 3, 4)  # (T,22,V,3,4)
    X = triangulate_dlt(pts, P_b)                             # (T,22,3)
    err = (X - J).norm(dim=-1) * 1000                         # mm

    print("[2] triangulation round-trip  (4-view DLT on the exact projections)")
    print(f"    mean {err.mean():.4f} mm | max {err.max():.4f} mm   (expect ~0)")
    ok2 = err.mean() < 0.1

    # 2-view is the hard case: check the worst camera pair too
    worst = None
    for i in range(4):
        for j in range(i + 1, 4):
            Xij = triangulate_dlt(pts[..., [i, j], :], P_b[..., [i, j], :, :])
            e = ((Xij - J).norm(dim=-1) * 1000).mean().item()
            if worst is None or e > worst[1]:
                worst = ((CAMERAS[i], CAMERAS[j]), e)
    print(f"    worst 2-view pair {worst[0]}: {worst[1]:.4f} mm")
    print(f"    -> {'PASS' if ok2 else 'FAIL'}\n")

    # --- 3. noise sensitivity -> the error floor of a triangulation method -----
    print("[3] 2D noise -> 3D error  (the floor any triangulation baseline must beat)")
    print(f"    {'2D noise':>10} | {'4-view':>10} | {'2-view':>10}")
    for sigma in (0.0, 2.0, 5.0, 10.0, 20.0):
        n4 = triangulate_dlt(pts + torch.randn_like(pts) * sigma, P_b)
        n2 = triangulate_dlt(pts[..., :2, :] + torch.randn_like(pts[..., :2, :]) * sigma,
                             P_b[..., :2, :, :])
        e4 = ((n4 - J).norm(dim=-1) * 1000).mean().item()
        e2 = ((n2 - J).norm(dim=-1) * 1000).mean().item()
        print(f"    {sigma:7.0f} px | {e4:7.1f} mm | {e2:7.1f} mm")
    print()

    # --- 4. epipolar geometry sanity -----------------------------------------
    F01 = fundamental_matrix(K[0], Rt[0], K[1], Rt[1])
    d = symmetric_epipolar_distance(uv[0].reshape(-1, 2), uv[1].reshape(-1, 2), F01)
    print("[4] epipolar geometry  (corresponding points must lie on each other's lines)")
    print(f"    symmetric epipolar distance, cam0<->cam1: {d.mean():.4f} px  (expect ~0)")
    ok4 = d.mean() < 1.0
    print(f"    -> {'PASS' if ok4 else 'FAIL'}\n")

    all_ok = ok1 and ok2 and ok4
    print("=" * 62)
    print(f"geometry stack: {'ALL PASS' if all_ok else 'FAILURE — do not train on this'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
