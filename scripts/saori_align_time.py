"""Recover each view's temporal offset from the reconstruction, not from the OCR.

Some SAORI views are damaged, and the burned-in frame counter that drives frame alignment
was OCR'd imperfectly on them — so a handful of views are labelled with frame ids that are
wrong by a constant offset. Their 2D then lands on a different instant than every other
view's, and triangulation sees them as high reprojection error even though the 2D and the
calibration are both fine (verified: a constant integer shift drops cam009 from 38px to 8px,
cam019 from 56px to 10px).

Rather than trust the counter, this measures the offset directly: build the consensus 3D
from all views (RANSAC already down-weights the misaligned ones), then for each view find the
integer shift that best lines its 2D up with the reprojected consensus. It iterates a couple
of times so that once the worst views are re-aligned, the consensus sharpens and any residual
offsets are caught. Offsets are saved to outputs/saori/time_offsets.pt, which load_aligned
applies automatically.

Run:  python scripts/saori_align_time.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.data import load_aligned  # noqa: E402
from fvt.utils.camera import projection_matrix  # noqa: E402
from fvt.saori.reconstruct import _project_all, ransac_dlt  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
MAX_SHIFT = 45


def view_error(proj_v, uv_v, w_v, sh):
    """Median reprojection error of view v when its 2D is shifted by `sh` frames."""
    if sh == 0:
        u = uv_v
    else:
        u = torch.zeros_like(uv_v)
        src = torch.arange(uv_v.shape[0]) + sh
        ok = (src >= 0) & (src < uv_v.shape[0])
        u[ok] = uv_v[src[ok]]
    e = (proj_v - u).norm(dim=-1)
    m = w_v & (u.abs().sum(-1) > 0)
    return e[m].median().item() if m.any() else float("inf")


def main() -> int:
    calib = "calib_refined.pt" if (OUT / "calib_refined.pt").exists() else "calib.pt"
    offsets = {}

    for it in range(3):
        # rebuild consensus with the current offsets (load_aligned applies whatever we saved)
        torch.save({"offsets": offsets}, OUT / "time_offsets.pt")
        d = load_aligned("pose2d.pt", calib)
        cams = d["cams"]
        uv = undistort_points(d["uv"], d["cam_K"], d["dist"])
        conf = d["conf"]
        P = projection_matrix(d["cam_K"], d["cam_Rt"])
        X, _ = ransac_dlt(uv, conf, P)
        proj = _project_all(X, P)

        changed = 0
        for vi, c in enumerate(cams):
            w = conf[:, :, vi] > 0.5
            if w.sum() == 0:
                continue
            # NOTE: uv here is already shifted by the current offset, so we search for a
            # RESIDUAL shift and fold it into the running total.
            errs = {sh: view_error(proj[:, :, vi], uv[:, :, vi], w, sh)
                    for sh in range(-MAX_SHIFT, MAX_SHIFT + 1)}
            best_sh = min(errs, key=errs.get)
            if best_sh != 0 and errs[best_sh] < errs[0] * 0.7:
                offsets[c] = offsets.get(c, 0) + best_sh
                changed += 1

        med = (_project_all(X, P) - uv).norm(dim=-1)[conf > 0.5].median().item()
        print(f"iter {it}: consensus reproj {med:.1f}px, adjusted {changed} views, "
              f"offsets={ {k: v for k, v in sorted(offsets.items())} }")
        if changed == 0:
            break

    torch.save({"offsets": offsets}, OUT / "time_offsets.pt")

    # final report
    d = load_aligned("pose2d.pt", calib)
    uv = undistort_points(d["uv"], d["cam_K"], d["dist"])
    conf = d["conf"]
    P = projection_matrix(d["cam_K"], d["cam_Rt"])
    X, inl = ransac_dlt(uv, conf, P)
    err = (_project_all(X, P) - uv).norm(dim=-1)
    print("\nper-view reprojection after alignment:")
    bad = []
    for vi, c in enumerate(d["cams"]):
        w = conf[:, :, vi] > 0.5
        m = err[:, :, vi][w].median().item()
        if m > 15:
            bad.append(c)
        tag = f"  offset {offsets[c]:+d}" if c in offsets else ""
        flag = "  <== still bad" if m > 15 else ""
        if c in offsets or m > 15:
            print(f"  cam{c:03d}: {m:5.1f}px{tag}{flag}")
    print(f"\noverall median {err[conf > 0.5].median():.1f}px | "
          f"views still >15px: {bad or 'none'}")
    print(f"saved -> {OUT / 'time_offsets.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
