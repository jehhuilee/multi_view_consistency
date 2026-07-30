"""SAORI: render the reconstruction so a human can judge it.

The only evaluation SAORI allows is the eye: there is no 3D ground truth, so "does it work"
means "do the triangulated joints sit on the person, in every view, across time". This makes
that judgeable at a glance by drawing, per view:

    green  = ViTPose 2D detection            (what the person actually is)
    red    = the 3D joints reprojected back  (what our reconstruction claims)
    yellow = the error between them

If red sits on green, the calibration and triangulation are right. If red drifts — and
especially if it drifts more the higher up the body you look — the cameras are wrong.

Outputs PNG montages under outputs/saori/viz/ and a per-joint error table. Pair it with
scripts/saori_report.py to get a browsable HTML page.

Run:  python scripts/saori_visualize.py                 # reproject 2-view triangulation
      python scripts/saori_visualize.py --pose3d pose3d_refined.pt   # any saved (T,J,3)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.reconstruct import _project_all  # noqa: E402
from fvt.saori.data import load_aligned  # noqa: E402
from fvt.utils.camera import projection_matrix, triangulate_dlt  # noqa: E402
from scripts.saori_export_calib import undistort_points  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
VIZ = OUT / "viz"
REPAIRED = OUT / "repaired"

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12), (0, 5), (0, 6),
]
COCO17 = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]


def draw(img, uv2d, proj3d, conf, title):
    for a, b in SKELETON:
        for pts, col in ((uv2d, (0, 210, 0)), (proj3d, (0, 0, 235))):
            pa, pb = pts[a], pts[b]
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), col, 2)
    for j in range(17):
        u0, v0 = uv2d[j]
        u1, v1 = proj3d[j]
        cv2.line(img, (int(u0), int(v0)), (int(u1), int(v1)), (255, 255, 0), 1)
        r = 3 + int(4 * float(conf[j]))
        cv2.circle(img, (int(u0), int(v0)), r, (0, 210, 0), -1)
        cv2.circle(img, (int(u1), int(v1)), 4, (0, 0, 235), -1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(img, title, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img


def frame_at(cam, pos):
    """Exact decoded-frame fetch by decode index `pos`.

    cv2's CAP_PROP_POS_FRAMES seeks to the nearest keyframe on a re-encoded H.264, so it
    returns the wrong frame (visible as a mismatched burned-in counter). ffmpeg's select
    filter counts decoded frames exactly, which is the same counting fvt.saori.data uses,
    so this stays aligned with the keypoints.
    """
    import subprocess

    vid = REPAIRED / f"cam-{cam:03d}.mp4"
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(vid),
         "-vf", f"select=eq(n\\,{pos})", "-vframes", "1", "-f", "image2pipe",
         "-vcodec", "png", "-"],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    arr = np.frombuffer(r.stdout, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose3d", type=str, default=None, help="saved (T,J,3) in outputs/saori/; default: triangulate here")
    ap.add_argument("--cams", type=int, nargs="*", default=None, help="views to render (default: all with 2D)")
    ap.add_argument("--frames", type=int, nargs="*", default=[300, 600, 900, 1200])
    ap.add_argument("--calib", type=str, default="calib_refined.pt")
    args = ap.parse_args()

    VIZ.mkdir(parents=True, exist_ok=True)
    calib_file = getattr(args, "calib", None) or "calib_refined.pt"
    if not (OUT / calib_file).exists():
        calib_file = "calib.pt"
    d = load_aligned("pose2d.pt", calib_file)
    have = d["cams"]
    render_cams = args.cams or have
    K, Rt, dist = d["cam_K"], d["cam_Rt"], d["dist"]
    P = projection_matrix(K, Rt)

    T = d["uv"].shape[0]
    uv_raw, conf = d["uv"], d["conf"]
    uv = undistort_points(uv_raw, K, dist)

    # aligned column t -> true frame id -> that view's decode position in its repaired video
    frames = d["frames"].tolist()
    pose_raw = torch.load(OUT / "pose2d.pt", map_location="cpu")["views"]
    decode_pos = {}  # (cam, true_id) -> row in the repaired video
    for c in have:
        fid = pose_raw[c]["frame_ids"].tolist()
        decode_pos[c] = {int(f): i for i, f in enumerate(fid)}

    # A damaged view's 2D was shifted by its recovered offset (see saori_align_time.py), so the
    # image that actually matches column t is the one this view labelled frames[t+offset].
    # Fetch that, or the overlay lands on the wrong frame for exactly the views we just fixed.
    offsets = {}
    of = OUT / "time_offsets.pt"
    if of.exists():
        offsets = torch.load(of, map_location="cpu").get("offsets", {})

    if args.pose3d:
        X = torch.load(OUT / args.pose3d, map_location="cpu")
        X = X["X"] if isinstance(X, dict) else X
        tag = args.pose3d.replace(".pt", "")
    else:
        V = len(have)
        Pb = P.view(1, 1, V, 3, 4).expand(T, 17, V, 3, 4)
        X = triangulate_dlt(uv, Pb, conf)
        tag = "triangulated"

    proj = _project_all(X, P)  # (T,J,V,2) in undistorted pixels
    err = (proj - uv).norm(dim=-1)
    w = conf > 0.5

    print(f"reconstruction: {tag}  |  {len(have)} views  |  {T} frames  |  calib={calib_file}")
    print(f"overall reprojection error: mean {err[w].mean():.1f}px  median {err[w].median():.1f}px\n")
    print("per-joint reprojection error (px):")
    for j, name in enumerate(COCO17):
        m = err[:, j][w[:, j]].mean() if w[:, j].any() else float("nan")
        bar = "#" * min(int(m), 60)
        print(f"  {name:12s} {m:6.1f} {bar}")

    made = []
    for t in args.frames:
        if t >= T:
            continue
        tiles = []
        for c in render_cams:
            if c not in have:
                continue
            vi = have.index(c)
            ts = t + int(offsets.get(c, 0))
            true_id = frames[ts] if 0 <= ts < T else frames[t]
            pos = decode_pos[c].get(true_id)
            if pos is None:
                continue
            img = frame_at(c, pos)
            if img is None:
                continue
            img = draw(img, uv_raw[t, :, vi].numpy(), proj[t, :, vi].numpy(),
                       conf[t, :, vi].numpy(), f"cam{c:03d}  frame {true_id}  err={err[t,:,vi][w[t,:,vi]].mean():.0f}px")
            tiles.append(cv2.resize(img, (612, 512)))
        if not tiles:
            continue
        cols = min(4, len(tiles))
        rows_n = (len(tiles) + cols - 1) // cols
        while len(tiles) < cols * rows_n:
            tiles.append(np.zeros((512, 612, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)])
        p = VIZ / f"{tag}_t{t:04d}.png"
        cv2.imwrite(str(p), grid)
        made.append(p)
        print(f"  wrote {p.name}")

    torch.save(
        {"per_joint_px": err.mean(dim=(0, 2)), "overall_px": err[w].mean(), "tag": tag,
         "joint_names": COCO17},
        OUT / f"reproj_stats_{tag}.pt",
    )
    print(f"\n{len(made)} montages -> {VIZ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
