"""Render an MP4 of the real SAORI footage with the reconstructed skeleton drawn on it.

This is the most direct proof the reconstruction tracks the actual person: the 3D pose is
reprojected into one chosen camera and drawn over that camera's real frames, so the skeleton
moves with the dancer. Uses the frame-aligned data so the overlay lands on the right instant
even in views that dropped frames.

Run:  python scripts/saori_overlay_video.py --cam 25 --start 300 --n 450
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.data import load_aligned  # noqa: E402
from fvt.utils.camera import projection_matrix  # noqa: E402
from fvt.saori.reconstruct import _project_all  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
REPAIRED = OUT / "repaired"

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12), (0, 5), (0, 6),
]
LEFT = {5, 7, 9, 11, 13, 15}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=25)
    ap.add_argument("--start", type=int, default=300, help="start at this aligned-frame index")
    ap.add_argument("--n", type=int, default=450, help="number of frames (~15s at 30fps)")
    ap.add_argument("--pose3d", default="pose3d_refined.pt")
    ap.add_argument("--calib", default="calib_refined.pt")
    args = ap.parse_args()

    d = load_aligned("pose2d.pt", args.calib)
    if args.cam not in d["cams"]:
        print(f"cam{args.cam} not available; have {d['cams']}")
        return 1
    vi = d["cams"].index(args.cam)
    P = projection_matrix(d["cam_K"], d["cam_Rt"])[vi]

    X = torch.load(OUT / args.pose3d, map_location="cpu")["X"]  # (T,J,3)
    frames = d["frames"].tolist()
    pose_raw = torch.load(OUT / "pose2d.pt", map_location="cpu")["views"][args.cam]
    pos_of = {int(f): i for i, f in enumerate(pose_raw["frame_ids"].tolist())}

    proj = _project_all(X, P.unsqueeze(0))[:, :, 0]  # (T,J,2)

    end = min(args.start + args.n, X.shape[0])
    tmp = OUT / "viz" / "_ovl"
    tmp.mkdir(parents=True, exist_ok=True)
    for p in tmp.glob("*.png"):
        p.unlink()

    cap = cv2.VideoCapture(str(REPAIRED / f"cam-{args.cam:03d}.mp4"))
    written = 0
    for t in range(args.start, end):
        pos = pos_of.get(frames[t])
        if pos is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, img = cap.read()
        if not ok:
            continue
        pj = proj[t].numpy()
        for a, b in SKELETON:
            col = (72, 72, 229) if (a in LEFT and b in LEFT) else \
                  (219, 130, 59) if (a > 4 and b > 4) else (170, 170, 170)
            cv2.line(img, tuple(pj[a].astype(int)), tuple(pj[b].astype(int)), col, 3, cv2.LINE_AA)
        for j in range(17):
            cv2.circle(img, tuple(pj[j].astype(int)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, f"cam{args.cam:03d}  reconstructed 3D pose reprojected  |  frame {frames[t]}",
                    (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(tmp / f"{written:05d}.png"), img)
        written += 1
    cap.release()

    mp4 = OUT / f"overlay_cam{args.cam:03d}.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-framerate", "30",
        "-i", str(tmp / "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-vf", "scale=816:682", str(mp4),
    ])
    for p in tmp.glob("*.png"):
        p.unlink()
    sz = mp4.stat().st_size // 1024 if mp4.exists() else 0
    print(f"wrote {mp4}  ({written} frames, {sz} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
