"""SAORI: 32-view 2D keypoint extraction (YOLO track -> ViTPose-H).

This is the first thing that can run on SAORI, because it needs NO camera calibration.
Everything downstream (triangulation, our ConfNet, 3D joints) needs K/Rt, which SAORI
does not ship — but 2D pose does not, and 2D pose is the input to all of it. So this
both (a) gives an immediate qualitative check that the detector survives this domain
(green screen, dancer, loose clothing, motion blur), and (b) produces the 2D that
calibration and triangulation will consume next.

COCO-17 keypoints, (T, 17, 3) = (x, y, confidence) in full-image pixels.

Run:  python scripts/saori_pose2d.py                  # all 32 views
      python scripts/saori_pose2d.py --cams 1 9 17 25 # a subset, for a fast look
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

GVHMR = "/home/imlab/gvhmr"
sys.path.insert(0, GVHMR)
# gvhmr resolves its checkpoints via paths relative to its own root ("inputs/checkpoints/...").
# Every path we own below is absolute, so moving cwd is safe.
os.chdir(GVHMR)

from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy  # noqa: E402
from hmr4d.utils.preproc import Tracker, VitPoseExtractor  # noqa: E402

# The REPAIRED videos, not the originals: 21 of the 32 source files have corrupt H.264 and
# OpenCV abandons them after ~170 frames. scripts/saori_repair.py recovers ~98.5% of frames.
# The repair drops a different set of frames in each view, so decode order is NOT frame id —
# outputs/saori/sync_repaired.pt maps decode index -> true frame id, and everything
# downstream must align on that, never on the raw index.
SAORI = Path("/home/imlab/FVT_pose_estimation/outputs/saori/repaired")
OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")

# COCO-17, as ViTPose emits them
COCO17 = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]


def video_for(cam: int) -> Path:
    return SAORI / f"cam-{cam:03d}.mp4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="*", default=list(range(1, 33)))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tracker = Tracker()
    vit = VitPoseExtractor(tqdm_leave=False)

    store, failed = {}, []
    for i, cam in enumerate(args.cams):
        vp = video_for(cam)
        if not vp.exists():
            failed.append((cam, "video missing"))
            continue

        t0 = time.time()
        try:
            # YOLO track -> the longest single-person track in this view
            bbx_xyxy = tracker.get_one_track(str(vp)).float()
            bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
            kp2d = vit.extract(str(vp), bbx_xys)  # (T, 17, 3)
        except Exception as e:  # a view can fail (person leaves frame, occlusion)
            failed.append((cam, repr(e)[:80]))
            print(f"  cam{cam:03d}  FAILED  {e!r}"[:110])
            continue

        conf = kp2d[..., 2]
        store[cam] = {"kp2d": kp2d.cpu(), "bbx_xys": bbx_xys.cpu(), "bbx_xyxy": bbx_xyxy.cpu()}
        print(
            f"  [{i + 1:2d}/{len(args.cams)}] cam{cam:03d}  T={kp2d.shape[0]:4d}  "
            f"conf mean {conf.mean():.3f}  |  frac>0.5 {(conf > 0.5).float().mean():.3f}  "
            f"[{time.time() - t0:.0f}s]"
        )

    # Carry the decode-index -> true-frame-id map along with the keypoints. Without it the
    # views cannot be aligned, and mis-aligned views triangulate to confident nonsense.
    sync = torch.load(OUT / "sync_repaired.pt", map_location="cpu")["frame_ids"]
    for cam, v in store.items():
        ids = sync[cam]
        T = v["kp2d"].shape[0]
        if len(ids) != T:
            print(f"  !! cam{cam:03d}: {T} poses but {len(ids)} frame ids — truncating to min")
        n = min(T, len(ids))
        v["kp2d"] = v["kp2d"][:n]
        v["bbx_xys"] = v["bbx_xys"][:n]
        v["frame_ids"] = ids[:n]

    torch.save({"joint_names": COCO17, "views": store}, OUT / "pose2d.pt")
    print(f"\nsaved {len(store)}/{len(args.cams)} views -> {OUT / 'pose2d.pt'}")

    if store:
        allc = torch.stack([v["kp2d"][..., 2] for v in store.values()])  # (V, T, 17)
        print("\nper-joint mean confidence (the domain check):")
        for j, name in enumerate(COCO17):
            c = allc[:, :, j].mean().item()
            bar = "#" * int(c * 40)
            print(f"  {name:12s} {c:.3f} {bar}")
        print(f"\noverall mean confidence {allc.mean():.3f}")

    if failed:
        print(f"\nfailed views ({len(failed)}):")
        for cam, why in failed:
            print(f"  cam{cam:03d}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
