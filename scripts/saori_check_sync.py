"""SAORI: recover true frame indices from the burned-in counter, and audit sync.

The SAORI mp4s have corrupt H.264 streams ("Invalid NAL unit size"). ffmpeg conceals
the errors and keeps decoding, but it DROPS frames — and it drops a different number in
every camera (cam001: 1722, cam007: 1660). The container still advertises 1722 for all
of them, so anything that trusts nb_frames silently mis-aligns the views. For multi-view
triangulation that is fatal: frame N of cam007 is not the same instant as frame N of cam001.

Every frame has "FRAME 000600" burned into the bottom-left. That is the ground truth of
*which* instant a decoded frame actually is. This script reads it by template matching
(fixed font, fixed position, white on black — more reliable here than a real OCR engine)
and reports, per camera, which true frames survived.

Output: outputs/saori/sync.pt  {cam: LongTensor of true frame ids, in decode order}

Run:  python scripts/saori_check_sync.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SAORI = Path("/home/imlab/FVT_pose_estimation/saori")
OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")

# Set by main(); the repaired videos use a different naming scheme to the originals.
SRC_DIR = SAORI
NAME = "saori take3_cam-{cam:03d}.mp4"

# The burned-in strip. Located once by eye from a full-res frame; the 6 digits sit to the
# right of the "FRAME" label.
STRIP = (994, 1024, 0, 300)  # y0, y1, x0, x1
DIGITS_X0 = 80  # everything left of this is the word "FRAME"


def video_for(cam: int) -> Path:
    return SRC_DIR / NAME.format(cam=cam)


def digit_boxes(strip: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Connected components of the binarised strip, right of the label, left-to-right."""
    _, bw = cv2.threshold(strip, 110, 255, cv2.THRESH_BINARY)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x >= DIGITS_X0 and h >= 8 and area >= 12:  # a digit, not noise
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[0])
    return boxes


def crop_digit(strip: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    d = strip[y : y + h, x : x + w]
    return cv2.resize(d, (12, 18), interpolation=cv2.INTER_AREA)


def build_templates() -> dict[int, np.ndarray]:
    """cam001 decodes cleanly, so its k-th decoded frame IS true frame k.
    Read its first 10 frames and harvest the last digit: it cycles 0..9."""
    cap = cv2.VideoCapture(str(video_for(1)))
    tmpl = {}
    for k in range(10):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("cam001 failed to decode — cannot build templates")
        y0, y1, x0, x1 = STRIP
        strip = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        boxes = digit_boxes(strip)
        if len(boxes) != 6:
            raise RuntimeError(f"frame {k}: found {len(boxes)} digits, expected 6")
        tmpl[k] = crop_digit(strip, boxes[-1]).astype(np.float32)
    cap.release()
    return tmpl


def read_counter(strip: np.ndarray, tmpl: dict[int, np.ndarray]) -> int | None:
    boxes = digit_boxes(strip)
    if len(boxes) != 6:
        return None
    val = 0
    for b in boxes:
        d = crop_digit(strip, b).astype(np.float32)
        best = min(tmpl, key=lambda k: np.abs(tmpl[k] - d).mean())
        val = val * 10 + best
    return val


def main() -> int:
    global SRC_DIR, NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=None, help="video dir (default: raw SAORI)")
    ap.add_argument("--out", type=str, default="sync.pt")
    args = ap.parse_args()
    if args.dir:
        SRC_DIR = Path(args.dir)
        NAME = "cam-{cam:03d}.mp4"  # repaired videos

    OUT.mkdir(parents=True, exist_ok=True)
    tmpl = build_templates()
    print("digit templates built from cam001\n")

    y0, y1, x0, x1 = STRIP
    result, summary = {}, []

    for cam in range(1, 33):
        cap = cv2.VideoCapture(str(video_for(cam)))
        ids, bad = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            strip = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            v = read_counter(strip, tmpl)
            if v is None:
                bad += 1
            else:
                ids.append(v)
        cap.release()

        ids_t = torch.tensor(ids, dtype=torch.long)
        result[cam] = ids_t
        n, uniq = len(ids), len(set(ids))
        mono = bool((ids_t[1:] >= ids_t[:-1]).all()) if n > 1 else True
        lo, hi = (ids_t.min().item(), ids_t.max().item()) if n else (-1, -1)
        missing = (hi - lo + 1) - uniq if n else -1
        summary.append((cam, n, uniq, lo, hi, missing, mono, bad))
        print(
            f"  cam{cam:03d}  decoded={n:4d}  unique={uniq:4d}  range=[{lo},{hi}]  "
            f"missing={missing:3d}  monotonic={'y' if mono else 'N'}  unreadable={bad}"
        )

    torch.save({"frame_ids": result}, OUT / args.out)

    # The number that matters: frames present in EVERY camera.
    sets = [set(v.tolist()) for v in result.values() if len(v)]
    common = set.intersection(*sets) if sets else set()
    allf = set.union(*sets) if sets else set()

    print(f"\n{'=' * 66}")
    print(f"union of all true frames      : {len(allf)}")
    print(f"frames present in ALL 32 cams : {len(common)}")
    if allf:
        print(f"usable fraction               : {len(common) / len(allf) * 100:.1f}%")
    if common:
        c = sorted(common)
        # longest run of consecutive usable frames — what a temporal model can actually train on
        best = run = 1
        for i in range(1, len(c)):
            run = run + 1 if c[i] == c[i - 1] + 1 else 1
            best = max(best, run)
        print(f"longest contiguous usable run : {best} frames ({best / 29.97:.1f} s)")
    print(f"\nsaved -> {OUT / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
