"""SAORI: re-encode the corrupt mp4s so a normal decoder can read them.

21 of the 32 source videos have broken H.264 streams. OpenCV's decoder gives up on them
after ~170 frames; ffmpeg, which is far more tolerant, still decodes ~1660-1720. So the
data is largely intact — the bottleneck is the reader, not the bytes.

This re-encodes every view through ffmpeg into a clean stream. Two things matter:

  -vsync 0                never duplicate or drop a frame to hit a target rate. We want
                          exactly the frames that decoded, no more and no fewer. (This is
                          the ffmpeg-4 spelling; -fps_mode passthrough is the ffmpeg-5 one,
                          and this box has 4.4.)
  (no -c copy)            copying the stream would copy the corruption. It must be
                          decoded and re-encoded to be repaired.

Frames that ffmpeg cannot recover are simply absent from the output — so output frame k
is NOT input frame k. That is fine and expected: the burned-in "FRAME nnnnnn" counter
travels with the pixels, so scripts/saori_check_sync.py can always recover the true index.
Run that again afterwards to see what actually survived.

Run:  python scripts/saori_repair.py
"""

import subprocess
import sys
import time
from pathlib import Path

SAORI = Path("/home/imlab/FVT_pose_estimation/saori")
DST = Path("/home/imlab/FVT_pose_estimation/outputs/saori/repaired")


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    total = 0

    for cam in range(1, 33):
        src = SAORI / f"saori take3_cam-{cam:03d}.mp4"
        dst = DST / f"cam-{cam:03d}.mp4"
        if not src.exists():
            print(f"  cam{cam:03d}  SOURCE MISSING")
            continue

        t0 = time.time()
        cmd = [
            "ffmpeg", "-v", "error",
            "-err_detect", "ignore_err",   # keep going past the broken NAL units
            "-i", str(src),
            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-vsync", "0",                 # preserve exactly the decoded frames
            "-an",
            "-y", str(dst),
        ]
        subprocess.run(cmd, capture_output=True)

        n = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-of", "csv=p=0", str(dst)],
            capture_output=True, text=True,
        ).stdout.strip()

        try:
            n_int = int(n)
        except ValueError:
            n_int = 0
        total += n_int
        lost = 1722 - n_int
        flag = "ok" if lost == 0 else f"lost {lost}"
        print(f"  cam{cam:03d}  {n_int:4d} frames  ({flag})  [{time.time() - t0:.0f}s]")

    print(f"\ntotal frames across 32 views: {total}  (ideal 32*1722 = {32 * 1722})")
    print(f"repaired videos -> {DST}")
    print("\nnext: python scripts/saori_check_sync.py --dir outputs/saori/repaired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
