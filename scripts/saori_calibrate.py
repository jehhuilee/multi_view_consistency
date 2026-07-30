"""SAORI: recover camera calibration by structure-from-motion on the static background.

SAORI ships no calibration, and without K/Rt there is no triangulation, so no 3D at all.
The rig is static, so the scene geometry is recoverable — but only from the *background*.
The dancer moves, and SfM assumes a rigid scene, so she has to go: the per-pixel median
over time removes her and leaves a clean plate of the studio.

The hard part is texture. A green cyclorama is nearly featureless. A first attempt with
COLMAP's defaults starved: 735 SIFT keypoints per image on average, 38 in the worst view,
where a normal textured image yields 5k-20k. The mapper could not bootstrap. Three fixes,
all of which matter:

  1. A deeper median (N_MEDIAN frames, read sequentially). 60 frames left a visible ghost
     of the dancer where she lingered centre-stage; a ghost is fake texture that exists in
     one view only, so it can only mislead the matcher.
  2. CLAHE on the luminance channel. The curtain's folds, the floor seams and the rigging
     ARE textured — just at very low contrast. Local histogram equalisation makes that
     contrast visible to SIFT without inventing anything.
  3. Aggressive SIFT: a lower peak threshold and first_octave=-1 (upsample before
     detecting), which is the standard recipe for low-texture scenes.

The reconstruction is up to an unknown similarity transform — SfM cannot recover metric
scale. Triangulated joints will have correct shape but arbitrary scale until a known
length is supplied (the subject's height, or a measured object in the scene).

If this still fails, the fallback is to calibrate from the dancer herself: we already have
her 2D keypoints in all 32 views for 1621 synchronised frames, which is a far richer and
better-distributed correspondence set than this curtain will ever give.

Run:  python scripts/saori_calibrate.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPAIRED = Path("/home/imlab/FVT_pose_estimation/outputs/saori/repaired")
WORK = Path("/home/imlab/FVT_pose_estimation/outputs/saori/colmap")
N_MEDIAN = 240  # frames folded into the background plate


def build_backgrounds() -> Path:
    """Per-camera median-over-time plate, contrast-boosted so SIFT can see the folds."""
    img_dir = WORK / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))

    for cam in range(1, 33):
        cap = cv2.VideoCapture(str(REPAIRED / f"cam-{cam:03d}.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(n // N_MEDIAN, 1)

        # Read straight through and keep every step-th frame: seeking with CAP_PROP_POS_FRAMES
        # re-decodes from the nearest keyframe every call and is an order of magnitude slower.
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append(f)
            i += 1
        cap.release()

        if not frames:
            print(f"  cam{cam:03d}  FAILED to read")
            continue

        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)

        lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        bg = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # The burned-in counter is the one thing in frame that is NOT static geometry.
        bg[990:1024, 0:320] = 0

        cv2.imwrite(str(img_dir / f"cam{cam:03d}.png"), bg)
        print(f"  cam{cam:03d}  plate from {len(frames)} frames")

    return img_dir


def run(cmd: list[str]) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  !! {cmd[1]} failed\n{r.stderr[-600:]}")
        return False
    return True


def db_stats(db: Path) -> None:
    import sqlite3

    c = sqlite3.connect(str(db))
    rows = [r for (r,) in c.execute("SELECT rows FROM keypoints")]
    tv = c.execute("SELECT COUNT(*), COALESCE(SUM(rows),0) FROM two_view_geometries WHERE rows>0").fetchone()
    print(
        f"    keypoints/image: min={min(rows)} mean={sum(rows) / len(rows):.0f} max={max(rows)}\n"
        f"    verified pairs : {tv[0]}/496   inliers: {tv[1]}"
    )
    c.close()


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    print("[1] background plates (median over time + CLAHE)")
    img_dir = build_backgrounds()

    db = WORK / "database.db"
    sparse = WORK / "sparse"
    sparse.mkdir()

    print("\n[2] SIFT (tuned for low texture)")
    run([
        "colmap", "feature_extractor",
        "--database_path", str(db),
        "--image_path", str(img_dir),
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        # SAORI is a same-model 32-camera rig (identical sensor, identical resolution), so
        # every camera has the SAME intrinsics — only the pose differs. Sharing one intrinsic
        # block across all 32 images ties them together: on a textureless green screen no
        # single camera constrains its own focal length well, but 32 views sharing one focal
        # length constrain it jointly. Solving them independently (single_camera=0) is what
        # let the focal length drift 13% before, which wrecked the triangulated depth.
        "--ImageReader.single_camera", "1",
        "--SiftExtraction.use_gpu", "0",
        "--SiftExtraction.max_num_features", "32768",
        "--SiftExtraction.peak_threshold", "0.002",   # default 0.0067 — accept fainter blobs
        "--SiftExtraction.edge_threshold", "20",      # default 10 — keep edge-like features
        "--SiftExtraction.first_octave", "-1",        # upsample 2x before detecting
    ])

    print("[3] exhaustive matching")
    run([
        "colmap", "exhaustive_matcher",
        "--database_path", str(db),
        "--SiftMatching.use_gpu", "0",
        "--SiftMatching.max_ratio", "0.9",        # default 0.8 — keep more tentative matches
        "--SiftMatching.min_num_inliers", "10",   # default 15
    ])
    db_stats(db)

    print("\n[4] mapping")
    run([
        "colmap", "mapper",
        "--database_path", str(db),
        "--image_path", str(img_dir),
        "--output_path", str(sparse),
        "--Mapper.init_min_num_inliers", "20",     # default 100 — we will never have 100
        "--Mapper.abs_pose_min_num_inliers", "12", # default 30
        "--Mapper.min_num_matches", "10",          # default 15
        "--Mapper.filter_max_reproj_error", "8",   # default 4 — be forgiving while bootstrapping
        "--Mapper.tri_min_angle", "1.0",
    ])

    # The mapper does incremental BA, but a final global bundle adjustment with intrinsics
    # refinement squeezes the shared focal length and distortion once all 32 views are in.
    models0 = sorted(p for p in sparse.iterdir() if p.is_dir())
    if models0:
        best0 = max(models0, key=lambda m: len(list(m.iterdir())))
        refined = sparse / "refined"
        refined.mkdir(exist_ok=True)
        print("\n[4b] final global bundle adjustment (refine shared intrinsics)")
        ok_ba = run([
            "colmap", "bundle_adjuster",
            "--input_path", str(best0),
            "--output_path", str(refined),
            "--BundleAdjustment.refine_focal_length", "1",
            "--BundleAdjustment.refine_extra_params", "1",
            "--BundleAdjustment.refine_principal_point", "0",  # keep pp at image centre; poor texture makes it unstable
            "--BundleAdjustment.max_num_iterations", "200",
        ])
        if ok_ba:
            # Point the exporter at the refined model by making it the highest-numbered dir.
            import os
            os.replace(refined, sparse / "999")

    models = sorted(p for p in sparse.iterdir() if p.is_dir())
    if not models:
        print("\nFAILED: no model. The curtain does not have enough texture, full stop.")
        print("-> switch to keypoint-based self-calibration (see docstring).")
        return 1

    print(f"\n[5] result — {len(models)} model(s)")
    best = 0
    for m in models:
        r = subprocess.run(["colmap", "model_analyzer", "--path", str(m)],
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        print(f"  model {m.name}:")
        for line in out.splitlines():
            s = line.strip()
            if any(k in s for k in ("Cameras", "Images", "Registered", "Points", "Error", "Observations")):
                print(f"    {s}")
                if "Registered images" in s:
                    try:
                        best = max(best, int(s.split(":")[1].strip()))
                    except (IndexError, ValueError):
                        pass

    print(f"\nbest model registers {best}/32 views -> {sparse}")
    if best < 32:
        print("NOT all views registered. Unregistered views have no calibration and cannot")
        print("contribute to triangulation — either recover them, or drop them from the rig.")
    return 0 if best >= 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
