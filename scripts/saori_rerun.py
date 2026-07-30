"""Log the SAORI reconstruction to Rerun for interactive debugging.

Rerun gives one synchronized timeline across everything that matters here:
  - the 3D skeleton in world space (rotate, zoom, scrub time)
  - all 32 cameras as pinhole frustums at their recovered poses
  - each camera's real footage with the reprojected 3D drawn on it (green = ViTPose 2D,
    red = reprojected 3D), so a bad view is obvious at a glance
  - per-view reprojection error as a time series, to spot which frames/views drift

Everything is keyed on the true frame id, so views that dropped frames stay aligned.

Usage:
  # spawn the Rerun viewer and stream into it (local GUI)
  python scripts/saori_rerun.py

  # write a .rrd file to open later / on another machine
  python scripts/saori_rerun.py --save outputs/saori/saori.rrd

  # fewer frames / views while iterating
  python scripts/saori_rerun.py --stride 3 --cams 1 9 17 25 --overlay-cams 1 25
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.saori.data import load_aligned  # noqa: E402
from fvt.utils.camera import projection_matrix, camera_center  # noqa: E402
from fvt.saori.reconstruct import _project_all  # noqa: E402

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
REPAIRED = OUT / "repaired"

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12), (0, 5), (0, 6), (0, 1), (0, 2),
]
COCO17 = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]
LEFT = {5, 7, 9, 11, 13, 15}


def align_world(X, Rt):
    """Rotate the whole scene so the person stands up (+Z) in Rerun.

    COLMAP fixes the world frame arbitrarily — here the person's head->feet axis came out
    near -Y, so declaring Z-up made the skeleton lie on its side. A single rigid rotation of
    EVERYTHING (joints and cameras together) fixes the display without changing any
    projection: re-expressing the world in a rotated frame leaves every camera ray identical.

    X: (T,J,3)   Rt: (V,4,4) world->cam   ->  rotated (X, Rt)
    """
    up = (X[:, 0] - (X[:, 15] + X[:, 16]) / 2).mean(0)  # head - ankles
    up = up / up.norm()
    z = torch.tensor([0.0, 0.0, 1.0])
    v = torch.linalg.cross(up, z)
    s, c = v.norm(), (up @ z)
    if s < 1e-6:
        R = torch.eye(3)
    else:
        vx = torch.tensor([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = torch.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))  # maps up -> +Z (column conv.)

    X2 = X @ R.T  # rotate joints
    Rt2 = Rt.clone()
    Rt2[:, :3, :3] = Rt[:, :3, :3] @ R.T  # world->cam absorbs the inverse world rotation
    return X2, Rt2


def frame_at(cam: int, pos: int):
    """Exact decoded-frame fetch by decode index `pos`, via ffmpeg's select filter.

    cv2's CAP_PROP_POS_FRAMES seeks to the nearest keyframe on the re-encoded H.264 and
    returns the WRONG frame for any view that dropped frames — the image then shows a
    different instant than the overlaid skeleton, so a perfectly good reconstruction looks
    like it floats off the person. ffmpeg counts decoded frames exactly, matching
    fvt.saori.data's alignment.
    """
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(REPAIRED / f"cam-{cam:03d}.mp4"),
         "-vf", f"select=eq(n\\,{pos})", "-vframes", "1", "-f", "image2pipe",
         "-vcodec", "png", "-"],
        capture_output=True,
    )
    if not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def bone_colors():
    cols = []
    for a, b in SKELETON:
        if a in LEFT and b in LEFT:
            cols.append([229, 72, 114])       # left
        elif a > 4 and b > 4 and a not in LEFT and b not in LEFT:
            cols.append([59, 130, 219])       # right
        else:
            cols.append([170, 170, 170])      # torso/head
    return np.array(cols, np.uint8)


def joint_colors():
    return np.array([[229, 72, 114] if j in LEFT else
                     [59, 130, 219] if j > 4 else [170, 170, 170] for j in range(17)], np.uint8)


def strips(P3):
    """(J,3) -> list of 2-point segments for LineStrips3D."""
    return [np.stack([P3[a], P3[b]]) for a, b in SKELETON]


def strips2d(P2):
    return [np.stack([P2[a], P2[b]]) for a, b in SKELETON]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose3d", default="pose3d_refined.pt")
    ap.add_argument("--calib", default="calib_refined.pt")
    ap.add_argument("--stride", type=int, default=2, help="log every Nth frame")
    ap.add_argument("--cams", type=int, nargs="*", default=None,
                    help="cameras to show as frustums (default: the overlay cams, so every "
                         "frustum carries footage and the 3D view isn't cluttered with empties)")
    ap.add_argument("--overlay-cams", type=int, nargs="*", default=[1, 5, 9, 13, 17, 21, 25, 29],
                    help="cameras to stream footage+overlay for, spread around the ring")
    ap.add_argument("--save", type=str, default=None, help="write a .rrd instead of spawning the viewer")
    args = ap.parse_args()

    d = load_aligned("pose2d.pt", args.calib)
    cams = d["cams"]
    K, Rt = d["cam_K"], d["cam_Rt"]
    X = torch.load(OUT / args.pose3d, map_location="cpu")["X"]  # (T,J,3)

    # Stand the scene upright for display (see align_world). Do this BEFORE building the
    # projection matrices so joints and cameras rotate together and reprojection is unchanged.
    X, Rt = align_world(X, Rt)

    P = projection_matrix(K, Rt)
    C = camera_center(Rt)
    frames = d["frames"].tolist()

    proj = _project_all(X, P)  # (T,J,V,2)
    uv2d = d["uv"]  # raw detection pixels — fine for a visual error readout
    err = (proj - uv2d).norm(dim=-1)  # (T,J,V) reprojection error

    ov_cams = [c for c in args.overlay_cams if c in cams]
    # By default show frustums only where we have footage — an empty frustum in the 3D view is
    # just clutter that hides the image planes you actually want to orbit around.
    show_cams = args.cams if args.cams else ov_cams

    # Blueprint: make the 3D world the main view (that's where you orbit with the footage
    # floating at each camera), with the per-view overlays and the error plots as side panels.
    ov_cams_pre = [c for c in args.overlay_cams if c in cams]
    blueprint = rr.blueprint.Blueprint(
        rr.blueprint.Horizontal(
            rr.blueprint.Spatial3DView(origin="/world", name="3D + 영상 오버레이"),
            rr.blueprint.Vertical(
                rr.blueprint.Tabs(
                    *[rr.blueprint.Spatial2DView(origin=f"/world/cam{c:03d}/image",
                                                 name=f"cam{c:03d}") for c in ov_cams_pre]
                ),
                rr.blueprint.TimeSeriesView(origin="/reproj_error", name="재투영 오차"),
                row_shares=[3, 2],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )
    rr.init("saori_pose", spawn=(args.save is None), default_blueprint=blueprint)
    if args.save:
        rr.save(args.save, default_blueprint=blueprint)

    # static: skeleton colors, world axes
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    bcol, jcol = bone_colors(), joint_colors()

    # static: camera frustums (poses don't change over time)
    W, H = 1224, 1024
    for vi, c in enumerate(cams):
        if c not in show_cams:
            continue
        Rt_i = Rt[vi].numpy()
        # Our Rt maps world -> camera (parent -> child). ChildFromParent stores exactly that;
        # the default (ParentFromChild) would place the frustum at the mirror position.
        R_wc, t_wc = Rt_i[:3, :3], Rt_i[:3, 3]
        cam_from_world = rr.Transform3D(translation=t_wc, mat3x3=R_wc,
                                        relation=rr.TransformRelation.ChildFromParent)
        ent = f"world/cam{c:03d}"
        rr.log(ent, cam_from_world, static=True)
        # image_plane_distance places each camera's image out in the 3D scene at a fixed depth,
        # so when you orbit the world view you see every camera's footage floating at its real
        # position around the dancer — the "walk around the 3D scene with video" experience.
        rr.log(ent, rr.Pinhole(image_from_camera=K[vi].numpy(),
                               width=W, height=H,
                               camera_xyz=rr.ViewCoordinates.RDF,
                               image_plane_distance=1.6), static=True)

    # map true frame id -> decode position, per overlay view
    pos_of = {}
    pose_raw = torch.load(OUT / "pose2d.pt", map_location="cpu")["views"]
    for c in ov_cams:
        fid = pose_raw[c]["frame_ids"].tolist()
        pos_of[c] = {int(f): i for i, f in enumerate(fid)}

    # A damaged view's 2D was shifted by its recovered temporal offset; fetch the image that
    # matches the shifted 2D (frames[t+offset]), or the overlay lands on the wrong frame.
    offsets = {}
    if (OUT / "time_offsets.pt").exists():
        offsets = torch.load(OUT / "time_offsets.pt", map_location="cpu").get("offsets", {})

    T = X.shape[0]
    times = list(range(0, T, args.stride))
    print(f"logging {len(times)} frames, {len(show_cams)} frustums, "
          f"{len(ov_cams)} overlay cams -> {'viewer' if not args.save else args.save}")

    # Pass 1: everything that doesn't need the video — 3D skeleton, per-view 2D overlays,
    # error scalars. Fast, no decode.
    for t in times:
        rr.set_time("frame", sequence=frames[t])
        rr.log("world/skeleton",
               rr.LineStrips3D(strips(X[t].numpy()), colors=bcol, radii=0.012))
        rr.log("world/joints", rr.Points3D(X[t].numpy(), colors=jcol, radii=0.02))
        for c in ov_cams:
            vi = cams.index(c)
            ent = f"world/cam{c:03d}/image"
            rr.log(f"{ent}/detected",
                   rr.LineStrips2D(strips2d(uv2d[t, :, vi].numpy()), colors=[55, 200, 90]))
            rr.log(f"{ent}/reprojected",
                   rr.LineStrips2D(strips2d(proj[t, :, vi].numpy()), colors=[229, 72, 74]))
            w = d["conf"][t, :, vi] > 0.5
            rr.log(f"reproj_error/cam{c:03d}",
                   rr.Scalars(err[t, :, vi][w].mean().item() if w.any() else 0.0))

    # Pass 2: images, one sequential decode per camera. Reading a re-encoded H.264 forward
    # frame-by-frame is exact and fast; the per-frame seek that was here before re-decoded
    # from a keyframe every call and made this the whole script's bottleneck.
    for c in ov_cams:
        # decode position we need -> the log time it belongs to (accounting for the offset)
        want = {}
        for t in times:
            ts = t + int(offsets.get(c, 0))
            true_id = frames[ts] if 0 <= ts < T else frames[t]
            pos = pos_of[c].get(true_id)
            if pos is not None:
                want[pos] = t
        cap = cv2.VideoCapture(str(REPAIRED / f"cam-{c:03d}.mp4"))
        idx = 0
        while want:
            ok, img = cap.read()
            if not ok:
                break
            if idx in want:
                rr.set_time("frame", sequence=frames[want.pop(idx)])
                rr.log(f"world/cam{c:03d}/image",
                       rr.Image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).compress(jpeg_quality=75))
            idx += 1
        cap.release()

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
