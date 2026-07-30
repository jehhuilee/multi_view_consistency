"""Load SAORI 2D keypoints ALIGNED by true frame id across views.

The one invariant multi-view triangulation depends on: entry t of every view is the SAME
instant. SAORI breaks this by construction — the repair dropped a different set of frames
in each view, so view A has 1722 decoded frames and view B has 1660, and naively taking
[:T] of each pairs frame t of A with a LATER instant of B. That mis-pairing is exactly what
produced a 459px "bad camera" that was not bad at all.

The burned-in counter gave every frame its true id (see saori_check_sync.py), carried in
pose2d.pt as `frame_ids`. This aligns all views on the intersection of those ids, so column
t is one shared instant everywhere. Everything downstream must load through here.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")


def load_aligned(
    pose_file: str = "pose2d.pt",
    calib_file: str = "calib.pt",
    min_views: int = 2,
    offsets_file: str | None = "time_offsets.pt",
):
    """Return frame-aligned 2D and the matching calibration.

    Only cameras present in BOTH the 2D file and the calibration are kept, and only frames
    present in ALL of those cameras — so the returned tensors are dense and every column is
    a real shared instant.

    Returns dict with:
        cams      list[int]                 kept camera ids, in tensor order
        frames    LongTensor (T,)           the true frame ids of each column
        uv        Tensor (T, J, V, 2)       pixels
        conf      Tensor (T, J, V)
        cam_K     (V,3,3)  cam_Rt (V,4,4)  dist (V,)
    """
    pose = torch.load(OUT / pose_file, map_location="cpu")
    calib = torch.load(OUT / calib_file, map_location="cpu")
    views = pose["views"]
    cal_ids = calib["cam_ids"].tolist()

    cams = sorted(c for c in views if c in cal_ids and "frame_ids" in views[c])
    if len(cams) < min_views:
        raise ValueError(f"only {len(cams)} usable cameras, need >= {min_views}")

    # frames present in every kept view
    common = set(views[cams[0]]["frame_ids"].tolist())
    for c in cams[1:]:
        common &= set(views[c]["frame_ids"].tolist())
    frames = torch.tensor(sorted(common))
    T = len(frames)

    J = views[cams[0]]["kp2d"].shape[1]
    V = len(cams)
    uv = torch.zeros(T, J, V, 2)
    conf = torch.zeros(T, J, V)

    for vi, c in enumerate(cams):
        fid = views[c]["frame_ids"]
        kp = views[c]["kp2d"]
        # map true id -> row index in this view, then gather the common frames in order
        pos = {int(f): i for i, f in enumerate(fid.tolist())}
        idx = torch.tensor([pos[int(f)] for f in frames])
        uv[:, :, vi] = kp[idx, :, :2]
        conf[:, :, vi] = kp[idx, :, 2]

    # Some damaged views have a constant temporal offset: the burned-in counter was
    # mis-OCR'd during sync detection, so their frame_ids are wrong by a fixed number of
    # frames and their 2D lands on a different instant than everyone else's. saori_align_time.py
    # recovers each view's offset from the reconstruction itself; apply it here, masking the
    # frames that shift out of range (rather than wrapping them onto garbage).
    offsets = {}
    if offsets_file and (OUT / offsets_file).exists():
        offsets = torch.load(OUT / offsets_file, map_location="cpu").get("offsets", {})
    for vi, c in enumerate(cams):
        sh = int(offsets.get(c, 0))
        if sh == 0:
            continue
        u = torch.zeros_like(uv[:, :, vi])
        cf = torch.zeros_like(conf[:, :, vi])
        src = torch.arange(T) + sh
        ok = (src >= 0) & (src < T)
        u[ok] = uv[src[ok], :, vi]
        cf[ok] = conf[src[ok], :, vi]
        uv[:, :, vi] = u
        conf[:, :, vi] = cf

    rows = [cal_ids.index(c) for c in cams]
    return {
        "cams": cams,
        "frames": frames,
        "uv": uv,
        "conf": conf,
        "cam_K": calib["cam_K"][rows],
        "cam_Rt": calib["cam_Rt"][rows],
        "dist": calib["dist"][rows],
    }
