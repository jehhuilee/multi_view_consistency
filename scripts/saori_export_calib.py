"""SAORI: COLMAP sparse model -> the K/Rt convention the rest of this repo uses.

COLMAP writes world-to-camera as a quaternion + translation, and SIMPLE_RADIAL intrinsics
(f, cx, cy, k) where k is a one-parameter radial distortion. fvt/utils/camera.py wants
K (3,3) and Rt (4,4) world-to-camera, and assumes a pinhole model — so the distortion has
to be undone on the 2D points before they are triangulated, not folded into K.

Output: outputs/saori/calib.pt
    cam_K   (32,3,3)   cam_Rt  (32,4,4)   world->cam
    dist    (32,)      SIMPLE_RADIAL k, for undistort_points()
    cam_ids (32,)      camera number (1..32), row-aligned with the tensors

Scale is arbitrary: SfM recovers geometry only up to a similarity transform. Shape is
correct, metres are not, until a known length is supplied.

Run:  python scripts/saori_export_calib.py
"""

import struct
import sys
from pathlib import Path

import numpy as np
import torch

SPARSE = Path("/home/imlab/FVT_pose_estimation/outputs/saori/colmap/sparse")
OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")


def pick_model() -> Path:
    """The model with the most registered images. '999' is the bundle-adjusted one, so it
    wins ties — the exporter must never silently export the pre-refinement model."""
    cands = [p for p in SPARSE.iterdir() if p.is_dir() and (p / "images.bin").exists()]
    if not cands:
        raise FileNotFoundError(f"no COLMAP model under {SPARSE}")

    def n_images(p: Path) -> int:
        with open(p / "images.bin", "rb") as f:
            return struct.unpack("<Q", f.read(8))[0]

    return max(cands, key=lambda p: (n_images(p), p.name == "999"))


def _read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def read_cameras(path: Path) -> dict:
    """camera_id -> (model_id, w, h, params)."""
    cams = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "<Q")[0]):
            cam_id, model_id, w, h = _read(f, "<iiQQ")
            # SIMPLE_PINHOLE=0(3), PINHOLE=1(4), SIMPLE_RADIAL=2(4), RADIAL=3(5)
            n_params = {0: 3, 1: 4, 2: 4, 3: 5}[model_id]
            params = _read(f, "<" + "d" * n_params)
            cams[cam_id] = (model_id, w, h, np.array(params))
    return cams


def read_images(path: Path) -> dict:
    """image_name -> (R world->cam, t, camera_id)."""
    imgs = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "<Q")[0]):
            _, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "<idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n_pts = _read(f, "<Q")[0]
            f.read(24 * n_pts)  # skip 2D points

            w, x, y, z = qw, qx, qy, qz
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            imgs[name.decode()] = (R, np.array([tx, ty, tz]), cam_id)
    return imgs


def undistort_points(uv: torch.Tensor, K: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Invert SIMPLE_RADIAL, so the points can be used with a pinhole projection matrix.

    Forward model:  x_d = x_n * (1 + k*r^2),  r^2 = |x_n|^2,  then u = f*x_d + c.
    We need x_n from x_d, which has no closed form, so iterate — 5 rounds is plenty at
    the distortion magnitudes SfM recovers here.

    uv: (..., V, 2) pixels    K: (V,3,3)    k: (V,)    ->  (..., V, 2) pixels, pinhole
    """
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    cx, cy = K[:, 0, 2], K[:, 1, 2]

    xd = torch.stack([(uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy], dim=-1)
    xn = xd.clone()
    for _ in range(5):
        r2 = (xn * xn).sum(-1, keepdim=True)
        xn = xd / (1 + k[..., None] * r2)

    return torch.stack([xn[..., 0] * fx + cx, xn[..., 1] * fy + cy], dim=-1)


def main() -> int:
    model = pick_model()
    cameras = read_cameras(model / "cameras.bin")
    images = read_images(model / "images.bin")
    print(f"COLMAP model: {model.name}  ({len(cameras)} camera block(s), {len(images)} images)")

    Ks, Rts, dists, ids = [], [], [], []
    for cam in range(1, 33):
        name = f"cam{cam:03d}.png"
        if name not in images:
            print(f"  cam{cam:03d}  NOT REGISTERED — dropped")
            continue

        R, t, cam_id = images[name]
        model_id, w, h, p = cameras[cam_id]
        if model_id != 2:
            raise RuntimeError(f"expected SIMPLE_RADIAL, got model_id={model_id}")
        f_, cx, cy, k = p

        K = np.array([[f_, 0, cx], [0, f_, cy], [0, 0, 1]])
        Rt = np.eye(4)
        Rt[:3, :3], Rt[:3, 3] = R, t

        Ks.append(K)
        Rts.append(Rt)
        dists.append(k)
        ids.append(cam)

    calib = {
        "cam_K": torch.tensor(np.stack(Ks), dtype=torch.float32),
        "cam_Rt": torch.tensor(np.stack(Rts), dtype=torch.float32),
        "dist": torch.tensor(np.array(dists), dtype=torch.float32),
        "cam_ids": torch.tensor(ids, dtype=torch.long),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(calib, OUT / "calib.pt")

    K, Rt, d = calib["cam_K"], calib["cam_Rt"], calib["dist"]
    print(f"\nexported {len(ids)} cameras -> {OUT / 'calib.pt'}")
    print(f"  focal length : {K[:, 0, 0].min():.0f} .. {K[:, 0, 0].max():.0f} px")
    print(f"  distortion k : {d.min():+.4f} .. {d.max():+.4f}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fvt.utils.camera import camera_center

    C = camera_center(Rt)
    r = (C - C.mean(0)).norm(dim=-1)
    print(f"  rig radius   : {r.mean():.2f} +- {r.std():.2f} (arbitrary units)")
    print("\nNOTE: scale is arbitrary (SfM gauge freedom). Shape is metric-correct, size is not.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
