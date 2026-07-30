"""Render the reconstructed 3D pose itself — the actual deliverable.

The overlay images prove the 3D is correct (it reprojects onto the person in every view).
This shows the 3D as 3D: the skeleton in world space, and what the spatio-temporal terms
did to it. Two things are made visible:

  1. A rotating view of one frame, so the reconstruction reads as a 3D body, not a 2D guess.
  2. baseline vs refined side by side, plotting one fast joint's trajectory over time — the
     baseline is the per-frame triangulation (Learnable-Triangulation-style), the refined
     adds temporal + bone consistency. The refined curve is the same motion with the
     per-frame jitter removed, which is exactly what "temporal consistency" buys.

Outputs PNGs under outputs/saori/viz3d/. Matplotlib only (Agg), no GUI.

Run:  python scripts/saori_render3d.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
VIZ = OUT / "viz3d"

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12), (0, 5), (0, 6),
]
NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]


def orient(X: torch.Tensor) -> np.ndarray:
    """World is up-to-scale and arbitrarily oriented; put the person feet-down, facing us,
    so the plots are readable. Rotate so the mean hip->shoulder axis is +Z (up)."""
    X = X.clone()
    up = (X[:, [5, 6]].mean(1) - X[:, [11, 12]].mean(1)).mean(0)
    up = up / up.norm()
    z = torch.tensor([0.0, 0.0, 1.0])
    v = torch.cross(up, z, dim=0)
    s, c = v.norm(), (up @ z)
    if s > 1e-6:
        vx = torch.tensor([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = torch.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
        X = X @ R.T
    return X.numpy()


def draw_skel(ax, P, color, alpha=1.0, lw=2):
    for a, b in SKELETON:
        ax.plot(*[[P[a, i], P[b, i]] for i in range(3)], color=color, alpha=alpha, lw=lw)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=color, s=12, alpha=alpha)


def set_equal(ax, P):
    c = P.mean(0)
    r = (P - c).ptp(0).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def main() -> int:
    VIZ.mkdir(parents=True, exist_ok=True)
    ref = torch.load(OUT / "pose3d_refined.pt", map_location="cpu")["X"]
    base = torch.load(OUT / "pose3d_baseline.pt", map_location="cpu")["X"]
    Xr, Xb = orient(ref), orient(base)
    T = Xr.shape[0]

    # --- 1. rotating view of one frame: this is a real 3D body --------------------
    t = 700
    fig = plt.figure(figsize=(16, 4.2))
    for i, az in enumerate((-75, -20, 35, 90)):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        draw_skel(ax, Xr[t], "#e5484d")
        set_equal(ax, Xr[t])
        ax.view_init(elev=12, azim=az)
        ax.set_title(f"azim {az}°", color="#888", fontsize=10)
    fig.suptitle(f"복원된 3D 포즈 — frame {t}, 여러 각도에서 (같은 3D를 회전)", fontsize=13)
    fig.tight_layout()
    fig.savefig(VIZ / "pose3d_rotate.png", dpi=110, facecolor="white")
    plt.close(fig)
    print(f"wrote pose3d_rotate.png")

    # --- 2. temporal consistency: baseline vs refined trajectory ------------------
    # right wrist (index 10) is the fastest joint — where jitter is most visible
    j, jn = 10, NAMES[10]
    win = slice(400, 520)  # a 4-second window
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    axis_names = ["X", "Y", "Z"]
    tt = np.arange(win.start, win.stop) / 29.97
    for a in range(3):
        axes[a].plot(tt, Xb[win, j, a], color="#9aa", lw=2.4, label="baseline (per-frame 삼각측량)")
        axes[a].plot(tt, Xr[win, j, a], color="#e5484d", lw=1.6, label="refined (시공간 일관성)")
        axes[a].set_ylabel(f"{axis_names[a]}", rotation=0, labelpad=14)
        axes[a].grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=10)
    axes[-1].set_xlabel("시간 (초)")
    # jitter numbers
    def jit(X):
        acc = (X[2:] - 2 * X[1:-1] + X[:-2]) * (29.97 ** 2)
        return np.linalg.norm(acc, axis=-1).mean()
    fig.suptitle(
        f"시간적 일관성의 효과 — {jn} 궤적  |  지터(가속도): "
        f"baseline {jit(Xb):.1f} → refined {jit(Xr):.1f}  ({(1-jit(Xr)/jit(Xb))*100:.0f}% 감소)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(VIZ / "temporal_consistency.png", dpi=110, facecolor="white")
    plt.close(fig)
    print("wrote temporal_consistency.png")

    # --- 3. a strip of frames: the motion, as 3D --------------------------------
    fig = plt.figure(figsize=(16, 3.6))
    ts = np.linspace(300, 1400, 6).astype(int)
    for i, tf in enumerate(ts):
        ax = fig.add_subplot(1, 6, i + 1, projection="3d")
        draw_skel(ax, Xr[tf], "#e5484d")
        set_equal(ax, Xr[tf])
        ax.view_init(elev=10, azim=-60)
        ax.set_title(f"frame {tf}", color="#888", fontsize=9)
    fig.suptitle("동작 시퀀스 — 복원된 3D 스켈레톤 (54초 중 6개 프레임)", fontsize=13)
    fig.tight_layout()
    fig.savefig(VIZ / "motion_strip.png", dpi=110, facecolor="white")
    plt.close(fig)
    print("wrote motion_strip.png")

    print(f"\n3 renders -> {VIZ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
