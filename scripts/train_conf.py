#!/usr/bin/env python
"""Does temporal context actually help detect a corrupted view?  — the decisive ablation.

Trains ConfNet to predict per-(view, joint) confidence for a differentiable DLT, on 2D
synthesised from real H36M ground truth and real calibration, and compares:

    uniform        plain DLT. no confidence.                          (the floor)
    oracle-sigma   knows the true noise of each (view, joint).        (the ceiling)
    ConfNet -T     learned confidence, single-frame cross-view only.  (prior work's setting)
    ConfNet +T     learned confidence, with temporal attention.       (the thesis)

If +T does not beat -T, temporal context adds nothing and the thesis is dead. Needs no
images and no new data, so it can be run before committing to acquiring either.

    python scripts/train_conf.py            # both, ~10 min on a 3090
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.data.h36m_mv import H36MMultiView
from fvt.models.confidence import ConfNet
from fvt.utils.body_model import BodyModel
from fvt.utils.camera import project_world, projection_matrix, triangulate_dlt

ROOT = "/home/imlab/gvhmr/inputs/H36M/hmr4d_support"
BM_PATH = "/home/imlab/gvhmr/inputs/checkpoints/body_models"
dev = torch.device("cuda")

CLEAN_PX = 5.0     # a good 2D detector on H36M
BAD_PX = 40.0      # an occluded joint: the detector still fires, it is just wrong


def corrupt(uv_clean, gen):
    """Realistic occlusion: in ONE view, a contiguous stretch of frames has a random
    subset of joints wrecked. Contiguous in time is what makes this a temporal problem
    — i.i.d. per-frame corruption would be detectable from a single frame, and the
    ablation would be rigged in favour of the answer we want.

    Returns the corrupted 2D and the true per-(view, joint, frame) sigma.
    """
    B, V, W, J, _ = uv_clean.shape
    sigma = uv_clean.new_full((B, V, W, J), CLEAN_PX)

    v = torch.randint(0, V, (B,), generator=gen, device=dev)              # which view fails
    t0 = torch.randint(0, W, (B,), generator=gen, device=dev)             # when it starts
    dur = torch.randint(W // 4, W + 1, (B,), generator=gen, device=dev)   # for how long
    t = torch.arange(W, device=dev)[None]
    active = (t >= t0[:, None]) & (t < (t0 + dur)[:, None])               # (B, W)

    # which joints go: a random half-ish, different every sample
    jmask = torch.rand(B, J, generator=gen, device=dev) < 0.5             # (B, J)

    bad = active[:, :, None] & jmask[:, None, :]                          # (B, W, J)
    sigma[torch.arange(B, device=dev), v] = torch.where(
        bad, torch.full_like(sigma[:, 0], BAD_PX), sigma[:, 0]
    )

    noise = torch.randn(uv_clean.shape, generator=gen, device=dev) * sigma[..., None]
    return uv_clean + noise, sigma


def mm(a, b):
    return (a - b).norm(dim=-1).mean().item() * 1000


def batch_2d(batch, bm, gen):
    X = bm(batch["global_orient"], batch["body_pose"], batch["betas"], batch["transl"])
    K, Rt = batch["cam_K"], batch["cam_Rt"]
    uv_clean = project_world(X[:, None], K[:, :, None], Rt[:, :, None])   # (B,V,W,J,2)
    uv, sigma = corrupt(uv_clean, gen)
    return X, uv, sigma, K, Rt


def tri(uv, K, Rt, w=None):
    B, V, W, J, _ = uv.shape
    P = projection_matrix(K, Rt)[:, None, None].expand(B, W, J, V, 3, 4)
    return triangulate_dlt(uv.permute(0, 2, 3, 1, 4), P,
                           None if w is None else w.permute(0, 2, 3, 1))


@torch.no_grad()
def evaluate(model, loader, bm, seed=1234):
    gen = torch.Generator(device=dev).manual_seed(seed)     # same corruption for every method
    acc = {"uniform": 0.0, "oracle": 0.0, "model": 0.0}
    n = 0
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
        X, uv, sigma, K, Rt = batch_2d(b, bm, gen)
        B = X.shape[0]
        acc["uniform"] += mm(tri(uv, K, Rt), X) * B
        acc["oracle"] += mm(tri(uv, K, Rt, 1.0 / sigma), X) * B
        if model is not None:
            acc["model"] += mm(model(uv, K, Rt)[0], X) * B
        n += B
    return {k: v / n for k, v in acc.items()}


def train_one(temporal, train_loader, test_loader, bm, epochs, lr):
    tag = "+T (temporal)" if temporal else "-T (single-frame)"
    model = ConfNet(temporal=temporal).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs * len(train_loader))
    gen = torch.Generator(device=dev).manual_seed(0)

    print(f"\n--- ConfNet {tag} | {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params")
    t0 = time.time()
    for ep in range(epochs):
        for b in train_loader:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}
            X, uv, _, K, Rt = batch_2d(b, bm, gen)
            X_hat, _ = model(uv, K, Rt)
            loss = (X_hat - X).norm(dim=-1).mean()          # MPJPE, straight through the DLT

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        m = evaluate(model, test_loader, bm)
        print(f"  ep {ep:2d}  test MPJPE {m['model']:6.1f} mm   "
              f"(uniform {m['uniform']:.1f} | oracle {m['oracle']:.1f})  [{time.time() - t0:.0f}s]")
    return model, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(0)
    bm = BodyModel(BM_PATH).to(dev)
    tr = H36MMultiView(ROOT, "train", window=16, stride=16)
    te = H36MMultiView(ROOT, "test", window=16, stride=16)
    train_loader = DataLoader(tr, args.batch, shuffle=True, num_workers=0, drop_last=True)
    test_loader = DataLoader(te, args.batch, shuffle=False, num_workers=0)
    print(f"train {len(tr)} windows | test {len(te)} windows")
    print(f"corruption: one view, a contiguous stretch of frames, ~half its joints at {BAD_PX:.0f} px "
          f"(everything else at {CLEAN_PX:.0f} px)")

    base = evaluate(None, test_loader, bm)
    print(f"\nno learning:  uniform DLT {base['uniform']:.1f} mm   |   oracle-sigma {base['oracle']:.1f} mm")

    _, m_no = train_one(False, train_loader, test_loader, bm, args.epochs, args.lr)
    _, m_yes = train_one(True, train_loader, test_loader, bm, args.epochs, args.lr)

    print("\n" + "=" * 66)
    print(f"{'method':<28} {'MPJPE':>9}   {'vs uniform':>11}")
    print("-" * 66)
    print(f"{'uniform DLT (no confidence)':<28} {base['uniform']:8.1f} mm {'—':>11}")
    print(f"{'ConfNet -T (single-frame)':<28} {m_no['model']:8.1f} mm "
          f"{(base['uniform'] - m_no['model']) / base['uniform'] * 100:10.1f}%")
    print(f"{'ConfNet +T (temporal)':<28} {m_yes['model']:8.1f} mm "
          f"{(base['uniform'] - m_yes['model']) / base['uniform'] * 100:10.1f}%")
    print(f"{'oracle-sigma (ceiling)':<28} {base['oracle']:8.1f} mm "
          f"{(base['uniform'] - base['oracle']) / base['uniform'] * 100:10.1f}%")
    print("=" * 66)

    gap = m_no["model"] - m_yes["model"]
    closed = (base["uniform"] - m_yes["model"]) / (base["uniform"] - base["oracle"]) * 100
    print(f"\ntemporal attention is worth {gap:+.1f} mm over the single-frame model.")
    print(f"+T closes {closed:.0f}% of the uniform-to-oracle gap.")
    print("\nThis is the thesis, tested: if the gap above is ~0, temporal context adds nothing")
    print("and the contribution has to be re-scoped. If it is clearly positive, the only")
    print("remaining question is whether it survives on real 2D detections instead of synthetic.")


if __name__ == "__main__":
    main()
