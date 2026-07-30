#!/usr/bin/env python
"""Evaluate a trained FVT checkpoint, with view-dropout robustness.

    python scripts/eval.py outputs/fvt_cv/best.pt

Beyond the headline numbers this reports what happens when cameras are removed at
test time. A model that has genuinely learned to fuse should degrade gracefully from
4 views to 1; one that has merely memorised the rig will fall apart.
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.data.h36m_mv import CAMERAS, H36MMultiView
from fvt.losses import FVTCriterion
from fvt.models.fvt import FVT
from fvt.utils.body_model import BodyModel
from fvt.utils.metrics import cross_view_disagreement, g_mpjpe, mpjpe, pa_mpjpe


@torch.no_grad()
def run(model, crit, loader, device, keep=None):
    """keep: list of view indices to feed the model. None = all 4."""
    acc, n = {"mpjpe": 0.0, "pa_mpjpe": 0.0, "g_mpjpe": 0.0, "cv_disagree": 0.0}, 0
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        if keep is not None:
            idx = torch.tensor(keep, device=device)
            batch = {k: (v.index_select(1, idx) if torch.is_tensor(v) and v.dim() >= 2
                         and k in ("features", "bbx_xys", "cam_K", "cam_Rt") else v)
                     for k, v in batch.items()}

        out = model(batch)
        gt = crit.joints({k: batch[k] for k in ("global_orient", "body_pose", "betas", "transl")})
        pred = crit.joints(out["fused"])
        B, W, J, _ = pred.shape
        p, g = pred.reshape(B * W, J, 3), gt.reshape(B * W, J, 3)

        acc["mpjpe"] += mpjpe(p, g).item() * B
        acc["pa_mpjpe"] += pa_mpjpe(p, g).item() * B
        acc["g_mpjpe"] += g_mpjpe(p, g).item() * B

        pv = crit.joints(out["per_view"])
        V = pv.shape[1]
        acc["cv_disagree"] += cross_view_disagreement(
            pv.permute(1, 0, 2, 3, 4).reshape(V, -1, J, 3)).item() * B
        n += B
    return {k: v / max(n, 1) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--views", action="store_true", help="also sweep view subsets")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = OmegaConf.create(ck["cfg"])
    device = torch.device(cfg.device)

    test = H36MMultiView(cfg.data.root, "test", cfg.data.window, cfg.data.stride)
    loader = DataLoader(test, cfg.data.batch_size, shuffle=False, num_workers=0)

    model = FVT(**cfg.model).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    crit = FVTCriterion(BodyModel(cfg.body_model.path).to(device), **cfg.loss).to(device)

    print(f"{args.ckpt}  (epoch {ck['epoch']}, {len(test)} test windows, subjects {test.subjects})\n")

    m = run(model, crit, loader, device)
    print("all 4 views")
    print(f"  MPJPE          {m['mpjpe']:7.1f} mm   (root-relative, Protocol-1)")
    print(f"  PA-MPJPE       {m['pa_mpjpe']:7.1f} mm   (Procrustes, Protocol-2)")
    print(f"  G-MPJPE        {m['g_mpjpe']:7.1f} mm   (absolute world position)")
    print(f"  cross-view disagreement {m['cv_disagree']:.1f} mm")

    if args.views:
        print("\nview dropout — how much does each camera actually contribute?")
        for k in (3, 2, 1):
            best = min(combinations(range(4), k),
                       key=lambda c: run(model, crit, loader, device, list(c))["mpjpe"])
            r = run(model, crit, loader, device, list(best))
            cams = ", ".join(CAMERAS[i][-4:] for i in best)
            print(f"  {k} view(s) [{cams}]:  MPJPE {r['mpjpe']:6.1f}  G-MPJPE {r['g_mpjpe']:7.1f} mm")


if __name__ == "__main__":
    main()
