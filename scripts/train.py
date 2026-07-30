#!/usr/bin/env python
"""Train FVT on multi-view H36M.

    python scripts/train.py                              # baseline
    python scripts/train.py loss.w_cv=0.0 exp_name=no_cv # consistency ablation
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fvt.data.h36m_mv import H36MMultiView
from fvt.losses import FVTCriterion
from fvt.models.fvt import FVT
from fvt.utils.body_model import BodyModel
from fvt.utils.metrics import cross_view_disagreement, g_mpjpe, mpjpe, pa_mpjpe


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, crit, loader, device):
    """Fused metrics, plus the single-view numbers the fusion has to beat.

    view_mpjpe is what the model recovers from ONE camera in isolation, averaged over
    the 4. Comparing it against the fused mpjpe is the whole point of the method: if
    fusion is not clearly better than the average single view, the cross-view
    machinery is not earning its keep.
    """
    model.eval()
    acc = {"mpjpe": 0.0, "pa_mpjpe": 0.0, "g_mpjpe": 0.0,
           "view_mpjpe": 0.0, "view_g_mpjpe": 0.0, "cv_disagree": 0.0}
    n = 0
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch)

        gt = crit.joints({k: batch[k] for k in ("global_orient", "body_pose", "betas", "transl")})
        pred = crit.joints(out["fused"])
        B, W, J, _ = pred.shape

        p, g = pred.reshape(B * W, J, 3), gt.reshape(B * W, J, 3)
        acc["mpjpe"] += mpjpe(p, g).item() * B
        acc["pa_mpjpe"] += pa_mpjpe(p, g).item() * B
        acc["g_mpjpe"] += g_mpjpe(p, g).item() * B

        pv = crit.joints(out["per_view"])                        # (B, V, W, J, 3)
        V = pv.shape[1]
        gv = gt.unsqueeze(1).expand_as(pv)
        acc["view_mpjpe"] += mpjpe(pv.reshape(-1, J, 3), gv.reshape(-1, J, 3)).item() * B
        acc["view_g_mpjpe"] += g_mpjpe(pv.reshape(-1, J, 3), gv.reshape(-1, J, 3)).item() * B

        pv = pv.permute(1, 0, 2, 3, 4).reshape(V, -1, J, 3)
        acc["cv_disagree"] += cross_view_disagreement(pv).item() * B
        n += B

    model.train()
    return {k: v / max(n, 1) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fvt_h36m.yaml")
    args, overrides = ap.parse_known_args()

    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    out_dir = Path(cfg.out_dir) / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")
    writer = SummaryWriter(out_dir / "tb")
    print(OmegaConf.to_yaml(cfg))

    print("loading H36M (~3 GB into RAM, takes a minute the first time)...")
    train_set = H36MMultiView(cfg.data.root, "train", cfg.data.window, cfg.data.stride)
    test_set = H36MMultiView(cfg.data.root, "test", cfg.data.window, cfg.data.stride)
    print(f"train {len(train_set)} windows ({train_set.subjects}) | test {len(test_set)} ({test_set.subjects})")

    train_loader = DataLoader(train_set, cfg.data.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, cfg.data.batch_size, shuffle=False,
                             num_workers=cfg.data.num_workers, pin_memory=True)

    t_mean, t_std = train_set.transl_stats()
    print(f"world transl  mean {t_mean.numpy().round(3)}  std {t_std.numpy().round(3)}")

    model = FVT(**cfg.model, transl_mean=t_mean, transl_std=t_std).to(device)
    body_model = BodyModel(cfg.body_model.path).to(device)
    crit = FVTCriterion(body_model, **cfg.loss).to(device)
    print(f"FVT params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    total_steps = cfg.train.epochs * len(train_loader)
    warmup = cfg.train.warmup_steps

    def lr_at(step):
        if step < warmup:
            return step / max(warmup, 1)
        p = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp)

    step, best, t0 = 0, float("inf"), time.time()
    for epoch in range(cfg.train.epochs):
        for batch in train_loader:
            batch = to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=cfg.train.amp):
                loss, logs = crit(model(batch), batch)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            if step % cfg.train.log_every == 0:
                for k, v in logs.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                print(f"ep {epoch:3d} step {step:6d}  loss {logs['total']:.4f}  "
                      f"j3d {logs['sup/j3d']:.4f}  cv {logs.get('cv/consistency', 0):.4f}  "
                      f"[{time.time() - t0:.0f}s]")

        if (epoch + 1) % cfg.train.eval_every == 0 or epoch == cfg.train.epochs - 1:
            m = evaluate(model, crit, test_loader, device)
            for k, v in m.items():
                writer.add_scalar(f"test/{k}", v, step)
            print(f"\n[eval ep {epoch}]  fused: MPJPE {m['mpjpe']:.1f}  PA {m['pa_mpjpe']:.1f}  "
                  f"G-MPJPE {m['g_mpjpe']:.1f}   |   single-view: MPJPE {m['view_mpjpe']:.1f}  "
                  f"G-MPJPE {m['view_g_mpjpe']:.1f}   |   disagree {m['cv_disagree']:.1f}  (mm)\n")

            if m["mpjpe"] < best:
                best = m["mpjpe"]
                torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_container(cfg),
                            "epoch": epoch, "metrics": m}, out_dir / "best.pt")
                print(f"  -> new best, saved to {out_dir / 'best.pt'}")

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min | best MPJPE {best:.1f} mm")
    writer.close()


if __name__ == "__main__":
    main()
