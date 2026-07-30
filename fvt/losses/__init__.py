"""Losses for FVT. See `FVTCriterion` for the full objective."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.body_model import root_relative
from ..utils.geometry import axis_angle_to_rot6d


def _gt_rot6d(batch):
    go = axis_angle_to_rot6d(batch["global_orient"])                          # (B, W, 6)
    bp = axis_angle_to_rot6d(batch["body_pose"].reshape(*batch["body_pose"].shape[:-1], 21, 3))
    return go, bp                                                             # (B, W, 21, 6)


class FVTCriterion(nn.Module):
    """Total loss = supervised(fused) + w_view * supervised(per-view) + w_cv * consistency.

    The consistency term is the research contribution and the only term that
    survives without labels: it says the V views must agree on one world-space
    person, which is true by construction of a calibrated multi-camera rig.
    """

    def __init__(
        self,
        body_model,
        w_pose=1.0,
        w_betas=0.01,
        w_transl=1.0,
        w_j3d=1.0,
        w_j3d_rel=1.0,
        w_view=0.5,
        w_cv=1.0,
        cv_target="pairwise",
    ):
        super().__init__()
        self.bm = body_model
        self.w = dict(pose=w_pose, betas=w_betas, transl=w_transl, j3d=w_j3d, j3d_rel=w_j3d_rel)
        self.w_view, self.w_cv, self.cv_target = w_view, w_cv, cv_target

    def joints(self, p):
        """SMPL-X params dict -> world joints (..., 22, 3)."""
        return self.bm(p["global_orient"], p["body_pose"], p["betas"], p["transl"])

    def supervised(self, pred, batch, gt_j3d, expand_views=False):
        """Parameter + joint losses against the shared world-space ground truth."""
        go_gt, bp_gt = _gt_rot6d(batch)
        betas_gt, transl_gt = batch["betas"], batch["transl"]

        if expand_views:
            # GT is shared across views, so broadcast it onto the (B, V, W) grid
            V = pred["global_orient_6d"].shape[1]
            ex = lambda t: t.unsqueeze(1).expand(-1, V, *([-1] * (t.dim() - 1)))
            go_gt, bp_gt, betas_gt, transl_gt = ex(go_gt), ex(bp_gt), ex(betas_gt), ex(transl_gt)
            gt_j3d = ex(gt_j3d)

        pred_j3d = self.joints(pred)
        return {
            "pose": F.mse_loss(pred["global_orient_6d"], go_gt) + F.mse_loss(pred["body_pose_6d"], bp_gt),
            "betas": F.mse_loss(pred["betas"], betas_gt),
            "transl": F.l1_loss(pred["transl"], transl_gt),
            "j3d": F.l1_loss(pred_j3d, gt_j3d),                                        # absolute, world
            "j3d_rel": F.l1_loss(root_relative(pred_j3d), root_relative(gt_j3d)),      # articulation only
        }, pred_j3d

    def consistency(self, per_view_j3d, fused_j3d):
        """Cross-view disagreement in world space. No ground truth involved.

        per_view_j3d (B, V, W, J, 3), fused_j3d (B, W, J, 3).

        pairwise  — every view must agree with every other view. Symmetric, so no
                    view is privileged and there is no teacher to collapse onto.
        to_fused  — each view must agree with the (detached) fusion. Cheaper, but it
                    is distillation: if the fusion is wrong, it drags the views along.
        """
        if self.cv_target == "to_fused":
            tgt = fused_j3d.detach().unsqueeze(1)
            return F.l1_loss(per_view_j3d, tgt.expand_as(per_view_j3d))

        V = per_view_j3d.shape[1]
        if V < 2:
            return per_view_j3d.new_zeros(())
        loss, n = 0.0, 0
        for i in range(V):
            for j in range(i + 1, V):
                loss = loss + F.l1_loss(per_view_j3d[:, i], per_view_j3d[:, j])
                n += 1
        return loss / n

    def forward(self, out, batch):
        gt_j3d = self.joints({
            "global_orient": batch["global_orient"], "body_pose": batch["body_pose"],
            "betas": batch["betas"], "transl": batch["transl"],
        })

        sup, fused_j3d = self.supervised(out["fused"], batch, gt_j3d)
        total = sum(self.w[k] * v for k, v in sup.items())
        logs = {f"sup/{k}": v.detach() for k, v in sup.items()}

        if "per_view" in out:
            sup_v, pv_j3d = self.supervised(out["per_view"], batch, gt_j3d, expand_views=True)
            total = total + self.w_view * sum(self.w[k] * v for k, v in sup_v.items())
            logs.update({f"view/{k}": v.detach() for k, v in sup_v.items()})

            cv = self.consistency(pv_j3d, fused_j3d)
            total = total + self.w_cv * cv
            logs["cv/consistency"] = cv.detach()

        logs["total"] = total.detach()
        return total, logs
