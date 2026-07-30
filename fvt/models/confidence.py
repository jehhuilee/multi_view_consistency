"""ConfNet — the Path A contribution, in its smallest testable form.

Learnable Triangulation predicts a per-(view, joint) confidence from a single frame and
feeds it to a differentiable DLT. The thesis is that *temporal* context makes that
confidence much better, because a corrupted view is easiest to spot by how it disagrees
with its own recent past. This module is that claim, and nothing else:

    2D keypoints (V, W, J, 2) + calibration
        -> [view-private temporal attention]      <- the part under test
        -> [cross-view attention]
        -> confidence (V, W, J)
        -> differentiable weighted DLT
        -> 3D (W, J, 3)

`temporal=False` removes only the temporal attention, leaving a single-frame cross-view
model. That is the ablation the whole hypothesis rests on: if the two score the same,
temporal context adds nothing and the thesis is dead.

Note the model never sees an image. It sees 2D points, so it cannot tell a corrupted
joint from a real one by appearance — it can only use geometry (do the rays meet?) and
time (did this view just jump?). That is the honest setting for the claim.
"""

import torch
import torch.nn as nn

from ..models.fvt import camera_tokens
from ..utils.camera import projection_matrix, triangulate_dlt


class ConfBlock(nn.Module):
    def __init__(self, d, heads, temporal=True, dropout=0.0):
        super().__init__()
        self.temporal = temporal
        self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.view = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        if temporal:
            self.n1 = nn.LayerNorm(d)
            self.time = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(self, x):                                      # (B, V, W, C)
        B, V, W, C = x.shape
        if self.temporal:
            h = self.n1(x).reshape(B * V, W, C)
            x = x + self.time(h, h, h, need_weights=False)[0].reshape(B, V, W, C)

        h = self.n2(x).permute(0, 2, 1, 3).reshape(B * W, V, C)
        h = self.view(h, h, h, need_weights=False)[0]
        x = x + h.reshape(B, W, V, C).permute(0, 2, 1, 3)
        return x + self.mlp(self.n3(x))


class ConfNet(nn.Module):
    def __init__(self, num_joints=22, d_model=256, depth=4, heads=8,
                 max_frames=256, temporal=True, dropout=0.0):
        super().__init__()
        self.temporal = temporal
        self.J = num_joints
        self.inp = nn.Linear(num_joints * 2, d_model)
        self.cam_emb = nn.Sequential(nn.Linear(13, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.time_pos = nn.Parameter(torch.zeros(1, 1, max_frames, d_model))
        nn.init.trunc_normal_(self.time_pos, std=0.02)

        self.blocks = nn.ModuleList(
            [ConfBlock(d_model, heads, temporal, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_joints)

        # start every view equally trusted: weight = softplus(0) = 0.69 for all of them,
        # so the model begins at plain uniform DLT and can only improve from there
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, uv, K, Rt):
        """uv (B, V, W, J, 2) pixels, K (B, V, 3, 3), Rt (B, V, 4, 4).
        Returns 3D (B, W, J, 3) and the confidence (B, V, W, J) it used."""
        B, V, W, J, _ = uv.shape

        # pixels are meaningless without K — feed the model the viewing rays instead
        fx, fy = K[..., 0, 0, None, None], K[..., 1, 1, None, None]
        cx, cy = K[..., 0, 2, None, None], K[..., 1, 2, None, None]
        rays = torch.stack([(uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy], dim=-1)

        x = self.inp(rays.reshape(B, V, W, J * 2))
        x = x + self.cam_emb(camera_tokens(K, Rt))[:, :, None]
        if self.temporal:
            x = x + self.time_pos[:, :, :W]

        for blk in self.blocks:
            x = blk(x)
        conf = nn.functional.softplus(self.head(self.norm(x)))          # (B, V, W, J) >= 0

        P = projection_matrix(K, Rt)[:, None, None].expand(B, W, J, V, 3, 4)
        X = triangulate_dlt(uv.permute(0, 2, 3, 1, 4), P, conf.permute(0, 2, 3, 1))
        return X, conf
