"""FVT — Fusion View Transformer.

Factorised spatio-temporal attention over a (V views x W frames) token grid:

    token[v,t] = proj(vit_feat[v,t]) + cam_emb[v] + bbox_emb[v,t] + time_pos[t]

    view_depth x [ temporal self-attn (within a view, across t) | FFN ]   <- view-private
      per-view head -> world pose from view v ALONE   (V independent predictions)

    fuse_depth x [ temporal self-attn | cross-view self-attn (across v) | FFN ]
      fused head    -> world pose from all views      (the actual output)

The split is load-bearing, not cosmetic. The per-view head must read a representation
that has never attended to another view; otherwise the V predictions agree trivially,
the consistency loss measures nothing, and the "single-view" baseline is secretly a
multi-view number. tools/smoke_test.py asserts the privacy property directly.

Everything is predicted in *world* coordinates, so the V per-view predictions are
directly comparable to each other. Their disagreement is the cross-view consistency
signal (see fvt/losses/) and needs no ground truth.

The camera embedding is what makes this possible: a view's ViT feature is
camera-local, and the only way the model can lift it to world space is if it knows
where that camera is. Feed it R_c2w and the camera centre and cross-view attention
can learn to triangulate the bbox rays implicitly.
"""

import torch
import torch.nn as nn

from ..utils.geometry import matrix_to_rot6d, rot6d_to_axis_angle

NUM_BODY_JOINTS = 21  # SMPL-X body_pose = 21 joints x 3 (pelvis is global_orient)


def camera_tokens(cam_K, cam_Rt):
    """Geometry descriptor per view, invariant to image resolution.

    cam_K (B, V, 3, 3), cam_Rt (B, V, 4, 4) world->cam. Returns (B, V, 13).
    """
    R_w2c, t_w2c = cam_Rt[..., :3, :3], cam_Rt[..., :3, 3]
    R_c2w = R_w2c.transpose(-1, -2)
    centre = -(R_c2w @ t_w2c[..., None])[..., 0]          # camera centre in world (B, V, 3)

    fx, fy = cam_K[..., 0, 0], cam_K[..., 1, 1]
    cx, cy = cam_K[..., 0, 2], cam_K[..., 1, 2]
    intr = torch.stack([fx.log(), fy.log(), cx / fx, cy / fy], dim=-1)   # (B, V, 4)

    return torch.cat([matrix_to_rot6d(R_c2w), centre, intr], dim=-1)     # (B, V, 13)


def bbox_rays(bbx_xys, cam_K):
    """Person bbox expressed as a normalised camera ray, not as pixels.

    bbx_xys (B, V, W, 3) = (centre_x, centre_y, size) in full-image pixels.
    cam_K   (B, V, 3, 3). Returns (B, V, W, 3).

    Pixels are meaningless without K; (x - cx)/fx is the actual viewing direction,
    and size/fx is inversely proportional to depth. This is the geometric quantity
    the model needs to reason about where the person is in 3D.
    """
    fx, fy = cam_K[..., 0, 0, None], cam_K[..., 1, 1, None]
    cx, cy = cam_K[..., 0, 2, None], cam_K[..., 1, 2, None]
    x = (bbx_xys[..., 0] - cx) / fx
    y = (bbx_xys[..., 1] - cy) / fy
    s = bbx_xys[..., 2] / fx
    return torch.stack([x, y, s], dim=-1)


class Block(nn.Module):
    """Temporal attention, optionally cross-view attention, then FFN. Pre-norm residuals.

    `cross_view=False` gives a *view-private* block: it mixes information along time
    within a single camera and never looks at the others. Stacking those first is what
    makes a per-view prediction genuinely per-view.
    """

    def __init__(self, d, heads, mlp_ratio=4.0, dropout=0.0, cross_view=True):
        super().__init__()
        self.cross_view = cross_view
        self.n1, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.temporal = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        if cross_view:
            self.n2 = nn.LayerNorm(d)
            self.view = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d, int(d * mlp_ratio)), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d * mlp_ratio), d), nn.Dropout(dropout),
        )

    def forward(self, x):
        B, V, W, C = x.shape

        h = self.n1(x).reshape(B * V, W, C)                       # attend across time, per view
        x = x + self.temporal(h, h, h, need_weights=False)[0].reshape(B, V, W, C)

        if self.cross_view:
            h = self.n2(x).permute(0, 2, 1, 3).reshape(B * W, V, C)   # across views, per frame
            h = self.view(h, h, h, need_weights=False)[0]
            x = x + h.reshape(B, W, V, C).permute(0, 2, 1, 3)

        return x + self.mlp(self.n3(x))


class SMPLHead(nn.Module):
    """Token -> world-space SMPL-X. Rotations as 6D, translation standardised."""

    def __init__(self, d, transl_mean, transl_std):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.global_orient = nn.Linear(d, 6)
        self.body_pose = nn.Linear(d, NUM_BODY_JOINTS * 6)
        self.betas = nn.Linear(d, 10)
        self.transl = nn.Linear(d, 3)
        self.register_buffer("transl_mean", transl_mean)
        self.register_buffer("transl_std", transl_std)

        # start from the identity rotation instead of a random one — the 6D head
        # otherwise spends the first epochs just unlearning garbage rotations
        for layer in (self.global_orient, self.body_pose):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        eye6 = torch.tensor([1.0, 0, 0, 0, 1, 0])
        self.global_orient.bias.data = eye6.clone()
        self.body_pose.bias.data = eye6.repeat(NUM_BODY_JOINTS)

    def forward(self, x):
        h = self.net(x)
        lead = x.shape[:-1]
        go6 = self.global_orient(h)
        bp6 = self.body_pose(h).reshape(*lead, NUM_BODY_JOINTS, 6)
        return {
            "global_orient_6d": go6,                                       # (..., 6)
            "body_pose_6d": bp6,                                           # (..., 21, 6)
            "global_orient": rot6d_to_axis_angle(go6),                     # (..., 3)
            "body_pose": rot6d_to_axis_angle(bp6).reshape(*lead, 63),      # (..., 63)
            "betas": self.betas(h),                                        # (..., 10)
            "transl": self.transl(h) * self.transl_std + self.transl_mean,  # (..., 3) world metres
        }


class FVT(nn.Module):
    def __init__(
        self,
        feat_dim=1024,
        d_model=512,
        view_depth=3,
        fuse_depth=3,
        heads=8,
        max_frames=256,
        dropout=0.1,
        transl_mean=None,
        transl_std=None,
        fuse="attn",
    ):
        super().__init__()
        self.proj = nn.Linear(feat_dim, d_model)
        self.cam_emb = nn.Sequential(nn.Linear(13, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.bbox_emb = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.time_pos = nn.Parameter(torch.zeros(1, 1, max_frames, d_model))
        nn.init.trunc_normal_(self.time_pos, std=0.02)

        # Stage 1: view-private. Temporal attention only — view v never sees view w.
        # The per-view head reads THIS, so its prediction is a real single-view estimate
        # and the V predictions are genuinely independent. If the per-view head instead
        # read the fusion trunk, every view would already contain every other view: the
        # predictions would agree trivially, the consistency loss would be vacuous, and
        # the "single-view" baseline would silently be a multi-view number.
        self.view_blocks = nn.ModuleList(
            [Block(d_model, heads, dropout=dropout, cross_view=False) for _ in range(view_depth)]
        )
        self.view_norm = nn.LayerNorm(d_model)

        # Stage 2: fusion. Temporal + cross-view.
        self.fuse_blocks = nn.ModuleList(
            [Block(d_model, heads, dropout=dropout, cross_view=True) for _ in range(fuse_depth)]
        )
        self.norm = nn.LayerNorm(d_model)

        # learned pooling over views beats a mean when views are unequally informative
        # (occlusion, truncation) — the fusion weight is itself a useful diagnostic
        self.fuse = fuse
        if fuse == "attn":
            self.fuse_score = nn.Linear(d_model, 1)

        tm = torch.zeros(3) if transl_mean is None else transl_mean
        ts = torch.ones(3) if transl_std is None else transl_std
        self.head = SMPLHead(d_model, tm, ts)          # from all views
        self.view_head = SMPLHead(d_model, tm, ts)     # from one view (weights shared across views)

    def forward(self, batch, return_per_view=True):
        f = batch["features"]                                    # (B, V, W, 1024)
        B, V, W, _ = f.shape

        cam = self.cam_emb(camera_tokens(batch["cam_K"], batch["cam_Rt"]))       # (B, V, C)
        bbx = self.bbox_emb(bbox_rays(batch["bbx_xys"], batch["cam_K"]))         # (B, V, W, C)

        x = self.proj(f) + cam[:, :, None] + bbx + self.time_pos[:, :, :W]

        for blk in self.view_blocks:                              # view-private
            x = blk(x)
        x_priv = self.view_norm(x)                                # (B, V, W, C)

        y = x_priv
        for blk in self.fuse_blocks:                              # cross-view fusion
            y = blk(y)
        y = self.norm(y)

        if self.fuse == "attn":
            w = self.fuse_score(y).softmax(dim=1)                 # (B, V, W, 1)
            fused = (y * w).sum(dim=1)                            # (B, W, C)
        else:
            w = None
            fused = y.mean(dim=1)

        out = {"fused": self.head(fused), "view_weights": w}
        if return_per_view:
            out["per_view"] = self.view_head(x_priv)              # (B, V, W) — one view each
        return out
