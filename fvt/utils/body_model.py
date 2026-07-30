"""SMPL-X body model: parameters -> world-space body joints.

Two implementations. `BodyModel` (fast) is the one training uses; `BodyModelRef`
wraps stock smplx and exists only so the fast path can be checked against it
(tools/smoke_test.py asserts they agree to well under a micrometre).
"""

import smplx
import torch
import torch.nn as nn
from smplx.lbs import batch_rigid_transform, batch_rodrigues

NUM_BODY_JOINTS = 22   # 0:22 of the SMPL-X kinematic tree = pelvis .. wrists
NUM_TREE_JOINTS = 55   # full SMPL-X tree (body + jaw + eyes + hands)
PELVIS = 0


class BodyModel(nn.Module):
    """Joint-only SMPL-X. Same joints as stock smplx, ~40x cheaper.

    Stock smplx spends nearly all of its time on the 10,475 mesh vertices: it applies
    the pose blend shapes to every vertex and then linear-blend-skins all of them.
    We never look at a vertex — the loss is on 22 joints — and joints do not need the
    mesh at all:

        J_rest = J_regressor @ (v_template + shapedirs . betas)
        J_posed = forward_kinematics(J_rest, rotations)

    and since J_regressor is a fixed linear map, it can be folded into the template
    and the shape directions once, at construction:

        J_template  = J_regressor @ v_template          (55, 3)
        J_shapedirs = J_regressor @ shapedirs           (55, 3, 10)

    so `v_shaped` is never materialised either. Pose blend shapes are skipped: they
    displace vertices, and the joint regressor is applied *before* them in SMPL-X, so
    they cannot move a joint. This is exact, not an approximation.
    """

    def __init__(self, model_path, gender="neutral", num_betas=10):
        super().__init__()
        bm = smplx.create(
            model_path, model_type="smplx", gender=gender,
            use_pca=False, flat_hand_mean=True, num_betas=num_betas, batch_size=1,
        )
        J_reg = bm.J_regressor                                    # (55, 10475)
        self.register_buffer("J_template", J_reg @ bm.v_template)                      # (55, 3)
        self.register_buffer("J_shapedirs", torch.einsum("jv,vkl->jkl", J_reg, bm.shapedirs))  # (55,3,10)
        self.register_buffer("parents", bm.parents.long())        # (55,)
        self.num_betas = num_betas

    def forward(self, global_orient, body_pose, betas, transl):
        """global_orient (..., 3), body_pose (..., 63), betas (..., 10), transl (..., 3)
        -> world joints (..., 22, 3). All axis-angle, all leading dims must match."""
        lead = global_orient.shape[:-1]
        n = global_orient[..., 0].numel()

        go = global_orient.reshape(n, 3)
        bp = body_pose.reshape(n, 63)
        # jaw / eyes / hands stay at rest; they sit below joint 22 and cannot move it,
        # but the kinematic tree still needs a rotation for every one of its 55 joints
        rest = go.new_zeros(n, (NUM_TREE_JOINTS - 22) * 3)
        full_pose = torch.cat([go, bp, rest], dim=1).reshape(n * NUM_TREE_JOINTS, 3)

        R = batch_rodrigues(full_pose).reshape(n, NUM_TREE_JOINTS, 3, 3)
        J_rest = self.J_template + torch.einsum(
            "bl,jkl->bjk", betas.reshape(n, self.num_betas), self.J_shapedirs
        )
        J_posed, _ = batch_rigid_transform(R, J_rest, self.parents, dtype=J_rest.dtype)

        J = J_posed[:, :NUM_BODY_JOINTS] + transl.reshape(n, 1, 3)
        return J.reshape(*lead, NUM_BODY_JOINTS, 3)


class BodyModelRef(nn.Module):
    """Stock smplx, for verifying `BodyModel`. Not used in training."""

    def __init__(self, model_path, gender="neutral", num_betas=10):
        super().__init__()
        self.bm = smplx.create(
            model_path, model_type="smplx", gender=gender,
            use_pca=False, flat_hand_mean=True, num_betas=num_betas, batch_size=1,
        )
        self.num_betas = num_betas

    def forward(self, global_orient, body_pose, betas, transl):
        lead = global_orient.shape[:-1]
        n = global_orient[..., 0].numel()
        z = lambda d: global_orient.new_zeros(n, d)
        out = self.bm(
            global_orient=global_orient.reshape(n, 3),
            body_pose=body_pose.reshape(n, 63),
            betas=betas.reshape(n, self.num_betas),
            transl=transl.reshape(n, 3),
            left_hand_pose=z(45), right_hand_pose=z(45),
            jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3),
            expression=z(self.bm.num_expression_coeffs),
            pose2rot=True,
        )
        return out.joints[:, :NUM_BODY_JOINTS].reshape(*lead, NUM_BODY_JOINTS, 3)


def root_relative(joints):
    """(..., J, 3) -> pelvis-centered."""
    return joints - joints[..., PELVIS : PELVIS + 1, :]
