"""Multi-view Human3.6M from GVHMR's precomputed ViT features.

One sample = one (subject, action, t0) window seen from all 4 synchronised cameras.
The SMPL-X ground truth lives in world coordinates and is *shared* by the 4 views,
which is exactly the supervision a cross-view model needs.

Source tensors (gvhmr/inputs/H36M/hmr4d_support/):
  vitfeat_h36m.pt    key "S1@Posing@54138969" -> {features (T,1024), bbx_xys (T,3), K_fullimg (3,3)}
  smplxpose_v1.pt    same keys              -> {smpl_params_glob {...}, cam_Rt (4,4), cam_K (3,3)}
"""

import functools
from collections import defaultdict

import torch
from torch.utils.data import Dataset

CAMERAS = ["54138969", "55011271", "58860488", "60457274"]

# H36M ships 5 subjects here (S9/S11 are absent), so S8 is held out as the test set.
TRAIN_SUBJECTS = ["S1", "S5", "S6", "S7"]
TEST_SUBJECTS = ["S8"]


@functools.lru_cache(maxsize=1)
def _load_raw(root):
    """Load both .pt files once per process (~3 GB, sits in RAM for the whole run)."""
    feat = torch.load(f"{root}/vitfeat_h36m.pt", map_location="cpu")
    pose = torch.load(f"{root}/smplxpose_v1.pt", map_location="cpu")
    return feat, pose


class H36MMultiView(Dataset):
    def __init__(self, root, split="train", window=16, stride=8, cameras=CAMERAS):
        self.root, self.window, self.cameras = root, window, cameras
        feat, pose = _load_raw(root)
        self.feat, self.pose = feat, pose

        subjects = TRAIN_SUBJECTS if split == "train" else TEST_SUBJECTS
        # at test time windows must not overlap, or frames get counted twice
        stride = stride if split == "train" else window

        # group keys by (subject, action); keep only pairs with the full camera rig
        pairs = defaultdict(set)
        for k in pose:
            s, a, c = k.split("@")
            if s in subjects and c in cameras:
                pairs[(s, a)].add(c)

        self.index = []
        for (s, a), cams in sorted(pairs.items()):
            if len(cams) != len(cameras):
                continue
            # the 4 views are frame-synchronised, but clip to the shortest to be safe
            T = min(pose[f"{s}@{a}@{c}"]["smpl_params_glob"]["body_pose"].shape[0] for c in cameras)
            T = min(T, min(feat[f"{s}@{a}@{c}"]["features"].shape[0] for c in cameras))
            for t0 in range(0, max(T - window + 1, 0), stride):
                self.index.append((s, a, t0))

        self.split, self.subjects = split, subjects

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, a, t0 = self.index[i]
        t1 = t0 + self.window
        sl = slice(t0, t1)

        features, bbx, K, Rt = [], [], [], []
        for c in self.cameras:
            k = f"{s}@{a}@{c}"
            fv, pv = self.feat[k], self.pose[k]
            features.append(fv["features"][sl])          # (W, 1024)
            bbx.append(fv["bbx_xys"][sl])                # (W, 3)  cx, cy, size in full-image px
            K.append(pv["cam_K"])                        # (3, 3)
            Rt.append(pv["cam_Rt"])                      # (4, 4)  world -> cam

        # GT is identical across views (verified: max|diff| == 0), so read it from view 0
        g = self.pose[f"{s}@{a}@{self.cameras[0]}"]["smpl_params_glob"]

        return {
            "features": torch.stack(features),                      # (V, W, 1024)
            "bbx_xys": torch.stack(bbx),                            # (V, W, 3)
            "cam_K": torch.stack(K),                                # (V, 3, 3)
            "cam_Rt": torch.stack(Rt),                              # (V, 4, 4)
            "global_orient": g["global_orient"][sl].clone(),        # (W, 3)   world axis-angle
            "body_pose": g["body_pose"][sl].clone(),                # (W, 63)
            "betas": g["betas"][sl].clone(),                        # (W, 10)
            "transl": g["transl"][sl].clone(),                      # (W, 3)   world metres
            "meta": f"{s}@{a}@{t0}",
        }

    def transl_stats(self):
        """Mean/std of world root translation over this split — used to standardise
        the regression target so translation and rotation train at similar rates."""
        ts = [self.pose[f"{s}@{a}@{self.cameras[0]}"]["smpl_params_glob"]["transl"]
              for (s, a) in {(s, a) for s, a, _ in self.index}]
        t = torch.cat(ts, 0)
        return t.mean(0), t.std(0).clamp(min=1e-3)
