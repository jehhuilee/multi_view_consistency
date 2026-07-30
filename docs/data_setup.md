# 데이터 준비

## 현재 상태

`/home/imlab/gvhmr/inputs/H36M/hmr4d_support/` (GVHMR 전처리본, 3.1 GB)

```
vitfeat_h36m.pt    600 keys "S{n}@{Action}@{CamID}"
                   -> features (T, 1024)   # ViT 풀링 벡터. 공간 차원 없음
                      bbx_xys  (T, 3)      # (cx, cy, size) 픽셀
                      K_fullimg (3, 3)
smplxpose_v1.pt    같은 keys
                   -> smpl_params_glob {global_orient, body_pose, betas, transl}  # world 좌표계
                      cam_Rt (4, 4)  # world -> cam
                      cam_K  (3, 3)
```

- Subjects: **S1, S5, S6, S7, S8** (5명)
- Cameras: `54138969`, `55011271`, `58860488`, `60457274` (4대)
- 150개 (subject, action) 페어 — **전부 4-view 완비, 프레임 동기화**
- GT는 4개 뷰에서 **완전히 동일** (Δ = 0.000000) → 진짜 world 좌표계
- 캘리브레이션 정확성 검증 완료 → `scripts/validate_geometry.py`

## 부족한 것 두 가지

### 1. 원본 이미지가 없다 (치명적)

`features`는 프레임당 `(1024,)` **풀링 벡터**다. 공간 차원 `H×W`가 없다.

| 방법 | 필요한 것 | 현재 데이터로 가능? |
|---|---|---|
| Learnable Triangulation | 2D heatmap | ❌ |
| Epipolar Transformer | 공간 feature map (에피폴라 선 샘플링) | ❌ |
| VCHT | 2D pose | ❌ |

읽은 논문 3편 중 **어느 것도 재현할 수 없다.** 원본 프레임이 있어야 2D backbone을 돌린다.

### 2. S9 / S11이 없다 (논문 블로커)

H36M 표준 프로토콜:
- Train: S1, S5, S6, S7, S8
- **Test: S9, S11**

즉 지금 있는 건 **train split 전부, test split 제로**다.
S8을 held-out으로 쓰면 학습은 돌지만 **published MPJPE와 비교가 불가능**하고, 심사에서 반드시 지적된다.

## 확보 방법

1. **공식 경로** — <http://vision.imar.ro/human3.6m/> 에서 학술용 라이선스 신청.
   승인이 느리고 서버가 자주 죽는 것으로 악명 높다. 지금 바로 신청해 둘 것.
2. **연구실/지도교수 보유분 확인** — 이미 받아둔 사본이 있을 가능성이 높다. 먼저 물어볼 것.
3. **대안 데이터셋** — H36M 확보가 막히면:
   - **CMU Panoptic** — 다중 카메라(수십 대), 다운로드 자유. 멀티뷰 연구에 널리 쓰임.
   - **TotalCapture**, **Campus / Shelf** — 멀티뷰 벤치마크.
   - 다만 H36M이 3편 논문의 공통 벤치마크이므로, 비교 가능성 면에서는 H36M이 1순위.

## 확보 후 파이프라인

ViTPose 체크포인트가 **이미 있다**: `gvhmr/inputs/checkpoints/vitpose`

```
H36M 원본 프레임
  → [고정] ViTPose  → 뷰별 2D heatmap + keypoint (V, T, J, 2) + confidence
  → [학습] 시공간 융합 모듈
  → 뷰별 confidence (V, T, J)
  → 미분가능 DLT (fvt/utils/camera.py:triangulate_dlt)  ← 검증 완료
  → 3D pose (T, J, 3)
```

2D backbone을 얼리면 융합 모듈만 학습하므로 **3090 한 장으로 충분하다.**
