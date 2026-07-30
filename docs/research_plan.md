# FVT — 연구 계획 및 베이스라인 판단

작성: 2026-07-14. 이 문서는 "무엇을 베이스라인으로 삼을 것인가"에 대한 판단과 그 근거를 담는다.

---

## 1. 읽은 논문 3편의 위치

| 논문 | 핵심 아이디어 | 입력 | 시간축 |
|---|---|---|---|
| **Learnable Triangulation** (Iskakov, ICCV'19) | 2D heatmap → 학습된 confidence 가중 DLT (algebraic) / 3D volume unprojection + V2V (volumetric) | 원본 이미지 | ❌ 단일 프레임 |
| **Epipolar Transformer** (He, CVPR'20) | 뷰 간 feature를 **에피폴라 선 위에서 샘플링**해 융합 | 원본 이미지 (공간 feature map) | ❌ 단일 프레임 |
| **View-Consistency-Aware Holistic Triangulation** (2023) | 관절 독립 삼각측량을 버리고 골격 전체를 함께 풀며 뷰 일관성 부과 | 2D pose | ❌ 단일 프레임 |

**세 편 모두 single-frame이다.** 반면 연구 주제는 "다채널 **영상**"이다. 이 갭이 곧 연구 공간이다.

세 편의 관계는 계층적이다. Learnable Triangulation이 공통 조상이고, 나머지 둘은 그 위에서
각각 **"2D를 더 잘 뽑자"(Epipolar Transformer)**, **"삼각측량을 더 잘 풀자"(VCHT)** 로 갈라진다.
따라서 셋 중 하나를 고르는 문제가 아니라, **조상을 베이스라인으로 깔고 그 위에 시간축을 얹는 것**이 맞다.

---

## 2. 베이스라인 결정

> **Learnable Triangulation (algebraic variant)을 베이스라인으로 한다.**

근거:

1. **비교 가능성.** Epipolar Transformer와 VCHT 둘 다 이 논문을 기준으로 성능을 보고한다.
   이걸 못 이기면 논문이 안 된다. 최소 기준선 역할을 한다.
2. **분해가 깨끗하다.** `2D backbone → 뷰별 2D + confidence → 삼각측량 → 3D`.
   연구 기여를 **중간 융합 모듈**에만 넣으면 되므로, 변수 통제가 쉽다.
3. **단일 3090에서 돈다.** volumetric variant(64³ voxel + V2V)는 메모리·시간이 크다.
   algebraic은 2D backbone을 얼리면 융합 모듈만 학습하면 되어 매우 가볍다.

**볼류메트릭 변형은 재현하지 말 것.** 성능은 더 높지만(≈21mm vs ≈23mm) 3090 한 장에
대한 비용 대비 효용이 나쁘고, 연구 기여와 무관한 부분에서 시간을 다 쓴다.

---

## 3. 진짜 연구 공간: 시간축

읽은 3편에 **빠져 있는 논문들**이다. 이쪽을 반드시 읽어야 한다.

- **TEMPO** (ICCV'23) — multi-view + temporal, recurrent volumetric. 주제와 가장 가깝다.
- **MTF-Transformer** (TPAMI'22) — multi-view **와** temporal 융합을 명시적으로 다룸.
  뷰 개수에 무관하게 동작. *(2×2080Ti / 34h 학습 — 3090 한 장으로 충분히 재현 가능)*
- **PPT** (ECCV'22), **TransFusion** (BMVC'21) — 트랜스포머 기반 뷰 융합 계열.

> ⚠️ 위 항목들은 아직 **정식 검증 전**이다 (조사 에이전트가 중간에 중단됨).
> MTF-Transformer의 학습 비용만 확인됨. 나머지는 venue/성능/코드 공개 여부를 직접 확인할 것.

### 제안하는 기여 방향

`시점 간 일관성`과 `시간적 일관성`은 **같은 제약의 두 축**이다:

- **뷰 간**: 4대의 카메라는 같은 순간, 같은 3D 사람을 본다 → 광선들이 한 점에서 만나야 한다.
- **시간 간**: 사람의 움직임은 연속이다 → 3D 궤적이 매끄러워야 한다.

Single-frame 방법은 앞의 것만 쓴다. **뒤의 것을 쓰면 앞의 것이 좋아진다**는 게 가설이다:
한 프레임에서 특정 뷰가 가려져 2D가 틀렸을 때, single-frame 삼각측량은 그대로 오염된다.
하지만 시간적 맥락이 있으면 그 뷰의 confidence를 **낮춰야 한다는 것을 알 수 있다**.

즉 기여는 **"시간 정보로 뷰별 confidence를 추정하는 것"** 으로 좁혀진다. 이건 Learnable
Triangulation의 confidence 항을 시공간 트랜스포머로 대체하는 것이고, 정확히 그 논문의
빈칸을 메우는 형태라 스토리가 깔끔하다.

---

## 4. 데이터 현실 점검 ⚠️ (가장 중요)

현재 보유: `gvhmr/inputs/H36M/hmr4d_support/` (GVHMR 전처리본)

**있는 것**
- 4대 카메라 완비, 150개 (subject, action) 페어 **전부** 4-view, 프레임 동기화됨
- 완전한 캘리브레이션 (`cam_K`, `cam_Rt`) — 검증 완료
- **World 좌표계 SMPL-X GT** — 4개 뷰에서 완전히 동일 (Δ = 0.000000). 멀티뷰 지도학습에 이상적

**없는 것 — 이게 문제다**
1. **원본 이미지/비디오가 없다.** `features`는 `(T, 1024)` **풀링된 벡터**로, 공간 차원(H×W)이 없다.
   - → Epipolar Transformer: **불가능** (에피폴라 선 위 feature 샘플링이 안 됨)
   - → Learnable Triangulation: **불가능** (2D heatmap을 만들 수 없음)
   - → VCHT: **불가능** (2D pose가 없음)
   - **결론: 현재 데이터로는 읽은 3편 중 어느 것도 재현할 수 없다.**
2. **S9 / S11이 없다.** 보유 subject는 S1, S5, S6, S7, S8뿐인데, H36M 표준 프로토콜의
   **테스트셋이 바로 S9, S11**이다. 이게 없으면 **어떤 논문의 수치와도 비교할 수 없다.**
   S8을 held-out으로 쓰는 건 임시방편일 뿐, 논문 심사에서 반드시 지적당한다.

**→ 원본 H36M(이미지 + S9/S11)을 확보하는 것이 1순위 작업이다.**
자세한 내용은 [data_setup.md](data_setup.md).

---

## 5. 두 갈래 경로

### Path A — 표준 경로 (권장)
원본 H36M 확보 후:
```
원본 이미지 → [고정] ViTPose 2D backbone → 뷰별 2D heatmap/keypoint
           → [학습] 시공간 융합 모듈 (뷰 간 attention + 시간 attention)
           → 뷰별 confidence
           → 미분가능 DLT 삼각측량 → 3D pose
```
- ViTPose 체크포인트는 **이미 있다** (`gvhmr/inputs/checkpoints/vitpose`).
- 2D backbone을 얼리면 3090 한 장으로 충분하다.
- 읽은 3편을 전부 베이스라인으로 재현·비교할 수 있다. **논문이 되는 경로.**

### Path B — 현재 데이터로 가능한 경로 (대안)
`(T,1024)` feature를 그대로 쓰는 feature-level 융합 → SMPL-X 회귀.
- 구현되어 있고 동작 확인됨 (`fvt/models/fvt.py`, `tools/smoke_test.py` 통과).
- 원본 이미지가 필요 없다.
- **그러나** 문제가 다르고(키포인트 삼각측량이 아니라 SMPL 회귀), 표준 프로토콜이 아니라
  **published 수치와 비교 불가**하다. 삼각측량/에피폴라 기하를 아예 못 쓴다.
- 원본 H36M 확보가 막혔을 때의 fallback으로만 유지한다.

**판단: Path A로 간다. Path B는 데이터 확보가 실패할 경우의 보험.**

---

## 6. 검증된 사실 (실측)

`scripts/validate_geometry.py` 실행 결과 (실제 H36M 데이터, GT만 사용, 모델 없음):

- 카메라 규약 정확 — GT world joint를 4개 뷰에 투영 시 **100%가 이미지 안**에 들어오고,
  GVHMR이 독립적으로 검출한 bbox 중심과 **bbox 크기의 5~6% 이내**로 일치.
- 삼각측량 왕복 오차 **0.0006 mm** (4-view), 최악 2-view 쌍도 **0.05 mm**.
- 에피폴라 대칭 거리 **0.0000 px**.
- 카메라 배치: 4 코너, baseline **3.7 ~ 10.9 m** (wide baseline — 삼각측량에 유리).

### 이 표가 연구 목표를 정의한다

**2D 오차 → 3D 오차** (순수 DLT 삼각측량, 학습 없음):

| 2D 노이즈 | 4-view | 2-view |
|---:|---:|---:|
| 0 px | 0.0 mm | 0.0 mm |
| 2 px | 11.7 mm | 16.7 mm |
| 5 px | 29.6 mm | 42.8 mm |
| 10 px | 60.0 mm | 86.5 mm |
| 20 px | 121.3 mm | 173.8 mm |

실제 2D 검출기의 H36M 오차가 대략 5 px 수준이므로 **naive 삼각측량의 바닥은 ≈30 mm**다.
published SOTA가 19~27 mm라는 것은, 그 방법들이 **2D 노이즈를 똑똑하게 처리해서**
그 바닥을 뚫었다는 뜻이다. 우리 기여(시간 정보 기반 confidence)가 겨냥해야 할 지점이
정확히 여기다: **10 px짜리 나쁜 뷰를 걸러내면 60 mm → 30 mm 이하로 떨어진다.**

---

## 7. 다음 작업 순서

1. **원본 H36M 확보** (이미지 + S9/S11). 최우선. → [data_setup.md](data_setup.md)
2. TEMPO / MTF-Transformer 정독 및 코드 공개 여부 확인 (§3의 미검증 항목 확정).
3. Learnable Triangulation (algebraic) 재현 → 베이스라인 수치 확보.
4. 시공간 융합 모듈 → confidence → 미분가능 DLT 연결. 기하 스택은 이미 검증되어 있다.
5. Ablation: 시간축 제거 / 뷰 일관성 손실 제거 / confidence 고정.
