# 관련 연구 — 검증본

`research_plan.md` §3의 미검증 항목을 확정한 문서. 2026-07-14 웹 검증.
**결론부터: 제안한 기여는 이미 출판되어 있다.** 아래 §3을 먼저 볼 것.

---

## 1. 시간축을 쓰는 멀티뷰 방법들 (검증 완료)

| 논문 | venue | temporal? | H36M MPJPE | 코드 | 학습 비용 |
|---|---|---|---|---|---|
| **TEMPO** (Choudhury) | ICCV **2023** ✅ | **예** — recurrent volumetric, 프레임 간 warp | **18.5** (absolute/filtered) | [rccchoudhury/tempo](https://github.com/rccchoudhury/tempo) | **8× A100** |
| **MTF-Transformer** (Shuai) | TPAMI — early access 2022, **정식 호는 2023** ⚠️ | **예** — view fusion + temporal fusion | **26.2** (T=27, root-rel) | [lelexx/MTF-Transformer](https://github.com/lelexx/MTF-Transformer) | **2× 2080Ti, 34h** |
| **PPT** (Ma) | ECCV 2022 ✅ | **아니오** ❌ | 24.4 | [HowieMa/PPT](https://github.com/HowieMa/PPT) | 20 ep |
| **TransFusion** (Ma) | BMVC 2021 ✅ | **아니오** ❌ | 25.8 | [HowieMa/TransFusion-Pose](https://github.com/HowieMa/TransFusion-Pose) | 20 ep |

### 계획서 수정 필요

- **PPT는 "Pose-oriented"도 "Part-aware"도 아니다. "token-Pruned Pose Transformer"다.**
  (AAAI'23의 POT "Pose-Oriented Transformer"는 **다른 논문** — monocular lifting. 혼동 금지.)
  그리고 **single-frame**이다. 시간축 논문이 아니다.
- **TransFusion도 single-frame**이다. 논문이 스스로 PoseFormer 같은 temporal transformer와 대비시킨다.
- → **시간축을 실제로 쓰는 건 TEMPO와 MTF-Transformer 둘뿐이다.**

⚠️ BMVC 2021 가상학회 도메인(`bmvc2021-virtualconference.com`)은 현재 **탈취된 도메인으로 301 리다이렉트**된다. arXiv나 GitHub를 인용할 것.

---

## 2. 🔴 시간축의 이득이 거의 없다 — 문헌의 일관된 패턴

| 방법 | temporal 이득 |
|---|---|
| MTF-Transformer (T=1 → T=27) | **1.3 mm** (27.5 → 26.2) |
| UPose3D (1 → 27 frames) | **0.5 mm** (26.9 → 26.4) |
| TEMPO | history **T>3이면 이득 0** (T=4,5 무의미) |

**"시간 정보를 넣으면 좋아진다"는 가설은 이미 여러 번 시도됐고, 평균적으로는 거의 통하지 않는다.**

이 패턴은 `tools/headroom.py`의 실측과 정확히 일치한다: 이득은 **뷰가 실제로 망가질 때만** 발생하고,
그 크기는 손상 정도에 비례한다 (10px → 12%, 40px → 68%). H36M은 단일 인물이고 가림이 거의 없으므로
**애초에 벌 게 없는 데이터셋**이다. 문헌이 작은 이득만 보고하는 이유가 이것으로 설명된다.

---

## 3. 🔴 신규성 — 제안한 기여는 이미 출판되어 있다

### 직접 선행연구 ① (사실상 동일)

**Niu, Lu, Xue, Ma, Wei — "Multi-view 3D Smooth Human Pose Estimation based on Heatmap
Filtering and Spatio-temporal Information", ACM Multimedia 2021.**
[DOI 10.1145/3474085.3475185](https://dl.acm.org/doi/10.1145/3474085.3475185) · DBLP `conf/mm/NiuLXMW21`

초록 원문:
> *"the proposed **heatmap temporal network (HTN)** generates temporal heatmap information, with an
> **occlusion heatmap filter** used to filter low-quality heatmaps... **The heatmap fusion and the
> triangulation weights are dynamically adjusted**... Our network is also **end-to-end differentiable**."*

이것이 계획서 §3의 기여 문장 그 자체다. **as-is로는 출판 불가.**

**다만 이 선행연구는 이상하게 약하다:** 코드 없음 · preprint 없음(유료, 403) · 인용 5회 ·
저자들은 motion generation으로 옮겨가 후속 없음 · **H36M 수치를 확인할 수 없었다**(초록만 검증됨).
→ **출판됐지만 사실상 무주공산.** 다만 리뷰어가 찾아내면 끝이므로 정면으로 다뤄야 한다.

> **최우선 할 일: 소속 기관 권한으로 Niu et al. PDF를 구해 정독할 것.**
> 삼각측량 가중치가 뷰 단위인지 (뷰,관절) 단위인지, H36M 수치가 얼마인지 확인해야
> 리포지셔닝의 여지가 정해진다. 이 논문 하나가 기여를 가장 크게 위협한다.

### 직접 선행연구 ② (2025/26)

**Gao & Wang — "Multiview Human Pose Estimation via Temporal Fusion With Attention Adaptive
Fusion Weights", IEEE Sensors Journal.** [DOI 10.1109/JSEN.2025.3570373](https://ieeexplore.ieee.org/document/11008857)

> *"**multiframe temporal fusion module** exploits motion context... **attention-guided multiview fusion
> that dynamically adjusts view weights based on joint confidence scores**"* — **Occlusion-Person 9.17 mm** (SOTA).

삼각측량 가중치가 아니라 AdaFuse식 *heatmap* 융합 가중치이고, sensors 저널이라 CV 가시성은 낮다.
그러나 정확히 같은 공간에 있다. **그리고 이미 Occlusion-Person에서 시간축+적응 뷰 가중치를 했다.**

### 인접 선행연구 (리뷰어가 반드시 들이댈 것)

- **UPose3D** (ECCV **2024**, [arXiv:2404.14634](https://arxiv.org/abs/2404.14634)) — temporal + cross-view 2D를
  받아 **관절별 불확실성 σ̂** 출력 → 불확실성 가중 **MLE**(DLT로 초기화, L-BFGS 정련).
  **차이점:** 학습된 가중치를 *end-to-end 미분가능 삼각측량 레이어* 안에 넣는 게 아니라,
  **비학습 반복 최적화기**에 넣는다. 그리고 3D 지도 없이 학습한다. → **틈은 있지만 좁다.**
  H36M: 26.9 (1 frame) → **26.4** (27 frames). 학습 **2080 RTX 1장, 6시간**.
  Ablation: 불확실성 제거 시 26.42 → **48.11** (불확실성 자체는 결정적).
- **AdaFuse** (IJCV 2021, [zhezh/adafuse-3d-human-pose](https://github.com/zhezh/adafuse-3d-human-pose)) —
  **뷰별 적응 융합 가중치**를 학습. 가림 대응이 명시적 목표. **single-frame.** H36M ~19.5.
  → 아이디어의 "뷰 confidence" 절반, 시간축만 없음.
- **Learnable Triangulation** (ICCV'19) — "학습된 뷰 confidence + 미분가능 삼각측량" 절반, 시간축만 없음.
  자체 ablation: confidence **없이 26.9 → 있으면 22.6** (root-rel). 즉 confidence는 **4.3mm 가치**.
- **TesseTrack** (CVPR'21) — 멀티뷰 + temporal (4D CNN over spatio-temporal voxel). H36M 18.7. 명시적 뷰 가중치 없음.
- **SVTformer** (AAAI **2025**, [code](https://github.com/Rowenazhang/SVTformer)) — spatial/view/temporal 3-branch
  적응 가중. H36M **26.0** (CPN, T=27). **lifting 방식 — 삼각측량 없음, 뷰 confidence 없음.** 1× RTX 4090.
- **DeProPose** ([arXiv:2502.16419](https://arxiv.org/abs/2502.16419), 2025) — 투영 오차 기반 뷰별 적응 가중. single-frame.

---

## 4. H36M 멀티뷰는 포화되었다

**프로토콜이 두 개이고 서로 비교 불가하다. 관련연구 표 만들 때 반드시 구분할 것.**

| 프로토콜 | 내용 | 수치 |
|---|---|---|
| **Protocol 1, root-relative**, 전체 S9/S11 | Iskakov Table 1 | **LT volumetric 20.8** · VCHT 21.1 · LT algebraic(conf) 22.6 · PPT 24.4 · TransFusion 25.8 · SVTformer 26.0 · MTF 26.2 · Epipolar Transformer **26.9** |
| **Absolute MPJPE, filtered val** (손상된 S9 제외, COCO+MPII 추가학습) | Iskakov Table 2 | **LT volumetric 17.7** · TEMPO 18.5 · MvP 18.6 · TesseTrack 18.7 · VoxelPose 19.0 · Epipolar Transformer **19.0** · LT algebraic(conf) 19.2 · AdaFuse 19.5 |

**함정 두 개:**
1. **Epipolar Transformer는 26.9이면서 동시에 19.0이다.** 26.9가 헤드라인(ResNet-50, 추가데이터 없음,
   vanilla triangulation, root-relative). 19.0은 Iskakov의 COCO+MPII 사전학습 ResNet-152 384×384를
   fine-tune한 결과(Table 7). 논문마다 유리한 쪽을 인용한다.
2. **2019년 Iskakov의 volumetric(17.7 / 20.8)을 아직 아무도 확실히 못 이겼다.** TEMPO(18.5)도 못 이기고
   스스로 "competitive with"라고 쓴다.

> **H36M MPJPE 수치에 기대는 논문은 안 먹힌다.** 현재 차별화 축은
> **가림 강건성 · cross-dataset 전이 · 임의/미지의 카메라 수 · 효율성**이다.

---

## 5. 그래서 어디로 가야 하는가

문헌(§2 작은 이득)과 실측(`tools/headroom.py`)이 **독립적으로 같은 결론**을 가리킨다:

> **시간축의 이득은 평균적으로는 없고, 가림 상황에 집중되어 있다.**

이건 약점이 아니라 **논문거리**다. 문헌은 "temporal이 별로 안 통한다"는 패턴을 보고만 하고
**설명하지 못한다.** 설명 + 그 체제를 정확히 겨냥한 방법 = 기여.

### 데이터셋 재고

| 데이터셋 | 가림 | 시간축 | 확보 | 비고 |
|---|---|---|---|---|
| H36M | ❌ 거의 없음 | ✅ | ❌ 라이선스 승인 필요, S9/S11 없음 | **기여가 빛날 수 없는 데이터** |
| **Occlusion-Person** | ✅ **관절별 가림 라벨** | ✅ | ✅ [zhezh/occlusion_person](https://github.com/zhezh/occlusion_person) | confidence를 **직접 지도·평가** 가능 |
| CMU Panoptic | ✅ 다인물 실제 가림 | ✅ | ✅ 무료 | TEMPO/VoxelPose/MvP 공통 벤치마크 |

**Occlusion-Person의 관절별 가림 라벨이 결정적이다.** confidence 추정기를 MPJPE로 간접 평가하는 게 아니라
"가려진 관절을 실제로 낮게 매겼는가"로 **직접 평가**할 수 있다. 단, Gao & Wang(§3②)이 이미 이 데이터셋에서
시간축+적응 가중치를 했으므로 그 논문을 반드시 확인할 것.
