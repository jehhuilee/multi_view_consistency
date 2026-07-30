# FVT — 시점 간 일관성을 고려한 다채널 영상 3D 인체 포즈 추정

Multi-view (cross-camera) consistency-aware 3D human pose estimation from synchronised video.

**먼저 읽을 것: [docs/research_plan.md](docs/research_plan.md)** — 베이스라인 판단과 근거.
데이터 문제는 [docs/data_setup.md](docs/data_setup.md).

---

## 한 줄 요약

읽은 논문 3편(Learnable Triangulation / Epipolar Transformer / VCHT)은 **전부 single-frame**이다.
주제는 "다채널 **영상**"이므로 **시간축이 곧 연구 공간**이다.
베이스라인은 **Learnable Triangulation (algebraic)** — 나머지 둘의 공통 조상이라 비교 기준이 된다.

## 상태

| | 상태 |
|---|---|
| 멀티뷰 기하 (투영 / DLT 삼각측량 / 에피폴라) | ✅ 실데이터 검증 완료 |
| H36M 4-view 데이터로더 | ✅ 동작 |
| Path B 모델 (feature-level 융합 → SMPL-X) | ✅ forward/backward 통과 |
| **원본 H36M 이미지 + S9/S11** | ❌ **미확보 — 최우선 과제** |
| Path A 파이프라인 (2D backbone → 융합 → 삼각측량) | ⬜ 데이터 확보 후 착수 |

## 환경

```bash
conda activate gvhmr      # torch 2.3.0+cu121, pytorch3d 0.7.6, smplx
```

## 검증

```bash
python scripts/validate_geometry.py   # GT만으로 카메라 규약/삼각측량/에피폴라 검증
python tools/smoke_test.py            # 실데이터 -> 모델 -> loss -> backward -> metrics
```

`validate_geometry.py`가 뽑는 **2D 오차 → 3D 오차 표**가 이 연구의 목표를 정의한다:
실제 검출기 오차(~5 px)에서 naive 삼각측량은 **≈30 mm**가 바닥이고, published SOTA는 19~27 mm다.
그 차이가 곧 "2D 노이즈를 얼마나 잘 다루는가"이고, 우리 기여가 겨냥할 지점이다.

## 구조

```
fvt/
  utils/
    camera.py      # ⭐ 멀티뷰 기하의 단일 진실 공급원 (투영/DLT/에피폴라). 검증됨
    geometry.py    # 회전 표현 (pytorch3d 위임)
    body_model.py  # SMPL-X -> world joints
    metrics.py     # MPJPE / PA-MPJPE / G-MPJPE / accel / cross-view disagreement
  data/h36m_mv.py  # H36M 4-view 윈도우 데이터셋
  models/fvt.py    # Path B: 시공간 트랜스포머 -> SMPL-X 회귀
  losses/          # 지도 + 뷰 간 일관성 손실
scripts/
  validate_geometry.py
  train.py
tools/smoke_test.py
```

## 알려진 한계

- **`fvt/models/fvt.py`는 Path B**다. 현재 데이터(`(T,1024)` 풀링 feature)로 돌아가는
  대안 경로이며, **읽은 3편과 비교 불가**하다. 원본 이미지 확보 시 Path A로 전환한다.
- **테스트 split이 비표준**이다. S9/S11이 없어 S8을 held-out으로 쓰고 있다.
  이 상태의 수치는 **published 결과와 비교하면 안 된다.**
- `docs/research_plan.md` §3의 후속 논문 목록(TEMPO, MTF-Transformer 등)은 **아직 미검증**이다.
