# Rerun 뷰어 — SAORI 3D 포즈 디버깅

`scripts/saori_rerun.py`가 재구성 결과를 Rerun에 로깅합니다. 하나의 타임라인에서
**3D 스켈레톤 + 32대 카메라 + 각 뷰 영상 위 오버레이 + 재투영 오차 그래프**가 동기화됩니다.

## 설치 (이미 완료됨)

```bash
conda activate gvhmr        # rerun-sdk 0.35 설치돼 있음
```

> numpy는 1.26으로 유지해야 합니다. `pip install rerun-sdk`가 numpy를 2.x로 올리는데,
> gvhmr/ultralytics가 numpy<2를 요구하므로 `pip install "numpy<2"`로 되돌려 둔 상태입니다.
> rerun 0.35는 numpy 1.26에서 정상 동작합니다 (버전 경고는 무해).

## 실행

### 1. 저장된 결과 열기 (가장 빠름)

이미 만들어둔 `.rrd`를 엽니다:

```bash
rerun outputs/saori/saori.rrd
```

또는 gvhmr 환경의 rerun 바이너리로:

```bash
/home/imlab/anaconda3/envs/gvhmr/bin/rerun outputs/saori/saori.rrd
```

### 2. 라이브 스트리밍 (뷰어 자동 실행)

```bash
python scripts/saori_rerun.py
```

뷰어 창이 뜨고 데이터가 실시간으로 흘러 들어갑니다.

### 3. 빠른 반복 (일부만)

```bash
# 프레임 3개당 1개, 오버레이는 2뷰만 (영상 디코드가 느린 부분)
python scripts/saori_rerun.py --stride 3 --overlay-cams 1 25

# 다른 결과 비교: baseline vs refined, 또는 정밀화 전 캘리브
python scripts/saori_rerun.py --pose3d pose3d_baseline.pt
python scripts/saori_rerun.py --calib calib.pt          # 정밀화 전 (오차 큼)
```

### 4. 다른 PC에서 열기

```bash
python scripts/saori_rerun.py --save outputs/saori/saori.rrd
# saori.rrd 를 옮긴 뒤, 그 PC에서:  rerun saori.rrd
```

## 뷰어에서 보는 것

| 엔티티 | 내용 |
|---|---|
| `world/skeleton`, `world/joints` | 3D 인체 포즈 (왼쪽=빨강, 오른쪽=파랑, 몸통=회색) |
| `world/cam0XX` | 32대 카메라 frustum (복원한 위치·방향) |
| `world/cam0XX/image` | 그 카메라의 실제 영상 |
| `.../image/detected` | ViTPose 2D 검출 (초록) |
| `.../image/reprojected` | 3D를 되투영 (빨강) — 초록과 겹치면 정확 |
| `reproj_error/cam0XX` | 뷰별 재투영 오차 시계열 (튀는 프레임 탐지) |

## 조작

- **타임라인**: 하단 바에서 재생/스크럽. 3D와 모든 영상이 함께 움직임
- **3D 뷰**: 드래그 회전, 스크롤 줌
- **오차 그래프**가 튀는 프레임 → 타임라인에서 그 시점으로 이동 → 어느 뷰가 문제인지 영상에서 확인

## 알려진 한계

- 되투영(빨강)은 핀홀 투영이라 렌즈 왜곡(k≈−0.18)이 반영 안 됨 → 이미지 가장자리에서
  실제보다 ~2px 어긋나 보일 수 있음. 검출(초록)은 원본 픽셀이라 정확.
- cam008/009/019는 프레임 정렬(번인 카운터 OCR) 오류로 오버레이가 어긋남. RANSAC이
  3D 재구성에선 걸러내지만 오버레이에선 그대로 보임.
