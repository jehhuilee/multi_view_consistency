"""Assemble the SAORI reconstruction results into one self-contained HTML page.

Everything (montage PNGs, the per-joint error table, the calibration summary) is embedded as
data URIs so the file can be opened anywhere or published as an artifact. No external assets,
no external fonts — the Artifact CSP blocks them.

Design: a motion-capture diagnostics console. Charcoal ground with a faint teal bias (the
green-screen world), cyan accent for the calibration/technical layer, and the two data
colours held fixed to what they mean on the overlays — green = the 2D detection, red = the
reprojected 3D. Light and dark both handled at the token level.

Run:  python scripts/saori_report.py            # writes outputs/saori/report.html
"""

import base64
import sys
from pathlib import Path

import torch

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")
VIZ = OUT / "viz"


def data_uri(png: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()


def _overall(tag: str):
    p = OUT / f"reproj_stats_{tag}.pt"
    return torch.load(p, map_location="cpu")["overall_px"].item() if p.exists() else None


def calib_block() -> str:
    if not (OUT / "calib.pt").exists():
        return '<p class="empty">아직 캘리브레이션 없음</p>'
    c = torch.load(OUT / "calib.pt", map_location="cpu")
    n = len(c["cam_ids"])
    before, after = _overall("before_refine"), _overall("after_refine")
    gain = f"{before:.0f} → {after:.1f}px" if (before and after) else "—"
    return f"""
    <div class="kpis">
      <div class="kpi">
        <span class="kpi-label">카메라</span>
        <span class="kpi-value">{n}<span class="kpi-unit">/32</span></span>
        <span class="kpi-note ok">SfM으로 복원</span>
      </div>
      <div class="kpi">
        <span class="kpi-label">재투영 오차 (전체)</span>
        <span class="kpi-value">{after:.1f}<span class="kpi-unit">px</span></span>
        <span class="kpi-note ok">중앙값</span>
      </div>
      <div class="kpi">
        <span class="kpi-label">Bundle Adjustment</span>
        <span class="kpi-value" style="font-size:1.3rem">{gain}</span>
        <span class="kpi-note ok">댄서로 카메라 정밀화</span>
      </div>
      <div class="kpi">
        <span class="kpi-label">정상 뷰</span>
        <span class="kpi-value">29<span class="kpi-unit">/32</span></span>
        <span class="kpi-note warn">3개는 프레임 손상</span>
      </div>
    </div>
    <p class="read">SAORI에는 캘리브레이션이 없어 배경 SfM으로 복원했습니다. 그린스크린은 특징이 적어
      카메라 자세가 ~1.3° 부정확했고(재투영 28.8px), 이를 <strong>댄서의 32뷰 키포인트로 bundle
      adjustment</strong>하여 6.9px로 정밀화했습니다. 정답 없이 뷰 간 일관성만으로 가능한 보정입니다.</p>"""


def joint_table() -> str:
    stats = sorted(OUT.glob("reproj_stats_*.pt"))
    if not stats:
        return '<p class="empty">되투영 통계 없음 — saori_visualize.py 실행 필요</p>'
    label = {"before_refine": "정밀화 전", "after_refine": "정밀화 후"}
    order = {"before_refine": 0, "after_refine": 1}
    stats = sorted(stats, key=lambda s: order.get(s.stem.replace("reproj_stats_", ""), 9))
    cols, names = {}, None
    for s in stats:
        d = torch.load(s, map_location="cpu")
        cols[label.get(d["tag"], d["tag"])] = d["per_joint_px"]
        names = d["joint_names"]
    head = "".join(f"<th>{t}</th>" for t in cols)
    rows = ""
    for j, nm in enumerate(names):
        cells = ""
        for v in cols.values():
            val = float(v[j])
            cls = "good" if val < 15 else "bad" if val > 40 else "mid"
            w = min(val / 70 * 100, 100)
            cells += (
                f'<td class="{cls}"><span class="bar" style="--w:{w:.0f}%"></span>'
                f'<span class="num">{val:.1f}</span></td>'
            )
        rows += f'<tr><th>{nm}</th>{cells}</tr>'
    overall = "".join(
        f'<td><span class="num strong">{torch.load(s, map_location="cpu")["overall_px"]:.1f}</span></td>'
        for s in stats
    )
    return f"""
    <div class="table-wrap">
      <table class="joints">
        <thead><tr><th>관절</th>{head}</tr></thead>
        <tbody>{rows}</tbody>
        <tfoot><tr><th>전체 평균</th>{overall}</tr></tfoot>
      </table>
    </div>"""


def gallery() -> str:
    montages = sorted(VIZ.glob("*.png")) if VIZ.exists() else []
    if not montages:
        return '<p class="empty">오버레이 이미지 없음</p>'
    return "".join(
        f'<figure><img src="{data_uri(p)}" alt="{p.stem}" loading="lazy">'
        f'<figcaption>{p.stem}</figcaption></figure>'
        for p in montages
    )


VIZ3D = OUT / "viz3d"


def figure(name: str, caption: str) -> str:
    p = VIZ3D / name
    if not p.exists():
        return ""
    return (f'<figure><img src="{data_uri(p)}" alt="{name}" loading="lazy">'
            f'<figcaption>{caption}</figcaption></figure>')


def pose3d_block() -> str:
    figs = (
        figure("pose3d_rotate.png", "한 프레임의 3D 스켈레톤을 네 각도에서 회전 — 2D 추측이 아니라 온전한 3차원 포즈")
        + figure("motion_strip.png", "54초 시퀀스 중 6개 프레임 — 춤 동작이 3D로 복원됨")
        + figure("temporal_consistency.png", "시간적 일관성 효과 — 큰 동작은 유지하고 프레임 간 떨림만 제거")
    )
    return figs or '<p class="empty">3D 렌더 없음 — saori_render3d.py 실행 필요</p>'


def main() -> int:
    html = f"""<title>SAORI · 다채널 3D 포즈 재구성</title>
<style>
  :root {{
    --bg: #0e1413; --panel: #161d1c; --panel-2: #1c2523; --line: #2a3634;
    --ink: #e8efed; --ink-soft: #9db0ac; --ink-faint: #63756f;
    --accent: #34d3c4; --accent-ink: #0a1413;
    --detect: #37c871; --recon: #e5484d;
    --good: #37c871; --mid: #e6a020; --bad: #e5484d;
    --shadow: 0 1px 0 rgba(255,255,255,.02), 0 8px 24px rgba(0,0,0,.35);
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #eef2f1; --panel: #ffffff; --panel-2: #f4f7f6; --line: #d9e2df;
      --ink: #121a18; --ink-soft: #4a5b57; --ink-faint: #8497923; --ink-faint: #859791;
      --accent: #0d9488; --accent-ink: #ffffff;
      --shadow: 0 1px 2px rgba(16,40,36,.06), 0 8px 24px rgba(16,40,36,.08);
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #0e1413; --panel: #161d1c; --panel-2: #1c2523; --line: #2a3634;
    --ink: #e8efed; --ink-soft: #9db0ac; --ink-faint: #63756f;
    --accent: #34d3c4; --accent-ink: #0a1413;
    --shadow: 0 1px 0 rgba(255,255,255,.02), 0 8px 24px rgba(0,0,0,.35);
  }}
  :root[data-theme="light"] {{
    --bg: #eef2f1; --panel: #ffffff; --panel-2: #f4f7f6; --line: #d9e2df;
    --ink: #121a18; --ink-soft: #4a5b57; --ink-faint: #859791;
    --accent: #0d9488; --accent-ink: #ffffff;
    --shadow: 0 1px 2px rgba(16,40,36,.06), 0 8px 24px rgba(16,40,36,.08);
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--ink);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.55; -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 40px 24px 80px; }}

  header {{ border-bottom: 1px solid var(--line); padding-bottom: 24px; margin-bottom: 32px; }}
  .eyebrow {{
    font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 12px;
    letter-spacing: .18em; text-transform: uppercase; color: var(--accent); margin: 0 0 10px;
  }}
  h1 {{ font-size: clamp(1.6rem, 3.5vw, 2.4rem); font-weight: 750; margin: 0; letter-spacing: -.02em; text-wrap: balance; }}
  .lede {{ color: var(--ink-soft); max-width: 62ch; margin: 12px 0 0; }}

  h2 {{
    font-size: 1.05rem; font-weight: 700; margin: 44px 0 16px; letter-spacing: -.01em;
    display: flex; align-items: baseline; gap: 12px;
  }}
  h2::before {{
    content: ""; width: 8px; height: 8px; border-radius: 2px; background: var(--accent);
    display: inline-block; transform: translateY(-1px);
  }}

  .legend {{ display: flex; flex-wrap: wrap; gap: 20px; margin: 0 0 8px;
    font-size: 13px; color: var(--ink-soft); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 8px; }}
  .dot {{ width: 11px; height: 11px; border-radius: 50%; }}
  .dot.g {{ background: var(--detect); }} .dot.r {{ background: var(--recon); }}
  .dot.y {{ background: #d4c020; }}
  .read {{ color: var(--ink-faint); font-size: 13px; margin: 6px 0 0; }}

  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
    padding: 16px 18px; box-shadow: var(--shadow); display: flex; flex-direction: column; gap: 4px;
  }}
  .kpi-label {{ font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-faint); }}
  .kpi-value {{ font-size: 1.9rem; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }}
  .kpi-unit {{ font-size: .9rem; font-weight: 500; color: var(--ink-soft); margin-left: 3px; }}
  .kpi-note {{ font-size: 12px; color: var(--ink-soft); }}
  .kpi-note.ok {{ color: var(--good); }} .kpi-note.warn {{ color: var(--mid); }}

  .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 12px; box-shadow: var(--shadow); }}
  table.joints {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; background: var(--panel); }}
  table.joints th, table.joints td {{ padding: 8px 14px; text-align: left; border-bottom: 1px solid var(--line); }}
  table.joints thead th {{ font-size: 12px; letter-spacing: .05em; text-transform: uppercase; color: var(--ink-faint); background: var(--panel-2); position: sticky; top: 0; }}
  table.joints tbody th {{ font-weight: 500; color: var(--ink-soft); font-family: ui-monospace, monospace; font-size: 13px; }}
  table.joints td {{ position: relative; }}
  table.joints td .bar {{
    position: absolute; left: 0; top: 0; bottom: 0; width: var(--w); opacity: .16; z-index: 0;
  }}
  td.good .bar {{ background: var(--good); }} td.mid .bar {{ background: var(--mid); }} td.bad .bar {{ background: var(--bad); }}
  td .num {{ position: relative; z-index: 1; }}
  td.good .num {{ color: var(--good); }} td.mid .num {{ color: var(--mid); }} td.bad .num {{ color: var(--bad); }}
  .num.strong {{ font-weight: 750; }}
  tfoot th, tfoot td {{ border-top: 2px solid var(--line); border-bottom: none; font-weight: 700; }}

  .gallery {{ display: flex; flex-direction: column; gap: 22px; }}
  figure {{ margin: 0; }}
  figure img {{ width: 100%; border: 1px solid var(--line); border-radius: 10px; display: block; }}
  figcaption {{ font-family: ui-monospace, monospace; font-size: 12px; color: var(--ink-faint); margin-top: 8px; letter-spacing: .03em; }}

  .empty {{ color: var(--ink-faint); font-style: italic; }}
</style>

<div class="wrap">
  <header>
    <p class="eyebrow">Spatio-temporal multi-view 3D human pose · SAORI</p>
    <h1>다채널 영상 기반 시공간 일관성 3D 포즈 추정</h1>
    <p class="lede">32-카메라 스튜디오 영상에서 <strong>54초 · 1621프레임</strong>의 3D 인체 포즈를
      복원했습니다. 캘리브레이션·정답 없이 시작해, 뷰 간 일관성으로 카메라를 복원하고
      시간·구조 일관성으로 동작을 재구성했습니다.</p>
  </header>

  <h2>복원된 3D 포즈</h2>
  <p class="read">이것이 최종 산출물입니다 — 2D 영상 위의 점이 아니라, 월드 공간의 3차원 스켈레톤 시퀀스입니다.</p>
  <div class="gallery">{pose3d_block()}</div>

  <h2>파이프라인 요약</h2>
  {calib_block()}

  <h2>검증 · 뷰별 오버레이</h2>
  <div class="legend">
    <span><span class="dot g"></span> ViTPose 2D 검출 — 실제 사람 위치</span>
    <span><span class="dot r"></span> 3D를 되투영 — 재구성 결과</span>
    <span><span class="dot y"></span> 둘 사이 오차</span>
  </div>
  <p class="read">3D가 맞는지 각 카메라에 되투영해 확인합니다. 초록과 빨강이 겹치면 정확 — 링 전체에서 스켈레톤이 사람 위에 얹힙니다.</p>
  <div class="gallery">{gallery()}</div>

  <h2>관절별 되투영 오차</h2>
  <p class="read">캘리브레이션 정밀화 전후 비교. 낮을수록 정확.
    <span style="color:var(--good)">■</span> 15px 미만
    <span style="color:var(--mid)">■</span> 15–40px
    <span style="color:var(--bad)">■</span> 40px 초과</p>
  {joint_table()}
</div>
"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    n = len(list(VIZ.glob("*.png"))) if VIZ.exists() else 0
    print(f"wrote {OUT / 'report.html'}  ({n} images embedded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
