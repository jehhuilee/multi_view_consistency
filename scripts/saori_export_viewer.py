"""Export the reconstructed 3D pose as a self-contained interactive HTML player.

The static renders prove correctness; this lets the result be watched and rotated. It bakes
the (T,J,3) trajectory into an inline JSON and ships a small Canvas player — orbit with the
mouse, play/scrub the 54 seconds, toggle baseline vs refined to see temporal smoothing live.
No external libraries (Artifact CSP blocks them); all maths is in the page.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUT = Path("/home/imlab/FVT_pose_estimation/outputs/saori")

SKELETON = [
    [5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16],
    [5, 6], [11, 12], [5, 11], [6, 12], [0, 5], [0, 6],
]
# left limbs vs right limbs, so the player can colour them and orientation reads clearly
LEFT = {5, 7, 9, 11, 13, 15}


def orient(X: torch.Tensor) -> torch.Tensor:
    up = (X[:, [5, 6]].mean(1) - X[:, [11, 12]].mean(1)).mean(0)
    up = up / up.norm()
    z = torch.tensor([0.0, 0.0, 1.0])
    v = torch.cross(up, z, dim=0)
    s, c = v.norm(), (up @ z)
    if s > 1e-6:
        vx = torch.tensor([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = torch.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
        X = X @ R.T
    # centre horizontally, put feet near z=0, normalise scale to ~1.8 (human height)
    X = X - X.reshape(-1, 3).mean(0)
    X = X / (X[:, [15, 16]].mean(1)[:, 2].std() + X.std()) * 1.0
    return X


def pack(X: torch.Tensor, step: int) -> list:
    X = X[::step]
    return [[[round(float(v), 3) for v in j] for j in frame] for frame in X.tolist()]


def main() -> int:
    step = 1
    ref = orient(torch.load(OUT / "pose3d_refined.pt", map_location="cpu")["X"])
    base = orient(torch.load(OUT / "pose3d_baseline.pt", map_location="cpu")["X"])
    fps = round(29.97 / step, 2)

    data = {
        "skeleton": SKELETON,
        "left": sorted(LEFT),
        "fps": fps,
        "refined": pack(ref, step),
        "baseline": pack(base, step),
    }
    payload = json.dumps(data, separators=(",", ":"))

    html = """<title>SAORI · 3D 포즈 플레이어</title>
<style>
  :root{color-scheme:light dark;--bg:#0e1413;--panel:#161d1c;--line:#2a3634;--ink:#e8efed;--soft:#9db0ac;--accent:#34d3c4;--l:#e5484d;--r:#3b82f6}
  @media(prefers-color-scheme:light){:root{--bg:#eef2f1;--panel:#fff;--line:#d9e2df;--ink:#121a18;--soft:#4a5b57;--accent:#0d9488}}
  :root[data-theme=light]{--bg:#eef2f1;--panel:#fff;--line:#d9e2df;--ink:#121a18;--soft:#4a5b57;--accent:#0d9488}
  :root[data-theme=dark]{--bg:#0e1413;--panel:#161d1c;--line:#2a3634;--ink:#e8efed;--soft:#9db0ac;--accent:#34d3c4}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:ui-sans-serif,system-ui,sans-serif}
  .wrap{max-width:900px;margin:0 auto;padding:28px 20px 60px}
  h1{font-size:1.3rem;margin:0 0 4px}
  p.sub{color:var(--soft);margin:0 0 18px;font-size:14px}
  .stage{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden}
  canvas{display:block;width:100%;height:auto;touch-action:none;cursor:grab}
  canvas:active{cursor:grabbing}
  .ctl{display:flex;align-items:center;gap:14px;padding:12px 16px;border-top:1px solid var(--line);flex-wrap:wrap}
  button{background:var(--accent);color:#04100e;border:0;border-radius:8px;padding:8px 16px;font-weight:650;cursor:pointer;font-size:14px}
  button.ghost{background:transparent;color:var(--soft);border:1px solid var(--line)}
  button.ghost.on{color:var(--ink);border-color:var(--accent)}
  input[type=range]{flex:1;min-width:140px;accent-color:var(--accent)}
  .t{font-variant-numeric:tabular-nums;color:var(--soft);font-size:13px;min-width:96px}
  .legend{display:flex;gap:16px;font-size:12px;color:var(--soft);margin-top:12px}
  .legend b{display:inline-block;width:22px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
  .hint{color:var(--soft);font-size:12px;margin-top:10px}
</style>
<div class="wrap">
  <h1>SAORI — 복원된 3D 포즈</h1>
  <p class="sub">32-카메라 영상에서 복원한 54초 3D 인체 포즈. 드래그로 회전, 재생으로 동작 확인.</p>
  <div class="stage">
    <canvas id="c" width="880" height="560"></canvas>
    <div class="ctl">
      <button id="play">▶ 재생</button>
      <input type="range" id="seek" min="0" value="0" step="1">
      <span class="t" id="time">0.0s</span>
      <button class="ghost on" id="mode">refined</button>
      <button class="ghost on" id="spin">자동회전</button>
    </div>
  </div>
  <div class="legend">
    <span><b style="background:var(--l)"></b>왼쪽 팔·다리</span>
    <span><b style="background:var(--r)"></b>오른쪽 팔·다리</span>
    <span><b style="background:var(--soft)"></b>몸통</span>
  </div>
  <p class="hint">refined = 시공간 일관성 적용 · baseline = 프레임별 삼각측량. 버튼으로 전환해 떨림 차이를 비교하세요.</p>
</div>
<script id="D" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('D').textContent);
const cv=document.getElementById('c'),cx=cv.getContext('2d');
const seek=document.getElementById('seek'),tlab=document.getElementById('time');
const btn=document.getElementById('play'),modeb=document.getElementById('mode'),spinb=document.getElementById('spin');
const L=new Set(D.left), N=D.refined.length; seek.max=N-1;
let mode='refined',frame=0,playing=false,spin=true,yaw=0.6,pitch=-0.15,drag=null;
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function proj(p,w,h){
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  let x=p[0]*cy - p[1]*sy, y=p[0]*sy + p[1]*cy, z=p[2];
  let y2=y*cp - z*sp, z2=y*cp*0+ y*sp + z*cp; // rotate about x
  const s=Math.min(w,h)*0.34;
  return [w/2 + x*s, h*0.52 - z2*s]; // z up
}
function draw(){
  const w=cv.width,h=cv.height; cx.clearRect(0,0,w,h);
  const P=D[mode][frame]; if(!P)return;
  // floor grid
  cx.strokeStyle=css('--line'); cx.lineWidth=1; cx.globalAlpha=.6;
  for(let g=-2;g<=2;g++){
    const a=proj([g*0.5,-1,0],w,h),b=proj([g*0.5,1,0],w,h);
    const c=proj([-1,g*0.5,0],w,h),d=proj([1,g*0.5,0],w,h);
    cx.beginPath();cx.moveTo(a[0],a[1]);cx.lineTo(b[0],b[1]);cx.stroke();
    cx.beginPath();cx.moveTo(c[0],c[1]);cx.lineTo(d[0],d[1]);cx.stroke();
  }
  cx.globalAlpha=1;
  for(const [a,b] of D.skeleton){
    const pa=proj(P[a],w,h),pb=proj(P[b],w,h);
    const isL=L.has(a)&&L.has(b), isR=(!L.has(a))&&(!L.has(b))&&(a>4&&b>4);
    cx.strokeStyle= isL?css('--l'): (a>=5&&b>=5&&!isL&&!( [5,11].includes(a))? css('--r'):css('--soft'));
    cx.lineWidth=4; cx.lineCap='round';
    cx.beginPath();cx.moveTo(pa[0],pa[1]);cx.lineTo(pb[0],pb[1]);cx.stroke();
  }
  for(let j=0;j<P.length;j++){const p=proj(P[j],w,h);
    cx.fillStyle= L.has(j)?css('--l'):(j>4?css('--r'):css('--soft'));
    cx.beginPath();cx.arc(p[0],p[1],4,0,7);cx.fill();}
}
function tick(){
  if(spin&&!drag)yaw+=0.006;
  if(playing){frame=(frame+1)%N; seek.value=frame;}
  tlab.textContent=(frame/D.fps).toFixed(1)+'s';
  draw(); requestAnimationFrame(tick);
}
btn.onclick=()=>{playing=!playing;btn.textContent=playing?'❚❚ 정지':'▶ 재생'};
seek.oninput=()=>{frame=+seek.value;playing=false;btn.textContent='▶ 재생'};
modeb.onclick=()=>{mode=mode==='refined'?'baseline':'refined';modeb.textContent=mode};
spinb.onclick=()=>{spin=!spin;spinb.classList.toggle('on',spin)};
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)});
cv.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.01;pitch+=(e.clientY-drag[1])*0.01;pitch=Math.max(-1.2,Math.min(1.2,pitch));drag=[e.clientX,e.clientY]});
cv.addEventListener('pointerup',()=>drag=null);
tick();
</script>
"""
    html = html.replace("__DATA__", payload)
    (OUT / "player.html").write_text(html, encoding="utf-8")
    kb = len(html) // 1024
    print(f"wrote {OUT / 'player.html'}  ({len(data['refined'])} frames, {kb} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
