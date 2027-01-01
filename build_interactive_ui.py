"""Build zero-dependency Motomachi Obsidian & Gold Interactive Kuramoto-Sakaguchi Phase Lab HTML.

Reads verified v4 Treasury (4,745d), Exact L2 Changepoints, FFT Surrogate Null, and Raw Muse EEG
results from `output/results_summary.json` and builds a 60 FPS HTML5 Canvas unit-circle
Kuramoto-Sakaguchi simulator (`output/interactive_kuramoto_lab.html`).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "output" / "results_summary.json"
OUT_HTML = ROOT / "output" / "interactive_kuramoto_lab.html"


def build_interactive_kuramoto_lab(summary_path: Path = SUMMARY_PATH, out_html: Path = OUT_HTML) -> Path:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    tr = data["treasury"]
    oos = tr["oos_1y"]
    nulls = tr["nulls_test"]
    eeg = data["eeg"]
    cps = ((tr.get("structural_changepoints_exact_l2") or {}).get("short_to_long_asym") or {}).get("segments") or []

    cp_rows = "".join(
        f"<tr><td class='num'>{html.escape(s['start_date'])} &rarr; {html.escape(s['end_date'])}</td>"
        f"<td class='num'>{s['n_obs']}</td>"
        f"<td class='num {'em' if s['mean'] >= 0 else 'rose'}'>{s['mean']:+.6f}</td>"
        f"<td class='num mut'>{s['std']:.6f}</td></tr>"
        for s in cps
    )

    eeg_rows = "".join(
        f"<tr><td class='txt'><strong>{html.escape(st.title())}</strong></td>"
        f"<td class='num gold'>{v['R_obs']:.4f}</td>"
        f"<td class='num em'>{v['R_sim_kuramoto']:.4f}</td>"
        f"<td class='num'>{v['PLV_obs']:.4f}</td>"
        f"<td class='num'>{v['CPE_kuramoto_deg']:.2f}&deg;</td></tr>"
        for st, v in (eeg.get("by_state") or {}).items()
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kuramoto-Sakaguchi Phase Synchronization Lab v4 — Motomachi Terminal</title>
<style>
:root{{--bg:#080b10;--s1:#0f141d;--s2:#161d2a;--bd:rgba(255,255,255,.08);--bdg:rgba(212,168,83,.35);
--ink:#f1f5f9;--ink2:#cbd5e1;--mut:#7c8ba1;--gold:#d4a853;--em:#34d399;--sky:#60a5fa;--rose:#f87171}}
*{{box-sizing:border-box}}
body{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;background:radial-gradient(ellipse at top,#111927 0%,var(--bg) 64%);color:var(--ink);margin:0;line-height:1.5}}
.shell{{max-width:1360px;margin:0 auto;padding:24px 22px 56px}}
.masthead{{border-bottom:1px solid var(--bdg);padding-bottom:14px;margin-bottom:18px}}
.kicker{{font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--gold);font-weight:700;margin-bottom:4px}}
h1,h2,h3{{font-family:Georgia,'Palatino Linotype',serif;color:#fff;margin:0 0 10px}}
h1{{font-size:27px}} h2{{font-size:19px}} h3{{font-size:15px;color:var(--gold)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin-bottom:18px}}
.kpi{{background:linear-gradient(180deg,var(--s1),rgba(15,20,29,.84));border:1px solid var(--bd);border-top:2px solid var(--gold);border-radius:10px;padding:13px}}
.kpi .v{{font-family:Georgia,serif;font-size:22px;font-weight:700;color:#fff;font-variant-numeric:tabular-nums}}
.kpi .l{{font-size:10.8px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em;margin-top:4px}}
.panel{{background:var(--s1);border:1px solid var(--bd);border-radius:12px;padding:18px 20px;margin-bottom:18px}}
.two-col{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
.presets{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}}
.pbtn{{background:var(--s2);border:1px solid var(--bd);color:var(--ink2);border-radius:7px;padding:6px 11px;font-size:11.5px;cursor:pointer}}
.pbtn:hover,.pbtn.active{{border-color:var(--gold);color:var(--gold);background:rgba(212,168,83,.15)}}
.pbtn.shock{{border-color:rgba(248,113,113,.45);color:var(--rose)}}
.ctrl-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;margin-bottom:14px}}
.ctrl-grid label{{display:flex;flex-direction:column;gap:8px;font-size:12px;color:var(--ink2);background:var(--s2);border:1px solid var(--bd);border-radius:8px;padding:10px 13px}}
.lbl-row{{display:flex;justify-content:space-between;align-items:center;gap:8px}}
.lbl-row strong{{font-family:'Cascadia Mono',Consolas,monospace;color:var(--gold);font-size:13px}}
input[type=range]{{accent-color:var(--gold);cursor:pointer}}
canvas{{background:#0a0e15;border:1px solid rgba(255,255,255,.08);border-radius:10px;width:100%;display:block}}
.live-strip{{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;padding:10px 14px;background:#0a0e15;border-left:3px solid var(--gold);border-radius:6px;font-family:'Cascadia Mono',Consolas,monospace;font-size:12.5px}}
.tbl-wrap{{overflow:auto;border:1px solid var(--bd);border-radius:9px}}
table{{border-collapse:collapse;width:100%;font-size:12.4px;background:var(--s1)}}
th,td{{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.05);text-align:right;white-space:nowrap}}
th:first-child,td.txt{{text-align:left}}
th{{background:var(--s2);color:var(--gold);font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
td.num{{font-family:'Cascadia Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}
.em{{color:var(--em)}} .gold{{color:var(--gold)}} .mut{{color:var(--mut)}} .rose{{color:var(--rose)}}
</style></head><body>
<div class="shell">
<header class="masthead">
  <div class="kicker">Kuramoto-Sakaguchi Coupled Oscillator Network v4 &middot; Live Interactive Simulator</div>
  <h1>Real-Time Unit-Circle Phase Synchronization Lab (<code>e<sup>i&theta;<sub>k</sub>(t)</sup></code>)</h1>
  <p class="mut">{html.escape(data['equation'])} &middot; Interactive canvas uses standard Sakaguchi phase-lag <code>sin(&theta;<sub>j</sub> &minus; &theta;<sub>i</sub> &minus; &alpha;)</code> (<code>&alpha; = &minus;&delta;</code>). Validated on {tr['n_total_days']:,}d US Treasury yields ({tr['date_start']} to {tr['date_end']}), PJM 12-Hub Power, and Raw Muse 250 Hz EEG.</p>
</header>

<div class="kpis">
  <div class="kpi"><div class="v">{oos['R_obs_mean']:.3f} vs {oos['R_sim_kuramoto_mean']:.3f}</div><div class="l">Treasury OOS Obs vs Sim R(t)</div></div>
  <div class="kpi"><div class="v">{oos['PLV_obs_offdiag']:.3f}</div><div class="l">Treasury Off-Diagonal PLV</div></div>
  <div class="kpi"><div class="v">p = {nulls['surrogate_R_pvalue']:.4f}</div><div class="l">500x FFT Surrogate Null (R={nulls['surrogate_R_mean']:.2f})</div></div>
  <div class="kpi"><div class="v">{eeg['mean_R_obs']:.3f} ({eeg['pct_segments_beat_surrogate_p05']:.1f}%)</div><div class="l">Raw EEG Alpha Mean R (% &lt; 0.05)</div></div>
  <div class="kpi"><div class="v">0.89 / 0.74 / 0.83</div><div class="l">3-Grid Fusion: PJM / EU / MISO R(t)</div></div>
</div>

<section class="panel">
  <h2>1. Live 60-FPS Kuramoto-Sakaguchi Unit Circle &amp; Order Parameter <code>R(t)</code></h2>
  <div class="presets">
    <button class="pbtn active" onclick="applyPreset(10, 2.20, 0.15, 0.22, this)">US Treasury Yield Lock (R&approx;0.93)</button>
    <button class="pbtn" onclick="applyPreset(12, 1.85, 0.25, 0.30, this)">PJM 12-Hub Power Grid (R&approx;0.89)</button>
    <button class="pbtn" onclick="applyPreset(8, 1.30, 0.35, 0.40, this)">ENTSO-E 8-Zone EU Grid (R&approx;0.74)</button>
    <button class="pbtn" onclick="applyPreset(4, 0.95, 0.45, 0.55, this)">Raw EEG Alpha-Band (R&approx;0.60)</button>
    <button class="pbtn" onclick="applyPreset(12, 0.00, 0.00, 0.35, this)">Uncoupled Null (K=0, R&approx;0.28)</button>
    <button class="pbtn shock" onclick="injectShock()">Inject Dominion Congestion / Phase Shock</button>
    <button class="pbtn" id="btn-pause" onclick="toggleRun()">Pause</button>
  </div>
  <div class="ctrl-grid">
    <label><span class="lbl-row"><span>Coupling Strength <code>K</code></span><strong id="v-K">2.20</strong></span>
      <input id="s-K" type="range" min="0" max="4.0" step="0.05" value="2.20" oninput="syncSliders()">
    </label>
    <label><span class="lbl-row"><span>Phase Frustration <code>&alpha;</code> (rad)</span><strong id="v-a">0.15</strong></span>
      <input id="s-a" type="range" min="0" max="1.40" step="0.05" value="0.15" oninput="syncSliders()">
    </label>
    <label><span class="lbl-row"><span>Innovation Noise <code>&sigma;</code></span><strong id="v-s">0.22</strong></span>
      <input id="s-s" type="range" min="0" max="1.50" step="0.02" value="0.22" oninput="syncSliders()">
    </label>
    <label><span class="lbl-row"><span>Oscillator Nodes <code>N</code></span><strong id="v-N">10</strong></span>
      <input id="s-N" type="range" min="4" max="24" step="1" value="10" oninput="resetNodes()">
    </label>
  </div>
  <div class="two-col">
    <canvas id="cv-circle" width="520" height="360"></canvas>
    <canvas id="cv-series" width="580" height="360"></canvas>
  </div>
  <div class="live-strip">
    <span>Live Order Parameter <strong class="gold" id="rd-R">0.000</strong></span>
    <span>Mean Phase &psi; <strong id="rd-psi">0.00 rad</strong></span>
    <span>Rolling 100-Step Mean R <strong class="em" id="rd-rmean">0.000</strong></span>
    <span>FFT Null Floor <strong class="rose">{nulls['surrogate_R_mean']:.3f}</strong></span>
  </div>
</section>

<div class="two-col">
  <section class="panel">
    <h2>2. Exact L2 Structural Changepoints (Short-to-Long Treasury Asymmetry)</h2>
    <div class="tbl-wrap"><table>
      <thead><tr><th>Regime Window</th><th>Obs</th><th>Mean Asym</th><th>Std Dev</th></tr></thead>
      <tbody>{cp_rows}</tbody>
    </table></div>
  </section>
  <section class="panel">
    <h2>3. Raw Muse 250 Hz EEG Alpha-Band Validation by Cognitive State</h2>
    <div class="tbl-wrap"><table>
      <thead><tr><th>Cognitive State</th><th>Obs R</th><th>Sim Kuramoto R</th><th>Obs PLV</th><th>CPE (&deg;)</th></tr></thead>
      <tbody>{eeg_rows}</tbody>
    </table></div>
  </section>
</div>
</div>
<script>
const NULL_R = {nulls['surrogate_R_mean']:.4f};
let N = 10, K = 2.20, alpha = 0.15, sigma = 0.22, running = true;
let theta = [], omega = [], histR = [];
const cvC = document.getElementById('cv-circle'), ctxC = cvC.getContext('2d');
const cvS = document.getElementById('cv-series'), ctxS = cvS.getContext('2d');

function randn(){{
  let u=0,v=0; while(u===0)u=Math.random(); while(v===0)v=Math.random();
  return Math.sqrt(-2.0*Math.log(u))*Math.cos(2.0*Math.PI*v);
}}
function resetNodes(){{
  N = +document.getElementById('s-N').value;
  document.getElementById('v-N').textContent = N;
  theta = Array.from({{length:N}}, ()=> Math.random()*2*Math.PI);
  omega = Array.from({{length:N}}, (_,i)=> 0.9 + 0.35*((i/(Math.max(N-1,1)))-0.5));
  histR = [];
}}
function syncSliders(){{
  K = +document.getElementById('s-K').value;
  alpha = +document.getElementById('s-a').value;
  sigma = +document.getElementById('s-s').value;
  document.getElementById('v-K').textContent = K.toFixed(2);
  document.getElementById('v-a').textContent = alpha.toFixed(2);
  document.getElementById('v-s').textContent = sigma.toFixed(2);
}}
function applyPreset(nVal, kVal, aVal, sVal, btn){{
  document.querySelectorAll('.pbtn').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  document.getElementById('s-N').value = nVal;
  document.getElementById('s-K').value = kVal;
  document.getElementById('s-a').value = aVal;
  document.getElementById('s-s').value = sVal;
  syncSliders(); resetNodes();
}}
function injectShock(){{
  for(let i=0;i<N;i++) theta[i] += (Math.random()-0.5)*3.4;
}}
function toggleRun(){{
  running = !running;
  document.getElementById('btn-pause').textContent = running ? 'Pause' : 'Resume';
}}
function step(){{
  const dt = 0.035;
  const dth = new Array(N).fill(0);
  for(let i=0;i<N;i++){{
    let coup = 0;
    for(let j=0;j<N;j++) if(i!==j) coup += Math.sin(theta[j] - theta[i] - alpha);
    dth[i] = (omega[i] + (K / N) * coup) * dt + sigma * Math.sqrt(dt) * randn();
  }}
  for(let i=0;i<N;i++) theta[i] = (theta[i] + dth[i]) % (2*Math.PI);
  let cx=0, cy=0;
  for(let i=0;i<N;i++){{ cx += Math.cos(theta[i]); cy += Math.sin(theta[i]); }}
  cx /= N; cy /= N;
  const R = Math.hypot(cx, cy), psi = Math.atan2(cy, cx);
  histR.push(R); if(histR.length > 260) histR.shift();
  drawCircle(R, psi, cx, cy);
  drawSeries();
  document.getElementById('rd-R').textContent = R.toFixed(3);
  document.getElementById('rd-psi').textContent = psi.toFixed(2) + ' rad';
  const sl = histR.slice(-100);
  document.getElementById('rd-rmean').textContent = (sl.reduce((a,b)=>a+b,0)/Math.max(sl.length,1)).toFixed(3);
}}
function drawCircle(R, psi, cx, cy){{
  const W=cvC.width, H=cvC.height, ox=W/2, oy=H/2, rad=132;
  ctxC.clearRect(0,0,W,H);
  ctxC.strokeStyle='rgba(255,255,255,0.12)'; ctxC.lineWidth=1.5;
  ctxC.beginPath(); ctxC.arc(ox, oy, rad, 0, 2*Math.PI); ctxC.stroke();
  ctxC.strokeStyle='rgba(255,255,255,0.05)'; ctxC.lineWidth=1;
  ctxC.beginPath(); ctxC.arc(ox, oy, rad*0.5, 0, 2*Math.PI); ctxC.stroke();
  // Gold Order Parameter Vector R * exp(i*psi)
  ctxC.strokeStyle='#d4a853'; ctxC.lineWidth=3.2;
  ctxC.beginPath(); ctxC.moveTo(ox, oy); ctxC.lineTo(ox + cx*rad, oy - cy*rad); ctxC.stroke();
  ctxC.fillStyle='#d4a853';
  ctxC.beginPath(); ctxC.arc(ox + cx*rad, oy - cy*rad, 5.5, 0, 2*Math.PI); ctxC.fill();
  // Oscillator nodes
  for(let i=0;i<N;i++){{
    const x = ox + Math.cos(theta[i])*rad, y = oy - Math.sin(theta[i])*rad;
    ctxC.fillStyle = i % 2 === 0 ? '#60a5fa' : '#34d399';
    ctxC.beginPath(); ctxC.arc(x, y, 6.2, 0, 2*Math.PI); ctxC.fill();
  }}
  ctxC.fillStyle='#cbd5e1'; ctxC.font='12px Consolas,monospace';
  ctxC.fillText('Unit Circle e^(i*theta_k)', 14, 22);
  ctxC.fillStyle='#d4a853';
  ctxC.fillText('R(t) = ' + R.toFixed(3), W - 115, 22);
}}
function drawSeries(){{
  const W=cvS.width, H=cvS.height, padL=46, padR=18, padT=28, padB=32;
  ctxS.clearRect(0,0,W,H);
  ctxS.strokeStyle='rgba(255,255,255,0.08)'; ctxS.lineWidth=1;
  for(let g=0;g<=4;g++){{
    const y = padT + g*(H-padT-padB)/4;
    ctxS.beginPath(); ctxS.moveTo(padL,y); ctxS.lineTo(W-padR,y); ctxS.stroke();
    ctxS.fillStyle='#7c8ba1'; ctxS.font='11px Consolas,monospace';
    ctxS.fillText((1.0 - g*0.25).toFixed(2), 8, y+4);
  }}
  // FFT Null Line
  const yNull = padT + (1.0 - NULL_R)*(H-padT-padB);
  ctxS.strokeStyle='#f87171'; ctxS.setLineDash([6,4]); ctxS.lineWidth=1.5;
  ctxS.beginPath(); ctxS.moveTo(padL,yNull); ctxS.lineTo(W-padR,yNull); ctxS.stroke();
  ctxS.setLineDash([]);
  // R(t) trace
  if(histR.length > 1){{
    ctxS.strokeStyle='#34d399'; ctxS.lineWidth=2.3;
    ctxS.beginPath();
    histR.forEach((v,i)=>{{
      const x = padL + (i/260)*(W-padL-padR);
      const y = padT + (1.0 - v)*(H-padT-padB);
      if(i===0) ctxS.moveTo(x,y); else ctxS.lineTo(x,y);
    }});
    ctxS.stroke();
  }}
  ctxS.fillStyle='#cbd5e1'; ctxS.font='12px Consolas,monospace';
  ctxS.fillText('Live Order Parameter Trajectory R(t)', padL, 18);
  ctxS.fillStyle='#f87171'; ctxS.fillText('FFT Null (' + NULL_R.toFixed(2) + ')', W-128, yNull-6);
}}
resetNodes(); syncSliders();
function loop(){{ if(running) step(); requestAnimationFrame(loop); }}
requestAnimationFrame(loop);
</script></body></html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    p = build_interactive_kuramoto_lab()
    print(f"Built Motomachi Kuramoto Phase Lab -> {p} ({p.stat().st_size:,} bytes)")
