"""Visual components of the interface. Presentation only: no figure is computed or invented here."""
from __future__ import annotations
import html
import json

INK, COBALT, CORAL, SUN, MINT, PAPER = "#121A4A", "#2F45E0", "#FF5C46", "#FFC933", "#0FA882", "#F2F4FF"

# One colour and one sentence per page: (background, text colour, title, description)
PAGES = {
    "Overview": (COBALT, "#FFFFFF", "How reliable are the forecasts?", "54 retail categories from the UCI Online Retail study. Compare the same four models across two evaluation protocols."),
    "Data Explorer": (MINT, INK, "Walk the aisles", "Search a category, see where the model helps and where it does not."),
    "Forecast Lab": (SUN, INK, "Move the horizon", "Change the lead time and the demand window, then watch the error react."),
    "Model Benchmark": (CORAL, INK, "Model face-off", "Compare the final models, then the exploratory TabFM study."),
    "Validation": (INK, "#FFFFFF", "Can we trust the score?", "Random split against purged chronological split."),
    "Uncertainty": ("#C9B8FF", INK, "How sure is the forecast?", "Q10, Q50 and Q90 intervals, and how often reality falls inside."),
}


def banner(page, status):
    bg, fg, title, desc = PAGES[page]
    return (f'<div class="banner" style="background:{bg};color:{fg}">'
            f'<div class="banner-status"><i></i>{html.escape(status)}</div>'
            f'<h1 style="color:{fg}">{html.escape(title)}</h1><p style="color:{fg}">{html.escape(desc)}</p></div>')


def horizon_ribbon(x, y):
    """Time axis drawn to scale, so X and Y visibly stretch."""
    return (f'<div class="ribbon" role="img" aria-label="Lead time {y} days, forecast window {x} days">'
            f'<div class="seg past" style="flex:14"><b>Through t−1</b>Past sales and features</div>'
            f'<div class="seg lead" style="flex:{max(y, 6)}"><b>Y = {y} days</b>Lead time</div>'
            f'<div class="seg target" style="flex:{x}"><b>X = {x} days</b>Total, t+{y} to t+{y + x - 1}</div></div>')


def split_race(rows):
    """rows: [category, random WAPE, purged WAPE]. Each dot slides between the two protocols."""
    data = json.dumps(rows).replace("<", "\\u003c")
    return """<!doctype html><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Instrument+Sans:wght@400;600&display=swap');
*{box-sizing:border-box}body{margin:0;font-family:'Instrument Sans',system-ui,sans-serif;color:#121A4A;background:#fff;border-radius:22px;overflow:hidden}
.top{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between;align-items:center;padding:18px 22px 0}
.seg{display:inline-flex;background:#F2F4FF;border-radius:99px;padding:4px}
button{font:600 14px 'Instrument Sans',system-ui;border:0;background:none;color:#121A4A;padding:9px 18px;border-radius:99px;cursor:pointer}
button[aria-pressed=true]{background:#121A4A;color:#fff}button:focus-visible{outline:3px solid #FF5C46}
.med{font:800 38px 'Bricolage Grotesque',system-ui;line-height:1;text-align:right}.med small{display:block;font:400 12px 'Instrument Sans',system-ui;color:#59618c}
svg{width:100%;height:290px;display:block}circle{transition:cx .9s cubic-bezier(.65,0,.25,1),cy .9s cubic-bezier(.65,0,.25,1),fill .9s;stroke:#fff;stroke-width:1.5;cursor:pointer}
circle.on{stroke:#121A4A;stroke-width:3}
.info{padding:0 22px;font-size:14px;min-height:22px}
@media(prefers-reduced-motion:reduce){circle{transition:none}}
</style>
<div class="top"><div class="seg"><button id="r" aria-pressed="true">Random split</button><button id="p" aria-pressed="false">Purged split</button></div>
<div class="med"><span id="m"></span><small>median test WAPE, validation-selected models</small></div></div>
<svg id="s" aria-label="Test WAPE per category"></svg><div class="info" id="i">Each dot is a category. Hover or tap one to follow it.</div>
<script>
const D=__DATA__,S=document.getElementById('s'),NS='http://www.w3.org/2000/svg';
let mode=1,sel=null,dots=[];
const max=Math.ceil(Math.max(...D.flatMap(d=>[d[1],d[2]]))/10)*10;
const med=a=>{a=[...a].sort((x,y)=>x-y);const n=a.length>>1;return a.length%2?a[n]:(a[n-1]+a[n])/2};
function el(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);S.appendChild(e);return e}
function build(){S.innerHTML='';const W=S.clientWidth,X=v=>24+v/max*(W-48);
for(let v=0;v<=max;v+=max>100?40:max>50?20:10){el('line',{x1:X(v),x2:X(v),y1:8,y2:262,stroke:'#E3E7FA'});el('text',{x:X(v),y:282,'text-anchor':'middle','font-size':12,fill:'#59618c'}).textContent=v+'%'}
const R=W<520?4:6.5;
const layout=k=>{const placed=[];D.map((d,i)=>[d[k],i]).sort((a,b)=>a[0]-b[0]).forEach(([v,i])=>{const x=X(v);let n=0,y=135;
while(n<200){const o=(n%2?1:-1)*Math.ceil(n/2)*(R*2+1);y=135+o;if(!placed.some(q=>q&&Math.hypot(q.x-x,q.y-y)<R*2+1))break;n++}placed[i]={x,y:Math.max(12,Math.min(256,y))}});return placed};
const L=[null,layout(1),layout(2)];
dots=D.map((d,i)=>{const c=el('circle',{r:R,tabindex:0});c.setAttribute('aria-label',d[0]);const pick=()=>{sel=i;info()};c.onmouseenter=c.onclick=c.onfocus=pick;return c});
dots.L=L;draw()}
function draw(){dots.forEach((c,i)=>{const p=dots.L[mode][i];c.style.cx=p.x+'px';c.style.cy=p.y+'px';c.setAttribute('cx',p.x);c.setAttribute('cy',p.y);
c.style.fill=mode==1?'#2F45E0':(D[i][2]>D[i][1]?'#FF5C46':'#0FA882')});
document.getElementById('m').textContent=med(D.map(d=>d[mode])).toFixed(1)+'%';info()}
function info(){dots.forEach((c,i)=>c.classList.toggle('on',i===sel));const t=document.getElementById('i');
if(sel===null){t.textContent=mode==1?'Each dot is a category. Switch to the purged split.':'Coral: higher error once purged. Green: lower.';return}
const d=D[sel],g=d[2]-d[1];t.textContent=d[0]+': '+d[1].toFixed(1)+'% random, '+d[2].toFixed(1)+'% purged ('+(g>=0?'+':'')+g.toFixed(1)+' points)'}
[['r',1],['p',2]].forEach(([id,m])=>document.getElementById(id).onclick=()=>{mode=m;document.getElementById('r').setAttribute('aria-pressed',m==1);document.getElementById('p').setAttribute('aria-pressed',m==2);draw()});
let w=0;new ResizeObserver(()=>{if(S.clientWidth&&S.clientWidth!==w){w=S.clientWidth;build()}}).observe(S);
</script>""".replace("__DATA__", data)
