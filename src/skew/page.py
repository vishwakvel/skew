"""The live page for paper trading: one HTML file, rewritten every minute.

    python -m skew.page        writes data/paper/live.html until stopped

It shows training coins only. Held-out coins appear as a count of coins being traded.
"""

import json
import os
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from skew.paper import MAKERS, ROOT
from skew.windows import SEC

NAMES = {"agent": "RL agent", "rule": "Tuned rule", "glft": "GLFT"}


def gather(root: Path = ROOT, now: float | None = None) -> dict:
    """Totals so far at the end of each window, and by coin. Costs are in bps of a fill."""
    now = now or time.time()
    alive = [json.loads(p.read_text()) for p in root.glob("alive-*.json")]
    fresh = [a for a in alive if now - a["now"] / SEC < 10]
    by_start, by_coin = defaultdict(list), defaultdict(lambda: [0.0, 0.0])
    for p in root.glob("results-*.jsonl"):
        for line in p.read_text().splitlines():
            if not line.endswith("}"):  # still being written
                continue
            r = json.loads(line)
            by_start[r["start"]].append(r)
            for k, x in enumerate((r["closing"] - r["profit"], r["fills"])):
                by_coin[r["coin"], r["maker"]][k] += x
    total, points = {m: [0.0, 0.0] for m in MAKERS}, []
    for start in sorted(by_start):
        for r in by_start[start]:
            total[r["maker"]][0] += r["closing"] - r["profit"]
            total[r["maker"]][1] += r["fills"]
        points.append({"t": start // 1000} | {m: _cost(total[m]) for m in MAKERS})
    coins = sorted({c for c, _ in by_coin})
    return {
        "written": datetime.fromtimestamp(now, UTC).strftime("%d %b %Y, %H:%M UTC"),
        "alive": len(alive) > 0 and len(fresh) == len(alive),
        "trading": sum(len(a["trading"]) for a in fresh),
        "names": NAMES,
        "fills": {m: round(total[m][1]) for m in MAKERS},
        "points": points,
        "coins": [{"coin": c} | {m: _cost(by_coin[c, m]) for m in MAKERS} for c in coins],
    }


def _cost(x: list[float]) -> float | None:
    return round(x[0] / x[1], 3) if x[1] else None


def write(root: Path = ROOT) -> None:
    safe = json.dumps(gather(root)).replace("<", "\\u003c")
    new = root / "live.html.new"
    new.write_text(PAGE.replace("/*DATA*/null", safe))
    os.replace(new, root / "live.html")  # a reader never sees half a page


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Skew, live paper trading</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--line:#e6e6e6;--agent:#257de0;--rule:#f47230;--glft:#00b894}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;
--agent:#338ced;--rule:#e76624;--glft:#00a888}}
body{margin:0 auto;max-width:920px;padding:32px 20px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:26px;margin:0}h2{font-size:18px;margin:36px 0 4px}p{margin:4px 0;color:var(--soft);max-width:68ch}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:28px 0 0}
.tiles div{border-top:1px solid var(--line);padding-top:10px}.big{font-size:32px;font-weight:600;display:block;line-height:1.2}
.key{display:inline-block;width:16px;height:0;border-top:3px solid;vertical-align:middle;margin-right:7px}
small{color:var(--soft);font-size:14px}#plot{position:relative;margin-top:12px}svg{display:block;width:100%;height:300px}
svg text{fill:var(--soft);font-size:13px}#tip{position:absolute;top:0;pointer-events:none;background:var(--bg);
border:1px solid var(--line);border-radius:6px;padding:8px 10px;font-size:14px;white-space:nowrap}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:6px 8px;text-align:right;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left}
@media(max-width:520px){.big{font-size:24px}.tiles{gap:12px}}
</style></head><body>
<h1>Skew, live paper trading</h1><p id="state"></p><div class="tiles" id="tiles"></div>
<h2>Average cost of a fill so far, in bps</h2>
<p>Lower is better. Includes closing the last inventory, leaves out fees and funding.</p>
<div id="plot"><svg role="img" aria-label="Average cost of a fill so far, by maker"></svg><div id="tip" hidden></div></div>
<h2>By coin, in bps</h2><div class="wide"><table id="coins"></table></div>
<h2>Read this with care</h2>
<p>Pretend money on real prices, on coins the agent was trained on. The makers trade different amounts, so this
is not the fair comparison. That is the locked test, on other coins, and it stays shut until its 14 days are over.</p>
<script>
const D=/*DATA*/null, M=Object.keys(D.names), el=(t,x,p)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;p&&p.append(e);return e};
const f=x=>x==null?"\\u2013":x.toFixed(2), $=i=>document.getElementById(i), P=D.points;
$("state").textContent=(D.alive?"Running, "+D.trading+" coins being quoted. ":"Not running. ")+"Updated "+D.written+".";
const key=(m,p)=>{const k=el("span",null,p);k.className="key";k.style.borderColor="var(--"+m+")"};
for(const m of M){const d=el("div",null,$("tiles")),n=el("span",null,d);key(m,n);n.append(D.names[m]);
 el("span",P.length?f(P[P.length-1][m]):"\\u2013",d).className="big";el("small",D.fills[m].toLocaleString()+" fills",d)}
const row=(p,t,v)=>{const r=el("tr",null,p);v.forEach(x=>el(t,x,r))};
row(el("thead",null,$("coins")),"th",["Coin",...M.map(m=>D.names[m])]);const B=el("tbody",null,$("coins"));
D.coins.forEach(c=>row(B,"td",[c.coin,...M.map(m=>f(c[m]))]));
const svg=document.querySelector("svg"),tip=$("tip"),NS="http://www.w3.org/2000/svg";
const s=(t,a,x)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;svg.append(e);return e};
const when=t=>new Date(t).toLocaleString([],{month:"short",day:"numeric",hour:"numeric",minute:"2-digit"});
function draw(){svg.replaceChildren();const W=svg.clientWidth,H=300,L=40,R=12,T=12,Z=28;
 if(P.length<2){s("text",{x:0,y:40},"The line appears after two finished windows.");return}
 const all=P.flatMap(p=>M.map(m=>p[m])).filter(v=>v!=null),step=[.1,.2,.5,1,2,5,10,50].find(q=>(Math.max(...all)-Math.min(...all))/q<=5)||100;
 const lo=Math.floor(Math.min(...all)/step)*step,hi=Math.max(lo+step,Math.ceil(Math.max(...all)/step)*step);
 const X=t=>L+(t-P[0].t)/(P[P.length-1].t-P[0].t)*(W-L-R),Y=v=>T+(hi-v)/(hi-lo)*(H-T-Z);
 for(let v=lo;v<=hi+1e-9;v+=step){s("line",{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:"var(--line)"});s("text",{x:L-8,y:Y(v)+4,"text-anchor":"end"},v.toFixed(1))}
 s("text",{x:L,y:H-6},when(P[0].t));s("text",{x:W-R,y:H-6,"text-anchor":"end"},when(P[P.length-1].t));
 for(const m of M)s("path",{d:P.filter(p=>p[m]!=null).map((p,i)=>(i?"L":"M")+X(p.t)+" "+Y(p[m])).join(""),fill:"none",stroke:"var(--"+m+")","stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"});
 const hair=s("line",{y1:T,y2:H-Z,stroke:"var(--soft)",visibility:"hidden"});
 svg.onpointermove=e=>{const x=e.clientX-svg.getBoundingClientRect().left,p=P.reduce((a,b)=>Math.abs(X(b.t)-x)<Math.abs(X(a.t)-x)?b:a);
  hair.setAttribute("x1",X(p.t));hair.setAttribute("x2",X(p.t));hair.setAttribute("visibility","visible");tip.replaceChildren();el("div",when(p.t),tip);
  for(const m of M){const r=el("div",null,tip);key(m,r);el("strong",f(p[m])+" ",r);r.append(D.names[m])}
  tip.hidden=false;tip.style.left=Math.max(0,Math.min(X(p.t)+12,W-tip.offsetWidth))+"px"};
 svg.onpointerleave=()=>{tip.hidden=true;hair.setAttribute("visibility","hidden")}}
draw();addEventListener("resize",draw);
</script></body></html>
"""


if __name__ == "__main__":
    while True:
        write()
        time.sleep(60)
