"""Build the offline diagnostics viewer after the audit scripts have run."""
import json

from summarize_plateau import OUT, summarize


def render():
    data = dict(stats=summarize(), capacity=json.loads((OUT/"plateau-capacity.json").read_text()),
                pairs=json.loads((OUT/"plateau-sampling.json").read_text())["paired"])
    path = OUT/"plateau.html"
    path.write_text(PAGE.replace("__DATA__", json.dumps(data, allow_nan=False)), encoding="utf-8")
    print(path)


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where the forecast breaks</title>
<style>
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;background:#f6f5f0;color:#172836;margin:0}
main{max-width:1120px;margin:auto;padding:4vw 3vw}h1,h2{letter-spacing:-.04em;line-height:1.12}
h1{font-size:clamp(32px,5vw,62px);margin:10px 0 15px}h2{font-size:26px;margin:6px 0}
p{max-width:82ch;margin:8px 0 18px}small,.tag{color:#46606d}.tag{font:700 12px monospace;letter-spacing:.12em}
section{background:white;padding:clamp(12px,2vw,26px);border:1px solid #d6dbd8;border-radius:12px;margin:20px 0}
.row{display:flex;flex-wrap:wrap;gap:16px;justify-content:space-between;align-items:center}
label{font-size:14px;font-weight:600}select{font:inherit;background:white;color:inherit;border-radius:6px;border:1px solid #bbc7ca;padding:6px;margin-left:6px}
.grid{display:grid;grid-template-columns:1.5fr 1fr;gap:22px;align-items:center}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid #e7eceb}th:first-child,td:first-child{text-align:left}
svg{width:100%;display:block}input{width:100%;accent-color:#00756b}strong{color:#006b61}
@media(max-width:850px){.grid{grid-template-columns:1fr}.row{gap:7px}table{font-size:13px}}
</style>
<main>
<div class="tag">WORLD MODEL / 8 FPS / RTX 4060</div>
<h1>Where the forecast breaks</h1>
<p>V10 predicts large movements better than a frozen frame. Edge placement still deteriorates quickly. Compare the same windows under different inputs, then check how much the evidence depends on the round.</p>
<section>
<div class="row"><h2>01 &nbsp; Input controls</h2><label>Clips<select id="subset">
<option value="all">All</option><option value="short">Under 15 units</option><option value="medium">15 to under 100</option>
<option value="long">At least 100 units</option><option value="turn">Peak yaw ≥ 30°</option>
<option value="straight_long">Long travel, yaw &lt; 30°</option><option value="full_history">16 observations</option>
<option value="fixed_zoom">No zoom transition</option></select></label></div>
<div class="row"><small id="count"></small><label>Measure<select id="measure"><option value="per_frame">Pixel MAE ↓</option>
<option value="align">Edge alignment ↑</option><option value="edges">Relative edge strength</option></select></label></div>
<div class="grid"><div><svg id="trend" viewBox="0 0 590 295" role="img" aria-label="Forecast metrics across eight time steps"></svg>
<label>Horizon &nbsp; <strong id="time"></strong><input id="frame" type="range" min="0" max="7" step="1" value="7"></label></div>
<table><thead><tr><th>Condition</th><th>Value</th><th>Δ vs V10</th></tr></thead><tbody id="series"></tbody></table></div>
<p id="caption"></p>
<small>Errors use decoded VAE targets on a 0–255 scale. The true XYZ row supplies future displacement to two movement heads for diagnosis only. Edges can increase with noise. Signed color changes are measured separately in the report.</small>
</section>
<section><h2>02 &nbsp; Inside the coarse model</h2>
<p>All 64 windows, before diffusion. The last two rows deliberately provide extra observations to isolate different errors. Only the first row is a real forecast.</p>
<table><thead><tr><th>Information available</th><th>125 ms MAE</th><th>1 s MAE</th><th>1 s edges</th></tr></thead><tbody id="capacity"></tbody></table>
</section>
<section><div class="row"><h2>03 &nbsp; Does the improvement hold?</h2>
<label>Metric<select id="pair"><option value="last">One second</option><option value="mae">Whole clip</option></select></label></div>
<p>Difference from V10 in pixels. Negative values favor the candidate. Each interval resamples nine validation rounds with replacement 20,000 times after averaging seeds per window.</p>
<svg id="forest" viewBox="0 0 820 280" role="img" aria-label="Paired error differences with round bootstrap intervals"></svg>
<small>One match only. These ranges describe sensitivity to the mix of rounds and cannot establish generalization to other matches. The controls above do not change this panel.</small>
</section></main>
<script>
const d=__DATA__, el=id=>document.getElementById(id)
const series=[['persistence','Repeat last frame','#6b7881'],['no_camera','No camera changes','#ac4a0e'],['no_movement','No movement inputs','#a53760'],['eight','Up to 8 observations','#6743ae'],['oracle_xyz','True XYZ · diagnostic','#146699'],['v10','V10','#00756b']]
const line=(x,y,a,b,c,w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-width="'+w+'"/>'
const label=(x,y,s,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="#30485b" font-size="13">'+s+'</text>'
function trend(){
 const g=d.stats[el('subset').value],m=el('measure').value,i=+el('frame').value,fmt=v=>m==='per_frame'?v.toFixed(2):m==='edges'?(v*100).toFixed(1)+'%':v.toFixed(3)
 const max=Math.max(...series.flatMap(([k])=>g[k][m]))*1.07,x=j=>65+j*71,y=v=>255-230*v/max
 let a='',b=''
 for(let j=0;j<=4;j++)a+=line(65,y(max*j/4),562,y(max*j/4),'#dde4e4')+label(55,y(max*j/4)+4,fmt(max*j/4),'end')
 for(let j=0;j<8;j++)a+=label(x(j),280,(j+1)*125)
 a+=line(x(i),15,x(i),255,'#b3c4c2',2)
 for(const [k,title,c] of series){
  const p=g[k][m],delta=p[i]-g.v10[m][i]
  for(let j=1;j<8;j++)a+=line(x(j-1),y(p[j-1]),x(j),y(p[j]),c,k==='v10'?3.5:1.7)
  a+='<circle cx="'+x(i)+'" cy="'+y(p[i])+'" r="4" fill="'+c+'"/>'
  b+='<tr><td style="color:'+c+';font-weight:600">'+title+'</td><td>'+fmt(p[i])+'</td><td>'+(k==='v10'?'—':(delta>0?'+':'')+fmt(delta))+'</td></tr>'
 }
 el('trend').innerHTML=a;el('series').innerHTML=b;el('time').textContent=(i+1)*125+' ms'
 el('count').textContent=g.n+' windows · same seeds 17 and 42'
 el('caption').textContent='At this horizon, V10 predictions from the two noise seeds differ by '+g.seed_difference[i].toFixed(2)+' pixels on average. Replacing predicted XYZ with measured XYZ changes the output by '+g.oracle_xyz.sensitivity[i].toFixed(2)+' pixels.'
}
function forest(){
 const rows=Object.entries(d.pairs).map(([v,a])=>[v,a[el('pair').value]]), lo=Math.min(...rows.map(a=>a[1].bootstrap95[0]))-.1,hi=Math.max(...rows.map(a=>a[1].bootstrap95[1]))+.1,x=v=>90+(v-lo)/(hi-lo)*470
 let a=line(x(0),5,x(0),245,'#435360',2)+label(x(0),265,'0')+label(90,265,lo.toFixed(2))+label(560,265,hi.toFixed(2))
 rows.forEach(([v,r],i)=>{const y=25+i*40,[l,h]=r.bootstrap95
 a+=label(15,y+5,'V'+v,'start')+line(x(l),y,x(h),y,'#9db2bc',5)+'<circle cx="'+x(r.mean)+'" cy="'+y+'" r="6" fill="'+(r.mean<0?'#00756b':'#ac4a0e')+'"/>'+label(590,y+5,r.mean.toFixed(3)+'   ['+l.toFixed(3)+', '+h.toFixed(3)+']','start')})
 el('forest').innerHTML=a
}
el('capacity').innerHTML=[['open','Initial observations only'],['one_step','Real preceding frames'],['posterior','Also sees current frame']].map(([key,s])=>{let v=d.capacity[key];return '<tr><td>'+s+'</td><td>'+v.mae[0].toFixed(2)+'</td><td>'+v.mae[7].toFixed(2)+'</td><td>'+(v.relative_edge[7]*100).toFixed(1)+'%</td></tr>'}).join('')
for(const key of ['frame','subset','measure'])el(key).oninput=trend
el('pair').oninput=forest;trend();forest()
</script></html>"""


if __name__ == "__main__":
    render()
