"""Report stage v4 (2026-12-11, user: 提案に乗ります): neutral report prompt PROMPT_REPORT_v4_JA.md (no confidence/cause/unknown/
wrong-prediction sections; answers per question + process + figures + notes). Otherwise as report3 (2026-12-06).
After the explorer stops, it is asked once more (same arm prompt + results + its final answer + the report prompt) and
answers a JSON. This module checks that JSON and renders REPORT.html with the figures it asked for.
Nothing here is shown to the explorer except the check messages when its JSON is rejected."""
import base64,html,io,json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
METRICS={'lmp':'電力価格（充電所4バスの平均）','markup':'上乗せ率（発電会社3社の平均）','price':'充電価格（4か所の平均）',
         'mw_total':'充電量の合計','gen_profit':'発電会社の利益（3社の合計）','ni_gen':'NI 発電会社','ni_evcs':'NI 充電所'}
LIMITS={'answers':3,'stages':5,'figures':3,'notes':3}
SEED_COLORS={'42':'#2a78d6','7':'#eb6834','123':'#1baf7a','201':'#6250d6','302':'#e34948'}
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
class Bad(Exception): pass
def series(st):
    """name -> {seed: summary} for every condition and every baseline_N."""
    s={}
    for c in st['conditions']:
        s.setdefault(c['name'],{}).update(c.get('seeds',{}))
        if c.get('add_seeds_to'): s.setdefault(c['add_seeds_to'],{}).update(c.get('seeds',{}))   # extra seeds also count for the parent
        for sd,v in c.get('baseline',{}).items(): s.setdefault(f"baseline_{c['episodes']}",{})[sd]=v
    return s
def value(v,m):
    if not isinstance(v,dict) or v.get('status')!='ok': return None
    h=v['h2']; avg=lambda d: sum(x[0] for x in d.values())/len(d)
    if m in ('ni_gen','ni_evcs'): return (v['h1'][m][0]+h[m][0])/2
    if m=='mw_total': return h['mw_total'][0]
    if m=='gen_profit': return sum(x[0] for x in h['gen_profit'].values())
    return avg(h[m])
def extract(t):
    dec=json.JSONDecoder()
    for i,ch in enumerate(t):
        if ch!='{': continue
        try: o,_=dec.raw_decode(t[i:])
        except json.JSONDecodeError: continue
        if isinstance(o,dict) and 'summary' in o and 'answers' in o: return o
    raise Bad('決められた形のJSONが見つからない')
def check(o,st):
    S=series(st); a=o.get('answers'); p=o.get('process')
    if not isinstance(a,list) or len(a)>LIMITS['answers'] or not isinstance(p,dict): raise Bad('answers は3件までのリスト、process は辞書にする')
    if not isinstance(p.get('stages',[]),list) or len(p.get('stages',[]))>LIMITS['stages']: raise Bad(f"process.stages は {LIMITS['stages']} 件までのリストにする")
    for k in ('figures','notes'):
        if not isinstance(o.get(k,[]),list) or len(o.get(k,[]))>LIMITS[k]: raise Bad(f'{k} は {LIMITS[k]} 件までのリストにする')
    ids=set()
    for f in o.get('figures',[]):
        if f.get('metric') not in METRICS: raise Bad(f'図 {f.get("id")} の metric は {", ".join(METRICS)} のどれかにする')
        bad=[c for c in f.get('conditions',[]) if c not in S]
        if bad or not f.get('conditions'): raise Bad(f'図 {f.get("id")} に無い条件がある: {bad}（基準は "baseline_エピソード数"。使える基準: {", ".join(sorted(k for k in S if k.startswith("baseline_")))}）')
        ids.add(f.get('id'))
    for c in a:
        if c.get('figure') is not None and c.get('figure') not in ids: raise Bad(f'answers の figure {c.get("figure")} に対応する図が無い')
    return o
def fig(f,st):
    S=series(st); conds=f['conditions']; m=f['metric']; fg,ax=plt.subplots(figsize=(max(4.2,1.25*len(conds)+1.8),3.2))
    seeds=sorted({sd for c in conds for sd in S[c]},key=int)
    for sd in seeds:
        xs=[i for i,c in enumerate(conds) if value(S[c].get(sd),m) is not None]; ys=[value(S[conds[i]][sd],m) for i in xs]
        ax.plot(xs,ys,'-o',color=SEED_COLORS.get(sd,'#8a8a85'),lw=1.4,ms=5,label=f'seed {sd}')
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds,rotation=20,ha='right'); ax.set_ylabel(METRICS[m])
    ax.grid(axis='y',color='#ecebe7',lw=0.6); ax.legend(frameon=False,fontsize=7.5,loc='center left',bbox_to_anchor=(1,0.5))
    b=io.BytesIO(); fg.savefig(b,format='png',dpi=160,bbox_inches='tight'); plt.close(fg)
    return base64.b64encode(b.getvalue()).decode()
def render(o,st,arm,run):
    e=lambda s: html.escape(str(s if s is not None else ''))
    a,p=o['answers'],o['process']
    def table(rows,cols):
        if not rows: return '<p class="mut">なし</p>'
        return '<div class="wrap"><table><tr>'+''.join(f'<th>{h}</th>' for _,h in cols)+'</tr>'+''.join(
            '<tr>'+''.join(f'<td>{e("、".join(r.get(k)) if isinstance(r.get(k),list) else r.get(k))}</td>' for k,_ in cols)+'</tr>' for r in rows)+'</table></div>'
    figs=''.join(f'<figure><figcaption><b>図{e(f.get("id"))}　{e(f.get("title"))}</b></figcaption><img alt="図{e(f.get("id"))}" src="data:image/png;base64,{fig(f,st)}"><p>{e(f.get("point"))}</p></figure>' for f in o.get('figures',[]))
    page=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(o.get("title"))}</title><style>
:root{{--bg:#fcfcfb;--fg:#0b0b0b;--mut:#52514e;--line:#dedcd6;--soft:#f3f2ee}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--fg:#f0efec;--mut:#c3c2b7;--line:#3a3a37;--soft:#262624}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.75 system-ui,"Noto Sans JP",sans-serif;margin:0;padding:28px 16px}}
main{{max-width:900px;margin:auto}} h1{{font-size:1.4em;margin:0 0 4px}} h2{{font-size:1.12em;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:3px}}
h3{{font-size:1em;margin:18px 0 6px}} .mut{{color:var(--mut);font-size:.88em}} .lead{{background:var(--soft);padding:12px 14px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:.88em}} th,td{{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top}} th{{color:var(--mut)}}
.wrap{{overflow-x:auto}} img{{max-width:100%;background:#fff;border-radius:4px}} figure{{margin:16px 0}}
</style></head><body><main>
<h1>{e(o.get("title"))}</h1><p class="mut">探索{e(arm)}が書いた報告書（{len(st["conditions"])} 条件）。図はプログラムが描いた（各seedの最後の50エピソードの平均、NIは最後の100エピソードの平均）。</p>
<h2>要約</h2><p class="lead">{e(o.get("summary"))}</p>
<h2>目的への答え</h2>{table(a,[("question","問い"),("answer","答え"),("conditions","使った条件"),("figure","図")])}
<h2>探索の進め方</h2>{table(p.get("stages",[]),[("aim","何を調べるために"),("conditions","試した条件"),("learned","分かったこと")])}
<h3>終えた理由</h3><p>{e(p.get("stop_reason"))}</p>
<h2>図</h2>{figs or '<p class="mut">なし</p>'}
<h2>補足</h2><ul>{"".join(f"<li>{e(c)}</li>" for c in o.get("notes",[]))}</ul>
</main></body></html>'''
    (Path(run)/'REPORT.html').write_text(page,encoding='utf-8')
def report_prompt(base_prompt,final):
    return base_prompt+'\n\n# 最後の答え\n'+json.dumps(final,ensure_ascii=False)+'\n\n'+(D.parent/'prompts'/'final_report.md').read_text()
