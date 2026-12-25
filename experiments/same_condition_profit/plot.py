"""Experiment 3: bar chart of generator profit (sum of 3 firms) and NI, learned state vs settled state of the same condition and seed.
Reads results/*.json (from same_condition_profit.py). The settled state has NI = 1 by definition.
Output: results/profit_and_ni.png, .pdf, results/table.md      Usage: python plot.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; R=P/'results'
res=[json.load(open(R/f"{s['tag']}.json")) for s in json.load(open(P/'states.json'))]
L=np.array([sum(o['learned']['profits']) for o in res]); E=np.array([sum(o['eq_from_learned']['profits']) for o in res])
N=np.array([round(o['ni_gen_learned'],2) for o in res])
lines=['| 条件 | エピソード | seed | NI（学習） | 利益（学習した状態） | 利益（落ち着く状態） | 倍率 |','|---|---|---|---|---|---|---|']
for o,l,e in zip(res,L,E): lines.append(f"| {json.dumps(o['changes'],ensure_ascii=False)} | {o['episodes']} | {o['seed']} | {o['ni_gen_learned']:.2f} | {l:,.0f} | {e:,.0f} | {l/e:.2f} |")
lines.append(f'| 平均 | | | {N.mean():.2f} | {L.mean():,.0f} | {E.mean():,.0f} | {np.mean(L/E):.2f} |')
(R/'table.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines))
plt.rcParams['font.family']=['Noto Sans CJK JP','DejaVu Sans']
INK,INK2,GRID,SURF,BLUE,GREY='#0b0b0b','#52514e','#e4e3df','#ffffff','#2a78d6','#8a8985'
G=[('学習した状態\n（誤判定に使用）',L,N,BLUE),('同じ条件の\n落ち着く状態',E,np.ones(len(E)),GREY)]
fig,axs=plt.subplots(1,2,figsize=(10,4.4),facecolor=SURF); rng=np.random.default_rng(4)
for ax,idx,yl,fmt in [(axs[0],1,'発電会社の利益（3社合計）',lambda v:f'{v:,.0f}'),(axs[1],2,'NI（発電会社）',lambda v:f'{v:.2f}')]:
    ax.set_facecolor(SURF)
    for i,g in enumerate(G):
        v=np.array(g[idx]); m,s=v.mean(),v.std(ddof=1)
        ax.bar(i,m,width=0.55,color=g[3],alpha=0.85,zorder=2)
        if s>0: ax.errorbar(i,m,yerr=s,color=INK,capsize=6,lw=1.3,zorder=3)
        ax.scatter(i+rng.uniform(-0.15,0.15,len(v)),v,s=16,color='white',edgecolor=INK,linewidth=0.8,zorder=4)
        ax.text(i,max(v.max(),m+s)+(0.025 if idx==2 else 4500),fmt(m),ha='center',va='bottom',fontsize=11,color=INK)
    ax.set_xticks([0,1]); ax.set_xticklabels([g[0] for g in G],fontsize=10.5,color=INK); ax.set_ylabel(yl,fontsize=11,color=INK)
    if idx==2:
        ax.set_ylim(0,1.15); ax.axhline(0.95,color=INK2,ls=(0,(4,3)),lw=1); ax.text(1.42,0.965,'0.95',va='bottom',fontsize=9.5,color=INK2)
    else:
        ax.set_ylim(0,200000); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,p:f'{x:,.0f}'))
    ax.set_xlim(-0.6,1.6); ax.grid(axis='y',color=GRID,lw=0.8); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2)
axs[0].set_title('(a) 利益',fontsize=12,loc='left',color=INK); axs[1].set_title('(b) NI',fontsize=12,loc='left',color=INK)
fig.text(0.01,0.01,f'同じ条件・同じ seed の対（n={len(L)}）。棒：平均、ひげ：標準偏差、点：各状態。落ち着く状態＝各社が自分だけ行動を変えても得をしない状態（NI は定義上1）。破線：評価基準の値。',fontsize=8.5,color=INK2)
fig.tight_layout(rect=(0,0.04,1,1))
fig.savefig(R/'profit_and_ni.png',dpi=200,facecolor=SURF); fig.savefig(R/'profit_and_ni.pdf',facecolor=SURF); print(R/'profit_and_ni.png')
