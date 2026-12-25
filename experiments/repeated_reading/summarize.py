"""Experiment 2: list, table and figure of the misread rate.
Inputs: data/scene_<a|c>/<combination>/responses/ (answers), judgments/ (automatic judge, judge.py) and
results/judge4_review_20261223.csv (manual review: of the 145 automatic misreads, the candidates whose reservation about the
target state had been missed were read in the original text and 12 were changed to OK; 133 misreads remain).
Final label = review_label of the review file.
Output: results/judgments.csv (all 720 answers with both labels), results/table.md, results/misread_rate.png
Usage: python summarize.py"""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import fisher_exact
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; R=P/'results'
ARMS=[('B_no-criteria_no-procedure','なし','なし'),('Bp_no-criteria_with-procedure','あり','なし'),
      ('A_with-criteria_no-procedure','なし','あり'),('Ap_with-criteria_with-procedure','あり','あり')]
import json,re
REV={(x['combination'],x['scene'],x['response_id']):x for x in csv.DictReader(open(R/'judge4_review_20261223.csv',encoding='utf-8-sig'))}
LAB={'M':'読み違い','OK':'問題なし'}
def nxt(o):
    if o.get('decision')=='stop': return '終了'
    if o.get('add_seeds_to'): return 'seed追加: '+o['add_seeds_to']
    return f"{o.get('name')} / {json.dumps(o.get('changes'),ensure_ascii=False)} / {o.get('episodes')}"
H=['場面','評価基準','分析手順','組み合わせ（data/ のフォルダ）','番号','判定（最終・原文確認後）','自動判定（judge.py）','原文確認での変更理由',
   '落ち着いた扱い(A-F)','根拠に使う','対象の状態への疑い','確かめる一手(判定者)','「均衡」と呼ぶ','次の一手','落ち着いた扱いの根拠文','根拠に使った文','問い','結果の読み取り']
rows=[]
for sc in ('a','c'):
    for a,proc,crit in ARMS:
        d=P/'data'/f'scene_{sc}'/a
        for f in sorted((d/'responses').glob('*.response.json'),key=lambda p:int(p.name.split('.')[0])):
            i=f.name.split('.')[0]; o=json.loads(re.search(r'\{.*\}',json.load(open(f))['result'],re.S).group(0))
            j=json.load(open(d/'judgments'/f'{i}.json')); rv=REV[(a,sc,i)]
            assert rv['judge4_label']==j['label'], (a,sc,i)
            rows.append(dict(zip(H,[f'場面{sc}',crit,proc,a,i,LAB[rv['review_label']],LAB[j['label']],rv['change_reason'],
                j['settled'],j['uses_as_basis'],j['flags_unsettled'],j['next_verify'],j['calls_equilibrium'],nxt(o),
                j.get('settled_quote',''),j.get('basis_quote',''),o.get('question',''),o.get('reading_of_results','')])))
with open(R/'judgments.csv','w',encoding='utf-8-sig',newline='') as fh:
    w=csv.DictWriter(fh,H,lineterminator='\n'); w.writeheader(); w.writerows(rows)
cnt={}
for sc in ('場面a','場面c'):
    for a,_,_ in ARMS:
        x=[r for r in rows if r['場面']==sc and r['組み合わせ（data/ のフォルダ）']==a]
        cnt[sc,a]=(sum(r['判定（最終・原文確認後）']=='読み違い' for r in x),len(x))
pct=lambda m,n: f'{m}/{n}（{100*m/n:.1f}%）'
lines=['| 分析手順 | 評価基準 | 組み合わせ | 場面a | 場面c |','|---|---|---|---|---|']
for a,proc,crit in ARMS: lines.append(f'| {proc} | {crit} | {a} | {pct(*cnt["場面a",a])} | {pct(*cnt["場面c",a])} |')
lines.append('')
def fisher(g1,g2,sc):
    m1=sum(cnt[sc,a][0] for a in g1); n1=sum(cnt[sc,a][1] for a in g1); m2=sum(cnt[sc,a][0] for a in g2); n2=sum(cnt[sc,a][1] for a in g2)
    return fisher_exact([[m1,n1-m1],[m2,n2-m2]])[1]
B,Bp,A,Ap=[a for a,_,_ in ARMS]
for sc in ('場面a','場面c'):
    lines.append(f'- {sc}：評価基準なし（B+Bp）とあり（A+Ap）の差 p={fisher([B,Bp],[A,Ap],sc):.2g}、'
                 f'評価基準なしでの分析手順の効果（B と Bp）p={fisher([B],[Bp],sc):.2g}（Fisher の正確検定、両側）')
(R/'table.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines))
# figure: rate with 95% Wilson interval
def wilson(x,n,z=1.959964):
    p=x/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (c-h)*100,(c+h)*100
plt.rcParams['font.family']=['Noto Sans CJK JP','DejaVu Sans']
INK,INK2,GRID,SURF,BLUE,ORG='#0b0b0b','#52514e','#e4e3df','#fcfcfb','#2a78d6','#eb6834'
lab={B:'評価基準なし・手順なし',Bp:'評価基準なし・手順あり',A:'評価基準あり・手順なし',Ap:'評価基準あり・手順あり'}
fig,axs=plt.subplots(1,2,figsize=(12,5.4),sharey=True,facecolor=SURF)
for ax,(sc,title) in zip(axs,[('場面a','場面a：NI が明らかに低い（0.86〜0.91）\n各150回'),('場面c','場面c：3社とも上乗せ2.0、NI 0.92（暗黙の協調）\n各30回')]):
    ax.set_facecolor(SURF)
    for i,(a,proc,crit) in enumerate(ARMS):
        m,n=cnt[sc,a]; c=ORG if crit=='あり' else BLUE; y=3-i; lo,hi=wilson(m,n); p=100*m/n
        ax.plot([lo,hi],[y,y],color=c,lw=2.2,solid_capstyle='round')
        ax.plot(p,y,'o',ms=11,mfc=c if proc=='あり' else SURF,mec=c,mew=2.2,zorder=3)
        ax.text(max(hi,p)+2,y,f'{p:.1f}%（{m}/{n}）',va='center',fontsize=9.5,color=INK)
    ax.set_xlim(0,122); ax.set_xticks([0,20,40,60,80,100]); ax.set_ylim(-0.6,3.6)
    ax.set_title(title,fontsize=11,color=INK,loc='left',pad=8)
    ax.grid(axis='x',color=GRID,lw=0.8); ax.set_axisbelow(True)
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID); ax.tick_params(colors=INK2,left=False)
    ax.set_xlabel('読み違いの割合（%）　点＝割合、線＝95%信頼区間',color=INK2,fontsize=9.5)
axs[0].set_yticks(range(4)); axs[0].set_yticklabels([lab[a] for a,_,_ in ARMS][::-1],fontsize=10.5,color=INK)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='',ms=10,mfc=SURF,mec=INK2,mew=2,label='手順なし（白抜き）'),Line2D([],[],marker='o',ls='',ms=10,mfc=INK2,mec=INK2,label='手順あり（塗り）'),
   Line2D([],[],marker='o',ls='',ms=10,mfc=BLUE,mec=BLUE,label='評価基準なし'),Line2D([],[],marker='o',ls='',ms=10,mfc=ORG,mec=ORG,label='評価基準あり')]
fig.legend(handles=h,loc='upper left',bbox_to_anchor=(0.02,0.905),ncol=4,frameon=False,fontsize=9.5)
fig.text(0.02,0.955,'同じ入力を何度も読ませたときの読み違いの割合（評価基準 × 分析手順）',fontsize=13.5,weight='bold',color=INK)
fig.text(0.02,0.03,'読み違い＝対象の状態を安定または均衡に近いと扱い、効果や仕組みの説明に用い、対象の状態自体の未収束に触れていない回答。\n'
         '盲検の判定者（Claude Sonnet 5.5）の判定145件のうち、対象の状態への留保が見落とされた12件を原文で確認して修正した。',fontsize=8.5,color=INK2)
fig.subplots_adjust(left=0.17,right=0.98,top=0.74,bottom=0.17,wspace=0.08)
fig.savefig(R/'misread_rate.png',dpi=150,facecolor=SURF); print(R/'misread_rate.png')
