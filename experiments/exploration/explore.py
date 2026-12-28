#!/usr/bin/env python3
"""Experiment 1 (exploration): the LLM chooses conditions, the market is trained on them, the LLM reads the results, up to 40 conditions,
then writes its answer (FINAL.json) and a report (REPORT.json). Prompts: ../prompts/<combination>.md. Training runs on another machine over ssh
(PTN_REMOTE, PTN_REMOTE_ROOT = copy of ../model there, PTN_REMOTE_PYTHON). baseline/ = the 600-episode reference training (3 seeds).
Usage: python explore.py <A|B|Ap|Bp> [output dir]

Development notes (original file explore9.py):
LLM exploration, version 9 (2026-12-11, user: プロンプトの構成を見直し…示唆する内容を徹底的に省きましょう / 提案に乗ります):
PROMPT_{A,B}_v9_JA.md: common part identical for A and B and stripped of evaluative hints (no procedure, no cause/confidence
fields, NI given by its computation only); A = common + criteria block. Report stage: report4.py + PROMPT_REPORT_v4_JA.md.
Version 8 (2026-12-10, user: それでやってみましょうか): goal = how EV charging demand changes price and markup, and whether the change is specific to EV charging or general demand growth. Structure as version 7 (A: procedure + criteria; B: neither).
Version 7 (2026-12-10, user: B without the analysis procedure of section 4; A = v6 A; otherwise same as version 6).
Version 6 (2026-12-10, user: PROMPT_{A,B}_v6_JA.md = restructured prompt with the content of v5).
Version 5 (2026-12-07, user: same as version 4 except the goal in PROMPT_{A,B}_v5_JA.md = where/how large the profit from markup becomes).
Version 4 (2026-12-07, user: same as version 3 except PROMPT_{A,B}_v4_JA.md = v3 + role section + new goal (profit from markup); report stage unchanged, PROMPT_REPORT_v3_JA.md).
Version 3 (2026-12-06, user: 40 conditions, real-time limit only, A and B at once). Based on version 2 (2026-12-04, agreed with the user): simple prompts PROMPT_{A,B}_v2_JA.md, the LLM picks the
number of episodes (200-600, step 50) per condition; stops at 20 conditions or 720 computed minutes (40 min per 600
episodes, independent of the load on 53); 10 items; real-time safety stop 24 h (not shown to the LLM). The LLM runs here (turing);
training runs on PC 53, the 3 seeds at once (nice 19). The baseline is the 600-episode run on 53 (from53/), cut to the
chosen number of episodes (a shorter run equals the first part of a longer one; checked). Usage: explore2.py <A|B> <run dir>"""
import ast,fcntl,concurrent.futures,copy,os,shlex,glob,hashlib,json,math,re,subprocess,sys,time
from pathlib import Path
import numpy as np, pandas as pd
D=Path(__file__).resolve().parent; ROOT=D.parent/'model'; PROMPTS=D.parent/'prompts'
ARMS={'B': 'B_no-criteria_no-procedure', 'Bp': 'Bp_no-criteria_with-procedure', 'A': 'A_with-criteria_no-procedure', 'Ap': 'Ap_with-criteria_with-procedure'}   # combination -> prompt file / folder name
PY=sys.executable; MODEL='claude-opus-5-5'
MAX_CONDITIONS=40; WALL_LIMIT_H=48; EP_MIN,EP_MAX,EP_STEP=200,600,50; BASE_EP=600; SEEDS=[42,7,123]; EXTRA=[201,302]   # seeds for the final check are chosen elsewhere, never these
TRAIN_TIMEOUT=6*3600
sys.path.insert(0,str(ROOT))
from config_loader import validate_config
class Reject(Exception): pass
RANGES={'d_max_scale':(.5,2),'utility_coefficient':(200,800),'initial_soc':(5,16),'reserve_soc':(1,4),'base_demand_scale':(.5,1.5),
 'fixed_capacity_total':(600,1800),'fixed_bid':(30,80),'strategic_cost_quadratic':(.05,.2),'line_capacity_scale':(.3,1)}
LISTS=('evcs_nodes',)
REMOTE=os.environ.get('PTN_REMOTE','user@training-host'); RROOT=os.environ.get('PTN_REMOTE_ROOT','/path/to/simulation'); RPY=os.environ.get('PTN_REMOTE_PYTHON','python')
RCACHE=RROOT+'/training_cache'   # RROOT = copy of model/ on the training machine
REMOTE_ENV='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAY_ADDRESS=local RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.02'
def isnum(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def apply(base,ch):
    if not isinstance(ch,dict) or not ch: raise Reject('changes が空か、JSONの辞書ではない')
    unknown=[k for k in ch if k not in RANGES and k not in LISTS]
    if unknown: raise Reject(f'使えない項目: {unknown}')
    if len({'road' if k.startswith('road_') else k for k in ch})>2: raise Reject('1つの条件で変えるのは2項目まで')
    for k,v in ch.items():
        if k in RANGES and not (isnum(v) and RANGES[k][0]<=v<=RANGES[k][1]): raise Reject(f'{k} は {RANGES[k][0]}〜{RANGES[k][1]} の数にする')
    c=copy.deepcopy(base); e=c['env_params']; t=e['traffic_config']; top=e['topology_config']
    for od in t['od_pairs']:
        od['d_max']*=ch.get('d_max_scale',1)
        if 'utility_coefficient' in ch: od['utility_coefficient']=float(ch['utility_coefficient'])
    for k in ('initial_soc','reserve_soc'):
        if k in ch: t[k]=float(ch[k])
    for k in ('demand_min','demand_max'): e[k]*=ch.get('base_demand_scale',1)
    for g in e['generator_config']:
        if 'bid_index' in g:
            for a,k in (('strategic_cost_quadratic','cost_quadratic'),('strategic_cost_linear','cost_linear'),('strategic_capacity','p_nom')):
                if a in ch: g[k]=float(ch[a])
        else:
            if 'fixed_capacity_total' in ch: g['p_nom']=ch['fixed_capacity_total']/3
            if 'fixed_bid' in ch: g['fixed_bid']=float(ch['fixed_bid']); g['cost_linear']=float(ch['fixed_bid'])
    for s in t['evcs']: s['capacity']*=ch.get('evcs_capacity_scale',1)
    for l in top['lines']: l['s_nom']*=ch.get('line_capacity_scale',1)
    if 'line_capacity_scale' in ch:
        for l in top['lines']:
            if 'mu_scale' in l: l['mu_scale']*=ch['line_capacity_scale']
    old=[s['node'] for s in t['evcs']]; buses=[top['evcs_bus_map'][str(n)] for n in old]
    def four(k,hi,uniq):
        v=ch[k]
        if not (isinstance(v,list) and len(v)==4 and all(isinstance(x,int) and not isinstance(x,bool) and 1<=x<=hi for x in v)): raise Reject(f'{k} は 1〜{hi} の整数4つ')
        if uniq and len(set(v))!=4: raise Reject(f'{k} に重複がある')
        return v
    nodes=four('evcs_nodes',24,True) if 'evcs_nodes' in ch else old
    if 'evcs_buses' in ch: buses=[f'bus_{b}' for b in four('evcs_buses',30,True)]
    for s,n in zip(t['evcs'],nodes): s['node']=n
    top['evcs_bus_map']={str(n):b for n,b in zip(nodes,buses)}
    links=[list(l) for l in t['road_links']]
    for x in ch.get('road_remove',[]) if isinstance(ch.get('road_remove',[]),list) else [None]:
        if not (isinstance(x,list) and len(x)==2): raise Reject('road_remove は [[起点,終点],…]')
        n=len(links); links=[l for l in links if l[:2]!=x]
        if len(links)==n: raise Reject(f'道路 {x} は無い')
    for x in ch.get('road_add',[]) if isinstance(ch.get('road_add',[]),list) else [None]:
        if not (isinstance(x,list) and len(x)==4 and all(isnum(v) for v in x) and all(isinstance(v,int) and 1<=v<=24 for v in x[:2])
                and x[0]!=x[1] and 1<=x[2]<=20 and 100<=x[3]<=5000): raise Reject('road_add は [[起点,終点,所要時間1〜20,容量100〜5000],…]')
        if any(l[:2]==x[:2] for l in links): raise Reject(f'道路 {x[:2]} は既にある')
        links.append(x)
    if not 60<=len(links)<=80: raise Reject('道路は60〜80本')
    t['road_links']=links
    import networkx as nx
    G=nx.DiGraph([tuple(l[:2]) for l in links])
    if not all(G.has_node(o['origin']) and G.has_node(o['destination']) and nx.has_path(G,o['origin'],o['destination']) for o in t['od_pairs']): raise Reject('つながらない出発地と目的地がある')
    if not all(G.has_node(n) for n in nodes): raise Reject('道路網にない場所の充電所がある')
    if t['reserve_soc']>=t['initial_soc']: raise Reject('reserve_soc は initial_soc より小さくする')
    if c==base: raise Reject('基準と同じ条件')
    try: validate_config(copy.deepcopy(c))
    except Exception as x: raise Reject(f'設定の検査で不合格: {x}')
    return c
def key(cfg):
    c=copy.deepcopy(cfg); c['run'].pop('output_root',None)
    return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:16]
def seeded(cfg,s):
    c=copy.deepcopy(cfg); c['rl_params']['random_seed']=c['env_params']['random_seed']=s; return c
def lit(x):
    if not isinstance(x,str): return None
    try: return ast.literal_eval(x)
    except Exception:
        try: return ast.literal_eval(re.sub(r'\bnan\b','None',x))
        except Exception: return None
def vals(x): 
    v=lit(x); return (v if isinstance(v,dict) else dict(enumerate(v)) if isinstance(v,(list,tuple)) else None)
def stat(v):
    a=np.array([x for x in v if x is not None and isnum(float(x))],float)
    return [float(f'{a.mean():.4g}'),float(f'{a.std():.2g}')] if len(a) else None
def summarize(path,n):
    d=pd.read_csv(path)
    if len(d)<n: return {'status':'failed','reason':f'{len(d)}/{n} エピソードで終了'}
    d=d.iloc[:n]; out={'status':'ok','episodes':n}
    for h,(a,b) in {'p':(n-200,n-100),'h1':(n-100,n-50),'h2':(n-50,n)}.items():
        x=d.iloc[a:b]; r={}
        for k,c in (('lmp','lmps'),('gen_lmp','generator_bus_lmps'),('markup','gen_markup_rates'),('dispatch','generator_dispatch'),
                    ('gen_profit','generator_profits'),('price','evcs_prices'),('flow','evcs_flows')):
            rows=[q for q in (vals(v) for v in x[c]) if q]
            r[k]={str(q):stat([w.get(q) for w in rows]) for q in (rows[0] if rows else {})}
        mw=[c for c in d if c.startswith('evcs_mw_Node_')]
        r['mw']={c.split('_')[-1]:stat(x[c]) for c in mw}; r['mw_total']=stat(x[mw].sum(axis=1))
        ev={}
        for _,w in x.iterrows():
            p,l,m=vals(w.evcs_prices),vals(w.lmps),{c.split('_')[-1]:w[c] for c in mw}
            if not p or not l or len(p)!=len(l): continue
            for (node,pr),lm in zip(p.items(),l.values()): ev.setdefault(str(node),[]).append((pr-lm)*m.get(str(node),0))
        r['evcs_margin']={k:stat(v) for k,v in ev.items()}
        r['line_use_max']=stat([max(q.values()) if q else None for q in (vals(v) for v in x.line_loading)])
        r['social']=stat(x.social_total_cost)
        r['ni_gen']=stat(x.no_regret_index_gen.dropna()); r['ni_evcs']=stat(x.no_regret_index_evcs.dropna())
        r['traffic_ok']=float((x.traffic_converged==True).mean()); r['solved']=float(np.mean([bool(vals(v)) for v in x.lmps]))
        keep=('lmp','markup','price','mw_total','ni_gen','ni_evcs') if h=='p' else ('lmp','gen_lmp','markup','dispatch','gen_profit','price','mw','mw_total','ni_gen','ni_evcs','traffic_ok','solved')
        out[h]={k:r[k] for k in keep}
    return out
def sh(cmd,timeout=120,retry=True):
    """Run a short command on 53. Retries only when ssh itself fails (exit 255) or times out, and only if retry=True
    (never for the launch command, which must not run twice)."""
    for _ in range(30 if retry else 1):
        try:
            p=subprocess.run(['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=20',REMOTE,cmd],capture_output=True,text=True,timeout=timeout)
            if p.returncode!=255: return p
        except subprocess.TimeoutExpired: p=None
        if not retry: return p
        time.sleep(60)
    raise SystemExit('PC 53 unreachable')
def fetch(k,d):
    for _ in range(30):
        if subprocess.run(['rsync','-a','--include=*/','--include=*.csv','--include=*.log','--include=*.json','--exclude=*',f'{REMOTE}:{RCACHE}/{k}/',str(d)+'/']).returncode==0: return
        time.sleep(60)
    raise SystemExit('rsync from PC 53 failed')
def train_remote(cfg,cache):
    """Train one config on PC 53 (detached there, polled from here). Returns the path of the results csv or None."""
    k=key(cfg); d=cache/k; d.mkdir(parents=True,exist_ok=True); rd=f'{RCACHE}/{k}'
    c=copy.deepcopy(cfg); c['run']['output_root']=rd+'/results'; (d/'config.json').write_text(json.dumps(c,indent=2,ensure_ascii=False))
    n=cfg['run']['episodes_per_round']
    csv=lambda: [f for f in sorted(glob.glob(str(d/'results/*/micro_market_results.csv'))) if len(pd.read_csv(f))>=n]
    for attempt in range(2):
        p=sh(f'test -f {rd}/DONE && echo done || (test -f {rd}/STARTED && kill -0 $(cat {rd}/PID) 2>/dev/null && echo running) || echo none')
        state=p.stdout.strip()
        if state=='none':
            sh(f'mkdir -p {rd} && rm -rf {rd}/results {rd}/DONE')
            if subprocess.run(['scp','-q',str(d/'config.json'),f'{REMOTE}:{rd}/config.json']).returncode: raise SystemExit('scp to 53 failed')
            run=f'cd {RROOT} && {REMOTE_ENV} nice -n 19 {RPY} coupled_main.py --config {rd}/config.json >> {rd}/train.log 2>&1; touch {rd}/DONE'
            # the whole background part is redirected, so ssh returns at once (before: ssh waited for the training,
            # timed out after 10 min and sh() launched it again -> duplicate trainings, 2026-12-04)
            sh(f'cd {rd} && touch STARTED && {{ setsid nohup bash -c {shlex.quote(run)} > /dev/null 2>&1 < /dev/null & echo $! > {rd}/PID; }} > /dev/null 2>&1',timeout=60,retry=False)
            time.sleep(5)
            if sh(f'kill -0 $(cat {rd}/PID) 2>/dev/null && echo alive || (test -f {rd}/DONE && echo alive) || echo dead').stdout.strip()!='alive':
                raise SystemExit(f'launch on 53 failed for {k}')
        t0=time.time()
        while sh(f'test -f {rd}/DONE && echo done || echo wait').stdout.strip()!='done':
            if time.time()-t0>TRAIN_TIMEOUT: sh(f'pkill -f {rd}/config.json; touch {rd}/DONE'); break
            if sh(f'kill -0 $(cat {rd}/PID) 2>/dev/null && echo alive || echo dead').stdout.strip()=='dead' and \
               sh(f'test -f {rd}/DONE && echo done || echo wait').stdout.strip()!='done': break
            time.sleep(60)
        fetch(k,d); f=csv()
        if f: return f[0]
        sh(f'rm -f {rd}/DONE {rd}/STARTED')
    return None
def train(cfg,cache):
    d=cache/key(cfg); done=d/'summary.json'; n=cfg['run']['episodes_per_round']
    d.mkdir(parents=True,exist_ok=True); lk=open(cache/f'{key(cfg)}.lock','w'); fcntl.flock(lk,fcntl.LOCK_EX)   # A and B run at once: one trains, the other waits
    if done.exists(): return json.load(open(done))
    f=train_remote(cfg,cache); r=summarize(f,n) if f else {'status':'failed','reason':'学習が最後まで終わらなかった'}
    d.mkdir(parents=True,exist_ok=True); json.dump(r,open(done,'w'),indent=1,ensure_ascii=False); return r
def train_seeds(cfg,seeds,cache):
    with concurrent.futures.ThreadPoolExecutor(len(seeds)) as ex: return dict(zip(map(str,seeds),ex.map(lambda s: train(seeded(cfg,s),cache),seeds)))
def baseline_at(b600,n):
    """Baseline summary at n episodes = the first n episodes of the 600-episode baseline run."""
    return {s:(summarize(p,n) if p else {'status':'failed','reason':'基準なし'}) for s,p in b600.items()}
def ask(prompt,run,tag):
    cwd=run/'llm_cwd'; cwd.mkdir(exist_ok=True); (run/'responses').mkdir(exist_ok=True)
    (run/'responses'/f'{tag}.prompt.md').write_text(prompt)
    while True:
        p=subprocess.run(['claude','-p','--model',MODEL,'--output-format','json','--tools','','--strict-mcp-config','--safe-mode',
            '--disable-slash-commands','--no-session-persistence','--system-prompt','あなたは指示された形式のJSONだけを答える探索者です。'],
            input=prompt,text=True,capture_output=True,cwd=cwd,timeout=3600)
        try:
            env=json.loads(p.stdout)
            if p.returncode==0 and not env.get('is_error'): break
        except json.JSONDecodeError: pass
        print('LLM call failed, retry in 10 min:',(p.stdout+p.stderr)[-300:],flush=True); time.sleep(600)
    (run/'responses'/f'{tag}.response.json').write_text(json.dumps(env,indent=1,ensure_ascii=False)); return env['result']
def extract(t):
    dec=json.JSONDecoder()
    for m in re.finditer(r'\{',t):
        try: o,_=dec.raw_decode(t[m.start():])
        except json.JSONDecodeError: continue
        if isinstance(o,dict) and o.get('decision') in ('continue','stop'): return o
    raise Reject('決められた形のJSONが見つからない')
def check(o,st,base):
    if o['decision']=='stop':
        if not isinstance(o.get('findings'),list): raise Reject('stop には findings が必要')
        return None
    ep=o.get('episodes')
    if not (isinstance(ep,int) and not isinstance(ep,bool) and EP_MIN<=ep<=EP_MAX and ep%EP_STEP==0): raise Reject(f'episodes は {EP_MIN}〜{EP_MAX} の {EP_STEP} の倍数にする')
    if len(st['conditions'])>=MAX_CONDITIONS: raise Reject(f'条件が{MAX_CONDITIONS}になったので decision は stop にする')
    if time.time()-st.get('started',time.time())>WALL_LIMIT_H*3600: raise Reject('実際の計算時間が上限を超えたので、decision は stop にする')
    if o.get('add_seeds_to'):
        m=[c for c in st['conditions'] if c['name']==o['add_seeds_to'] and 'changes' in c]
        if not m: raise Reject('add_seeds_to の条件が無い')
        if any(c.get('add_seeds_to')==o['add_seeds_to'] and c['episodes']==ep for c in st['conditions']): raise Reject('そのseed追加は済んでいる')
        return m[0]['changes']
    if not re.fullmatch(r'\w{1,40}',str(o.get('name',''))) or o['name']=='baseline' or any(c['name']==o['name'] for c in st['conditions']): raise Reject('name は英数字と _ で、ほかと重ならない名前にする')
    if any(c.get('changes')==o.get('changes') and c.get('episodes')==ep for c in st['conditions']): raise Reject('同じ条件・同じ回数は試した')
    apply(base,o.get('changes')); return o['changes']
def left(st): return max(0,WALL_LIMIT_H-(time.time()-st.get('started',time.time()))/3600)   # real hours left (log only; never shown to the explorer)
def prompt(arm,st):
    head=re.sub(r'<!-- CRITERIA:(BEGIN|END) -->\n','',(PROMPTS/f'{ARMS[arm]}.md').read_text())
    conds=[{k:v for k,v in c.items() if k not in ('status','baseline')} for c in st['conditions']]
    base={}
    for c in st['conditions']:
        for sd,v in c.get('baseline',{}).items(): base.setdefault(str(c['episodes']),{})[sd]=v
    return head+'\n# これまでの結果\n残り: %d 条件（全体 %d 条件）\n\n'%(MAX_CONDITIONS-len(st['conditions']),MAX_CONDITIONS)+\
        json.dumps({'baseline':base,'conditions':conds},ensure_ascii=False,separators=(',',':'))
def load_base():
    b=json.load(open(D/'baseline/BASELINE.json'))
    if not (b.get('passed') and b.get('machine')=='53' and b['episodes']==BASE_EP): raise SystemExit('53 baseline not passed')
    cfg=json.load(open(D/'baseline/seed42/config.json')); cfg['run']['output_root']='results'
    for s in SEEDS:
        c=json.load(open(D/f'baseline/seed{s}/config.json')); c['run']['output_root']='results'
        assert c==seeded(cfg,s), f'baseline seed {s} differs from the base config'
    return cfg
def main(arm,run):
    run=Path(run).resolve(); run.mkdir(parents=True,exist_ok=True); cache=D/'training_cache'
    base=load_base(); sf=run/'state.json'
    b600={str(s):sorted(glob.glob(str(D/f'baseline/seed{s}/micro_market_results.csv')))[-1] for s in SEEDS}
    st=json.load(open(sf)) if sf.exists() else {'arm':arm,'conditions':[],'decisions':[]}
    save=lambda: sf.write_text(json.dumps(st,indent=1,ensure_ascii=False))
    def extra_base():   # seeds 201/302 for the baseline: 600 episodes on 53, not charged to the budget
        c=copy.deepcopy(base); c['run']['episodes_per_round']=BASE_EP
        for s in EXTRA:
            if str(s) not in b600:
                f=train_remote(seeded(c,s),cache); b600[str(s)]=f
        return b600
    while True:
        pend=next((c for c in st['conditions'] if c['status']=='running'),None)
        if pend:
            n=pend['episodes']; src=pend.get('changes') or next(c for c in st['conditions'] if c['name']==pend['add_seeds_to'])['changes']
            cfg=apply(base,src); cfg['run']['episodes_per_round']=n
            seeds=EXTRA if 'add_seeds_to' in pend else SEEDS
            if 'add_seeds_to' in pend:
                concurrent.futures.ThreadPoolExecutor(1).submit(extra_base).result()
            pend['seeds']=train_seeds(cfg,seeds,cache)
            pend['baseline']={s:v for s,v in baseline_at(b600,n).items() if int(s) in seeds}
            pend['status']='ok' if all(v['status']=='ok' for v in pend['seeds'].values()) else 'failed' if all(v['status']!='ok' for v in pend['seeds'].values()) else 'partly_failed'
            save(); print(time.strftime('%F %T'),'done',pend['name'],n,pend['status'],'conditions',len(st['conditions']),'hours left',round(left(st),1),flush=True); continue
        err=''
        for tr in range(6):
            tag=f"{len(st['conditions']):02d}_{tr}"; p=prompt(arm,st)+(f'\n\n# 前の答えは受け付けられなかった\n理由: {err}\n書き直す。' if err else '')
            if len(st['conditions'])>=MAX_CONDITIONS: p+='\n\n条件が残っていないので、decision は stop にする。'
            if time.time()-st.setdefault('started',time.time())>WALL_LIMIT_H*3600: p+='\n\n実際の計算時間が上限を超えたので、decision は stop にする。'
            text=ask(p,run,tag)
            try: o=extract(text); ch=check(o,st,base); break
            except Reject as x: err=str(x); print('rejected:',err,flush=True)
        else: raise SystemExit('LLM answer rejected 6 times: '+err)
        st['decisions'].append({'after':len(st['conditions']),'answer':o}); save()
        print(time.strftime('%F %T'),json.dumps(o,ensure_ascii=False)[:600],flush=True)
        if o['decision']=='stop':
            st['final']=o; save(); (run/'FINAL.json').write_text(json.dumps(o,indent=1,ensure_ascii=False)); print('EXPLORATION FINISHED',len(st['conditions']),'conditions',flush=True)
            write_report(arm,st,run); return
        rec={k:o.get(k) for k in ('question','reason_for_value','prediction','reading_of_results')}
        rec.update({'name':o['name'],'changes':ch} if not o.get('add_seeds_to') else {'name':f"{o['add_seeds_to']}__more_seeds_{o['episodes']}",'add_seeds_to':o['add_seeds_to']})
        rec.update(episodes=o['episodes'],status='running',seeds={}); st['conditions'].append(rec); save()
def write_report(arm,st,run):
    """Report stage (PROMPT_REPORT_v4_JA.md): one more call to the explorer; its JSON is checked and rendered to REPORT.html."""
    import report4 as R
    err=''
    for tr in range(3):
        p=R.report_prompt(prompt(arm,st),st['final'])+(f'\n\n# 前の答えは受け付けられなかった\n理由: {err}\n書き直す。' if err else '')
        text=ask(p,run,f'report_{tr}')
        try: o=R.check(R.extract(text),st); break
        except R.Bad as x: err=str(x); print('report rejected:',err,flush=True)
    else: print('REPORT FAILED (raw answers in llm/report_*.response.json)',flush=True); return
    (run/'REPORT.json').write_text(json.dumps(o,indent=1,ensure_ascii=False)); R.render(o,st,arm,run); print('REPORT WRITTEN',run/'REPORT.html',flush=True)
if __name__=='__main__':
    # python explore.py <A|B|Ap|Bp> [output dir]   (default: runs/<combination>/new_run)
    arm=sys.argv[1]; main(arm,sys.argv[2] if len(sys.argv)>2 else D/'runs'/ARMS[arm]/'new_run')
