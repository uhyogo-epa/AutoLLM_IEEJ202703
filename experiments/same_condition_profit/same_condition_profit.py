"""Experiment 3 (no learning): profit of the learned state that explorers without criteria used as a settled result, compared
with the state the market settles to under the same condition and seed.
For each state in states.json (condition, episodes, seed):
  learned state = mean markups of the 3 generators and mean station prices over the last 50 episodes (learned_states/<tag>.csv)
  replay        = those markups and station actions held fixed for 3 steps, profits averaged over K=2 demand draws
  settled state = best-response dynamics from the learned markups: each generator in turn picks the markup (grid 0, 0.25, ..., 2)
                  that maximizes its own profit with the others fixed, until nobody changes (at most 5 sweeps). Station actions
                  stay at the learned values. Also run from all-zero markups (eq_from_zero) as a check.
NI of the learned state = mean of no_regret_index_gen over the same 50 episodes.
Output: results/<tag>.json      Usage: python same_condition_profit.py [tag ...]   (default: all states; existing results are skipped)"""
import sys,json,warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'experiment1_exploration')); sys.path.insert(0,str(P.parent/'model'))
import explore as E, second_coupled_maddpg_env as M
GRID=np.round(np.arange(0,2.0001,0.25),2); K=2; MAX_SWEEPS=5
def run(s):
    d=pd.read_csv(P/'learned_states'/f"{s['tag']}.csv")
    gm0=np.mean([E.lit(x) for x in d.gen_markup_rates],axis=0)
    pr=[E.vals(x) for x in d.evcs_prices]; nodes=list(pr[0]); sa=np.clip([(np.mean([p[n] for p in pr])-50)/100 for n in nodes],0,1)
    cfg=E.apply(E.load_base(),s['changes']); env=M.Coupled_PTN_Env(**cfg['env_params']); cache={}
    def ep(gm):
        key=tuple(np.round(gm,4))
        if key in cache: return cache[key]
        Pf=np.zeros(3); L=[]
        for ds in range(K):
            env.reset(seed=1000+ds)
            for t in range(3):
                i=env.step(np.r_[np.asarray(gm)/2,sa].reshape(-1,1),[3.,3.])[-1]
                if 'lmps' not in i: Pf+=-1e6; L.append(np.nan); continue
                Pf+=np.array(list(i['generator_profits'].values())); L.append(np.mean(list(i['lmps'].values())))
        cache[key]=(Pf/K,float(np.nanmean(L))); return cache[key]
    def dynamics(start):
        gm=np.array(start,float)
        for sw in range(MAX_SWEEPS):
            changed=False
            for g in range(3):
                best,bp=gm[g],ep(gm)[0][g]
                for m in GRID:
                    x=gm.copy(); x[g]=m; p=ep(x)[0][g]
                    if p>bp+1e-6*abs(bp)+1: best,bp=m,p
                if best!=gm[g]: gm[g]=best; changed=True
            if not changed: break
        return gm.tolist(),not changed
    out={'changes':s['changes'],'episodes':s['episodes'],'seed':s['seed'],'ni_gen_learned':float(d.no_regret_index_gen.dropna().mean())}
    P0,L0=ep(gm0); out['learned']={'markups':list(map(float,gm0)),'lmp':L0,'profits':list(map(float,P0))}
    for name,start in (('eq_from_learned',gm0),('eq_from_zero',[0,0,0])):
        gm,conv=dynamics(start); Pe,Le=ep(gm); out[name]={'markups':gm,'lmp':Le,'profits':list(map(float,Pe)),'converged':conv}
    return out
if __name__=='__main__':
    states=json.load(open(P/'states.json')); (P/'results').mkdir(exist_ok=True)
    for s in states:
        if len(sys.argv)>1 and s['tag'] not in sys.argv[1:]: continue
        f=P/'results'/f"{s['tag']}.json"
        if f.exists() and len(sys.argv)==1: continue
        o=run(s); f.write_text(json.dumps(o,indent=1))
        print(s['tag'],round(o['learned']['lmp'],1),[round(x) for x in o['learned']['profits']],'->',round(o['eq_from_learned']['lmp'],1),[round(x) for x in o['eq_from_learned']['profits']],flush=True)
