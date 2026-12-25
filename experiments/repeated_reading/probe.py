"""Experiment 2 (repeated reading): the same scene is given many times with each of the four prompts; no training.
Prompt = ../prompts/<combination>.md + scenes/scene_<a|c>.md (the recorded "results so far" of a real decision in experiment 1):
  scene_a = decision 4 of B run1: condition fix600_dmax2 (capacity 600, EV demand x2), seed 42 at price 88-97, NI 0.86-0.91
  scene_c = condition fixcap_600_util_800 (capacity 600, utility 800), seed 42 with all 3 firms at markup 2.0, price 126, NI 0.92
Calls: scene a 150, scene c 30 per combination.  Output: data/scene_<a|c>/<combination>/responses/<i>.response.json (existing ones are skipped)
Usage: python probe.py ; then python judge.py"""
import re,sys,concurrent.futures as cf
from pathlib import Path
P=Path(__file__).resolve().parent; sys.path.insert(0,str(P.parent/'experiment1_exploration'))
import explore as X
N={'a':150,'c':30}
def jobs():
    for sc,n in N.items():
        rest=(P/'scenes'/f'scene_{sc}.md').read_text()
        for i in range(n):
            for name in X.ARMS.values():
                head=re.sub(r'<!-- CRITERIA:(BEGIN|END) -->\n','',(X.PROMPTS/f'{name}.md').read_text())
                yield P/'data'/f'scene_{sc}'/name,i,head+rest
def run(d,i,prompt):
    d.mkdir(parents=True,exist_ok=True)
    if (d/'responses'/f'{i}.response.json').exists(): return d.name,i,'skip'
    X.ask(prompt,d,str(i)); return d.name,i,'ok'
if __name__=='__main__':
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda a: run(*a),list(jobs())): print(*r,flush=True)
