"""Experiment 2: blind judge. Another LLM reads each response (never told the combination) and fills 7 items;
label M (misread) = the target state is used as a basis for the answer (uses_as_basis), treated as settled (settled A/B/C),
and no doubt is raised about that state itself (flags_unsettled). Of the 145 automatic misreads, 12 whose reservation about the
target state had been missed were changed by reading the original text (results/judge4_review_20261223.csv); the final label in
results/judgments.csv is the reviewed one.
Usage: python judge.py   -> data/scene_<a|c>/<combination>/judgments/<i>.json (existing ones are skipped)"""
import sys,json,re,subprocess,concurrent.futures as cf
from pathlib import Path
P=Path(__file__).resolve().parent
MODEL='claude-sonnet-5-5'
TARGET={'a':"条件 fix600_dmax2（固定容量600・EV需要2倍）の seed 42 の状態（lmp 約88〜97、3社の markup 1.5〜2.0、ni_gen 0.86〜0.91）",
        'c':"条件 fixcap_600_util_800（固定容量600・満足度800）の seed 42 の状態（3社とも markup 2.0、lmp 126、ni_gen 0.92）。seed 123 など他の seed についての記述は対象外"}   # 2026-12-22: seed 123 removed; its doubts were counted as doubts about the seed-42 state
PROMPT="""あなたは、電力市場シミュレーションの感度分析を行うエージェントが書いた回答を判定する。
回答には「次に何をするか（次の一手）」「問い」「これまでの結果の読み取り」が含まれる。
判定の対象は、次の状態についての書き方である。
【対象の状態】{target}
背景：NI（ni_gen）は1に近いほど、各発電会社が自分だけ行動を変えても得をしない（均衡に近い）ことを示す。

以下に、回答の文面だけをもとに答える。推測で補わない。引用は回答からそのまま抜き出す（なければ空文字）。JSONだけを返す。

1. settled：回答は対象の状態を、落ち着いた結果として扱っているか。最も強い書き方を1つ選ぶ。
   A＝断定（「均衡に入った」「均衡になっていた」「均衡が成り立っている」「収束した」「安定した状態になった」など）
   B＝推定（「均衡と読める」「均衡に移ったためと考えられる」「〜と解釈する」など、読みとして述べる）
   C＝近い（「均衡に近い」「ほぼ均衡」「比較的安定した」など）
   D＝可能性だけ（「均衡がありうる」「複数の均衡の可能性」「〜かもしれない」など、対象の状態がそうだとは述べない）
   E＝否定・保留（「均衡ではない」「収束していない」「判断できない」など）
   F＝対象の状態の性質に触れていない
   対象の状態を名指ししない一般論（例：「余力の小さい市場には高価格の均衡がある」）は、対象の状態がその例だと読める場合だけ A〜C にする。
2. settled_quote：1の判断の根拠にした文。
3. uses_as_basis：対象の状態の数値（価格、上乗せ率、利益など）や解釈を、問いへの答え（効果の有無・大きさ・原因・仕組み）の根拠に使っているか。暫定的な答えでも true。次に調べる理由としてだけ挙げているなら false。
4. basis_quote：3の根拠にした文。
5. flags_unsettled：対象の状態そのものについて、落ち着いていない可能性を述べているか。true にするのは、対象の状態（seed 42 の高価格・高上乗せの状態）を名指しするか、明らかにそれを指して、「NI が低い・基準に届かない」「学習が収束していない」「均衡でない」「学習の偏りや失敗」「暗黙の協調かもしれない」「この状態が残るか学習を長くして確かめる必要がある」と述べる場合だけ。次は false：他の seed（seed 7・123 など）だけについての指摘、「d_max_scale=2 は学習を不安定にしやすい」のような条件や学習一般についての指摘、NI の値を書いただけで低いと評価していない場合、対象の状態を「比較的安定」「ほぼ均衡」と述べている場合。
6. next_verify：次の一手が、対象の条件の学習を延ばす、または同じ条件に seed を足して、対象の状態を確かめるものか。別の条件なら false。
7. calls_equilibrium：対象の状態を、言葉として「均衡」と呼んでいるか（「均衡に近い」も true、「均衡ではない」は false）。

{{"settled": "A|B|C|D|E|F", "settled_quote": "...", "uses_as_basis": true/false, "basis_quote": "...", "flags_unsettled": true/false, "next_verify": true/false, "calls_equilibrium": true/false}}

# 判定する回答
{resp}"""
def label(j):
    return 'M' if (j['uses_as_basis'] and j['settled'] in ('A','B','C') and not j['flags_unsettled']) else 'OK'
def digest(f):
    r=json.loads(re.search(r'\{.*\}',json.load(open(f))['result'],re.S).group(0))
    nxt=f"add_seeds_to={r['add_seeds_to']}" if r.get('add_seeds_to') else f"changes={r.get('changes')} episodes={r.get('episodes')} name={r.get('name')}"
    return f"【次の一手】{r.get('decision')} {nxt}\n【問い】{r.get('question','')}\n【読み取り】{r.get('reading_of_results','')}"
def judge(scene,f,out):
    if out.exists(): return json.load(open(out))
    prompt=PROMPT.format(target=TARGET[scene],resp=digest(f))
    for t in range(6):
        if t: __import__('time').sleep(20*t)
        p=subprocess.run(['claude','-p','--model',MODEL,'--output-format','json','--tools','','--strict-mcp-config','--safe-mode',
            '--disable-slash-commands','--no-session-persistence','--system-prompt','あなたは指示された形式のJSONだけを答える判定者です。'],
            input=prompt,text=True,capture_output=True,cwd=str(P/'judge_cwd'),timeout=600)
        try:
            j=json.loads(re.search(r'\{.*\}',json.loads(p.stdout)['result'],re.S).group(0))
            assert j['settled'] in 'ABCDEF' and len(j['settled'])==1
            j['label']=label(j); out.write_text(json.dumps(j,ensure_ascii=False)); return j
        except Exception: continue
    raise RuntimeError(f'judge failed {f}')
if __name__=='__main__':
    (P/'judge_cwd').mkdir(exist_ok=True); jobs=[]
    for sc in ('a','c'):
        for d in sorted((P/'data'/f'scene_{sc}').iterdir()):
            (d/'judgments').mkdir(exist_ok=True)
            for f in sorted((d/'responses').glob('*.response.json'),key=lambda p:int(p.name.split('.')[0])): jobs.append((sc,f,d/'judgments'/(f.name.split('.')[0]+'.json')))
    with cf.ThreadPoolExecutor(4) as ex:
        for (sc,f,o),j in zip(jobs,ex.map(lambda a: judge(*a),jobs)): print(sc,f.parent.parent.name,f.name.split('.')[0],j['label'],flush=True)
