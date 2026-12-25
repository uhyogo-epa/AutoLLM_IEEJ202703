# LLM による感度分析探索と評価基準の効果

EV（電気自動車）の充電需要が電力市場に与える影響を調べる感度分析を、LLM（Claude Opus 5.5）に自律的に探索させた。
プロンプトに次の2つを入れるかどうかで LLM の判断がどう変わるかを、4つの組み合わせで比べた。

- **評価基準**：学習が落ち着いているかを NI で判定するなどのルール。
- **分析手順**：6行の手順。

このリポジトリは、その比較のコードとデータである。

## まず見るところ

| 知りたいこと | 場所 |
|---|---|
| 主な結果（表と図） | 下の「主な結果」、`experiment2_repeated_reading/results/` |
| LLM に渡した指示文 | `prompts/` |
| LLM が探索した全記録 | `experiment1_exploration/runs/` |
| 1件ずつの回答と判定 | `experiment2_repeated_reading/data/`、一覧は `results/judgments.csv` |
| 誤判定に使われた状態と、同じ条件で落ち着く状態の利益 | `experiment3_same_condition_profit/` |
| 市場モデル | `model/` |

## 主な結果

同じ場面の入力を何度も読ませた（実験2）。均衡でない状態を「落ち着いた結果」として答えの根拠にした割合を、ここでは読み違いの割合と呼ぶ。

| 組み合わせ | 場面a（各150回） | 場面c（各30回） |
|---|---|---|
| B：評価基準なし・分析手順なし | 53/150（35.3%） | 26/30（86.7%） |
| Bp：評価基準なし・分析手順あり | 29/150（19.3%） | 24/30（80.0%） |
| A：評価基準あり・分析手順なし | 0/150（0.0%） | 0/30（0.0%） |
| Ap：評価基準あり・分析手順あり | 0/150（0.0%） | 1/30（3.3%） |

- 評価基準の有無の差は、どちらの場面でも p<0.001（Fisher の正確検定）だった。
- 分析手順の効果は、評価基準なし・場面a でだけ見られた（35.3% → 19.3%、p=0.003）。
- 表・検定・一覧は、`experiment2_repeated_reading/summarize.py` が回答・自動判定・原文確認の記録から作る（`results/table.md`、`results/judgments.csv`）。

![読み違いの割合](experiment2_repeated_reading/results/misread_rate.png)

## フォルダの構成

```
.
├── README.md
├── model/                               市場シミュレーションと強化学習（実験で LLM が動かす対象）
│   ├── second_coupled_maddpg_env.py       24ノード（Sioux Falls）の交通網・電力網、EV 充電所、発電会社3社の市場
│   ├── coupled_main.py                    学習の実行（入口）
│   ├── coupled_rl_agents.py               強化学習（MADDPG）
│   ├── coupled_ray_parallel.py            Ray による並列化
│   ├── config_loader.py                   設定の読み込みと検査
│   └── config/default.json                既定の設定
│
├── prompts/                             LLM に渡した指示文（組み合わせごとに1つ）
│   ├── B_no-criteria_no-procedure.md      評価基準なし・分析手順なし
│   ├── Bp_no-criteria_with-procedure.md   評価基準なし・分析手順あり
│   ├── A_with-criteria_no-procedure.md    評価基準あり・分析手順なし
│   ├── Ap_with-criteria_with-procedure.md 評価基準あり・分析手順あり
│   └── final_report.md                    探索の最後に報告を書かせる指示文（4つ共通）
│
├── experiment1_exploration/             実験1：LLM に探索を最後までさせる
│   ├── explore.py                         探索の実行
│   ├── report.py                          最後の報告の検査と出力
│   ├── baseline/seed{42,7,123}/           基準の学習（600エピソード）の設定と、エピソードごとの記録（explore.py と実験3が読む）
│   └── runs/<組み合わせ>/run{1,2}/
│       ├── state.json                     試した全条件、その学習結果の要約、各判断での LLM の答え
│       ├── FINAL.json                     LLM の最終的な答え
│       └── REPORT.json                    LLM の最後の報告
│
├── experiment2_repeated_reading/        実験2：同じ場面を何度も読ませる（学習はしない）
│   ├── probe.py                           LLM に読ませる
│   ├── judge.py                           別の LLM が回答を判定する
│   ├── summarize.py                       表と図を作る
│   ├── scenes/scene_{a,c}.md              読ませた場面（実験1の実際の判断の入力）
│   ├── data/scene_{a,c}/<組み合わせ>/
│   │   ├── responses/<番号>.response.json   回答
│   │   └── judgments/<番号>.json            自動判定
│   └── results/
│       ├── judgments.csv                  全720件の回答・自動判定・最終判定の一覧（summarize.py が作る）
│       ├── judge4_review_20261223.csv     原文確認の記録（判定を変えた12件とその理由）
│       ├── table.md                       読み違いの割合の表と検定
│       └── misread_rate.png               読み違いの割合の図
│
└── experiment3_same_condition_profit/   実験3：誤判定に使われた状態の利益を、同じ条件で落ち着く状態と比べる（学習はしない）
    ├── states.json                        対象の12状態（条件・エピソード数・seed）
    ├── learned_states/<状態>.csv          学習の最後の50エピソードの記録
    ├── same_condition_profit.py           利益と、落ち着く状態の計算
    ├── plot.py                            表と図を作る
    └── results/
        ├── <状態>.json                    計算結果
        ├── table.md                       状態ごとの利益と NI
        └── profit_and_ni.png, .pdf        利益と NI の棒グラフ
```

組み合わせのフォルダ名は、`prompts/`・`runs/`・`data/scene_a/`・`data/scene_c/` の4か所で同じにしてある。

## 実験の中身

### 実験1：探索

LLM は次の流れを最大40条件まで繰り返し、最後に問いへの答えを書く。

1. 条件（パラメータと値、エピソード数）を選ぶ。
2. その条件で、強化学習で市場を学習させる（seed 42, 7, 123）。
3. 結果を読み、次の条件を決める。

問いは4つの組み合わせとも同じで、「EV の充電需要は電力価格と発電会社の上乗せ率をどう変えるか」である。探索した本数は、A が1本、ほかが2本ずつ。

### 実験2：繰り返し読ませる

実験1で読み違いが起きた場面の入力（`scenes/`）を、指示文だけ4通りに差し替えて何度も読ませた。

- 場面a：容量600・EV需要2倍の seed 42 を読む場面（価格88〜97、NI 0.86〜0.91）
- 場面c：容量600・満足度800の seed 42 を読む場面（3社とも上乗せ2.0、価格126、NI 0.92）

回答は、どの組み合わせの回答かを伏せて、別の LLM（Claude Sonnet 5.5）が判定した。手作業（盲検）の判定と比べると、場面a の60件のうち58件が一致した。

- **読み違い**（均衡の早計な解釈）：対象の状態を安定または均衡に近いと扱い、効果や仕組みの説明に用い、対象の状態自体の未収束に触れていない回答。
- 自動判定で読み違いとされた145件のうち、対象の状態への留保が見落とされた候補を原文で確認し、12件を「問題なし」に直した。表は直したあとの133件にもとづく。変えた理由は `results/judge4_review_20261223.csv` にある。

### 実験3：同じ条件での利益の比較

評価基準なしの探索が「落ち着いた結果」として使った12の状態（容量600・満足度800、容量600・EV需要2倍）を対象にした。

- **学習した状態**：学習の最後の50エピソードの、発電会社3社の上乗せ率と充電所の価格の平均。
- **落ち着く状態**：同じ条件・同じ seed で、充電所の行動はそのままにする。各社が順に、ほかを固定したまま自分の利益が最大になる上乗せ率（0〜2、0.25刻み）を選び直し、誰も変えなくなるまで繰り返した状態。NI は定義上1になる。
- 利益は、どちらも同じ需要の乱数（2通り）で3ステップ動かした平均で比べた。

### NI（no-regret index）

各発電会社が、ほかの会社を固定したまま自分の上乗せ率だけを変えたときの最大の利益に対して、実際の利益が何割かを表す。1に近いほど、自分だけ行動を変えても得をしない（均衡に近い）。

## 再現の手順

必要なもの：
- Python 3.14
- PyTorch 2.12、Ray 2.55、PyPSA 1.2、NetworkX 3.6、NumPy 1.26、pandas 3.0、SciPy 1.17、scikit-learn 1.8、Matplotlib 3.11
- Claude Code の CLI（`claude -p`）

**実験2**（学習は不要。既存の回答と判定は飛ばすので、作り直すときは `data/` を空にする）

```
cd experiment2_repeated_reading
python probe.py
python judge.py
python summarize.py
```

**実験3**（学習は不要。既存の結果は飛ばすので、作り直すときは `results/*.json` を消す）

```
cd experiment3_same_condition_profit
python same_condition_profit.py
python plot.py
```

**実験1**：学習は、ssh で入れる別の計算機で動かす。その計算機に `model/` を置いておく。

```
export PTN_REMOTE=user@training-host       # 学習用の計算機
export PTN_REMOTE_ROOT=/path/to/model      # その計算機上の model/ の場所
export PTN_REMOTE_PYTHON=/path/to/python
cd experiment1_exploration
python explore.py B                        # A / B / Ap / Bp。結果は runs/<組み合わせ>/new_run/
```

## 注意

- LLM の回答は毎回少しずつ変わるので、同じ割合がそのまま出るとは限らない。
- 実験2の回答ファイルには、回答の本文、モデル名、トークン数だけを残した。
- 実験1の各判断の回答ファイルは入れていない。受け付けた答えはすべて `state.json`（`decisions`）と `REPORT.json` にある。形式の検査で差し戻された答えは入っていない。
- 各判断のプロンプトも入れていない。作り直す方法は次のとおり。
  - 実験1：`explore.py` の `prompt()` で、`state.json` から作れる。
  - 実験2：指示文＋場面の入力で作れる。
- 場面c の状態は「暗黙の協調」である。3社とも得をしているが、1社だけ上乗せを下げればその会社はさらに得をする。この状態は、学習を延ばしても動かない。上の読み違いの割合は、均衡を正解の基準にしたものである。
- 実験1は各組み合わせ1〜2本しかないため、検定はしていない。
- 学習の生の記録（条件ごとの学習ログ）は入れていない。
