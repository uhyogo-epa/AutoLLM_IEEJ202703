#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 12:46:49 2026

@author: morimoto
"""

import argparse
import json
import os
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import torch
torch.set_num_threads(1)

import ray
import time
import pandas as pd
from datetime import datetime
from coupled_ray_parallel import GlobalOptimizer, WorldManager
from config_loader import ConfigError, load_config

def calculate_transmission_capex_yen(codesign_params, cost_config):
    added_mw = (sum(max(0.0, float(mu)) for mu in codesign_params)
                * float(cost_config["capacity_mw_per_mu"]))
    full_line_cost = (float(cost_config["capex_yen_per_km"])
                      * float(cost_config["assumed_tie_length_km"]))
    return full_line_cost * (
        added_mw / float(cost_config["reference_tie_capacity_mw"]))


def parse_args():
    default_config = Path(__file__).resolve().parent / "config" / "default.json"
    parser = argparse.ArgumentParser(description="外部JSON設定対応 PTNシミュレーション")
    parser.add_argument("--config", default=str(default_config), help="設定JSONのパス")
    parser.add_argument("--validate-only", action="store_true", help="設定検証だけを行い終了")
    return parser.parse_args()

def main():
    args = parse_args()
    try:
        config, config_path = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(f"[Config Error] {exc}") from exc

    if args.validate_only:
        print(f"設定は有効です: {config_path}")
        return

    timestamp = datetime.now().strftime("%m%d_%H%M")
    output_root = Path(config["run"]["output_root"])
    if not output_root.is_absolute():
        output_root = config_path.parent / output_root
    base_log_dir = str(output_root / f"run_{timestamp}")
    os.makedirs(base_log_dir, exist_ok=True)

    with open(Path(base_log_dir) / "resolved_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    rl_params = dict(config["rl_params"])
    global_opt_params = dict(config["global_opt_params"])
    global_opt_params["log_dir"] = base_log_dir
    env_params = dict(config["env_params"])
    if config["run"].get("record_mechanism_diagnostics", False):
        env_params["diagnostics_dir"] = str(Path(base_log_dir) / "step_diagnostics")
    ray_params = dict(config["ray_params"])

    print("Ray分散インフラ協調設計システム（情報隔離ゲームモデル）を起動します...")
    # GlobalOptimizer(1)+world毎にWorldManager(1)+EVCSLearner(1)+EVCSTester(1,有効時)
    # +EVCSWorker(2×num_workers_per_world)を要求する構成のため、物理コア数が少ない
    # マシンでは必要CPU数が物理コア数を超えてアクター生成がPENDING_CREATIONのまま
    # 永久にデッドロックすることがある(2026-08-13 param_screen_20260813_b baselineで
    # 確認済み、4コア機でCPU計5必要なのに4しかなく発生)。マシン間でNFS共有している
    # ファイルのため、固定値でnum_cpusを決め打ちすると他マシンの実コア数と食い違い、
    # 意図せず挙動を変えてしまう。必要CPU数を実際の設定から計算し、物理コア数との
    # 大きい方を使うことで、他マシンでは要求が物理コア数以下なら従来通りの動作のまま、
    # このマシンのような要求超過時だけオーバーサブスクライブしてデッドロックを回避する。
    required_cpus_per_world = (
        1  # WorldManager
        + 1  # EVCSLearner
        + (1 if ray_params.get('tester_eval_interval', 0) > 0 else 0)  # EVCSTester
        + 2 * ray_params['num_workers_per_world']  # EVCSWorker
    )
    required_cpus = 1 + ray_params['num_worlds'] * required_cpus_per_world  # +1: GlobalOptimizer
    num_cpus = max(os.cpu_count() or 1, required_cpus)
    ray.init(ignore_reinit_error=True, num_cpus=num_cpus)
    
    global_optimizer = GlobalOptimizer.remote(
        **global_opt_params, random_seed=rl_params.get("random_seed", 42))

    world_managers = []
    
    for i in range(ray_params['num_worlds']):
        wm = WorldManager.remote(
            world_id=i, global_opt_handle=global_optimizer, num_workers=ray_params['num_workers_per_world'],
            rl_params=rl_params, env_params=env_params, global_opt_params=global_opt_params,
            global_sync_interval=ray_params['global_sync_interval'], tester_eval_interval=ray_params['tester_eval_interval']
        )
        world_managers.append(wm)
   
    GLOBAL_ROUNDS = config["run"]["global_rounds"]
         # 🌟 上層のインフラ（mu）の最適化を何回繰り返すか
    
    print("分散型不完全情報協調ゲームの並列学習をスタートします...")
    
    all_market_records = []
    
    for update_round in range(GLOBAL_ROUNDS):
        current_mu_candidate = ray.get(global_optimizer.propose_candidate.remote())
        print(f"\n===== [Global Update {update_round+1}] 試行するMu: {[round(x, 2) for x in current_mu_candidate]} =====")
        
        # 10エピソード学習させる
        training_tasks = [
            wm.train_loop.remote(
                current_mu_candidate,
                max_episodes=config["run"]["episodes_per_round"])
            for wm in world_managers
        ]
        worlds_metrics = ray.get(training_tasks) 
        world_0_history = worlds_metrics[0] 

        avg_reward = sum([ep["reward"] for ep in world_0_history]) / len(world_0_history)
        cost_config = config["infrastructure_cost"]
        transmission_capex_yen = calculate_transmission_capex_yen(
            current_mu_candidate, cost_config)
        net_codesign_value = avg_reward - (
            transmission_capex_yen / float(cost_config["reward_yen_scale"]))
        ray.get(global_optimizer.register_result.remote(
            current_mu_candidate, net_codesign_value))
        
        # 【メイン画面サマリー表示】最新のミクロ結果を表示
        
        print(f"📊 --- [Global Update {update_round+1} の市場要約 (最終エピソード)] ---")
        print(f"    -> 平均運用報酬: {avg_reward:.2f}")
        print(f"    -> 送電設備費: {transmission_capex_yen / 1e8:.2f} 億円")
        print(f"    -> 設備費控除後の上位評価値: {net_codesign_value:.2f}")
        
       
        
        # 履歴の蓄積
        for ep_data in world_0_history:
            
            # ワーカー側で計算して辞書に入れてくれた no_regret_index_* を安全に取得
            # 万が一入っていなかった場合はデフォルト値にする
            ni_index_gen = ep_data.get("no_regret_index_gen")
            ni_index_evcs = ep_data.get("no_regret_index_evcs")

            record = {
                "global_update": update_round + 1, "episode": ep_data["episode"],
                "mu_1": ep_data["mu"][0], "mu_2": ep_data["mu"][1], "reward": ep_data["reward"],
                "gen_bids": str(ep_data.get("gen_bids")), "evcs_prices": str(ep_data.get("prices")),
                "gen_markup_rates": str(ep_data.get("gen_markup_rates")),
                "gen_lost_profits": str(ep_data.get("gen_lost_profits")),
                "traffic_converged": ep_data.get("traffic_converged"),
                "traffic_iterations": ep_data.get("traffic_iterations"),
                "traffic_slsqp_success": ep_data.get("traffic_slsqp_success"),
                "episode_data_anomaly": ep_data.get("episode_data_anomaly", False),
                "anomaly_rollback": ep_data.get("anomaly_rollback", False),
                "anomaly_reason": ep_data.get("anomaly_reason"),
                "no_regret_index_gen": ni_index_gen,
                "no_regret_index_evcs": ni_index_evcs,
                "ni_status": ep_data.get("ni_status"),
                "ni_error": ep_data.get("ni_error"),
                "ni_diagnostics": str(ep_data.get("ni_diagnostics", {})),
                "evcs_flows": str(ep_data.get("evcs_flows")), "lmps": str(ep_data.get("lmps")),
                "generator_dispatch": str(ep_data.get("generator_dispatch")),
                "generator_bus_lmps": str(ep_data.get("generator_bus_lmps")),
                "generator_profits": str(ep_data.get("generator_profits")),
                "line_flows": str(ep_data.get("line_flows")),
                "line_loading": str(ep_data.get("line_loading")),
            }

            record["social_total_cost"] = ep_data.get("social_cost_dynamic", 0.0)
            # 各詳細内訳を安全に回収
            breakdown = ep_data.get("social_breakdown", {})
            if isinstance(breakdown, str):
                import ast
                try:
                    breakdown = ast.literal_eval(breakdown)
                except Exception:
                    breakdown = {}

            record["social_gen_physical_cost"] = breakdown.get("true_gen_physical_cost", 0.0)
            record["social_grid_congestion_var_lmp"] = breakdown.get("var_lmp_congestion", 0.0)
            record["social_price_spike"] = breakdown.get("price_spike_cost", 0.0)
            record["social_evcs_congestion"] = breakdown.get("evcs_congestion_penalty", 0.0)
            record["social_unmet_demand"] = breakdown.get("unmet_demand_penalty", 0.0)

            # 2. 🌟 各EVCSノードおのおのの充電量(MW)を個別の列として展開
            # ep_data.get("evcs_flows") には {5: xx, 10: yy, 11: zz, ...} のようにノードごとの台数が入っています
            # 環境から直接、厳密な充電需要（{5: xx_mw, 11: yy_mw, ...}）を取得します
            demands_dict = ep_data.get("evcs_real_demands") or {}
            
            # 分散環境（Ray）経由で文字列化している場合のみ安全に復元
            if isinstance(demands_dict, str):
                import ast
                demands_dict = ast.literal_eval(demands_dict)
            
            # 面倒な条件判定を排除し、そのまま辞書を展開
            for node, mw in demands_dict.items():
                record[f"evcs_mw_Node_{node}"] = float(mw)
            
            all_market_records.append(record)
            
            # 1行だけのデータフレームを作る
            df_single = pd.DataFrame([record])
            
            # 保存先パスの設定
            csv_path = f"{base_log_dir}/micro_market_results.csv"
            
            # ファイルがすでに存在するかチェック（存在しなければ初回だけヘッダーを書く）
            file_exists = os.path.exists(csv_path)
            
            # mode='a' (追記) で、1行終わるたびに即ハードディスクに書き込む！
            df_single.to_csv(csv_path, mode='a', header=not file_exists, index=False)

       
    # 🌟 ループを抜けた最後の df.to_csv(...) も不要になるため削除して大丈夫です。
    print(f"\n💾 [System] すべてのミクロデータがリアルタイムに安全保存されました！ -> {base_log_dir}/micro_market_results.csv")

    ray.shutdown()

if __name__ == "__main__":
    main()
