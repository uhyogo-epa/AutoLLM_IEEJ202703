#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 12:49:09 2026

@author: morimoto
"""

import ray
import numpy as np
import copy
import torch
import torch.nn.functional as F
from sklearn.neighbors import KDTree
from torch.utils.tensorboard import SummaryWriter
import os
import csv
import json
import time
from coupled_rl_agents import Actor, Critic, ReplayMemory
from second_coupled_maddpg_env import Coupled_PTN_Env
import gc


def _episode_samples_are_finite(ep_samples):
    """1エピソード分の遷移(state, action, next_state, reward, done)すべてが
    有限値かどうかを判定する。NaN/InfがReplay Bufferへ混入すると、後から
    重みだけロールバックしても混入データがサンプリングされ続けて何度でも
    損失がNaN化してしまうため、投入前にここで弾く。"""
    for s, a, ns, r, d in ep_samples:
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(a))
                and np.all(np.isfinite(ns)) and np.all(np.isfinite(r))
                and np.isfinite(d)):
            return False
    return True


@ray.remote(num_cpus =1)
class GlobalOptimizer:
    def __init__(self, initial_codesign_params, sigma, learning_rate_mu,
                 k_neighbors, update_threshold, window_size,
                 codesign_batch_size, max_global_updates, plot_save, log_dir,
                 random_seed=42):
        # EVCSLearner/EVCSTesterと異なりこのアクターだけnp.random.seedが
        # 呼ばれておらず、propose_candidate()のnp.random.normalがOS由来の
        # 未固定な乱数状態を使っていた(rl_params.random_seedを固定しても
        # mu候補が実行のたびに変わり、以降の結果全体が再現しなくなる原因の
        # 1つだった)。他のアクターと同じ「seed + オフセット」の方式で固定する。
        np.random.seed(int(random_seed) + 30000)
        self.codesign_params = np.array(initial_codesign_params, dtype=np.float32)
        self.sigma = np.array(sigma, dtype=np.float32)
        self.learning_rate_mu = learning_rate_mu
        self.k_neighbors = k_neighbors
        self.update_threshold = update_threshold
        self.window_size = window_size
        self.batch_size = codesign_batch_size
        self.max_updates = max_global_updates
        
        self.archive_mu = []
        self.archive_R = []
        self.reward_window = []
        self.update_count = 0

    def get_meta_params(self):
        return self.codesign_params, self.sigma

    def propose_candidate(self):
        epsilon = np.random.normal(0, 1, size=self.codesign_params.shape)
        candidate = self.codesign_params + self.sigma * epsilon
        return np.maximum(0.0, candidate).tolist()

    def register_result(self, mu_val, reward_val):
        self.archive_mu.append(mu_val)
        self.archive_R.append(reward_val)
        self.reward_window.append(reward_val)
        
        if len(self.reward_window) > self.window_size:
            self.reward_window.pop(0)
            
        if len(self.archive_mu) >= self.batch_size:
            self._update_mu()

    def _update_mu(self):
        if self.update_count >= self.max_updates:
            return
        X = np.array(self.archive_mu)
        Y = np.array(self.archive_R)
        
        tree = KDTree(X)
        current_mu_reshaped = self.codesign_params.reshape(1, -1)
        dist, inds = tree.query(current_mu_reshaped, k=min(self.k_neighbors, len(X)))
        
        neighbors_R = Y[inds[0]]
        best_idx = inds[0][np.argmax(neighbors_R)]
        best_mu = X[best_idx]
        
        grad = best_mu - self.codesign_params
        
        if np.linalg.norm(grad) > self.update_threshold:
            self.codesign_params += self.learning_rate_mu * grad
            self.update_count += 1
            print(f"[GlobalOptimizer] mu更新完了: {self.codesign_params}, 更新回数: {self.update_count}")

@ray.remote(num_cpus =2)
class EVCSWorker:
    def __init__(self, world_id, worker_id, env_params, rl_params):
        seed = int(rl_params.get("random_seed", 42)) + world_id * 1000 + worker_id
        self.rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        self.world_id = world_id
        self.worker_id = worker_id
        self.env = Coupled_PTN_Env(**env_params)
        self.num_actors = rl_params["num_actors"]
        self.action_dim = rl_params["action_dim"]
        self.actors = []
        for idx in range(self.num_actors):
            s_dim = 8 if idx < 3 else 3
            
            self.actors.append(
                Actor(s_dim, rl_params["action_dim"], 
                      rl_params["codesign_params_dim"], rl_params["max_action"], 
                      rl_params["action_func"], rl_params["unit_size"])
                )
        
    def run_episode(self, weights, codesign_params, expl_noise, random_act=False, calc_ni = False):
        for idx in range(self.num_actors):
            self.actors[idx].load_state_dict(weights[idx])
            
        episode_seed = int(self.rng.randint(0, 2**31 - 1))
        shared_state = self.env.reset(seed=episode_seed)
        episode_data = []
        total_r = 0.0
        done = False
        info = {}
        
        # 48ステップ（done=True）までシミュレーションの全コマを回しきる
        while not done:
            joint_action = []
            for idx in range(self.num_actors):
                actor_obs = self.env.get_actor_obs(shared_state, actor_id=idx)
                    
                if random_act:
                    act = self.rng.uniform(0.0, 1.0, (self.action_dim,))
                else:
                    act = self.actors[idx].select_action(actor_obs, codesign_params)
                    act = np.clip(act + self.rng.normal(0, expl_noise, size=self.action_dim), 0.0, 1.0)
                joint_action.append(act)
                
            flat_joint_action = np.concatenate(joint_action)
            
           
            
            next_shared_state, reward, done, info = self.env.step(flat_joint_action, codesign_params)
            
            # LearnerのReplayMemoryに渡すため、各ステップの遷移をバッファにしっかり記録
            episode_data.append((shared_state, flat_joint_action, next_shared_state, reward, float(done)))
            total_r += np.sum(reward)
            
            shared_state = next_shared_state
            
        if calc_ni:
            try:
                ni_dict = self.env.compute_no_regret_index(
                    flat_joint_action, codesign_params)
                ni_gen_val = ni_dict.get("ni_gen")
                ni_evcs_val = ni_dict.get("ni_evcs")
                ni_status = "ok"
                ni_error = None
                ni_diagnostics = copy.deepcopy(
                    getattr(self.env, "last_ni_diagnostics", {}))
            except Exception as exc:
                ni_gen_val = float("nan")
                ni_evcs_val = float("nan")
                ni_status = "error"
                ni_error = f"{type(exc).__name__}: {exc}"
                ni_diagnostics = {}
            finally:
                gc.collect()
        else:
            ni_gen_val = None
            ni_evcs_val = None
            ni_status = "not_scheduled"
            ni_error = None
            ni_diagnostics = {}
        if not isinstance(info, dict):
            info = {}
        info["no_regret_index_gen"] = ni_gen_val
        info["no_regret_index_evcs"] = ni_evcs_val
        info["ni_status"] = ni_status
        info["ni_error"] = ni_error
        info["ni_diagnostics"] = ni_diagnostics
        
        gc.collect()
        
        return self.worker_id, episode_data, total_r, info

@ray.remote(num_cpus =1)
class EVCSLearner:
    def __init__(self, rl_params):
        seed = int(rl_params.get("random_seed", 42)) + 10000
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.num_actors = rl_params["num_actors"]
        self.batch_size = rl_params["batch_size"]
        self.gamma = rl_params["gamma"]
        self.tau = rl_params["tau"]
        
        self.memory = ReplayMemory(rl_params["memory_size"], rl_params["shared_state_dim"], 
                                   rl_params["action_dim"], self.num_actors, rl_params["codesign_params_dim"])
        # Actorネットワーク構築 (発電3社: 8次元, EVCS4社: 3次元)
        self.actors = []
        for idx in range(self.num_actors):
            s_dim = 8 if idx < 3 else 3
            self.actors.append(
                Actor(s_dim, rl_params["action_dim"], rl_params["codesign_params_dim"], 
                      rl_params["max_action"], rl_params["action_func"], rl_params["unit_size"])
            )
        self.actor_targets = copy.deepcopy(self.actors)
        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=rl_params["lr_actor"]) if hasattr(torch.optim, "開閉器") else torch.optim.Adam(a.parameters(), lr=rl_params["lr_actor"]) for a in self.actors]
        
        #total_act_dim = rl_params["action_dim"] * self.num_actors
        #self.critics = [Critic(rl_params["shared_state_dim"], total_act_dim, rl_params["codesign_params_dim"], rl_params["unit_size"]) for _ in range(self.num_actors)]
        # ⬇️ 🌟【修正後】アクターごとにCriticの入力次元を分離定義 🌟 ⬇️
        self.critics = []
        for idx in range(self.num_actors):
            if idx < 3:
                # 発電事業者：自分の行動(1) + 他の発電2人の行動(2) = 計3次元
                act_dim_for_critic = 3  
            else:
                # EVCS事業者：自分の行動(1) + 発電3人の行動(3) + 近傍EVCS平均(1) = 計5次元
                act_dim_for_critic = 5  
                
            self.critics.append(
                Critic(rl_params["shared_state_dim"], act_dim_for_critic, 
                       rl_params["codesign_params_dim"], rl_params["unit_size"])
            )
        # ⬆️ 🌟【修正ここまで】🌟 ⬆️
        self.critic_targets = copy.deepcopy(self.critics)
        self.critic_opts = [torch.optim.Adam(c.parameters(), lr=rl_params["lr_critic"]) for c in self.critics]
        
        self.cycle_count = 0
        self.env_dummy = Coupled_PTN_Env()
        
        self.custom_neighbors = {
            0: [1, 2, 3],    # エージェント0 (Node 5) の近傍は 1, 2
            1: [0, 2, 3], # エージェント1 (Node 11) の近傍
            2: [1, 3, 0], # エージェント2 (Node 15) の近傍
            3: [0, 1, 2],    # エージェント3 (Node 16) の近傍
            
        }
        
    def get_weights(self):
        return [a.state_dict() for a in self.actors]

    def save_checkpoint(self, path):
        """Actor/Critic/target/optimizer一式とcycle_countをディスクへ保存する。

        optimizer stateも含める理由: AdamのExponential Moving Average
        (exp_avg/exp_avg_sq) は一度でもNaN勾配を吸収すると、以後
        減衰率×NaN+新値=NaN が永続するため二度と健全化しない。重みだけ
        良いcheckpointへ戻しても、直後の1回のstep()で再びNaNへ壊れる。
        ロールバックを安全策として機能させるにはoptimizer stateも
        同じ時点まで巻き戻す必要がある。
        """
        payload = {
            "cycle_count": self.cycle_count,
            "actors": [a.state_dict() for a in self.actors],
            "actor_targets": [a.state_dict() for a in self.actor_targets],
            "actor_opts": [o.state_dict() for o in self.actor_opts],
            "critics": [c.state_dict() for c in self.critics],
            "critic_targets": [c.state_dict() for c in self.critic_targets],
            "critic_opts": [o.state_dict() for o in self.critic_opts],
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)  # 途中で落ちても壊れたckptファイルを残さない
        return path

    def load_checkpoint(self, path):
        """save_checkpointで保存した一式を現在のネットワークへ復元する。"""
        payload = torch.load(path, map_location="cpu")
        self.cycle_count = payload["cycle_count"]
        for a, sd in zip(self.actors, payload["actors"]):
            a.load_state_dict(sd)
        for a, sd in zip(self.actor_targets, payload["actor_targets"]):
            a.load_state_dict(sd)
        for o, sd in zip(self.actor_opts, payload["actor_opts"]):
            o.load_state_dict(sd)
        for c, sd in zip(self.critics, payload["critics"]):
            c.load_state_dict(sd)
        for c, sd in zip(self.critic_targets, payload["critic_targets"]):
            c.load_state_dict(sd)
        for o, sd in zip(self.critic_opts, payload["critic_opts"]):
            o.load_state_dict(sd)
        return self.cycle_count

    def add_repl_buffer(self, samples, codesign_params):
        for s, a, ns, r, d in samples:
            self.memory.add(s, a, ns, r, d, codesign_params)

    def update_networks(self):
        if self.memory.size < self.batch_size:
            return self.get_weights(), self.cycle_count, {"critic_loss": 0.0, "actor_loss": 0.0}
            
        states, actions, next_states, rewards, not_dones, c_params = self.memory.sample(self.batch_size)
        
        # Target Actions の計算（各々の隔離部分観測を復元して予測）
        target_next_actions = []
        for idx in range(self.num_actors):
            # 各エージェントにNext Stateからスライスした隔離観測を配る
            obs_list = []
            for b in range(self.batch_size):
                obs_list.append(self.env_dummy.get_actor_obs(next_states[b].numpy(), actor_id=idx))
            batch_obs = torch.FloatTensor(np.array(obs_list))
            target_next_actions.append(self.actor_targets[idx](batch_obs, c_params))
            
        # --- [平均場変換：Target Next Actions 用] ---
        # target_next_actions のリストからタイプ別に分ける
        gen_next_acts = torch.cat(target_next_actions[0:3], dim=1)   # 発電3人の行動 (batch, 3)
        evcs_next_acts = torch.cat(target_next_actions[3:7], dim=1) # EVCS8人の行動 (batch, 8)
        # --------------------------------------------
        
        # Critic と Actor の更新
        # ★ 追加: ループ外で最終的な Loss を保持する変数を初期化
        last_critic_loss_val = 0.0
        last_actor_loss_val = 0.0
        
        for idx in range(self.num_actors):
            # 🌟 ① Target Q のための平均場アクション入力を構成 (11次元 -> 5次元へ圧縮)
            if idx >= 3: # 自分がEVCSの場合
                my_next_act = target_next_actions[idx]
                # 🌟 修正後:
                evcs_local_idx = idx - 3  # 0~7 のEVCS内インデックスに変換
                # 手入力辞書から近傍リストを取得（指定がなければ自分以外全員をフォールバック）
                neighbor_idxs = self.custom_neighbors.get(evcs_local_idx, [j for j in range(4) if j != evcs_local_idx])
                # 近傍のスタンドだけの平均値を計算（ローカル平均場）
                mean_evcs_next_act = torch.mean(evcs_next_acts[:, neighbor_idxs], dim=1, keepdim=True)
                
                # 5次元に結合: [自分(1), 発電3人(3), 他EVCS平均(1)]
                mf_next_actions = torch.cat([my_next_act, gen_next_acts, mean_evcs_next_act], dim=1)
            else: # 自分が発電事業者の場合
                my_next_act = target_next_actions[idx]
                other_gen_idx = [j for j in range(3) if j != idx]
                other_gen_next_acts = gen_next_acts[:, other_gen_idx]
                #mean_evcs_all_next_act = torch.mean(evcs_next_acts, dim=1, keepdim=True)
                #mean_evcs_block = mean_evcs_all_next_act.repeat(1, 2) # 次元数を5に揃えるためのパディング
                # 5次元に結合: [自分(1), 発電他2人(2), EVCS全員平均の複製(2)]
                #mf_next_actions = torch.cat([my_next_act, other_gen_next_acts, mean_evcs_block], dim=1)

                # 💡【修正】EVCSの平均を混ぜるパディングを廃止し、純粋に発電事業者間のみの3次元にする
                mf_next_actions = torch.cat([my_next_act, other_gen_next_acts], dim=1)
            
            target_Q = self.critic_targets[idx](next_states, mf_next_actions, c_params)
            agent_reward = rewards[:, idx:idx+1]
            target_Q = agent_reward + not_dones * self.gamma * target_Q
            
            # --- [平均場変換ロジック（現在のアクション用）] ---
            # actions はシェイプ (batch_size, 11) のTensor
            gen_curr_acts = actions[:, 0:3]
            evcs_curr_acts = actions[:, 3:7]
            
            if idx >= 3:
                my_curr_act = actions[:, idx:idx+1]
                # 🌟 修正後:
                evcs_local_idx = idx - 3
                neighbor_idxs = self.custom_neighbors.get(evcs_local_idx, [j for j in range(4) if j != evcs_local_idx])
            
                mean_evcs_curr_act = torch.mean(evcs_curr_acts[:, neighbor_idxs], dim=1, keepdim=True)
                mf_current_actions = torch.cat([my_curr_act, gen_curr_acts, mean_evcs_curr_act], dim=1)
            else:
                my_curr_act = actions[:, idx:idx+1]
                other_gen_curr_idx = [j for j in range(3) if j != idx]
                other_gen_curr_acts = gen_curr_acts[:, other_gen_curr_idx]
                #mean_evcs_all_curr_act = torch.mean(evcs_curr_acts, dim=1, keepdim=True)
                #mean_evcs_block = mean_evcs_all_curr_act.repeat(1, 2)
                #mf_current_actions = torch.cat([my_curr_act, other_gen_curr_acts, mean_evcs_block], dim=1)
                # 💡【修正】ここも同様に3次元にします
                mf_current_actions = torch.cat([my_curr_act, other_gen_curr_acts], dim=1)
                
            # -----------------------------------------------
            
            current_Q = self.critics[idx](states, mf_current_actions, c_params)
            critic_loss = F.mse_loss(current_Q, target_Q.detach())
            #last_critic_loss_val = float(critic_loss.detach().item()) # ★ 追加: 値を回収
            # 💡 安全に値だけをコピー
            last_critic_loss_val = float(critic_loss.item())
            self.critic_opts[idx].zero_grad()
            critic_loss.backward()
            self.critic_opts[idx].step()
            
            # 🌟【重要：メモリリーク対策】
            # 計算グラフを保持したテンソルを明示的に削除し、メモリを即時解放します
            del critic_loss, current_Q, target_Q
            
            # Actorの方策勾配
            curr_actions = []
            for j in range(self.num_actors):
                if j == idx:
                    obs_list = [self.env_dummy.get_actor_obs(states[b].numpy(), actor_id=j) for b in range(self.batch_size)]
                    batch_obs = torch.FloatTensor(np.array(obs_list))
                    curr_actions.append(self.actors[j](batch_obs, c_params))
                else:
                    # 自分以外は現在の行動をフリーズ

                    curr_actions.append(actions[:, j:j+1])
           
            # 🌟 ④ Actorロスのための平均場変換ロジック
            gen_actor_acts = torch.cat(curr_actions[0:3], dim=1)
            evcs_actor_acts = torch.cat(curr_actions[3:7], dim=1)
            
            if idx >= 3:
                my_actor_act = curr_actions[idx]
                # 🌟 修正後:
                evcs_local_idx = idx - 3
                neighbor_idxs = self.custom_neighbors.get(evcs_local_idx, [j for j in range(4) if j != evcs_local_idx])
            
                mean_evcs_actor_act = torch.mean(evcs_actor_acts[:, neighbor_idxs], dim=1, keepdim=True)
                mf_actor_actions = torch.cat([my_actor_act, gen_actor_acts, mean_evcs_actor_act], dim=1)
            else:
                my_actor_act = curr_actions[idx]
                other_gen_actor_idx = [j for j in range(3) if j != idx]
                other_gen_actor_acts = gen_actor_acts[:, other_gen_actor_idx]
                #mean_evcs_all_actor_act = torch.mean(evcs_actor_acts, dim=1, keepdim=True)
                #mean_evcs_block = mean_evcs_all_actor_act.repeat(1, 2)
                #mf_actor_actions = torch.cat([my_actor_act, other_gen_actor_acts, mean_evcs_block], dim=1)
                # 💡【修正】ここも同様に3次元にします
                mf_actor_actions = torch.cat([my_actor_act, other_gen_actor_acts], dim=1)
                
            actor_loss = -self.critics[idx](states, mf_actor_actions, c_params).mean()
            self.actor_opts[idx].zero_grad()
            actor_loss.backward()
            self.actor_opts[idx].step()
            
            #last_actor_loss_val = float(actor_loss.detach().item())
            last_actor_loss_val = float(actor_loss.item()) # 💡 値だけを保持
            # 🌟【重要：メモリリーク対策】
            # 計算グラフを保持したテンソルを明示的に削除し、GCに解放を促します
            del actor_loss, mf_actor_actions
            
            # ソフトターゲット更新
            for param, target_param in zip(self.actors[idx].parameters(), self.actor_targets[idx].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.critics[idx].parameters(), self.critic_targets[idx].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
        self.cycle_count += 1
        
        # ★ 変更: 計算された Loss の数値を辞書にまとめて、3つ目の戻り値として返却
        loss_dict = {
            "critic_loss": last_critic_loss_val,
            "actor_loss": last_actor_loss_val
        }
        
        return self.get_weights(), self.cycle_count, loss_dict

@ray.remote(num_cpus =1)
class EVCSTester:
    def __init__(self, rl_params, env_params, log_dir):
        seed = int(rl_params.get("random_seed", 42)) + 20000
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.env = Coupled_PTN_Env(**env_params)
        self.num_actors = rl_params["num_actors"]
        self.actors = []
        for idx in range(self.num_actors):
            s_dim = 8 if idx < 3 else 3
            self.actors.append(
                Actor(s_dim, rl_params["action_dim"], rl_params["codesign_params_dim"], 
                      rl_params["max_action"], rl_params["action_func"], rl_params["unit_size"])
            )
        self.writer = SummaryWriter(log_dir=log_dir)

    def run_test_and_log(self, weights, codesign_params, global_step, loss_info=None, info=None):
        for idx in range(self.num_actors):
            self.actors[idx].load_state_dict(weights[idx])
            
        shared_state = self.env.reset()
        
        # 🌟 指標8対策: 1ステップで打ち切らず、エピソード全体をループで回しきる
        done = False
        episode_total_reward = 0.0
        
        # テスト時各ステップのデータを集計するためのリスト
        test_prices = []
        test_flows = []
        test_bids = []
        test_lmps = []
        
        while not done:
            joint_action = []
            for idx in range(self.num_actors):
                actor_obs = self.env.get_actor_obs(shared_state, actor_id=idx)
                    
                act = self.actors[idx].select_action(actor_obs, codesign_params)
                joint_action.append(act)
                
            flat_joint_action = np.concatenate(joint_action)
            
            # 🌟 引数infoによる上書きを完全に回避し、各ステップの正しい本物データを回収
            next_shared_state, reward, done, step_info = self.env.step(flat_joint_action, codesign_params)
            
            episode_total_reward += np.sum(reward)
            shared_state = next_shared_state
            
            if "prices" in step_info: test_prices.append(step_info["prices"])
            if "evcs_flows" in step_info: test_flows.append(step_info["evcs_flows"])
            if "gen_bids" in step_info: test_bids.append(step_info["gen_bids"])
            if "lmps" in step_info: test_lmps.append(step_info["lmps"])

        # 🌟 エピソード内の全ステップの平均値に加工して集計基準を統一
        aggregated_info = {}
        if test_prices:
            aggregated_info["prices"] = {k: float(np.mean([s[k] for s in test_prices])) for k in test_prices[0].keys()}
        if test_flows:
            aggregated_info["evcs_flows"] = {k: float(np.mean([s[k] for s in test_flows])) for k in test_flows[0].keys()}
        if test_bids:
            aggregated_info["gen_bids"] = np.mean(test_bids, axis=0).tolist()
        if test_lmps:
            aggregated_info["lmps"] = {k: float(np.mean([s[k] for s in test_lmps])) for k in test_lmps[0].keys()}

        # 累積された全ステップの合計報酬を正しくプロット
        self.writer.add_scalar("Test/TotalReward", episode_total_reward, global_step)
        self.writer.add_scalar("CoDesign/Mu_1", codesign_params[0], global_step)
        self.writer.add_scalar("CoDesign/Mu_2", codesign_params[1], global_step)
        
        if loss_info is not None:
            self.writer.add_scalar("Loss/Critic_Loss", loss_info["critic_loss"], global_step)
            self.writer.add_scalar("Loss/Actor_Loss", loss_info["actor_loss"], global_step)
        
        if hasattr(self, 'writer') and self.writer is not None:
            self.writer.flush()
        
        # --- Helper関数: どんな型が来てもTensorBoardが受け取れる形に分解する ---
        def log_nested_metric(base_tag, data):
            if data is None:
                if base_tag in ["EVCS_Price", "EVCS_Traffic_Flow", "Market_LMP"]:
                    data = {"CS_1": 0.0, "CS_2": 0.0, "CS_3": 0.0}
                elif base_tag == "Generator_Bid":
                    data = [0.0, 0.0, 0.0]
                else:
                    return
                
            if isinstance(data, dict):
                for key, val in data.items():
                    if isinstance(val, dict):
                        for sub_key, sub_val in val.items():
                            self.writer.add_scalar(f"{base_tag}_{key}/{sub_key}", sub_val, global_step)
                    else:
                        self.writer.add_scalar(f"{base_tag}/{key}", val, global_step)
            elif isinstance(data, (list, np.ndarray)):
                for idx, val in enumerate(data):
                    self.writer.add_scalar(f"{base_tag}/Agent_{idx}", val, global_step)
            elif isinstance(data, (int, float, np.number, torch.Tensor)):
                self.writer.add_scalar(f"{base_tag}/Total_Value", data, global_step)

        # 🌟 全ステップ集計済みの aggregated_info を用いて安全にプロット
        if "prices" in aggregated_info:
            log_nested_metric("EVCS_Price", aggregated_info["prices"])
        if "evcs_flows" in aggregated_info:
            log_nested_metric("EVCS_Traffic_Flow", aggregated_info["evcs_flows"])
        if "gen_bids" in aggregated_info:
            log_nested_metric("Generator_Bid", aggregated_info["gen_bids"])
        if "lmps" in aggregated_info:
            log_nested_metric("Market_LMP", aggregated_info["lmps"])
                
        return episode_total_reward

@ray.remote(num_cpus =1)
class WorldManager:
    def __init__(self, world_id, global_opt_handle, num_workers, rl_params, env_params, global_opt_params, global_sync_interval, tester_eval_interval):
        self.world_id = world_id
        self.global_opt = global_opt_handle
        self.num_workers = num_workers
        self.rl_params = copy.deepcopy(rl_params)
        self.env_params = copy.deepcopy(env_params)
        self.episode_timeout_seconds = float(rl_params.get("episode_timeout_seconds", 0.0))
        self.timeout_recovery_noise = float(rl_params.get("timeout_recovery_noise", 0.1))
        self.worker_restart_counts = [0 for _ in range(num_workers)]
        self.sync_interval = global_sync_interval
        self.eval_interval = tester_eval_interval
        self.random_act_episodes = int(rl_params.get("random_act_episodes", 5))
        self.expl_noise = float(rl_params.get("expl_noise", 0.1))
        self.expl_noise_decay_episodes = int(
            rl_params.get("expl_noise_decay_episodes", 500))
        self.no_regret_interval = int(rl_params.get("no_regret_interval", 20))
        self.learner_updates_per_episode = int(rl_params.get("learner_updates_per_episode", 1))
        
        self.learner = EVCSLearner.remote(rl_params)
        self.workers = [EVCSWorker.remote(world_id, i, env_params, rl_params) for i in range(num_workers)]
        
        log_path = os.path.join(global_opt_params["log_dir"], f"world_{world_id}")
        os.makedirs(log_path, exist_ok=True)
        self.progress_csv_path = os.path.join(log_path, "episode_progress.csv")
        self.tester = (
            EVCSTester.remote(rl_params, env_params, log_path)
            if self.eval_interval > 0 else None
        )
        
        self.latest_weights = ray.get(self.learner.get_weights.remote())
        self.current_codesign_params = global_opt_params["initial_codesign_params"]

        # 数値異常(NaN/Inf loss)からの自動ロールバック用に、直近の健全な
        # Learner状態を1ファイルへ上書き保存し続ける。学習開始前の初期重みを
        # 最初の「健全な状態」として保存しておく。
        self.last_good_checkpoint_path = os.path.join(log_path, "learner_last_good.pt")
        ray.get(self.learner.save_checkpoint.remote(self.last_good_checkpoint_path))
        self.anomaly_rollback_count = 0

    def _write_progress(self, record):
        row = {
            key: (json.dumps(value, ensure_ascii=False)
                  if isinstance(value, (dict, list, tuple)) else value)
            for key, value in record.items()
        }
        exists = os.path.exists(self.progress_csv_path)
        with open(self.progress_csv_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def train_loop(self, initial_mu, max_episodes=500):
        self.current_codesign_params = initial_mu
        wip_workers = []
        task_worker_ids = {}
        task_started_at = {}
        for worker_id, worker in enumerate(self.workers):
            task = worker.run_episode.remote(
                self.latest_weights, 
                self.current_codesign_params, 
                self.expl_noise, 
                random_act=True, 
                calc_ni=False)
            wip_workers.append(task)
            task_worker_ids[task] = worker_id
            task_started_at[task] = time.monotonic()
        episode_counts = 0
        print(f"[World {self.world_id}] 分散ループを開始します。")
        
        episode_history = []
        
        cycles, loss_info = 0, {"critic_loss": 0.0, "actor_loss": 0.0} # 念のため初期化
        
        global_market_info = {}
        
        while episode_counts < max_episodes:
            finished_workers, wip_workers = ray.wait(wip_workers, num_returns=1, timeout=0.1)

            if not finished_workers and self.episode_timeout_seconds > 0.0:
                now = time.monotonic()
                timed_out_task = next((
                    task for task in wip_workers
                    if now - task_started_at.get(task, now) > self.episode_timeout_seconds
                ), None)
                if timed_out_task is not None:
                    worker_id = task_worker_ids.pop(timed_out_task)
                    elapsed = now - task_started_at.pop(timed_out_task)
                    wip_workers.remove(timed_out_task)
                    ray.kill(self.workers[worker_id], no_restart=True)
                    self.worker_restart_counts[worker_id] += 1
                    restart_offset = self.worker_restart_counts[worker_id] * 100000
                    restart_rl_params = copy.deepcopy(self.rl_params)
                    restart_env_params = copy.deepcopy(self.env_params)
                    restart_rl_params["random_seed"] = int(
                        self.rl_params.get("random_seed", 42)) + restart_offset
                    restart_env_params["random_seed"] = int(
                        self.env_params.get("random_seed", 42)) + restart_offset
                    self.workers[worker_id] = EVCSWorker.remote(
                        self.world_id, worker_id,
                        restart_env_params, restart_rl_params)
                    timeout_record = {
                        "episode": episode_counts + 1,
                        "mu": list(self.current_codesign_params),
                        "ni_status": "timeout",
                        "ni_error": "episode timeout",
                        "ni_diagnostics": {},
                        "reward": -10.0,
                        "no_regret_index_gen": None,
                        "no_regret_index_evcs": None,
                        "gen_bids": None,
                        "gen_markup_rates": None,
                        "gen_lost_profits": None,
                        "traffic_converged": False,
                        "traffic_iterations": None,
                        "traffic_slsqp_success": False,
                        "episode_timeout": True,
                        "episode_data_anomaly": False,
                        "anomaly_rollback": False,
                        "anomaly_reason": None,
                        "prices": None,
                        "evcs_flows": None,
                        "evcs_real_demands": None,
                        "lmps": None,
                        "generator_dispatch": None,
                        "generator_bus_lmps": None,
                        "generator_profits": None,
                        "line_flows": None,
                        "line_loading": None,
                        "social_cost_dynamic": 0.0,
                        "social_breakdown": {},
                    }
                    episode_history.append(timeout_record)
                    self._write_progress(timeout_record)
                    current_noise = max(
                        0.0, self.expl_noise
                        * (1.0 - episode_counts / self.expl_noise_decay_episodes))
                    current_noise = max(current_noise, self.timeout_recovery_noise)
                    print(f"[World {self.world_id}] Episode {episode_counts + 1}: "
                          f"worker {worker_id} timed out after {elapsed:.1f}s; "
                          f"restarted with seed offset {restart_offset} "
                          f"and recovery noise {current_noise:.3f}.")
                    new_task = self.workers[worker_id].run_episode.remote(
                        self.latest_weights, self.current_codesign_params,
                        current_noise, random_act=False, calc_ni=False)
                    wip_workers.append(new_task)
                    task_worker_ids[new_task] = worker_id
                    task_started_at[new_task] = time.monotonic()
                    continue
            
            for worker_task in finished_workers:
                task_worker_ids.pop(worker_task, None)
                task_started_at.pop(worker_task, None)
                worker_id, ep_samples, reward_val, local_info = ray.get(worker_task)
                episode_counts += 1
                
                
                if not isinstance(local_info, dict):
                    local_info = {}
                    
                # グローバルな情報として上書き保存
                global_market_info = copy.deepcopy(local_info)
                
                
                # 🌟【詳細ログ追加】エピソード終了時（PyPSA計算完了時）のみ詳細情報を出力、それ以外は簡易表示
    
                mu_str = f"[{self.current_codesign_params[0]:.2f}, {self.current_codesign_params[1]:.2f}]"
                print(f"\n[Step {episode_counts:03d}] ★エピソード完了 (Mu: {mu_str})")
                print(f"   -> Social Welfare (Total Reward): {reward_val:.2f} ")
                
              
                # Learnerのバッファへ投入（NaN/Infを含む遷移は投入せず隔離する）
                episode_data_ok = _episode_samples_are_finite(ep_samples)
                if episode_data_ok:
                    ray.get(self.learner.add_repl_buffer.remote(
                        ep_samples, self.current_codesign_params))
                else:
                    print(f"[World {self.world_id}] Episode {episode_counts}: "
                          f"non-finite transition data detected; skipped replay buffer add.")

                anomaly_reason = None
                for _ in range(self.learner_updates_per_episode):
                    self.latest_weights, cycles, loss_info = ray.get(
                        self.learner.update_networks.remote())
                    if not (np.isfinite(loss_info["critic_loss"])
                            and np.isfinite(loss_info["actor_loss"])):
                        anomaly_reason = f"non-finite loss: {loss_info}"
                        break

                if anomaly_reason is not None:
                    self.anomaly_rollback_count += 1
                    cycles = ray.get(
                        self.learner.load_checkpoint.remote(self.last_good_checkpoint_path))
                    self.latest_weights = ray.get(self.learner.get_weights.remote())
                    print(f"[World {self.world_id}] Episode {episode_counts}: "
                          f"{anomaly_reason}; rolled back to last good checkpoint "
                          f"(cycle={cycles}, rollback #{self.anomaly_rollback_count}).")
                else:
                    ray.get(self.learner.save_checkpoint.remote(self.last_good_checkpoint_path))

                # 🌟【追加】main側へパスするためにデータを辞書に保存
                episode_history.append({
                    "episode": episode_counts,
                    "mu": list(self.current_codesign_params),
                    "ni_status": local_info.get("ni_status"),
                    "ni_error": local_info.get("ni_error"),
                    "ni_diagnostics": local_info.get("ni_diagnostics", {}),
                    "reward": reward_val,
                    "no_regret_index_gen": local_info.get("no_regret_index_gen"),
                    "no_regret_index_evcs": local_info.get("no_regret_index_evcs"),
                    "gen_bids": local_info.get("gen_bids"),
                    "gen_markup_rates": local_info.get("gen_markup_rates"),
                    "gen_lost_profits": local_info.get("gen_lost_profits"),
                    "traffic_converged": local_info.get("traffic_converged"),
                    "traffic_iterations": local_info.get("traffic_iterations"),
                    "traffic_slsqp_success": local_info.get("traffic_slsqp_success"),
                    "episode_timeout": False,
                    "episode_data_anomaly": not episode_data_ok,
                    "anomaly_rollback": anomaly_reason is not None,
                    "anomaly_reason": anomaly_reason,
                    "prices": local_info.get("prices"),
                    "evcs_flows": local_info.get("evcs_flows"),
                    "evcs_real_demands": local_info.get("evcs_real_demands"),
                    "lmps": local_info.get("lmps"),
                    "generator_dispatch": local_info.get("generator_dispatch"),
                    "generator_bus_lmps": local_info.get("generator_bus_lmps"),
                    "generator_profits": local_info.get("generator_profits"),
                    "line_flows": local_info.get("line_flows"),
                    "line_loading": local_info.get("line_loading"),
                    "social_cost_dynamic": local_info.get("social_cost_dynamic", 0.0),
                    "social_breakdown": local_info.get("social_breakdown", {})
                    })
                self._write_progress(episode_history[-1])

                # 🌟【ここに移設！】ワーカーから「本物の info」を回収した直後のこの場所でテスターを叩く！
                plot_step = cycles if cycles > 0 else episode_counts
                if self.tester is not None and episode_counts % self.eval_interval == 0:
                    self.tester.run_test_and_log.remote(
                        self.latest_weights,
                        self.current_codesign_params,
                        plot_step,
                        loss_info=loss_info,
                        info=global_market_info
                    )

                # 次のエピソードタスクを非同期投入
                is_random = (episode_counts < self.random_act_episodes)
                # ⬇️ 🌟 ここで「次のエピソードが10回に1回か」を判定するロジックを追記 🌟 ⬇️
                # 次回完了するエピソード番号（現在+1）が10の倍数なら True にする
                should_calc_ni = (
                    self.no_regret_interval > 0
                    and (episode_counts + 1) % self.no_regret_interval == 0)

                current_noise = max(
                    0.0,
                    self.expl_noise
                    * (1.0 - episode_counts / self.expl_noise_decay_episodes))
                if anomaly_reason is not None:
                    current_noise = max(current_noise, self.timeout_recovery_noise)

                if episode_counts < max_episodes:
                    new_task = self.workers[worker_id].run_episode.remote(self.latest_weights, self.current_codesign_params, current_noise, random_act=is_random, calc_ni=should_calc_ni)
                    wip_workers.append(new_task)
                    task_worker_ids[new_task] = worker_id
                    task_started_at[new_task] = time.monotonic()
                
                gc.collect()
                
            if (cycles > 0 and cycles % 50 == 0
                    and (loss_info['critic_loss'] > 0 or loss_info['actor_loss'] > 0)):
                print(f"[World {self.world_id} Learner] サイクル: {cycles} | Critic Loss: {loss_info['critic_loss']:.4f} | Actor Loss: {loss_info['actor_loss']:.4f}")
            
        print(f"[World {self.world_id}] 全エピソード完了。")
        return episode_history
