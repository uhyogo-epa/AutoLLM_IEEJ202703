#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 17:12:08 2026

@author: morimoto
"""

import numpy as np
import networkx as nx
import pypsa
import warnings
import logging
import copy
from scipy.optimize import minimize
import os

# 2026-12-03: ported from the 57-bus engine (2612, MODEL_REVISION_20261128_JA.md 2.1). Build the PyPSA network and the
# path-search graphs once and only reset the values that change. Same problems, same solver. PTN_REUSE_STRUCTURES=0
# restores the original rebuild-every-step code.
REUSE_STRUCTURES = os.environ.get('PTN_REUSE_STRUCTURES', '1') != '0'
# A QP that cycles without end becomes a failed solve instead of a hang (value from the 57-bus engine).
QP_ITERATION_LIMIT = 1_000_000

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("pypsa").setLevel(logging.ERROR)
logging.getLogger("linopy").setLevel(logging.ERROR)

# =============================================================================
# 0. グローバル正規化定数
# =============================================================================
PriceNormalization = 100.0  # 価格(円)を 0.0 ~ 1.0 付近に抑えるためのスケール定数
PowerNormalization = 6000.0  # 電力(MW)を 0.0 ~ 1.0 付近に抑えるためのスケール定数


def _default_topology_config():
    """複製元と同じ30バス・3エリア構成を返す。"""
    lines = []
    for i in range(1, 6):
        lines.append({"name": f"line_area1_{i}", "bus0": f"bus_{i}", "bus1": f"bus_{i+1}", "r": 0.02, "x": 0.06, "s_nom": 2000.0})
    lines.append({"name": "line_area1_close", "bus0": "bus_6", "bus1": "bus_1", "r": 0.02, "x": 0.06, "s_nom": 2000.0})
    for i in range(7, 11):
        lines.append({"name": f"line_area2_{i}", "bus0": f"bus_{i}", "bus1": f"bus_{i+1}", "r": 0.03, "x": 0.09, "s_nom": 2500.0})
    lines.append({"name": "line_area2_close", "bus0": "bus_11", "bus1": "bus_7", "r": 0.03, "x": 0.09, "s_nom": 2500.0})
    for i in range(12, 30):
        lines.append({"name": f"line_area3_{i}", "bus0": f"bus_{i}", "bus1": f"bus_{i+1}", "r": 0.05, "x": 0.15, "s_nom": 2000.0})
    lines.extend([
        {"name": "line_area3_close", "bus0": "bus_30", "bus1": "bus_12", "r": 0.05, "x": 0.15, "s_nom": 1500.0},
        {"name": "tie_hub_to_evcs_left", "bus0": "bus_5", "bus1": "bus_7", "r": 0.02, "x": 0.08, "s_nom": 1500.0, "mu_index": 0, "mu_scale": 100.0},
        {"name": "tie_hub_to_evcs_right", "bus0": "bus_6", "bus1": "bus_11", "r": 0.02, "x": 0.08, "s_nom": 2500.0},
        {"name": "tie_gen4_to_evcs", "bus0": "bus_12", "bus1": "bus_11", "r": 0.03, "x": 0.10, "s_nom": 1500.0, "mu_index": 1, "mu_scale": 100.0},
        {"name": "tie_gen3_to_evcs", "bus0": "bus_18", "bus1": "bus_10", "r": 0.03, "x": 0.10, "s_nom": 2000.0},
        {"name": "tie_loop_closure", "bus0": "bus_30", "bus1": "bus_1", "r": 0.05, "x": 0.15, "s_nom": 1500.0},
    ])
    return {"num_buses": 30, "v_nom": 132.0,
            "evcs_bus_map": {5: "bus_7", 11: "bus_8", 15: "bus_9", 16: "bus_10"},
            "lines": lines}


def _default_generator_config():
    return [
        {"name": "gen_1", "bus": "bus_5", "p_nom": 2200.0, "bid_index": 0, "cost_linear": 15.0, "cost_quadratic": 0.1},
        {"name": "gen_4", "bus": "bus_12", "p_nom": 2800.0, "bid_index": 1, "cost_linear": 15.0, "cost_quadratic": 0.1},
        {"name": "gen_3", "bus": "bus_18", "p_nom": 2000.0, "bid_index": 2, "cost_linear": 15.0, "cost_quadratic": 0.1},
        {"name": "fixed_competitor_bus5", "bus": "bus_5", "p_nom": 600.0, "fixed_bid": 50.0, "cost_linear": 50.0, "cost_quadratic": 0.0},
        {"name": "fixed_competitor_bus12", "bus": "bus_12", "p_nom": 600.0, "fixed_bid": 50.0, "cost_linear": 50.0, "cost_quadratic": 0.0},
        {"name": "fixed_competitor_bus18", "bus": "bus_18", "p_nom": 600.0, "fixed_bid": 50.0, "cost_linear": 50.0, "cost_quadratic": 0.0},
    ]


# =============================================================================
# 1. 内部用：弾性的需要・PGA交通シミュレータクラス
# =============================================================================
class EVTrafficSimulator:
    def __init__(self, traffic_config=None):
        self.traffic_config = traffic_config or {}
        self.G = nx.DiGraph()
        
        # 道路リンクの追加 (始点, 終点, 初期旅行時間 t0, 容量 c)
        links = [
            [1, 2, 6, 1000], [1, 3, 4, 1000],
            [2, 1, 6, 1000], [2, 6, 5, 1000],
            [3, 1, 4, 1000], [3, 4, 4, 1000], [3, 12, 4, 1000],
            [4, 3, 4, 1000], [4, 5, 2, 1000], [4, 11, 6, 1000],
            [5, 4, 2, 1000], [5, 6, 4, 1000], [5, 9, 5, 1000],
            [6, 2, 5, 1000], [6, 5, 4, 1000], [6, 8, 2, 1000],
            [7, 8, 3, 1000], [7, 18, 2, 1000],
            [8, 6, 2, 1000], [8, 7, 3, 1000], [8, 9, 5, 1000], [8, 16, 5, 1000],
            [9, 5, 5, 1000], [9, 8, 5, 1000], [9, 10, 3, 1000],
            [10, 9, 3, 1000], [10, 11, 5, 1000], [10, 15, 6, 1000], [10, 16, 4, 1000], [10, 17, 8, 1000],
            [11, 4, 6, 1000], [11, 10, 5, 1000], [11, 12, 6, 1000], [11, 14, 4, 1000],
            [12, 3, 4, 1000], [12, 11, 6, 1000], [12, 13, 3, 1000],
            [13, 12, 3, 1000], [13, 24, 4, 1000],
            [14, 11, 4, 1000], [14, 15, 5, 1000], [14, 23, 4, 1000],
            [15, 10, 6, 1000], [15, 14, 5, 1000], [15, 19, 3, 1000], [15, 22, 4, 1000],
            [16, 8, 5, 1000], [16, 10, 4, 1000], [16, 17, 2, 1000], [16, 18, 3, 1000],
            [17, 10, 8, 1000], [17, 16, 2, 1000], [17, 19, 2, 1000],
            [18, 7, 2, 1000], [18, 16, 3, 1000], [18, 20, 6, 1000],
            [19, 15, 3, 1000], [19, 17, 2, 1000], [19, 20, 4, 1000],
            [20, 18, 6, 1000], [20, 19, 4, 1000], [20, 21, 6, 1000], [20, 22, 5, 1000],
            [21, 20, 6, 1000], [21, 22, 2, 1000], [21, 24, 3, 1000],
            [22, 15, 4, 1000], [22, 20, 5, 1000], [22, 21, 2, 1000], [22, 23, 4, 1000],
            [23, 14, 4, 1000], [23, 22, 4, 1000], [23, 24, 2, 1000],
            [24, 13, 4, 1000], [24, 21, 3, 1000], [24, 23, 2, 1000]
        ]
        
        if traffic_config is not None:
            links = traffic_config["road_links"]
        energy_per_time = float(self.traffic_config.get("energy_per_time", 0.5))
        for link in links:
            u, v, t0, cap = link[:4]
            energy_cost = float(link[4]) if len(link) == 5 else float(t0) * energy_per_time
            self.G.add_edge(u, v, t0=t0, capacity=cap, energy=energy_cost)

        evcs_config = self.traffic_config.get("evcs", [
            {"node": 5, "capacity": 500.0, "waiting_t0": 0.15},
            {"node": 11, "capacity": 400.0, "waiting_t0": 0.15},
            {"node": 15, "capacity": 600.0, "waiting_t0": 0.15},
            {"node": 16, "capacity": 500.0, "waiting_t0": 0.15},
        ])
        self.evcs_nodes = [int(item["node"]) for item in evcs_config]
        self.evcs_capacities = {int(item["node"]): float(item["capacity"]) for item in evcs_config}
        self.evcs_t0 = {int(item["node"]): float(item["waiting_t0"]) for item in evcs_config}
    
        self.od_pairs = [
            {'id': 0, 'origin': 1, 'destination': 20, 'd_max': 1000.0}, 
            {'id': 1, 'origin': 20, 'destination': 1, 'd_max': 1000.0},
            {'id': 2, 'origin': 7, 'destination': 24, 'd_max': 1000.0},
            {'id': 3, 'origin': 13, 'destination': 8, 'd_max': 1000.0},
            {'id': 4, 'origin': 22, 'destination': 7, 'd_max': 500.0},
            {'id': 5, 'origin': 22, 'destination': 4, 'd_max': 500.0},
            {'id': 6, 'origin': 8, 'destination': 14, 'd_max': 800.0},
            {'id': 7, 'origin': 10, 'destination': 13, 'd_max': 1000.0},
            {'id': 8, 'origin': 12, 'destination': 6, 'd_max': 1000.0},
            {'id': 9, 'origin': 21, 'destination': 9, 'd_max': 500.0},
        ]
        if traffic_config is not None:
            self.od_pairs = traffic_config["od_pairs"]
        self.od_dict = {od['id']: od for od in self.od_pairs}

        self.battery_capacity = float(self.traffic_config.get("battery_capacity", 50.0))
        self.initial_soc = float(self.traffic_config.get("initial_soc", 8.0))
        self.reserve_soc = float(self.traffic_config.get("reserve_soc", 2.0))

        # 数学モデルの係数。以前はconfigから触れない固定値だったため、
        # traffic_configから変更可能にした(デフォルト値は従来と同じ)。
        self.omega = float(self.traffic_config.get("omega", 2.0))
        self.c1 = float(self.traffic_config.get("c1", 0.2))
        self.mamiland_penalty = float(self.traffic_config.get("mamiland_penalty", 1e5))
        self.destination_soc_penalty = float(
            self.traffic_config.get("destination_soc_penalty", 1e7))
        self.bpr_alpha = float(self.traffic_config.get("bpr_alpha", 0.15))
        self.bpr_beta = float(self.traffic_config.get("bpr_beta", 4.0))
        self.waiting_denominator_floor = float(
            self.traffic_config.get("waiting_denominator_floor", 0.1))
        self.waiting_log_floor = float(self.traffic_config.get("waiting_log_floor", 0.001))
        self.waiting_capacity_margin = float(
            self.traffic_config.get("waiting_capacity_margin", 0.1))
        self.waiting_overflow_multiplier = float(
            self.traffic_config.get("waiting_overflow_multiplier", 1000.0))
        self.path_charge_congestion_factor = float(
            self.traffic_config.get("path_charge_congestion_factor", 0.2))
        self.ue_charge_congestion_factor = float(
            self.traffic_config.get("ue_charge_congestion_factor", 0.1))
        self.demand_utility = float(self.traffic_config.get("demand_utility", 400.0))
        self.unreachable_energy = 999.0
        self.initial_path_flow = float(self.traffic_config.get("initial_path_flow", 15.0))
        self.path_cost_tolerance = float(self.traffic_config.get("path_cost_tolerance", 1e-4))
        self.active_flow_tolerance = 1e-5
        self.max_ue_iterations = int(self.traffic_config.get("max_ue_iterations", 30))
        self.flow_convergence_tolerance = float(self.traffic_config.get("flow_convergence_tolerance", 0.1))
        self.slsqp_max_iterations = int(self.traffic_config.get("slsqp_max_iterations", 100))
        self.slsqp_max_function_evaluations = int(
            self.traffic_config.get("slsqp_max_function_evaluations", 1000))
        self.slsqp_ftol = float(self.traffic_config.get("slsqp_ftol", 1e-6))
        self.max_paths_per_od = int(self.traffic_config.get("max_paths_per_od", 15))
        self.charge_round_digits = int(self.traffic_config.get("charge_round_digits", 2))
        self._restricted_flow_warm_start = None
        self.last_traffic_converged = False
        self.last_traffic_iterations = 0
        self.last_slsqp_success = True
        
        self.P_w = {od['id']: [] for od in self.od_pairs}

    def bpr_function(self, x_a, t0, capacity):
        # 以前はself.bpr_alpha/self.bpr_betaを定義していながら実際には
        # 0.15/4を直接書いており、この2つの属性はconfigで変更しても
        # 何も起きない「見せかけの」パラメータになっていた。修正済み
        # (デフォルト値は従来と同じ0.15/4のため、configで変更しない限り
        # 挙動は変わらない)。
        return t0 * (1.0 + self.bpr_alpha * ((x_a / (capacity + 1e-6)) ** self.bpr_beta))

    def evcs_waiting_function(self, x_k, t0, capacity):
        denom = max(capacity - x_k, self.waiting_denominator_floor)
        return t0 / denom
    
    def _get_shortest_energy(self, source, target):
        if REUSE_STRUCTURES:
            cache = self.__dict__.setdefault('_energy_cache', {})
            lengths = cache.get(source)
            if lengths is None:
                try:
                    lengths = nx.single_source_dijkstra_path_length(self.G, source, weight='energy')
                except nx.NodeNotFound:
                    lengths = {}
                cache[source] = lengths
            return lengths.get(target, self.unreachable_energy)
        try:
            return nx.dijkstra_path_length(self.G, source, target, weight='energy')
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return self.unreachable_energy

    def _pga_graph_fresh(self, od, evcs_flows, charging_prices):
        """The path-search graph of one OD at the current link costs, built anew (original code)."""
        origin_node = od['origin']
        dest_node = od['destination']
        H = nx.DiGraph()
        for u, v in self.G.edges():
            cost = self.G[u][v]['current_cost']
            energy_uv = self.G[u][v]['energy']
            energy_to_u = self._get_shortest_energy(origin_node, u)
            current_soc = self.initial_soc - energy_to_u
            no_charge_penalty = self.mamiland_penalty if (current_soc - energy_uv) <= self.reserve_soc else 0.0
            H.add_edge((u, 'no_charge'), (v, 'no_charge'), weight=cost + no_charge_penalty)
                
            min_energy_from_any_evcs = min([self._get_shortest_energy(k, v) for k in self.evcs_nodes])
            charged_penalty = self.mamiland_penalty if (self.battery_capacity - min_energy_from_any_evcs) <= self.reserve_soc else 0.0
            H.add_edge((u, 'charged'), (v, 'charged'), weight=cost + charged_penalty)
        
        for k in self.evcs_nodes:
            x_k = evcs_flows.get(k, 0.0)
            t_k = self.evcs_waiting_function(x_k, self.evcs_t0[k], self.evcs_capacities[k])
            pi_k = charging_prices.get(k, 0.0)
                
            energy_to_evcs = self._get_shortest_energy(origin_node, k)
            soc_at_evcs = self.initial_soc - energy_to_evcs
            energy_from_evcs_to_goal = self._get_shortest_energy(k, dest_node)
            
            if energy_from_evcs_to_goal > self.battery_capacity or soc_at_evcs <= 0:
                continue
            
            outgoing_energies = [self.G[k][v]['energy'] for v in self.G.successors(k)]
            energy_next = max(outgoing_energies) if outgoing_energies else 0.0
            
            required_charge = energy_from_evcs_to_goal + energy_next - soc_at_evcs
            F_k_temp = max(0.0, min(required_charge, self.battery_capacity - soc_at_evcs))
                
            grid_congestion_factor = 1.0 + self.path_charge_congestion_factor * (x_k / self.evcs_capacities[k])
            t_ch = self.c1 * F_k_temp * grid_congestion_factor
                
            charge_cost = self.omega * t_k + self.omega * t_ch + pi_k * F_k_temp
            H.add_edge((k, 'no_charge'), (k, 'charged'), weight=charge_cost)
            
        energy_to_dest = self._get_shortest_energy(origin_node, dest_node)
        final_soc_without_charge = self.initial_soc - energy_to_dest
        no_charge_goal_penalty = self.destination_soc_penalty if final_soc_without_charge <= 0 else 0.0
        
        H.add_edge((dest_node, 'no_charge'), (dest_node, 'goal_sink'), weight=no_charge_goal_penalty)
        H.add_edge((dest_node, 'charged'), (dest_node, 'goal_sink'), weight=0.0)
        return H

    def _pga_graph(self, od, evcs_flows, charging_prices):
        """_pga_graph_fresh with the graph of each OD built once: its edges (in the same order), the SOC penalties and
        the charge amounts depend only on the road network and the energies, so only the weights are set per call,
        by the same expressions."""
        cache = self.__dict__.setdefault('_pga_cache', {})
        key = (od['id'], od['origin'], od['destination'], id(self.G), self.G.number_of_edges())
        got = cache.get(key)
        if got is None:
            H = self._pga_graph_fresh(od, {}, {})
            origin_node = od['origin']
            edges = []
            for u, v in self.G.edges():
                energy_uv = self.G[u][v]['energy']
                current_soc = self.initial_soc - self._get_shortest_energy(origin_node, u)
                no_charge_penalty = self.mamiland_penalty if (current_soc - energy_uv) <= self.reserve_soc else 0.0
                min_energy_from_any_evcs = min([self._get_shortest_energy(k, v) for k in self.evcs_nodes])
                charged_penalty = self.mamiland_penalty if (self.battery_capacity - min_energy_from_any_evcs) <= self.reserve_soc else 0.0
                edges.append((self.G[u][v], H[(u, 'no_charge')][(v, 'no_charge')], no_charge_penalty,
                              H[(u, 'charged')][(v, 'charged')], charged_penalty))
            charges = []
            for k in self.evcs_nodes:
                if not H.has_edge((k, 'no_charge'), (k, 'charged')):
                    continue
                soc_at_evcs = self.initial_soc - self._get_shortest_energy(origin_node, k)
                outgoing_energies = [self.G[k][v]['energy'] for v in self.G.successors(k)]
                energy_next = max(outgoing_energies) if outgoing_energies else 0.0
                required_charge = self._get_shortest_energy(k, od['destination']) + energy_next - soc_at_evcs
                charges.append((k, H[(k, 'no_charge')][(k, 'charged')], max(0.0, min(required_charge, self.battery_capacity - soc_at_evcs))))
            got = cache[key] = (H, edges, charges)
        H, edges, charges = got
        for g, nc, nc_pen, ch, ch_pen in edges:
            cost = g['current_cost']
            nc['weight'] = cost + nc_pen
            ch['weight'] = cost + ch_pen
        for k, d, F_k_temp in charges:
            x_k = evcs_flows.get(k, 0.0)
            t_k = self.evcs_waiting_function(x_k, self.evcs_t0[k], self.evcs_capacities[k])
            pi_k = charging_prices.get(k, 0.0)
            grid_congestion_factor = 1.0 + self.path_charge_congestion_factor * (x_k / self.evcs_capacities[k])
            t_ch = self.c1 * F_k_temp * grid_congestion_factor
            d['weight'] = self.omega * t_k + self.omega * t_ch + pi_k * F_k_temp
        return H

    def solve_pga(self, link_flows, evcs_flows, charging_prices):
        new_paths_found = False
        
        for u, v in self.G.edges():
            x_a = link_flows.get((u, v), 0.0)
            self.G[u][v]['current_cost'] = self.omega * self.bpr_function(x_a, self.G[u][v]['t0'], self.G[u][v]['capacity'])

        for od in self.od_pairs:
            w_id = od['id']
            origin_node = od['origin']
            dest_node = od['destination']

            if REUSE_STRUCTURES:
                H = self._pga_graph(od, evcs_flows, charging_prices)
            else:
                H = self._pga_graph_fresh(od, evcs_flows, charging_prices)
            try:
                shortest_path_nodes = nx.shortest_path(H, source=(origin_node, 'no_charge'), target=(dest_node, 'goal_sink'), weight='weight')
                min_cost = nx.shortest_path_length(H, source=(origin_node, 'no_charge'), target=(dest_node, 'goal_sink'), weight='weight')
                
                original_nodes = []
                chosen_evcs = None
                prev_state = 'no_charge'
                
                for state_node in shortest_path_nodes:
                    if len(state_node) == 2 and state_node[1] != 'goal_sink':
                        node, state = state_node
                        if not original_nodes or original_nodes[-1] != node:
                            original_nodes.append(node)
                        if prev_state == 'no_charge' and state == 'charged' and node in self.evcs_nodes:
                            chosen_evcs = node
                        prev_state = state
                
                traversed_edges = list(zip(original_nodes[:-1], original_nodes[1:]))
                
                if chosen_evcs is not None:
                    energy_to_evcs = self._get_shortest_energy(origin_node, chosen_evcs)
                    soc_at_evcs = self.initial_soc - energy_to_evcs
                    total_energy_from_evcs_to_goal = 0.0
                    passed_evcs = False
                    for u, v in traversed_edges:
                        if u == chosen_evcs:
                            passed_evcs = True
                        if passed_evcs:
                            total_energy_from_evcs_to_goal += self.G[u][v]['energy']
                            
                    outgoing_energies = [self.G[chosen_evcs][v]['energy'] for v in self.G.successors(chosen_evcs)]
                    energy_next = max(outgoing_energies) if outgoing_energies else 0.0
                    required_charge = total_energy_from_evcs_to_goal + energy_next - soc_at_evcs
                    F_k_final = max(0.0, min(required_charge, self.battery_capacity - soc_at_evcs))
                else:
                    F_k_final = 0.0
                
                path_structure = {
                    'nodes': original_nodes, 
                    'edges': traversed_edges, 
                    'evcs': chosen_evcs, 
                    'F_k': round(F_k_final, self.charge_round_digits),
                    'cost': min_cost
                }
                
                if self.P_w[w_id]:
                    pool_current_costs = []
                    for p_item in self.P_w[w_id]:
                        path_edges = p_item['edges']
                        chosen_k = p_item['evcs']
                        F_k_val = p_item['F_k']
                        
                        # 1. 現在のリンク混雑(travel_times)を基に、この経路の最新旅行時間を計算
                        current_travel_time = sum(
                            self.G[u][v]['current_cost'] for u, v in path_edges
                        )
                        
                        # 2. この経路上のEVCSでの充電コスト（ペナルティ）を上乗せえ
                        current_charge_cost = 0.0
                        if chosen_k is not None:
                            x_k = evcs_flows.get(chosen_k, 0.0)
                            t_k = self.evcs_waiting_function(x_k, self.evcs_t0[chosen_k], self.evcs_capacities[chosen_k])
                            pi_k = charging_prices.get(chosen_k, 0.0) # 環境の充電コスト計算に合わせる
                                
                            grid_congestion_factor = 1.0 + self.path_charge_congestion_factor * (x_k / self.evcs_capacities[chosen_k])
                            t_ch = self.c1 * F_k_val * grid_congestion_factor
                            
                            # ダイクストラ探索時と完全に同じ計算式でコストを再現
                            current_charge_cost = self.omega * t_k + self.omega * t_ch + pi_k * F_k_val
                                
                        total_current_cost = current_travel_time + current_charge_cost
                        pool_current_costs.append(total_current_cost)
                            
                    # 今までに見つかった経路の中で、現在もっともマシ（最安）なコストを基準にする
                    current_min_cost = min(pool_current_costs)
                else:
                    current_min_cost = float('inf')
             
                is_duplicate = any(
                    p["nodes"] == path_structure["nodes"]
                    and p.get("evcs") == path_structure.get("evcs")
                    and abs(p.get("F_k", 0.0) - path_structure.get("F_k", 0.0))
                    < 10 ** (-self.charge_round_digits)
                    for p in self.P_w[w_id]
                )
                if len(self.P_w[w_id]) >= self.max_paths_per_od:
                    continue
                if (not is_duplicate
                        and min_cost < current_min_cost - self.path_cost_tolerance):
                    self.P_w[w_id].append(path_structure)
                    new_paths_found = True
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
                    
        return new_paths_found

    def solve_restricted_ue(self, charging_prices, evcs_flows):
        class _FunctionEvaluationLimit(RuntimeError):
            pass

        all_paths = []
        path_to_od = []
        for w_id, paths in self.P_w.items():
            for p in paths:
                all_paths.append(p)
                path_to_od.append(w_id)
                
        num_paths = len(all_paths)
        if num_paths == 0:
            return {}, {k: 0.0 for k in self.evcs_nodes}, {}, {}, {k: 0.0 for k in self.evcs_nodes}

        if self._restricted_flow_warm_start is None:
            init_flows = np.ones(num_paths) * self.initial_path_flow
        else:
            previous = np.asarray(self._restricted_flow_warm_start, dtype=float)
            init_flows = np.zeros(num_paths, dtype=float)
            copy_size = min(previous.size, num_paths)
            init_flows[:copy_size] = previous[:copy_size]

        function_evaluations = 0

        def objective_function(f):
            nonlocal function_evaluations
            function_evaluations += 1
            if function_evaluations > self.slsqp_max_function_evaluations:
                raise _FunctionEvaluationLimit
            x_a = {e: 0.0 for e in self.G.edges()}
            x_k = {k: 0.0 for k in self.evcs_nodes}
            total_F_k = {k: 0.0 for k in self.evcs_nodes}
            
            for idx, f_p in enumerate(f):
                p = all_paths[idx]
                for edge in p['edges']:
                    x_a[edge] += f_p
                if p['evcs'] is not None:
                    k = p['evcs']
                    x_k[k] += f_p
                    total_F_k[k] += p['F_k'] * f_p
            
            obj_val = 0.0
            link_marginal_cost = {}
            for u, v in self.G.edges():
                t0 = self.G[u][v]['t0']
                cap = self.G[u][v]['capacity']
                flow = x_a[(u, v)]
                obj_val += self.omega * (
                    t0 * (flow + 0.03 * flow ** 5 / (cap + 1e-6) ** 4))
                link_marginal_cost[(u, v)] = (
                    self.omega * self.bpr_function(flow, t0, cap))

            evcs_marginal_cost = {}
            for k in self.evcs_nodes:
                t0 = self.evcs_t0[k]
                cap = self.evcs_capacities[k]
                flow = x_k[k]
                threshold = cap - self.waiting_capacity_margin
                if flow < threshold:
                    obj_val += self.omega * (-t0 * np.log((cap - flow) / cap))
                    evcs_marginal_cost[k] = self.omega * t0 / (cap - flow)
                else:
                    delta = flow - threshold
                    value_at_threshold = -t0 * np.log(
                        self.waiting_capacity_margin / cap)
                    gradient_at_threshold = t0 / self.waiting_capacity_margin
                    overflow_penalty = (
                        0.5 * self.waiting_overflow_multiplier * delta ** 2)
                    obj_val += self.omega * (
                        value_at_threshold + gradient_at_threshold * delta
                        + overflow_penalty)
                    evcs_marginal_cost[k] = self.omega * (
                        gradient_at_threshold
                        + self.waiting_overflow_multiplier * delta)
            for k in self.evcs_nodes:
                flow_k = x_k[k]
                if flow_k < self.active_flow_tolerance:
                    continue
                cap = self.evcs_capacities[k]
                total_F_k_flow = total_F_k[k]
                    
                charging_time_integration = self.c1 * total_F_k_flow * (1 + self.ue_charge_congestion_factor * flow_k / cap)
                obj_val += self.omega * charging_time_integration
                pi_k = charging_prices.get(k, 0.0)
                pure_money_cost = pi_k  * total_F_k_flow
                obj_val += pure_money_cost
                    
            d_w_dict = {od['id']: 0.0 for od in self.od_pairs}
            for idx, f_p in enumerate(f):
                w_id = path_to_od[idx]
                d_w_dict[w_id] += f_p
                
            for od in self.od_pairs:
                w_id = od['id']
                d_w = d_w_dict[w_id]
                d_max = od['d_max']
                utility_coefficient = float(od.get("utility_coefficient", self.demand_utility))
                obj_val -= utility_coefficient * (d_w - 0.5 * (d_w ** 2) / d_max)

            grad = np.zeros(num_paths, dtype=np.float64)
            for idx, path in enumerate(all_paths):
                w_id = path_to_od[idx]
                od = self.od_dict[w_id]
                d_w = d_w_dict[w_id]
                d_max = od['d_max']
                utility_coefficient = float(
                    od.get("utility_coefficient", self.demand_utility))

                marginal_cost = sum(
                    link_marginal_cost[edge] for edge in path['edges'])
                k = path['evcs']
                if k is not None:
                    flow_k = x_k[k]
                    cap = self.evcs_capacities[k]
                    F_k = path['F_k']
                    total_F_k_flow = total_F_k[k]
                    marginal_cost += evcs_marginal_cost[k]
                    marginal_cost += self.omega * self.c1 * (
                        F_k * (
                            1.0
                            + self.ue_charge_congestion_factor
                            * flow_k / cap)
                        + total_F_k_flow
                        * self.ue_charge_congestion_factor / cap)
                    marginal_cost += charging_prices.get(k, 0.0) * F_k

                marginal_utility = utility_coefficient * (
                    1.0 - d_w / d_max)
                grad[idx] = marginal_cost - marginal_utility

            return obj_val, grad

        bounds = [(0.0, self.od_dict[path_to_od[idx]]['d_max']) for idx in range(num_paths)]
        constraints = []
        for od in self.od_pairs:
            w_id = od['id']
            od_path_indices = [
                i for i, path_w_id in enumerate(path_to_od)
                if path_w_id == w_id]
            jacobian = np.zeros(num_paths, dtype=np.float64)
            jacobian[od_path_indices] = -1.0
            constraints.append({
                'type': 'ineq',
                'fun': lambda f, wid=w_id, indices=od_path_indices:
                    self.od_dict[wid]['d_max'] - sum(f[i] for i in indices),
                'jac': lambda f, jac=jacobian: jac,
            })
        
        try:
            res = minimize(
                objective_function, init_flows, method="SLSQP", bounds=bounds,
                jac=True, constraints=constraints,
                options={"maxiter": self.slsqp_max_iterations, "ftol": self.slsqp_ftol, "disp": False})
        except _FunctionEvaluationLimit:
            res = None

        if res is None or not res.success:
            self.last_slsqp_success = False
            # 直前反復の有限な初期解でフォールバックする。
            optimal_f = init_flows
        else:
            optimal_f = res.x
        self._restricted_flow_warm_start = np.asarray(optimal_f, dtype=float).copy()
        
        final_x_a = {e: 0.0 for e in self.G.edges()}
        final_x_k = {k: 0.0 for k in self.evcs_nodes}
        f_pw_result = {}
        evcs_real_demands_result = {k: 0.0 for k in self.evcs_nodes}
        
        for idx, f_p in enumerate(optimal_f):
            p = all_paths[idx]
            for edge in p['edges']:
                final_x_a[edge] += f_p
            if p['evcs'] is not None:
                final_x_k[p['evcs']] += f_p
                k_node = p['evcs']
                evcs_real_demands_result[k_node] += float(f_p) * float(p['F_k'])
            f_pw_result[f"OD_{path_to_od[idx]}_Path_{idx}"] = f_p

        d_w_result = {od['id']: sum(optimal_f[i] for i, wid in enumerate(path_to_od) if wid == od['id']) for od in self.od_pairs}
        return final_x_a, final_x_k, f_pw_result, d_w_result, evcs_real_demands_result

    def calculate_transport_social_cost(self, link_flows, evcs_flows, path_flows, realized_demands):
        """確定した交通均衡から金銭移転を除く物理的交通費用を集計する。"""
        road_time_cost = 0.0
        for edge, flow in link_flows.items():
            data = self.G[edge[0]][edge[1]]
            travel_time = self.bpr_function(flow, data["t0"], data["capacity"])
            road_time_cost += self.omega * float(flow) * travel_time

        waiting_time_cost = 0.0
        evcs_time_costs = {node: 0.0 for node in self.evcs_nodes}
        for node, flow in evcs_flows.items():
            waiting_time = self.evcs_waiting_function(
                flow, self.evcs_t0[node], self.evcs_capacities[node])
            node_cost = self.omega * float(flow) * waiting_time
            waiting_time_cost += node_cost
            evcs_time_costs[node] += node_cost

        path_entries = []
        for od in self.od_pairs:
            for path in self.P_w[od["id"]]:
                path_entries.append((od["id"], path))

        charging_time_cost = 0.0
        for path_idx, (od_id, path) in enumerate(path_entries):
            path_flow = float(path_flows.get(f"OD_{od_id}_Path_{path_idx}", 0.0))
            node = path["evcs"]
            if node is None or path_flow <= 0.0:
                continue
            factor = 1.0 + self.path_charge_congestion_factor * (
                evcs_flows[node] / self.evcs_capacities[node])
            charging_time = self.c1 * float(path["F_k"]) * factor
            node_cost = self.omega * path_flow * charging_time
            charging_time_cost += node_cost
            evcs_time_costs[node] += node_cost

        unrealized_benefit_loss = 0.0
        for od in self.od_pairs:
            d_max = float(od["d_max"])
            realized = min(max(float(realized_demands.get(od["id"], 0.0)), 0.0), d_max)
            utility = float(od.get("utility_coefficient", self.demand_utility))
            max_utility = utility * (d_max - 0.5 * d_max)
            realized_utility = utility * (realized - 0.5 * realized ** 2 / d_max)
            unrealized_benefit_loss += max_utility - realized_utility

        total = road_time_cost + waiting_time_cost + charging_time_cost
        return total, unrealized_benefit_loss, evcs_time_costs

    def run_simulation(self, charging_prices):
        self._restricted_flow_warm_start = None
        self.last_traffic_converged = False
        self.last_traffic_iterations = 0
        self.last_slsqp_success = True
        int_charging_prices = {int(k): v for k, v in charging_prices.items()}
        link_flows = {e: 0.0 for e in self.G.edges()}
        evcs_flows = {k: 0.0 for k in self.evcs_nodes}
        link_flows, evcs_flows, f_pw, d_w, evcs_real_demands = self.solve_restricted_ue(int_charging_prices, evcs_flows)
        
    
        for iteration in range(self.max_ue_iterations):
            self.last_traffic_iterations = iteration + 1
            # 1. 現在のリンク流量等をもとに、最小コスト経路を探索・追加
            # 💡 【重要】solve_pga 内部では、費用(cost)を除外した「ノード列の完全一致」だけで 
            #     new_path_added を判定するように書き換えてください。
            new_path_added = self.solve_pga(link_flows, evcs_flows, int_charging_prices)
            
            # 2. 限定ユーザー均衡（配分計算）を実行
            # 物理経路が追加されても・されなくても、現在の経路プールに対して必ずフローを再配分
            new_link_flows, new_evcs_flows, f_pw, d_w, new_real_demands = self.solve_restricted_ue(int_charging_prices, evcs_flows)
            
            # 3. 収束判定：新規経路がなく、かつ交通量の変化が十分に小さくなったら終了
            if not new_path_added:
                # 流量の変化量をチェック（例: 最大変化が 0.1 未満なら収束とみなす）
                flow_diff = max(abs(new_link_flows[e] - link_flows[e]) for e in self.G.edges())
                if flow_diff < self.flow_convergence_tolerance:
                    link_flows, evcs_flows, evcs_real_demands = new_link_flows, new_evcs_flows, new_real_demands
                    self.last_traffic_converged = True
                    break
            
            # フローを更新して次のイテレーションへ
            link_flows, evcs_flows, evcs_real_demands = new_link_flows, new_evcs_flows, new_real_demands
        else:
            print(f"[Warning] 交通シミュレーションが {self.max_ue_iterations} 回以内で収束せず上限に達しました。")
        return link_flows, evcs_flows, f_pw, d_w, evcs_real_demands


# =============================================================================
# 2. 統合型環境クラス (毎ステップPyPSA実行＆リアルタイムLMP連動版)
# =============================================================================
class Coupled_PTN_Env:
    def __init__(self, num_actor=7, shared_state_dim=36, codesign_params_dim=2,
                 updates_per_episode=3, topology_config=None, generator_config=None,
                 traffic_config=None, demand_min=2.0, demand_max=8.0, random_seed=42,
                 generator_bid_cap=100.0, generator_max_markup=2.0,
                 evcs_markup_scale=100.0, diagnostics_dir=None):
        self.diagnostics_dir = diagnostics_dir
        self.diagnostic_episode_sequence = 0
        self.diagnostic_episode_seed = None
        self.num_actors = num_actor
        self.updates_per_episode = updates_per_episode
        self.codesign_params_dim = codesign_params_dim
        self.current_step = 0
        
        self.topology_config = topology_config or _default_topology_config()
        self.generator_config = generator_config or _default_generator_config()
        self.num_buses = int(self.topology_config.get("num_buses", 30))
        self.v_nom = float(self.topology_config.get("v_nom", 132.0))
        self.demand_min = float(demand_min)
        self.demand_max = float(demand_max)
        self.random_seed = int(random_seed)
        self.generator_bid_cap = float(generator_bid_cap)
        # Actorの発電行動は絶対入札価格ではなく、真の費用曲線に対する
        # マークアップ率として解釈する。generator_bid_cap は旧設定との互換用。
        self.generator_max_markup = float(generator_max_markup)
        # EVCSの「仕入れ値LMPへの上乗せ額」の最大幅。以前はコード内に
        # 100.0と直接書かれていた(config化されていなかった)。
        self.evcs_markup_scale = float(evcs_markup_scale)

        self.traffic_env = EVTrafficSimulator(traffic_config)
        self.evcs_nodes = self.traffic_env.evcs_nodes 
        raw_evcs_map = self.topology_config.get(
            "evcs_bus_map", {node: f"bus_{7 + idx}" for idx, node in enumerate(self.evcs_nodes)})
        self.node_to_bus_map = {int(node): bus for node, bus in raw_evcs_map.items()}
        
        self.strategic_generators = sorted(
            (g for g in self.generator_config if "bid_index" in g),
            key=lambda g: int(g["bid_index"]))
        self.gen_names = [g["name"] for g in self.strategic_generators]
        self.gen_buses = [g["bus"] for g in self.strategic_generators]
        self.gen_caps = np.asarray(
            [float(g["p_nom"]) for g in self.strategic_generators], dtype=np.float32)
        self.num_gens = len(self.gen_names)

        # 発電3社×8次元 + EVCS 4社×3次元 = 36次元
        self.shared_state_dim = (self.num_gens * 8) + (len(self.evcs_nodes) * 3)
        if shared_state_dim != self.shared_state_dim:
            raise ValueError(
                f"shared_state_dim={shared_state_dim} はトポロジーから計算した"
                f" {self.shared_state_dim} と一致しません。")
        
        # クラス内で最新のリアルタイムデータを記憶・維持する変数
        self.current_evcs_flows = {k: 0.0 for k in self.evcs_nodes}
        self.current_locational_prices = {k: 30.0 for k in self.evcs_nodes}  # 初期仕入れ値LMPは30.0
        
        self.episode_evcs_flows = []
        self.episode_charging_prices = []
        self.episode_gen_bids = []
        self.episode_codesign_params = None
        
        self.last_gen_bids = np.zeros(self.num_gens, dtype=np.float32)
        self.last_gen_p = np.zeros(self.num_gens, dtype=np.float32)
        self.last_gen_lmps = np.full(self.num_gens, 30.0, dtype=np.float32)
        self.last_gen_profits = np.zeros(self.num_gens, dtype=np.float32)
        self.last_unnormalized_evcs_rewards = None
        self.last_actual_charging_prices = None
        self.last_price_basis_lmps = None
        self.last_markup_rates = None
        self.last_eval_step = None
        
        
        self.rng = np.random.RandomState(self.random_seed)
        self.base_demand_matrix = self.rng.uniform(
            self.demand_min, self.demand_max,
            size=(self.num_buses, self.updates_per_episode))
        self.working_demand_matrix = None

    def reset(self, seed=None, worker_id=None):
        self.diagnostic_episode_sequence += 1
        self.diagnostic_episode_seed = seed
        self.current_step = 0
        self.current_evcs_flows = {k: 0.0 for k in self.evcs_nodes}
        self.current_locational_prices = {k: 30.0 for k in self.evcs_nodes} 
        
        self.episode_evcs_flows = []
        self.episode_charging_prices = []
        self.episode_gen_bids = []
        self.last_gen_bids.fill(0.0)
        self.last_gen_p.fill(0.0)
        self.last_gen_lmps.fill(30.0)
        self.last_gen_profits.fill(0.0)
        self.network = None
        self.last_unnormalized_evcs_rewards = None
        self.last_actual_charging_prices = None
        self.last_price_basis_lmps = None
        self.last_markup_rates = None
        self.last_eval_step = None
        
        if hasattr(self, 'traffic_env'):
            # ⭕ 修正：大文字の OD_pairs ではなく、既存の P_w のキー(w)をそのまま使って空リストにする
            if hasattr(self.traffic_env, 'P_w') and self.traffic_env.P_w:
                for w in self.traffic_env.P_w.keys():
                    self.traffic_env.P_w[w] = []
            
            # ⭕ 修正：メソッドの存在を事前にチェックしてから安全に呼び出す
            if hasattr(self.traffic_env, 'clear_flow_buffers'):
                self.traffic_env.clear_flow_buffers()
        
        # 🌟 乱数相関対策: 引数で明示的なシードがある場合はそれを最優先、Worker IDがある場合はそれを元にシードを分散
        if seed is not None:
            self.rng = np.random.RandomState(int(seed))
            self.base_demand_matrix = self.rng.uniform(
                self.demand_min, self.demand_max,
                size=(self.num_buses, self.updates_per_episode))
        elif worker_id is not None:
            self.rng = np.random.RandomState(self.random_seed + int(worker_id))
            self.base_demand_matrix = self.rng.uniform(
                self.demand_min, self.demand_max,
                size=(self.num_buses, self.updates_per_episode))
        
        self.working_demand_matrix = self.base_demand_matrix.copy()
        return self._get_shared_state()

    def _get_shared_state(self):
        """発電3社の8次元観測とEVCS4社の3次元観測を連結する。"""
        safe_step = min(self.current_step, self.working_demand_matrix.shape[1] - 1)
        normalized_demands = self.working_demand_matrix[:, safe_step] / PowerNormalization
        total_demand = float(np.sum(normalized_demands))

        generation_states = []
        mean_market_bid = float(np.mean(self.last_gen_bids) / self.generator_max_markup)
        for gen_idx in range(self.num_gens):
            bus_idx = int(self.gen_buses[gen_idx].replace("bus_", "")) - 1
            other_indices = [idx for idx in range(self.num_gens) if idx != gen_idx]
            generation_states.extend([
                self.last_gen_bids[gen_idx] / self.generator_max_markup,
                self.last_gen_p[gen_idx] / self.gen_caps[gen_idx],
                self.last_gen_lmps[gen_idx] / PriceNormalization,
                self.last_gen_profits[gen_idx] / 100000.0,
                mean_market_bid,
                np.mean(self.last_gen_bids[other_indices]) / self.generator_max_markup,
                normalized_demands[bus_idx],
                total_demand,
            ])

        evcs_states = []
        for node in self.evcs_nodes:
            flow = self.current_evcs_flows[node] / self.traffic_env.evcs_capacities[node]
            lmp = self.current_locational_prices[node] / PriceNormalization
            last_price = (
                self.episode_charging_prices[-1][node] / (PriceNormalization * 2)
                if self.episode_charging_prices else 0.0)
            evcs_states.extend([flow, lmp, last_price])

        state = np.concatenate([
            np.asarray(generation_states, dtype=np.float32),
            np.asarray(evcs_states, dtype=np.float32)])
        if state.shape != (self.shared_state_dim,):
            raise RuntimeError(f"invalid shared state shape: {state.shape}")
        return state

    def get_actor_obs(self, shared_state, actor_id):
        state = np.asarray(shared_state, dtype=np.float32)
        if state.shape != (self.shared_state_dim,):
            raise ValueError(f"shared_state must have shape ({self.shared_state_dim},), got {state.shape}")
        if actor_id < self.num_gens:
            start = actor_id * 8
            return state[start:start + 8]
        if actor_id < self.num_actors:
            start = (self.num_gens * 8) + ((actor_id - self.num_gens) * 3)
            return state[start:start + 3]
        raise IndexError(f"actor_id out of range: {actor_id}")

    def _build_pypsa_network(self, markup_rates, mu1, mu2, step_idx):
        """A template network per structure (line capacities, buses, generators), copied, with bids and loads set."""
        if not REUSE_STRUCTURES:
            return self._build_pypsa_network_fresh(markup_rates, mu1, mu2, step_idx)
        cache = self.__dict__.setdefault('_pypsa_templates', {})
        key = (step_idx, float(mu1), float(mu2))
        template = cache.get(key)
        if template is None:
            if len(cache) > 64:
                cache.clear()
            template = cache[key] = self._build_pypsa_network_fresh(markup_rates, mu1, mu2, step_idx)
        network = template.copy()
        g = network.generators
        for generator in self.generator_config:
            if "bid_index" in generator:
                multiplier = 1.0 + float(markup_rates[int(generator["bid_index"])])
                g.at[generator["name"], "marginal_cost"] = float(generator["cost_linear"]) * multiplier
                g.at[generator["name"], "marginal_cost_quadratic"] = float(generator["cost_quadratic"]) * multiplier
        p_set = network.loads_t.p_set
        for i in range(1, self.num_buses + 1):
            p_set.at[step_idx, f"load_{i}"] = self.working_demand_matrix[i-1, step_idx]
        return network

    def _build_pypsa_network_fresh(self, markup_rates, mu1, mu2, step_idx):
        """🌟 PyPSAを『現在の1つのステップ単一』のスナップショットだけで構築する"""
        network = pypsa.Network()
        network.set_snapshots([step_idx])  # 単一スナップショットに割り切る
        
        for i in range(1, self.num_buses + 1):
            network.add("Bus", f"bus_{i}", v_nom=self.v_nom)

        network.generators = network.generators.assign(marginal_cost_quadratic=0.0)
        for generator in self.generator_config:
            if "bid_index" in generator:
                bid_index = int(generator["bid_index"])
                multiplier = 1.0 + float(markup_rates[bid_index])
                marginal_cost = float(generator["cost_linear"]) * multiplier
                marginal_cost_quadratic = float(generator["cost_quadratic"]) * multiplier
            else:
                marginal_cost = float(generator.get("fixed_bid", generator.get("marginal_cost")))
                marginal_cost_quadratic = 0.0
            network.add(
                "Generator", generator["name"], bus=generator["bus"],
                p_nom=float(generator["p_nom"]), marginal_cost=marginal_cost,
                marginal_cost_quadratic=marginal_cost_quadratic)

        codesign_params = [float(mu1), float(mu2)]
        for line in self.topology_config["lines"]:
            effective_s_nom = float(line["s_nom"])
            if "mu_index" in line:
                mu_index = int(line["mu_index"])
                effective_s_nom += codesign_params[mu_index] * float(line.get("mu_scale", 1.0))
            if effective_s_nom <= 0:
                raise ValueError(f"送電線 {line['name']} の実効容量が正ではありません。")
            network.add(
                "Line", line["name"], bus0=line["bus0"], bus1=line["bus1"],
                r=float(line["r"]), x=float(line["x"]), s_nom=effective_s_nom)
        
        # 合成された現在のステップの総需要（ベース需要＋EV充電負荷）を注入
        for i in range(1, self.num_buses + 1):
            current_demand = self.working_demand_matrix[i-1, step_idx]
            network.add("Load", f"load_{i}", bus=f"bus_{i}", p_set=[current_demand])
            
        return network

    def step(self, joint_action, codesign_params):
        if self.current_step >= self.updates_per_episode:
            raise AssertionError("エピソードの上限に達しています。reset()を実行してください。")
            
        if self.current_step == 0 and codesign_params is not None:
            self.episode_codesign_params = codesign_params

        # 発電Actorは真の費用曲線に対するマークアップ率だけを選択する。
        markup_rates = np.array(joint_action[0:3], dtype=np.float32) * self.generator_max_markup
        self.episode_gen_bids.append(markup_rates)
        
        # 🌟 2. 【核心】クラス内に保存されているリアルタイムLMP(仕入れ値)にエージェントの上乗せアクションを足す
        charging_prices = {}
        price_basis_lmps = {}
        for idx, node in enumerate(self.evcs_nodes):
            actor_idx = 3 + idx
            current_lmp = self.current_locational_prices.get(node, 30.0) 
            price_basis_lmps[node] = float(current_lmp)
            # 設定小売価格 = 現在のリアルタイム仕入れ値LMP + 上乗せ幅(0~100円)
            charging_prices[node] = float(current_lmp) + (float(joint_action[actor_idx]) * self.evcs_markup_scale)
               
        self.episode_charging_prices.append(charging_prices)
        
        # 3. 決定した小売価格を交通網シミュレータに入力してロールアウト
        link_flows, evcs_flows, path_flows, realized_demands, evcs_real_demands = (
            self.traffic_env.run_simulation(charging_prices))
        self.current_evcs_flows = evcs_flows
        self.episode_evcs_flows.append(evcs_flows.copy())

        # 4. EVスタンドで発生した充電総需要(MW)を電力グリッド需要マトリクスに加算・マージ
        self.working_demand_matrix[:, self.current_step] = self.base_demand_matrix[:, self.current_step]
        for node, flow in evcs_flows.items():
            bus_name = self.node_to_bus_map[node]  
            bus_num = int(bus_name.replace("bus_", ""))
            grid_bus_idx = bus_num - 1  
            charging_demand_mw = float(evcs_real_demands.get(node, 0.0))
            self.working_demand_matrix[grid_bus_idx, self.current_step] += charging_demand_mw

        # 🌟 5. 【核心】毎ステップ、その場で即座にPyPSAの最適潮流計算(高解像度)を回す
        network = self._build_pypsa_network(
            markup_rates,
            self.episode_codesign_params[0], 
            self.episode_codesign_params[1],
            self.current_step
        )
        solve_status = network.optimize(snapshots=network.snapshots, solver_name="highs", solver_options={"presolve": "off", "output_flag": False, "threads": 1, "qp_iteration_limit": QP_ITERATION_LIMIT}, log_level="WARNING")
        self.network = network
        termination_condition = (
            str(solve_status[1]).lower()
            if isinstance(solve_status, tuple) and len(solve_status) > 1
            else str(solve_status).lower())
        if "optimal" not in termination_condition:
            step_rewards = np.full(self.num_actors, -10.0, dtype=np.float32)
            info = {
                "prices": charging_prices,
                "evcs_flows": evcs_flows,
                "evcs_real_demands": evcs_real_demands,
                "solver_feasible": False,
                "solver_status": termination_condition,
            }
            if self.diagnostics_dir:
                from mechanism_diagnostics import record_step
                record_step(self, info, joint_action, path_flows, realized_demands, False, termination_condition)
            self.current_step += 1
            terminated = self.current_step >= self.updates_per_episode
            self.last_unnormalized_evcs_rewards = None
            self.last_actual_charging_prices = None
            return self._get_shared_state(), step_rewards, terminated, info

        model = network.model
        
        # 🌟 6. 【核心】計算完了直後、今回の最適化で得られた最新のLMP（デュアル解）を即座に回収して保存
        # これにより、次のステップが呼び出された瞬間に自動的にこのリアルタイム価格が考慮されます。
        for node in self.evcs_nodes:
            bus_name = self.node_to_bus_map[node]
            if bus_name in network.buses_t.marginal_price.columns:
                self.current_locational_prices[node] = float(network.buses_t.marginal_price[bus_name].loc[self.current_step])
            else:
                self.current_locational_prices[node] = 30.0
        
        # 7. このステップ（マルコフ決定過程の即時報酬）の物理精算
        step_rewards = np.zeros(self.num_actors, dtype=np.float32)
        
        # (A) 発電事業者の物理報酬と市場履歴
        generator_dispatch = {}
        generator_bus_lmps = {}
        generator_profits = {}
        indiv_profits = []
        lost_profits = []
        marginal_costs = []
        total_gen_physical_cost = 0.0

        for idx, g_name in enumerate(self.gen_names):
            try:
                p_generated = float(
                    network.generators_t.p[g_name].loc[self.current_step])
            except Exception:
                p_generated = 0.0
            connected_bus = self.gen_buses[idx]
            try:
                lmp_at_bus = float(
                    network.buses_t.marginal_price[connected_bus].loc[self.current_step])
            except Exception:
                lmp_at_bus = 30.0

            revenue = lmp_at_bus * p_generated
            generator = self.strategic_generators[idx]
            cost_linear = float(generator["cost_linear"])
            cost_quadratic = float(generator["cost_quadratic"])
            physical_cost = cost_linear * p_generated + cost_quadratic * p_generated ** 2
            profit = revenue - physical_cost
            indiv_profits.append(profit)
            if lmp_at_bus > cost_linear and cost_quadratic > 0.0:
                optimal_dispatch = np.clip(
                    (lmp_at_bus - cost_linear) / (2.0 * cost_quadratic),
                    0.0, self.gen_caps[idx])
            elif lmp_at_bus > cost_linear:
                optimal_dispatch = self.gen_caps[idx]
            else:
                optimal_dispatch = 0.0
            max_potential_profit = (
                lmp_at_bus * optimal_dispatch
                - cost_linear * optimal_dispatch
                - cost_quadratic * optimal_dispatch ** 2)
            lost_profits.append(max(0.0, max_potential_profit - profit))
            marginal_costs.append(cost_linear + 2.0 * cost_quadratic * p_generated)
            total_gen_physical_cost += physical_cost
            generator_dispatch[g_name] = p_generated
            generator_bus_lmps[g_name] = lmp_at_bus
            generator_profits[g_name] = profit
            self.last_gen_bids[idx] = float(markup_rates[idx])
            self.last_gen_p[idx] = p_generated
            self.last_gen_lmps[idx] = lmp_at_bus
            self.last_gen_profits[idx] = profit

        fixed_generator_dispatch = {}
        fixed_generator_bids = {}
        fixed_generator_physical_costs = {}
        for generator in self.generator_config:
            if "bid_index" in generator:
                continue
            name = generator["name"]
            try:
                dispatch = float(network.generators_t.p[name].loc[self.current_step])
            except Exception:
                dispatch = 0.0
            fixed_bid = float(generator.get("fixed_bid", generator.get("marginal_cost")))
            cost_linear = float(generator["cost_linear"])
            cost_quadratic = float(generator["cost_quadratic"])
            physical_cost = cost_linear * dispatch + cost_quadratic * dispatch ** 2
            fixed_generator_dispatch[name] = dispatch
            fixed_generator_bids[name] = fixed_bid
            fixed_generator_physical_costs[name] = physical_cost
            total_gen_physical_cost += physical_cost

        # 送電線ごとの潮流(MW)と容量利用率(潮流/s_nom)。グリッドが実際に
        # どれだけ逼迫していたかを直接確認するための診断情報
        # (social_grid_congestion_var_lmpはバス間LMPのばらつきであり、
        # 潮流が容量にどれだけ近づいたかを直接測るものではないため)。
        line_flows = {}
        line_loading = {}
        for line_name in network.lines.index:
            try:
                flow = float(network.lines_t.p0[line_name].loc[self.current_step])
            except Exception:
                flow = 0.0
            s_nom = float(network.lines.loc[line_name, "s_nom"])
            line_flows[line_name] = flow
            line_loading[line_name] = abs(flow) / s_nom if s_nom > 0 else 0.0

        all_lmps = network.buses_t.marginal_price.loc[self.current_step].values
        var_lmp = float(np.var(all_lmps))
        mean_lmp = float(np.mean(all_lmps))
        baseline_lmp = float(np.mean(marginal_costs)) if marginal_costs else 15.0
        spike_cost = max(0.0, mean_lmp - baseline_lmp) ** 2

        transport_cost, unmet_benefit_loss, evcs_time_costs = (
            self.traffic_env.calculate_transport_social_cost(
                link_flows, evcs_flows, path_flows, realized_demands))
        social_cost_dynamic = (
            total_gen_physical_cost + transport_cost + unmet_benefit_loss)

        # 発電事業者は自社の純利益だけを報酬として観測する。
        # 社会コストは市場評価用infoにのみ残し、Actor/Criticの報酬へ混入させない。
        for idx, profit in enumerate(indiv_profits):
            step_rewards[idx] = profit / 100000.0

        # (B) EVCS事業者の物理報酬計算
        unnormalized_evcs_rewards = {}
        for idx, node in enumerate(self.evcs_nodes):
            actor_idx = self.num_gens + idx
            charging_price = float(charging_prices[node])
            lmp_cost = self.current_locational_prices[node]
            real_mw_demand = float(evcs_real_demands.get(node, 0.0))
            revenue = charging_price * real_mw_demand
            purchase_cost = lmp_cost * real_mw_demand
            raw_reward = revenue - purchase_cost - evcs_time_costs[node]
            unnormalized_evcs_rewards[actor_idx] = raw_reward
            step_rewards[actor_idx] = raw_reward / 100000.0

        marginal_bids = []
        for idx, generator in enumerate(self.strategic_generators):
            marginal_bids.append(
                (1.0 + float(markup_rates[idx]))
                * (float(generator["cost_linear"])
                   + 2.0 * float(generator["cost_quadratic"]) * self.last_gen_p[idx]))

        info = {
            "prices": charging_prices,
            "evcs_flows": evcs_flows,
            "evcs_real_demands": evcs_real_demands,
            "gen_bids": marginal_bids,
            "gen_markup_rates": markup_rates.tolist(),
            "gen_lost_profits": lost_profits,
            "traffic_converged": self.traffic_env.last_traffic_converged,
            "traffic_iterations": self.traffic_env.last_traffic_iterations,
            "traffic_slsqp_success": self.traffic_env.last_slsqp_success,
            "lmps": {self.node_to_bus_map[n]: self.current_locational_prices.get(n, 30.0)
                     for n in self.evcs_nodes},
            "generator_dispatch": generator_dispatch,
            "generator_bus_lmps": generator_bus_lmps,
            "generator_profits": generator_profits,
            "fixed_generator_dispatch": fixed_generator_dispatch,
            "fixed_generator_bids": fixed_generator_bids,
            "fixed_generator_physical_costs": fixed_generator_physical_costs,
            "line_flows": line_flows,
            "line_loading": line_loading,
            "social_cost_dynamic": social_cost_dynamic,
            "social_breakdown": {
                "true_gen_physical_cost": total_gen_physical_cost,
                "var_lmp_congestion": var_lmp,
                "price_spike_cost": spike_cost,
                "evcs_congestion_penalty": transport_cost,
                "unmet_demand_penalty": unmet_benefit_loss,
            },
        }

        if self.diagnostics_dir:
            from mechanism_diagnostics import record_step
            info["evcs_profits"] = {str(self.evcs_nodes[i]): float(unnormalized_evcs_rewards[self.num_gens+i]) for i in range(len(self.evcs_nodes))}
            record_step(self, info, joint_action, path_flows, realized_demands, True, termination_condition)

        # ステップ数のインクリメントと終了判定
        self.current_step += 1
        done = (self.current_step == self.updates_per_episode)
        
        # 新しいLMPが組み込まれた状態で次ステップの状態表現(正規化済)を作る
        next_state = self._get_shared_state() 
        self.last_unnormalized_evcs_rewards = copy.deepcopy(unnormalized_evcs_rewards)
        self.last_actual_charging_prices = copy.deepcopy(charging_prices)
        self.last_price_basis_lmps = copy.deepcopy(price_basis_lmps)
        self.last_markup_rates = np.asarray(markup_rates, dtype=np.float32).copy()
        self.last_eval_step = self.current_step - 1
        return next_state, step_rewards, done, info



    def compute_no_regret_index(self, joint_action, codesign_params):
        """最終stepの発電・EVCS双方の離散ベストレスポンスに基づく近似NIを返す。"""
        if (self.last_unnormalized_evcs_rewards is None
                or self.last_actual_charging_prices is None
                or self.last_price_basis_lmps is None
                or self.last_markup_rates is None
                or self.last_eval_step is None
                or self.network is None):
            raise RuntimeError(
                "NIを計算できる正常終了stepがありません。"
                " 最終stepのPyPSA状態とEVCS報酬を確認してください。")

        actions = np.asarray(joint_action, dtype=float)
        if actions.shape != (self.num_actors,):
            raise ValueError(
                f"joint_action must have shape ({self.num_actors},), got {actions.shape}")
        if codesign_params is None or len(codesign_params) != self.codesign_params_dim:
            raise ValueError("codesign_paramsの次元が環境設定と一致しません。")

        eval_step = int(self.last_eval_step)
        ratio_candidates = np.linspace(0.0, 1.0, 6)

        # =====================================================================
        # (A) 発電事業者のNo-Regret Index。
        # 対象は自由入札のActorである self.strategic_generators (= gen_1/gen_4/gen_3、
        # bid_indexを持つ戦略発電機) のみ。fixed_bid/marginal_cost で入札を固定している
        # 競合発電機はActorではないためNI計算には含めない。
        # 自社のマークアップ率だけを離散候補で差し替えてPyPSAを再最適化し、
        # ベストレスポンス利潤を近似する。他発電機の入札・EVCSの充電需要（総需要）は
        # working_demand_matrix に記録済みの実測値へ固定する（発電入札は交通流に影響しないため
        # EVCS側のように交通シミュレーションを再実行する必要はない）。
        # =====================================================================
        sum_actual_reward_gen = float(
            sum(float(self.last_gen_profits[idx]) for idx in range(self.num_gens)))
        sum_best_response_reward_gen = 0.0
        gen_valid_candidates = 0
        gen_invalid_candidates = 0

        for idx in range(self.num_gens):
            generator = self.strategic_generators[idx]
            connected_bus = self.gen_buses[idx]
            cost_linear = float(generator["cost_linear"])
            cost_quadratic = float(generator["cost_quadratic"])
            best_reward = float(self.last_gen_profits[idx])

            for candidate_ratio in ratio_candidates:
                candidate_markups = self.last_markup_rates.copy()
                candidate_markups[idx] = float(candidate_ratio) * self.generator_max_markup

                try:
                    v_network = self._build_pypsa_network(
                        candidate_markups,
                        float(codesign_params[0]),
                        float(codesign_params[1]),
                        eval_step)
                    solve_status = v_network.optimize(
                        snapshots=v_network.snapshots,
                        solver_name="highs",
                        solver_options={"presolve": "off", "output_flag": False, "threads": 1, "qp_iteration_limit": QP_ITERATION_LIMIT},
                        log_level="WARNING")
                    termination = (
                        str(solve_status[1]).lower()
                        if isinstance(solve_status, tuple) and len(solve_status) > 1
                        else str(solve_status).lower())
                    if "optimal" not in termination:
                        gen_invalid_candidates += 1
                        continue

                    p_generated = float(
                        v_network.generators_t.p[self.gen_names[idx]].loc[eval_step])
                    lmp_at_bus = float(
                        v_network.buses_t.marginal_price[connected_bus].loc[eval_step])
                    revenue = lmp_at_bus * p_generated
                    physical_cost = (
                        cost_linear * p_generated
                        + cost_quadratic * p_generated ** 2)
                    virtual_profit = revenue - physical_cost
                    gen_valid_candidates += 1
                    best_reward = max(best_reward, virtual_profit)
                except Exception:
                    gen_invalid_candidates += 1

            sum_best_response_reward_gen += best_reward

        if abs(sum_best_response_reward_gen - sum_actual_reward_gen) < 1e-5:
            ni_gen = 1.0
        elif sum_best_response_reward_gen > 0.0:
            ni_gen = sum_actual_reward_gen / sum_best_response_reward_gen
        else:
            ni_gen = sum_best_response_reward_gen / (sum_actual_reward_gen - 1e-5)
        ni_gen = float(np.clip(ni_gen, 0.0, 1.0))

        # =====================================================================
        # (B) EVCS事業者のNo-Regret Index（既存ロジック）
        # =====================================================================
        evcs_agent_indices = range(self.num_gens, self.num_actors)
        actual_prices = copy.deepcopy(self.last_actual_charging_prices)
        actual_rewards = copy.deepcopy(self.last_unnormalized_evcs_rewards)
        price_basis_lmps = copy.deepcopy(self.last_price_basis_lmps)

        sum_actual_reward = float(sum(actual_rewards.values()))
        sum_best_response_reward = 0.0
        valid_candidates = 0
        invalid_candidates = 0

        backup_P_w = copy.deepcopy(self.traffic_env.P_w)
        backup_warm_start = copy.deepcopy(
            getattr(self.traffic_env, "_restricted_flow_warm_start", None))
        backup_traffic_status = (
            getattr(self.traffic_env, "last_traffic_converged", False),
            getattr(self.traffic_env, "last_traffic_iterations", 0),
            getattr(self.traffic_env, "last_slsqp_success", True),
        )

        try:
            for actor_idx in evcs_agent_indices:
                node_id = self.evcs_nodes[actor_idx - self.num_gens]
                best_reward = float(actual_rewards[actor_idx])

                for candidate_action in ratio_candidates:
                    candidate_prices = actual_prices.copy()
                    candidate_retail_price = (
                        float(price_basis_lmps[node_id])
                        + float(candidate_action) * 100.0)
                    candidate_prices[node_id] = candidate_retail_price

                    for od_id in self.traffic_env.P_w:
                        self.traffic_env.P_w[od_id] = []

                    try:
                        (v_link_flows, v_evcs_flows, v_path_flows,
                         v_realized_demands, v_evcs_demands) = (
                            self.traffic_env.run_simulation(candidate_prices))
                        _, _, v_time_costs = (
                            self.traffic_env.calculate_transport_social_cost(
                                v_link_flows, v_evcs_flows,
                                v_path_flows, v_realized_demands))

                        v_network = self._build_pypsa_network(
                            self.last_markup_rates,
                            float(codesign_params[0]),
                            float(codesign_params[1]),
                            eval_step)
                        for node in self.evcs_nodes:
                            bus_name = self.node_to_bus_map[node]
                            bus_num = int(bus_name.replace("bus_", ""))
                            load_name = f"load_{bus_num}"
                            if load_name in v_network.loads.index:
                                total_load = (
                                    float(self.base_demand_matrix[bus_num - 1, eval_step])
                                    + float(v_evcs_demands.get(node, 0.0)))
                                v_network.loads_t.p_set.loc[
                                    eval_step, load_name] = total_load

                        solve_status = v_network.optimize(
                            snapshots=v_network.snapshots,
                            solver_name="highs",
                            solver_options={"presolve": "off", "output_flag": False, "threads": 1, "qp_iteration_limit": QP_ITERATION_LIMIT},
                            log_level="WARNING")
                        termination = (
                            str(solve_status[1]).lower()
                            if isinstance(solve_status, tuple) and len(solve_status) > 1
                            else str(solve_status).lower())
                        if "optimal" not in termination:
                            invalid_candidates += 1
                            continue

                        bus_name = self.node_to_bus_map[node_id]
                        virtual_lmp = float(
                            v_network.buses_t.marginal_price[bus_name].loc[eval_step])
                        virtual_demand = float(v_evcs_demands.get(node_id, 0.0))
                        virtual_reward = (
                            (candidate_retail_price - virtual_lmp) * virtual_demand
                            - float(v_time_costs.get(node_id, 0.0)))
                        valid_candidates += 1
                        best_reward = max(best_reward, virtual_reward)
                    except Exception:
                        invalid_candidates += 1

                sum_best_response_reward += best_reward
        finally:
            self.traffic_env.P_w = backup_P_w
            self.traffic_env._restricted_flow_warm_start = backup_warm_start
            (self.traffic_env.last_traffic_converged,
             self.traffic_env.last_traffic_iterations,
             self.traffic_env.last_slsqp_success) = backup_traffic_status

        if abs(sum_best_response_reward - sum_actual_reward) < 1e-5:
            ni_evcs = 1.0
        elif sum_best_response_reward > 0.0:
            ni_evcs = sum_actual_reward / sum_best_response_reward
        else:
            ni_evcs = sum_best_response_reward / (sum_actual_reward - 1e-5)
        ni_evcs = float(np.clip(ni_evcs, 0.0, 1.0))

        self.last_ni_diagnostics = {
            "gen": {
                "actual_reward_sum": sum_actual_reward_gen,
                "best_response_reward_sum": sum_best_response_reward_gen,
                "valid_candidates": gen_valid_candidates,
                "invalid_candidates": gen_invalid_candidates,
            },
            "evcs": {
                "actual_reward_sum": sum_actual_reward,
                "best_response_reward_sum": sum_best_response_reward,
                "valid_candidates": valid_candidates,
                "invalid_candidates": invalid_candidates,
            },
        }

        return {"ni_gen": ni_gen, "ni_evcs": ni_evcs}
# =============================================================================
# 3. 環境の単独動作確認スクリプト（テストベンチ）
# =============================================================================
if __name__ == "__main__":
    print("==============================================================")
    print("リアルタイム潮流計算＆価格追従型環境のテストベンチを起動します")
    print("==============================================================")
    
    EPISODE_STEPS = 5
    env = Coupled_PTN_Env(updates_per_episode=EPISODE_STEPS)
    state = env.reset()
    
    print(f"初期化に成功しました。共通状態ベクトルの総次元数: {state.shape[0]}")
    print(f"初期状態の正規化チェック (最初の5要素): {state[:5].round(3)}")
    
    dummy_codesign_params = [15.5, 15.5]
    # 全エージェントのアクション入力を 0.5 に固定
    # 発電機: 50円入札 / スタンド: リアルタイムLMP + 50円で小売
    dummy_joint_action = [0.5] * 7 
    
    for step_idx in range(EPISODE_STEPS):
        print(f"\n▶ [ステップ {step_idx + 1} / {EPISODE_STEPS}] を実行します...")
        next_state, rewards, done, info = env.step(dummy_joint_action, dummy_codesign_params)
        
        print(f"  - リアルタイムに算出された各系統の仕入れ値LMP:")
        for bus, lmp in info["lmps"].items():
            print(f"      {bus}: {lmp:.2f} 円/MWh")
            
        print(f"  - LMPをリアルタイム考慮して決定された小売設定価格 (LMP + Action×100):")
        for node, prc in info["prices"].items():
            print(f"      EVCSノード {node}: {prc:.2f} 円 (仕入れ値を自動追従)")
            
        print(f"  - スタンドの充電総需要量(MW): {info['evcs_real_demands']}")
        print(f"  - このステップの各エージェントの即時物理報酬:\n      {rewards.round(1)}")
        print(f"  - 次ステップ状態ベクトルの正規化チェック (LMP等の位置): {next_state[30:35].round(3)}")
        print(f"  - Done（エピソード終了フラグ）: {done}")
        
        state = next_state
        
    print("\n==============================================================")
    print("エピソード全体の最終評価インデックスの算出")
    print("==============================================================")
    regret_idx = env.compute_no_regret_index(dummy_joint_action, dummy_codesign_params)
    print(f"ノーレグレット・インデックス (発電事業者): {regret_idx['ni_gen']:.4f}")
    print(f"ノーレグレット・インデックス (EVCS): {regret_idx['ni_evcs']:.4f}")
    print("シミュレーションは正常に完走しました。")
