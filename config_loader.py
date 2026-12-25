import json
from pathlib import Path


class ConfigError(ValueError):
    pass


def load_config(path):
    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)
    except FileNotFoundError as exc:
        raise ConfigError(f"設定ファイルが見つかりません: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"JSONの形式が不正です: {config_path}:{exc.lineno}:{exc.colno} {exc.msg}") from exc

    validate_config(config)
    return config, config_path


def validate_config(config):
    required_sections = [
        "run", "rl_params", "global_opt_params", "env_params", "ray_params", "infrastructure_cost"
    ]
    for section in required_sections:
        if section not in config or not isinstance(config[section], dict):
            raise ConfigError(f"必須セクション {section!r} がありません。")

    run = config["run"]
    _positive_int(run, "global_rounds")
    _positive_int(run, "episodes_per_round")
    if not isinstance(run.get("output_root"), str) or not run["output_root"]:
        raise ConfigError("run.output_root は空でない文字列にしてください。")

    infrastructure = config["infrastructure_cost"]
    for key in ("capex_yen_per_km", "assumed_tie_length_km",
                "reference_tie_capacity_mw", "capacity_mw_per_mu",
                "reward_yen_scale"):
        _positive_number(infrastructure, key)

    rl = config["rl_params"]
    env = config["env_params"]
    global_opt = config["global_opt_params"]
    ray = config["ray_params"]

    for key in ("num_actors", "shared_state_dim", "action_dim", "codesign_params_dim",
                "unit_size", "batch_size", "memory_size"):
        _positive_int(rl, key)
    no_regret_interval = rl.get("no_regret_interval", 20)
    if (not isinstance(no_regret_interval, int) or isinstance(no_regret_interval, bool)
            or no_regret_interval < 0):
        raise ConfigError("no_regret_interval は0以上の整数にしてください。0で無効化します。")
    random_act_episodes = rl.get("random_act_episodes", 5)
    if (not isinstance(random_act_episodes, int) or isinstance(random_act_episodes, bool)
            or random_act_episodes < 0):
        raise ConfigError("random_act_episodes は0以上の整数にしてください。")
    if "expl_noise" in rl:
        _positive_number(rl, "expl_noise", allow_zero=True)
    if "expl_noise_decay_episodes" in rl:
        _positive_int(rl, "expl_noise_decay_episodes")
    if "episode_timeout_seconds" in rl:
        _positive_number(rl, "episode_timeout_seconds", allow_zero=True)
    if "timeout_recovery_noise" in rl:
        _positive_number(rl, "timeout_recovery_noise", allow_zero=True)
    learner_updates_per_episode = rl.get("learner_updates_per_episode", 1)
    if (not isinstance(learner_updates_per_episode, int)
            or isinstance(learner_updates_per_episode, bool)
            or learner_updates_per_episode < 0):
        raise ConfigError("learner_updates_per_episode は0以上の整数にしてください。")
    random_seed = rl.get("random_seed", 42)
    if not isinstance(random_seed, int) or isinstance(random_seed, bool) or random_seed < 0:
        raise ConfigError("rl_params.random_seed は0以上の整数にしてください。")
    for key in ("lr_actor", "lr_critic", "gamma", "tau", "max_action"):
        _positive_number(rl, key)
    if not 0 < rl["gamma"] <= 1 or not 0 < rl["tau"] <= 1:
        raise ConfigError("gamma と tau は 0より大きく1以下にしてください。")
    if rl.get("action_func") not in {"sigmoid", "tanh"}:
        raise ConfigError("action_func は sigmoid または tanh にしてください。")

    if rl["num_actors"] != 7 or env.get("num_actor") != 7:
        raise ConfigError("現在の学習器は3発電+4 EVCSの7 Actor構成に対応しています。")
    if rl["shared_state_dim"] != env.get("shared_state_dim"):
        raise ConfigError("rl_params.shared_state_dim と env_params.shared_state_dim を一致させてください。")
    if rl["codesign_params_dim"] != env.get("codesign_params_dim"):
        raise ConfigError("RL環境間で codesign_params_dim を一致させてください。")

    _positive_int(env, "updates_per_episode")
    _positive_number(env, "demand_min", allow_zero=True)
    _positive_number(env, "demand_max")
    if "generator_bid_cap" in env:
        _positive_number(env, "generator_bid_cap")
    if "generator_max_markup" in env:
        _positive_number(env, "generator_max_markup", allow_zero=True)
    if "lambda_social" in env:
        raise ConfigError("env_params.lambda_social は廃止されました。発電事業者の報酬は個別利益のみです。")
    if env["demand_min"] >= env["demand_max"]:
        raise ConfigError("env_params.demand_min は demand_max より小さくしてください。")

    topology = env.get("topology_config")
    generators = env.get("generator_config")
    traffic = env.get("traffic_config")
    if not isinstance(topology, dict):
        raise ConfigError("env_params.topology_config はオブジェクトにしてください。")
    if not isinstance(generators, list):
        raise ConfigError("env_params.generator_config は配列にしてください。")
    evcs_nodes = validate_traffic_config(traffic)
    validate_topology(topology, rl["codesign_params_dim"], evcs_nodes)
    validate_generators(generators, topology["num_buses"])

    initial_mu = global_opt.get("initial_codesign_params")
    sigma = global_opt.get("sigma")
    if not isinstance(initial_mu, list) or len(initial_mu) != rl["codesign_params_dim"]:
        raise ConfigError("initial_codesign_params の長さを codesign_params_dim と一致させてください。")
    if not isinstance(sigma, list) or len(sigma) != len(initial_mu):
        raise ConfigError("sigma の長さを initial_codesign_params と一致させてください。")
    for key in ("k_neighbors", "window_size", "codesign_batch_size", "max_global_updates"):
        _positive_int(global_opt, key)
    for key in ("learning_rate_mu", "update_threshold"):
        _positive_number(global_opt, key)

    for key in ("num_worlds", "num_workers_per_world", "global_sync_interval"):
        _positive_int(ray, key)
    tester_eval_interval = ray.get("tester_eval_interval", 0)
    if (not isinstance(tester_eval_interval, int)
            or isinstance(tester_eval_interval, bool)
            or tester_eval_interval < 0):
        raise ConfigError("tester_eval_interval は0以上の整数にしてください。0で無効化します。")


def validate_traffic_config(traffic):
    if not isinstance(traffic, dict):
        raise ConfigError("env_params.traffic_config はオブジェクトにしてください。")

    links = traffic.get("road_links")
    if not isinstance(links, list) or not links:
        raise ConfigError("traffic_config.road_links に道路リンクを指定してください。")
    road_nodes = set()
    directed_edges = set()
    adjacency = {}
    for index, link in enumerate(links):
        where = f"traffic_config.road_links[{index}]"
        if not isinstance(link, list) or len(link) not in (4, 5):
            raise ConfigError(f"{where} は [始点, 終点, 自由走行時間, 容量, 任意の消費電力] としてください。")
        source, target, free_time, capacity = link[:4]
        if (not isinstance(source, int) or isinstance(source, bool) or source <= 0
                or not isinstance(target, int) or isinstance(target, bool) or target <= 0):
            raise ConfigError(f"{where} の始点・終点は正の整数にしてください。")
        if source == target:
            raise ConfigError(f"{where} は自己ループです。")
        if (source, target) in directed_edges:
            raise ConfigError(f"道路リンクが重複しています: {source}->{target}")
        directed_edges.add((source, target))
        road_nodes.update((source, target))
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set())
        _positive_value(free_time, f"{where}[2]")
        _positive_value(capacity, f"{where}[3]")
        if len(link) == 5:
            _positive_value(link[4], f"{where}[4]")

    _positive_number(traffic, "energy_per_time")
    evcs = traffic.get("evcs")
    if not isinstance(evcs, list) or len(evcs) != 4:
        raise ConfigError("traffic_config.evcs には4か所のEVCSを指定してください。")
    evcs_nodes = []
    for index, item in enumerate(evcs):
        where = f"traffic_config.evcs[{index}]"
        for key in ("node", "capacity", "waiting_t0"):
            if key not in item:
                raise ConfigError(f"{where}.{key} がありません。")
        if item["node"] not in road_nodes:
            raise ConfigError(f"{where}.node が道路網に存在しません。")
        evcs_nodes.append(item["node"])
        _positive_number(item, "capacity", prefix=where)
        _positive_number(item, "waiting_t0", prefix=where)
    if len(set(evcs_nodes)) != 4:
        raise ConfigError("EVCSノードが重複しています。")

    od_pairs = traffic.get("od_pairs")
    if not isinstance(od_pairs, list) or not od_pairs:
        raise ConfigError("traffic_config.od_pairs に1組以上のODを指定してください。")
    od_ids = set()
    for index, od in enumerate(od_pairs):
        where = f"traffic_config.od_pairs[{index}]"
        for key in ("id", "origin", "destination", "d_max"):
            if key not in od:
                raise ConfigError(f"{where}.{key} がありません。")
        if not isinstance(od["id"], int) or isinstance(od["id"], bool) or od["id"] < 0:
            raise ConfigError(f"{where}.id は0以上の整数にしてください。")
        if od["id"] in od_ids:
            raise ConfigError(f"OD idが重複しています: {od['id']}")
        od_ids.add(od["id"])
        if od["origin"] not in road_nodes or od["destination"] not in road_nodes:
            raise ConfigError(f"{where} が道路網にないノードを参照しています。")
        if od["origin"] == od["destination"]:
            raise ConfigError(f"{where} の起点と終点が同じです。")
        _positive_number(od, "d_max", prefix=where)
        if "utility_coefficient" in od:
            _positive_number(od, "utility_coefficient", prefix=where)

        visited = set()
        pending = {od["origin"]}
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            pending.update(adjacency[node] - visited)
        if od["destination"] not in visited:
            raise ConfigError(f"{where} は起点から終点へ到達できません。")

    for key in ("battery_capacity", "initial_soc", "demand_utility", "initial_path_flow",
                "path_cost_tolerance", "flow_convergence_tolerance", "slsqp_ftol"):
        _positive_number(traffic, key)
    _positive_number(traffic, "reserve_soc", allow_zero=True)
    if traffic["initial_soc"] > traffic["battery_capacity"]:
        raise ConfigError("initial_soc は battery_capacity 以下にしてください。")
    if traffic["reserve_soc"] >= traffic["battery_capacity"]:
        raise ConfigError("reserve_soc は battery_capacity より小さくしてください。")
    for key in ("max_ue_iterations", "slsqp_max_iterations"):
        _positive_int(traffic, key)
    if "slsqp_max_function_evaluations" in traffic:
        _positive_int(traffic, "slsqp_max_function_evaluations")
    if "max_paths_per_od" in traffic:
        _positive_int(traffic, "max_paths_per_od")
    digits = traffic.get("charge_round_digits")
    if not isinstance(digits, int) or isinstance(digits, bool) or digits < 0:
        raise ConfigError("charge_round_digits は0以上の整数にしてください。")
    return evcs_nodes


def validate_topology(topology, codesign_dim, evcs_nodes):
    num_buses = topology.get("num_buses")
    if num_buses != 30:
        raise ConfigError("現在のActor/Critic状態分割を維持するため num_buses は30にしてください。")
    _positive_number(topology, "v_nom")
    lines = topology.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ConfigError("topology_config.lines に1本以上の送電線を指定してください。")

    valid_buses = {f"bus_{i}" for i in range(1, num_buses + 1)}
    names = set()
    connections = set()
    for index, line in enumerate(lines):
        where = f"topology_config.lines[{index}]"
        for key in ("name", "bus0", "bus1", "r", "x", "s_nom"):
            if key not in line:
                raise ConfigError(f"{where}.{key} がありません。")
        if line["name"] in names:
            raise ConfigError(f"送電線名が重複しています: {line['name']}")
        names.add(line["name"])
        if line["bus0"] not in valid_buses or line["bus1"] not in valid_buses:
            raise ConfigError(f"{where} が存在しないバスを参照しています。")
        if line["bus0"] == line["bus1"]:
            raise ConfigError(f"{where} の両端バスが同一です。")
        connection = frozenset((line["bus0"], line["bus1"]))
        if connection in connections:
            raise ConfigError(f"並列線は現在禁止しています: {line['bus0']}-{line['bus1']}")
        connections.add(connection)
        _positive_number(line, "r", allow_zero=True, prefix=where)
        _positive_number(line, "x", prefix=where)
        _positive_number(line, "s_nom", prefix=where)
        if "mu_index" in line:
            mu_index = line["mu_index"]
            if not isinstance(mu_index, int) or not 0 <= mu_index < codesign_dim:
                raise ConfigError(f"{where}.mu_index が範囲外です。")
            _positive_number(line, "mu_scale", allow_zero=True, prefix=where)

    adjacency = {bus: set() for bus in valid_buses}
    for line in lines:
        adjacency[line["bus0"]].add(line["bus1"])
        adjacency[line["bus1"]].add(line["bus0"])
    visited = set()
    pending = {"bus_1"}
    while pending:
        bus = pending.pop()
        if bus in visited:
            continue
        visited.add(bus)
        pending.update(adjacency[bus] - visited)
    if visited != valid_buses:
        disconnected = sorted(valid_buses - visited)
        raise ConfigError(f"送電網が連結ではありません。未接続バス: {disconnected}")

    evcs_map = topology.get("evcs_bus_map")
    expected_evcs_keys = {str(node) for node in evcs_nodes}
    if not isinstance(evcs_map, dict) or set(evcs_map) != expected_evcs_keys:
        raise ConfigError(f"evcs_bus_map のキーを交通側EVCS {sorted(expected_evcs_keys)} と一致させてください。")
    if any(bus not in valid_buses for bus in evcs_map.values()):
        raise ConfigError("evcs_bus_map が存在しないバスを参照しています。")


def validate_generators(generators, num_buses):
    valid_buses = {f"bus_{i}" for i in range(1, num_buses + 1)}
    expected = {"gen_1": 0, "gen_4": 1, "gen_3": 2}
    found = {}
    names = set()
    for index, generator in enumerate(generators):
        where = f"generator_config[{index}]"
        for key in ("name", "bus", "p_nom"):
            if key not in generator:
                raise ConfigError(f"{where}.{key} がありません。")
        if generator["name"] in names:
            raise ConfigError(f"発電機名が重複しています: {generator['name']}")
        names.add(generator["name"])
        if generator["bus"] not in valid_buses:
            raise ConfigError(f"{where} が存在しないバスを参照しています。")
        _positive_number(generator, "p_nom", prefix=where)
        for cost_key in ("cost_linear", "cost_quadratic"):
            if cost_key not in generator:
                raise ConfigError(f"{where}.{cost_key} がありません。")
            _positive_number(generator, cost_key, allow_zero=True, prefix=where)
        if "bid_index" in generator:
            found[generator["name"]] = generator["bid_index"]
            if "fixed_bid" in generator or "marginal_cost" in generator:
                raise ConfigError(f"{where} の戦略発電機に固定入札を指定できません。")
        elif "fixed_bid" in generator:
            _positive_number(generator, "fixed_bid", allow_zero=True, prefix=where)
        elif "marginal_cost" in generator:
            _positive_number(generator, "marginal_cost", allow_zero=True, prefix=where)
        else:
            raise ConfigError(f"{where} に bid_index または fixed_bid が必要です。")
    if found != expected:
        raise ConfigError(f"戦略発電機とbid_indexは {expected} にしてください。")


def _positive_int(mapping, key):
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{key} は正の整数にしてください。")


def _positive_number(mapping, key, allow_zero=False, prefix=None):
    value = mapping.get(key)
    lower_ok = value >= 0 if allow_zero and isinstance(value, (int, float)) else False
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (value > 0 or lower_ok):
        name = f"{prefix}.{key}" if prefix else key
        qualifier = "0以上" if allow_zero else "正"
        raise ConfigError(f"{name} は{qualifier}の数値にしてください。")


def _positive_value(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{name} は正の数値にしてください。")
