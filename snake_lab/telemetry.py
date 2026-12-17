from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any
import numpy as np

from .config import (
    APPLE_REWARD,
    AVERAGE_SCORE_WINDOW_RATIO,
    DEATH_PENALTY,
    DEATH_REASON_ORDER,
    DECISION_STATS_WINDOW,
    ENDGAME_MERGE_BONUS,
    MODEL_ACTION_LABELS,
    PENALTY_CATALOG,
    PPO_CRITICAL_HUNGER_PENALTY,
    PPO_FOOD_STEP_AWAY_PENALTY,
    PPO_FOOD_STEP_CLOSER_BONUS,
    PPO_SPLIT_APPLE_LOCK_PENALTY,
    PPO_VICTORY_EXTRA_BONUS,
    REWARD_CATALOG,
    STEP_REASON_ORDER,
)

CHOICE_TO_SYMBOL = {
    "Вперед": "^",
    "Влево": "<",
    "Вправо": ">",
}
SYMBOL_TO_CHOICE = {v: k for k, v in CHOICE_TO_SYMBOL.items()}

STEP_TO_SYMBOL = {
    "step": "s",
    "apple": "a",
    "looping": "l",
    "wall_collision": "w",
    "body_collision": "b",
    "victory": "v",
}
SYMBOL_TO_STEP = {v: k for k, v in STEP_TO_SYMBOL.items()}

DEATH_TO_SYMBOL = {
    "victory": "v",
    "wall_collision": "w",
    "body_collision": "b",
    "starvation": "s",
}
SYMBOL_TO_DEATH = {v: k for k, v in DEATH_TO_SYMBOL.items()}


@dataclass(slots=True)
class EpisodeStats:
    episode: int
    score: int
    reward: float
    mutation: float
    fitness: float
    steps: int
    best_score: int
    reason: str
    loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode,
            "score": self.score,
            "reward": self.reward,
            "mutation": self.mutation,
            "fitness": self.fitness,
            "steps": self.steps,
            "best_score": self.best_score,
            "reason": self.reason,
            "loss": self.loss,
        }


@dataclass
class AgentSlot:
    agent: Any | None = None
    ready: bool = False
    loading: bool = False
    error: str = ""
    loaded_checkpoint: bool = False


def make_decision_stat_bucket(initial_keys: tuple[str, ...]) -> dict[str, Any]:
    return {
        "all": {key: 0 for key in initial_keys},
        "recent": deque(maxlen=DECISION_STATS_WINDOW),
    }


def make_decision_stats() -> dict[str, dict[str, Any]]:
    return {
        "choices": make_decision_stat_bucket(MODEL_ACTION_LABELS),
        "steps": make_decision_stat_bucket(STEP_REASON_ORDER),
        "deaths": make_decision_stat_bucket(DEATH_REASON_ORDER),
    }


def export_decision_stats(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for section, bucket in stats.items():
        payload[section] = {
            "all": dict(bucket.get("all", {})),
            "recent": list(bucket.get("recent", [])),
        }
    return payload


def record_decision_stat(decision_stats: dict[str, dict[str, Any]], section: str, key: str) -> None:
    bucket = decision_stats.setdefault(section, make_decision_stat_bucket(tuple()))
    all_counts = bucket.setdefault("all", {})
    recent = bucket.setdefault("recent", deque(maxlen=DECISION_STATS_WINDOW))
    if isinstance(recent, list):
        recent = deque(recent[-DECISION_STATS_WINDOW:], maxlen=DECISION_STATS_WINDOW)
        bucket["recent"] = recent
    all_counts[key] = int(all_counts.get(key, 0)) + 1
    recent.append(key)


def average_score_window(total: int, available: int) -> int:
    total = max(0, int(total))
    available = max(0, int(available))
    if total <= 0 or available <= 0:
        return 0
    return min(available, max(1, int(round(total * AVERAGE_SCORE_WINDOW_RATIO))))


def compact_death_snapshot(snapshot: Any) -> dict[str, Any] | None:
    if not isinstance(snapshot, dict):
        return None
    allowed_keys = {
        "reason", "size", "score", "step_count", "direction", "snake",
        "food", "eaten_food_trail", "recent_steps", "planned_direction",
        "planned_target", "action", "action_random", "greedy_action",
        "move_risks", "outcome_reason", "penalty_reasons",
    }
    compact = {key: value for key, value in snapshot.items() if key in allowed_keys}
    recent_steps = compact.get("recent_steps")
    if isinstance(recent_steps, list):
        compact["recent_steps"] = [
            compact_step
            for step in recent_steps
            if (compact_step := compact_death_snapshot(step)) is not None
        ]
    return compact


def top_indices(values: np.ndarray, count: int) -> list[int]:
    if values.size == 0:
        return []
    return np.argsort(np.abs(values))[-count:].tolist()


def build_connection_payload(
    from_values: np.ndarray,
    to_values: np.ndarray,
    weights: np.ndarray,
    from_count: int,
    to_count: int,
    limit: int,
) -> list[dict[str, float | int]]:
    if weights.ndim != 2 or weights.shape[0] < to_values.size or weights.shape[1] < from_values.size:
        return []
    if from_values.size == 0 or to_values.size == 0 or limit <= 0:
        return []

    imp_from = np.sort(np.argsort(np.abs(from_values))[-from_count:])
    imp_to = np.sort(np.argsort(np.abs(to_values))[-to_count:])
    if imp_from.size == 0 or imp_to.size == 0:
        return []

    w_sub = np.asarray(weights[np.ix_(imp_to, imp_from)], dtype=np.float32)
    f_sub = np.asarray(from_values[imp_from], dtype=np.float32)
    t_sub = np.asarray(to_values[imp_to], dtype=np.float32)
    raw_inf = np.abs(w_sub * t_sub[:, None] * f_sub[None, :])

    flat_inf = raw_inf.ravel()
    flat_w = w_sub.ravel()
    max_inf = float(flat_inf.max()) if flat_inf.size else 0.0
    if max_inf > 0.0:
        scaled_inf = ((flat_inf / max_inf) ** 1.4) * 0.5
    else:
        scaled_inf = flat_inf

    n_from = int(imp_from.size)
    order = np.argsort(-scaled_inf, kind="mergesort")
    top_order = order[:limit]

    payload: list[dict[str, float | int]] = []
    for flat_idx in top_order:
        inf_val = float(scaled_inf[flat_idx])
        if inf_val <= 0.05:
            break
        ti = int(imp_to[int(flat_idx) // n_from])
        fi = int(imp_from[int(flat_idx) % n_from])
        payload.append({
            "from_index": fi,
            "to_index": ti,
            "weight": float(flat_w[flat_idx]),
            "influence": inf_val,
        })

    if not payload and flat_w.size:
        fallback_count = max(6, min(limit, limit // 3))
        fb_order = np.argsort(-np.abs(flat_w), kind="mergesort")[:fallback_count]
        for flat_idx in fb_order:
            ti = int(imp_to[int(flat_idx) // n_from])
            fi = int(imp_from[int(flat_idx) % n_from])
            payload.append({
                "from_index": fi,
                "to_index": ti,
                "weight": float(flat_w[flat_idx]),
                "influence": max(0.05, float(scaled_inf[flat_idx])),
            })

    return payload


def _format_rule_value(value: Any, prefix: str = "") -> str:
    if isinstance(value, (int, float)):
        s = f"{value:.2f}".rstrip("0").rstrip(".")
        return f"{prefix}{s}"
    return str(value)


def build_reward_rules_payload(
    agent_kind: str = "dqn",
    mode: str = "ai",
    *,
    polish_mode: bool = False,
    c3_active: bool = False,
    training_stage: str = "ppo",
    sac_polish_mode: bool = False,
    polish_no2a: bool = False,
    early_c3_start: int = 2000,
) -> dict[str, Any]:
    is_smart = str(mode) == "smart"
    is_ppo = (not is_smart) and str(agent_kind) == "ppo"
    is_sac_stage = is_ppo and str(training_stage) == "sac"
    is_sac_polish = is_sac_stage and bool(sac_polish_mode)
    is_ppo_polish = is_ppo and bool(polish_mode)
    is_2a_active = bool((is_ppo_polish and not polish_no2a) or is_sac_polish)
    is_ppo_c3 = is_ppo and (is_ppo_polish or is_sac_polish or bool(c3_active))

    base_victory = float(REWARD_CATALOG.get("victory", {}).get("value", 10.0))
    bonuses: list[dict[str, Any]] = [
        {
            "id": "apple",
            "label": "Яблоко",
            "short_label": "Яблоко",
            "value": _format_rule_value(APPLE_REWARD, prefix="+"),
            "active": True,
        },
        {
            "id": "victory",
            "label": "Победа",
            "short_label": "Победа",
            "value": _format_rule_value(base_victory + (PPO_VICTORY_EXTRA_BONUS if is_ppo else 0.0), prefix="+"),
            "formula": "+10 среда +20 PPO бонус (+4 посл. яблоко)" if is_ppo else "+10 среда (+4 посл. яблоко)",
            "active": True,
        },
    ]
    if not is_smart:
        bonuses.append({
            "id": "pocket_merge",
            "label": "Слияние",
            "short_label": "Слияние",
            "value": _format_rule_value(ENDGAME_MERGE_BONUS, prefix="+"),
            "formula": (
                "Объединение карманов в эндшпиле (кроме расколотых яблок)"
                if is_ppo_c3
                else "Объединение изолированных карманов в эндшпиле"
            ),
            "active": True,
        })
    if is_ppo:
        bonuses.append({
            "id": "food_closer",
            "label": "К яблоку",
            "short_label": "К яблоку",
            "value": _format_rule_value(PPO_FOOD_STEP_CLOSER_BONUS, prefix="+"),
            "formula": "Шаг к достижимому яблоку до эндшпиля",
            "active": True,
        })

    penalties: list[dict[str, Any]] = []
    if is_smart:
        penalties.append({
            "id": "death",
            "label": "Смерть",
            "short_label": "Смерть",
            "value": _format_rule_value(-DEATH_PENALTY),
            "active": True,
        })
    else:
        for penalty_id, item in PENALTY_CATALOG.items():
            if item.get("show_in_ui", True) is False:
                continue
            entry: dict[str, Any] = {
                "id": penalty_id,
                "label": item.get("label", penalty_id),
                "short_label": item.get("short_label", penalty_id),
                "value": _format_rule_value(item.get("value")),
                "active": True,
            }
            if is_2a_active and penalty_id == "tail_loss":
                entry["formula"] = "2A-v1: включая добровольные tb=1 яблоки"
                entry["polish"] = True
            elif is_ppo_c3 and penalty_id == "tail_close":
                entry["formula"] = "C3: снимается при спасительном пропуске расколотого яблока"
            penalties.append(entry)
        if is_ppo:
            if is_ppo_c3:
                penalties.append({
                    "id": "split_apple_lock",
                    "label": "Яблоко в замок",
                    "short_label": "Замок",
                    "value": _format_rule_value(-PPO_SPLIT_APPLE_LOCK_PENALTY),
                    "formula": f"C3 (с u{int(early_c3_start)}): нетто -2 (-6 поверх +4) за расколотое яблоко при наличии безопасного обхода с большим tcr",
                    "active": True,
                    "polish": bool(is_ppo_polish or is_sac_polish),
                })
            penalties.append({
                "id": "hunger_critical",
                "label": "Крит. голод",
                "short_label": "Голод",
                "value": _format_rule_value(-PPO_CRITICAL_HUNGER_PENALTY),
                "formula": "Штраф за каждый шаг при голоде >= 85% лимита",
                "active": True,
            })
            penalties.append({
                "id": "food_away",
                "label": "От яблока",
                "short_label": "От яблока",
                "value": _format_rule_value(-PPO_FOOD_STEP_AWAY_PENALTY),
                "formula": "Шаг от достижимого яблока до эндшпиля",
                "active": True,
            })

    note = ""
    if is_smart:
        note = "Только инференс .h5 — модель не обучается."
    elif is_ppo_polish and polish_no2a:
        note = "PPO-Polish (no2a): активны C3 (замки [1,1]) + soft A1b + PONR 10×10 (без -12 на tb=1 яблоки для защиты 15×15/25×25)."
    elif is_ppo_polish:
        note = "Polish: активны 2A-v1 (tb=1 яблоки) + C3 (замки [1,1]) + soft A1b (сжатие tb=0 логитов в эндшпиле)."
    elif is_sac_polish:
        note = "SAC-Polish (4000→5000): охлаждение SAC-v3 + 2A-v1 + C3 + PONR-майнинг перед переходом в PPO-Polish."
    elif is_sac_stage and is_ppo_c3:
        note = f"SAC-v3 + C3 (с u{int(early_c3_start)}): off-policy Soft Tree-Backup(0.85) и защита от замков [1,1]."
    elif is_sac_stage:
        note = "SAC-v3 База (0→5000): общий бэкбон 86.3K + Soft Tree-Backup(0.85), переход в PPO-Polish после u5000."
    elif is_ppo_c3:
        note = f"База + C3 (с u{int(early_c3_start)}): активна защита от замков [1,1] в эндшпиле."

    return {
        "bonuses": bonuses,
        "penalties": penalties,
        "note": note,
        "polish_mode": bool(is_ppo_polish or is_sac_polish),
    }


# 40 входных признаков внешней Keras-модели Zmey-smart (соответствуют SmartH5Agent.build_state)
SMART_SIGNAL_LABELS: tuple[str, ...] = (
    "sm_food_east",
    "sm_food_west",
    "sm_food_south",
    "sm_food_north",
    "sm_dir_up",
    "sm_dir_down",
    "sm_dir_left",
    "sm_dir_right",
    "sm_wall_east",
    "sm_wall_west",
    "sm_wall_south",
    "sm_wall_north",
    "sm_danger_fwd",
    "sm_danger_left",
    "sm_danger_right",
    "sm_free_fwd",
    "sm_free_left",
    "sm_free_right",
    "sm_free_back",
    "sm_food_dx",
    "sm_food_dy",
    "sm_food_fwd_proj",
    "sm_food_lat_proj",
    "sm_food_manh",
    "sm_snake_len",
    "sm_wall_margin",
    "sm_sim_fwd_dead",
    "sm_sim_fwd_food",
    "sm_sim_fwd_tail",
    "sm_sim_fwd_area",
    "sm_sim_left_dead",
    "sm_sim_left_food",
    "sm_sim_left_tail",
    "sm_sim_left_area",
    "sm_sim_right_dead",
    "sm_sim_right_food",
    "sm_sim_right_tail",
    "sm_sim_right_area",
    "sm_fill_ratio",
    "sm_long_snake",
)

SMART_SIGNAL_SHORT_LABELS: dict[str, str] = {
    "sm_food_east": "🍎 →",
    "sm_food_west": "🍎 ←",
    "sm_food_south": "🍎 ↓",
    "sm_food_north": "🍎 ↑",
    "sm_dir_up": "🧭 ↑",
    "sm_dir_down": "🧭 ↓",
    "sm_dir_left": "🧭 ←",
    "sm_dir_right": "🧭 →",
    "sm_wall_east": "🧱 →",
    "sm_wall_west": "🧱 ←",
    "sm_wall_south": "🧱 ↓",
    "sm_wall_north": "🧱 ↑",
    "sm_danger_fwd": "⚠ ↑",
    "sm_danger_left": "⚠ ←",
    "sm_danger_right": "⚠ →",
    "sm_free_fwd": "📏 ↑",
    "sm_free_left": "📏 ←",
    "sm_free_right": "📏 →",
    "sm_free_back": "📏 ↓",
    "sm_food_dx": "🍎 dX",
    "sm_food_dy": "🍎 dY",
    "sm_food_fwd_proj": "🍎 F",
    "sm_food_lat_proj": "🍎 L",
    "sm_food_manh": "🍎\u2009📏",
    "sm_snake_len": "🐍 #",
    "sm_wall_margin": "🧱\u2009📏",
    "sm_sim_fwd_dead": "💀 ↑",
    "sm_sim_fwd_food": "🎯 ↑",
    "sm_sim_fwd_tail": "🐍 ↑",
    "sm_sim_fwd_area": "📐 ↑",
    "sm_sim_left_dead": "💀 ←",
    "sm_sim_left_food": "🎯 ←",
    "sm_sim_left_tail": "🐍 ←",
    "sm_sim_left_area": "📐 ←",
    "sm_sim_right_dead": "💀 →",
    "sm_sim_right_food": "🎯 →",
    "sm_sim_right_tail": "🐍 →",
    "sm_sim_right_area": "📐 →",
    "sm_fill_ratio": "📊 %",
    "sm_long_snake": "🐍 +",
}

_SMART_WEIGHTS_CACHE: dict[int, list[tuple[np.ndarray, np.ndarray, str]]] = {}


def _extract_keras_dense_layers(model: Any) -> list[tuple[np.ndarray, np.ndarray, str]]:
    cache_key = id(model)
    cached = _SMART_WEIGHTS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    extracted: list[tuple[np.ndarray, np.ndarray, str]] = []
    for layer in getattr(model, "layers", []):
        weights = layer.get_weights() if hasattr(layer, "get_weights") else []
        if len(weights) >= 2 and getattr(weights[0], "ndim", 0) == 2:
            w = np.asarray(weights[0], dtype=np.float32)
            b = np.asarray(weights[1], dtype=np.float32)
            act_fn = getattr(layer, "activation", None)
            act_name = getattr(act_fn, "__name__", "linear") if act_fn is not None else "linear"
            extracted.append((w, b, str(act_name)))
    if len(_SMART_WEIGHTS_CACHE) > 8:
        _SMART_WEIGHTS_CACHE.clear()
    _SMART_WEIGHTS_CACHE[cache_key] = extracted
    return extracted


def _apply_numpy_activation(x: np.ndarray, act_name: str) -> np.ndarray:
    if act_name == "relu":
        return np.maximum(x, 0.0)
    if act_name == "tanh":
        return np.tanh(x)
    if act_name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    if act_name == "softmax":
        shifted = x - np.max(x)
        ex = np.exp(shifted)
        return ex / np.maximum(1e-8, np.sum(ex))
    return x


def build_smart_network_payload(smart_agent: Any, game: Any) -> dict[str, Any]:
    """Строит реальный граф Keras-модели Zmey-smart чистым NumPy без изменения smart_agent.py."""
    labels = list(SMART_SIGNAL_LABELS)
    empty_payload = {
        "global_signals": {"labels": labels, "values": [0.0] * len(labels)},
        "ego_map": None,
        "hidden1": [],
        "hidden2": [],
        "output": [0.0] * len(MODEL_ACTION_LABELS),
        "value": [],
        "connections": {
            "global_hidden1": [],
            "hidden1_hidden2": [],
            "hidden2_output": [],
            "hidden1_output": [],
            "hidden2_value": [],
        },
    }
    if not getattr(smart_agent, "loaded", False) or getattr(smart_agent, "model", None) is None:
        return empty_payload

    # Не сдвигаем lookahead_counter агента при визуализации графа
    saved_counter = int(getattr(smart_agent, "lookahead_counter", 0))
    try:
        x_in = np.asarray(smart_agent.build_state(game), dtype=np.float32).ravel()
    finally:
        smart_agent.lookahead_counter = saved_counter

    dense_layers = _extract_keras_dense_layers(smart_agent.model)
    if not dense_layers:
        empty_payload["global_signals"]["values"] = x_in.tolist()
        return empty_payload

    activations: list[np.ndarray] = [x_in]
    cur = x_in
    for w, b, act_name in dense_layers:
        cur = _apply_numpy_activation(cur @ w + b, act_name).astype(np.float32, copy=False)
        activations.append(cur)

    output_vals = activations[-1]
    hidden_count = max(0, len(dense_layers) - 1)
    h1_vals = activations[1] if hidden_count >= 1 else np.empty(0, dtype=np.float32)
    h2_vals = activations[2] if hidden_count >= 2 else np.empty(0, dtype=np.float32)

    conns_in_h1: list[dict[str, Any]] = []
    conns_h1_h2: list[dict[str, Any]] = []
    conns_h2_out: list[dict[str, Any]] = []
    conns_h1_out: list[dict[str, Any]] = []

    if hidden_count >= 1:
        w0 = dense_layers[0][0].T  # (H1, IN)
        conns_in_h1 = build_connection_payload(x_in, h1_vals, w0, len(x_in), min(16, len(h1_vals)), 56)
    if hidden_count == 1:
        w_out = dense_layers[1][0].T  # (OUT, H1)
        conns_h1_out = build_connection_payload(h1_vals, output_vals, w_out, min(16, len(h1_vals)), len(output_vals), 36)
    elif hidden_count >= 2:
        w1 = dense_layers[1][0].T  # (H2, H1)
        conns_h1_h2 = build_connection_payload(h1_vals, h2_vals, w1, min(14, len(h1_vals)), min(10, len(h2_vals)), 90)
        w_out = dense_layers[-1][0].T  # (OUT, H2)
        conns_h2_out = build_connection_payload(h2_vals, output_vals, w_out, min(10, len(h2_vals)), len(output_vals), 30)

    return {
        "global_signals": {"labels": labels[: len(x_in)], "values": x_in.tolist()},
        "ego_map": None,
        "hidden1": h1_vals.tolist(),
        "hidden2": h2_vals.tolist(),
        "output": output_vals.tolist(),
        "value": [],
        "connections": {
            "global_hidden1": conns_in_h1,
            "hidden1_hidden2": conns_h1_h2,
            "hidden2_output": conns_h2_out,
            "hidden1_output": conns_h1_out,
            "hidden2_value": [],
        },
    }
