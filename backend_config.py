from __future__ import annotations

# ==============================================================================
# 💡 ИНСТРУКЦИЯ ПО ДОБАВЛЕНИЮ НОВЫХ ДАТЧИКОВ (FEATURES) В НЕЙРОСЕТЬ:
# Если вы добавляете новый датчик, вам необходимо обновить 3 места в коде:
# 1. `backend_config.py`: Добавить имя датчика в список `GLOBAL_SIGNAL_LABELS`
#    и его короткую иконку/название в словарь `SIGNAL_LABELS`.
# 2. `snake_env.py`: Рассчитать датчик в методе `get_extra_signals()`
#    и добавить его в список `signals` на ту же позицию.
# 3. `snake_lab_app.js`: Зарегистрировать датчик в массиве `signalGroups`
#    в нужной вам группе для отрисовки на визуальном графе сети.
# ==============================================================================

STARTUP_BOARD_SIZE = 10
BOARD_SIZES = (10, 15, 20, 25, 30, 35)
AGENT_KINDS = ("dqn", "ppo")
MODEL_ACTION_LABELS = ("Вперед", "Влево", "Вправо")

# Все относительные группы используют единый порядок действий:
# forward, left, right. Behind-сигналы идут после этих направлений.
GLOBAL_SIGNAL_LABELS = (
    "food_ahead",
    "food_left",
    "food_right",
    "food_behind",
    "apple_step_forward",
    "apple_step_left",
    "apple_step_right",
    "food_reachable",
    "danger_forward",
    "danger_left",
    "danger_right",
    "tail_ahead",
    "tail_left",
    "tail_right",
    "tail_behind",
    "tail_blocked_forward",
    "tail_blocked_left",
    "tail_blocked_right",
    "tail_close_forward",
    "tail_close_left",
    "tail_close_right",
    "partition_forward",
    "partition_left",
    "partition_right",
    "endgame",
    "pocket_split_forward",
    "pocket_split_left",
    "pocket_split_right",
    "hunger_high",
    "hunger_critical",
    "board_split",
    "pocket_merge_forward",
    "pocket_merge_left",
    "pocket_merge_right",
)
DIRECTIONS = (
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
)
# Ограничение длины "Истории обучения" (для UI и snake_model_stats.json)
HISTORY_LIMIT = 100
DECISION_STATS_WINDOW = 100
AVERAGE_SCORE_WINDOW_RATIO = 0.25
SAVE_THROTTLE_SECONDS = 60.0
APPLE_REWARD = 4.0
DEATH_PENALTY = 35.0
TAIL_LOSS_PENALTY = 12.0
TAIL_CLOSE_PENALTY = 1.2
PARTITION_PENALTY_LARGE = 0.5
PARTITION_PENALTY_SMALL = 0.15
ENDGAME_SPLIT_PENALTY = 0.45
ENDGAME_MERGE_BONUS = 0.25
PPO_VICTORY_EXTRA_BONUS = 20.0
PPO_CRITICAL_HUNGER_PENALTY = 0.05
PPO_FOOD_STEP_CLOSER_BONUS = 0.03
PPO_FOOD_STEP_AWAY_PENALTY = 0.04

CPU_BATCH_SIZE = 64
HIDDEN_LAYER_1 = 64
HIDDEN_LAYER_2 = 32
PPO_MAP_SIZE = 19
PPO_MAP_CHANNELS = 6
PPO_CONV1_CHANNELS = 20
PPO_CONV2_CHANNELS = 32
PPO_MAP_FEAT_SIZE = 64
PPO_GRU_DIM = 96
PPO_CNN_STRIDE1 = 2
PPO_CNN_RESBLOCKS = 1
PPO_HIDDEN_LAYER_1 = 96
PPO_HIDDEN_LAYER_2 = 48
# Потенциальные замены/расширения PPO для изолированных 1-by-1 A/B-экспериментов.
# Базовый GLOBAL_SIGNAL_LABELS (34) для DQN не меняется.
PPO_CANDIDATE_SIGNAL_LABELS = (
    "tail_comp_ratio_forward",
    "tail_comp_ratio_left",
    "tail_comp_ratio_right",
    "largest_comp_ratio_forward",
    "largest_comp_ratio_left",
    "largest_comp_ratio_right",
    "tail_food_same_comp_forward",
    "tail_food_same_comp_left",
    "tail_food_same_comp_right",
    "tail_close_score_forward",
    "tail_close_score_left",
    "tail_close_score_right",
    "food_fwd_proj",
    "food_right_proj",
    "tail_fwd_proj",
    "tail_right_proj",
    "food_bfs_near",
    "tail_bfs_near",
    "hunger_slack",
    "hunger_slack_endgame",
    "hunger_slack_urgent",
    "hunger_ramp",
    "tail_parity_imbal_forward",
    "tail_parity_imbal_left",
    "tail_parity_imbal_right",
    "board_odd",
    "food_same_parity",
    "tail_same_parity",
)
PPO_EXTRA_SIGNAL_LABELS = (
    "area_ratio_forward",
    "area_ratio_left",
    "area_ratio_right",
    "fill_ratio",
    "food_dist_norm",
    "tail_dist_norm",
    "hunger_ratio",
    "prev_act_forward",
    "prev_act_left",
    "prev_act_right",
    "food_bfs_dist_norm",
    "tail_bfs_dist_norm",
)
PPO_LEGACY_SIGNAL_LABELS = GLOBAL_SIGNAL_LABELS + PPO_EXTRA_SIGNAL_LABELS
ALL_PPO_FEATURE_LABELS = PPO_LEGACY_SIGNAL_LABELS + PPO_CANDIDATE_SIGNAL_LABELS
PPO_FEATURE_ID_BY_NAME: dict[str, int] = {
    name: idx for idx, name in enumerate(ALL_PPO_FEATURE_LABELS)
}


def build_ppo_signal_labels(
    base_labels: tuple[str, ...] | list[str] | None = None,
    *,
    replace: dict[str, str | tuple[str, ...] | list[str]] | None = None,
    remove: tuple[str, ...] | list[str] | set[str] | None = None,
    add: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    """Собирает независимый кортеж PPO-сигналов из зарегистрированного пула признаков."""
    default_base = globals().get("PPO_SIGNAL_LABELS", PPO_LEGACY_SIGNAL_LABELS)
    source = tuple(default_base if base_labels is None else base_labels)
    remove_set = set(remove or ())
    out: list[str] = []
    seen: set[str] = set()

    for label in source:
        if replace and label in replace:
            repl = replace[label]
            items = (repl,) if isinstance(repl, str) else tuple(repl)
            for item in items:
                if item not in PPO_FEATURE_ID_BY_NAME:
                    raise ValueError(f"Unknown PPO feature: {item!r}")
                if item not in seen:
                    out.append(item)
                    seen.add(item)
            continue
        if label in remove_set:
            continue
        if label not in PPO_FEATURE_ID_BY_NAME:
            raise ValueError(f"Unknown PPO feature: {label!r}")
        if label not in seen:
            out.append(label)
            seen.add(label)

    for item in (add or ()):
        if item not in PPO_FEATURE_ID_BY_NAME:
            raise ValueError(f"Unknown PPO feature: {item!r}")
        if item not in seen:
            out.append(item)
            seen.add(item)

    if not out:
        raise ValueError("PPO signal set must contain at least one feature")
    return tuple(out)


# Боевая схема PPO (A1b_comp_full, 48 сигналов):
# замена 7 бинарных флагов дробления/слияния на 9 непрерывных компонентных инвариантов.
PPO_SIGNAL_LABELS = build_ppo_signal_labels(
    base_labels=PPO_LEGACY_SIGNAL_LABELS,
    replace={
        "pocket_split_forward": (
            "tail_comp_ratio_forward",
            "tail_food_same_comp_forward",
            "largest_comp_ratio_forward",
        ),
        "pocket_split_left": (
            "tail_comp_ratio_left",
            "tail_food_same_comp_left",
            "largest_comp_ratio_left",
        ),
        "pocket_split_right": (
            "tail_comp_ratio_right",
            "tail_food_same_comp_right",
            "largest_comp_ratio_right",
        ),
        "board_split": (),
        "pocket_merge_forward": (),
        "pocket_merge_left": (),
        "pocket_merge_right": (),
    },
)


def ppo_feature_indices(signal_labels: tuple[str, ...] | list[str] | None = None) -> tuple[int, ...]:
    """Возвращает ID признаков в ALL_PPO_FEATURE_LABELS для Numba-сборщика."""
    labels = PPO_SIGNAL_LABELS if signal_labels is None else tuple(signal_labels)
    unknown = [name for name in labels if name not in PPO_FEATURE_ID_BY_NAME]
    if unknown:
        raise ValueError(f"Unknown PPO feature labels: {unknown}")
    return tuple(PPO_FEATURE_ID_BY_NAME[name] for name in labels)


def ppo_signal_schema_digest(signal_labels: tuple[str, ...] | list[str] | None = None) -> str:
    """Короткий детерминированный хеш состава и порядка PPO-сигналов."""
    import hashlib

    labels = PPO_SIGNAL_LABELS if signal_labels is None else tuple(signal_labels)
    joined = "|".join(labels).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=4).hexdigest()


STEP_REASON_ORDER = (
    "step",
    "turn",
    "apple",
    "victory",
    "looping",
    "partition",
    "blocked",
    "safe",
)
DEATH_REASON_ORDER = (
    "victory",
    "wall_collision",
    "body_collision",
    "starvation",
)
PERF_LOG_MAX_BYTES = 512_000
SLOW_API_MS = 35.0
SLOW_STEP_MS = 35.0
SLOW_NETWORK_MS = 35.0
NETWORK_INPUT_ADAPTER_MODE = "strict"  # strict | trim | pad
NETWORK_INPUT_WARN_ON_ADAPT = True
NETWORK_INPUT_PAD_VALUE = 0.0

PENALTY_CATALOG = {
    "death": {"label": "Смерть", "short_label": "Смерть", "value": -DEATH_PENALTY},
    "looping": {"label": "Цикл", "short_label": "Цикл", "value": "до -0.35"},
    "tail_loss": {"label": "Потеря хвоста", "short_label": "Хвост", "value": -TAIL_LOSS_PENALTY},
    "tail_close": {"label": "Близко к хвосту", "short_label": "Близко", "value": f"до -{2 * TAIL_CLOSE_PENALTY:.2g}"},
    "partition": {"label": "Разрыв поля", "short_label": "Разрыв", "value": f"до -{PARTITION_PENALTY_LARGE:.2g}"},
    "pocket_split": {"label": "Разрыв карманов", "short_label": "Карман", "value": -ENDGAME_SPLIT_PENALTY},
}

REWARD_CATALOG = {
    "apple": {"label": "Яблоко", "short_label": "Яблоко", "value": APPLE_REWARD},
    "victory": {"label": "Победа", "short_label": "Победа", "value": 10.0},
}

REASON_LABELS = {
    "new_game": "Новая игра",
    "step": "Шаг",
    "turn": "Поворот",
    "apple": "Яблоко",
    "victory": "Победа",
    "looping": "Ходит по кругу",
    "partition": "Разрыв поля",
    "blocked": "ход заблокирован",
    "safe": "безопасно",
    "none": "нет",
    "wall_collision": "Смерть: стена",
    "body_collision": "Смерть: тело",
    "starvation": "Смерть: голод",
    "death": "Смерть",
    "tail_loss": "Потеря хвоста",
    "tail_close": "Близко к хвосту",
    "pocket_split": "Разрыв карманов",
}

SIGNAL_LABELS = {
    "food_ahead": "🍎 ↑",
    "food_left": "🍎 ←",
    "food_right": "🍎 →",
    "food_behind": "🍎 ↓",
    "apple_step_forward": "🎯 ↑",
    "apple_step_left": "🎯 ←",
    "apple_step_right": "🎯 →",
    "food_reachable": "🍎\u2009🟢",
    "danger_forward": "💀 ↑",
    "danger_left": "💀 ←",
    "danger_right": "💀 →",
    "tail_ahead": "🐍 ↑",
    "tail_left": "🐍 ←",
    "tail_right": "🐍 →",
    "tail_behind": "🐍 ↓",
    "tail_blocked_forward": "⛔ ↑",
    "tail_blocked_left": "⛔ ←",
    "tail_blocked_right": "⛔ →",
    "tail_close_forward": "🐍\u2009🤏 ↑",
    "tail_close_left": "🐍\u2009🤏 ←",
    "tail_close_right": "🐍\u2009🤏 →",
    "partition_forward": "🧩 ↑",
    "partition_left": "🧩 ←",
    "partition_right": "🧩 →",
    "endgame": "🏁",
    "pocket_split_forward": "🕳️ ↑",
    "pocket_split_left": "🕳️ ←",
    "pocket_split_right": "🕳️ →",
    "hunger_high": "⏳",
    "hunger_critical": "🔥",
    "board_split": "🧩 !",
    "pocket_merge_forward": "🔗 ↑",
    "pocket_merge_left": "🔗 ←",
    "pocket_merge_right": "🔗 →",
    "area_ratio_forward": "📐 ↑",
    "area_ratio_left": "📐 ←",
    "area_ratio_right": "📐 →",
    "fill_ratio": "📊",
    "food_dist_norm": "🍎\u2009📏",
    "tail_dist_norm": "🐍\u2009📏",
    "hunger_ratio": "⏳ %",
    "prev_act_forward": "↩ ↑",
    "prev_act_left": "↩ ←",
    "prev_act_right": "↩ →",
    "food_bfs_dist_norm": "🍎\u2009🧭",
    "tail_bfs_dist_norm": "🐍\u2009🧭",
    "tail_comp_ratio_forward": "🐍📐 ↑",
    "tail_comp_ratio_left": "🐍📐 ←",
    "tail_comp_ratio_right": "🐍📐 →",
    "largest_comp_ratio_forward": "◻️📐 ↑",
    "largest_comp_ratio_left": "◻️📐 ←",
    "largest_comp_ratio_right": "◻️📐 →",
    "tail_food_same_comp_forward": "🍎🐍 ↑",
    "tail_food_same_comp_left": "🍎🐍 ←",
    "tail_food_same_comp_right": "🍎🐍 →",
    "tail_close_score_forward": "🤏% ↑",
    "tail_close_score_left": "🤏% ←",
    "tail_close_score_right": "🤏% →",
    "food_fwd_proj": "🍎 ∠↑",
    "food_right_proj": "🍎 ∠→",
    "tail_fwd_proj": "🐍 ∠↑",
    "tail_right_proj": "🐍 ∠→",
    "food_bfs_near": "🍎⚡",
    "tail_bfs_near": "🐍⚡",
    "hunger_slack": "⏳🧭",
    "hunger_slack_endgame": "⏳🏁",
    "hunger_slack_urgent": "⏳⚡",
    "hunger_ramp": "⏳📈",
    "tail_parity_imbal_forward": "♟️ ↑",
    "tail_parity_imbal_left": "♟️ ←",
    "tail_parity_imbal_right": "♟️ →",
    "board_odd": "▦ 2k+1",
    "food_same_parity": "🍎♟️",
    "tail_same_parity": "🐍♟️",
}

TERMINAL_REASONS = (
    "wall_collision",
    "body_collision",
    "victory",
    "starvation",
)

def hunger_budget_for(score: int, board_size: int) -> float:
    board_cells = max(1, board_size * board_size)
    snake_length = min(float(score + 3), float(board_cells))
    base_budget = board_size * 4.0 + snake_length * 2.0
    
    fill_ratio = snake_length / board_cells
    if fill_ratio > 0.8:
        # Мягкий нелинейный коэффициент: растет до х2.0 при заполнении 100%
        scale_factor = 1.0 + (fill_ratio - 0.8) * 5.0
        return float(round(base_budget * scale_factor))
    return base_budget


# Динамические индексы признаков для исключения магических чисел в коде
try:
    APPLE_STEP_START_IDX = GLOBAL_SIGNAL_LABELS.index("apple_step_forward")
    FOOD_REACHABLE_IDX = GLOBAL_SIGNAL_LABELS.index("food_reachable")
    DANGER_START_IDX = GLOBAL_SIGNAL_LABELS.index("danger_forward")
    TAIL_BLOCKED_START_IDX = GLOBAL_SIGNAL_LABELS.index("tail_blocked_forward")
    TAIL_CLOSE_START_IDX = GLOBAL_SIGNAL_LABELS.index("tail_close_forward")
    PARTITION_START_IDX = GLOBAL_SIGNAL_LABELS.index("partition_forward")
    ENDGAME_IDX = GLOBAL_SIGNAL_LABELS.index("endgame")
    POCKET_SPLIT_START_IDX = GLOBAL_SIGNAL_LABELS.index("pocket_split_forward")
    HUNGER_HIGH_IDX = GLOBAL_SIGNAL_LABELS.index("hunger_high")
    HUNGER_CRITICAL_IDX = GLOBAL_SIGNAL_LABELS.index("hunger_critical")
    BOARD_SPLIT_IDX = GLOBAL_SIGNAL_LABELS.index("board_split")
    POCKET_MERGE_START_IDX = GLOBAL_SIGNAL_LABELS.index("pocket_merge_forward")
except ValueError:
    APPLE_STEP_START_IDX = 4
    FOOD_REACHABLE_IDX = 7
    DANGER_START_IDX = 8
    TAIL_BLOCKED_START_IDX = 15
    TAIL_CLOSE_START_IDX = 18
    PARTITION_START_IDX = 21
    ENDGAME_IDX = 24
    POCKET_SPLIT_START_IDX = 25
    HUNGER_HIGH_IDX = 28
    HUNGER_CRITICAL_IDX = 29
    BOARD_SPLIT_IDX = 30
    POCKET_MERGE_START_IDX = 31


SPEED_PRESET_MIN = 1
SPEED_PRESET_MAX = 5
DEFAULT_SPEED_PRESET = 2
SPEED_PRESET_VERSION = 2

SPEED_PRESETS: tuple[dict[str, object], ...] = (
    {
        "id": 1,
        "key": "inspect",
        "label": "Разбор",
        "ai_fps": 1.5,
        "train_visual_fps": 1.5,
        "ppo_batch_hz": 5.0,
        "dqn_burst": 1,
        "network_ai_ms": 0,
        "network_train_ms": 0,
        "detail_ai_ms": 0,
        "detail_train_ms": 0,
        "chart_ms": 500,
    },
    {
        "id": 2,
        "key": "watch",
        "label": "Наблюдение",
        "ai_fps": 8.0,
        "train_visual_fps": 8.0,
        "ppo_batch_hz": 25.0,
        "dqn_burst": 4,
        "network_ai_ms": 250,
        "network_train_ms": 500,
        "detail_ai_ms": 200,
        "detail_train_ms": 800,
        "chart_ms": 900,
    },
    {
        "id": 3,
        "key": "fast",
        "label": "Быстро",
        "ai_fps": 20.0,
        "train_visual_fps": 20.0,
        "ppo_batch_hz": 55.0,
        "dqn_burst": 8,
        "network_ai_ms": 500,
        "network_train_ms": 1000,
        "detail_ai_ms": 400,
        "detail_train_ms": 1200,
        "chart_ms": 1200,
    },
    {
        "id": 4,
        "key": "max",
        "label": "Макс",
        "ai_fps": 45.0,
        "train_visual_fps": 36.0,
        "ppo_batch_hz": None,
        "dqn_burst": 16,
        "network_ai_ms": 1000,
        "network_train_ms": 2000,
        "detail_ai_ms": 600,
        "detail_train_ms": 1500,
        "chart_ms": 1500,
    },
    {
        "id": 5,
        "key": "turbo",
        "label": "Турбо",
        "ai_fps": 64.0,
        "train_visual_fps": 60.0,
        "ppo_batch_hz": None,
        "dqn_burst": 32,
        "network_ai_ms": 2000,
        "network_train_ms": 5000,
        "detail_ai_ms": 1000,
        "detail_train_ms": 2500,
        "chart_ms": 2500,
    },
)


def coerce_speed_preset(value: object, *, legacy: bool = False) -> int:
    """Нормализует номер режима скорости (1..5), при необходимости конвертируя старую шкалу 1..64."""
    import math

    if isinstance(value, bool):
        return DEFAULT_SPEED_PRESET
    try:
        raw = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_SPEED_PRESET
    if not math.isfinite(raw):
        return DEFAULT_SPEED_PRESET
    num = int(round(raw))
    if legacy or num > SPEED_PRESET_MAX:
        if num <= 3:
            return 1
        if num <= 12:
            return 2
        if num <= 28:
            return 3
        if num <= 48:
            return 4
        return 5
    return max(SPEED_PRESET_MIN, min(SPEED_PRESET_MAX, num))


def get_speed_preset(level: object) -> dict[str, object]:
    """Возвращает словарь настроек для выбранного режима скорости 1..5."""
    return SPEED_PRESETS[coerce_speed_preset(level) - 1]
