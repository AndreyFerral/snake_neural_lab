from __future__ import annotations

import os
import warnings
warnings.filterwarnings("ignore", message=".*A NumPy version.*SciPy.*", category=UserWarning)
# Настройки окружения и потоков CPU (баланс скорости PPO-батчей и отзывчивости UI/SSE)
_CPU_TORCH_THREADS = max(1, min(8, (os.cpu_count() or 4) * 2 // 3))
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['OMP_NUM_THREADS'] = str(_CPU_TORCH_THREADS)
os.environ['OPENBLAS_NUM_THREADS'] = str(_CPU_TORCH_THREADS)
os.environ['MKL_NUM_THREADS'] = str(_CPU_TORCH_THREADS)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(_CPU_TORCH_THREADS)
os.environ['NUMEXPR_NUM_THREADS'] = str(_CPU_TORCH_THREADS)

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import ctypes
import gc
import json
import math
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Deque, Iterator
import numpy as np
import torch
torch.set_num_threads(_CPU_TORCH_THREADS)
torch.set_num_interop_threads(1)

try:
    import orjson
    def _encode_frame_json(payload: dict[str, Any]) -> bytes:
        return orjson.dumps(payload)
except ImportError:
    def _encode_frame_json(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _win_timer_begin() -> bool:
    if os.name != "nt":
        return False
    try:
        return ctypes.windll.winmm.timeBeginPeriod(1) == 0
    except Exception:
        return False


def _win_timer_end(enabled: bool) -> None:
    if not enabled or os.name != "nt":
        return
    try:
        ctypes.windll.winmm.timeEndPeriod(1)
    except Exception:
        pass

# Импорты только тех констант, которые реально используются
from .config import (
    AGENT_KINDS,
    BOARD_SIZES,
    DANGER_START_IDX,
    DEATH_REASON_ORDER,
    DECISION_STATS_WINDOW,
    DEFAULT_SPEED_PRESET,
    DIRECTIONS,
    ENDGAME_IDX,
    ENDGAME_MERGE_BONUS,
    ENDGAME_SPLIT_PENALTY,
    FOOD_REACHABLE_IDX,
    GLOBAL_SIGNAL_LABELS,
    HIDDEN_LAYER_1,
    HIDDEN_LAYER_2,
    HISTORY_LIMIT,
    HUNGER_CRITICAL_IDX,
    MODEL_ACTION_LABELS,
    NETWORK_INPUT_ADAPTER_MODE,
    PARTITION_START_IDX,
    POCKET_MERGE_START_IDX,
    POCKET_SPLIT_START_IDX,
    PPO_CNN_RESBLOCKS,
    PPO_CNN_STRIDE1,
    PPO_CONV1_CHANNELS,
    PPO_CONV2_CHANNELS,
    PPO_EXTRA_SIGNAL_LABELS,
    PPO_GRU_DIM,
    PPO_HIDDEN_LAYER_1,
    PPO_HIDDEN_LAYER_2,
    PPO_MAP_CHANNELS,
    PPO_MAP_FEAT_SIZE,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
    SAVE_THROTTLE_SECONDS,
    SLOW_API_MS,
    SLOW_NETWORK_MS,
    SLOW_STEP_MS,
    SPEED_PRESET_VERSION,
    STARTUP_BOARD_SIZE,
    REASON_LABELS,
    SIGNAL_LABELS,
    TAIL_BLOCKED_START_IDX,
    TERMINAL_REASONS,
    coerce_speed_preset,
    get_speed_preset,
    hunger_budget_for,
    ppo_signal_schema_digest,
)

from .dqn import (
    DQNAgent,
    apply_step_risk_shaping,
    compute_dqn_priority_scale,
    evaluate_pre_step_risks,
    filter_dqn_random_action,
)
from .ppo import (
    PPOAgent,
    PPO_POLISH_DURATION_UPDATES,
    ParallelPPORunner,
    build_multiboard_layout,
    compute_ppo_v2_shaped_reward,
    detect_endgame_split_apple_fork,
    format_multiboard_summary,
)
from .storage import (
    checkpoint_filename_for_slug,
    checkpoint_path_for_agent as _checkpoint_path_for_agent,
    clear_aux_stats_store as _clear_aux_stats_store,
    default_checkpoint_name,
    is_valid_checkpoint_filename,
    list_weight_files,
    load_aux_stats_store as _load_aux_stats_store,
    log_perf as _log_perf,
    model_stats_key,
    prune_model_stats_store,
    reset_session_perf_log as _reset_session_perf_log,
    save_aux_stats_store as _save_aux_stats_store,
    weight_display_label,
    write_json_atomic,
)
from .env import SnakeEnv, relative_to_absolute
from .smart import SmartH5Agent, latest_smart_model_path, smart_model_candidates
from .telemetry import (
    DEATH_TO_SYMBOL,
    SMART_SIGNAL_LABELS,
    SMART_SIGNAL_SHORT_LABELS,
    SYMBOL_TO_DEATH,
    AgentSlot,
    EpisodeStats,
    average_score_window,
    build_connection_payload,
    build_reward_rules_payload,
    build_smart_network_payload,
    compact_death_snapshot,
    export_decision_stats,
    make_decision_stat_bucket,
    make_decision_stats,
    record_decision_stat,
)


def safe_hunger_budget_for(score: int, board_size: int) -> float:
    return float(hunger_budget_for(score, board_size))

# =========================================================================
# ЖЁСТКАЯ ФИКСАЦИЯ: ТОЛЬКО СИГНАЛЫ + АВТОПОДПИСЬ АРХИТЕКТУРЫ
# =========================================================================
GLOBAL_SIGNAL_COUNT = len(GLOBAL_SIGNAL_LABELS)
PPO_SIGNAL_COUNT = len(PPO_SIGNAL_LABELS)
PPO_SIGNAL_SCHEMA_SUFFIX = (
    ""
    if tuple(PPO_SIGNAL_LABELS) == (GLOBAL_SIGNAL_LABELS + PPO_EXTRA_SIGNAL_LABELS)
    else f"_{ppo_signal_schema_digest(PPO_SIGNAL_LABELS)}"
)
ALL_SIGNAL_SHORT_LABELS: dict[str, str] = {**SIGNAL_LABELS, **SMART_SIGNAL_SHORT_LABELS}
# Подпись меняется автоматически при изменении числа/состава сигналов или размеров слоёв
ARCH_SIGNATURE = f"sig_{GLOBAL_SIGNAL_COUNT}_{HIDDEN_LAYER_1}_{HIDDEN_LAYER_2}"
PPO_ARCH_SIGNATURE = (
    f"ppo_v2_mingru{PPO_GRU_DIM}_s{PPO_CNN_STRIDE1}_rb{PPO_CNN_RESBLOCKS}_"
    f"c{PPO_CONV1_CHANNELS}_{PPO_CONV2_CHANNELS}_f{PPO_MAP_FEAT_SIZE}_"
    f"map{PPO_MAP_CHANNELS}x{PPO_MAP_SIZE}_sig{PPO_SIGNAL_COUNT}{PPO_SIGNAL_SCHEMA_SUFFIX}"
)


def is_checkpoint_payload_compatible(payload: Any, agent_kind: str) -> bool:
    """Проверяет совместимость чекпоинта по arch_signature и набору PPO-сигналов."""
    if not isinstance(payload, dict):
        return False
    if payload.get("arch_signature") != arch_signature_for_agent(agent_kind):
        return False
    if agent_kind == "ppo" and isinstance(payload.get("signal_labels"), (list, tuple)):
        if tuple(str(name) for name in payload["signal_labels"]) != tuple(PPO_SIGNAL_LABELS):
            return False
    return True


def arch_signature_for_agent(agent_kind: str) -> str:
    return PPO_ARCH_SIGNATURE if agent_kind == "ppo" else ARCH_SIGNATURE
# =========================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_ROOT = PROJECT_ROOT / "frontend"
RUNTIME_DIR = PROJECT_ROOT / ".runtime"
AUX_STATS_PATH = RUNTIME_DIR / "snake_model_stats.json"
ACTIVE_CONTEXT_PATH = RUNTIME_DIR / "active_context.json"
PID_PATH = RUNTIME_DIR / ".web_backend.pid"
PERF_LOG_PATH = RUNTIME_DIR / "backend_perf.log"


def reset_session_perf_log() -> None:
    _reset_session_perf_log(RUNTIME_DIR, PERF_LOG_PATH)


def log_perf(event: str, elapsed_ms: float, **fields: Any) -> None:
    _log_perf(RUNTIME_DIR, PERF_LOG_PATH, event, elapsed_ms, **fields)


def list_available_devices() -> list[dict[str, str]]:
    return [{"id": "cpu", "label": "CPU"}]


def checkpoint_path_for_agent(agent_kind: str) -> Path:
    return _checkpoint_path_for_agent(RUNTIME_DIR, agent_kind)


def load_aux_stats_store() -> dict[str, Any]:
    return _load_aux_stats_store(AUX_STATS_PATH)


def save_aux_stats_store(store: dict[str, Any]) -> None:
    _save_aux_stats_store(store, AUX_STATS_PATH)


def clear_aux_stats_store() -> None:
    _clear_aux_stats_store(AUX_STATS_PATH)


def resolve_device(mode: str) -> tuple[torch.device, str, str]:
    return torch.device("cpu"), "CPU", "CPU"


def _freeze_gc_permanent_objects() -> None:
    """Переводит постоянные объекты (модули Torch/Numba/TF, предзагруженные веса) вне Gen-2 GC."""
    try:
        gc.collect()
        gc.freeze()
    except Exception:
        pass


class LazySmartH5Agent:
    """Ленивая обёртка над SmartH5Agent: не импортирует TensorFlow до реального выбора Zmey-smart."""

    def __init__(self, runtime_dir: Path, static_root: Path, model_path: Path | None = None) -> None:
        self.runtime_dir = runtime_dir
        self.static_root = static_root
        self._model_path: Path | None = model_path or latest_smart_model_path(runtime_dir)
        self._impl: SmartH5Agent | None = None

    @property
    def model_path(self) -> Path | None:
        return self._impl.model_path if self._impl is not None else self._model_path

    @model_path.setter
    def model_path(self, value: Path | None) -> None:
        self._model_path = value
        if self._impl is not None:
            self._impl.model_path = value

    @property
    def loaded(self) -> bool:
        return bool(self._impl is not None and self._impl.loaded)

    @property
    def error(self) -> str | None:
        if self._impl is not None:
            return self._impl.error
        if self._model_path is None:
            return "Файл .h5 не найден в .runtime"
        return None

    @property
    def label(self) -> str:
        if self._impl is not None:
            return self._impl.label
        if self._model_path is not None:
            return f"Zmey-smart: {self._model_path.name}"
        return "Zmey-smart .h5"

    @property
    def model(self) -> Any | None:
        return self._impl.model if self._impl is not None else None

    @property
    def lookahead_counter(self) -> int:
        return int(self._impl.lookahead_counter) if self._impl is not None else 0

    @lookahead_counter.setter
    def lookahead_counter(self, value: int) -> None:
        if self._impl is not None:
            self._impl.lookahead_counter = int(value)

    def select_path_deferred(self, model_path: Path | None) -> None:
        """Запоминает путь к .h5 без немедленного импорта TensorFlow."""
        self._model_path = model_path
        if self._impl is not None and model_path is not None:
            self._impl.set_model_path(model_path)

    def ensure_loaded(self) -> bool:
        if self._impl is None:
            if self._model_path is None:
                self._model_path = latest_smart_model_path(self.runtime_dir)
            if self._model_path is None:
                return False
            self._impl = SmartH5Agent(self.runtime_dir, self.static_root, model_path=self._model_path)
            _freeze_gc_permanent_objects()
            return bool(self._impl.loaded)
        if not self._impl.loaded and self._model_path is not None:
            self._impl.set_model_path(self._model_path)
            _freeze_gc_permanent_objects()
        return bool(self._impl.loaded)

    def set_model_path(self, model_path: Path) -> None:
        self._model_path = model_path
        if self._impl is None:
            self._impl = SmartH5Agent(self.runtime_dir, self.static_root, model_path=model_path)
            _freeze_gc_permanent_objects()
        else:
            self._impl.set_model_path(model_path)

    def select_action(self, game: SnakeEnv) -> tuple[int, np.ndarray, bool, int]:
        self.ensure_loaded()
        if self._impl is None:
            return 0, np.zeros(len(MODEL_ACTION_LABELS), dtype=np.float32), False, 0
        return self._impl.select_action(game)

    def build_state(self, game: SnakeEnv) -> np.ndarray:
        self.ensure_loaded()
        if self._impl is None:
            return np.zeros(40, dtype=np.float32)
        return self._impl.build_state(game)


class SnakeWebBackend:
    def __init__(self, force_cpu: bool = False) -> None:
        preferred_mode = "cpu"
        self.device_mode = preferred_mode
        self.device, self.device_kind, self.device_details = resolve_device(preferred_mode)
        self.device_label = self.device_kind
        self.network_source = "Python backend"
        self.available_devices = list_available_devices()
        
        self.lock = threading.RLock()
        self.agent_lock = threading.RLock()
        self.agent_slot_lock = threading.RLock()
        self._preload_threads: list[threading.Thread] = []
        self.ppo_worker_lock = threading.Lock()
        self._smart_load_lock = threading.Lock()
        self._ppo_paused = False
        self._ppo_pause_requests = 0
        self._ppo_pause_meta_lock = threading.Lock()
        self._ppo_wake_event = threading.Event()
        self._frame_cond = threading.Condition()
        self._frame_seq = 0
        self._frame_json_bytes: bytes = b"{}"
        self._save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snake-save")
        self._save_in_flight = False
        self._save_future: Any = None
        self._storage_io_lock = threading.RLock()
        self._last_saved_active_context: tuple[str, dict[str, object]] | None = None
        self._win_timer_enabled = _win_timer_begin()
        self.agent_slots: dict[str, AgentSlot] = {}
        self.active_weight_files: dict[str, str] = {kind: default_checkpoint_name(kind) for kind in AGENT_KINDS}
        self._weights_list_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self.stop_event = threading.Event()
        
        self._pending_save = False
        self._next_save_at = 0.0
        self._frame_cache: dict[str, Any] | None = None
        self._last_frame_payload: dict[str, Any] | None = None
        self._snapshot_cache: dict[tuple[bool, bool, bool], dict[str, Any]] = {}
        self._network_payload_cache: dict[str, Any] | None = None
        self.frame_id = 0
        self._smart_models_cache: list[dict[str, Any]] = []
        self._smart_models_cache_at = 0.0
        self._smart_models_cache_key: tuple[tuple[str, int, int], ...] = ()
        self.boot_id = f"{os.getpid()}-{time.time_ns()}"
        self.restart_pending = False
        self._saved_for_shutdown = False

        self.game = SnakeEnv(board_size=STARTUP_BOARD_SIZE)
        self.agent_kind = "dqn"
        self.agent: DQNAgent | PPOAgent = DQNAgent(device=self.device)
        self.training_runner: ParallelPPORunner | None = None
        self.smart_agent: Any = LazySmartH5Agent(RUNTIME_DIR, STATIC_ROOT)
        self.running = True
        self.training = False
        self.mode = "ai"
        self.speed = DEFAULT_SPEED_PRESET
        self.live_reward = 0.0
        self.episode_reward = 0.0
        self.fitness_ema = 0.0
        self.best_score = 0
        self.board_best_scores: dict[int, int] = {self.game.board_size: 0}
        self.board_histories: dict[int, list[EpisodeStats]] = {int(self.game.board_size): []}
        self.episode_counter = 0
        self.last_action = 0
        self.last_action_random = False
        self.last_greedy_action = 0
        self.last_reason = "new_game"
        self.last_outcome_reason = "new_game"
        self.last_death_snapshot: dict[str, Any] | None = None
        self.last_state = self._current_observation()
        self.last_q_values = np.zeros(len(MODEL_ACTION_LABELS), dtype=np.float32)
        self.history: list[EpisodeStats] = self.board_histories[int(self.game.board_size)]
        self.persistence_enabled = True
        self.decision_stats = make_decision_stats()
        self.recent_step_snapshots: Deque[dict[str, Any]] = deque(maxlen=18)
        self.training_display_index = 0
        self.ppo_multiboard = True
        self.last_eval_result: dict[str, Any] | None = None
        self.board_eval_results: dict[int, dict[str, Any]] = {}
        self._eval_running = False
        self._eval_progress: dict[str, Any] | None = None
        self._eval_generation = 0
        self._eval_cancel_event = threading.Event()

        self._sync_network_source()
        self._load_active_context()
        self._sync_torch_threads()
        self._load_state(force_cpu=force_cpu)
        self._store_active_agent_slot(loaded_checkpoint=True)
        
        startup_board_size = int(self.game.board_size)
        self._reset_training_runner(startup_board_size)
        self.game = SnakeEnv(board_size=startup_board_size)
        self._select_board_best_score(startup_board_size)
        self._select_board_history(startup_board_size)
        self._reset_environment_state()
        self.running = False
        self._update_frame_cache()

        # Не блокируем запуск HTTP-сервера предзагрузкой неактивного агента и прогревом AdamW
        self._preload_native_agent_slots(blocking=False)
        # Прогреваем Numba batch=1 инференс PPO до gc.freeze(), чтобы исключить компиляцию на первом кадре
        if isinstance(self.agent, PPOAgent):
            try:
                self.agent.select_showcase_action(self.last_state, ego_map=self.game.get_egocentric_map())
            except Exception:
                pass
        _freeze_gc_permanent_objects()
        self.thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self.ppo_thread = threading.Thread(target=self._ppo_training_loop, daemon=True)
        self.thread.start()
        self.ppo_thread.start()
        self._start_background_optimizer_warmup()

    def _start_background_optimizer_warmup(self) -> None:
        """Фоновый прогрев ленивого AdamW после старта HTTP, чтобы клик «Обучение» был мгновенным."""
        def _warmup() -> None:
            if self.stop_event.wait(timeout=0.35):
                return
            agent_ref = self.agent
            if agent_ref is None or self.stop_event.is_set():
                return
            try:
                with self.ppo_worker_lock, self.agent_lock:
                    if not self.stop_event.is_set() and self.agent is agent_ref:
                        _ = agent_ref.optimizer
            except Exception:
                return

        threading.Thread(target=_warmup, daemon=True, name="snake-opt-warmup").start()

    @contextmanager
    def _pause_ppo_worker(self) -> Iterator[None]:
        with self._ppo_pause_meta_lock:
            self._ppo_pause_requests += 1
            self._ppo_paused = True
        self.ppo_worker_lock.acquire()
        try:
            yield
        finally:
            self.ppo_worker_lock.release()
            with self._ppo_pause_meta_lock:
                self._ppo_pause_requests = max(0, self._ppo_pause_requests - 1)
                self._ppo_paused = self._ppo_pause_requests > 0
            if not self._ppo_paused and self.running and self.training and self.agent_kind == "ppo":
                self._ppo_wake_event.set()

    def shutdown(self, *, fast: bool = False) -> None:
        self.stop_event.set()
        self._cancel_greedy_eval(clear_result=False)
        self._ppo_paused = True
        self._ppo_wake_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self.ppo_thread.join(timeout=0.5 if fast else 2.0)
        self.thread.join(timeout=0.4 if fast else 2.0)
        for preload_thread in list(self._preload_threads):
            preload_thread.join(timeout=0.5 if fast else 2.0)
        self._save_executor.shutdown(wait=True)
        if not self._saved_for_shutdown:
            payloads = None
            acquired = self.lock.acquire(timeout=0.5 if fast else -1)
            if acquired:
                try:
                    self._pending_save = False
                    payloads = self._capture_save_payloads()
                finally:
                    self.lock.release()
            if payloads is not None:
                self._write_save_payloads(*payloads)
        _win_timer_end(self._win_timer_enabled)
        self._win_timer_enabled = False

    def _current_observation(self) -> np.ndarray:
        if self.agent_kind == "ppo":
            return self.game.get_ppo_signals()
        # Для DQN всегда возвращаем базовый вектор из 34 сигналов
        return self.game.get_observation_grid()

    def _checkpoint_path(self, agent_kind: str | None = None) -> Path:
        target_kind = agent_kind or self.agent_kind
        default_name = default_checkpoint_name(target_kind)
        filename = self.active_weight_files.get(target_kind) or default_name
        if not is_valid_checkpoint_filename(target_kind, filename):
            filename = default_name
        return RUNTIME_DIR / filename

    def _invalidate_weights_cache(self, agent_kind: str | None = None) -> None:
        if agent_kind is None:
            self._weights_list_cache.clear()
        else:
            self._weights_list_cache.pop(agent_kind, None)

    def _weights_header_payload(self) -> dict[str, Any]:
        target_kind = self.agent_kind
        active_name = self._checkpoint_path(target_kind).name
        return {
            "active": active_name,
            "label": weight_display_label(target_kind, active_name),
            "is_default": active_name == default_checkpoint_name(target_kind),
        }

    def _weights_payload(self) -> dict[str, Any]:
        target_kind = self.agent_kind
        active_name = self._checkpoint_path(target_kind).name
        now = time.perf_counter()
        cached = self._weights_list_cache.get(target_kind)
        files: list[dict[str, Any]] | None = None
        if cached is not None and (now - cached[0]) < 3.0:
            if any(item.get("name") == active_name for item in cached[1]):
                files = cached[1]
        if files is None:
            with self._storage_io_lock:
                stats_store = load_aux_stats_store()
                stats_models = stats_store.get("models", {}) if isinstance(stats_store, dict) else {}
                files = list_weight_files(
                    RUNTIME_DIR,
                    target_kind,
                    active_filename=active_name,
                    stats_models=stats_models if isinstance(stats_models, dict) else None,
                )
            self._weights_list_cache[target_kind] = (now, files)
        copied_files: list[dict[str, Any]] = []
        for item in files:
            entry = dict(item)
            if entry.get("name") == active_name:
                if target_kind == "ppo":
                    entry["multiboard"] = bool(self.ppo_multiboard)
                entry["episodes"] = int(self.episode_counter)
            copied_files.append(entry)
        return {
            "active": active_name,
            "label": weight_display_label(target_kind, active_name),
            "is_default": active_name == default_checkpoint_name(target_kind),
            "files": copied_files,
        }

    def _expected_state_size(self) -> int:
        return PPO_SIGNAL_COUNT if self.agent_kind == "ppo" else GLOBAL_SIGNAL_COUNT

    def _current_signal_labels(self) -> list[str]:
        return list(PPO_SIGNAL_LABELS) if self.agent_kind == "ppo" else list(GLOBAL_SIGNAL_LABELS)

    def _sync_board_best_score(self) -> None:
        self.board_best_scores[int(self.game.board_size)] = max(
            int(self.board_best_scores.get(int(self.game.board_size), 0)),
            int(self.best_score),
        )

    def _select_board_best_score(self, board_size: int | None = None) -> None:
        target_size = int(board_size if board_size is not None else self.game.board_size)
        self.best_score = int(self.board_best_scores.get(target_size, 0))

    def _sync_board_history(self) -> None:
        board_size = int(self.game.board_size)
        if len(self.history) > HISTORY_LIMIT:
            del self.history[:-HISTORY_LIMIT]
        self.board_histories[board_size] = self.history

    def _select_board_history(self, board_size: int | None = None) -> None:
        target_size = int(board_size if board_size is not None else self.game.board_size)
        bucket = self.board_histories.setdefault(target_size, [])
        if len(bucket) > HISTORY_LIMIT:
            del bucket[:-HISTORY_LIMIT]
        self.history = bucket

    def _append_board_history(self, board_size: int, entry: EpisodeStats) -> None:
        target_size = int(board_size)
        bucket = self.board_histories.setdefault(target_size, [])
        bucket.append(entry)
        if len(bucket) > HISTORY_LIMIT:
            del bucket[:-HISTORY_LIMIT]
        if target_size == int(self.game.board_size):
            self.history = bucket

    @staticmethod
    def _pack_history_items(items: list[EpisodeStats]) -> list[list[Any]]:
        packed: list[list[Any]] = []
        for i in items:
            reward_r = round(i.reward, 1)
            loss_r = round(i.loss, 4)
            row: list[Any] = [i.episode, i.score, reward_r, loss_r]
            if abs(i.fitness + loss_r) > 1e-3:
                row.append(round(i.fitness, 3))
            packed.append(row)
        return packed

    @staticmethod
    def _unpack_history_items(raw_items: Any) -> list[EpisodeStats]:
        if not isinstance(raw_items, list):
            return []
        unpacked: list[EpisodeStats] = []
        for item in raw_items:
            try:
                if not (isinstance(item, list) and len(item) >= 4):
                    continue
                reward = float(item[2])
                loss = float(item[3])
                fitness = float(item[4]) if len(item) >= 5 else -loss
                unpacked.append(EpisodeStats(
                    episode=int(item[0]),
                    score=int(item[1]),
                    reward=reward,
                    mutation=0.0,
                    fitness=fitness,
                    steps=0,
                    best_score=0,
                    reason="",
                    loss=loss,
                ))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        if len(unpacked) > HISTORY_LIMIT:
            unpacked = unpacked[-HISTORY_LIMIT:]
        return unpacked

    def _ensure_runtime_consistency(self) -> None:
        expected_state_size = self._expected_state_size()
        network_input_size = int(getattr(self.agent.online_net, "input_size", -1))
        
        # Проверяем только размер входа сети
        if network_input_size != expected_state_size:
            self.agent = self._create_native_agent(self.agent_kind)
            self._store_active_agent_slot()
            self._reset_training_runner()
            self.fitness_ema = 0.0
            
        if int(getattr(self.last_state, "size", 0)) != expected_state_size:
            self.last_state = self._current_observation()

    def _agent_cache_key(self, agent_kind: str) -> str:
        return agent_kind

    def _create_native_agent(self, agent_kind: str) -> DQNAgent | PPOAgent:
        if agent_kind == "ppo":
            return PPOAgent(device=self.device, use_sac_base=True)
        return DQNAgent(device=self.device)

    def _store_active_agent_slot(self, *, loaded_checkpoint: bool = False) -> None:
        key = self._agent_cache_key(self.agent_kind)
        with self.agent_slot_lock:
            self.agent_slots[key] = AgentSlot(
                agent=self.agent,
                ready=True,
                loading=False,
                error="",
                loaded_checkpoint=loaded_checkpoint,
            )

    def _load_agent_checkpoint_into(
        self,
        agent: DQNAgent | PPOAgent,
        agent_kind: str | None = None,
        checkpoint_path: Path | None = None,
    ) -> bool:
        target_kind = agent_kind or self.agent_kind
        target_path = checkpoint_path or self._checkpoint_path(target_kind)
        if not target_path.exists():
            return False
        payload = torch.load(target_path, map_location="cpu")
        if not is_checkpoint_payload_compatible(payload, target_kind):
            return False
        agent.import_checkpoint(payload)
        return True

    def _preload_native_agent_slots(self, *, blocking: bool = False) -> None:
        for agent_kind in AGENT_KINDS:
            key = self._agent_cache_key(agent_kind)
            with self.agent_slot_lock:
                slot = self.agent_slots.get(key)
                if slot and (slot.ready or slot.loading):
                    continue
                self.agent_slots[key] = AgentSlot(loading=True)

            def preload(kind: str = agent_kind) -> None:
                loaded = False
                error = ""
                agent_obj: DQNAgent | PPOAgent | None = None
                try:
                    agent_obj = self._create_native_agent(kind)
                    loaded = self._load_agent_checkpoint_into(agent_obj, kind)
                except Exception as exc:
                    error = str(exc)
                with self.agent_slot_lock:
                    self.agent_slots[kind] = AgentSlot(
                        agent=agent_obj,
                        ready=agent_obj is not None,
                        loading=False,
                        error=error,
                        loaded_checkpoint=loaded,
                    )

            if blocking:
                preload()
            else:
                t = threading.Thread(target=preload, daemon=True)
                self._preload_threads.append(t)
                t.start()

    def _agent_slots_payload(self) -> dict[str, dict[str, Any]]:
        payload: dict[str, dict[str, Any]] = {}
        with self.agent_slot_lock:
            for agent_kind in AGENT_KINDS:
                slot = self.agent_slots.get(self._agent_cache_key(agent_kind))
                payload[agent_kind] = {
                    "ready": bool(slot and slot.ready),
                    "loading": bool(slot and slot.loading),
                    "error": "" if slot is None else slot.error,
                    "loaded_checkpoint": bool(slot and slot.loaded_checkpoint),
                }
        return payload

    def _sync_torch_threads(self) -> None:
        target = 1 if self.agent_kind == "dqn" else _CPU_TORCH_THREADS
        if torch.get_num_threads() != target:
            torch.set_num_threads(target)

    def _sync_network_source(self) -> None:
        if self.mode == "smart":
            self.network_source = self.smart_agent.label
        elif self.agent_kind == "ppo":
            self.network_source = f"PPO MinGRU ({PPO_MAP_SIZE}×{PPO_MAP_SIZE})"
        else:
            self.network_source = "DQN policy"

    def _active_aux_stats_key(self) -> str:
        if self.mode == "smart":
            model_name = self.smart_agent.model_path.stem if self.smart_agent.model_path else "none"
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_") or "none"
            return f"snake_smart_{safe_name}_{self.game.board_size}"
        return self._checkpoint_path().stem

    def _load_active_aux_stats(self) -> bool:
        stats_store = load_aux_stats_store()
        stats_models = stats_store.get("models", {}) if isinstance(stats_store, dict) else {}
        if not isinstance(stats_models, dict):
            return False
        stats_payload = stats_models.get(self._active_aux_stats_key())
        if isinstance(stats_payload, dict):
            self._load_aux_stats_payload(
                stats_payload,
                checkpoint_loaded=(self.mode == "ai" and self.agent_kind == "ppo"),
            )
            return True
        return False

    def _ppo_multiboard_summary(self) -> str:
        if self.agent_kind != "ppo" or not self.ppo_multiboard:
            return ""
        if self.training_runner is not None and self.training_runner.is_multiboard:
            return self.training_runner.multiboard_summary()
        num_envs = int(getattr(self.agent, "num_envs", 16))
        return format_multiboard_summary(
            build_multiboard_layout(int(self.game.board_size), num_envs),
            primary_board=int(self.game.board_size),
        )

    def _reset_training_runner(self, board_size: int | None = None) -> None:
        target_size = int(board_size if board_size is not None else self.game.board_size)
        if self.agent_kind == "ppo":
            num_envs = int(getattr(self.agent, "num_envs", 8))
            slot_boards = build_multiboard_layout(target_size, num_envs) if self.ppo_multiboard else None
            self.training_runner = ParallelPPORunner(
                num_envs,
                target_size,
                board_sizes=slot_boards,
                env_factory=SnakeEnv,
                action_labels=MODEL_ACTION_LABELS,
            )
            if isinstance(self.agent, PPOAgent):
                self.agent.set_active_training_boards(self.training_runner.slot_boards, primary_board=target_size)
        else:
            self.training_runner = None
        self.training_display_index = 0

    def _smart_models_payload(self) -> list[dict[str, Any]]:
        active_path = self.smart_agent.model_path
        active_name = active_path.name if active_path else ""
        now = time.monotonic()
        ttl = 3.0 if self.mode == "smart" else 30.0

        # Сначала проверяем TTL кэша, чтобы не дёргать файловую систему под self.lock на каждом /api/state
        if self._smart_models_cache_at > 0.0 and (now - self._smart_models_cache_at) < ttl:
            return [
                {**m, "active": bool(active_name and m.get("name") == active_name)}
                for m in self._smart_models_cache
            ]

        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        try:
            candidates = smart_model_candidates(RUNTIME_DIR)
            cache_key = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in candidates)
        except OSError:
            candidates = []
            cache_key = ()

        if self._smart_models_cache_at > 0.0 and cache_key == self._smart_models_cache_key:
            self._smart_models_cache_at = now
            return [
                {**m, "active": bool(active_name and m.get("name") == active_name)}
                for m in self._smart_models_cache
            ]

        resolved_active = active_path.resolve() if active_path else None
        models: list[dict[str, Any]] = []
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path

            epoch_match = re.search(r"epoch[_-]?(\d+)", path.stem, re.IGNORECASE)
            epoch = int(epoch_match.group(1)) if epoch_match else None

            models.append({
                "name": path.name,
                "path": str(path),
                "active": bool(resolved_active and resolved == resolved_active),
                "size": path.stat().st_size if path.exists() else 0,
                "epoch": epoch,
                "label": f"epoch {epoch}" if epoch is not None else path.stem,
            })

        self._smart_models_cache = models
        self._smart_models_cache_at = now
        self._smart_models_cache_key = cache_key
        return models

    def _set_smart_model(self, model_name: str) -> tuple[bool, str]:
        candidate = (RUNTIME_DIR / Path(model_name).name).resolve()
        runtime_root = RUNTIME_DIR.resolve()
        if candidate.parent != runtime_root or candidate.suffix.lower() != ".h5" or not candidate.exists():
            return False, "Smart model file not found"

        previous_model_path = self.smart_agent.model_path
        self.smart_agent.set_model_path(candidate)
        if not self.smart_agent.loaded:
            error = self.smart_agent.error or "Zmey-smart model is unavailable"
            if previous_model_path is not None and previous_model_path != candidate:
                self.smart_agent.set_model_path(previous_model_path)
            self._sync_network_source()
            return False, error

        self._cancel_greedy_eval(clear_result=True)

        self._sync_network_source()
        self._smart_models_cache_at = 0.0
        self.mode = "smart"
        self.training = False
        self.running = False
        self.game = SnakeEnv(board_size=self.game.board_size)
        if not self._load_active_aux_stats():
            self._reset_aux_stats()
        self._select_board_eval_result(self.game.board_size)
        self._reset_environment_state()
        self.last_state = self._current_observation()
        _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)
        return True, "ok"

    def _select_current_action(self, state: np.ndarray, training_mode: bool) -> tuple[int, np.ndarray, bool, int]:
        if not training_mode:
            self._ensure_runtime_consistency()
        if self.mode == "smart" and not training_mode:
            return self.smart_agent.select_action(self.game)
        ego_map = self.game.get_egocentric_map() if self.agent_kind == "ppo" else None
        if self.agent_kind == "ppo":
            h_ratio = float(self.game.steps_without_food) / max(
                1.0, float(safe_hunger_budget_for(self.game.score, self.game.board_size))
            )
        else:
            h_ratio = None
        with self.agent_lock:
            if self.agent_kind == "ppo":
                if self.mode == "ai" and not training_mode:
                    return self.agent.select_best_action(state, ego_map=ego_map, hunger_ratio=h_ratio)
                return self.agent.select_action(
                    state,
                    ego_map=ego_map,
                    training=training_mode,
                    snake_length=len(self.game.snake),
                )
            if self.mode == "ai" and not training_mode:
                return self.agent.select_best_action(state)
            return self.agent.select_action(
                state,
                training=training_mode,
                snake_length=len(self.game.snake),
            )

    def _speed_preset(self) -> dict[str, Any]:
        return get_speed_preset(self.speed)

    def _visual_speed(self) -> float:
        preset = self._speed_preset()
        if self.training and self.agent_kind == "ppo":
            return float(preset["train_visual_fps"])
        return float(preset["ai_fps"])

    def _training_burst(self) -> int:
        return int(self._speed_preset()["dqn_burst"])

    def _ppo_training_loop(self) -> None:
        while not self.stop_event.is_set():
            if not (self.running and self.training and self.agent_kind == "ppo" and not self._ppo_paused):
                self._ppo_wake_event.wait(timeout=0.05)
                self._ppo_wake_event.clear()
                continue

            step_started = time.perf_counter()
            completed: list[dict[str, Any]] = []
            agent_ref: DQNAgent | PPOAgent | None = None
            runner_ref: ParallelPPORunner | None = None
            prev_updates = 0

            with self.ppo_worker_lock:
                if (
                    self.stop_event.is_set()
                    or self._ppo_paused
                    or not (self.running and self.training and self.agent_kind == "ppo")
                ):
                    continue
                if self.training_runner is None:
                    with self.lock:
                        if self.training_runner is None and self.agent_kind == "ppo":
                            self._reset_training_runner()
                runner_ref = self.training_runner
                agent_ref = self.agent
                if runner_ref is None or not isinstance(agent_ref, PPOAgent):
                    continue
                prev_updates = int(agent_ref.total_updates)
                completed = runner_ref.step_alive(
                    agent_ref,
                    should_abort=lambda: (
                        self.stop_event.is_set()
                        or self._ppo_paused
                        or not (self.running and self.training and self.agent_kind == "ppo")
                    ),
                )

            did_update = isinstance(agent_ref, PPOAgent) and int(agent_ref.total_updates) > prev_updates
            new_best_policy = False
            if completed or did_update:
                with self.lock:
                    if self.agent is agent_ref and self.training_runner is runner_ref:
                        active_board = int(self.game.board_size)
                        for item in completed:
                            ep_board = int(item.get("board_size", active_board))
                            ep_score = int(item.get("score", 0))
                            ep_reason = str(item.get("reason", ""))
                            self._record_training_completion(item, update_death_snapshot=False)
                            if isinstance(agent_ref, PPOAgent):
                                if ep_board == active_board:
                                    if agent_ref.record_full_episode(
                                        ep_score,
                                        ep_reason,
                                        board_size=ep_board,
                                    ):
                                        new_best_policy = True
                                else:
                                    agent_ref.record_secondary_episode(ep_score, board_size=ep_board)
                        has_victory = any(item.get("reason") == "victory" for item in completed)
                        if new_best_policy or did_update or has_victory:
                            # Не сбрасываем троттлинг SAVE_THROTTLE_SECONDS на каждой победе (при ~90% winrate это 1 сохранение/сек)
                            self._schedule_save(urgent=new_best_policy)
                # Снимаем снапшот чекпоинта PPO прямо в ppo_thread между optimize() — без гонки с optimizer.step()
                # и без задержек в потоке игрового поля _simulation_loop
                if did_update or new_best_policy:
                    self._flush_ppo_save_from_worker(agent_ref)

            ppo_hz = self._speed_preset()["ppo_batch_hz"]
            if ppo_hz is not None:
                target_dt = 1.0 / float(ppo_hz)
                remaining = target_dt - (time.perf_counter() - step_started)
                if remaining > 0.001:
                    time.sleep(min(0.05, remaining))
            else:
                time.sleep(0)

    def _perform_ppo_showcase_step(self) -> None:
        """Плавный неблокирующий шаг показательной змейки на поле во время PPO-обучения."""
        if not isinstance(self.agent, PPOAgent):
            return
        state = self.game.get_ppo_signals()
        risk_state = self.game.get_extra_signals()
        ego_map = self.game.get_egocentric_map()
        h_ratio = float(self.game.steps_without_food) / max(
            1.0, float(safe_hunger_budget_for(self.game.score, self.game.board_size))
        )
        act, probs, was_random, greedy = self.agent.select_showcase_action(
            state, ego_map=ego_map, hunger_ratio=h_ratio, risk_sig=risk_state
        )

        pre_step_snapshot = self._build_recent_step_snapshot(
            absolute_direction=relative_to_absolute(self.game.direction, act),
            action=act,
            action_random=bool(was_random),
            greedy_action=greedy,
            action_scores=probs,
        )
        pre_step_risks = evaluate_pre_step_risks(self.game, risk_state, act)
        is_endgame = float(risk_state[ENDGAME_IDX]) > 0.5
        is_hunger_critical = float(risk_state[HUNGER_CRITICAL_IDX]) > 0.5
        is_pocket_split = float(risk_state[POCKET_SPLIT_START_IDX + act]) > 0.5
        is_pocket_merge = float(risk_state[POCKET_MERGE_START_IDX + act]) > 0.5
        food_reachable = float(risk_state[FOOD_REACHABLE_IDX]) > 0.5
        old_food_dist = abs(self.game.snake[0][0] - self.game.food[0]) + abs(self.game.snake[0][1] - self.game.food[1])

        d0 = float(risk_state[DANGER_START_IDX]) < 0.5
        d1 = float(risk_state[DANGER_START_IDX + 1]) < 0.5
        d2 = float(risk_state[DANGER_START_IDX + 2]) < 0.5
        tb0 = float(risk_state[TAIL_BLOCKED_START_IDX]) < 0.5
        tb1 = float(risk_state[TAIL_BLOCKED_START_IDX + 1]) < 0.5
        tb2 = float(risk_state[TAIL_BLOCKED_START_IDX + 2]) < 0.5
        p0 = float(risk_state[PARTITION_START_IDX]) < 0.5
        p1 = float(risk_state[PARTITION_START_IDX + 1]) < 0.5
        p2 = float(risk_state[PARTITION_START_IDX + 2]) < 0.5
        has_tb0_alt = (d0 and tb0) or (d1 and tb1) or (d2 and tb2)
        next_tb = float(risk_state[TAIL_BLOCKED_START_IDX + act]) > 0.5
        voluntary_tb = next_tb and has_tb0_alt
        tb_conflict_partition = (not next_tb) and (
            not ((d0 and tb0 and p0) or (d1 and tb1 and p1) or (d2 and tb2 and p2))
        )

        ate_split_with_better_alt = False
        skipped_split_apple_for_tcr = False
        is_split_after_chosen = False
        tcr_idx = self.agent._tcr_idx
        c3_active = bool(self.agent.c3_active)
        if c3_active and tcr_idx is not None and state.size > max(tcr_idx):
            tcr_3 = (float(state[tcr_idx[0]]), float(state[tcr_idx[1]]), float(state[tcr_idx[2]]))
            ate_split_with_better_alt, skipped_split_apple_for_tcr, is_split_after_chosen = (
                detect_endgame_split_apple_fork(
                    self.game.direction,
                    self.game.snake[0],
                    self.game.food,
                    is_endgame,
                    act,
                    risk_state[DANGER_START_IDX : DANGER_START_IDX + 3],
                    risk_state[TAIL_BLOCKED_START_IDX : TAIL_BLOCKED_START_IDX + 3],
                    tcr_3,
                )
            )

        abs_dir = relative_to_absolute(self.game.direction, act)
        _, reward, done, info = self.game.step(abs_dir, return_obs=False)
        reason = str(info["reason"])
        new_food_dist = abs(self.game.snake[0][0] - self.game.food[0]) + abs(self.game.snake[0][1] - self.game.food[1])
        shaped_reward, extra_penalties = compute_ppo_v2_shaped_reward(
            float(reward),
            reason,
            len(self.game.snake),
            pre_step_risks,
            is_endgame=is_endgame,
            is_pocket_split=is_pocket_split,
            is_pocket_merge=is_pocket_merge,
            is_hunger_critical=is_hunger_critical,
            food_reachable=food_reachable,
            old_food_dist=old_food_dist,
            new_food_dist=new_food_dist,
            done=done,
            voluntary_tb=voluntary_tb,
            tb_conflict_partition=tb_conflict_partition,
            use_2a_v1_shaping=bool(self.agent.use_2a_v1_shaping),
            use_c3_shaping=c3_active,
            ate_split_with_better_alt=ate_split_with_better_alt,
            skipped_split_apple_for_tcr=skipped_split_apple_for_tcr,
            is_split_after_chosen=is_split_after_chosen,
        )
        all_penalties = [str(item) for item in info.get("penalty_reasons", [])] + extra_penalties
        step_num = int(info.get("steps", self.game.step_count))
        if step_num == 1:
            self.recent_step_snapshots.clear()
        pre_step_snapshot["outcome_reason"] = reason
        pre_step_snapshot["penalty_reasons"] = list(all_penalties)
        pre_step_snapshot["steps_without_food"] = int(self.game.steps_without_food)
        pre_step_snapshot["max_steps_without_food"] = int(self.game.max_steps_without_food)
        self.recent_step_snapshots.append(pre_step_snapshot)

        self.last_q_values = probs
        self.last_action = act
        self.last_action_random = bool(was_random)
        self.last_greedy_action = greedy
        self.last_reason = reason
        self.live_reward = float(shaped_reward)
        self.last_penalty_reasons = all_penalties

        if done:
            self.last_death_snapshot = self._build_episode_outcome_snapshot(reason=reason, source="showcase")
            self.last_outcome_reason = reason
            self.game.reset(return_obs=False)
            if isinstance(self.agent, PPOAgent):
                self.agent.reset_showcase_state()
            self.recent_step_snapshots.clear()
        self.last_state = self._current_observation()

    def _simulation_loop(self) -> None:
        last_tick = time.perf_counter()
        accumulator = 0.0
        last_idle_publish = last_tick

        while not self.stop_event.is_set():
            now = time.perf_counter()
            delta = min(now - last_tick, 0.25)
            last_tick = now
            did_work = False
            dqn_training_steps = 0
            sleep_hint = 0.008

            with self.lock:
                if self.running:
                    if self.training and self.agent_kind == "ppo":
                        self._ppo_wake_event.set()
                        step_interval = 1.0 / max(0.5, float(self._visual_speed()))
                        accumulator = min(accumulator + delta, step_interval * 3.0)
                        steps_run = 0
                        while accumulator >= step_interval and steps_run < 3:
                            accumulator -= step_interval
                            self._perform_ppo_showcase_step()
                            self._update_frame_cache()
                            steps_run += 1
                            did_work = True
                        sleep_hint = max(0.001, min(0.004, (step_interval - accumulator) * 0.5))
                    elif self.training:
                        accumulator = min(accumulator + delta, 0.12)
                        if accumulator >= (1.0 / 60.0):
                            accumulator -= 1.0 / 60.0
                            dqn_training_steps = self._training_burst()
                            did_work = True
                        sleep_hint = 0.001
                    else:
                        step_interval = 1.0 / max(0.5, float(self._speed_preset()["ai_fps"]))
                        accumulator = min(accumulator + delta, step_interval * 3.0)
                        steps_run = 0
                        while accumulator >= step_interval and steps_run < 3:
                            accumulator -= step_interval
                            self._perform_step(training_mode=False)
                            self._update_frame_cache()
                            steps_run += 1
                            did_work = True
                        sleep_hint = max(0.001, min(0.004, (step_interval - accumulator) * 0.5))
                else:
                    accumulator = 0.0
                    sleep_hint = 0.01

            if dqn_training_steps > 0:
                for _ in range(dqn_training_steps):
                    with self.lock:
                        if not self.running or not self.training or self.agent_kind != "dqn":
                            break
                        self._perform_step(training_mode=True)
                with self.lock:
                    self._update_frame_cache()
            elif not did_work and (now - last_idle_publish) >= 0.5:
                with self.lock:
                    if not self.running:
                        last_idle_publish = now
                    elif self.training and self.agent_kind != "ppo":
                        self._update_frame_cache()
                        last_idle_publish = now
                last_idle_publish = now

            self._flush_pending_save()
            time.sleep(0.001 if did_work and dqn_training_steps > 0 else sleep_hint)

    def _record_training_completion(self, payload: dict[str, Any], *, update_death_snapshot: bool = True) -> None:
        score = int(payload.get("score", 0))
        step_count = int(payload.get("step_count", 0))
        reason = str(payload.get("reason", "unknown"))
        ep_board = int(payload.get("board_size", self.game.board_size))
        active_board = int(self.game.board_size)
        loss_val = float(payload.get("loss", getattr(self.agent, "last_loss", 0.0)))

        ep_board_best = max(int(self.board_best_scores.get(ep_board, 0)), score)
        self.board_best_scores[ep_board] = ep_board_best
        if ep_board != active_board:
            board_bucket = self.board_histories.get(ep_board)
            next_ep = (board_bucket[-1].episode + 1) if board_bucket else 1
            self._append_board_history(ep_board, EpisodeStats(
                episode=next_ep,
                score=score,
                reward=float(payload.get("reward", 0.0)),
                mutation=0.0,
                fitness=-loss_val,
                steps=step_count,
                best_score=ep_board_best,
                reason=reason,
                loss=loss_val,
            ))
            return

        self.episode_counter += 1
        self.best_score = max(self.best_score, score)
        self._sync_board_best_score()
        if reason in DEATH_REASON_ORDER:
            self._record_decision_stat("deaths", reason)

        self._append_board_history(active_board, EpisodeStats(
            episode=self.episode_counter,
            score=score,
            reward=float(payload.get("reward", 0.0)),
            mutation=0.0,
            fitness=-loss_val,
            steps=step_count,
            best_score=self.best_score,
            reason=reason,
            loss=loss_val,
        ))

        if update_death_snapshot:
            self.last_death_snapshot = self._snapshot_for_completed_training(payload)
            self.last_outcome_reason = reason
            self.last_penalty_reasons = [str(item) for item in payload.get("penalty_reasons", [])]
        self.fitness_ema = -loss_val if self.fitness_ema == 0 else self.fitness_ema * 0.9 + (-loss_val) * 0.1

    def _snapshot_for_completed_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "reason": str(payload.get("reason", "unknown")),
            "size": int(payload.get("board_size", self.game.board_size)),
            "score": int(payload.get("score", 0)),
            "step_count": int(payload.get("step_count", 0)),
            "steps_without_food": int(payload.get("steps_without_food", 0)),
            "direction": int(payload.get("direction", 1)),
            "snake": [{"x": x, "y": y} for x, y in payload.get("snake", [])],
            "food": {"x": payload["food"][0], "y": payload["food"][1]} if payload.get("food") else {"x": 0, "y": 0},
            "eaten_food_trail": [{"x": x, "y": y} for x, y in payload.get("eaten_food_trail", [])],
            "recent_steps": [],
            "individual": int(payload.get("index", -1)) + 1,
        }

    def _perform_parallel_training_step(self) -> None:
        started_at = time.perf_counter()
        self._ensure_runtime_consistency()
        if self.training_runner is None:
            self._reset_training_runner()
        assert self.training_runner is not None

        prev_updates = int(getattr(self.agent, "total_updates", 0))
        with self.agent_lock:
            completed = self.training_runner.step_alive(self.agent)
        new_best_policy = False
        active_board = int(self.game.board_size)
        for item in completed:
            ep_board = int(item.get("board_size", active_board))
            ep_score = int(item.get("score", 0))
            ep_reason = str(item.get("reason", ""))
            self._record_training_completion(item)
            if isinstance(self.agent, PPOAgent):
                with self.agent_lock:
                    if ep_board == active_board:
                        if self.agent.record_full_episode(
                            ep_score,
                            ep_reason,
                            board_size=ep_board,
                        ):
                            new_best_policy = True
                    else:
                        self.agent.record_secondary_episode(ep_score, board_size=ep_board)

        if (
            new_best_policy
            or int(getattr(self.agent, "total_updates", 0)) > prev_updates
            or any(item.get("reason") == "victory" for item in completed)
        ):
            self._schedule_save(urgent=True)

        self.training_display_index = self.training_runner.update_leader()
        self.game = self.training_runner.leader_env()
        self.last_state = self._current_observation()
        if (
            self.training_runner.last_probs is not None
            and self.training_runner.last_greedy_actions is not None
            and 0 <= self.training_display_index < len(self.training_runner.last_probs)
        ):
            self.last_q_values = self.training_runner.last_probs[self.training_display_index]
            self.last_greedy_action = int(self.training_runner.last_greedy_actions[self.training_display_index])
        else:
            ego_map = self.game.get_egocentric_map()
            with self.agent_lock:
                _, self.last_q_values, _, self.last_greedy_action = self.agent.select_best_action(
                    self.last_state,
                    ego_map=ego_map,
                )
        self.last_action = self.last_greedy_action
        self.last_action_random = False
        self.last_reason = self.game.last_reason
        self.live_reward = self.game.last_reward
        self._record_decision_stat("steps", self.last_reason)
        self._record_decision_stat("choices", MODEL_ACTION_LABELS[self.last_action])

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if elapsed_ms >= SLOW_STEP_MS:
            log_perf(
                "slow_ppo_training_step",
                elapsed_ms,
                completed=len(completed),
                updates=int(getattr(self.agent, "total_updates", 0)),
                leader=self.training_display_index + 1,
                board=self.game.board_size,
                snake=len(self.game.snake),
                score=self.game.score,
            )

        time.sleep(0)

    def _perform_step(self, training_mode: bool) -> None:
        started_at = time.perf_counter()
        done = False
        reason = ""
        self._ensure_runtime_consistency()
        state = self._current_observation()
        predicted_action, q_values, was_random, greedy_action = self._select_current_action(state, training_mode)
        if training_mode and self.agent_kind == "dqn" and was_random:
            predicted_action, was_random = filter_dqn_random_action(
                state,
                predicted_action,
                greedy_action,
                was_random,
            )
        absolute_direction = relative_to_absolute(self.game.direction, predicted_action)
        visible_action = predicted_action

        pre_step_snapshot = self._build_recent_step_snapshot(
            absolute_direction=absolute_direction,
            action=visible_action,
            action_random=was_random,
            greedy_action=greedy_action,
            action_scores=q_values,
        )

        risk_state = self.game.get_extra_signals() if self.agent_kind == "ppo" else state
        pre_step_risks = evaluate_pre_step_risks(self.game, risk_state, visible_action)
        is_transition_to_tail_loss = pre_step_risks[0]
        is_endgame = float(risk_state[ENDGAME_IDX]) > 0.5
        is_pocket_split = float(risk_state[POCKET_SPLIT_START_IDX + visible_action]) > 0.5
        is_pocket_merge = float(risk_state[POCKET_MERGE_START_IDX + visible_action]) > 0.5

        _, reward, done, info = self.game.step(absolute_direction, return_obs=False)
        reason = str(info["reason"])
        next_state = self._current_observation()

        reward, extra_penalties = apply_step_risk_shaping(
            reward,
            reason,
            len(self.game.snake),
            pre_step_risks,
            is_endgame=is_endgame,
            is_pocket_split=is_pocket_split,
            is_pocket_merge=is_pocket_merge,
            endgame_split_penalty=ENDGAME_SPLIT_PENALTY if self.agent_kind == "dqn" else 0.0,
            endgame_merge_bonus=ENDGAME_MERGE_BONUS if self.agent_kind == "dqn" else 0.0,
        )

        self.last_state = next_state
        self.last_q_values = q_values
        self.live_reward = reward
        self.episode_reward += reward
        self.last_action = visible_action
        self.last_action_random = was_random
        self.last_greedy_action = greedy_action
        self.last_reason = reason
        self.last_penalty_reasons = [str(item) for item in info.get("penalty_reasons", [])] + extra_penalties
        step_number = int(info.get("steps", self.game.step_count))
        record_stats = bool(training_mode or self.mode == "smart")
        if record_stats:
            self._record_decision_stat("choices", MODEL_ACTION_LABELS[visible_action])
            self._record_decision_stat("steps", self.last_reason)
        pre_step_snapshot["outcome_reason"] = self.last_reason
        pre_step_snapshot["penalty_reasons"] = list(self.last_penalty_reasons)
        pre_step_snapshot["steps_without_food"] = int(self.game.steps_without_food)
        pre_step_snapshot["max_steps_without_food"] = int(self.game.max_steps_without_food)
        self.recent_step_snapshots.append(pre_step_snapshot)

        if training_mode and self.agent_kind == "dqn":
            priority_scale = compute_dqn_priority_scale(
                done,
                reason,
                is_transition_to_tail_loss,
                self.game.snake[0],
                self.game.board_size,
            )

            self.agent.remember(
                state,
                visible_action,
                reward,
                next_state,
                done,
                priority_scale=priority_scale,
            )
            # Optimize once every 8 steps (or when done) to reduce CPU bottleneck and accelerate training
            if step_number % 8 == 0 or done:
                loss = self.agent.optimize()
                if loss is not None:
                    loss_fitness = -float(loss)
                    self.fitness_ema = loss_fitness if self.fitness_ema == 0 else self.fitness_ema * 0.92 + loss_fitness * 0.08

        if done:
            self._finish_episode(str(info["reason"]), training_mode=training_mode)

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if elapsed_ms >= SLOW_STEP_MS:
            log_perf(
                "slow_perform_step",
                elapsed_ms,
                training=training_mode,
                done=done,
                reason=reason,
                snake=len(self.game.snake),
                mode=self.mode,
            )

    def _finish_episode(self, reason: str, *, training_mode: bool) -> None:
        record_stats = bool(training_mode or self.mode == "smart")
        source = "training" if training_mode else ("smart" if self.mode == "smart" else "ai")
        self.last_death_snapshot = self._build_episode_outcome_snapshot(reason=reason, source=source)
        self.last_outcome_reason = reason

        if record_stats:
            self.episode_counter += 1
            is_new_best = self.game.score > self.best_score
            self.best_score = max(self.best_score, self.game.score)
            self._sync_board_best_score()
            if reason in DEATH_REASON_ORDER:
                self._record_decision_stat("deaths", reason)
            fitness = self.agent.finish_episode(
                score=self.game.score,
                reward=self.episode_reward,
                steps=self.game.step_count,
                reason=reason,
                board_size=self.game.board_size,
                max_steps_without_food=self.game.max_steps_without_food,
            ) if training_mode else float(getattr(self.agent, "last_fitness", 0.0))

            if training_mode:
                self.fitness_ema = fitness if self.fitness_ema == 0 else self.fitness_ema * 0.85 + fitness * 0.15

            self._append_board_history(int(self.game.board_size), EpisodeStats(
                episode=self.episode_counter,
                score=self.game.score,
                reward=self.episode_reward,
                mutation=float(getattr(self.agent, "epsilon", getattr(self.agent, "mutation_rate", 0.0))),
                fitness=fitness,
                steps=self.game.step_count,
                best_score=self.best_score,
                reason=reason,
                loss=float(getattr(self.agent, "last_loss", 0.0)) if self.mode != "smart" else 0.0,
            ))
            self._schedule_save(urgent=is_new_best or reason == "victory")

        self.game.reset()
        if isinstance(self.agent, PPOAgent):
            self.agent.reset_live_state()
        self.recent_step_snapshots.clear()
        self.episode_reward = 0.0
        self.last_state = self._current_observation()
        _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)

    def _recent_unique_death_steps(self, limit: int = 5) -> list[dict[str, Any]]:
        unique_steps: list[dict[str, Any]] = []
        seen_signatures: set[Any] = set()

        for snapshot in reversed(self.recent_step_snapshots):
            raw_snake = snapshot.get("snake")
            raw_food = snapshot.get("food")
            raw_target = snapshot.get("planned_target")
            if isinstance(raw_food, dict):
                signature: Any = (
                    tuple((p["x"], p["y"]) for p in (raw_snake or ())),
                    (raw_food["x"], raw_food["y"]),
                    (raw_target["x"], raw_target["y"]) if isinstance(raw_target, dict) else raw_target,
                )
            else:
                signature = (raw_snake, raw_food, raw_target)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            item = dict(snapshot)
            if raw_snake is not None and (not raw_snake or not isinstance(raw_snake[0], dict)):
                item["snake"] = [{"x": x, "y": y} for x, y in raw_snake]
            if not isinstance(raw_food, dict) and raw_food is not None:
                item["food"] = {"x": raw_food[0], "y": raw_food[1]}
            raw_trail = snapshot.get("eaten_food_trail")
            if raw_trail is not None and (not raw_trail or not isinstance(raw_trail[0], dict)):
                item["eaten_food_trail"] = [{"x": x, "y": y} for x, y in raw_trail]
            if not isinstance(raw_target, dict) and raw_target is not None:
                item["planned_target"] = {"x": raw_target[0], "y": raw_target[1]}
            unique_steps.append(item)
            if len(unique_steps) >= limit:
                break

        unique_steps.reverse()
        return unique_steps

    def _reset_environment_state(self) -> None:
        self._ensure_runtime_consistency()
        self.live_reward = 0.0
        self.episode_reward = 0.0
        self.last_action = 0
        self.last_action_random = False
        self.last_greedy_action = 0
        self.last_reason = "new_game"
        self.last_outcome_reason = "new_game"
        self.last_penalty_reasons = []
        self.recent_step_snapshots.clear()
        if isinstance(self.agent, PPOAgent):
            self.agent.reset_live_state()
            self.agent.reset_showcase_state()
        self.last_state = self._current_observation()
        _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)

    def _build_recent_step_snapshot(
        self,
        *,
        absolute_direction: int,
        action: int,
        action_random: bool,
        greedy_action: int,
        action_scores: Any = None,
    ) -> dict[str, Any]:
        head_x, head_y = self.game.snake[0]
        move_x, move_y = DIRECTIONS[absolute_direction]
        snapshot: dict[str, Any] = {
            "size": self.game.board_size,
            "score": self.game.score,
            "step_count": self.game.step_count,
            "hunger_budget": int(round(safe_hunger_budget_for(self.game.score, self.game.board_size))),
            "direction": self.game.direction,
            "snake": tuple(self.game.snake),
            "food": self.game.food,
            "eaten_food_trail": tuple(self.game.eaten_food_trail),
            "planned_direction": absolute_direction,
            "planned_target": (head_x + move_x, head_y + move_y),
            "action": int(action),
            "action_random": bool(action_random),
            "greedy_action": int(greedy_action),
            "move_risks": self.game.relative_move_risks(),
        }
        if action_scores is not None:
            try:
                snapshot["action_scores"] = [round(float(v), 4) for v in action_scores]
            except (TypeError, ValueError):
                pass
        return snapshot

    def _build_episode_outcome_snapshot(self, *, reason: str, source: str) -> dict[str, Any]:
        board_size = int(self.game.board_size)
        board_cells = max(1, board_size * board_size)
        return {
            "reason": reason,
            "source": source,
            "agent_kind": "smart" if self.mode == "smart" else str(self.agent_kind),
            "size": board_size,
            "score": int(self.game.score),
            "max_score": max(1, board_cells - 3),
            "fill_ratio": round(float(len(self.game.snake)) / float(board_cells), 4),
            "step_count": int(self.game.step_count),
            "steps_without_food": int(self.game.steps_without_food),
            "hunger_budget": int(round(safe_hunger_budget_for(self.game.score, board_size))),
            "direction": int(self.game.direction),
            "snake": [{"x": x, "y": y} for x, y in self.game.snake],
            "food": {"x": self.game.food[0], "y": self.game.food[1]},
            "eaten_food_trail": [{"x": x, "y": y} for x, y in self.game.eaten_food_trail],
            "recent_steps": self._recent_unique_death_steps(limit=8),
        }

    def _reset_decision_stats(self) -> None:
        self.decision_stats = make_decision_stats()

    def _reset_death_stats(self) -> None:
        self.decision_stats["deaths"] = make_decision_stat_bucket(DEATH_REASON_ORDER)

    def _clear_runtime_review_state(self) -> None:
        self._reset_death_stats()
        self.last_death_snapshot = None
        self.recent_step_snapshots.clear()
        self.last_outcome_reason = "new_game"
        self.last_penalty_reasons = []

    def _record_decision_stat(self, section: str, key: str) -> None:
        record_decision_stat(self.decision_stats, section, key)

    def _reward_rules_payload(self) -> dict[str, Any]:
        is_ppo = self.agent_kind == "ppo" and isinstance(self.agent, PPOAgent)
        polish_active = bool(self.agent.polish_mode) if is_ppo else False
        c3_active = bool(self.agent.c3_active) if is_ppo else False
        training_stage = str(self.agent.training_stage) if is_ppo else "ppo"
        sac_polish = bool(self.agent.sac_polish_active) if is_ppo else False
        polish_no2a = bool(self.agent.polish_no2a) if is_ppo else False
        early_c3_start = int(self.agent.early_c3_start_updates) if is_ppo else 2000
        return build_reward_rules_payload(
            agent_kind=self.agent_kind,
            mode=self.mode,
            polish_mode=polish_active,
            c3_active=c3_active,
            training_stage=training_stage,
            sac_polish_mode=sac_polish,
            polish_no2a=polish_no2a,
            early_c3_start=early_c3_start,
        )

    def _active_context_payload(self) -> dict[str, object]:
        return {
            "agent_kind": self.agent_kind,
            "mode": self.mode,
            "board_size": int(self.game.board_size),
            "smart_model": self.smart_agent.model_path.name if self.smart_agent.model_path else "",
            "speed": int(self.speed),
            "speed_preset_version": SPEED_PRESET_VERSION,
            "ppo_multiboard": self.ppo_multiboard,
            "weight_files": dict(self.active_weight_files),
        }

    def _save_active_context(self) -> None:
        if not self.persistence_enabled:
            return
        payload = self._active_context_payload()
        cache_key = (str(ACTIVE_CONTEXT_PATH), payload)
        if self._last_saved_active_context == cache_key and ACTIVE_CONTEXT_PATH.exists():
            return
        with self._storage_io_lock:
            write_json_atomic(ACTIVE_CONTEXT_PATH, payload)
        self._last_saved_active_context = cache_key

    def _load_active_context(self) -> bool:
        payload = None
        if ACTIVE_CONTEXT_PATH.exists():
            try:
                loaded = json.loads(ACTIVE_CONTEXT_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, json.JSONDecodeError):
                payload = None
        if payload is None:
            store = load_aux_stats_store()
            payload = store.get("active_context") if isinstance(store, dict) else None
        if not isinstance(payload, dict):
            return False

        agent_kind = str(payload.get("agent_kind", self.agent_kind))
        if agent_kind in AGENT_KINDS:
            self.agent_kind = agent_kind

        try:
            board_size = int(payload.get("board_size", self.game.board_size))
        except (TypeError, ValueError):
            board_size = self.game.board_size
        if board_size in BOARD_SIZES:
            self.game = SnakeEnv(board_size=board_size)

        smart_model = str(payload.get("smart_model", "")).strip()
        if smart_model:
            candidate = (RUNTIME_DIR / Path(smart_model).name).resolve()
            try:
                if candidate.parent == RUNTIME_DIR.resolve() and candidate.suffix.lower() == ".h5" and candidate.exists():
                    self.smart_agent.select_path_deferred(candidate)
            except OSError:
                pass

        mode = str(payload.get("mode", self.mode))
        if mode == "smart":
            self.smart_agent.ensure_loaded()
        if mode == "smart" and self.smart_agent.loaded:
            self.mode = "smart"
        else:
            self.mode = "ai"

        try:
            preset_ver = int(payload.get("speed_preset_version", 1) or 1)
        except (TypeError, ValueError):
            preset_ver = 1
        self.speed = coerce_speed_preset(
            payload.get("speed", self.speed),
            legacy=(preset_ver < SPEED_PRESET_VERSION),
        )

        self.ppo_multiboard = bool(payload.get("ppo_multiboard", True))

        weight_files = payload.get("weight_files")
        if isinstance(weight_files, dict):
            for kind in AGENT_KINDS:
                fname = str(weight_files.get(kind, "")).strip()
                if is_valid_checkpoint_filename(kind, fname):
                    if fname == default_checkpoint_name(kind) or (RUNTIME_DIR / fname).exists():
                        self.active_weight_files[kind] = fname

        self.agent = self._create_native_agent(self.agent_kind)
        self._reset_training_runner(self.game.board_size)
        self._sync_network_source()
        return True

    def _agent_state_payload(self) -> dict[str, Any]:
        if self.agent_kind == "ppo":
            return {
                "u": int(getattr(self.agent, "total_updates", 0)),
                "l": round(float(getattr(self.agent, "last_loss", 0.0)), 4),
                "pl": round(float(getattr(self.agent, "last_policy_loss", 0.0)), 4),
                "vl": round(float(getattr(self.agent, "last_value_loss", 0.0)), 4),
                "e": round(float(getattr(self.agent, "last_entropy", 0.0)), 4),
                "v": round(float(getattr(self.agent, "last_value", 0.0)), 3),
                "kl": round(float(getattr(self.agent, "last_approx_kl", 0.0)), 6),
                "bas": round(float(getattr(self.agent, "best_avg_score", 0.0)), 2),
                "bfr": round(float(getattr(self.agent, "best_fill_ratio", 0.0)), 4),
            }
        raw_best_fitness = float(getattr(self.agent, "best_fitness", float("-inf")))
        payload: dict[str, Any] = {
            "eps": round(float(getattr(self.agent, "epsilon", 1.0)), 4),
            "u": int(getattr(self.agent, "total_updates", 0)),
            "l": round(float(getattr(self.agent, "last_loss", 0.0)), 4),
            "bs": int(getattr(self.agent, "best_score", 0)),
            "lf": round(float(getattr(self.agent, "last_fitness", 0.0)), 3),
        }
        if math.isfinite(raw_best_fitness):
            payload["bf"] = round(raw_best_fitness, 3)
        return payload

    def _load_agent_state_payload(
        self,
        payload: dict[str, Any] | None,
        *,
        checkpoint_loaded: bool = False,
    ) -> None:
        payload = payload if isinstance(payload, dict) else {}
        if self.agent_kind == "ppo":
            if checkpoint_loaded:
                # Чекпоинт .pt — источник истины для total_updates, best_fill_ratio, best_avg_score и лоссов;
                # из JSON восстанавливаем только UI-метрику last_value, которой нет в .pt.
                self.agent.last_value = float(payload.get("v", getattr(self.agent, "last_value", 0.0)))
                return
            self.agent.total_updates = int(payload.get("u", getattr(self.agent, "total_updates", 0)))
            self.agent.last_loss = float(payload.get("l", getattr(self.agent, "last_loss", 0.0)))
            self.agent.last_policy_loss = float(payload.get("pl", getattr(self.agent, "last_policy_loss", 0.0)))
            self.agent.last_value_loss = float(payload.get("vl", getattr(self.agent, "last_value_loss", 0.0)))
            self.agent.last_entropy = float(payload.get("e", getattr(self.agent, "last_entropy", 0.0)))
            self.agent.last_value = float(payload.get("v", getattr(self.agent, "last_value", 0.0)))
            self.agent.last_approx_kl = float(payload.get("kl", getattr(self.agent, "last_approx_kl", 0.0)))
            self.agent.best_avg_score = max(
                float(getattr(self.agent, "best_avg_score", 0.0)),
                float(payload.get("bas", 0.0) or 0.0),
            )
            self.agent.best_fill_ratio = max(
                float(getattr(self.agent, "best_fill_ratio", 0.0)),
                float(payload.get("bfr", 0.0) or 0.0),
            )
            return
        raw_best_fitness = payload.get("bf")
        loaded_best_fitness = float("-inf") if raw_best_fitness is None else float(raw_best_fitness)
        self.agent.epsilon = float(payload.get("eps", getattr(self.agent, "epsilon", 1.0)))
        self.agent.total_updates = int(payload.get("u", getattr(self.agent, "total_updates", 0)))
        self.agent.last_loss = float(payload.get("l", getattr(self.agent, "last_loss", 0.0)))
        self.agent.best_score = int(payload.get("bs", getattr(self.agent, "best_score", 0)))
        self.agent.best_fitness = loaded_best_fitness
        self.agent.last_fitness = float(payload.get("lf", getattr(self.agent, "last_fitness", 0.0)))

    # =========================================================================
    # ОПТИМИЗИРОВАННАЯ СЕРИАЛИЗАЦИЯ СТАТИСТИКИ (КОМПАКТНЫЙ JSON v2)
    # =========================================================================
    def _pack_aux_stats(self) -> dict[str, Any]:
        self._sync_board_history()
        bbs_packed = {str(k): int(v) for k, v in self.board_best_scores.items() if int(v) > 0}
        bhist_packed = {str(k): self._pack_history_items(v) for k, v in self.board_histories.items() if v}

        deaths_all = {
            DEATH_TO_SYMBOL.get(str(k), str(k)): int(v)
            for k, v in self.decision_stats["deaths"]["all"].items()
            if int(v) > 0
        }
        deaths_recent = "".join(
            DEATH_TO_SYMBOL[x]
            for x in self.decision_stats["deaths"]["recent"]
            if x in DEATH_TO_SYMBOL
        )

        packed_stats: dict[str, Any] = {
            "ep": int(self.episode_counter),
            "bs": int(self.best_score),
            "bbs": bbs_packed,
            "fit": round(float(self.fitness_ema), 3),
        }
        if self.agent_kind == "ppo":
            packed_stats["mb"] = bool(self.ppo_multiboard)
        if bhist_packed:
            packed_stats["bhist"] = bhist_packed
        if deaths_all or deaths_recent:
            packed_stats["d"] = {"a": deaths_all, "r": deaths_recent}

        ag_payload = self._agent_state_payload()
        if ag_payload:
            packed_stats["ag"] = ag_payload

        if self.board_eval_results:
            fresh_ev = {
                str(k): dict(v)
                for k, v in self.board_eval_results.items()
                if isinstance(v, dict) and self._is_eval_entry_fresh(v)
            }
            if fresh_ev:
                packed_stats["ev"] = fresh_ev
        return packed_stats

    def _unpack_aux_stats(
        self,
        payload: dict[str, Any] | None,
        *,
        checkpoint_loaded: bool = False,
    ) -> None:
        if not isinstance(payload, dict):
            return
        self._load_agent_state_payload(payload.get("ag"), checkpoint_loaded=checkpoint_loaded)

        self.episode_counter = int(payload.get("ep", 0))
        self.best_score = int(payload.get("bs", 0))
        self.fitness_ema = float(payload.get("fit", 0.0))
        if self.agent_kind == "ppo" and "mb" in payload:
            self.ppo_multiboard = bool(payload.get("mb", True))

        self.board_best_scores = {}
        bbs = payload.get("bbs", {})
        if isinstance(bbs, dict):
            for key, value in bbs.items():
                try:
                    board_size = int(key)
                    if board_size in BOARD_SIZES:
                        self.board_best_scores[board_size] = int(value)
                except (TypeError, ValueError):
                    continue

        if not self.board_best_scores:
            self.board_best_scores[int(self.game.board_size)] = self.best_score
        else:
            current_board_size = int(self.game.board_size)
            self.board_best_scores[current_board_size] = max(
                int(self.board_best_scores.get(current_board_size, 0)), self.best_score
            )
        self._select_board_best_score()

        self.board_histories = {}
        bhist = payload.get("bhist", {})
        if isinstance(bhist, dict):
            for key, raw_items in bhist.items():
                try:
                    board_size = int(key)
                    if board_size not in BOARD_SIZES:
                        continue
                except (TypeError, ValueError):
                    continue
                unpacked = self._unpack_history_items(raw_items)
                if unpacked:
                    self.board_histories[board_size] = unpacked

        self._select_board_history()

        self._reset_decision_stats()
        d_payload = payload.get("d", {})
        if isinstance(d_payload, dict):
            bucket = self.decision_stats["deaths"]
            all_payload = d_payload.get("a", {})
            if isinstance(all_payload, dict):
                for key, value in all_payload.items():
                    reason_name = SYMBOL_TO_DEATH.get(str(key), str(key))
                    bucket["all"][reason_name] = bucket["all"].get(reason_name, 0) + int(value)
            recent_payload = d_payload.get("r", "")
            if isinstance(recent_payload, str):
                bucket["recent"] = deque(
                    (
                        SYMBOL_TO_DEATH[ch]
                        for ch in recent_payload[-DECISION_STATS_WINDOW:]
                        if ch in SYMBOL_TO_DEATH
                    ),
                    maxlen=DECISION_STATS_WINDOW,
                )

        # Выравниваем счётчик эпизодов с суммой зафиксированных итогов, чтобы не было исторического расхождения
        deaths_total = sum(int(v) for v in self.decision_stats["deaths"]["all"].values())
        if deaths_total > 0 and self.episode_counter != deaths_total:
            self.episode_counter = deaths_total

        self.board_eval_results = {}
        ev_map = payload.get("ev", {})
        if isinstance(ev_map, dict):
            for key, raw_ev in ev_map.items():
                if not isinstance(raw_ev, dict):
                    continue
                try:
                    board_size = int(raw_ev.get("board_size", key))
                except (TypeError, ValueError):
                    continue
                if board_size not in BOARD_SIZES:
                    continue
                entry = dict(raw_ev)
                entry["board_size"] = board_size
                if not self._is_eval_entry_fresh(entry):
                    continue
                self.board_eval_results[board_size] = entry
        self._select_board_eval_result()

    def _aux_stats_payload(self) -> dict[str, Any]:
        return self._pack_aux_stats()

    def _load_aux_stats_payload(
        self,
        payload: dict[str, Any] | None,
        *,
        checkpoint_loaded: bool = False,
    ) -> None:
        self._unpack_aux_stats(payload, checkpoint_loaded=checkpoint_loaded)
    # =========================================================================

    def _is_eval_entry_fresh(self, entry: dict[str, Any] | None) -> bool:
        if not isinstance(entry, dict) or entry.get("agent_kind") != self._active_eval_kind():
            return False
        if self.mode == "smart":
            return True
        if "model_episode" in entry and entry["model_episode"] is not None:
            try:
                if int(entry["model_episode"]) != int(self.episode_counter):
                    return False
            except (TypeError, ValueError):
                return False
        if "model_updates" in entry and entry["model_updates"] is not None:
            try:
                if int(entry["model_updates"]) != int(getattr(self.agent, "total_updates", 0)):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _select_board_eval_result(self, board_size: int | None = None) -> None:
        size = int(self.game.board_size if board_size is None else board_size)
        entry = self.board_eval_results.get(size)
        if self._is_eval_entry_fresh(entry):
            self.last_eval_result = dict(entry)
        else:
            if size in self.board_eval_results:
                self.board_eval_results.pop(size, None)
            self.last_eval_result = None

    def _persist_active_eval_result(self, result: dict[str, Any]) -> None:
        if not self.persistence_enabled:
            return
        self._sync_board_history()
        stats_key = self._active_aux_stats_key()
        board_key = str(int(result.get("board_size", self.game.board_size)))
        self._wait_for_in_flight_save()
        with self._storage_io_lock:
            store = load_aux_stats_store()
            models = store.setdefault("models", {})
            if not isinstance(models, dict):
                return
            entry = models.get(stats_key)
            if not isinstance(entry, dict):
                entry = self._pack_aux_stats()
                models[stats_key] = entry
            ev_map = entry.get("ev")
            if not isinstance(ev_map, dict):
                ev_map = {}
                entry["ev"] = ev_map
            ev_map[board_key] = dict(result)
            save_aux_stats_store(store)

    def _record_eval_result(self, result: dict[str, Any]) -> None:
        copied = dict(result)
        copied["model_episode"] = int(self.episode_counter)
        copied["model_updates"] = int(getattr(self.agent, "total_updates", 0)) if self.mode != "smart" else 0
        board_size = int(copied.get("board_size", self.game.board_size))
        self.last_eval_result = copied
        self.board_eval_results[board_size] = dict(copied)
        self._persist_active_eval_result(copied)

    def _reset_aux_stats(self) -> None:
        self.best_score = 0
        self.board_best_scores = {int(self.game.board_size): 0}
        self.board_histories = {int(self.game.board_size): []}
        self.episode_counter = 0
        self.fitness_ema = 0.0
        self._select_board_history()
        self._reset_decision_stats()
        self.last_death_snapshot = None
        self.board_eval_results = {}
        self.last_eval_result = None

    def _wait_for_in_flight_save(self) -> None:
        fut = self._save_future
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=10.0)
            except Exception:
                pass

    def _save_state(self) -> None:
        self._pending_save = False
        self._next_save_at = 0.0
        self._wait_for_in_flight_save()
        self._save_active_context()
        payloads = self._capture_save_payloads()
        if payloads is None:
            return
        self._write_save_payloads(*payloads, write_context=False)
        self._pending_save = False
        self._next_save_at = 0.0

    def _clear_aux_stats_json(self) -> None:
        clear_aux_stats_store()

    def _capture_save_payloads(self) -> tuple[Path, dict[str, object], str, dict[str, object]] | None:
        if not self.persistence_enabled:
            return None
        checkpoint_path = self._checkpoint_path()
        checkpoint_payload = self.agent.export_checkpoint()
        # Вшиваем подпись архитектуры в чекпоинт
        checkpoint_payload["arch_signature"] = arch_signature_for_agent(self.agent_kind)
        aux_payload = self._aux_stats_payload()
        return checkpoint_path, checkpoint_payload, self._active_aux_stats_key(), aux_payload

    def _write_save_payloads(
        self,
        checkpoint_path: Path,
        checkpoint_payload: dict[str, object],
        checkpoint_key: str,
        aux_payload: dict[str, object],
        *,
        agent_kind: str | None = None,
        mode: str | None = None,
        write_context: bool = True,
    ) -> None:
        with self._storage_io_lock:
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            if write_context:
                self._save_active_context()
            target_agent_kind = self.agent_kind if agent_kind is None else agent_kind
            target_mode = self.mode if mode is None else mode
            tmp_ckpt = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            for attempt in range(4):
                try:
                    torch.save(checkpoint_payload, tmp_ckpt)
                    tmp_ckpt.replace(checkpoint_path)
                    break
                except OSError:
                    if attempt == 3:
                        torch.save(checkpoint_payload, checkpoint_path)
                    else:
                        time.sleep(0.03)
            store = load_aux_stats_store()
            models = store.setdefault("models", {})
            if isinstance(models, dict):
                models[checkpoint_key] = aux_payload
                keep_keys = {
                    checkpoint_key,
                    checkpoint_path.stem,
                    self._active_aux_stats_key(),
                }
                # Сохраняем слоты статистики для ВСЕХ существующих файлов весов (dqn + ppo),
                # чтобы переключение между вариантами не теряло историю и флаг Мульти-поле.
                for native_kind in AGENT_KINDS:
                    keep_keys.add(model_stats_key(native_kind))
                    keep_keys.add(self._checkpoint_path(native_kind).stem)
                    for item in list_weight_files(RUNTIME_DIR, native_kind):
                        keep_keys.add(Path(str(item["name"])).stem)
                prune_model_stats_store(models, keep_keys=keep_keys, smart_limit=3)
            save_aux_stats_store(store)

    def _delete_active_model_storage(self) -> None:
        self._wait_for_in_flight_save()
        checkpoint_path = self._checkpoint_path()
        with self._storage_io_lock:
            try:
                checkpoint_path.unlink(missing_ok=True)
            except OSError:
                pass
            store = load_aux_stats_store()
            models = store.get("models", {})
            if isinstance(models, dict):
                drop_keys = {
                    self._active_aux_stats_key(),
                    checkpoint_path.stem,
                }
                if checkpoint_path.name == default_checkpoint_name(self.agent_kind):
                    drop_keys.add(model_stats_key(self.agent_kind))
                for key in drop_keys:
                    models.pop(key, None)
            save_aux_stats_store(store)
        self._invalidate_weights_cache(self.agent_kind)

    def _schedule_save(self, *, urgent: bool = False) -> None:
        if self.persistence_enabled:
            self._pending_save = True
            if urgent:
                self._next_save_at = 0.0
            elif self._next_save_at <= 0:
                self._next_save_at = time.perf_counter() + SAVE_THROTTLE_SECONDS

    def _submit_save_payloads(
        self,
        payloads: tuple[Path, dict[str, object], str, dict[str, object]],
        *,
        agent_kind: str | None = None,
        mode: str | None = None,
        write_context: bool = True,
    ) -> None:
        def _bg_save() -> None:
            try:
                self._write_save_payloads(
                    *payloads,
                    agent_kind=agent_kind,
                    mode=mode,
                    write_context=write_context,
                )
            finally:
                self._save_in_flight = False

        try:
            self._save_future = self._save_executor.submit(_bg_save)
        except RuntimeError:
            self._save_in_flight = False
            self._write_save_payloads(
                *payloads,
                agent_kind=agent_kind,
                mode=mode,
                write_context=write_context,
            )

    def _flush_ppo_save_from_worker(self, agent_ref: DQNAgent | PPOAgent | None) -> bool:
        """Безопасное сохранение PPO из ppo_thread между optimize() без блокировки _simulation_loop."""
        if not self.persistence_enabled or not isinstance(agent_ref, PPOAgent):
            return False
        if not self._pending_save or self._save_in_flight:
            return False
        now = time.perf_counter()
        if self._next_save_at > 0 and now < self._next_save_at:
            return False

        # Снимаем веса/оптимизатор вне self.lock (в этом потоке optimize() сейчас не идёт)
        checkpoint_payload = agent_ref.export_checkpoint()
        checkpoint_payload["arch_signature"] = PPO_ARCH_SIGNATURE

        with self.lock:
            if (
                not self.persistence_enabled
                or not self._pending_save
                or self._save_in_flight
                or self.agent is not agent_ref
                or self.agent_kind != "ppo"
            ):
                return False
            self._pending_save = False
            self._next_save_at = 0.0
            payloads = (
                self._checkpoint_path(),
                checkpoint_payload,
                self._active_aux_stats_key(),
                self._aux_stats_payload(),
            )
            self._save_in_flight = True

        self._submit_save_payloads(payloads)
        return True

    def _flush_pending_save(self) -> bool:
        with self.lock:
            if not self._pending_save or self._save_in_flight:
                return False
            # Во время активного обучения PPO сохранения снимает ppo_thread между optimize()
            if self.running and self.training and self.agent_kind == "ppo":
                return False
            now = time.perf_counter()
            if self._next_save_at > 0 and now < self._next_save_at:
                return False
            self._pending_save = False
            self._next_save_at = 0.0
            payloads = self._capture_save_payloads()
            if payloads is None:
                return False
            self._save_in_flight = True

        self._submit_save_payloads(payloads)
        return True

    def _load_state(self, *, force_cpu: bool) -> bool:
        checkpoint_path = self._checkpoint_path()
        if not checkpoint_path.exists():
            return False

        try:
            payload = torch.load(checkpoint_path, map_location="cpu")

            # Проверяем совместимость архитектуры по сигнатуре и составу PPO-сигналов
            if not is_checkpoint_payload_compatible(payload, self.agent_kind):
                # Архитектура изменилась, игнорируем старые веса
                return False

            self._swap_device("cpu", payload)
            stats_store = load_aux_stats_store()
            stats_models = stats_store.get("models", {}) if isinstance(stats_store, dict) else {}
            stats_payload = None
            if isinstance(stats_models, dict):
                stats_payload = stats_models.get(self._active_aux_stats_key())
                if not isinstance(stats_payload, dict):
                    stats_payload = stats_models.get(self._checkpoint_path().stem)
                if not isinstance(stats_payload, dict):
                    stats_payload = stats_models.get(model_stats_key(self.agent_kind))
            
            if isinstance(stats_payload, dict):
                self._load_aux_stats_payload(stats_payload, checkpoint_loaded=True)
            else:
                self._reset_aux_stats()

            self.last_state = self._current_observation()
            _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)
            self._sync_network_source()
            return True
        except Exception:
            self.device_mode = "cpu"
            self.device, self.device_kind, self.device_details = resolve_device(self.device_mode)
            self.device_label = self.device_kind
            self.agent = self._create_native_agent(self.agent_kind)
            self._store_active_agent_slot()
            self.board_best_scores = {int(self.game.board_size): 0}
            self.board_histories = {int(self.game.board_size): []}
            self.best_score = 0
            self._select_board_history()
            self._reset_environment_state()
            self._sync_network_source()
            return False

    def _swap_device(self, mode: str, checkpoint_payload: dict[str, object] | None = None) -> None:
        desired_mode = "cpu"
        self.device_mode = desired_mode
        self.device, self.device_kind, self.device_details = resolve_device(desired_mode)
        self.device_label = self.device_kind
        if checkpoint_payload is None:
            self.agent.move_to_device(self.device)
        else:
            self.agent = self._create_native_agent(self.agent_kind)
            self.agent.import_checkpoint(checkpoint_payload)
            self._reset_training_runner()
        self._store_active_agent_slot(loaded_checkpoint=checkpoint_payload is not None)
        self._sync_network_source()

    def _set_device_mode(self, mode: str) -> tuple[bool, str]:
        if mode != "cpu":
            return False, "Unknown device mode"
        if mode == self.device_mode:
            return True, "ok"
        self._swap_device(mode)
        _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)
        return True, "ok"

    def _set_agent_kind(self, agent_kind: str) -> tuple[bool, str]:
        if agent_kind not in AGENT_KINDS:
            return False, "Unknown agent kind"
        if agent_kind == self.agent_kind:
            was_smart_mode = self.mode == "smart"
            if was_smart_mode:
                self._cancel_greedy_eval(clear_result=True)
            self.mode = "ai"
            self.training = False
            self.running = False
            self._sync_torch_threads()
            self._sync_network_source()
            if was_smart_mode:
                current_board_size = self.game.board_size
                self.game = SnakeEnv(board_size=current_board_size)
                if not self._load_active_aux_stats():
                    self._reset_aux_stats()
                self.fitness_ema = 0.0
                self._reset_environment_state()
            return True, "ok"

        self._cancel_greedy_eval(clear_result=True)
        current_board_size = self.game.board_size
        self._sync_board_best_score()
        self._sync_board_history()
        self._store_active_agent_slot()
        if self.mode != "smart":
            prev_agent_kind = self.agent_kind
            prev_mode = self.mode
            self._pending_save = False
            self._next_save_at = 0.0
            payloads = self._capture_save_payloads()
            if payloads is not None:
                self._save_in_flight = True
                self._submit_save_payloads(
                    payloads,
                    agent_kind=prev_agent_kind,
                    mode=prev_mode,
                    write_context=False,
                )
        self.agent_kind = agent_kind
        self._sync_torch_threads()
        key = self._agent_cache_key(self.agent_kind)
        loaded = False
        with self.agent_slot_lock:
            slot = self.agent_slots.get(key)
            if slot and slot.ready and slot.agent is not None:
                self.agent = slot.agent
                loaded = slot.loaded_checkpoint
            else:
                self.agent = self._create_native_agent(self.agent_kind)
                try:
                    loaded = self._load_agent_checkpoint_into(self.agent, self.agent_kind)
                    error = ""
                except Exception as exc:
                    loaded = False
                    error = str(exc)
                self.agent_slots[key] = AgentSlot(
                    agent=self.agent,
                    ready=True,
                    loading=False,
                    error=error,
                    loaded_checkpoint=loaded,
                )

        self.game = SnakeEnv(board_size=current_board_size)
        self._select_board_best_score(current_board_size)
        self._select_board_history(current_board_size)
        stats_store = load_aux_stats_store()
        stats_models = stats_store.get("models", {}) if isinstance(stats_store, dict) else {}
        stats_payload = None
        if isinstance(stats_models, dict):
            active_ckpt = self._checkpoint_path(self.agent_kind)
            stats_payload = stats_models.get(active_ckpt.stem)
            if not isinstance(stats_payload, dict) and active_ckpt.name == default_checkpoint_name(self.agent_kind):
                stats_payload = stats_models.get(model_stats_key(self.agent_kind))
        if isinstance(stats_payload, dict):
            self._load_aux_stats_payload(stats_payload, checkpoint_loaded=loaded)
        else:
            self._reset_aux_stats()

        self._reset_training_runner(current_board_size)
        self.mode = "ai"
        self.training = False
        self.running = False
        self._sync_network_source()
        self.fitness_ema = 0.0
        self._reset_environment_state()
        return True, "ok"

    def _load_weight_file_for_active_agent(
        self,
        target_filename: str,
        *,
        stats_store: dict[str, Any] | None = None,
    ) -> None:
        self._cancel_greedy_eval(clear_result=True)
        current_board_size = int(self.game.board_size)
        self.active_weight_files[self.agent_kind] = target_filename
        target_ckpt = self._checkpoint_path(self.agent_kind)
        loaded = False
        if self.agent_kind == "ppo" and isinstance(self.agent, PPOAgent) and target_ckpt.exists():
            try:
                loaded = self._load_agent_checkpoint_into(self.agent, self.agent_kind, target_ckpt)
            except Exception:
                loaded = False
        if not loaded:
            self.agent = self._create_native_agent(self.agent_kind)
            try:
                loaded = self._load_agent_checkpoint_into(self.agent, self.agent_kind, target_ckpt)
            except Exception:
                loaded = False
        self._store_active_agent_slot(loaded_checkpoint=loaded)

        active_store = stats_store if isinstance(stats_store, dict) else load_aux_stats_store()
        stats_models = active_store.get("models", {}) if isinstance(active_store, dict) else {}
        stats_payload = None
        if isinstance(stats_models, dict):
            ckpt_path = self._checkpoint_path(self.agent_kind)
            stats_payload = stats_models.get(ckpt_path.stem)
            if not isinstance(stats_payload, dict) and ckpt_path.name == default_checkpoint_name(self.agent_kind):
                stats_payload = stats_models.get(model_stats_key(self.agent_kind))
        if isinstance(stats_payload, dict):
            self._load_aux_stats_payload(stats_payload, checkpoint_loaded=loaded)
        else:
            self._reset_aux_stats()

        self._reset_decision_stats() if not isinstance(stats_payload, dict) else None
        self.game = SnakeEnv(board_size=current_board_size)
        self._select_board_best_score(current_board_size)
        self._select_board_history(current_board_size)
        self._select_board_eval_result(current_board_size)
        self._reset_training_runner(current_board_size)
        self.mode = "ai"
        self.training = False
        self.running = False
        self.fitness_ema = 0.0
        self._sync_network_source()
        self._reset_environment_state()
        self._invalidate_weights_cache(self.agent_kind)

    def _set_weight_file(self, filename: str) -> tuple[bool, str]:
        if self.mode == "smart":
            return False, "В режиме Zmey-smart используется модель .h5"
        target_name = str(filename or "").strip()
        if not is_valid_checkpoint_filename(self.agent_kind, target_name):
            return False, "Некорректный файл весов"
        if target_name != default_checkpoint_name(self.agent_kind) and not (RUNTIME_DIR / target_name).exists():
            return False, "Файл весов не найден"
        if target_name == self._checkpoint_path().name:
            return True, "ok"
        self._save_state()
        self._load_weight_file_for_active_agent(target_name)
        return True, "ok"

    def _create_weight_file(
        self,
        raw_name: str,
        *,
        copy_current: bool = False,
        source_filename: str | None = None,
        multiboard: bool | None = None,
    ) -> tuple[bool, str]:
        if self.mode == "smart":
            return False, "В режиме Zmey-smart используется модель .h5"
        new_filename = checkpoint_filename_for_slug(self.agent_kind, raw_name)
        if new_filename is None:
            return False, "Введите корректное имя файла"
        target_path = RUNTIME_DIR / new_filename
        if target_path.exists() or new_filename == self._checkpoint_path().name:
            return False, "Файл весов с таким именем уже существует"

        source_name = str(source_filename or "").strip()
        if copy_current and source_name and source_name != self._checkpoint_path().name:
            if not is_valid_checkpoint_filename(self.agent_kind, source_name):
                return False, "Некорректный исходный файл весов"
            source_path = RUNTIME_DIR / source_name
            if not source_path.exists() and source_name != default_checkpoint_name(self.agent_kind):
                return False, "Исходный файл весов не найден"
            self._save_state()
            with self._storage_io_lock:
                RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
                if source_path.exists():
                    shutil.copy2(source_path, target_path)
                store = load_aux_stats_store()
                models = store.get("models", {})
                if isinstance(models, dict):
                    src_stats = models.get(Path(source_name).stem)
                    if not isinstance(src_stats, dict) and source_name == default_checkpoint_name(self.agent_kind):
                        src_stats = models.get(model_stats_key(self.agent_kind))
                    new_stem = Path(new_filename).stem
                    if isinstance(src_stats, dict):
                        cloned_stats = json.loads(json.dumps(src_stats))
                        if self.agent_kind == "ppo" and multiboard is not None:
                            cloned_stats["mb"] = bool(multiboard)
                        models[new_stem] = cloned_stats
                        save_aux_stats_store(store)
                    elif self.agent_kind == "ppo" and multiboard is not None:
                        models[new_stem] = {"mb": bool(multiboard)}
                        save_aux_stats_store(store)
            self._load_weight_file_for_active_agent(new_filename, stats_store=store)
            if self.agent_kind == "ppo" and multiboard is not None and self.ppo_multiboard != bool(multiboard):
                self.ppo_multiboard = bool(multiboard)
                self._reset_training_runner(int(self.game.board_size))
            if not source_path.exists():
                self._save_state()
            self._invalidate_weights_cache(self.agent_kind)
            return True, "ok"

        self._save_state()
        self.active_weight_files[self.agent_kind] = new_filename
        self._cancel_greedy_eval(clear_result=False)
        self.running = False
        self.training = False
        self.mode = "ai"
        board_size = int(self.game.board_size)

        if not copy_current:
            self.agent = self._create_native_agent(self.agent_kind)
            self._store_active_agent_slot(loaded_checkpoint=False)
            self._reset_aux_stats()
            if self.agent_kind == "ppo" and multiboard is not None:
                self.ppo_multiboard = bool(multiboard)
            self._reset_training_runner(board_size)
            self._reset_environment_state()
        else:
            if isinstance(self.agent, PPOAgent):
                with self.agent_lock:
                    self.agent.clear_rollout()
            self._store_active_agent_slot(loaded_checkpoint=True)
            if self.agent_kind == "ppo" and multiboard is not None:
                self.ppo_multiboard = bool(multiboard)
            self._reset_training_runner(board_size)
            self._reset_environment_state()

        self._sync_network_source()
        self._save_state()
        self._invalidate_weights_cache(self.agent_kind)
        return True, "ok"

    def _rename_weight_file(self, old_filename: str, new_raw_name: str) -> tuple[bool, str]:
        if self.mode == "smart":
            return False, "В режиме Zmey-smart используется модель .h5"
        source_name = str(old_filename or "").strip()
        if not is_valid_checkpoint_filename(self.agent_kind, source_name):
            return False, "Некорректный исходный файл весов"
        default_name = default_checkpoint_name(self.agent_kind)
        if source_name == default_name:
            return False, "Базовый файл весов нельзя переименовать"

        new_filename = checkpoint_filename_for_slug(self.agent_kind, new_raw_name)
        if new_filename is None:
            return False, "Введите корректное имя файла"
        if new_filename == source_name:
            return True, "ok"

        source_path = RUNTIME_DIR / source_name
        target_path = RUNTIME_DIR / new_filename
        is_active = source_name == self._checkpoint_path().name
        if not is_active and not source_path.exists():
            return False, "Файл весов не найден"
        if target_path.exists() or new_filename == self._checkpoint_path().name:
            return False, "Файл весов с таким именем уже существует"

        self._cancel_greedy_eval(clear_result=False)
        self.running = False
        self.training = False
        if is_active:
            if self._pending_save or not source_path.exists():
                self._save_state()
            else:
                self._wait_for_in_flight_save()
        else:
            self._wait_for_in_flight_save()

        with self._storage_io_lock:
            if source_path.exists():
                source_path.replace(target_path)

            store = load_aux_stats_store()
            models = store.get("models", {})
            if isinstance(models, dict):
                old_key = Path(source_name).stem
                new_key = Path(new_filename).stem
                if old_key in models:
                    models[new_key] = models.pop(old_key)
                    save_aux_stats_store(store)

        if is_active:
            self.active_weight_files[self.agent_kind] = new_filename
            self._save_active_context()
        self._invalidate_weights_cache(self.agent_kind)
        return True, "ok"

    def _delete_weight_file(self, filename: str | None = None) -> tuple[bool, str]:
        if self.mode == "smart":
            return False, "В режиме Zmey-smart используется модель .h5"
        target_name = str(filename).strip() if filename else self._checkpoint_path().name
        if not is_valid_checkpoint_filename(self.agent_kind, target_name):
            return False, "Некорректный файл весов"
        default_name = default_checkpoint_name(self.agent_kind)
        if target_name == default_name:
            return False, "Базовый файл весов нельзя удалить"

        is_active = target_name == self._checkpoint_path().name
        if is_active:
            self._cancel_greedy_eval(clear_result=True)
            self.running = False
            self.training = False
        self._wait_for_in_flight_save()
        target_path = RUNTIME_DIR / target_name
        with self._storage_io_lock:
            try:
                target_path.unlink(missing_ok=True)
            except OSError:
                pass

            store = load_aux_stats_store()
            models = store.get("models", {})
            if isinstance(models, dict) and Path(target_name).stem in models:
                models.pop(Path(target_name).stem, None)
                save_aux_stats_store(store)
        self._invalidate_weights_cache(self.agent_kind)

        if is_active:
            self._load_weight_file_for_active_agent(default_name, stats_store=store)
        return True, "ok"

    def _set_ppo_multiboard(self, enabled: bool, *, filename: str | None = None) -> tuple[bool, str]:
        target_name = str(filename).strip() if filename else self._checkpoint_path("ppo").name
        if not is_valid_checkpoint_filename("ppo", target_name):
            return False, "Некорректный файл весов"
        active_ppo_name = self._checkpoint_path("ppo").name
        if target_name == active_ppo_name:
            if self.ppo_multiboard != enabled:
                self.ppo_multiboard = enabled
                if self.agent_kind == "ppo":
                    self._reset_training_runner(self.game.board_size)
                    if isinstance(self.agent, PPOAgent):
                        with self.agent_lock:
                            self.agent.clear_rollout()
                self._wait_for_in_flight_save()
                with self._storage_io_lock:
                    store = load_aux_stats_store()
                    models = store.get("models", {})
                    if isinstance(models, dict):
                        stem = Path(active_ppo_name).stem
                        entry = models.get(stem)
                        if not isinstance(entry, dict) and active_ppo_name == default_checkpoint_name("ppo"):
                            entry = models.get(model_stats_key("ppo"))
                        if isinstance(entry, dict):
                            entry["mb"] = bool(enabled)
                            save_aux_stats_store(store)
                self._invalidate_weights_cache("ppo")
                self._schedule_save(urgent=True)
            return True, "ok"

        default_ppo_name = default_checkpoint_name("ppo")
        if target_name != default_ppo_name and not (RUNTIME_DIR / target_name).exists():
            return False, "Файл весов не найден"
        self._wait_for_in_flight_save()
        with self._storage_io_lock:
            store = load_aux_stats_store()
            models = store.setdefault("models", {})
            if isinstance(models, dict):
                stem = Path(target_name).stem
                entry = models.get(stem)
                if not isinstance(entry, dict) and target_name == default_ppo_name:
                    legacy = models.get(model_stats_key("ppo"))
                    entry = legacy if isinstance(legacy, dict) else {}
                    models[stem] = entry
                if not isinstance(entry, dict):
                    entry = {}
                    models[stem] = entry
                entry["mb"] = bool(enabled)
                save_aux_stats_store(store)
        self._invalidate_weights_cache("ppo")
        return True, "ok"

    def _set_board_size(self, board_size: int) -> tuple[bool, str]:
        if board_size not in BOARD_SIZES:
            return False, "Invalid board size"
        if board_size == self.game.board_size:
            return True, "ok"
        self.running = False
        self._sync_board_best_score()
        self._sync_board_history()
        self.game = SnakeEnv(board_size=board_size)
        self._reset_training_runner(board_size)
        if isinstance(self.agent, PPOAgent):
            with self.agent_lock:
                self.agent.clear_rollout()
                self.agent.on_board_size_changed(board_size)
        self._cancel_greedy_eval(clear_result=True)
        self._select_board_best_score(board_size)
        self._select_board_history(board_size)
        self._select_board_eval_result(board_size)
        self._reset_environment_state()
        self._schedule_save(urgent=True)
        return True, "ok"

    def _cycle_board_size(self) -> tuple[bool, str]:
        self.running = False
        self._sync_board_best_score()
        self._sync_board_history()
        current = BOARD_SIZES.index(self.game.board_size)
        next_board_size = BOARD_SIZES[(current + 1) % len(BOARD_SIZES)]
        return self._set_board_size(next_board_size)

    def _build_ppo_network_payload(
        self,
        agent: PPOAgent,
        state: np.ndarray,
        ego_map: np.ndarray | None,
        global_signal_labels: list[str],
        expected_signal_count: int,
    ) -> dict[str, Any]:
        """Строит граф сети PPO через inference_net без удержания self.lock."""
        started_at = time.perf_counter()
        try:
            snapshot = agent.snapshot(state, ego_map=ego_map, use_inference_net=True)
            net = agent.inference_net
            net_h1 = int(getattr(net, "hidden1_size", HIDDEN_LAYER_1))
            net_h2 = int(getattr(net, "hidden2_size", HIDDEN_LAYER_2))
            input_values = np.asarray(snapshot.get("input", np.zeros(expected_signal_count)), dtype=np.float32)
            hidden1_values = np.asarray(snapshot.get("hidden1", np.zeros(net_h1)), dtype=np.float32)
            hidden2_values = np.asarray(snapshot.get("hidden2", np.zeros(net_h2)), dtype=np.float32)
            output_values = np.asarray(snapshot.get("output", np.zeros(len(MODEL_ACTION_LABELS))), dtype=np.float32)
            value_values = np.asarray(snapshot.get("value", np.array([], dtype=np.float32)), dtype=np.float32)

            input_hidden1_connections: list[dict[str, float | int]] = []
            hidden1_hidden2_connections: list[dict[str, float | int]] = []
            hidden2_output_connections: list[dict[str, float | int]] = []
            hidden2_value_connections: list[dict[str, float | int]] = []

            try:
                fast_w = agent.fast_graph_weights()
                if fast_w is not None:
                    w_h1_full, w_h1_h2, w_out, w_val = fast_w
                    w_in_h1 = w_h1_full[:, : len(input_values)]
                else:
                    with agent._inference_lock:
                        if hasattr(net, "fuse"):
                            w_in_h1 = net.fuse[0].weight.detach()[:, : len(input_values)].cpu().numpy().copy()
                            w_h1_h2 = net.actor[0].weight.detach().cpu().numpy().copy()
                            w_out = net.actor[2].weight.detach().cpu().numpy().copy()
                            w_val = net.critic[2].weight.detach().cpu().numpy().copy()
                        else:
                            w_in_h1 = (
                                net.hidden1_layer.weight.detach()[:, : len(input_values)].cpu().numpy().copy()
                                if hasattr(net, "hidden1_layer")
                                else None
                            )
                            w_h1_h2 = (
                                net.hidden2_layer.weight.detach().cpu().numpy().copy()
                                if (hasattr(net, "hidden1_layer") and hasattr(net, "hidden2_layer"))
                                else None
                            )
                            w_out = (
                                net.output.weight.detach().cpu().numpy().copy()
                                if hasattr(net, "output")
                                else None
                            )
                            w_val = (
                                net.value_head.weight.detach().cpu().numpy().copy()
                                if hasattr(net, "value_head")
                                else None
                            )

                if w_in_h1 is not None:
                    input_hidden1_connections = build_connection_payload(
                        input_values, hidden1_values, w_in_h1, len(input_values), 14, 48
                    )
                if w_h1_h2 is not None:
                    hidden1_hidden2_connections = build_connection_payload(
                        hidden1_values, hidden2_values, w_h1_h2, 14, 10, 90
                    )
                if w_out is not None:
                    hidden2_output_connections = build_connection_payload(
                        hidden2_values, output_values, w_out, 10, len(output_values), 30
                    )
                if w_val is not None:
                    val_source = np.asarray(snapshot.get("critic_hidden2", hidden2_values), dtype=np.float32)
                    hidden2_value_connections = build_connection_payload(
                        val_source, value_values, w_val, 10, len(value_values), 16
                    )
            except Exception as e:
                log_perf("network_payload_weight_error", 0.0, error=str(e))

            payload = {
                "global_signals": {
                    "labels": global_signal_labels,
                    "values": input_values.tolist(),
                },
                "ego_map": ego_map.tolist() if ego_map is not None else None,
                "hidden1": hidden1_values.tolist(),
                "hidden2": hidden2_values.tolist(),
                "output": output_values.tolist(),
                "value": value_values.tolist(),
                "connections": {
                    "global_hidden1": input_hidden1_connections,
                    "hidden1_hidden2": hidden1_hidden2_connections,
                    "hidden2_output": hidden2_output_connections,
                    "hidden2_value": hidden2_value_connections,
                },
            }
            self._network_payload_cache = payload
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            if elapsed_ms >= SLOW_NETWORK_MS:
                log_perf("slow_network_payload", elapsed_ms, cache=False, locked=False, dense=False)
            return payload
        except Exception as e:
            log_perf("network_payload_error", 0.0, error=str(e))
            return {
                "global_signals": {"labels": global_signal_labels, "values": []},
                "hidden1": [], "hidden2": [], "output": [], "value": [],
                "connections": {"global_hidden1": [], "hidden1_hidden2": [], "hidden2_output": [], "hidden2_value": []},
            }

    def _network_payload(self) -> dict[str, Any]:
        if self.mode == "smart":
            payload = build_smart_network_payload(self.smart_agent, self.game)
            self._network_payload_cache = payload
            return payload

        global_signal_labels = self._current_signal_labels()
        expected_signal_count = self._expected_state_size()
        self._ensure_runtime_consistency()
        if self.agent_kind == "ppo" and isinstance(self.agent, PPOAgent):
            return self._build_ppo_network_payload(
                self.agent,
                self.last_state.copy(),
                self.game.get_egocentric_map().copy(),
                global_signal_labels,
                expected_signal_count,
            )

        started_at = time.perf_counter()
        cache_used = False
        use_ppo_inference = False
        acquired_agent_lock = False
        if not use_ppo_inference:
            acquired_agent_lock = self.agent_lock.acquire(timeout=0.02 if self.running else -1)
            if not acquired_agent_lock:
                output_values = np.asarray(self.last_q_values, dtype=np.float32)
                if self._network_payload_cache is not None:
                    cache_used = True
                    cached = dict(self._network_payload_cache)
                    cached["output"] = output_values.tolist()
                    cached["global_signals"]["values"] = self.last_state.tolist()
                    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                    if elapsed_ms >= SLOW_NETWORK_MS:
                        log_perf("slow_network_payload", elapsed_ms, cache=cache_used, locked=False)
                    return cached

                net_h1 = int(getattr(self.agent.online_net, "hidden1_size", HIDDEN_LAYER_1))
                net_h2 = int(getattr(self.agent.online_net, "hidden2_size", HIDDEN_LAYER_2))
                payload = {
                    "global_signals": {
                        "labels": global_signal_labels,
                        "values": self.last_state.tolist(),
                    },
                    "hidden1": [0.0] * net_h1,
                    "hidden2": [0.0] * net_h2,
                    "output": output_values.tolist(),
                    "value": [],
                    "connections": {
                        "global_hidden1": [],
                        "hidden1_hidden2": [],
                        "hidden2_output": [],
                        "hidden2_value": [],
                    },
                }
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                if elapsed_ms >= SLOW_NETWORK_MS:
                    log_perf("slow_network_payload", elapsed_ms, cache=cache_used, locked=False)
                return payload

        try:
            ego_map = self.game.get_egocentric_map() if use_ppo_inference else None
            if use_ppo_inference:
                snapshot = self.agent.snapshot(self.last_state, ego_map=ego_map, use_inference_net=True)
                net = self.agent.inference_net
            else:
                snapshot = self.agent.snapshot(self.last_state)
                net = self.agent.online_net
            net_h1 = int(getattr(net, "hidden1_size", HIDDEN_LAYER_1))
            net_h2 = int(getattr(net, "hidden2_size", HIDDEN_LAYER_2))
            input_values = np.asarray(snapshot.get("input", np.zeros(expected_signal_count)), dtype=np.float32)
            hidden1_values = np.asarray(snapshot.get("hidden1", np.zeros(net_h1)), dtype=np.float32)
            hidden2_values = np.asarray(snapshot.get("hidden2", np.zeros(net_h2)), dtype=np.float32)
            output_values = np.asarray(snapshot.get("output", np.zeros(len(MODEL_ACTION_LABELS))), dtype=np.float32)
            value_values = np.asarray(snapshot.get("value", np.array([], dtype=np.float32)), dtype=np.float32)

            input_hidden1_connections = []
            hidden1_hidden2_connections = []
            hidden2_output_connections = []
            hidden2_value_connections = []

            try:
                weight_ctx = self.agent._inference_lock if use_ppo_inference else None
                if weight_ctx is not None:
                    weight_ctx.acquire()
                try:
                    if hasattr(net, 'hidden1_layer'):
                        if hasattr(net, 'input_layer'):
                            w_in = net.input_layer.weight.detach()
                            w_h1 = net.hidden1_layer.weight.detach()
                            w_in_h1 = (w_h1 @ w_in).cpu().numpy()
                        else:
                            w_in_h1 = net.hidden1_layer.weight.detach()[:, :len(input_values)].cpu().numpy()

                        input_hidden1_connections = build_connection_payload(
                            input_values, hidden1_values, w_in_h1,
                            len(input_values), 14, 48
                        )

                    # hidden1 -> hidden2: используется вес именно hidden2_layer (H2, H1)
                    if hasattr(net, 'hidden1_layer') and hasattr(net, 'hidden2_layer'):
                        w_h1_h2 = net.hidden2_layer.weight.detach().cpu().numpy()
                        hidden1_hidden2_connections = build_connection_payload(
                            hidden1_values, hidden2_values, w_h1_h2,
                            14, 10, 90
                        )

                    w_out = None
                    if hasattr(net, 'advantage_head'):
                        w_out = net.advantage_head.weight.detach().cpu().numpy()
                    elif hasattr(net, 'output'):
                        w_out = net.output.weight.detach().cpu().numpy()

                    if w_out is not None:
                        hidden2_output_connections = build_connection_payload(
                            hidden2_values, output_values, w_out,
                            10, len(output_values), 30
                        )

                    if hasattr(net, 'value_head'):
                        w_val = net.value_head.weight.detach().cpu().numpy()
                        val_source = np.asarray(snapshot.get("critic_hidden2", hidden2_values), dtype=np.float32)
                        hidden2_value_connections = build_connection_payload(
                            val_source, value_values, w_val,
                            10, len(value_values), 16
                        )
                finally:
                    if weight_ctx is not None:
                        weight_ctx.release()
            except Exception as e:
                log_perf("network_payload_weight_error", 0.0, error=str(e))

            payload = {
                "global_signals": {
                    "labels": global_signal_labels,
                    "values": input_values.tolist(),
                },
                "ego_map": ego_map.tolist() if ego_map is not None else None,
                "hidden1": hidden1_values.tolist(),
                "hidden2": hidden2_values.tolist(),
                "output": output_values.tolist(),
                "value": value_values.tolist(),
                "connections": {
                    "global_hidden1": input_hidden1_connections,
                    "hidden1_hidden2": hidden1_hidden2_connections,
                    "hidden2_output": hidden2_output_connections,
                    "hidden2_value": hidden2_value_connections,
                },
            }
            self._network_payload_cache = payload
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            if elapsed_ms >= SLOW_NETWORK_MS:
                log_perf("slow_network_payload", elapsed_ms, cache=cache_used, locked=True, dense=False)
            return payload
        except Exception as e:
            log_perf("network_payload_error", 0.0, error=str(e))
            return {
                "global_signals": {"labels": global_signal_labels, "values": []},
                "hidden1": [], "hidden2": [], "output": [], "value": [],
                "connections": {"global_hidden1": [], "hidden1_hidden2": [], "hidden2_output": [], "hidden2_value": []},
            }
        finally:
            if acquired_agent_lock:
                self.agent_lock.release()

    def _cached_state_snapshot(
        self,
        include_network: bool,
        include_details: bool,
        include_weights: bool = True,
    ) -> dict[str, Any] | None:
        cached = self._snapshot_cache.get((include_network, include_details, include_weights))
        if cached is None and not include_weights:
            cached = self._snapshot_cache.get((include_network, include_details, True))
        if cached is None and not include_network:
            cached = self._snapshot_cache.get((False, True, include_weights)) or (
                self._snapshot_cache.get((False, True, True)) if not include_weights else None
            )
        if cached is None:
            w_keys = (include_weights, True) if not include_weights else (True,)
            for w_flag in w_keys:
                cached = self._snapshot_cache.get((True, True, w_flag)) or self._snapshot_cache.get((True, False, w_flag))
                if cached is not None:
                    break
        if cached is None:
            return None
        payload = dict(cached)
        if not include_network:
            payload["network"] = None
        if not include_details:
            for key in (
                "reward_rules",
                "observation", "global_signals", "last_death_snapshot", "decision_stats", "history",
            ):
                payload.pop(key, None)
        if not include_weights and isinstance(payload.get("weights"), dict) and "files" in payload["weights"]:
            payload["weights"] = {k: v for k, v in payload["weights"].items() if k != "files"}
        payload["backend_busy"] = True
        return payload

    def _stats_payload(self) -> dict[str, Any]:
        best_fitness = 0.0
        if self.mode != "smart":
            raw_best_fitness = float(getattr(self.agent, "best_fitness", 0.0))
            best_fitness = raw_best_fitness if np.isfinite(raw_best_fitness) else 0.0
        score_window_size = average_score_window(max(self.episode_counter, len(self.history)), len(self.history))
        recent_scores = [float(item.score) for item in self.history[-score_window_size:]] if score_window_size else []
        average_score_100 = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
        is_dqn = self.agent_kind == "dqn" and self.mode != "smart"
        is_ppo = self.agent_kind == "ppo" and self.mode != "smart"
        replay_buffer = getattr(self.agent, "replay_buffer", None)
        if is_dqn:
            buffer_size = len(replay_buffer) if replay_buffer is not None else 0
            buffer_capacity = 0
        elif is_ppo:
            buffer_size = int(getattr(self.agent, "rollout_buffer_len", 0))
            buffer_capacity = int(getattr(self.agent, "rollout_capacity", 0))
        else:
            buffer_size = 0
            buffer_capacity = 0

        ppo_envs = int(getattr(self.training_runner, "num_envs", 0)) if (is_ppo and self.training_runner is not None) else 0
        return {
            "episode": self.episode_counter,
            "best_score": self.best_score,
            "average_score_100": average_score_100,
            "average_score_window": len(recent_scores),
            "reward": self.live_reward,
            "fitness": self.fitness_ema,
            "mutation": 0.0,
            "generation": 0,
            "individual": int(self.training_display_index + 1) if (is_ppo and self.training) else 1,
            "population": ppo_envs,
            "victory_archive": 0,
            "best_fitness": best_fitness,
            "avg_fitness": 0.0,
            "alive": 1 if (self.training and is_dqn) else (ppo_envs if (self.training and is_ppo) else 0),
            "completed": 0,
            "leader": 1 if (self.training and is_dqn) else ((self.training_display_index + 1) if (self.training and is_ppo) else 0),
            "epsilon": float(getattr(self.agent, "epsilon", 0.0)) if is_dqn else 0.0,
            "buffer": buffer_size,
            "rollout_capacity": buffer_capacity,
            "value_estimate": float(getattr(self.agent, "last_value", 0.0)) if is_ppo else 0.0,
            "entropy": float(getattr(self.agent, "last_entropy", 0.0)) if is_ppo else 0.0,
            "best_fill_ratio": float(getattr(self.agent, "best_fill_ratio", 0.0)) if is_ppo else 0.0,
            "global_best_fill": float(self.agent._global_best_fill()) if (is_ppo and isinstance(self.agent, PPOAgent)) else 0.0,
            "polish_readiness_fill": float(self.agent.polish_readiness_fill()) if (is_ppo and isinstance(self.agent, PPOAgent)) else 0.0,
            "polish_waiting_board": int(self.agent.polish_readiness_status()[1] or 0) if (is_ppo and isinstance(self.agent, PPOAgent)) else 0,
            "training_stage": str(getattr(self.agent, "training_stage", "ppo")) if is_ppo else "dqn",
            "sac_polish_mode": bool(getattr(self.agent, "sac_polish_active", False)) if is_ppo else False,
            "polish_no2a": bool(getattr(self.agent, "polish_no2a", False)) if is_ppo else False,
            "polish_mode": bool(getattr(self.agent, "polish_mode", False)) if is_ppo else False,
            "polish_updates": int(getattr(self.agent, "polish_updates", 0)) if is_ppo else 0,
            "polish_start_updates": int(getattr(self.agent, "polish_start_updates", 0)) if is_ppo else 0,
            "polish_duration_updates": int(PPO_POLISH_DURATION_UPDATES) if is_ppo else 0,
            "polish_min_fill": float(getattr(self.agent, "polish_min_fill", 0.0)) if is_ppo else 0.0,
            "ppo_lr": float(self.agent._current_lr()) if (is_ppo and isinstance(self.agent, PPOAgent)) else 0.0,
            "eval_running": bool(self._eval_running),
            "eval_progress": (
                dict(self._eval_progress)
                if (
                    self._eval_running
                    and isinstance(self._eval_progress, dict)
                    and self._eval_progress.get("agent_kind") == self._active_eval_kind()
                    and int(self._eval_progress.get("board_size", 0)) == int(self.game.board_size)
                )
                else None
            ),
            "last_eval_result": (
                dict(self.last_eval_result)
                if (
                    isinstance(self.last_eval_result, dict)
                    and self.last_eval_result.get("agent_kind") == self._active_eval_kind()
                    and int(self.last_eval_result.get("board_size", 0)) == int(self.game.board_size)
                )
                else None
            ),
            "loss": float(getattr(self.agent, "last_loss", 0.0)) if (is_dqn or is_ppo) else 0.0,
            "updates": int(getattr(self.agent, "total_updates", 0)) if (is_dqn or is_ppo) else 0,
            "steps": self.game.step_count,
            "hunger_steps": max(0, int(self.game.steps_without_food)),
            "hunger_budget": safe_hunger_budget_for(self.game.score, self.game.board_size),
            "hunger_ratio": min(
                1.0,
                float(max(0, int(self.game.steps_without_food)))
                / max(1.0, safe_hunger_budget_for(self.game.score, self.game.board_size)),
            ),
            "max_hunger_steps": max(0, int(self.game.max_steps_without_food)),
        }

    def _frame_payload_unlocked(self) -> dict[str, Any]:
        # Кэшируем tolist() один раз для q_values
        q_values_list = self.last_q_values.tolist()
        # Кэшируем snake как tuple для быстрого копирования
        snake_tuple = tuple(self.game.snake)
        food_tuple = self.game.food
        trail_tuple = tuple(self.game.eaten_food_trail)
        
        return {
            "device_kind": self.device_kind,
            "device_label": self.device_label,
            "device_mode": self.device_mode,
            "agent_kind": self.agent_kind,
            "network_source": self.network_source,
            "boot_id": self.boot_id,
            "restart_pending": self.restart_pending,
            "frame_id": self.frame_id,
            "running": self.running,
            "training": self.training,
            "mode": self.mode,
            "speed": self.speed,
            "visual_speed": self._visual_speed(),
            "ppo_multiboard": self.ppo_multiboard,
            "ppo_multiboard_summary": self._ppo_multiboard_summary(),
            "weights": self._weights_header_payload(),
            "last_action": self.last_action,
            "last_action_random": self.last_action_random,
            "last_greedy_action": self.last_greedy_action,
            "last_reason": self.last_reason,
            "last_outcome_reason": self.last_outcome_reason,
            "last_penalty_reasons": list(self.last_penalty_reasons),
            "game": {
                "size": self.game.board_size,
                "score": self.game.score,
                "step_count": self.game.step_count,
                "direction": self.game.direction,
                "snake": [{"x": x, "y": y} for x, y in snake_tuple],
                "food": {"x": food_tuple[0], "y": food_tuple[1]},
                "eaten_food_trail": [{"x": x, "y": y} for x, y in trail_tuple],
            },
            "stats": self._stats_payload(),
            "action_scores": q_values_list,
            "q_values": q_values_list,
        }

    def _update_frame_cache(self) -> None:
        self.frame_id += 1
        self._snapshot_cache.clear()
        payload = self._frame_payload_unlocked()
        encoded = _encode_frame_json(payload)
        self._frame_cache = payload
        self._last_frame_payload = dict(payload)
        self._frame_json_bytes = encoded
        with self._frame_cond:
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def frame_json_bytes(self) -> bytes:
        data = self._frame_json_bytes
        if data and data != b"{}":
            return data
        return _encode_frame_json(self.frame_snapshot())

    def wait_next_frame_bytes(self, last_seq: int, timeout: float = 0.25) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq <= last_seq and not self.stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            if self._frame_seq > last_seq:
                return self._frame_seq, self._frame_json_bytes
            return self._frame_seq, None

    def frame_snapshot(self) -> dict[str, Any]:
        if self._frame_cache is not None:
            return dict(self._frame_cache)
        acquired = self.lock.acquire(timeout=0.004)
        if not acquired:
            if self._last_frame_payload is not None:
                return dict(self._last_frame_payload)
            return {
                "boot_id": self.boot_id,
                "frame_id": self.frame_id,
                "backend_busy": True,
                "running": self.running,
                "training": self.training,
                "mode": self.mode,
                "speed": self.speed,
                "speed_preset": dict(self._speed_preset()),
                "visual_speed": self._visual_speed(),
                "game": {
                    "size": self.game.board_size,
                    "score": self.game.score,
                    "step_count": self.game.step_count,
                    "direction": self.game.direction,
                    "snake": [{"x": x, "y": y} for x, y in self.game.snake],
                    "food": {"x": self.game.food[0], "y": self.game.food[1]},
                    "eaten_food_trail": [{"x": x, "y": y} for x, y in self.game.eaten_food_trail],
                },
                "stats": self._stats_payload(),
                "action_scores": self.last_q_values.tolist(),
                "q_values": self.last_q_values.tolist(),
                "reason_labels": dict(REASON_LABELS),
                "signal_labels": dict(SIGNAL_LABELS),
                "terminal_reasons": list(TERMINAL_REASONS),
            }
        try:
            payload = self._frame_payload_unlocked()
            self._frame_cache = payload
            self._last_frame_payload = dict(payload)
            return payload
        finally:
            if acquired:
                self.lock.release()

    def _busy_state_snapshot(self) -> dict[str, Any]:
        # Мгновенный возврат последнего кэша без пересборки payload и tolist()
        base = self._last_frame_payload or self._frame_cache
        if base is not None:
            payload = dict(base)
            payload["backend_busy"] = True
            return payload
        return {
            "boot_id": self.boot_id,
            "frame_id": self.frame_id, "backend_busy": True, "running": self.running,
            "training": self.training, "mode": self.mode, "speed": self.speed,
            "game": {"size": self.game.board_size, "score": self.game.score, "step_count": self.game.step_count},
            "stats": self._stats_payload(),
        }

    def state_snapshot(
        self,
        *,
        include_network: bool = True,
        include_details: bool = True,
        include_weights: bool = True,
    ) -> dict[str, Any]:
        started_at = time.perf_counter()
        cache_used = False
        acquired = self.lock.acquire(timeout=0.025 if self.running else -1)
        if not acquired:
            cached = self._cached_state_snapshot(include_network, include_details, include_weights)
            if cached is not None:
                cache_used = True
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                if elapsed_ms >= SLOW_API_MS:
                    log_perf("slow_state_snapshot", elapsed_ms, cache=cache_used, network=include_network, details=include_details, running=self.running, training=self.training)
                return cached
            if self.running or self.training:
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                if elapsed_ms >= SLOW_API_MS:
                    log_perf("busy_state_snapshot", elapsed_ms, network=include_network, details=include_details, running=self.running, training=self.training)
                return self._busy_state_snapshot()
            self.lock.acquire()
            acquired = True
        deferred_ppo_network: tuple[PPOAgent, np.ndarray, np.ndarray, list[str], int] | None = None
        snapshot_frame_id = -1
        try:
            # Under lock, check if we already have this snapshot cached for the current frame
            cached = self._snapshot_cache.get((include_network, include_details, include_weights))
            if cached is not None:
                cache_used = True
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                if elapsed_ms >= SLOW_API_MS:
                    log_perf("slow_state_snapshot", elapsed_ms, cache=cache_used, network=include_network, details=include_details, running=self.running, training=self.training)
                return dict(cached)

            self._ensure_runtime_consistency()
            self._sync_network_source()
            is_smart_mode = self.mode == "smart"
            snapshot_frame_id = self.frame_id
            if include_network and not is_smart_mode and self.agent_kind == "ppo" and isinstance(self.agent, PPOAgent):
                deferred_ppo_network = (
                    self.agent,
                    self.last_state.copy(),
                    self.game.get_egocentric_map().copy(),
                    self._current_signal_labels(),
                    self._expected_state_size(),
                )
                network_payload = None
            else:
                network_payload = self._network_payload() if include_network else None
            payload = {
                "device_kind": self.device_kind,
                "device_label": self.device_label,
                "device_details": self.device_details,
                "device_mode": self.device_mode,
                "available_devices": self.available_devices,
                "model_input_size": len(SMART_SIGNAL_LABELS) if is_smart_mode else int(self.last_state.size),
                "ppo_map_size": PPO_MAP_SIZE,
                "network_input_adapter_mode": NETWORK_INPUT_ADAPTER_MODE,
                "agent_kind": self.agent_kind,
                "available_agent_kinds": list(AGENT_KINDS),
                "agent_slots": self._agent_slots_payload(),
                "boot_id": self.boot_id,
                "restart_pending": self.restart_pending,
                "network_source": self.network_source,
                "frame_id": self.frame_id,
                "smart_model": {
                    "loaded": self.smart_agent.loaded,
                    "path": str(self.smart_agent.model_path) if self.smart_agent.model_path else "",
                    "name": self.smart_agent.model_path.name if self.smart_agent.model_path else "",
                    "error": self.smart_agent.error or None,
                    "models": self._smart_models_payload(),
                },
                "output_labels": list(MODEL_ACTION_LABELS),
                "running": self.running,
                "training": self.training,
                "mode": self.mode,
                "speed": self.speed,
                "speed_preset": dict(self._speed_preset()),
                "visual_speed": self._visual_speed(),
                "last_action": self.last_action,
                "last_action_random": self.last_action_random,
                "last_greedy_action": self.last_greedy_action,
                "last_reason": self.last_reason,
                "last_outcome_reason": self.last_outcome_reason,
                "last_penalty_reasons": list(self.last_penalty_reasons),
                "persistence_enabled": self.persistence_enabled,
                "ppo_multiboard": self.ppo_multiboard,
                "ppo_multiboard_summary": self._ppo_multiboard_summary(),
                "weights": self._weights_payload() if include_weights else self._weights_header_payload(),
                "game": {
                    "size": self.game.board_size,
                    "score": self.game.score,
                    "step_count": self.game.step_count,
                    "direction": self.game.direction,
                    "snake": [{"x": x, "y": y} for x, y in self.game.snake],
                    "food": {"x": self.game.food[0], "y": self.game.food[1]},
                    "eaten_food_trail": [{"x": x, "y": y} for x, y in self.game.eaten_food_trail],
                },
                "stats": self._stats_payload(),
                "action_scores": self.last_q_values.tolist(),
                "q_values": self.last_q_values.tolist(),
                "network": network_payload,
                "reason_labels": dict(REASON_LABELS),
                "signal_labels": ALL_SIGNAL_SHORT_LABELS,
                "terminal_reasons": list(TERMINAL_REASONS),
            }
            if include_details:
                smart_gs = (
                    network_payload["global_signals"]
                    if (is_smart_mode and isinstance(network_payload, dict) and "global_signals" in network_payload)
                    else (
                        build_smart_network_payload(self.smart_agent, self.game)["global_signals"]
                        if is_smart_mode
                        else {
                            "labels": self._current_signal_labels(),
                            "values": self.last_state.tolist(),
                        }
                    )
                )
                payload.update({
                    "reward_rules": self._reward_rules_payload(),
                    "observation": smart_gs["values"] if is_smart_mode else self.last_state.tolist(),
                    "global_signals": smart_gs,
                    "last_death_snapshot": self.last_death_snapshot,
                    "decision_stats": export_decision_stats(self.decision_stats),
                    "history": [item.to_dict() for item in self.history],
                })
            if deferred_ppo_network is None:
                self._snapshot_cache[(include_network, include_details, include_weights)] = payload
        finally:
            if acquired:
                self.lock.release()

        if deferred_ppo_network is not None:
            payload["network"] = self._build_ppo_network_payload(*deferred_ppo_network)
            if self.frame_id == snapshot_frame_id:
                self._snapshot_cache[(include_network, include_details, include_weights)] = payload

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if elapsed_ms >= SLOW_API_MS:
            log_perf("slow_state_snapshot", elapsed_ms, cache=cache_used, network=include_network, details=include_details, running=self.running, training=self.training)
        return payload

    def _active_eval_kind(self) -> str:
        return "smart" if self.mode == "smart" else str(self.agent_kind)

    def _cancel_greedy_eval(self, *, clear_result: bool = True) -> None:
        self._eval_generation += 1
        self._eval_cancel_event.set()
        self._eval_running = False
        self._eval_progress = None
        if clear_result:
            self.last_eval_result = None

    def _run_greedy_eval_sync(
        self,
        episodes: int | None = None,
        *,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        """Выполняет честную жадную оценку (pure policy, bias=0.0 для PPO) без влияния на обучение."""
        with self.lock:
            if cancel_event is not None and cancel_event.is_set():
                return None
            board_size = int(self.game.board_size)
            agent_kind = str(self.agent_kind)
            mode = str(self.mode)
            target_episodes = int(episodes) if episodes is not None else (20 if board_size <= 20 else 10)
            target_episodes = max(1, min(50, target_episodes))
            eval_agent: Any = None
            if mode == "smart":
                if not self.smart_agent.loaded:
                    return None
                eval_kind = "smart"
                eval_agent = self.smart_agent
            elif agent_kind == "ppo" and isinstance(self.agent, PPOAgent):
                eval_kind = "ppo"
                eval_agent = PPOAgent(
                    global_signal_count=self.agent.global_signal_count,
                    signal_labels=self.agent.signal_labels,
                    device=torch.device("cpu"),
                    map_channels=self.agent.map_channels,
                    map_size=self.agent.map_size,
                    conv1_channels=self.agent.conv1_channels,
                    conv2_channels=self.agent.conv2_channels,
                    map_feat_size=self.agent.map_feat_size,
                    gru_dim=self.agent.gru_dim,
                    stride1=self.agent.stride1,
                    resblocks=self.agent.resblocks,
                    hidden1=self.agent.hidden1,
                    hidden2=self.agent.hidden2,
                )
                with self.agent._inference_lock:
                    snap_weights = {k: v.detach().cpu().clone() for k, v in self.agent.inference_net.state_dict().items()}
                eval_agent.online_net.load_state_dict(snap_weights)
                eval_agent.online_net.eval()
                eval_agent.sync_inference_net()
            else:
                eval_kind = "dqn"
                eval_agent = DQNAgent(device=torch.device("cpu"))
                with self.agent_lock:
                    snap_weights = {k: v.detach().cpu().clone() for k, v in self.agent.online_net.state_dict().items()}
                eval_agent.online_net.load_state_dict(snap_weights)
                eval_agent.online_net.eval()

        started_at = time.perf_counter()
        victory_score = board_size * board_size - 3
        max_steps_cap = board_size * board_size * 100
        scores: list[int] = []
        wins = 0
        completed_eps = 0

        def _emit_progress(
            completed: int,
            current_ep: int,
            current_score: int,
            wins_now: int,
            avg_now: float,
            pct: float,
            *,
            batched: bool,
        ) -> None:
            if progress_callback is None:
                return
            progress_callback({
                "agent_kind": eval_kind,
                "board_size": board_size,
                "completed_episodes": int(completed),
                "total_episodes": int(target_episodes),
                "current_episode": int(current_ep),
                "current_score": int(current_score),
                "victory_score": int(victory_score),
                "victories": int(wins_now),
                "avg_score": round(float(avg_now), 1),
                "progress_pct": round(max(0.0, min(100.0, float(pct))), 1),
                "elapsed_s": round(max(0.0, time.perf_counter() - started_at), 1),
                "batched": bool(batched),
            })

        last_progress_at = started_at
        if eval_kind == "ppo":
            n_slots = min(target_episodes, 20)
            eval_runner = ParallelPPORunner(
                n_slots,
                board_size,
                env_factory=lambda b: SnakeEnv(board_size=b),
                replay_env_count=0,
                gru_dim=eval_agent.gru_dim,
            )
            started = n_slots
            active = [True] * n_slots
            _emit_progress(0, n_slots, 0, 0, 0.0, 0.0, batched=True)

            with torch.inference_mode():
                while completed_eps < target_episodes:
                    if self.stop_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        return None
                    active_indices = [i for i in range(n_slots) if active[i]]
                    if not active_indices:
                        break
                    states, maps_nhwc = eval_runner._fill_batch_obs_nhwc(eval_agent)
                    if len(active_indices) == n_slots:
                        sig_t = torch.from_numpy(states)
                        map_t = torch.from_numpy(maps_nhwc).permute(0, 3, 1, 2)
                        logits_t, _, h_next = eval_agent.inference_net.forward_step(sig_t, map_t, eval_runner.h_states)
                        eval_runner.h_states.copy_(h_next)
                    else:
                        idx_np = np.asarray(active_indices, dtype=np.int64)
                        idx_t = torch.from_numpy(idx_np)
                        sig_t = torch.from_numpy(states[idx_np])
                        map_t = torch.from_numpy(maps_nhwc[idx_np]).permute(0, 3, 1, 2)
                        logits_t, _, h_next = eval_agent.inference_net.forward_step(
                            sig_t, map_t, eval_runner.h_states[:, idx_t, :]
                        )
                        eval_runner.h_states[:, idx_t, :] = h_next

                    logits_np_batch = logits_t.detach().cpu().numpy().astype(np.float32)
                    risk_batch = eval_runner._batch_risk_states
                    ep_finished_tick = False
                    for pos, i in enumerate(active_indices):
                        env = eval_runner.envs[i]
                        sig_np = states[i]
                        risk_np = risk_batch[i] if risk_batch is not None else None
                        logits_np = logits_np_batch[pos]
                        masked_np = eval_agent._masked_policy_logits_np(logits_np, sig_np, risk_sig=risk_np)
                        probs_np = eval_agent._softmax_np(masked_np)
                        h_ratio = float(env.steps_without_food) / max(
                            1.0, float(safe_hunger_budget_for(env.score, env.board_size))
                        )
                        act, _, _ = eval_agent._pick_eval_action(
                            probs_np, sig_np, masked_np, hunger_ratio=h_ratio, risk_sig=risk_np
                        )
                        env.step(relative_to_absolute(env.direction, act), return_obs=False)
                        if env.done or env.step_count >= max_steps_cap:
                            completed_eps += 1
                            scores.append(int(env.score))
                            if env.last_reason == "victory":
                                wins += 1
                            ep_finished_tick = True
                            if started < target_episodes:
                                env.reset(return_obs=False)
                                eval_runner.prev_actions[i] = -1
                                eval_runner.h_states[:, i, :].zero_()
                                started += 1
                            else:
                                active[i] = False
                                eval_runner.prev_actions[i] = -1
                                env.reset(return_obs=False)
                        else:
                            eval_runner.prev_actions[i] = act

                    now = time.perf_counter()
                    if ep_finished_tick or (now - last_progress_at) >= 0.25:
                        last_progress_at = now
                        active_scores = [int(eval_runner.envs[i].score) for i in range(n_slots) if active[i]]
                        in_flight_frac = sum(
                            min(0.99, float(sc) / float(max(1, victory_score))) for sc in active_scores
                        )
                        pct = (
                            100.0
                            if completed_eps >= target_episodes
                            else min(99.9, 100.0 * (float(completed_eps) + in_flight_frac) / float(target_episodes))
                        )
                        cur_sc = (
                            int(round(sum(active_scores) / len(active_scores)))
                            if active_scores
                            else (scores[-1] if scores else 0)
                        )
                        avg_now = float(sum(scores)) / float(len(scores)) if scores else 0.0
                        _emit_progress(
                            completed_eps,
                            min(target_episodes, completed_eps + len(active_scores)),
                            cur_sc,
                            wins,
                            avg_now,
                            pct,
                            batched=True,
                        )
        else:
            _emit_progress(0, 1, 0, 0, 0.0, 0.0, batched=False)
            for ep_idx in range(target_episodes):
                if self.stop_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    return None
                env = SnakeEnv(board_size=board_size)
                env.reset(return_obs=False)
                while not env.done and env.step_count < max_steps_cap:
                    if self.stop_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        return None
                    if eval_kind == "smart":
                        act, _, _, _ = eval_agent.select_action(env)
                    else:
                        sig = env.get_observation_grid()
                        act, _, _, _ = eval_agent.select_best_action(sig)
                    env.step(relative_to_absolute(env.direction, act), return_obs=False)
                    if env.step_count % 32 == 0:
                        now = time.perf_counter()
                        if (now - last_progress_at) >= 0.25:
                            last_progress_at = now
                            in_flight = min(0.99, float(env.score) / float(max(1, victory_score)))
                            pct = min(99.9, 100.0 * (float(completed_eps) + in_flight) / float(target_episodes))
                            avg_now = float(sum(scores)) / float(len(scores)) if scores else 0.0
                            _emit_progress(completed_eps, ep_idx + 1, int(env.score), wins, avg_now, pct, batched=False)
                if self.stop_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    return None
                completed_eps += 1
                scores.append(int(env.score))
                if env.last_reason == "victory":
                    wins += 1
                last_progress_at = time.perf_counter()
                avg_now = float(sum(scores)) / float(len(scores)) if scores else 0.0
                _emit_progress(
                    completed_eps,
                    ep_idx + 1,
                    int(env.score),
                    wins,
                    avg_now,
                    100.0 * float(completed_eps) / float(target_episodes),
                    batched=False,
                )

        elapsed_s = max(0.01, time.perf_counter() - started_at)
        avg_score = float(sum(scores)) / float(len(scores)) if scores else 0.0
        avg_fill_pct = 100.0 * (avg_score + 3.0) / float(board_size * board_size) if scores else 0.0
        win_rate_pct = 100.0 * float(wins) / float(completed_eps) if completed_eps else 0.0
        return {
            "agent_kind": eval_kind,
            "board_size": board_size,
            "episodes": completed_eps,
            "victories": wins,
            "victory_score": victory_score,
            "win_rate_pct": round(win_rate_pct, 1),
            "avg_score": round(avg_score, 1),
            "min_score": int(min(scores)) if scores else 0,
            "max_score": int(max(scores)) if scores else 0,
            "avg_fill_pct": round(avg_fill_pct, 1),
            "elapsed_s": round(elapsed_s, 2),
            "pure_policy": eval_kind == "ppo",
        }

    def _start_greedy_eval(self, episodes: int | None = None, *, sync: bool = False) -> bool:
        if self._eval_running:
            return False
        if self.mode == "smart" and not self.smart_agent.loaded:
            return False
        self._eval_generation += 1
        gen = self._eval_generation
        cancel_event = threading.Event()
        self._eval_cancel_event = cancel_event
        self._eval_running = True
        board_size = int(self.game.board_size)
        eval_kind = self._active_eval_kind()
        target_eps = max(1, min(50, int(episodes) if episodes is not None else (20 if board_size <= 20 else 10)))
        self._eval_progress = {
            "agent_kind": eval_kind,
            "board_size": board_size,
            "completed_episodes": 0,
            "total_episodes": target_eps,
            "current_episode": min(target_eps, 20) if eval_kind == "ppo" else 1,
            "current_score": 0,
            "victory_score": board_size * board_size - 3,
            "victories": 0,
            "avg_score": 0.0,
            "progress_pct": 0.0,
            "elapsed_s": 0.0,
            "batched": eval_kind == "ppo",
        }

        def _on_progress(progress: dict[str, Any]) -> None:
            with self.lock:
                if gen == self._eval_generation and not cancel_event.is_set() and self._eval_running:
                    self._eval_progress = progress
                    self._update_frame_cache()

        if sync:
            try:
                res = self._run_greedy_eval_sync(
                    episodes=episodes,
                    cancel_event=cancel_event,
                    progress_callback=_on_progress,
                )
                with self.lock:
                    if gen == self._eval_generation and not cancel_event.is_set():
                        if res is not None:
                            self._record_eval_result(res)
                        self._eval_running = False
                        self._eval_progress = None
                        self._update_frame_cache()
            except Exception:
                with self.lock:
                    if gen == self._eval_generation:
                        self._eval_running = False
                        self._eval_progress = None
                        self._update_frame_cache()
            return True

        def _worker() -> None:
            try:
                res = self._run_greedy_eval_sync(
                    episodes=episodes,
                    cancel_event=cancel_event,
                    progress_callback=_on_progress,
                )
                with self.lock:
                    if gen == self._eval_generation and not cancel_event.is_set() and res is not None:
                        self._record_eval_result(res)
            finally:
                with self.lock:
                    if gen == self._eval_generation:
                        self._eval_running = False
                        self._eval_progress = None
                        self._update_frame_cache()

        threading.Thread(target=_worker, daemon=True, name="snake-greedy-eval").start()
        return True

    def _command_state_response(self, command: str) -> dict[str, Any] | None:
        light_state_commands = {
            "toggle_running", "toggle_training", "set_agent_kind", "set_mode",
            "set_smart_model", "set_board_size", "cycle_board_size",
            "set_speed", "set_device", "set_ppo_multiboard",
            "set_weight_file", "create_weight_file", "rename_weight_file", "delete_weight_file",
            "reset_agent", "eval_greedy",
            "restart_server", "shutdown_server",
        }
        weight_detail_commands = {
            "set_agent_kind", "set_mode", "set_ppo_multiboard",
            "set_weight_file", "create_weight_file", "rename_weight_file", "delete_weight_file",
            "reset_agent",
        }
        if command in light_state_commands:
            snap = dict(self.frame_snapshot())
            if command in weight_detail_commands:
                snap["weights"] = self._weights_payload()
            return snap
        return self.state_snapshot(include_network=False, include_details=False)

    def handle_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        started_at = time.perf_counter()
        command = str(payload.get("type", ""))
        value = payload.get("value")

        # Ленивый импорт TensorFlow/Keras для Zmey-smart выполняем ДО захвата self.lock,
        # чтобы не блокировать /api/state и SSE на время холодного старта TF.
        if command == "set_mode" and value == "smart" and not self.smart_agent.loaded:
            with self._smart_load_lock:
                if not self.smart_agent.loaded:
                    self.smart_agent.ensure_loaded()

        quick_training_toggle = command == "toggle_training"
        quick_running_stop = command == "toggle_running" and self.running
        ppo_pause_commands = {
            "set_agent_kind",
            "set_smart_model",
            "set_board_size",
            "cycle_board_size",
            "set_ppo_multiboard",
            "set_weight_file",
            "create_weight_file",
            "rename_weight_file",
            "delete_weight_file",
            "reset_agent",
            "restart_server",
            "shutdown_server",
        }
        pause_ctx = self._pause_ppo_worker() if command in ppo_pause_commands else nullcontext()
        with pause_ctx:
            acquired = self.lock.acquire(timeout=0.5 if (quick_training_toggle or quick_running_stop) else -1)
            if not acquired:
                return {"ok": False, "error": "Backend busy", "busy": True}

            try:
                if command == "toggle_running":
                    self.running = not self.running
                    if self.running and self.training and self.agent_kind == "ppo":
                        self._ppo_wake_event.set()
                elif command == "set_mode":
                    if self.training and self.agent_kind == "ppo":
                        self.training = False
                    # Загружаем Keras-модель лениво только при реальном переключении в режим smart
                    if value == "smart" and not self.smart_agent.loaded:
                        self.smart_agent.ensure_loaded()
                    
                    if value == "smart" and not self.smart_agent.loaded:
                        # Разрешаем выбор режима smart даже без модели для демонстрации
                        # Но устанавливаем флаг что модель недоступна
                        pass  # Продолжаем вместо возврата ошибки
                    
                    if value in {"ai", "smart"}:
                        previous_mode = self.mode
                        switching_agent_mode = {previous_mode, str(value)} <= {"ai", "smart"} and previous_mode != str(value)
                        if switching_agent_mode:
                            self._cancel_greedy_eval(clear_result=True)
                        self.mode = str(value)
                        self.training = False
                        if value == "smart":
                            self.running = bool(self.smart_agent.loaded)
                            self.game = SnakeEnv(board_size=self.game.board_size)
                            if not self._load_active_aux_stats():
                                # У нового smart-слота ещё нет своей статистики — начинаем с нуля, не наследуя счётчик PPO/DQN
                                self._reset_aux_stats()
                            self.fitness_ema = 0.0
                        elif value == "ai":
                            self.game = SnakeEnv(board_size=self.game.board_size)
                            self.running = True
                            if switching_agent_mode and not self._load_active_aux_stats():
                                self._reset_aux_stats()
                        self._sync_network_source()
                        self.last_state = self._current_observation()
                        _, self.last_q_values, _, self.last_greedy_action = self._select_current_action(self.last_state, False)
                elif command == "set_agent_kind":
                    if not isinstance(value, str):
                        return {"ok": False, "error": "Invalid agent kind"}
                    ok, message = self._set_agent_kind(value)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "set_smart_model":
                    if not isinstance(value, str):
                        return {"ok": False, "error": "Invalid smart model"}
                    ok, message = self._set_smart_model(value)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "toggle_training":
                    if self.mode == "smart":
                        return {"ok": False, "error": "Zmey-smart training is unavailable"}
                    next_training = bool(value) if isinstance(value, bool) else not self.training
                    if not next_training and self.training and self.agent_kind == "ppo":
                        self.training = False
                    else:
                        self.training = next_training
                    self.mode = "ai"
                    self._sync_network_source()
                    if self.training:
                        self.running = True
                        if self.agent_kind == "ppo":
                            self._ppo_wake_event.set()
                elif command == "set_board_size":
                    if isinstance(value, int) and value in BOARD_SIZES:
                        ok, message = self._set_board_size(value)
                        if not ok:
                            return {"ok": False, "error": message}
                elif command == "cycle_board_size":
                    self._cycle_board_size()
                elif command == "set_speed":
                    if not isinstance(value, bool) and isinstance(value, (int, float)):
                        self.speed = coerce_speed_preset(value, legacy=False)
                elif command == "set_device":
                    if not isinstance(value, str):
                        return {"ok": False, "error": "Invalid device value"}
                    ok, message = self._set_device_mode(value)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "set_ppo_multiboard":
                    target_file: str | None = None
                    if isinstance(value, bool):
                        mb_enabled = value
                    elif isinstance(value, dict) and isinstance(value.get("value"), bool):
                        mb_enabled = bool(value["value"])
                        if value.get("file"):
                            target_file = str(value["file"])
                    else:
                        return {"ok": False, "error": "Value must be a boolean"}
                    ok, message = self._set_ppo_multiboard(mb_enabled, filename=target_file)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "set_weight_file":
                    if not isinstance(value, str):
                        return {"ok": False, "error": "Invalid weight file"}
                    ok, message = self._set_weight_file(value)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "create_weight_file":
                    source_name: str | None = None
                    multiboard_flag: bool | None = None
                    if isinstance(value, str):
                        raw_name, copy_flag = value, False
                    elif isinstance(value, dict):
                        raw_name = str(value.get("name", ""))
                        copy_flag = bool(value.get("copy", False))
                        if value.get("source"):
                            source_name = str(value.get("source"))
                        if isinstance(value.get("multiboard"), bool):
                            multiboard_flag = bool(value.get("multiboard"))
                    else:
                        return {"ok": False, "error": "Invalid weight file options"}
                    ok, message = self._create_weight_file(
                        raw_name,
                        copy_current=copy_flag,
                        source_filename=source_name,
                        multiboard=multiboard_flag,
                    )
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "rename_weight_file":
                    if not isinstance(value, dict):
                        return {"ok": False, "error": "Invalid rename payload"}
                    old_name = str(value.get("old_name", ""))
                    new_name = str(value.get("new_name", ""))
                    ok, message = self._rename_weight_file(old_name, new_name)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "delete_weight_file":
                    target_name = str(value) if isinstance(value, str) else None
                    ok, message = self._delete_weight_file(target_name)
                    if not ok:
                        return {"ok": False, "error": message}
                elif command == "eval_greedy":
                    episodes_val: int | None = None
                    sync_val = False
                    if isinstance(value, int):
                        episodes_val = value
                    elif isinstance(value, dict):
                        if isinstance(value.get("episodes"), int):
                            episodes_val = int(value["episodes"])
                        sync_val = bool(value.get("sync", False))
                    self._start_greedy_eval(episodes=episodes_val, sync=sync_val)
                elif command == "reset_agent":
                    self._cancel_greedy_eval(clear_result=True)
                    if self.mode == "smart":
                        store = load_aux_stats_store()
                        models = store.get("models", {})
                        if isinstance(models, dict):
                            models.pop(self._active_aux_stats_key(), None)
                            if self.smart_agent.model_path:
                                models.pop(self.smart_agent.model_path.stem, None)
                        save_aux_stats_store(store)
                        self._clear_runtime_review_state()
                        self.game = SnakeEnv(board_size=self.game.board_size)
                        self.fitness_ema = 0.0
                        self.best_score = 0
                        self.board_best_scores = {int(self.game.board_size): 0}
                        self.board_histories = {int(self.game.board_size): []}
                        self.board_eval_results = {}
                        self.last_eval_result = None
                        self.episode_counter = 0
                        self._select_board_history()
                        self.training = False
                        self.running = False
                        self._reset_environment_state()
                    else:
                        board_size = self.game.board_size
                        self._delete_active_model_storage()
                        self.game = SnakeEnv(board_size=board_size)
                        self.agent = self._create_native_agent(self.agent_kind)
                        self._store_active_agent_slot()
                        self._reset_training_runner(board_size)
                        self._reset_decision_stats()
                        self._clear_runtime_review_state()
                        self.fitness_ema = 0.0
                        self.best_score = 0
                        self.board_best_scores = {board_size: 0}
                        self.board_histories = {board_size: []}
                        self.board_eval_results = {}
                        self.last_eval_result = None
                        self.episode_counter = 0
                        self._select_board_history()
                        self.training = False
                        self.mode = "ai"
                        self.running = False
                        self._reset_environment_state()
                        self._save_state()
                        self._invalidate_weights_cache(self.agent_kind)
                elif command in {"restart_server", "shutdown_server"}:
                    self.running = False
                    self.training = False
                    self.restart_pending = command == "restart_server"
                    self.last_reason = "restart_pending" if command == "restart_server" else "shutdown_pending"
                    self.last_penalty_reasons = []
                    self._save_state()
                    self._saved_for_shutdown = True
                else:
                    return {"ok": False, "error": f"Unknown command: {command}"}

                if command in {
                    "set_agent_kind", "set_mode", "set_smart_model", "set_board_size",
                    "cycle_board_size", "set_speed", "reset_agent", "set_ppo_multiboard",
                    "set_weight_file", "create_weight_file", "rename_weight_file", "delete_weight_file",
                }:
                    self._save_active_context()
                self._update_frame_cache()
                result = {
                    "ok": True,
                    "state": self._command_state_response(command),
                }
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                if elapsed_ms >= SLOW_API_MS:
                    log_perf("slow_command", elapsed_ms, command=command, running=self.running, training=self.training)
                return result
            finally:
                self.lock.release()

def main() -> None:
    from .api import main as api_main
    api_main(
        backend_class=SnakeWebBackend,
        static_root=STATIC_ROOT,
        runtime_dir=RUNTIME_DIR,
        pid_path=PID_PATH,
        reset_perf_log_func=reset_session_perf_log,
        log_perf_func=log_perf,
    )

if __name__ == "__main__":
    main()
