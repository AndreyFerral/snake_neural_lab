from __future__ import annotations

from collections import deque
import math
import os
import random
import threading
import time
from typing import Any, Callable, Deque, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

if getattr(torch.version, "hip", None):
    os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM", "0")

from .config import (
    APPLE_REWARD,
    DANGER_START_IDX,
    DIRECTIONS,
    ENDGAME_IDX,
    ENDGAME_MERGE_BONUS,
    ENDGAME_SPLIT_PENALTY,
    FOOD_REACHABLE_IDX,
    GLOBAL_SIGNAL_LABELS,
    HUNGER_CRITICAL_IDX,
    MODEL_ACTION_LABELS,
    PARTITION_START_IDX,
    POCKET_MERGE_START_IDX,
    POCKET_SPLIT_START_IDX,
    PPO_CNN_RESBLOCKS,
    PPO_CNN_STRIDE1,
    PPO_CONV1_CHANNELS,
    PPO_CONV2_CHANNELS,
    PPO_CRITICAL_HUNGER_PENALTY,
    PPO_FEATURE_ID_BY_NAME,
    PPO_FOOD_STEP_AWAY_PENALTY,
    PPO_FOOD_STEP_CLOSER_BONUS,
    PPO_GRU_DIM,
    PPO_HIDDEN_LAYER_1,
    PPO_HIDDEN_LAYER_2,
    PPO_MAP_CHANNELS,
    PPO_MAP_FEAT_SIZE,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
    PPO_SPLIT_APPLE_LOCK_PENALTY,
    PPO_VICTORY_EXTRA_BONUS,
    TAIL_BLOCKED_START_IDX,
    TAIL_CLOSE_START_IDX,
    TAIL_LOSS_PENALTY,
    hunger_budget_for,
    ppo_feature_indices,
)
from .dqn import (
    apply_step_risk_shaping,
    load_matching_state,
    move_optimizer_state,
)
from .networks import PPORecurrentResNet
from .bfs_numba import (
    NUMBA_AVAILABLE,
    compute_batch_ppo_spec_rhgrid_numba,
    compute_batch_ppo_spec_rhgrid_parallel_numba,
    compute_batch_ppo_spec_with_tdist_numba,
    compute_batch_ppo_spec_with_tdist_parallel_numba,
    numba_get_num_threads,
)
from .env import SnakeEnv, relative_to_absolute
from .sac import (
    SACPhaseController,
    SAC_BASE_UPDATES,
    SAC_EARLY_C3_START_UPDATES,
    SAC_HANDOFF_CRITIC_WARMUP,
    SAC_LR_MIN,
    SAC_LR_START,
    SAC_POLISH_MINE_INTERVAL,
    SAC_POLISH_START_UPDATES,
    SAC_SEQ_LEN,
)

PPO_NUM_ENVS = 32
PPO_ROLLOUT_STEPS = 64
PPO_CHUNK_LEN = 32
PPO_MINIBATCH_CHUNKS = 16
PPO_POLISH_ROLLOUT_STEPS = PPO_ROLLOUT_STEPS
PPO_GAMMA = 0.995
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_COEF = 0.2
PPO_VF_CLIP_COEF = 0.25
PPO_TARGET_KL = 0.015
PPO_ENT_COEF = 0.02
PPO_ENT_MIN = 0.0003
PPO_VF_COEF = 0.5
PPO_LR = 4e-4
PPO_LR_MIN = 5e-6
PPO_SCHEDULE_UPDATES = 7324.0
PPO_EPOCHS = 3
PPO_MINIBATCH_SIZE = 512
PPO_MAX_GRAD_NORM = 0.5
PPO_REWARD_SCALE = 0.1

# Вторая фаза (автополировка 2A-v1): активируется после ~15M базовых шагов (7324 обновлений) и выхода в эндшпиль (>= 85% fill)
PPO_POLISH_START_UPDATES = 7324
PPO_POLISH_MIN_FILL = 0.85
PPO_POLISH_DURATION_UPDATES = 1200
PPO_POLISH_LR_START = 3e-5
PPO_POLISH_LR_MIN = 3e-6
PPO_POLISH_ENT_START = 0.002
PPO_POLISH_ENT_MIN = 0.0002
PPO_POLISH_MINE_INTERVAL = 300
PPO_EARLY_C3_START_UPDATES = 2000
PPO_POLISH_LOGIT_CAP_COEF = 0.002
PPO_POLISH_LOGIT_HALF_CAP = 3.0
PPO_USE_SYMLOG_CRITIC = True
PPO_SPLIT_APPLE_TCR_MARGIN = 0.02
PPO_SPLIT_APPLE_TCR_MAX = 0.999

PPO_BEST_WINDOW = 30
PPO_BEST_MIN_EPISODES = 20
PPO_FAILURE_MIN_SCORE = 25
PPO_FAILURE_MIN_FILL = 0.10
PPO_FAILURE_ENDGAME_FILL = 0.80
PPO_FAILURE_BUFFER_MAXLEN = 64
PPO_FAILURE_ENDGAME_MAXLEN = 32
PPO_FAILURE_SNAPSHOT_INTERVAL = 5
PPO_FAILURE_REWIND_TARGET = 14
PPO_FAILURE_STARVATION_REWIND = 22
PPO_EMA_TAU = 0.988
PPO_EMA_POLISH_TAU = 0.988
PPO_EMA_START_FILL = 0.90
PPO_EMA_MIN_UPDATES = 5
PPO_HUNGRY_SAMPLE_MIN_PROB = 0.05
PPO_CRIT_HUNGER_TEMP = 2.2
# Плавная эскалация температуры логитов в голоде (строго 1-step политика π, без lookahead;
# с маской безопасных tb=0 альтернатив Fix #2)
PPO_HUNGRY_ESCALATE_TIERS: tuple[tuple[float, float, float], ...] = (
    (0.93, 3.8, 0.03),
    (0.85, 2.2, 0.05),
    (0.75, 1.4, 0.08),
)


def _resolve_triplet_indices(
    label_to_idx: dict[str, int],
    names: tuple[str, str, str],
) -> tuple[int, int, int] | None:
    if all(name in label_to_idx for name in names):
        return (label_to_idx[names[0]], label_to_idx[names[1]], label_to_idx[names[2]])
    return None


def _gather_triplet_torch(tensor: torch.Tensor, idx: tuple[int, int, int]) -> torch.Tensor:
    i0, i1, i2 = idx
    if i1 == i0 + 1 and i2 == i0 + 2:
        return tensor[..., i0 : i0 + 3]
    return tensor[..., [i0, i1, i2]]


def _gather_triplet_np(arr: np.ndarray, idx: tuple[int, int, int]) -> np.ndarray:
    i0, i1, i2 = idx
    if i1 == i0 + 1 and i2 == i0 + 2:
        return arr[..., i0 : i0 + 3]
    return arr[..., [i0, i1, i2]]


_DEFAULT_PPO_DANGER_IDX = _resolve_triplet_indices(
    {name: i for i, name in enumerate(PPO_SIGNAL_LABELS)},
    ("danger_forward", "danger_left", "danger_right"),
)


def valid_action_mask_from_signals(
    signals: torch.Tensor,
    *,
    danger_idx: tuple[int, int, int] | None = _DEFAULT_PPO_DANGER_IDX,
) -> torch.Tensor:
    """Возвращает булеву маску допустимых действий (запрещает смертельные, если есть хотя бы 1 безопасное)."""
    if danger_idx is None or signals.shape[-1] <= max(danger_idx):
        return torch.ones((*signals.shape[:-1], len(MODEL_ACTION_LABELS)), dtype=torch.bool, device=signals.device)
    dangers = _gather_triplet_torch(signals, danger_idx)
    valid = dangers < 0.5
    none_valid = ~valid.any(dim=-1, keepdim=True)
    return torch.where(none_valid, torch.ones_like(valid, dtype=torch.bool), valid)


def compute_endgame_tb0_logit_cap_loss(
    logits_seq: torch.Tensor,
    sig_mb: torch.Tensor,
    *,
    danger_idx: tuple[int, int, int] | None,
    tb_idx: tuple[int, int, int] | None,
    endgame_idx: int | None,
    margin_half_cap: float = PPO_POLISH_LOGIT_HALF_CAP,
) -> torch.Tensor:
    """Мягкий A1b_eg_tb0 штраф сжатия логитов строго между безопасными tb=0 ходами в эндшпиле."""
    if tb_idx is None or endgame_idx is None or sig_mb.shape[-1] <= max(max(tb_idx), endgame_idx):
        return torch.zeros((), dtype=logits_seq.dtype, device=logits_seq.device)
    valid = valid_action_mask_from_signals(sig_mb, danger_idx=danger_idx)
    tb_ok = _gather_triplet_torch(sig_mb, tb_idx) < 0.5
    valid_tb0 = valid & tb_ok
    eg_mask = (sig_mb[..., endgame_idx] > 0.5).unsqueeze(-1)
    valid_cnt = valid_tb0.sum(dim=-1, keepdim=True)
    multi = (valid_cnt >= 2) & eg_mask
    if not bool(multi.any()):
        return torch.zeros((), dtype=logits_seq.dtype, device=logits_seq.device)
    denom = valid_cnt.to(logits_seq.dtype).clamp_min(1.0)
    z_masked = torch.where(valid_tb0, logits_seq, torch.zeros_like(logits_seq))
    z_mean = z_masked.sum(dim=-1, keepdim=True) / denom
    active_mask = valid_tb0 & multi
    z_dev = torch.where(active_mask, (logits_seq - z_mean).abs(), torch.zeros_like(logits_seq))
    overflow = F.relu(z_dev - float(margin_half_cap))
    multi_valid_cnt = active_mask.to(logits_seq.dtype).sum().clamp_min(16.0)
    return (overflow * overflow).sum() / multi_valid_cnt


def symlog_torch(x: torch.Tensor) -> torch.Tensor:
    """Сжимающее преобразование DreamerV3: sign(x) * ln(|x| + 1)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp_torch(x: torch.Tensor) -> torch.Tensor:
    """Обратное преобразование symexp с безопасным ограничением экспоненты."""
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp_max(12.0))


def symexp_np(x: np.ndarray) -> np.ndarray:
    """NumPy-версия symexp для оценки значений критика в GAE и UI."""
    arr = np.asarray(x, dtype=np.float32)
    return (np.sign(arr) * np.expm1(np.minimum(np.abs(arr), np.float32(12.0)))).astype(np.float32, copy=False)


def _evaluate_ppo_pre_step_risks(
    env: object,
    state: np.ndarray,
    action: int,
    precomputed_tail_dist: int | None = None,
) -> tuple[bool, bool, int, bool]:
    """Версия evaluate_pre_step_risks для PPO, переиспользующая BFS-расстояние к хвосту из Numba."""
    next_tail_blocked = float(state[TAIL_BLOCKED_START_IDX + action]) > 0.5
    is_tail_close = float(state[TAIL_CLOSE_START_IDX + action]) > 0.5

    is_transition_to_tail_loss = False
    tail_dist = -1
    if next_tail_blocked or is_tail_close:
        if precomputed_tail_dist is not None:
            td = int(precomputed_tail_dist)
            current_tail_blocked = td < -1
            tail_dist = td if td > 0 else -1
        else:
            tail_path = env._shortest_path_to_tail()  # type: ignore[attr-defined]
            tail_dist = len(tail_path) if tail_path else -1
            current_tail_blocked = tail_path is None
        is_transition_to_tail_loss = (not current_tail_blocked) and next_tail_blocked

    current_partition = float(state[FOOD_REACHABLE_IDX]) < 0.5
    next_partition = float(state[PARTITION_START_IDX + action]) > 0.5
    is_transition_to_partition = (not current_partition) and next_partition
    return is_transition_to_tail_loss, is_tail_close, tail_dist, is_transition_to_partition


def detect_endgame_split_apple_fork(
    direction: int,
    head_pos: tuple[int, int],
    food_pos: tuple[int, int],
    is_endgame: bool,
    chosen_action: int,
    dangers_3: Sequence[float],
    tail_blocked_3: Sequence[float],
    tcr_3: Sequence[float] | None,
) -> tuple[bool, bool, bool]:
    """Определяет развилку расколотого эндшпильного яблока (C3):
    возвращает (ate_split_with_better_alt, skipped_split_apple_for_tcr, is_split_after_chosen).
    """
    if tcr_3 is None or len(tcr_3) < 3:
        return False, False, False
    act = int(chosen_action)
    tcr_act = float(tcr_3[act])
    is_split_after_chosen = tcr_act < PPO_SPLIT_APPLE_TCR_MAX
    if not is_endgame:
        return False, False, is_split_after_chosen

    safe_tb0 = (
        float(dangers_3[0]) < 0.5 and float(tail_blocked_3[0]) < 0.5,
        float(dangers_3[1]) < 0.5 and float(tail_blocked_3[1]) < 0.5,
        float(dangers_3[2]) < 0.5 and float(tail_blocked_3[2]) < 0.5,
    )
    if not safe_tb0[act]:
        return False, False, is_split_after_chosen

    hx, hy = int(head_pos[0]), int(head_pos[1])
    fx, fy = int(food_pos[0]), int(food_pos[1])
    is_apple = [False, False, False]
    for a in range(3):
        mx, my = DIRECTIONS[relative_to_absolute(direction, a)]
        is_apple[a] = (hx + mx == fx) and (hy + my == fy)

    ate_split_with_better_alt = False
    skipped_split_apple_for_tcr = False
    if is_apple[act] and is_split_after_chosen:
        best_alt_tcr = max(
            (float(tcr_3[b]) for b in range(3) if b != act and safe_tb0[b] and not is_apple[b]),
            default=-1.0,
        )
        if best_alt_tcr > tcr_act + PPO_SPLIT_APPLE_TCR_MARGIN:
            ate_split_with_better_alt = True
    elif not is_apple[act]:
        for a in range(3):
            if a != act and is_apple[a] and safe_tb0[a] and float(tcr_3[a]) < PPO_SPLIT_APPLE_TCR_MAX:
                if tcr_act > float(tcr_3[a]) + PPO_SPLIT_APPLE_TCR_MARGIN:
                    skipped_split_apple_for_tcr = True
                    break
    return ate_split_with_better_alt, skipped_split_apple_for_tcr, is_split_after_chosen


def compute_ppo_v2_shaped_reward(
    raw_reward: float,
    reason: str,
    snake_len: int,
    pre_step_risks: tuple[bool, bool, int, bool],
    *,
    is_endgame: bool,
    is_pocket_split: bool,
    is_pocket_merge: bool,
    is_hunger_critical: bool,
    food_reachable: bool,
    old_food_dist: int,
    new_food_dist: int,
    done: bool,
    voluntary_tb: bool = False,
    tb_conflict_partition: bool = False,
    use_2a_v1_shaping: bool = False,
    use_c3_shaping: bool = False,
    ate_split_with_better_alt: bool = False,
    skipped_split_apple_for_tcr: bool = False,
    is_split_after_chosen: bool = False,
) -> tuple[float, list[str]]:
    """Формирует награду шага PPO-v2 (C3 с u2000 против замков [1,1]; в polish_mode дополнительно 2A-v1)."""
    if done and reason != "victory":
        return float(raw_reward), []
    eff_c3 = bool(use_2a_v1_shaping or use_c3_shaping)
    is_trans_tl, is_tc, tail_dist, is_trans_part = pre_step_risks
    eff_tc = bool(is_tc and not (eff_c3 and skipped_split_apple_for_tcr))
    eff_pocket_merge = bool(is_pocket_merge and not (eff_c3 and is_endgame and reason == "apple" and is_split_after_chosen))
    if use_2a_v1_shaping:
        pre_adj = (False, eff_tc, tail_dist, bool(is_trans_part and not tb_conflict_partition))
        shaped_reward, extra_penalties = apply_step_risk_shaping(
            raw_reward,
            reason,
            snake_len,
            pre_adj,
            is_endgame=is_endgame,
            is_pocket_split=is_pocket_split,
            is_pocket_merge=eff_pocket_merge,
            endgame_split_penalty=ENDGAME_SPLIT_PENALTY,
            endgame_merge_bonus=ENDGAME_MERGE_BONUS,
            is_hunger_critical=is_hunger_critical,
            critical_hunger_penalty=PPO_CRITICAL_HUNGER_PENALTY,
        )
        if (is_trans_tl or voluntary_tb) and reason != "victory":
            shaped_reward -= float(TAIL_LOSS_PENALTY)
            extra_penalties.append("tail_loss")
    else:
        pre_adj = (is_trans_tl, eff_tc, tail_dist, is_trans_part)
        shaped_reward, extra_penalties = apply_step_risk_shaping(
            raw_reward,
            reason,
            snake_len,
            pre_adj,
            is_endgame=is_endgame,
            is_pocket_split=is_pocket_split,
            is_pocket_merge=eff_pocket_merge,
            endgame_split_penalty=ENDGAME_SPLIT_PENALTY,
            endgame_merge_bonus=ENDGAME_MERGE_BONUS,
            is_hunger_critical=is_hunger_critical,
            critical_hunger_penalty=PPO_CRITICAL_HUNGER_PENALTY,
        )
    if eff_c3 and (not done) and reason == "apple" and ate_split_with_better_alt and (not is_hunger_critical):
        shaped_reward -= float(APPLE_REWARD) + float(PPO_SPLIT_APPLE_LOCK_PENALTY)
        extra_penalties.append("split_apple_lock")

    if reason == "victory":
        shaped_reward += float(PPO_VICTORY_EXTRA_BONUS)
    if not done and reason == "step" and food_reachable and not is_endgame:
        if new_food_dist < old_food_dist and (not use_2a_v1_shaping or not voluntary_tb):
            shaped_reward += float(PPO_FOOD_STEP_CLOSER_BONUS)
        elif new_food_dist > old_food_dist and (not use_2a_v1_shaping or not tb_conflict_partition):
            shaped_reward -= float(PPO_FOOD_STEP_AWAY_PENALTY)
    return float(shaped_reward), extra_penalties


def _normalize_torch_device(device: torch.device | None) -> torch.device:
    dev = torch.device("cpu") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class PPOAgent:
    """Gen-2 PPO-v2-MinGRU агент (1-step ResNet + параллельная MinGRU память + автополировка)."""

    def __init__(
        self,
        global_signal_count: int | None = None,
        *,
        signal_labels: Sequence[str] | None = None,
        device: torch.device | None = None,
        map_channels: int = PPO_MAP_CHANNELS,
        map_size: int = PPO_MAP_SIZE,
        conv1_channels: int = PPO_CONV1_CHANNELS,
        conv2_channels: int = PPO_CONV2_CHANNELS,
        map_feat_size: int = PPO_MAP_FEAT_SIZE,
        gru_dim: int = PPO_GRU_DIM,
        stride1: int = PPO_CNN_STRIDE1,
        resblocks: int = PPO_CNN_RESBLOCKS,
        hidden1: int = PPO_HIDDEN_LAYER_1,
        hidden2: int = PPO_HIDDEN_LAYER_2,
        num_envs: int = PPO_NUM_ENVS,
        rollout_steps: int = PPO_ROLLOUT_STEPS,
        chunk_len: int = PPO_CHUNK_LEN,
        minibatch_chunks: int = PPO_MINIBATCH_CHUNKS,
        gamma: float = PPO_GAMMA,
        gae_lambda: float = PPO_GAE_LAMBDA,
        clip_coef: float = PPO_CLIP_COEF,
        vf_clip_coef: float = PPO_VF_CLIP_COEF,
        target_kl: float | None = PPO_TARGET_KL,
        ent_coef: float = PPO_ENT_COEF,
        vf_coef: float = PPO_VF_COEF,
        lr: float = PPO_LR,
        epochs: int = PPO_EPOCHS,
        minibatch_size: int = PPO_MINIBATCH_SIZE,
        schedule_updates: float = PPO_SCHEDULE_UPDATES,
        polish_start_updates: int | None = None,
        polish_min_fill: float = PPO_POLISH_MIN_FILL,
        early_c3_start_updates: int | None = None,
        polish_logit_cap_coef: float = PPO_POLISH_LOGIT_CAP_COEF,
        polish_logit_cap_half: float = PPO_POLISH_LOGIT_HALF_CAP,
        use_symlog_critic: bool = PPO_USE_SYMLOG_CRITIC,
        use_sac_base: bool = False,
        polish_no2a: bool | None = None,
        sac_buf_capacity: int | None = None,
        sac_utd: int | None = None,
    ) -> None:
        self.device = _normalize_torch_device(device)
        if self.device.type == "cpu" and hasattr(torch, "set_flush_denormal"):
            torch.set_flush_denormal(True)
        if signal_labels is not None:
            resolved_labels = tuple(signal_labels)
        elif global_signal_count is None or int(global_signal_count) == len(PPO_SIGNAL_LABELS):
            resolved_labels = tuple(PPO_SIGNAL_LABELS)
        elif int(global_signal_count) == len(GLOBAL_SIGNAL_LABELS):
            resolved_labels = tuple(GLOBAL_SIGNAL_LABELS)
        elif int(global_signal_count) < len(PPO_SIGNAL_LABELS):
            resolved_labels = tuple(PPO_SIGNAL_LABELS[: int(global_signal_count)])
        else:
            resolved_labels = tuple(PPO_SIGNAL_LABELS) + tuple(
                f"signal_{idx}" for idx in range(len(PPO_SIGNAL_LABELS), int(global_signal_count))
            )
        self.signal_labels: tuple[str, ...] = resolved_labels
        self.global_signal_count = (
            len(self.signal_labels)
            if (signal_labels is not None or global_signal_count is None)
            else int(global_signal_count)
        )
        self._label_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.signal_labels)}
        self._danger_idx = _resolve_triplet_indices(
            self._label_to_idx, ("danger_forward", "danger_left", "danger_right")
        )
        self._tail_blocked_idx = _resolve_triplet_indices(
            self._label_to_idx, ("tail_blocked_forward", "tail_blocked_left", "tail_blocked_right")
        )
        self._tcr_idx = _resolve_triplet_indices(
            self._label_to_idx, ("tail_comp_ratio_forward", "tail_comp_ratio_left", "tail_comp_ratio_right")
        )
        self._prev_act_idx = _resolve_triplet_indices(
            self._label_to_idx, ("prev_act_forward", "prev_act_left", "prev_act_right")
        )
        self._hunger_critical_idx: int | None = self._label_to_idx.get("hunger_critical")
        self._hunger_ratio_idx: int | None = self._label_to_idx.get("hunger_ratio")
        self._endgame_idx: int | None = self._label_to_idx.get("endgame")
        if len(self.signal_labels) == self.global_signal_count and all(
            name in PPO_FEATURE_ID_BY_NAME for name in self.signal_labels
        ):
            self.feature_ids_array: np.ndarray | None = np.asarray(
                ppo_feature_indices(self.signal_labels), dtype=np.int32
            )
        else:
            self.feature_ids_array = None
        self.map_channels = int(map_channels)
        self.map_size = int(map_size)
        self.conv1_channels = int(conv1_channels)
        self.conv2_channels = int(conv2_channels)
        self.map_feat_size = int(map_feat_size)
        self.gru_dim = int(gru_dim)
        self.stride1 = int(stride1)
        self.resblocks = int(resblocks)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.num_envs = int(num_envs)
        self.rollout_steps = int(rollout_steps)
        self.chunk_len = int(chunk_len)
        self.minibatch_chunks = int(minibatch_chunks)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.vf_clip_coef = float(vf_clip_coef)
        self.target_kl = None if target_kl is None else float(target_kl)
        self.ent_coef = float(ent_coef)
        self.ent_min = float(PPO_ENT_MIN)
        self.vf_coef = float(vf_coef)
        self.base_lr = float(lr)
        self.lr_min = float(PPO_LR_MIN)
        self.epochs = int(epochs)
        self.minibatch_size = int(minibatch_size)
        self.schedule_updates = float(schedule_updates)
        self.use_sac_base = bool(use_sac_base)
        self.training_stage: str = "sac" if self.use_sac_base else "ppo"
        self.polish_no2a: bool = bool(self.use_sac_base if polish_no2a is None else polish_no2a)
        resolved_polish_start = (
            (SAC_BASE_UPDATES if self.use_sac_base else PPO_POLISH_START_UPDATES)
            if polish_start_updates is None
            else int(polish_start_updates)
        )
        resolved_early_c3 = (
            (SAC_EARLY_C3_START_UPDATES if self.use_sac_base else PPO_EARLY_C3_START_UPDATES)
            if early_c3_start_updates is None
            else int(early_c3_start_updates)
        )
        self.polish_start_updates = int(resolved_polish_start)
        self.polish_min_fill = float(polish_min_fill)
        self.early_c3_start_updates = int(resolved_early_c3)
        self.polish_logit_cap_coef = float(polish_logit_cap_coef)
        self.polish_logit_cap_half = float(polish_logit_cap_half)
        self.use_symlog_critic = bool(use_symlog_critic)
        self._sac_buf_capacity = None if sac_buf_capacity is None else int(sac_buf_capacity)
        self._sac_utd = None if sac_utd is None else int(sac_utd)
        self._sac_ctrl: SACPhaseController | None = None

        net_kwargs = {
            "sig_dim": self.global_signal_count,
            "map_channels": self.map_channels,
            "map_size": self.map_size,
            "base_ch": self.conv1_channels,
            "out_ch": self.conv2_channels,
            "map_feat": self.map_feat_size,
            "gru_dim": self.gru_dim,
            "stride1": self.stride1,
            "resblocks": self.resblocks,
        }
        self.online_net = PPORecurrentResNet(**net_kwargs).to(self.device)
        # Лёгкая копия весов для неблокирующего показа живой игры во время optimize()
        self.inference_net = PPORecurrentResNet(**net_kwargs).to(self.device)
        self._inference_lock = threading.Lock()
        self._step_cuda_graph_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._fast_infer_weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.ema_tau: float = float(PPO_EMA_TAU)
        self.ema_updates: int = 0
        self.ema_policy_state: dict[str, torch.Tensor] | None = None

        self._live_h = torch.zeros(1, 1, self.gru_dim, dtype=torch.float32, device=self.device)
        self._showcase_h = torch.zeros(1, 1, self.gru_dim, dtype=torch.float32, device=self.device)

        self.sync_inference_net()
        self._optimizer: torch.optim.Optimizer | None = None
        self._pending_optimizer_state: dict[str, object] | None = None

        self.total_updates = 0
        self.polish_mode = False
        self.polish_updates = 0
        self.last_loss = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_entropy = 0.0
        self.last_value = 0.0
        self.last_approx_kl = 0.0
        self.kl_early_stops = 0

        # Защита лучшего прогресса и трекер заполненности поля по картам
        self.best_window_size = PPO_BEST_WINDOW
        self.best_min_episodes = PPO_BEST_MIN_EPISODES
        self._recent_episode_scores: Deque[int] = deque(maxlen=self.best_window_size)
        self._recent_fill_ratios: Deque[float] = deque(maxlen=self.best_window_size)
        self._last_recent_avg_fill: float = 0.0
        self.best_avg_score: float = 0.0
        self.best_fill_ratio: float = 0.0
        self.best_fill_by_board: dict[int, float] = {}
        self.active_training_boards: tuple[int, ...] = ()
        self._primary_training_board: int = 0
        self._secondary_fill_windows: dict[int, Deque[float]] = {}
        self.best_policy_state: dict[str, torch.Tensor] | None = None
        self.best_policy_updates: int = 0
        self._episodes_since_best_check: int = 0
        self._degradation_streak: int = 0
        self.restores_from_best: int = 0
        self._board_adapt_boost: float = 0.0
        self._critic_warmup_updates: int = 0
        self._post_restore_cooldown: int = 0
        self._policy_restore_gen: int = 0

        self._rb_cap: int = 0
        self._rb_num_envs: int = 0
        self._rb_ptr: int = 0
        self._rb_sig: np.ndarray | None = None
        self._rb_map: np.ndarray | None = None
        self._rb_act: np.ndarray | None = None
        self._rb_logp: np.ndarray | None = None
        self._rb_rew: np.ndarray | None = None
        self._rb_done: np.ndarray | None = None
        self._rb_prev_done: np.ndarray | None = None
        self._rb_val: np.ndarray | None = None
        self._rb_h_in: np.ndarray | None = None

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        if self._optimizer is None:
            self._optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=self.base_lr, eps=1e-5)
            if isinstance(self._pending_optimizer_state, dict) and self._pending_optimizer_state:
                pending = self._pending_optimizer_state
                self._pending_optimizer_state = None
                try:
                    self._optimizer.load_state_dict(pending)
                    move_optimizer_state(self._optimizer, self.device)
                except Exception:
                    self._optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=self.base_lr, eps=1e-5)
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value: torch.optim.Optimizer) -> None:
        self._optimizer = value
        self._pending_optimizer_state = None

    def param_count(self) -> int:
        return sum(p.numel() for p in self.online_net.parameters())

    def reset_live_state(self) -> None:
        self._live_h.zero_()

    def reset_showcase_state(self) -> None:
        with self._inference_lock:
            self._showcase_h.zero_()

    def _global_best_fill(self) -> float:
        """Максимальная достигнутая заполненность по всем размерам карт."""
        best = float(self.best_fill_ratio)
        if self.best_fill_by_board:
            best = max(best, max(self.best_fill_by_board.values()))
        return best

    def set_active_training_boards(
        self,
        boards: Sequence[int] | None,
        *,
        primary_board: int | None = None,
    ) -> None:
        """Регистрирует активные размеры карт текущего обучения (одна карта или мультиборд)."""
        if not boards:
            self.active_training_boards = ()
            self._primary_training_board = int(primary_board) if primary_board is not None else 0
            return
        unique = tuple(sorted({int(b) for b in boards}))
        self.active_training_boards = unique
        self._primary_training_board = int(primary_board) if primary_board is not None else unique[0]

    def polish_readiness_status(self) -> tuple[float, int | None]:
        """Возвращает (min_fill, weakest_board) по всем активным картам для допуска к polish_mode."""
        if not self.active_training_boards:
            return self._global_best_fill(), None
        min_fill = 2.0
        weakest: int | None = None
        single = len(self.active_training_boards) == 1
        for bs in self.active_training_boards:
            bf = float(self.best_fill_by_board.get(bs, 0.0))
            if single or bs == self._primary_training_board:
                bf = max(bf, float(self.best_fill_ratio))
            if bf < min_fill:
                min_fill = bf
                weakest = bs
        return (min_fill if weakest is not None else self._global_best_fill()), weakest

    def polish_readiness_fill(self) -> float:
        """Минимальная заполненность среди всех активных карт обучения (порог готовности к polish_mode)."""
        return self.polish_readiness_status()[0]

    def _masked_policy_logits(
        self,
        logits: torch.Tensor,
        signals: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = valid_action_mask_from_signals(signals, danger_idx=self._danger_idx)
        return logits.masked_fill(~valid_mask, -1e9)

    def _masked_policy_logits_np(
        self,
        logits_np: np.ndarray,
        sig_np: np.ndarray,
        *,
        risk_sig: np.ndarray | None = None,
    ) -> np.ndarray:
        n_act = len(MODEL_ACTION_LABELS)
        if self._danger_idx is not None and sig_np.size > max(self._danger_idx):
            dangers = _gather_triplet_np(sig_np, self._danger_idx)
        elif risk_sig is not None and risk_sig.size >= DANGER_START_IDX + n_act:
            dangers = risk_sig[DANGER_START_IDX : DANGER_START_IDX + n_act]
        else:
            dangers = np.zeros(n_act, dtype=np.float32)

        valid = dangers < 0.5
        if not np.any(valid):
            valid = np.ones(n_act, dtype=np.bool_)
        adjusted = logits_np.astype(np.float32, copy=True)
        adjusted[~valid] = -1e9
        return adjusted

    @staticmethod
    def _softmax_np(x: np.ndarray) -> np.ndarray:
        shifted = x.astype(np.float64) - float(np.max(x))
        ex = np.exp(shifted)
        total = float(np.sum(ex))
        if total <= 0.0 or not np.isfinite(total):
            return np.full(x.shape, 1.0 / max(1, x.size), dtype=np.float32)
        return (ex / total).astype(np.float32)

    @property
    def sac_active(self) -> bool:
        return self.training_stage == "sac"

    @property
    def sac_polish_active(self) -> bool:
        return self.training_stage == "sac" and int(self.total_updates) >= int(SAC_POLISH_START_UPDATES)

    @property
    def c3_active(self) -> bool:
        return bool(
            self.polish_mode
            or self.sac_polish_active
            or (self.early_c3_start_updates >= 0 and int(self.total_updates) >= self.early_c3_start_updates)
        )

    @property
    def use_2a_v1_shaping(self) -> bool:
        return bool((self.polish_mode and not self.polish_no2a) or self.sac_polish_active)

    def _ensure_sac_controller(self) -> SACPhaseController:
        if self._sac_ctrl is None:
            kwargs: dict[str, Any] = {
                "device": self.device,
                "danger_idx": self._danger_idx,
                "tail_blocked_idx": self._tail_blocked_idx,
                "endgame_idx": self._endgame_idx,
                "gamma": self.gamma,
                "max_grad_norm": PPO_MAX_GRAD_NORM,
                "base_updates": max(1, int(self.polish_start_updates)),
            }
            if self._sac_buf_capacity is not None:
                kwargs["buf_capacity"] = self._sac_buf_capacity
            if self._sac_utd is not None:
                kwargs["utd"] = self._sac_utd
            self._sac_ctrl = SACPhaseController(self.online_net, **kwargs)
        return self._sac_ctrl

    def sac_chunk_completing(self) -> bool:
        if self._sac_ctrl is None:
            return False
        return (self._sac_ctrl._win_ptr + 1) >= self._sac_ctrl.seq_len

    def record_sac_step(
        self,
        states: np.ndarray,
        maps_nhwc: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        prev_dones: np.ndarray,
        h_in: torch.Tensor,
        eg_or_death_flags: np.ndarray,
        *,
        next_states: np.ndarray | None = None,
        next_maps_nhwc: np.ndarray | None = None,
        next_prev_dones: np.ndarray | None = None,
    ) -> bool:
        ctrl = self._ensure_sac_controller()
        scaled_rew = (rewards.astype(np.float32, copy=False) * float(PPO_REWARD_SCALE)).astype(np.float32, copy=False)
        return ctrl.record_step(
            states,
            maps_nhwc,
            actions,
            scaled_rew,
            dones,
            prev_dones,
            h_in,
            eg_or_death_flags,
            next_states=next_states,
            next_maps_nhwc=next_maps_nhwc,
            next_prev_dones=next_prev_dones,
        )

    def transition_sac_to_ppo_polish(self) -> None:
        """Плавный переход Фаза 1 (SAC-v3) -> Фаза 2 (PPO-Polish no2a) с прогревом Symlog-критика."""
        if self.ema_active and self.ema_policy_state is not None:
            load_matching_state(self.online_net, self.ema_policy_state)
            self.online_net.to(self.device)
        self.ema_policy_state = {
            k: v.detach().to(device=self.device, dtype=torch.float32).clone()
            for k, v in self.online_net.state_dict().items()
        }
        self.ema_updates = max(int(self.ema_updates), 200)
        self._sac_ctrl = None
        self.training_stage = "ppo"
        self.polish_mode = True
        self.polish_no2a = True
        self.polish_updates = 0
        self._optimizer = None
        self._pending_optimizer_state = None
        self._critic_warmup_updates = int(SAC_HANDOFF_CRITIC_WARMUP)
        self._policy_restore_gen += 1
        self.clear_rollout()
        self.sync_inference_net()

    def optimize_sac_cycle(self) -> float:
        ctrl = self._ensure_sac_controller()
        tot_loss, pi_loss, q_loss, ent = ctrl.optimize_cycle(
            int(self.total_updates) + 1,
            valid_mask_fn=valid_action_mask_from_signals,
            lcap_fn=compute_endgame_tb0_logit_cap_loss,
        )
        self.total_updates += 1
        self.last_loss = float(tot_loss)
        self.last_policy_loss = float(pi_loss)
        self.last_value_loss = float(q_loss)
        self.last_entropy = float(ent)
        self.last_approx_kl = 0.0
        self._update_ema_policy()
        self.sync_inference_net()
        if (
            self.polish_start_updates > 0
            and int(self.total_updates) >= int(self.polish_start_updates)
            and self.polish_readiness_fill() >= self.polish_min_fill
        ):
            self.transition_sac_to_ppo_polish()
        return self.last_loss

    def _current_lr(self) -> float:
        if self.sac_active:
            if self._sac_ctrl is not None:
                return self._sac_ctrl.current_lr(self.total_updates)
            prog = min(1.0, max(0.0, float(self.total_updates) / float(max(1, self.polish_start_updates))))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            return float(SAC_LR_MIN + (SAC_LR_START - SAC_LR_MIN) * cosine)
        if self.polish_mode:
            prog = min(1.0, max(0.0, float(self.polish_updates) / max(1.0, float(PPO_POLISH_DURATION_UPDATES))))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr = PPO_POLISH_LR_MIN + (PPO_POLISH_LR_START - PPO_POLISH_LR_MIN) * cosine
            if self._post_restore_cooldown > 0:
                lr *= 0.6
            return max(PPO_POLISH_LR_MIN, lr)

        prog = min(1.0, max(0.0, float(self.total_updates) / max(1.0, self.schedule_updates)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = self.lr_min + (self.base_lr - self.lr_min) * cosine
        if self.polish_start_updates > 0 and self.polish_readiness_fill() < self.polish_min_fill:
            lr = max(lr, PPO_POLISH_LR_START)
        if self._post_restore_cooldown > 0:
            lr *= 0.6
        if self._board_adapt_boost > 0.0:
            g_fill = self._global_best_fill()
            lr = min(max(lr, 6e-5) + self._board_adapt_boost * 4e-5, 1.3e-4 if g_fill >= 0.75 else self.base_lr)
        return max(self.lr_min, lr)

    def _current_ent_coef(self) -> float:
        if self.polish_mode:
            prog = min(1.0, max(0.0, float(self.polish_updates) / max(1.0, float(PPO_POLISH_DURATION_UPDATES))))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            return max(PPO_POLISH_ENT_MIN, PPO_POLISH_ENT_MIN + (PPO_POLISH_ENT_START - PPO_POLISH_ENT_MIN) * cosine)

        prog = min(1.0, max(0.0, float(self.total_updates) / max(1.0, self.schedule_updates)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        ent = self.ent_min + (self.ent_coef - self.ent_min) * cosine
        if self.polish_start_updates > 0 and self.polish_readiness_fill() < self.polish_min_fill:
            ent = max(ent, PPO_POLISH_ENT_START)
        if self._board_adapt_boost > 0.0:
            g_fill = self._global_best_fill()
            ent = (
                min(0.003, max(ent, self.ent_min + self._board_adapt_boost * 0.0022))
                if g_fill >= 0.75
                else max(ent, self.ent_min + self._board_adapt_boost * 0.004)
            )
        return max(self.ent_min, ent)

    def _current_clip_coef(self) -> float:
        if self.polish_mode:
            return min(self.clip_coef, 0.12)
        return self.clip_coef

    def _current_target_kl(self) -> float | None:
        return self.target_kl

    def reset_progress_tracker(self, *, keep_best_snapshot: bool = False) -> None:
        self._recent_episode_scores.clear()
        self._recent_fill_ratios.clear()
        self._last_recent_avg_fill = 0.0
        self._episodes_since_best_check = 0
        self._degradation_streak = 0
        self.reset_live_state()
        self.reset_showcase_state()
        if not keep_best_snapshot:
            self.best_avg_score = 0.0
            self.best_fill_ratio = 0.0
            self.best_fill_by_board.clear()
            self._secondary_fill_windows.clear()
            self.best_policy_state = None
            self.best_policy_updates = 0
            self._board_adapt_boost = 0.0
            self._critic_warmup_updates = 0
            self._post_restore_cooldown = 0
            self.polish_mode = False
            self.polish_updates = 0
            self.training_stage = "sac" if self.use_sac_base else "ppo"
            self.polish_no2a = bool(self.use_sac_base)
            self.polish_start_updates = int(SAC_BASE_UPDATES if self.use_sac_base else PPO_POLISH_START_UPDATES)
            self.early_c3_start_updates = int(
                SAC_EARLY_C3_START_UPDATES if self.use_sac_base else PPO_EARLY_C3_START_UPDATES
            )
            self._sac_ctrl = None
            self.ema_policy_state = None
            self.ema_updates = 0
            self.sync_inference_net()

    def on_board_size_changed(self, new_board_size: int) -> None:
        """Сбрасывает локальное окно метрик и скрытые состояния GRU при смене размера поля."""
        bs = int(new_board_size)
        prev_global_fill = self._global_best_fill()
        self._recent_episode_scores.clear()
        self._recent_fill_ratios.clear()
        self._last_recent_avg_fill = 0.0
        self._episodes_since_best_check = 0
        self._degradation_streak = 0
        self._post_restore_cooldown = 0
        self.reset_live_state()
        self.reset_showcase_state()
        self.best_fill_ratio = float(self.best_fill_by_board.get(bs, 0.0))
        self.best_avg_score = (
            max(0.0, self.best_fill_ratio * float(bs * bs) - 3.0)
            if self.best_fill_ratio > 0.0
            else 0.0
        )
        if not self.polish_mode:
            self.ema_policy_state = None
            self.ema_updates = 0
        self.sync_inference_net()
        if not self.polish_mode and self.best_fill_ratio < 0.70 and (self.total_updates >= 200 or prev_global_fill >= 0.70):
            self._board_adapt_boost = 1.0
            self._critic_warmup_updates = 6 if prev_global_fill >= 0.70 else 0
        else:
            self._board_adapt_boost = 0.0
            self._critic_warmup_updates = 0

    def record_full_episode(self, score: int, reason: str = "", board_size: int = 10) -> bool:
        """Отслеживает лучший средний результат по честным полным эпизодам."""
        bs = max(3, int(board_size))
        fill_ratio = min(1.0, float(int(score) + 3) / float(bs * bs))
        self._recent_episode_scores.append(int(score))
        self._recent_fill_ratios.append(fill_ratio)
        if len(self._recent_episode_scores) < self.best_min_episodes:
            return False

        avg_score = float(sum(self._recent_episode_scores)) / float(len(self._recent_episode_scores))
        avg_fill = float(sum(self._recent_fill_ratios)) / float(len(self._recent_fill_ratios))
        self._last_recent_avg_fill = avg_fill
        prev_board_best = float(self.best_fill_by_board.get(bs, 0.0))

        improved = avg_fill > prev_board_best or (bs == 10 and avg_score > self.best_avg_score)
        at_ceiling_refresh = (
            prev_board_best >= 0.995
            and avg_fill >= prev_board_best - 0.002
            and (int(self.total_updates) - int(self.best_policy_updates)) >= 50
        )
        if improved or at_ceiling_refresh:
            self.best_avg_score = max(self.best_avg_score, avg_score) if bs == 10 else avg_score
            self.best_fill_ratio = max(prev_board_best, avg_fill)
            self.best_fill_by_board[bs] = self.best_fill_ratio
            source_sd = self.ema_policy_state if self.ema_active else self.online_net.state_dict()
            self.best_policy_state = {
                k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                for k, v in source_sd.items()
            }
            self.best_policy_updates = int(self.total_updates)
            self._episodes_since_best_check = 0
            self._degradation_streak = 0
            return True

        self._episodes_since_best_check += 1
        if (
            self.best_policy_state is not None
            and self.best_fill_ratio >= 0.18
            and self._episodes_since_best_check >= 15
        ):
            self._episodes_since_best_check = 0
            if self.best_fill_ratio >= 0.98:
                is_degraded = (self.best_fill_ratio - avg_fill) >= 0.075
                need_streak = 3
            elif self.best_fill_ratio >= 0.92:
                is_degraded = (self.best_fill_ratio - avg_fill) >= 0.065
                need_streak = 2
            else:
                is_degraded = avg_fill < self.best_fill_ratio * 0.72 and (self.best_fill_ratio - avg_fill) >= 0.06
                need_streak = 2
            if is_degraded:
                self._degradation_streak += 1
                if self._degradation_streak >= need_streak:
                    self.restore_best_policy()
            else:
                self._degradation_streak = 0
        return False

    def record_secondary_episode(self, score: int, board_size: int) -> float:
        """Обновляет best_fill_by_board для второстепенных карт мультиборда по скользящему среднему."""
        bs = max(3, int(board_size))
        fill_ratio = min(1.0, float(int(score) + 3) / float(bs * bs))
        win = self._secondary_fill_windows.get(bs)
        if win is None:
            win = deque(maxlen=20)
            self._secondary_fill_windows[bs] = win
        win.append(fill_ratio)
        if len(win) < 10:
            return float(self.best_fill_by_board.get(bs, 0.0))
        avg_fill = float(sum(win)) / float(len(win))
        prev = float(self.best_fill_by_board.get(bs, 0.0))
        if avg_fill > prev:
            self.best_fill_by_board[bs] = avg_fill
            return avg_fill
        return prev

    @property
    def ema_active(self) -> bool:
        return self.ema_policy_state is not None and self.ema_updates >= PPO_EMA_MIN_UPDATES

    def _update_ema_policy(self) -> None:
        """Quality-Gated SWA->EMA сглаживание весов в зрелой фазе."""
        if self._global_best_fill() < PPO_EMA_START_FILL and not self.polish_mode:
            return
        if (
            self.ema_active
            and len(self._recent_fill_ratios) >= self.best_min_episodes
            and self.best_fill_ratio >= PPO_EMA_START_FILL
            and self._last_recent_avg_fill < (self.best_fill_ratio - 0.035)
        ):
            return
        with torch.no_grad():
            sd = self.online_net.state_dict()
            if self.ema_policy_state is None or self.ema_updates <= 0:
                self.ema_policy_state = {k: v.detach().to(device=self.device).clone() for k, v in sd.items()}
                self.ema_updates = 1
                return
            target_tau = PPO_EMA_POLISH_TAU if self.polish_mode else self.ema_tau
            eff_tau = min(target_tau, float(self.ema_updates) / float(self.ema_updates + 1))
            alpha = 1.0 - eff_tau
            for k, v in sd.items():
                ema_v = self.ema_policy_state.get(k)
                if ema_v is None or ema_v.shape != v.shape:
                    self.ema_policy_state[k] = v.detach().to(device=self.device).clone()
                elif v.is_floating_point():
                    ema_v.mul_(eff_tau).add_(v.detach().to(device=self.device, dtype=ema_v.dtype), alpha=alpha)
                else:
                    self.ema_policy_state[k] = v.detach().to(device=self.device).clone()
            self.ema_updates += 1

    def _pack_fast_infer_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        try:
            w_fuse = np.ascontiguousarray(state_dict["fuse.0.weight"].detach().to(device="cpu", dtype=torch.float32).numpy())
            w_ah1 = np.ascontiguousarray(state_dict["actor.0.weight"].detach().to(device="cpu", dtype=torch.float32).numpy())
            w_out = np.ascontiguousarray(state_dict["actor.2.weight"].detach().to(device="cpu", dtype=torch.float32).numpy())
            w_val = np.ascontiguousarray(state_dict["critic.2.weight"].detach().to(device="cpu", dtype=torch.float32).numpy())
            return w_fuse, w_ah1, w_out, w_val
        except Exception:
            return None

    def fast_graph_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Возвращает матрицы весов для отрисовки графа сети в UI."""
        return self._fast_infer_weights

    def sync_inference_net(self) -> None:
        source_state = (
            self.ema_policy_state
            if self.ema_active
            else self.online_net.state_dict()
        )
        state = {k: v.detach().to(device=self.device).clone() for k, v in source_state.items()}
        packed = self._pack_fast_infer_weights(state)
        with self._inference_lock:
            self.inference_net.load_state_dict(state)
            self.inference_net.eval()
        self._fast_infer_weights = packed

    def _pick_eval_action(
        self,
        probs_np: np.ndarray,
        sig_t: torch.Tensor | np.ndarray,
        masked_logits: torch.Tensor | np.ndarray | None = None,
        hunger_ratio: float | None = None,
        *,
        risk_sig: np.ndarray | None = None,
        rng: random.Random | None = None,
    ) -> tuple[int, bool, int]:
        """Fix #2: голодное сэмплирование строго между безопасными tb=0 ходами (0 Lookahead)."""
        greedy_action = int(np.argmax(probs_np))
        if isinstance(sig_t, np.ndarray):
            sig_np = sig_t.ravel()
        else:
            sig_np = sig_t.detach().cpu().numpy().ravel()

        temp = 0.0
        min_prob = PPO_HUNGRY_SAMPLE_MIN_PROB
        eff_hr: float | None = float(hunger_ratio) if hunger_ratio is not None else None
        if eff_hr is None and self._hunger_ratio_idx is not None and sig_np.size > self._hunger_ratio_idx:
            eff_hr = float(sig_np[self._hunger_ratio_idx])
        if eff_hr is not None:
            for thr, t_val, p_val in PPO_HUNGRY_ESCALATE_TIERS:
                if eff_hr >= thr:
                    temp = t_val
                    min_prob = p_val
                    break
        elif self._hunger_critical_idx is not None and sig_np.size > self._hunger_critical_idx and float(sig_np[self._hunger_critical_idx]) > 0.5:
            temp = PPO_CRIT_HUNGER_TEMP
            min_prob = PPO_HUNGRY_SAMPLE_MIN_PROB

        if temp > 0.0:
            if masked_logits is not None and temp > 1.0:
                if isinstance(masked_logits, np.ndarray):
                    scaled_np = self._softmax_np(masked_logits / float(temp)).astype(np.float64)
                else:
                    scaled_np = (
                        torch.softmax(masked_logits / float(temp), dim=-1)[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
            else:
                scaled_np = probs_np.astype(np.float64)

            n_act = len(MODEL_ACTION_LABELS)
            dng: np.ndarray | None = None
            tb: np.ndarray | None = None
            if (
                self._danger_idx is not None
                and self._tail_blocked_idx is not None
                and sig_np.size > max(max(self._danger_idx), max(self._tail_blocked_idx))
            ):
                dng = _gather_triplet_np(sig_np, self._danger_idx)
                tb = _gather_triplet_np(sig_np, self._tail_blocked_idx)
            elif risk_sig is not None and risk_sig.size >= TAIL_BLOCKED_START_IDX + n_act:
                dng = risk_sig[DANGER_START_IDX : DANGER_START_IDX + n_act]
                tb = risk_sig[TAIL_BLOCKED_START_IDX : TAIL_BLOCKED_START_IDX + n_act]

            if dng is not None and tb is not None:
                safe_tb0 = (dng < 0.5) & (tb < 0.5)
                if np.any(safe_tb0):
                    scaled_np = np.where(safe_tb0, scaled_np, 0.0)
                    s_sum = float(scaled_np.sum())
                    if s_sum > 0.0:
                        scaled_np = scaled_np / s_sum

            filtered = np.where(scaled_np >= min_prob, scaled_np, 0.0)
            total = float(filtered.sum())
            if total > 0.0:
                p_norm = filtered / total
                if int((p_norm > 0.0).sum()) >= 2:
                    if rng is not None:
                        chosen = int(rng.choices(range(len(p_norm)), weights=p_norm.tolist(), k=1)[0])
                    else:
                        chosen = int(np.random.choice(len(p_norm), p=p_norm))
                    return chosen, (chosen != greedy_action), greedy_action
        return greedy_action, False, greedy_action

    def _is_episode_start_sig(self, sig_np: np.ndarray) -> bool:
        if self._prev_act_idx is None:
            return False
        i0, i1, i2 = self._prev_act_idx
        if sig_np.size <= max(i0, i1, i2):
            return False
        return (float(sig_np[i0]) + float(sig_np[i1]) + float(sig_np[i2])) < 0.5

    def _prepare_single_obs(
        self,
        state: np.ndarray,
        ego_map: np.ndarray | None,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        sig_np = np.ascontiguousarray(state, dtype=np.float32).ravel()
        sig_t = torch.from_numpy(sig_np).to(self.device).unsqueeze(0)
        if ego_map is None:
            map_t = torch.zeros(
                (1, self.map_channels, self.map_size, self.map_size),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            arr = np.ascontiguousarray(ego_map, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[np.newaxis, ...]
            map_t = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
        return sig_np, sig_t, map_t

    @torch.inference_mode()
    def select_showcase_action(
        self,
        state: np.ndarray,
        *,
        ego_map: np.ndarray | None = None,
        hunger_ratio: float | None = None,
        risk_sig: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, bool, int]:
        """Неблокирующий выбор хода для показательной змейки и оценки на EMA-сети."""
        sig_np, sig_t, map_t = self._prepare_single_obs(state, ego_map)
        with self._inference_lock:
            if self._is_episode_start_sig(sig_np):
                self._showcase_h.zero_()
            self.inference_net.eval()
            logits, value, h_next = self.inference_net.forward_step(sig_t, map_t, self._showcase_h)
            self._showcase_h.copy_(h_next)
        logits_np = logits[0].detach().cpu().numpy().astype(np.float32)
        masked_np = self._masked_policy_logits_np(logits_np, sig_np, risk_sig=risk_sig)
        probs_np = self._softmax_np(masked_np)
        self.last_value = float(value[0].item()) if value.numel() else 0.0
        action, was_random, greedy_action = self._pick_eval_action(
            probs_np, sig_np, masked_np, hunger_ratio=hunger_ratio, risk_sig=risk_sig
        )
        return action, probs_np, was_random, greedy_action

    @torch.inference_mode()
    def select_best_action(
        self,
        state: np.ndarray,
        *,
        ego_map: np.ndarray | None = None,
        hunger_ratio: float | None = None,
        risk_sig: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, bool, int]:
        if self.ema_active:
            return self.select_showcase_action(
                state, ego_map=ego_map, hunger_ratio=hunger_ratio, risk_sig=risk_sig
            )
        return self.select_action(state, ego_map=ego_map, training=False)

    @torch.inference_mode()
    def select_action(
        self,
        state: np.ndarray,
        *,
        ego_map: np.ndarray | None = None,
        training: bool = True,
        snake_length: int = 3,
    ) -> tuple[int, np.ndarray, bool, int]:
        self.online_net.eval()
        sig_np, sig_t, map_t = self._prepare_single_obs(state, ego_map)
        if self._is_episode_start_sig(sig_np):
            self._live_h.zero_()
        logits, value, h_next = self.online_net.forward_step(sig_t, map_t, self._live_h)
        self._live_h.copy_(h_next)
        masked_logits = self._masked_policy_logits(logits, sig_t)
        probs = torch.softmax(masked_logits, dim=-1)
        greedy_action = int(torch.argmax(probs[0]).item())
        raw_val = float(value[0].item()) if value.numel() else 0.0
        if self.use_symlog_critic:
            self.last_value = float(math.copysign(math.expm1(min(abs(raw_val), 12.0)), raw_val))
        else:
            self.last_value = raw_val

        if training:
            dist = Categorical(probs=probs, validate_args=False)
            action = int(dist.sample().item())
            was_random = action != greedy_action
        else:
            action = greedy_action
            was_random = False
        return action, probs[0].detach().cpu().numpy().astype(np.float32), was_random, greedy_action

    def _get_step_cuda_graph(self, bsz: int) -> dict[str, Any] | None:
        """Возвращает или перехватывает CUDA/HIP Graph для статического батч-шага на GPU."""
        net = self.online_net
        can_use_graph = (
            self.device.type == "cuda"
            and bsz >= 8
            and type(net).forward_step is PPORecurrentResNet.forward_step
            and "forward_step" not in net.__dict__
        )
        if not can_use_graph:
            return None

        cache_key = (
            id(net),
            bsz,
            net.sig_dim,
            net.map_channels,
            net.map_size,
            net.gru_dim,
            int(net.stem[0].weight.data_ptr()),
        )
        entry = self._step_cuda_graph_cache.get(cache_key)
        if entry is not None:
            return entry

        try:
            with torch.no_grad():
                s_buf = torch.empty((bsz, net.sig_dim), dtype=torch.float32, device=self.device)
                m_nhwc_buf = torch.empty(
                    (bsz, net.map_size, net.map_size, net.map_channels),
                    dtype=torch.float32,
                    device=self.device,
                )
                m_buf = m_nhwc_buf.permute(0, 3, 1, 2)
                h_buf = torch.empty((1, bsz, net.gru_dim), dtype=torch.float32, device=self.device)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = net.forward_step(s_buf, m_buf, h_buf)
                torch.cuda.current_stream(device=self.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_log, out_val, out_h = net.forward_step(s_buf, m_buf, h_buf)
                    out_lv = torch.cat([out_log, out_val.unsqueeze(-1)], dim=-1)
                entry = {
                    "graph": graph,
                    "s_buf": s_buf,
                    "m_nhwc_buf": m_nhwc_buf,
                    "m_buf": m_buf,
                    "h_buf": h_buf,
                    "out_log": out_log,
                    "out_val": out_val,
                    "out_h": out_h,
                    "out_lv": out_lv,
                }
                self._step_cuda_graph_cache.clear()
                self._step_cuda_graph_cache[cache_key] = entry
                return entry
        except Exception:
            return None

    def _fast_step_eval(
        self,
        sig_t: torch.Tensor,
        map_t: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Использует кэшированный CUDA/HIP Graph на GPU для батч-инференса при статичной форме."""
        net = self.online_net
        bsz = int(sig_t.shape[0])
        if int(sig_t.shape[1]) != net.sig_dim or map_t.shape != (bsz, net.map_channels, net.map_size, net.map_size) or h_in.shape != (1, bsz, net.gru_dim):
            return net.forward_step(sig_t, map_t, h_in)
        entry = self._get_step_cuda_graph(bsz)
        if entry is None:
            return net.forward_step(sig_t, map_t, h_in)

        with torch.inference_mode():
            entry["s_buf"].copy_(sig_t)
            entry["m_buf"].copy_(map_t)
            entry["h_buf"].copy_(h_in)
            entry["graph"].replay()
            return entry["out_log"].clone(), entry["out_val"].clone(), entry["out_h"].clone()

    @torch.inference_mode()
    def select_batch_actions(
        self,
        states: np.ndarray,
        maps: np.ndarray | None = None,
        h_in: torch.Tensor | None = None,
        *,
        training: bool = True,
        maps_nhwc: np.ndarray | None = None,
        risk_states: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        if self.online_net.training:
            self.online_net.eval()
        bsz = int(states.shape[0])
        n_act = len(MODEL_ACTION_LABELS)
        graph_entry = (
            self._get_step_cuda_graph(bsz)
            if (maps_nhwc is not None and int(states.shape[1]) == self.online_net.sig_dim and self.map_channels == self.online_net.map_channels and self.map_size == self.online_net.map_size)
            else None
        )
        if graph_entry is not None and maps_nhwc is not None:
            graph_entry["s_buf"].copy_(torch.from_numpy(states))
            graph_entry["m_nhwc_buf"].copy_(torch.from_numpy(maps_nhwc))
            if h_in is None:
                graph_entry["h_buf"].zero_()
            else:
                graph_entry["h_buf"].copy_(h_in)
            graph_entry["graph"].replay()
            lv_np = graph_entry["out_lv"].cpu().numpy()
            logits_np = lv_np[:, :n_act]
            values_np = lv_np[:, n_act]
            h_next = graph_entry["out_h"].clone()
        else:
            sig_t = torch.from_numpy(states).to(self.device)
            if maps_nhwc is not None:
                map_t = torch.from_numpy(maps_nhwc).permute(0, 3, 1, 2).to(self.device)
            elif maps is not None:
                map_t = torch.from_numpy(maps).to(self.device)
            else:
                map_t = torch.zeros((bsz, self.map_channels, self.map_size, self.map_size), device=self.device)

            if h_in is None:
                h_in = torch.zeros(1, bsz, self.gru_dim, dtype=torch.float32, device=self.device)
            else:
                h_in = h_in.to(self.device)

            logits_t, values_t, h_next = self._fast_step_eval(sig_t, map_t, h_in)
            logits_np = logits_t.cpu().numpy()
            values_np = values_t.cpu().numpy()

        if self._danger_idx is not None and states.shape[1] > max(self._danger_idx):
            dangers = _gather_triplet_np(states, self._danger_idx)
        elif risk_states is not None and risk_states.shape[1] >= DANGER_START_IDX + n_act:
            dangers = risk_states[:, DANGER_START_IDX : DANGER_START_IDX + n_act]
        else:
            dangers = np.zeros((states.shape[0], n_act), dtype=np.float32)

        valid = dangers < 0.5
        none_valid = ~valid.any(axis=1, keepdims=True)
        valid = np.where(none_valid, True, valid)

        masked = np.where(valid, logits_np, -1e9).astype(np.float32, copy=False)
        shifted = masked - masked.max(axis=1, keepdims=True)
        ex = np.exp(shifted)
        sum_ex = ex.sum(axis=1, keepdims=True)
        log_probs_all = shifted - np.log(sum_ex)
        probs = ex / sum_ex
        greedy = probs.argmax(axis=1).astype(np.int64)

        bsz = states.shape[0]
        if training:
            cdf = probs.cumsum(axis=1)
            cdf[:, -1] = 1.0
            r = np.random.random((bsz, 1)).astype(np.float32)
            actions = (cdf < r).sum(axis=1).astype(np.int64)
        else:
            actions = greedy
        log_probs = log_probs_all[np.arange(bsz), actions].astype(np.float32, copy=False)
        values_out = values_np.astype(np.float32, copy=False)
        if self.use_symlog_critic:
            values_out = symexp_np(values_out)
        return (
            actions,
            log_probs,
            values_out,
            probs.astype(np.float32, copy=False),
            greedy,
            h_next,
        )

    @torch.inference_mode()
    def estimate_values(
        self,
        states: np.ndarray,
        maps: np.ndarray | None = None,
        h_in: torch.Tensor | None = None,
        *,
        maps_nhwc: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.online_net.training:
            self.online_net.eval()
        bsz = int(states.shape[0])
        graph_entry = (
            self._get_step_cuda_graph(bsz)
            if (maps_nhwc is not None and int(states.shape[1]) == self.online_net.sig_dim and self.map_channels == self.online_net.map_channels and self.map_size == self.online_net.map_size)
            else None
        )
        if graph_entry is not None and maps_nhwc is not None:
            graph_entry["s_buf"].copy_(torch.from_numpy(states))
            graph_entry["m_nhwc_buf"].copy_(torch.from_numpy(maps_nhwc))
            if h_in is None:
                graph_entry["h_buf"].zero_()
            else:
                graph_entry["h_buf"].copy_(h_in)
            graph_entry["graph"].replay()
            vals_np = graph_entry["out_val"].cpu().numpy().astype(np.float32, copy=False)
            return symexp_np(vals_np) if self.use_symlog_critic else vals_np
        sig_t = torch.from_numpy(states).to(self.device)
        if maps_nhwc is not None:
            map_t = torch.from_numpy(maps_nhwc).permute(0, 3, 1, 2).to(self.device)
        elif maps is not None:
            map_t = torch.from_numpy(maps).to(self.device)
        else:
            map_t = torch.zeros((bsz, self.map_channels, self.map_size, self.map_size), device=self.device)
        if h_in is None:
            h_in = torch.zeros(1, bsz, self.gru_dim, dtype=torch.float32, device=self.device)
        else:
            h_in = h_in.to(self.device)
        _, values_t, _ = self._fast_step_eval(sig_t, map_t, h_in)
        vals_np = values_t.cpu().numpy().astype(np.float32, copy=False)
        return symexp_np(vals_np) if self.use_symlog_critic else vals_np

    def effective_rollout_steps(self) -> int:
        return self.rollout_steps

    @property
    def rollout_buffer_len(self) -> int:
        return self._rb_ptr * (int(self._rb_sig.shape[1]) if self._rb_sig is not None else self.num_envs)

    @property
    def rollout_capacity(self) -> int:
        return self.rollout_steps * self.num_envs

    def _ensure_rollout_buffers(self, num_envs: int) -> None:
        if (
            self._rb_sig is not None
            and self._rb_sig.shape[0] == self.rollout_steps
            and self._rb_sig.shape[1] == num_envs
        ):
            return
        T, B = self.rollout_steps, int(num_envs)
        self._rb_sig = np.empty((T, B, self.global_signal_count), dtype=np.float32)
        self._rb_map = np.empty((T, B, self.map_size, self.map_size, self.map_channels), dtype=np.float32)
        self._rb_act = np.empty((T, B), dtype=np.int64)
        self._rb_logp = np.empty((T, B), dtype=np.float32)
        self._rb_rew = np.empty((T, B), dtype=np.float32)
        self._rb_done = np.empty((T, B), dtype=np.float32)
        self._rb_prev_done = np.empty((T, B), dtype=np.float32)
        self._rb_val = np.empty((T, B), dtype=np.float32)
        self._rb_h_in = np.empty((T, B, self.gru_dim), dtype=np.float32)
        self._rb_ptr = 0

    def clear_rollout(self) -> None:
        self._rb_ptr = 0
        if self._sac_ctrl is not None:
            self._sac_ctrl.clear_window()

    def store_rollout_step(
        self,
        states: np.ndarray,
        maps: np.ndarray | None,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        *,
        maps_nhwc: np.ndarray | None = None,
        prev_dones: np.ndarray | None = None,
        h_in: torch.Tensor | None = None,
    ) -> None:
        bsz = int(states.shape[0])
        self._ensure_rollout_buffers(bsz)
        idx = self._rb_ptr
        if idx >= self.rollout_steps:
            return
        assert self._rb_sig is not None
        assert self._rb_map is not None
        assert self._rb_act is not None
        assert self._rb_logp is not None
        assert self._rb_rew is not None
        assert self._rb_done is not None
        assert self._rb_prev_done is not None
        assert self._rb_val is not None
        assert self._rb_h_in is not None

        np.copyto(self._rb_sig[idx], states)
        if maps_nhwc is not None:
            np.copyto(self._rb_map[idx], maps_nhwc)
        elif maps is not None:
            np.copyto(self._rb_map[idx], maps.transpose(0, 2, 3, 1))
        else:
            self._rb_map[idx].fill(0.0)
        np.copyto(self._rb_act[idx], actions)
        np.copyto(self._rb_logp[idx], log_probs)
        np.multiply(rewards, PPO_REWARD_SCALE, out=self._rb_rew[idx])
        np.copyto(self._rb_done[idx], dones)
        if prev_dones is not None:
            np.copyto(self._rb_prev_done[idx], prev_dones)
        else:
            self._rb_prev_done[idx].fill(0.0)
        np.copyto(self._rb_val[idx], values)
        if idx % max(1, int(self.chunk_len)) == 0:
            if h_in is not None:
                np.copyto(self._rb_h_in[idx], h_in.squeeze(0).cpu().numpy())
            else:
                self._rb_h_in[idx].fill(0.0)
        self._rb_ptr = idx + 1

    def ready_to_optimize(self) -> bool:
        return self._rb_ptr >= self.rollout_steps

    def optimize(self, next_values: np.ndarray) -> float | None:
        if self._rb_ptr <= 0 or self._rb_sig is None:
            return None
        T = self._rb_ptr
        B = len(next_values)
        assert self._rb_map is not None and self._rb_act is not None and self._rb_logp is not None
        assert self._rb_rew is not None and self._rb_done is not None and self._rb_prev_done is not None
        assert self._rb_val is not None and self._rb_h_in is not None

        rewards = self._rb_rew[:T]
        dones = self._rb_done[:T]
        values = self._rb_val[:T]
        advantages = np.zeros((T, B), dtype=np.float32)
        last_gae = np.zeros(B, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            non_term = 1.0 - dones[t]
            nv = next_values if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * nv * non_term - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        adv_mean = float(advantages.mean())
        adv_std = float(advantages.std())
        advantages = ((advantages - adv_mean) / (adv_std + 1e-8)).astype(np.float32, copy=False)

        L = min(self.chunk_len, T)
        n_segs = max(1, T // L)
        T_use = n_segs * L
        C = n_segs * B

        def to_chunks_np(arr: np.ndarray) -> np.ndarray:
            sub = arr[:T_use].reshape(n_segs, L, B, *arr.shape[2:])
            return np.ascontiguousarray(np.swapaxes(sub, 1, 2).reshape(C, L, *arr.shape[2:]))

        def to_chunks(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(to_chunks_np(arr)).to(self.device)

        c_sig = to_chunks(self._rb_sig)
        c_map_nhwc = to_chunks(self._rb_map)  # (C, L, H, W, 6) — сохраняем NHWC для zero-copy channels_last
        c_act = to_chunks(self._rb_act)
        c_pdone_np = to_chunks_np(self._rb_prev_done)
        if self.device.type == "cuda":
            packed_np = np.stack(
                (
                    to_chunks_np(self._rb_logp),
                    to_chunks_np(self._rb_val),
                    to_chunks_np(advantages),
                    to_chunks_np(returns),
                    c_pdone_np,
                ),
                axis=0,
            )
            packed_t = torch.from_numpy(packed_np).to(self.device)
            c_logp, c_val, c_adv, c_ret, c_pdone = packed_t.unbind(0)
        else:
            c_logp = to_chunks(self._rb_logp)
            c_val = to_chunks(self._rb_val)
            c_adv = to_chunks(advantages)
            c_ret = to_chunks(returns)
            c_pdone = torch.from_numpy(c_pdone_np)
        h_starts = np.ascontiguousarray(self._rb_h_in[:T_use:L].reshape(C, self.gru_dim))
        c_h0 = torch.from_numpy(h_starts).to(self.device)

        cur_lr = self._current_lr()
        cur_ent = self._current_ent_coef()
        cur_clip = self._current_clip_coef()
        cur_tkl = self._current_target_kl()
        for pg in self.optimizer.param_groups:
            pg["lr"] = cur_lr

        ret_std = float(returns.std()) if returns.size > 1 else 1.0
        eff_vf_clip = max(self.vf_clip_coef, ret_std * 0.5) if self.vf_clip_coef > 0.0 else 0.0
        mb = max(1, min(self.minibatch_chunks, C))
        critic_only = self._critic_warmup_updates > 0
        use_fast_seq = (
            type(self.online_net).forward_seq is PPORecurrentResNet.forward_seq
            and "forward_seq" not in self.online_net.__dict__
        )

        self.online_net.train()
        tot_loss_t = torch.zeros((), dtype=torch.float32, device=self.device)
        pg_t = torch.zeros((), dtype=torch.float32, device=self.device)
        vf_t = torch.zeros((), dtype=torch.float32, device=self.device)
        ent_t = torch.zeros((), dtype=torch.float32, device=self.device)
        kl_t = torch.zeros((), dtype=torch.float32, device=self.device)
        val_t = torch.zeros((), dtype=torch.float32, device=self.device)
        updates_in_opt = 0
        early_stopped = False

        for _ in range(self.epochs):
            perm_cpu = torch.randperm(C)
            perm_np = perm_cpu.numpy()
            for start in range(0, C, mb):
                idx_cpu = perm_cpu[start : start + mb]
                idx_np = perm_np[start : start + mb]
                idx = idx_cpu.to(self.device)
                m = int(idx.numel())
                mb_has_done = bool(c_pdone_np[idx_np].any())
                pdone_mb = c_pdone[idx].transpose(0, 1)
                h0_mb = c_h0[idx].unsqueeze(0)

                if use_fast_seq:
                    sig_ml = c_sig[idx]
                    map_ml = c_map_nhwc[idx]
                    logits_seq, vals_seq, _ = self.online_net._forward_seq_nhwc_ml_to_lm(
                        sig_ml,
                        map_ml,
                        h0_mb,
                        pdone_mb,
                        has_done=mb_has_done,
                    )
                    sig_mb = sig_ml.transpose(0, 1)
                else:
                    sig_mb = c_sig[idx].transpose(0, 1)
                    map_mb = c_map_nhwc[idx].transpose(0, 1).contiguous().permute(0, 1, 4, 2, 3)
                    logits_seq, vals_seq, _ = self.online_net.forward_seq(sig_mb, map_mb, h0_mb, pdone_mb)

                masked_logits = self._masked_policy_logits(logits_seq, sig_mb)

                flat_logits = masked_logits.reshape(L * m, -1)
                log_probs_all = F.log_softmax(flat_logits, dim=-1)
                probs = log_probs_all.exp()

                act_mb = c_act[idx].transpose(0, 1).reshape(L * m)
                old_logp_mb = c_logp[idx].transpose(0, 1).reshape(L * m)
                adv_mb = c_adv[idx].transpose(0, 1).reshape(L * m)
                old_val_mb = c_val[idx].transpose(0, 1).reshape(L * m)
                ret_mb = c_ret[idx].transpose(0, 1).reshape(L * m)
                new_vals = vals_seq.reshape(L * m)

                new_logp = log_probs_all.gather(1, act_mb.unsqueeze(-1)).squeeze(-1)
                entropy = -torch.where(probs > 0.0, probs * log_probs_all, torch.zeros_like(probs)).sum(dim=-1).mean()

                log_ratio = new_logp - old_logp_mb
                ratio = log_ratio.exp()
                approx_kl_t = ((ratio - 1.0) - log_ratio).mean().detach()

                if not critic_only and cur_tkl is not None and updates_in_opt > 0:
                    if float(approx_kl_t.item()) > 1.5 * cur_tkl:
                        early_stopped = True
                        break

                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * torch.clamp(ratio, 1.0 - cur_clip, 1.0 + cur_clip)
                pg_loss = torch.max(pg1, pg2).mean()

                if self.use_symlog_critic:
                    ret_target = symlog_torch(ret_mb)
                    old_target = symlog_torch(old_val_mb)
                    v_clipped = old_target + torch.clamp(new_vals - old_target, -eff_vf_clip, eff_vf_clip)
                    v_unclipped = F.smooth_l1_loss(new_vals, ret_target, beta=1.0, reduction="none")
                    v_loss_clip = F.smooth_l1_loss(v_clipped, ret_target, beta=1.0, reduction="none")
                    v_loss = torch.max(v_unclipped, v_loss_clip).mean()
                    val_mean_t = symexp_torch(new_vals.detach()).mean()
                else:
                    v_clipped = old_val_mb + torch.clamp(new_vals - old_val_mb, -eff_vf_clip, eff_vf_clip)
                    v_unclipped = F.smooth_l1_loss(new_vals, ret_mb, beta=1.0, reduction="none")
                    v_loss_clip = F.smooth_l1_loss(v_clipped, ret_mb, beta=1.0, reduction="none")
                    v_loss = torch.max(v_unclipped, v_loss_clip).mean()
                    val_mean_t = new_vals.detach().mean()

                if critic_only:
                    loss = self.vf_coef * v_loss
                else:
                    loss = pg_loss - cur_ent * entropy + self.vf_coef * v_loss
                    if self.polish_mode and self.polish_logit_cap_coef > 0.0:
                        lcap_loss = compute_endgame_tb0_logit_cap_loss(
                            logits_seq,
                            sig_mb,
                            danger_idx=self._danger_idx,
                            tb_idx=self._tail_blocked_idx,
                            endgame_idx=self._endgame_idx,
                            margin_half_cap=self.polish_logit_cap_half,
                        )
                        loss = loss + self.polish_logit_cap_coef * lcap_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), PPO_MAX_GRAD_NORM)
                self.optimizer.step()

                tot_loss_t.add_(loss.detach())
                pg_t.add_(pg_loss.detach())
                vf_t.add_(v_loss.detach())
                ent_t.add_(entropy.detach())
                kl_t.add_(approx_kl_t)
                val_t.add_(val_mean_t)
                updates_in_opt += 1
            if early_stopped:
                break

        tot_loss_acc = float(tot_loss_t.item()) if updates_in_opt > 0 else 0.0
        pg_acc = float(pg_t.item()) if updates_in_opt > 0 else 0.0
        vf_acc = float(vf_t.item()) if updates_in_opt > 0 else 0.0
        ent_acc = float(ent_t.item()) if updates_in_opt > 0 else 0.0
        kl_acc = float(kl_t.item()) if updates_in_opt > 0 else 0.0
        val_acc = float(val_t.item()) if updates_in_opt > 0 else 0.0

        self._rb_ptr = 0
        if updates_in_opt == 0:
            return None

        if early_stopped:
            self.kl_early_stops += 1

        self.total_updates += 1
        if self.polish_mode:
            self.polish_updates += 1
        elif (
            self.polish_start_updates > 0
            and self.total_updates >= self.polish_start_updates
            and self.polish_readiness_fill() >= self.polish_min_fill
        ):
            # Автоматический переход к фазе полировки 2A-v1 после базового обучения и выхода в эндшпиль
            self.polish_mode = True
            self.polish_updates = 0

        if self._post_restore_cooldown > 0:
            self._post_restore_cooldown -= 1
        if self._critic_warmup_updates > 0:
            self._critic_warmup_updates -= 1
        else:
            self._update_ema_policy()
        if self._board_adapt_boost > 0.0:
            self._board_adapt_boost = max(0.0, self._board_adapt_boost - (1.0 / 120.0))

        self.last_loss = tot_loss_acc / updates_in_opt
        self.last_policy_loss = pg_acc / updates_in_opt
        self.last_value_loss = vf_acc / updates_in_opt
        self.last_entropy = ent_acc / updates_in_opt
        self.last_approx_kl = kl_acc / updates_in_opt
        self.last_value = val_acc / updates_in_opt
        self.sync_inference_net()
        return self.last_loss

    def restore_best_policy(self) -> bool:
        if self.best_policy_state is None:
            return False
        load_matching_state(self.online_net, self.best_policy_state)
        self.online_net.to(self.device)
        if self._global_best_fill() >= PPO_EMA_START_FILL:
            self.ema_policy_state = {
                k: v.detach().to(device=self.device).clone()
                for k, v in self.online_net.state_dict().items()
            }
            self.ema_updates = max(PPO_EMA_MIN_UPDATES, 10)
        else:
            self.ema_policy_state = None
            self.ema_updates = 0
        self._post_restore_cooldown = 40
        self.sync_inference_net()
        if self._sac_ctrl is not None:
            self._sac_ctrl.sync_target_from_online()
        self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=self._current_lr(), eps=1e-5)
        self.clear_rollout()
        self.reset_live_state()
        self.reset_showcase_state()
        self._recent_episode_scores.clear()
        self._recent_fill_ratios.clear()
        self._last_recent_avg_fill = self.best_fill_ratio
        self._episodes_since_best_check = 0
        self._degradation_streak = 0
        self.restores_from_best += 1
        self._policy_restore_gen += 1
        return True

    def move_to_device(self, device: torch.device) -> None:
        device = _normalize_torch_device(device)
        if device == self.device:
            return
        self._step_cuda_graph_cache.clear()
        self.device = device
        self.online_net = self.online_net.to(self.device)
        self._live_h = self._live_h.to(self.device)
        if self.ema_policy_state is not None:
            self.ema_policy_state = {k: v.to(self.device) for k, v in self.ema_policy_state.items()}
        with self._inference_lock:
            self._showcase_h = self._showcase_h.to(self.device)
            self.inference_net = self.inference_net.to(self.device)
        if self._optimizer is not None:
            move_optimizer_state(self._optimizer, self.device)
        if self._sac_ctrl is not None:
            self._sac_ctrl.move_to_device(self.device)

    @torch.inference_mode()
    def snapshot(
        self,
        state: np.ndarray,
        ego_map: np.ndarray | None = None,
        *,
        use_inference_net: bool = False,
    ) -> dict[str, np.ndarray]:
        sig_np, sig_t, map_t = self._prepare_single_obs(state, ego_map)
        if use_inference_net:
            is_ep_start = self._is_episode_start_sig(sig_np)
            with self._inference_lock:
                h_cur = torch.zeros_like(self._showcase_h) if is_ep_start else self._showcase_h.clone()
                self.inference_net.eval()
                activations = self.inference_net.forward_with_activations(sig_t, map_t, h=h_cur)
        else:
            h_cur = torch.zeros_like(self._live_h) if self._is_episode_start_sig(sig_np) else self._live_h.clone()
            self.online_net.eval()
            activations = self.online_net.forward_with_activations(sig_t, map_t, h=h_cur)

        logits_np = activations["output"].detach().cpu().numpy().astype(np.float32)
        masked_np = self._masked_policy_logits_np(logits_np, sig_np)
        probs_np = self._softmax_np(masked_np)
        val_np = activations["value"].detach().cpu().numpy().astype(np.float32).reshape(-1)
        if self.use_symlog_critic:
            val_np = symexp_np(val_np)
        self.last_value = float(val_np[0]) if val_np.size else 0.0
        return {
            "input": activations["input"].detach().cpu().numpy().astype(np.float32),
            "map_features": activations["map_features"].detach().cpu().numpy().astype(np.float32),
            "hidden1": activations["hidden1"].detach().cpu().numpy().astype(np.float32),
            "hidden2": activations["hidden2"].detach().cpu().numpy().astype(np.float32),
            "critic_hidden2": activations["critic_hidden2"].detach().cpu().numpy().astype(np.float32),
            "output": probs_np,
            "value": val_np,
        }

    def export_checkpoint(self) -> dict[str, object]:
        policy_cpu = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in self.online_net.state_dict().items()}
        if self._optimizer is not None:
            opt_state: object = self._optimizer.state_dict()
        elif isinstance(self._pending_optimizer_state, dict):
            opt_state = self._pending_optimizer_state
        else:
            opt_state = {}
        payload: dict[str, object] = {
            "arch": "PPO-v2-MinGRU",
            "map_size": int(self.map_size),
            "map_channels": int(self.map_channels),
            "base_ch": int(self.conv1_channels),
            "out_ch": int(self.conv2_channels),
            "map_feat": int(self.map_feat_size),
            "gru_dim": int(self.gru_dim),
            "stride1": int(self.stride1),
            "resblocks": int(self.resblocks),
            "sig_dim": int(self.global_signal_count),
            "signal_labels": list(self.signal_labels),
            "policy_net": policy_cpu,
            "optimizer": opt_state,
            "total_updates": int(self.total_updates),
            "training_stage": str(self.training_stage),
            "polish_mode": bool(self.polish_mode),
            "polish_no2a": bool(self.polish_no2a),
            "polish_updates": int(self.polish_updates),
            "polish_start_updates": int(self.polish_start_updates),
            "value_transform": "symlog" if self.use_symlog_critic else "linear",
            "last_loss": float(self.last_loss),
            "last_policy_loss": float(self.last_policy_loss),
            "last_value_loss": float(self.last_value_loss),
            "last_entropy": float(self.last_entropy),
            "last_approx_kl": float(self.last_approx_kl),
            "kl_early_stops": int(self.kl_early_stops),
            "best_avg_score": float(self.best_avg_score),
            "best_fill_ratio": float(self.best_fill_ratio),
            "best_fill_by_board": {str(k): float(v) for k, v in self.best_fill_by_board.items()},
            "best_policy_updates": int(self.best_policy_updates),
            "restores_from_best": int(self.restores_from_best),
            "ema_updates": int(self.ema_updates),
        }
        if self.ema_policy_state is not None and self.ema_updates > 0:
            payload["ema_policy_net"] = {
                k: v.detach().to(device="cpu", dtype=torch.float32)
                for k, v in self.ema_policy_state.items()
            }
        if self.best_policy_state is not None:
            payload["best_policy_net"] = {
                k: v.detach().to(device="cpu", dtype=torch.float32)
                for k, v in self.best_policy_state.items()
            }
        if self.sac_active and self._sac_ctrl is not None:
            payload["sac_state"] = self._sac_ctrl.export_state()
        return payload

    def import_checkpoint(self, payload: dict[str, object]) -> None:
        self._step_cuda_graph_cache.clear()
        policy_state = payload.get("policy_net")
        if not isinstance(policy_state, dict):
            policy_state = payload.get("online_net")
        load_matching_state(self.online_net, policy_state if isinstance(policy_state, dict) else None)
        optimizer_state = payload.get("optimizer")
        if isinstance(optimizer_state, dict) and optimizer_state:
            if self._optimizer is None:
                self._pending_optimizer_state = optimizer_state
            else:
                try:
                    self._optimizer.load_state_dict(optimizer_state)
                    move_optimizer_state(self._optimizer, self.device)
                except Exception:
                    self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=self.base_lr, eps=1e-5)
        else:
            self._optimizer = None
            self._pending_optimizer_state = None
        self.total_updates = int(payload.get("total_updates", 0) or 0)
        self.polish_updates = int(payload.get("polish_updates", 0) or 0)
        ckpt_stage = str(payload.get("training_stage", "") or "").strip().lower()
        if ckpt_stage in ("sac", "ppo"):
            self.training_stage = ckpt_stage
        else:
            self.training_stage = "ppo"
        if "polish_no2a" in payload:
            self.polish_no2a = bool(payload.get("polish_no2a", False))
        else:
            self.polish_no2a = bool(self.training_stage == "sac")
        if "polish_start_updates" in payload:
            try:
                self.polish_start_updates = int(payload.get("polish_start_updates", self.polish_start_updates))
            except (TypeError, ValueError):
                pass
        else:
            self.polish_start_updates = int(SAC_BASE_UPDATES if self.training_stage == "sac" else PPO_POLISH_START_UPDATES)
        self.early_c3_start_updates = int(
            SAC_EARLY_C3_START_UPDATES if self.training_stage == "sac" else PPO_EARLY_C3_START_UPDATES
        )
        self._sac_ctrl = None
        if self.training_stage == "sac":
            ctrl = self._ensure_sac_controller()
            sac_state = payload.get("sac_state")
            ctrl.import_state(sac_state if isinstance(sac_state, dict) else None)
        self.last_loss = float(payload.get("last_loss", 0.0) or 0.0)
        self.last_policy_loss = float(payload.get("last_policy_loss", 0.0) or 0.0)
        self.last_value_loss = float(payload.get("last_value_loss", 0.0) or 0.0)
        self.last_entropy = float(payload.get("last_entropy", 0.0) or 0.0)
        self.last_approx_kl = float(payload.get("last_approx_kl", 0.0) or 0.0)
        self.kl_early_stops = int(payload.get("kl_early_stops", 0) or 0)
        self.best_avg_score = float(payload.get("best_avg_score", 0.0) or 0.0)
        self.best_fill_ratio = float(payload.get("best_fill_ratio", 0.0) or 0.0)
        raw_bfb = payload.get("best_fill_by_board", {})
        self.best_fill_by_board = {}
        if isinstance(raw_bfb, dict):
            for k, v in raw_bfb.items():
                try:
                    self.best_fill_by_board[int(k)] = float(v)
                except (TypeError, ValueError):
                    continue
        if self.best_fill_ratio <= 0.0 and self.best_avg_score > 0.0:
            self.best_fill_ratio = min(1.0, (self.best_avg_score + 3.0) / 100.0)
            self.best_fill_by_board.setdefault(10, self.best_fill_ratio)
        if "polish_mode" in payload:
            self.polish_mode = bool(payload.get("polish_mode", False))
        else:
            self.polish_mode = bool(
                self.polish_start_updates > 0
                and self.total_updates >= self.polish_start_updates
                and self._global_best_fill() >= self.polish_min_fill
            )
        self.best_policy_updates = int(payload.get("best_policy_updates", 0) or 0)
        self.restores_from_best = int(payload.get("restores_from_best", 0) or 0)
        best_state = payload.get("best_policy_net")
        if isinstance(best_state, dict) and best_state:
            self.best_policy_state = {
                k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                for k, v in best_state.items()
                if torch.is_tensor(v)
            }
        else:
            self.best_policy_state = None
        ema_state = payload.get("ema_policy_net")
        if not isinstance(ema_state, dict):
            ema_state = payload.get("ema_net")
        ema_updates = int(payload.get("ema_updates", 0) or 0)
        if isinstance(ema_state, dict) and ema_state and ema_updates > 0:
            self.ema_policy_state = {
                k: v.detach().to(device=self.device, dtype=torch.float32).clone()
                for k, v in ema_state.items()
                if torch.is_tensor(v)
            }
            self.ema_updates = ema_updates
        else:
            self.ema_policy_state = None
            self.ema_updates = 0
        self._recent_episode_scores.clear()
        self._recent_fill_ratios.clear()
        self._secondary_fill_windows.clear()
        self._last_recent_avg_fill = 0.0
        self.last_value = 0.0
        self._episodes_since_best_check = 0
        self._degradation_streak = 0
        self._board_adapt_boost = 0.0
        ckpt_vt = str(payload.get("value_transform", "linear") or "linear")
        self._critic_warmup_updates = (
            6 if (self.use_symlog_critic and ckpt_vt != "symlog" and self.total_updates > 0) else 0
        )
        self._post_restore_cooldown = 0
        self._policy_restore_gen += 1
        raw_labels = payload.get("signal_labels")
        if isinstance(raw_labels, (list, tuple)) and len(raw_labels) == self.global_signal_count:
            self.signal_labels = tuple(str(name) for name in raw_labels)
            self._label_to_idx = {name: i for i, name in enumerate(self.signal_labels)}
            self._danger_idx = _resolve_triplet_indices(
                self._label_to_idx, ("danger_forward", "danger_left", "danger_right")
            )
            self._tail_blocked_idx = _resolve_triplet_indices(
                self._label_to_idx, ("tail_blocked_forward", "tail_blocked_left", "tail_blocked_right")
            )
            self._tcr_idx = _resolve_triplet_indices(
                self._label_to_idx, ("tail_comp_ratio_forward", "tail_comp_ratio_left", "tail_comp_ratio_right")
            )
            self._prev_act_idx = _resolve_triplet_indices(
                self._label_to_idx, ("prev_act_forward", "prev_act_left", "prev_act_right")
            )
            self._hunger_critical_idx = self._label_to_idx.get("hunger_critical")
            self._hunger_ratio_idx = self._label_to_idx.get("hunger_ratio")
            self._endgame_idx = self._label_to_idx.get("endgame")
            if all(name in PPO_FEATURE_ID_BY_NAME for name in self.signal_labels):
                self.feature_ids_array = np.asarray(ppo_feature_indices(self.signal_labels), dtype=np.int32)
            else:
                self.feature_ids_array = None
        self.reset_live_state()
        self.reset_showcase_state()
        self.clear_rollout()
        self.sync_inference_net()


def build_multiboard_layout(primary_board: int, num_envs: int = PPO_NUM_ENVS) -> tuple[int, ...]:
    """Строит взвешенную раскладку карт с упором на выбранную карту и якорем на 10x10."""
    n = max(1, int(num_envs))
    primary = max(6, int(primary_board))
    if n < 3:
        return tuple([primary] * n)

    if primary == 10:
        weights: list[tuple[int, float]] = [(10, 8.0), (15, 4.0), (20, 4.0)]
    elif primary == 15:
        weights = [(15, 8.0), (10, 5.0), (20, 3.0)]
    elif primary == 20:
        weights = [(20, 7.0), (10, 6.0), (15, 3.0)]
    elif primary >= 25:
        weights = [(primary, 6.0), (10, 6.0), (15, 2.0), (20, 2.0)]
    else:
        weights = [(primary, 8.0), (10, 4.0), (15, 2.0), (20, 2.0)]

    total_w = sum(w for _, w in weights)
    counts: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    assigned = 0
    for bs, w in weights:
        exact = (w / total_w) * n
        c = int(exact)
        counts[bs] = c
        assigned += c
        remainders.append((exact - c, bs))

    remainders.sort(key=lambda item: item[0], reverse=True)
    for _, bs in remainders:
        if assigned >= n:
            break
        counts[bs] += 1
        assigned += 1

    if counts.get(primary, 0) < 2 and n >= 4:
        for _, bs in reversed(remainders):
            if bs != primary and counts.get(bs, 0) > 1:
                counts[bs] -= 1
                counts[primary] = counts.get(primary, 0) + 1
                if counts[primary] >= 2:
                    break

    primary_cnt = counts.get(primary, 0)
    if primary_cnt >= 2:
        layout: list[int] = [primary] * (primary_cnt - 1)
        for bs, _ in weights:
            if bs != primary and counts.get(bs, 0) > 0:
                layout.extend([bs] * counts[bs])
        layout.append(primary)
    else:
        layout = [primary] * primary_cnt
        for bs, _ in weights:
            if bs != primary and counts.get(bs, 0) > 0:
                layout.extend([bs] * counts[bs])
    return tuple(layout[:n])


def format_multiboard_summary(slot_boards: list[int] | tuple[int, ...], primary_board: int | None = None) -> str:
    """Форматирует раскладку слотов в компактную строку вида `16×10 + 8×15 + 8×20`."""
    if not slot_boards:
        return ""
    counts: dict[int, int] = {}
    for bs in slot_boards:
        b = int(bs)
        counts[b] = counts.get(b, 0) + 1
    ordered: list[int] = []
    if primary_board is not None and int(primary_board) in counts:
        ordered.append(int(primary_board))
    for bs in sorted(counts.keys()):
        if bs not in ordered:
            ordered.append(bs)
    return " + ".join(f"{counts[bs]}×{bs}" for bs in ordered)


def _pick_ponr_snap(ring: deque[tuple[int, dict[str, object]]], step_now: int, board_size: int) -> dict[str, object] | None:
    target = max(0, int(step_now) - 8)
    best_snap: dict[str, object] | None = None
    best_dist = 10**9
    for s_step, st in ring:
        if s_step > step_now - 2 or bool(st.get("done", False)) or int(st.get("board_size", board_size)) != board_size:
            continue
        d = abs(s_step - target)
        if d < best_dist:
            best_dist = d
            best_snap = st
    if best_snap is not None:
        return best_snap
    for _, st in ring:
        if not bool(st.get("done", False)) and int(st.get("board_size", board_size)) == board_size:
            return st
    return None


class ParallelPPORunner:
    """Параллельный сборщик rollout-батчей Gen-2 PPO-v2-GRU с Failure-Replay и PONR-майнингом."""

    def __init__(
        self,
        num_envs: int,
        board_size: int,
        *,
        board_sizes: list[int] | tuple[int, ...] | None = None,
        env_factory: Callable[[int], Any] = SnakeEnv,
        action_labels: tuple[str, ...] = MODEL_ACTION_LABELS,
        replay_env_count: int | None = None,
        failure_min_score: int = PPO_FAILURE_MIN_SCORE,
        failure_buffer_maxlen: int = PPO_FAILURE_BUFFER_MAXLEN,
        failure_snapshot_interval: int = PPO_FAILURE_SNAPSHOT_INTERVAL,
        failure_rewind_target: int = PPO_FAILURE_REWIND_TARGET,
        gru_dim: int = PPO_GRU_DIM,
        suppress_stochastic_boards: set[int] | None = None,
    ) -> None:
        self.num_envs = max(1, int(num_envs))
        self.board_size = int(board_size)
        self.env_factory = env_factory
        self.action_labels = action_labels
        self.gru_dim = int(gru_dim)
        self.suppress_stochastic_boards: set[int] = set(suppress_stochastic_boards or ())
        if replay_env_count is None:
            if self.num_envs >= 8:
                self.replay_env_count = 2
            elif self.num_envs >= 4:
                self.replay_env_count = 1
            else:
                self.replay_env_count = 0
        else:
            self.replay_env_count = max(0, min(self.num_envs - 1, int(replay_env_count)))
        self.failure_min_score = int(failure_min_score)
        self.failure_buffer_maxlen = max(1, int(failure_buffer_maxlen))
        self.failure_snapshot_interval = max(1, int(failure_snapshot_interval))
        self.failure_rewind_target = max(1, int(failure_rewind_target))

        self.slot_boards: list[int] = []
        self.is_multiboard: bool = False
        self._multiboard_replay_slots: set[int] = set()
        self.envs: list[Any] = []
        self.episode_rewards: list[float] = []
        self.recent_random_flags: list[Deque[bool]] = []
        self._state_snapshots: list[Deque[tuple[int, dict[str, object]]]] = []
        self._ponr_ring: list[Deque[tuple[int, dict[str, object]]]] = []
        self._ponr_snap: list[dict[str, object] | None] = []
        self.is_replay_env: list[bool] = []
        self._active_replay_entry: list[dict[str, Any] | None] = []
        self.failure_buffers_by_board: dict[int, Deque[dict[str, Any]]] = {}
        self.endgame_buffers_by_board: dict[int, Deque[dict[str, Any]]] = {}
        self.failure_replay_buffer: Deque[dict[str, Any]] = deque(maxlen=self.failure_buffer_maxlen)
        self.endgame_failure_buffer: Deque[dict[str, Any]] = deque(maxlen=PPO_FAILURE_ENDGAME_MAXLEN)
        self.failure_replays_completed = 0
        self.display_index = 0
        self._last_leader_switch_at = time.monotonic()
        self.last_probs: np.ndarray | None = None
        self.last_greedy_actions: np.ndarray | None = None
        self.last_profile_ms: dict[str, float] = {}
        self.last_completed_env_payload: dict[str, Any] | None = None

        self.prev_actions = np.full(self.num_envs, -1, dtype=np.int32)
        self.prev_dones = np.ones(self.num_envs, dtype=np.float32)
        self.h_states = torch.zeros(1, self.num_envs, self.gru_dim, dtype=torch.float32)

        self._polish_mining_initialized = False
        self._next_polish_mine_upd = 0
        self._polish_sweep_idx = 0
        self._sac_polish_initialized = False
        self._next_sac_mine_upd = 0
        self._sac_sweep_idx = 0
        self._seen_restore_gen = -1
        self._step_eg_or_death = np.zeros(self.num_envs, dtype=np.float32)

        self._batch_states: np.ndarray | None = None
        self._batch_risk_states: np.ndarray | None = None
        self._batch_tail_dists: np.ndarray | None = None
        self._ponr_was_tb0: list[bool] = [False for _ in range(self.num_envs)]
        self._batch_maps: np.ndarray | None = None
        self._batch_maps_nhwc: np.ndarray | None = None
        self._pb_max_cells: int = 0
        self._pb_max_rh: int = 0
        self._pb_win: int = 0
        self._pb_board_sizes: np.ndarray | None = None
        self._pb_snakes_xy: np.ndarray | None = None
        self._pb_snake_lens: np.ndarray | None = None
        self._pb_dirs: np.ndarray | None = None
        self._pb_foods_xy: np.ndarray | None = None
        self._pb_steps_nf: np.ndarray | None = None
        self._pb_h_lims: np.ndarray | None = None
        self._pb_tt_xy: np.ndarray | None = None
        self._pb_tt_lens: np.ndarray | None = None
        self._pb_rh_xy: np.ndarray | None = None
        self._pb_rh_lens: np.ndarray | None = None
        self._pb_rh_counts: np.ndarray | None = None
        self._slot_obs_sync_keys: list[tuple[int, int, int, int, int] | None] = [
            None for _ in range(self.num_envs)
        ]
        self._pb_blk: np.ndarray | None = None
        self._pb_vis: np.ndarray | None = None
        self._pb_q: np.ndarray | None = None
        self._pb_par: np.ndarray | None = None
        self._pb_ttl: np.ndarray | None = None
        self._pb_reach: np.ndarray | None = None
        self._pb_tmp_sig: np.ndarray | None = None
        self._pb_tmp_area: np.ndarray | None = None
        self._pb_tmp_ego: np.ndarray | None = None
        self._pb2_blk: np.ndarray | None = None
        self._pb2_vis: np.ndarray | None = None
        self._pb2_q: np.ndarray | None = None
        self._pb2_par: np.ndarray | None = None
        self._pb2_ttl: np.ndarray | None = None
        self._pb2_reach: np.ndarray | None = None
        self._pb2_tmp_sig: np.ndarray | None = None
        self._pb2_tmp_area: np.ndarray | None = None
        self._pb2_tmp_cand: np.ndarray | None = None
        self._pb2_tmp_ego: np.ndarray | None = None
        self._pb2_tmp_pool: np.ndarray | None = None
        self._step_rewards = np.zeros(self.num_envs, dtype=np.float32)
        self._step_dones = np.zeros(self.num_envs, dtype=np.float32)
        self._configure_slots(self.board_size, board_sizes=board_sizes)

    def _configure_slots(
        self,
        board_size: int,
        *,
        board_sizes: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.board_size = int(board_size)
        if board_sizes is not None and len(board_sizes) == self.num_envs:
            self.slot_boards = [int(b) for b in board_sizes]
        else:
            self.slot_boards = [self.board_size for _ in range(self.num_envs)]

        unique_boards = sorted(set(self.slot_boards))
        self.is_multiboard = len(unique_boards) > 1
        self._multiboard_replay_slots = set()
        if self.is_multiboard and self.replay_env_count > 0:
            counts_by_bs: dict[int, int] = {}
            last_idx_by_bs: dict[int, int] = {}
            for idx, bs in enumerate(self.slot_boards):
                counts_by_bs[bs] = counts_by_bs.get(bs, 0) + 1
                last_idx_by_bs[bs] = idx
            for bs, cnt in counts_by_bs.items():
                if cnt >= 2:
                    self._multiboard_replay_slots.add(last_idx_by_bs[bs])

        self.envs = [self.env_factory(bs) for bs in self.slot_boards]
        self.episode_rewards = [0.0 for _ in range(self.num_envs)]
        self.recent_random_flags = [deque(maxlen=12) for _ in range(self.num_envs)]
        self._state_snapshots = [deque(maxlen=8) for _ in range(self.num_envs)]
        self._ponr_ring = [deque(maxlen=8) for _ in range(self.num_envs)]
        self._ponr_snap = [None for _ in range(self.num_envs)]
        self._ponr_was_tb0 = [False for _ in range(self.num_envs)]
        self.is_replay_env = [False for _ in range(self.num_envs)]
        self._active_replay_entry = [None for _ in range(self.num_envs)]

        self.prev_actions.fill(-1)
        self.prev_dones.fill(1.0)
        self.h_states.zero_()
        self._polish_mining_initialized = False
        self._sac_polish_initialized = False
        self._seen_restore_gen = -1

        self.failure_buffers_by_board = {
            bs: deque(maxlen=self.failure_buffer_maxlen) for bs in unique_boards
        }
        self.endgame_buffers_by_board = {
            bs: deque(maxlen=PPO_FAILURE_ENDGAME_MAXLEN) for bs in unique_boards
        }
        if self.board_size not in self.failure_buffers_by_board:
            self.failure_buffers_by_board[self.board_size] = deque(maxlen=self.failure_buffer_maxlen)
            self.endgame_buffers_by_board[self.board_size] = deque(maxlen=PPO_FAILURE_ENDGAME_MAXLEN)
        self.failure_replay_buffer = self.failure_buffers_by_board[self.board_size]
        self.endgame_failure_buffer = self.endgame_buffers_by_board[self.board_size]
        self.failure_replays_completed = 0
        self.display_index = 0
        self.last_completed_env_payload = None
        self._pb_board_sizes = None
        self._slot_obs_sync_keys = [None for _ in range(self.num_envs)]

    def multiboard_summary(self) -> str:
        if not self.is_multiboard:
            return ""
        return format_multiboard_summary(self.slot_boards, primary_board=self.board_size)

    def _is_replay_slot(self, idx: int, *, active_count: int | None = None) -> bool:
        if self.is_multiboard:
            if active_count is not None and int(active_count) <= 0:
                return False
            return idx in self._multiboard_replay_slots
        cnt = self.replay_env_count if active_count is None else max(0, min(self.replay_env_count, int(active_count)))
        return cnt > 0 and idx >= (self.num_envs - cnt)

    def clear_failure_buffer(self) -> None:
        for buf in self.failure_buffers_by_board.values():
            buf.clear()
        for buf in self.endgame_buffers_by_board.values():
            buf.clear()
        self._active_replay_entry = [None for _ in range(self.num_envs)]
        for snap_q in self._state_snapshots:
            snap_q.clear()
        for snap_q in self._ponr_ring:
            snap_q.clear()
        self._ponr_snap = [None for _ in range(self.num_envs)]
        self._ponr_was_tb0 = [False for _ in range(self.num_envs)]

    def reset_all(
        self,
        board_size: int | None = None,
        *,
        board_sizes: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        target_bs = self.board_size if board_size is None else int(board_size)
        if board_sizes is None and board_size is None and self.is_multiboard:
            board_sizes = list(self.slot_boards)
        self._configure_slots(target_bs, board_sizes=board_sizes)

    def leader_env(self) -> Any:
        return self.envs[self.display_index]

    def update_leader(self) -> int:
        now = time.monotonic()
        cur = self.display_index
        cur_valid = (
            0 <= cur < self.num_envs
            and not self.is_replay_env[cur]
            and self.slot_boards[cur] == self.board_size
            and self.envs[cur].step_count > 0
        )

        best_idx = 0
        best_key = (-1, -1, -1, -1)
        for idx, env in enumerate(self.envs):
            primary_priority = 1 if self.slot_boards[idx] == self.board_size else 0
            honest_priority = 0 if self.is_replay_env[idx] else 1
            key = (primary_priority, honest_priority, int(env.score), int(env.step_count))
            if key > best_key:
                best_key = key
                best_idx = idx

        if cur_valid and best_idx != cur:
            cur_score = int(self.envs[cur].score)
            best_score = int(self.envs[best_idx].score)
            if (now - self._last_leader_switch_at) < 2.0 or (best_score - cur_score) < 10:
                return cur

        if best_idx != cur:
            self._last_leader_switch_at = now
        self.display_index = best_idx
        return best_idx

    def _pick_failure_rewind_snapshot(
        self,
        idx: int,
        death_step: int,
        *,
        rewind_target: int | None = None,
    ) -> dict[str, object] | None:
        snaps = self._state_snapshots[idx]
        if not snaps:
            return None
        slot_bs = self.slot_boards[idx]
        rewind = self.failure_rewind_target if rewind_target is None else max(2, int(rewind_target))
        target_step = max(0, death_step - rewind)
        best_state: dict[str, object] | None = None
        best_dist = 10**9
        for snap_step, state in snaps:
            if snap_step >= death_step - 2:
                continue
            if bool(state.get("done", False)):
                continue
            if int(state.get("board_size", slot_bs)) != slot_bs:
                continue
            dist = abs(snap_step - target_step)
            if dist < best_dist:
                best_dist = dist
                best_state = state
        return best_state

    def _sample_failure_entry(self, idx: int) -> tuple[dict[str, object] | None, dict[str, Any] | None]:
        slot_bs = self.slot_boards[idx]
        fail_buf = self.failure_buffers_by_board.get(slot_bs, self.failure_replay_buffer)
        end_buf = self.endgame_buffers_by_board.get(slot_bs, self.endgame_failure_buffer)
        if self.is_multiboard:
            use_endgame = len(end_buf) > 0 and (len(fail_buf) == 0 or random.random() < 0.5)
        else:
            use_endgame = len(end_buf) > 0 and (idx == self.num_envs - 1 or len(fail_buf) == 0)
        buf = end_buf if use_endgame else fail_buf
        if not buf:
            return None, None
        items = list(buf)
        weights = []
        for item in items:
            if isinstance(item, dict) and "state" in item and isinstance(item["state"], dict):
                fails = int(item.get("fails", 0))
                weights.append(max(0.05, 1.0 / (1.0 + 0.5 * fails)))
            else:
                weights.append(0.25)
        chosen = random.choices(items, weights=weights, k=1)[0]
        if isinstance(chosen, dict) and "state" in chosen and isinstance(chosen["state"], dict):
            return chosen["state"], chosen
        return chosen, None

    def _reset_env_slot(
        self,
        idx: int,
        *,
        active_replay_count: int | None = None,
        zero_h: bool = True,
    ) -> None:
        env = self.envs[idx]
        slot_bs = self.slot_boards[idx]
        self.episode_rewards[idx] = 0.0
        self.recent_random_flags[idx].clear()
        self._state_snapshots[idx].clear()
        self._ponr_ring[idx].clear()
        self._ponr_snap[idx] = None
        self._ponr_was_tb0[idx] = False
        self._active_replay_entry[idx] = None
        self.prev_actions[idx] = -1
        self.prev_dones[idx] = 1.0
        if zero_h:
            self.h_states[:, idx, :].zero_()

        fail_buf = self.failure_buffers_by_board.get(slot_bs, self.failure_replay_buffer)
        end_buf = self.endgame_buffers_by_board.get(slot_bs, self.endgame_failure_buffer)
        has_any_failure = len(fail_buf) > 0 or len(end_buf) > 0
        if self._is_replay_slot(idx, active_count=active_replay_count) and has_any_failure:
            saved_state, entry_ref = self._sample_failure_entry(idx)
            if saved_state is not None:
                env.load_state(saved_state)
                self.prev_actions[idx] = int(getattr(env, "last_relative_action", -1))
            else:
                env.reset(return_obs=False)
            if saved_state is None or env.done or int(env.board_size) != slot_bs:
                env.reset(return_obs=False)
                self.prev_actions[idx] = -1
                self.is_replay_env[idx] = False
            else:
                self.is_replay_env[idx] = True
                self._active_replay_entry[idx] = entry_ref
        else:
            env.reset(return_obs=False)
            self.is_replay_env[idx] = False

    def _ensure_parallel_bfs_buffers(self, map_sz: int, map_ch: int, *, need_rh_xy: bool = False) -> None:
        max_cells = max((int(env.board_size) * int(env.board_size) for env in self.envs), default=100)
        b = self.num_envs
        max_rh = max(64, max_cells * 3) if need_rh_xy else 1
        has_rh_xy = self._pb_rh_xy is not None and self._pb_rh_xy.shape[1] >= max_rh
        if (
            self._pb_board_sizes is not None
            and self._pb_max_cells == max_cells
            and self._pb_win == map_sz
            and self._pb_rh_counts is not None
            and self._batch_maps_nhwc is not None
            and self._batch_maps_nhwc.shape == (b, map_sz, map_sz, map_ch)
            and ((not need_rh_xy) or has_rh_xy)
        ):
            return
        self._pb_max_cells = max_cells
        self._pb_max_rh = max_rh
        self._pb_win = map_sz
        self._pb_board_sizes = np.array([int(env.board_size) for env in self.envs], dtype=np.int32)
        self._pb_snakes_xy = np.zeros((b, max_cells, 2), dtype=np.int32)
        self._pb_snake_lens = np.zeros(b, dtype=np.int32)
        self._pb_dirs = np.zeros(b, dtype=np.int32)
        self._pb_foods_xy = np.zeros((b, 2), dtype=np.int32)
        self._pb_steps_nf = np.zeros(b, dtype=np.int32)
        self._pb_h_lims = np.zeros(b, dtype=np.float64)
        self._pb_tt_xy = np.zeros((b, 4, 2), dtype=np.int32)
        self._pb_tt_lens = np.zeros(b, dtype=np.int32)
        self._pb_rh_counts = np.zeros((b, max_cells), dtype=np.int32)
        self._pb_rh_xy = np.zeros((b, max_rh, 2), dtype=np.int32) if need_rh_xy else None
        self._pb_rh_lens = np.zeros(b, dtype=np.int32) if need_rh_xy else None
        self._pb_blk = np.zeros(max_cells, dtype=np.int32)
        self._pb_vis = np.zeros(max_cells, dtype=np.int32)
        self._pb_q = np.zeros(max_cells, dtype=np.int32)
        self._pb_par = np.zeros(max_cells, dtype=np.int32)
        self._pb_ttl = np.zeros(max_cells, dtype=np.float32)
        self._pb_reach = np.zeros(max_cells, dtype=np.float32)
        self._pb_tmp_sig = np.zeros(34, dtype=np.float32)
        self._pb_tmp_area = np.zeros(3, dtype=np.float32)
        self._pb_tmp_ego = np.zeros((4, map_sz, map_sz), dtype=np.float32)
        self._pb2_blk = None
        self._batch_maps_nhwc = np.empty((b, map_sz, map_sz, map_ch), dtype=np.float32)
        self._slot_obs_sync_keys = [None for _ in range(b)]

    def _ensure_parallel_prange_buffers(self, map_sz: int) -> None:
        b = self.num_envs
        max_cells = self._pb_max_cells
        if self._pb2_blk is not None and self._pb2_blk.shape == (b, max_cells) and self._pb2_tmp_ego is not None and self._pb2_tmp_ego.shape[2] == map_sz:
            return
        self._pb2_blk = np.zeros((b, max_cells), dtype=np.int32)
        self._pb2_vis = np.zeros((b, max_cells), dtype=np.int32)
        self._pb2_q = np.zeros((b, max_cells), dtype=np.int32)
        self._pb2_par = np.zeros((b, max_cells), dtype=np.int32)
        self._pb2_ttl = np.zeros((b, max_cells), dtype=np.float32)
        self._pb2_reach = np.zeros((b, max_cells), dtype=np.float32)
        self._pb2_tmp_sig = np.zeros((b, 34), dtype=np.float32)
        self._pb2_tmp_area = np.zeros((b, 3), dtype=np.float32)
        self._pb2_tmp_cand = np.zeros((b, 19), dtype=np.float32)
        self._pb2_tmp_ego = np.zeros((b, 4, map_sz, map_sz), dtype=np.float32)
        self._pb2_tmp_pool = np.zeros((b, 74), dtype=np.float32)

    def _fill_batch_obs_nhwc(self, agent: PPOAgent) -> tuple[np.ndarray, np.ndarray]:
        sig_dim = int(agent.global_signal_count)
        risk_dim = len(GLOBAL_SIGNAL_LABELS)
        map_sz = int(agent.map_size)
        map_ch = int(agent.map_channels)
        if self._batch_states is None or self._batch_states.shape != (self.num_envs, sig_dim):
            self._batch_states = np.empty((self.num_envs, sig_dim), dtype=np.float32)
        if self._batch_risk_states is None or self._batch_risk_states.shape != (self.num_envs, risk_dim):
            self._batch_risk_states = np.empty((self.num_envs, risk_dim), dtype=np.float32)
        if self._batch_tail_dists is None or self._batch_tail_dists.shape != (self.num_envs,):
            self._batch_tail_dists = np.empty(self.num_envs, dtype=np.int32)

        feature_ids = getattr(agent, "feature_ids_array", None)
        if (
            NUMBA_AVAILABLE
            and feature_ids is not None
            and sig_dim == int(feature_ids.shape[0])
            and map_ch == PPO_MAP_CHANNELS
        ):
            use_fast_rhgrid = all(hasattr(env, "_fast_batch_views") for env in self.envs)
            self._ensure_parallel_bfs_buffers(map_sz, map_ch, need_rh_xy=not use_fast_rhgrid)
            assert self._pb_board_sizes is not None
            assert self._pb_snakes_xy is not None
            assert self._pb_snake_lens is not None
            assert self._pb_dirs is not None
            assert self._pb_foods_xy is not None
            assert self._pb_steps_nf is not None
            assert self._pb_h_lims is not None
            assert self._pb_tt_xy is not None
            assert self._pb_tt_lens is not None
            assert self._batch_maps_nhwc is not None

            if use_fast_rhgrid:
                assert self._pb_rh_counts is not None
                for b_i, env in enumerate(self.envs):
                    bs = int(env.board_size)
                    self._pb_board_sizes[b_i] = bs
                    self._pb_dirs[b_i] = int(env.direction)
                    self._pb_foods_xy[b_i, 0] = int(env.food[0])
                    self._pb_foods_xy[b_i, 1] = int(env.food[1])
                    self._pb_steps_nf[b_i] = int(env.steps_without_food)
                    self._pb_h_lims[b_i] = max(1.0, float(hunger_budget_for(env.score, bs)))

                    snake_xy, tt_xy, rh_grid = env._fast_batch_views()
                    rev = int(getattr(env, "_fast_sync_rev", -1))
                    sc = int(env.step_count)
                    sl = int(snake_xy.shape[0])
                    slot_key = (id(env), rev, sc, bs, sl)
                    if self._slot_obs_sync_keys[b_i] != slot_key:
                        self._slot_obs_sync_keys[b_i] = slot_key
                        self._pb_snake_lens[b_i] = sl
                        if sl > 0:
                            self._pb_snakes_xy[b_i, :sl] = snake_xy
                        tl = int(tt_xy.shape[0])
                        self._pb_tt_lens[b_i] = tl
                        if tl > 0:
                            self._pb_tt_xy[b_i, :tl] = tt_xy
                        cells = bs * bs
                        if cells > 0:
                            self._pb_rh_counts[b_i, :cells] = rh_grid
            else:
                assert self._pb_rh_xy is not None
                assert self._pb_rh_lens is not None
                for b_i, env in enumerate(self.envs):
                    bs = int(env.board_size)
                    self._pb_board_sizes[b_i] = bs
                    sl = len(env.snake)
                    self._pb_snake_lens[b_i] = sl
                    self._pb_snakes_xy[b_i, :sl] = env.snake
                    self._pb_dirs[b_i] = int(env.direction)
                    self._pb_foods_xy[b_i, 0] = int(env.food[0])
                    self._pb_foods_xy[b_i, 1] = int(env.food[1])
                    self._pb_steps_nf[b_i] = int(env.steps_without_food)
                    self._pb_h_lims[b_i] = max(1.0, float(hunger_budget_for(env.score, bs)))
                    tl = len(env.tail_track)
                    self._pb_tt_lens[b_i] = tl
                    if tl:
                        self._pb_tt_xy[b_i, :tl] = env.tail_track
                    rh = env.recent_heads
                    n_rh = len(rh)
                    if n_rh <= self._pb_max_rh:
                        self._pb_rh_lens[b_i] = n_rh
                        if n_rh:
                            self._pb_rh_xy[b_i, :n_rh] = rh
                    else:
                        self._pb_rh_lens[b_i] = self._pb_max_rh
                        self._pb_rh_xy[b_i, : self._pb_max_rh] = list(rh)[-self._pb_max_rh :]

            if self.num_envs >= 4 and numba_get_num_threads() > 1:
                self._ensure_parallel_prange_buffers(map_sz)
                assert self._pb2_blk is not None
                assert self._pb2_vis is not None
                assert self._pb2_q is not None
                assert self._pb2_par is not None
                assert self._pb2_ttl is not None
                assert self._pb2_reach is not None
                assert self._pb2_tmp_sig is not None
                assert self._pb2_tmp_area is not None
                assert self._pb2_tmp_cand is not None
                assert self._pb2_tmp_ego is not None
                assert self._pb2_tmp_pool is not None
                if use_fast_rhgrid:
                    assert self._pb_rh_counts is not None
                    compute_batch_ppo_spec_rhgrid_parallel_numba(
                        self._pb_board_sizes,
                        self._pb_snakes_xy,
                        self._pb_snake_lens,
                        self._pb_dirs,
                        self._pb_foods_xy,
                        self._pb_steps_nf,
                        self._pb_h_lims,
                        self._pb_tt_xy,
                        self._pb_tt_lens,
                        self._pb_rh_counts,
                        self.prev_actions,
                        feature_ids,
                        map_sz,
                        self._pb2_blk,
                        self._pb2_vis,
                        self._pb2_q,
                        self._pb2_par,
                        self._pb2_ttl,
                        self._pb2_reach,
                        self._pb2_tmp_sig,
                        self._pb2_tmp_area,
                        self._pb2_tmp_cand,
                        self._pb2_tmp_ego,
                        self._pb2_tmp_pool,
                        self._batch_states,
                        self._batch_risk_states,
                        self._batch_maps_nhwc,
                        self._batch_tail_dists,
                    )
                else:
                    assert self._pb_rh_xy is not None
                    assert self._pb_rh_lens is not None
                    compute_batch_ppo_spec_with_tdist_parallel_numba(
                        self._pb_board_sizes,
                        self._pb_snakes_xy,
                        self._pb_snake_lens,
                        self._pb_dirs,
                        self._pb_foods_xy,
                        self._pb_steps_nf,
                        self._pb_h_lims,
                        self._pb_tt_xy,
                        self._pb_tt_lens,
                        self._pb_rh_xy,
                        self._pb_rh_lens,
                        self.prev_actions,
                        feature_ids,
                        map_sz,
                        self._pb2_blk,
                        self._pb2_vis,
                        self._pb2_q,
                        self._pb2_par,
                        self._pb2_ttl,
                        self._pb2_reach,
                        self._pb2_tmp_sig,
                        self._pb2_tmp_area,
                        self._pb2_tmp_cand,
                        self._pb2_tmp_ego,
                        self._pb2_tmp_pool,
                        self._batch_states,
                        self._batch_risk_states,
                        self._batch_maps_nhwc,
                        self._batch_tail_dists,
                    )
            elif use_fast_rhgrid:
                assert self._pb_rh_counts is not None
                compute_batch_ppo_spec_rhgrid_numba(
                    self._pb_board_sizes,
                    self._pb_snakes_xy,
                    self._pb_snake_lens,
                    self._pb_dirs,
                    self._pb_foods_xy,
                    self._pb_steps_nf,
                    self._pb_h_lims,
                    self._pb_tt_xy,
                    self._pb_tt_lens,
                    self._pb_rh_counts,
                    self.prev_actions,
                    feature_ids,
                    map_sz,
                    self._pb_blk,
                    self._pb_vis,
                    self._pb_q,
                    self._pb_par,
                    self._pb_ttl,
                    self._pb_reach,
                    self._pb_tmp_sig,
                    self._pb_tmp_area,
                    self._pb_tmp_ego,
                    self._batch_states,
                    self._batch_risk_states,
                    self._batch_maps_nhwc,
                    self._batch_tail_dists,
                )
            else:
                assert self._pb_rh_xy is not None
                assert self._pb_rh_lens is not None
                compute_batch_ppo_spec_with_tdist_numba(
                    self._pb_board_sizes,
                    self._pb_snakes_xy,
                    self._pb_snake_lens,
                    self._pb_dirs,
                    self._pb_foods_xy,
                    self._pb_steps_nf,
                    self._pb_h_lims,
                    self._pb_tt_xy,
                    self._pb_tt_lens,
                    self._pb_rh_xy,
                    self._pb_rh_lens,
                    self.prev_actions,
                    feature_ids,
                    map_sz,
                    self._pb_blk,
                    self._pb_vis,
                    self._pb_q,
                    self._pb_par,
                    self._pb_ttl,
                    self._pb_reach,
                    self._pb_tmp_sig,
                    self._pb_tmp_area,
                    self._pb_tmp_ego,
                    self._batch_states,
                    self._batch_risk_states,
                    self._batch_maps_nhwc,
                    self._batch_tail_dists,
                )
            return self._batch_states, self._batch_maps_nhwc

        self._batch_tail_dists = None

        if self._batch_maps is None or self._batch_maps.shape != (self.num_envs, map_ch, map_sz, map_sz):
            self._batch_maps = np.empty((self.num_envs, map_ch, map_sz, map_sz), dtype=np.float32)
        if self._batch_maps_nhwc is None or self._batch_maps_nhwc.shape != (self.num_envs, map_sz, map_sz, map_ch):
            self._batch_maps_nhwc = np.empty((self.num_envs, map_sz, map_sz, map_ch), dtype=np.float32)
        agent_labels = getattr(agent, "signal_labels", None)
        for idx, env in enumerate(self.envs):
            self._batch_risk_states[idx] = env.get_extra_signals()
            if feature_ids is not None and sig_dim == int(feature_ids.shape[0]):
                self._batch_states[idx] = env.get_ppo_signals(feature_ids=feature_ids)
            elif agent_labels is not None and len(agent_labels) == sig_dim and all(
                name in PPO_FEATURE_ID_BY_NAME for name in agent_labels
            ):
                self._batch_states[idx] = env.get_ppo_signals(signal_labels=agent_labels)
            else:
                full = env.get_ppo_signals()
                self._batch_states[idx] = full[:sig_dim] if full.size >= sig_dim else np.pad(full, (0, sig_dim - full.size))
            self._batch_maps[idx] = env.get_egocentric_map(map_sz)
        np.copyto(self._batch_maps_nhwc, self._batch_maps.transpose(0, 2, 3, 1))
        return self._batch_states, self._batch_maps_nhwc

    def _run_sac_polish_mining(self, agent: PPOAgent, *, should_abort: Callable[[], bool] | None = None) -> bool:
        boards_present = set(self.slot_boards)
        targets = [b for b in (10, 15) if b in boards_present]
        if not targets:
            targets = [int(self.board_size)]
        for bs in targets:
            if should_abort is not None and should_abort():
                return False
            eps = 64 if bs == 10 else 24
            b_envs = 32 if bs == 10 else 24
            res = mine_greedy_failures_ponr(
                agent,
                self,
                board_size=bs,
                episodes=eps,
                batch_envs=b_envs,
                mine_seed=150000 + self._sac_sweep_idx * 97 + bs,
                should_abort=should_abort,
            )
            if res.get("aborted") or (should_abort is not None and should_abort()):
                return False
        self._sac_sweep_idx += 1
        return True

    def _run_polish_mining(self, agent: PPOAgent, *, should_abort: Callable[[], bool] | None = None) -> bool:
        boards_present = set(self.slot_boards)
        no2a_mode = bool(getattr(agent, "polish_no2a", False))
        if 10 in boards_present:
            if should_abort is not None and should_abort():
                return False
            res10 = mine_greedy_failures_ponr(
                agent,
                self,
                board_size=10,
                episodes=192,
                batch_envs=64,
                mine_seed=200000 + self._polish_sweep_idx * 97 + 10,
                should_abort=should_abort,
            )
            if res10.get("aborted") or (should_abort is not None and should_abort()):
                return False
        elif no2a_mode:
            if should_abort is not None and should_abort():
                return False
            bs_only = int(self.board_size)
            res_b = mine_greedy_failures_ponr(
                agent,
                self,
                board_size=bs_only,
                episodes=64 if bs_only <= 15 else 24,
                batch_envs=32 if bs_only <= 15 else 16,
                mine_seed=200000 + self._polish_sweep_idx * 97 + bs_only,
                should_abort=should_abort,
            )
            if res_b.get("aborted") or (should_abort is not None and should_abort()):
                return False
        if (not no2a_mode) and (15 in boards_present):
            if should_abort is not None and should_abort():
                return False
            res15 = mine_greedy_failures_ponr(
                agent,
                self,
                board_size=15,
                episodes=24,
                batch_envs=24,
                mine_seed=200000 + self._polish_sweep_idx * 97 + 15,
                should_abort=should_abort,
            )
            if res15.get("aborted") or (should_abort is not None and should_abort()):
                return False
        self._polish_sweep_idx += 1
        return True

    def step_alive(self, agent: PPOAgent, *, should_abort: Callable[[], bool] | None = None) -> list[dict[str, Any]]:
        agent.set_active_training_boards(self.slot_boards, primary_board=self.board_size)
        cur_restore_gen = int(getattr(agent, "_policy_restore_gen", 0))
        if self._seen_restore_gen >= 0 and cur_restore_gen != self._seen_restore_gen:
            self.h_states.zero_()
            self.prev_dones.fill(1.0)
        self._seen_restore_gen = cur_restore_gen

        if agent.sac_active:
            if agent.sac_polish_active and not self._sac_polish_initialized:
                if self._sac_sweep_idx == 0 and int(agent.total_updates) > int(SAC_POLISH_START_UPDATES):
                    self._sac_sweep_idx = (int(agent.total_updates) - int(SAC_POLISH_START_UPDATES)) // max(
                        1, int(SAC_POLISH_MINE_INTERVAL)
                    )
                suppress = {bs for bs in (10, 15) if bs in self.failure_buffers_by_board}
                if not suppress and self.board_size in self.failure_buffers_by_board:
                    suppress = {int(self.board_size)}
                if suppress:
                    self.suppress_stochastic_boards = suppress
                    for bs in suppress:
                        self.failure_buffers_by_board[bs].clear()
                        if bs in self.endgame_buffers_by_board:
                            self.endgame_buffers_by_board[bs].clear()
                    if not self._run_sac_polish_mining(agent, should_abort=should_abort):
                        return []
                    for idx in range(self.num_envs):
                        if self._is_replay_slot(idx):
                            self._reset_env_slot(idx)
                self._sac_polish_initialized = True
                self._next_sac_mine_upd = int(agent.total_updates) + int(SAC_POLISH_MINE_INTERVAL)
        elif agent.polish_mode and not self._polish_mining_initialized:
            if self._polish_sweep_idx == 0 and int(getattr(agent, "polish_updates", 0)) > 0:
                self._polish_sweep_idx = int(agent.polish_updates) // max(1, int(PPO_POLISH_MINE_INTERVAL))
            no2a_mode = bool(getattr(agent, "polish_no2a", False))
            if no2a_mode:
                suppress = (
                    {10}
                    if 10 in self.failure_buffers_by_board
                    else ({int(self.board_size)} if self.board_size in self.failure_buffers_by_board else set())
                )
            else:
                suppress = {bs for bs in (10, 15) if bs in self.failure_buffers_by_board}
            self.suppress_stochastic_boards = set(suppress)
            if suppress:
                for bs in suppress:
                    self.failure_buffers_by_board[bs].clear()
                    if bs in self.endgame_buffers_by_board:
                        self.endgame_buffers_by_board[bs].clear()
                if not self._run_polish_mining(agent, should_abort=should_abort):
                    return []
                for idx in range(self.num_envs):
                    if self._is_replay_slot(idx) and self.slot_boards[idx] in suppress:
                        self._reset_env_slot(idx)
            self._polish_mining_initialized = True
            self._next_polish_mine_upd = int(agent.total_updates) + PPO_POLISH_MINE_INTERVAL

        agent_dev = _normalize_torch_device(getattr(agent, "device", None))
        if self.h_states.shape[2] != agent.gru_dim or self.h_states.device != agent_dev:
            self.h_states = torch.zeros(1, self.num_envs, agent.gru_dim, dtype=torch.float32, device=agent_dev)

        states, maps_nhwc = self._fill_batch_obs_nhwc(agent)
        risk_states = self._batch_risk_states
        assert risk_states is not None
        chunk_mod = max(1, int(getattr(agent, "chunk_len", 1)))
        need_h_in = agent.sac_active or ((int(getattr(agent, "_rb_ptr", 0)) % chunk_mod) == 0)
        h_in_snap = self.h_states.clone() if need_h_in else None
        prev_dones_step = self.prev_dones.copy()

        actions, log_probs, values, probs_np, greedy_actions, h_next = agent.select_batch_actions(
            states,
            None,
            self.h_states,
            training=True,
            maps_nhwc=maps_nhwc,
            risk_states=risk_states,
        )
        self.last_probs = probs_np
        self.last_greedy_actions = greedy_actions

        step_rewards = self._step_rewards
        step_dones = self._step_dones
        step_eg_or_death = self._step_eg_or_death
        step_rewards.fill(0.0)
        step_dones.fill(0.0)
        step_eg_or_death.fill(0.0)
        completed: list[dict[str, Any]] = []
        reset_indices: list[int] = []
        use_2a_v1 = bool(agent.use_2a_v1_shaping)
        use_c3 = bool(agent.c3_active)
        risk_rows = risk_states.tolist()

        for idx, env in enumerate(self.envs):
            slot_bs = self.slot_boards[idx]
            is_replay = self.is_replay_env[idx]
            allow_rec = slot_bs not in self.suppress_stochastic_boards
            risk_state = risk_states[idx]
            risk_row = risk_rows[idx]

            d0 = risk_row[DANGER_START_IDX] < 0.5
            d1 = risk_row[DANGER_START_IDX + 1] < 0.5
            d2 = risk_row[DANGER_START_IDX + 2] < 0.5
            tb0 = risk_row[TAIL_BLOCKED_START_IDX] < 0.5
            tb1 = risk_row[TAIL_BLOCKED_START_IDX + 1] < 0.5
            tb2 = risk_row[TAIL_BLOCKED_START_IDX + 2] < 0.5
            p0 = risk_row[PARTITION_START_IDX] < 0.5
            p1 = risk_row[PARTITION_START_IDX + 1] < 0.5
            p2 = risk_row[PARTITION_START_IDX + 2] < 0.5
            has_tb0_alt = (d0 and tb0) or (d1 and tb1) or (d2 and tb2)

            # Оптимизация скорости: не делаем лишние снимки на подавленных (mined-only) картах
            # и лениво подбираем PONR-снимок только при потере безопасного выхода (или при смерти)
            if not is_replay and allow_rec:
                cur_step = int(env.step_count)
                need_snap_5 = (cur_step % self.failure_snapshot_interval == 0)
                need_snap_4 = (cur_step % 4 == 0)
                if need_snap_5 or need_snap_4:
                    snap_obj = getattr(env, "export_fast_snapshot", env.export_state)()
                    if need_snap_5:
                        self._state_snapshots[idx].append((cur_step, snap_obj))
                    if need_snap_4:
                        self._ponr_ring[idx].append((cur_step, snap_obj))
                if has_tb0_alt:
                    self._ponr_was_tb0[idx] = True
                elif self._ponr_was_tb0[idx]:
                    if self._ponr_ring[idx]:
                        cand_ponr = _pick_ponr_snap(self._ponr_ring[idx], cur_step - 1, slot_bs)
                        if cand_ponr is not None:
                            self._ponr_snap[idx] = cand_ponr
                    self._ponr_was_tb0[idx] = False

            act = int(actions[idx])
            was_random = act != int(greedy_actions[idx])
            next_tb = risk_row[TAIL_BLOCKED_START_IDX + act] > 0.5
            voluntary_tb = next_tb and has_tb0_alt
            tb_conflict_partition = (not next_tb) and (not ((d0 and tb0 and p0) or (d1 and tb1 and p1) or (d2 and tb2 and p2)))

            td_pre = int(self._batch_tail_dists[idx]) if self._batch_tail_dists is not None else None
            pre_step_risks = _evaluate_ppo_pre_step_risks(env, risk_state, act, precomputed_tail_dist=td_pre)
            is_endgame = risk_row[ENDGAME_IDX] > 0.5
            is_hunger_critical = risk_row[HUNGER_CRITICAL_IDX] > 0.5
            is_pocket_split = risk_row[POCKET_SPLIT_START_IDX + act] > 0.5
            is_pocket_merge = risk_row[POCKET_MERGE_START_IDX + act] > 0.5
            food_reachable = risk_row[FOOD_REACHABLE_IDX] > 0.5
            old_food_dist = abs(env.snake[0][0] - env.food[0]) + abs(env.snake[0][1] - env.food[1])

            ate_split_with_better_alt = False
            skipped_split_apple_for_tcr = False
            is_split_after_chosen = False
            tcr_idx = agent._tcr_idx
            if use_c3 and is_endgame and tcr_idx is not None and states.shape[1] > max(tcr_idx):
                tcr_3 = (
                    float(states[idx, tcr_idx[0]]),
                    float(states[idx, tcr_idx[1]]),
                    float(states[idx, tcr_idx[2]]),
                )
                ate_split_with_better_alt, skipped_split_apple_for_tcr, is_split_after_chosen = (
                    detect_endgame_split_apple_fork(
                        env.direction,
                        env.snake[0],
                        env.food,
                        is_endgame,
                        act,
                        risk_row[DANGER_START_IDX : DANGER_START_IDX + 3],
                        risk_row[TAIL_BLOCKED_START_IDX : TAIL_BLOCKED_START_IDX + 3],
                        tcr_3,
                    )
                )

            abs_dir = relative_to_absolute(env.direction, act)
            _, reward, done, info = env.step(abs_dir, return_obs=False)
            reason = str(info["reason"])
            new_food_dist = abs(env.snake[0][0] - env.food[0]) + abs(env.snake[0][1] - env.food[1])

            shaped_reward, extra_penalties = compute_ppo_v2_shaped_reward(
                float(reward),
                reason,
                len(env.snake),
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
                use_2a_v1_shaping=use_2a_v1,
                use_c3_shaping=use_c3,
                ate_split_with_better_alt=ate_split_with_better_alt,
                skipped_split_apple_for_tcr=skipped_split_apple_for_tcr,
                is_split_after_chosen=is_split_after_chosen,
            )

            all_penalties = [str(item) for item in info.get("penalty_reasons", [])] + extra_penalties
            step_rewards[idx] = float(shaped_reward)
            step_dones[idx] = 1.0 if done else 0.0
            if is_endgame or (done and reason != "victory"):
                step_eg_or_death[idx] = 1.0
            self.episode_rewards[idx] += float(shaped_reward)

            step_num = int(info.get("steps", env.step_count))
            if not is_replay and allow_rec:
                if step_num == 1:
                    self.recent_random_flags[idx].clear()
                self.recent_random_flags[idx].append(bool(was_random))

            if done:
                fail_buf = self.failure_buffers_by_board.get(slot_bs, self.failure_replay_buffer)
                end_buf = self.endgame_buffers_by_board.get(slot_bs, self.endgame_failure_buffer)
                if is_replay:
                    self.failure_replays_completed += 1
                    entry_ref = self._active_replay_entry[idx]
                    if entry_ref is not None:
                        if reason == "victory":
                            entry_ref["fails"] = 0
                        else:
                            entry_ref["fails"] = int(entry_ref.get("fails", 0)) + 1
                            if entry_ref["fails"] >= 6:
                                for b in (fail_buf, end_buf):
                                    try:
                                        b.remove(entry_ref)
                                    except ValueError:
                                        pass
                else:
                    board_cells = max(1, int(env.board_size) * int(env.board_size))
                    fill_ratio = float(int(env.score) + 3) / float(board_cells)
                    passes_min = fill_ratio >= PPO_FAILURE_MIN_FILL
                    had_recent_random = any(self.recent_random_flags[idx])
                    allow_failure_record = allow_rec and ((not had_recent_random) or len(fail_buf) < 12)
                    if reason != "victory" and passes_min and allow_failure_record:
                        rewind_state = None
                        if reason in ("body_collision", "wall_collision"):
                            if self._ponr_was_tb0[idx] and self._ponr_ring[idx]:
                                cand = _pick_ponr_snap(self._ponr_ring[idx], int(env.step_count) - 1, slot_bs)
                                if cand is not None:
                                    self._ponr_snap[idx] = cand
                            cand = self._ponr_snap[idx]
                            if cand is not None and not bool(cand.get("done", False)) and int(cand.get("board_size", slot_bs)) == slot_bs:
                                rewind_state = cand
                        if rewind_state is None:
                            rewind_target = (
                                PPO_FAILURE_STARVATION_REWIND
                                if reason == "starvation"
                                else self.failure_rewind_target
                            )
                            rewind_state = self._pick_failure_rewind_snapshot(
                                idx,
                                int(env.step_count),
                                rewind_target=rewind_target,
                            )
                        if rewind_state is not None:
                            entry = {"state": rewind_state, "fill": fill_ratio, "fails": 0}
                            fail_buf.append(entry)
                            if fill_ratio >= PPO_FAILURE_ENDGAME_FILL:
                                end_buf.append(entry)

                    finished_snapshot = {
                        "index": idx,
                        "score": int(env.score),
                        "step_count": int(env.step_count),
                        "steps_without_food": int(env.steps_without_food),
                        "direction": int(env.direction),
                        "board_size": int(env.board_size),
                        "snake": list(env.snake),
                        "food": tuple(env.food),
                        "eaten_food_trail": list(env.eaten_food_trail),
                        "reason": reason,
                        "reward": float(self.episode_rewards[idx]),
                        "penalty_reasons": list(all_penalties),
                        "loss": float(agent.last_loss),
                    }
                    completed.append(finished_snapshot)
                    self.last_completed_env_payload = finished_snapshot

                active_replay_cnt = (
                    1
                    if (not self.is_multiboard and self.replay_env_count >= 2 and float(getattr(agent, "best_fill_ratio", 0.0)) >= 0.95)
                    else self.replay_env_count
                )
                self._reset_env_slot(idx, active_replay_count=active_replay_cnt, zero_h=False)
                reset_indices.append(idx)
            else:
                self.prev_actions[idx] = act
                self.prev_dones[idx] = 0.0

        self.h_states.copy_(h_next)
        if reset_indices:
            self.h_states[:, reset_indices, :] = 0.0

        if agent.sac_active:
            assert h_in_snap is not None
            cur_s = states
            cur_m = maps_nhwc
            next_s = None
            next_m = None
            next_pd = None
            if agent.sac_chunk_completing():
                cur_s = states.copy()
                cur_m = maps_nhwc.copy()
                next_s, next_m = self._fill_batch_obs_nhwc(agent)
                next_pd = self.prev_dones.copy()
            ready_sac = agent.record_sac_step(
                cur_s,
                cur_m,
                actions,
                step_rewards,
                step_dones,
                prev_dones_step,
                h_in_snap,
                step_eg_or_death,
                next_states=next_s,
                next_maps_nhwc=next_m,
                next_prev_dones=next_pd,
            )
            if ready_sac:
                agent.optimize_sac_cycle()
                if (
                    agent.sac_active
                    and agent.sac_polish_active
                    and self.suppress_stochastic_boards
                    and int(agent.total_updates) >= self._next_sac_mine_upd
                ):
                    if self._run_sac_polish_mining(agent, should_abort=should_abort):
                        self._next_sac_mine_upd = int(agent.total_updates) + int(SAC_POLISH_MINE_INTERVAL)
                elif (not agent.sac_active) and agent.polish_mode:
                    # Только что перешли из SAC-v3 в PPO-Polish (no2a): сбрасываем состояние майнинга для чистой Фазы 2
                    self._sac_polish_initialized = False
                    self._polish_mining_initialized = False
                    self._polish_sweep_idx = 0
                    self.suppress_stochastic_boards.clear()
            return completed

        agent.store_rollout_step(
            states,
            None,
            actions,
            log_probs,
            step_rewards,
            step_dones,
            values,
            maps_nhwc=maps_nhwc,
            prev_dones=prev_dones_step,
            h_in=h_in_snap,
        )
        if agent.ready_to_optimize():
            next_states, next_maps_nhwc = self._fill_batch_obs_nhwc(agent)
            next_values = agent.estimate_values(next_states, None, self.h_states, maps_nhwc=next_maps_nhwc)
            agent.optimize(next_values)
            if (
                agent.polish_mode
                and self.suppress_stochastic_boards
                and int(agent.total_updates) >= self._next_polish_mine_upd
            ):
                if self._run_polish_mining(agent, should_abort=should_abort):
                    self._next_polish_mine_upd = int(agent.total_updates) + PPO_POLISH_MINE_INTERVAL

        return completed


def mine_greedy_failures_ponr(
    agent: PPOAgent,
    runner: ParallelPPORunner,
    *,
    board_size: int,
    episodes: int,
    batch_envs: int,
    mine_seed: int,
    should_abort: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Fix #3: собирает откаты в точную точку невозврата (PONR) на текущем чистом 1-step инференсе."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    try:
        random.seed(mine_seed)
        np.random.seed(mine_seed)
        torch.manual_seed(mine_seed)

        n_slots = min(batch_envs, episodes)
        local_runner = ParallelPPORunner(
            n_slots,
            board_size,
            env_factory=runner.env_factory,
            replay_env_count=0,
            gru_dim=agent.gru_dim,
        )
        cap = board_size * board_size * 100
        net = agent.inference_net if agent.ema_active else agent.online_net
        target_dev = next(net.parameters()).device
        local_runner.h_states = local_runner.h_states.to(target_dev)
        if net is agent.inference_net:
            with agent._inference_lock:
                net.eval()
        else:
            net.eval()

        last_eat_snap: list[dict[str, object]] = [
            getattr(env, "export_fast_snapshot", env.export_state)() for env in local_runner.envs
        ]
        pre_split_eat_snap: list[dict[str, object] | None] = [None] * n_slots
        ring_snaps: list[deque[tuple[int, dict[str, object]]]] = [deque(maxlen=8) for _ in range(n_slots)]
        ponr_snap: list[dict[str, object] | None] = [None] * n_slots
        tcr_idx = agent._tcr_idx

        fail_buf = runner.failure_buffers_by_board.get(board_size, runner.failure_replay_buffer)
        end_buf = runner.endgame_buffers_by_board.get(board_size, runner.endgame_failure_buffer)

        done_count = 0
        wins = 0
        mined_total = 0
        started = n_slots
        active = [True] * n_slots
        aborted = False

        with torch.inference_mode():
            while done_count < episodes:
                if should_abort is not None and should_abort():
                    aborted = True
                    break
                states, maps_nhwc = local_runner._fill_batch_obs_nhwc(agent)
                risk_states = local_runner._batch_risk_states
                assert risk_states is not None
                sig_t = torch.from_numpy(states).to(target_dev)
                map_t = torch.from_numpy(maps_nhwc).permute(0, 3, 1, 2).to(target_dev)
                logits_t, _, h_next = net.forward_step(sig_t, map_t, local_runner.h_states)
                logits_np = logits_t.cpu().numpy()
                local_runner.h_states.copy_(h_next)
                reset_indices: list[int] = []

                for i in range(n_slots):
                    if not active[i]:
                        continue
                    env = local_runner.envs[i]
                    sig = states[i]
                    risk_sig = risk_states[i]
                    snap_fn = getattr(env, "export_fast_snapshot", env.export_state)
                    if env.step_count % 2 == 0:
                        ring_snaps[i].append((int(env.step_count), snap_fn()))
                    dng = risk_sig[DANGER_START_IDX : DANGER_START_IDX + 3]
                    tb = risk_sig[TAIL_BLOCKED_START_IDX : TAIL_BLOCKED_START_IDX + 3]
                    if np.any((dng < 0.5) & (tb < 0.5)) and ring_snaps[i]:
                        cand_p = _pick_ponr_snap(ring_snaps[i], int(env.step_count), board_size)
                        if cand_p is not None:
                            ponr_snap[i] = cand_p

                    masked_np = agent._masked_policy_logits_np(logits_np[i], sig, risk_sig=risk_sig)
                    probs_np = agent._softmax_np(masked_np)
                    hr = float(env.steps_without_food) / max(1.0, float(hunger_budget_for(env.score, board_size)))
                    act, _, _ = agent._pick_eval_action(probs_np, sig, masked_np, hunger_ratio=hr, risk_sig=risk_sig)

                    ate_split_fork = False
                    if tcr_idx is not None and sig.size > max(tcr_idx):
                        tcr_3 = (float(sig[tcr_idx[0]]), float(sig[tcr_idx[1]]), float(sig[tcr_idx[2]]))
                        ate_split_fork, _, _ = detect_endgame_split_apple_fork(
                            env.direction,
                            env.snake[0],
                            env.food,
                            bool(float(risk_sig[ENDGAME_IDX]) > 0.5),
                            act,
                            dng,
                            tb,
                            tcr_3,
                        )
                    pre_step_snap_m = snap_fn() if ate_split_fork else None

                    env.step(relative_to_absolute(env.direction, act), return_obs=False)

                    if not env.done and env.last_reason == "apple":
                        last_eat_snap[i] = snap_fn()
                        if ate_split_fork and pre_step_snap_m is not None:
                            pick_pre = None
                            if ring_snaps[i]:
                                target_st = int(env.step_count) - 3
                                best_s = None
                                for st_num, st_obj in ring_snaps[i]:
                                    if st_num <= int(env.step_count) - 1 and (
                                        best_s is None or abs(st_num - target_st) < abs(best_s[0] - target_st)
                                    ):
                                        best_s = (st_num, st_obj)
                                if best_s is not None and not bool(best_s[1].get("done", False)):
                                    pick_pre = best_s[1]
                            pre_split_eat_snap[i] = pick_pre if pick_pre is not None else pre_step_snap_m
                        else:
                            pre_split_eat_snap[i] = None

                    if env.done or env.step_count >= cap:
                        done_count += 1
                        sc = int(env.score)
                        rsn = str(env.last_reason if env.done else "step_cap")
                        if rsn == "victory":
                            wins += 1
                        else:
                            fill_ratio = float(sc + 3) / float(board_size * board_size)
                            if fill_ratio >= PPO_FAILURE_MIN_FILL:
                                snap: dict[str, object] | None = None
                                if rsn in ("starvation", "step_cap"):
                                    if pre_split_eat_snap[i] is not None and not bool(
                                        pre_split_eat_snap[i].get("done", False)
                                    ):
                                        snap = pre_split_eat_snap[i]
                                    else:
                                        cand = last_eat_snap[i]
                                        if not bool(cand.get("done", False)):
                                            snap = cand
                                else:
                                    cand = ponr_snap[i]
                                    if cand is not None and not bool(cand.get("done", False)) and int(cand.get("board_size", board_size)) == board_size:
                                        snap = cand
                                    if snap is None:
                                        cand = last_eat_snap[i]
                                        if not bool(cand.get("done", False)):
                                            snap = cand

                                if snap is not None:
                                    entry = {"state": snap, "fill": fill_ratio, "fails": 0}
                                    fail_buf.append(entry)
                                    if fill_ratio >= PPO_FAILURE_ENDGAME_FILL:
                                        end_buf.append(entry)
                                    mined_total += 1

                        if started < episodes:
                            env.reset(return_obs=False)
                            local_runner.prev_actions[i] = -1
                            reset_indices.append(i)
                            last_eat_snap[i] = snap_fn()
                            pre_split_eat_snap[i] = None
                            ring_snaps[i].clear()
                            ponr_snap[i] = None
                            started += 1
                        else:
                            active[i] = False
                    else:
                        local_runner.prev_actions[i] = act

                if reset_indices:
                    local_runner.h_states[:, reset_indices, :] = 0.0

        return {
            "board": board_size,
            "episodes": episodes,
            "wins": wins,
            "mined_total": mined_total,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "aborted": aborted,
        }
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(th_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
