from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODEL_ACTION_LABELS
from .dqn import move_optimizer_state
from .networks import PPORecurrentResNet, _ortho_init

# Gen-4 Recurrent SAC-Discrete v3 (shared 86.3K PPORecurrentResNet backbone + Soft Tree-Backup(0.85))
SAC_BASE_UPDATES = 5000
SAC_POLISH_START_UPDATES = 4000
SAC_EARLY_C3_START_UPDATES = 1200
SAC_POLISH_MINE_INTERVAL = 250
SAC_SEQ_LEN = 32
SAC_BURN_IN = 8
SAC_BATCH_SEQS = 16
SAC_UTD = 12
SAC_BUF_CAPACITY = 8000
SAC_LR_START = 3e-4
SAC_LR_MIN = 2e-5
SAC_ALPHA_INIT = 0.015
SAC_ALPHA_MIN = 0.0012
SAC_ALPHA_MAX = 0.08
SAC_ENT_START = 0.28
SAC_ENT_END = 0.035
SAC_TB_LAMBDA = 0.85
SAC_LCAP_COEF = 0.0005
SAC_LCAP_HALF = 3.0
SAC_TAU = 0.005
SAC_PER_ALPHA = 0.6
SAC_PER_ENDGAME_BOOST = 1.5
SAC_HANDOFF_CRITIC_WARMUP = 12


def _symlog_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def _symexp_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp(max=12.0))


class SharedActorTwinQNet(nn.Module):
    """Общий PPORecurrentResNet-бэкбон (86 264 пар.) + Twin Symlog Q-головы для 1-проходного SAC-v3."""

    def __init__(self, actor_net: PPORecurrentResNet) -> None:
        super().__init__()
        self.actor_net = actor_net
        gdim = int(actor_net.gru_dim)
        hmid = int(actor_net.hidden2_size)
        n_act = len(MODEL_ACTION_LABELS)

        def _make_q_head() -> nn.Sequential:
            seq = nn.Sequential(
                nn.Linear(gdim, hmid),
                nn.SiLU(),
                nn.Linear(hmid, n_act),
            )
            _ortho_init(seq[0], gain=1.41421356237)
            _ortho_init(seq[2], gain=0.1)
            return seq

        self.q1 = _make_q_head()
        self.q2 = _make_q_head()

    def forward_seq(
        self,
        sig_ml: torch.Tensor,
        map_ml_nhwc: torch.Tensor,
        h0: torch.Tensor | None,
        prev_dones_lm: torch.Tensor,
        *,
        has_done: bool = True,
        head_start: int = 0,
        need_actor: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        m, L = int(sig_ml.shape[0]), int(sig_ml.shape[1])
        bb = self.actor_net
        if h0 is None:
            h = torch.zeros(1, m, bb.gru_dim, dtype=sig_ml.dtype, device=sig_ml.device)
        else:
            h = h0
        flat_sig = sig_ml.reshape(m * L, bb.sig_dim)
        flat_map = map_ml_nhwc.reshape(m * L, bb.map_size, bb.map_size, bb.map_channels).permute(0, 3, 1, 2)
        fused_ml = bb._fuse_batch(flat_sig, flat_map).reshape(m, L, bb.gru_dim)
        fused_lm = fused_ml.transpose(0, 1).contiguous()
        gru_out, _ = bb._apply_gru_seq(fused_lm, h, prev_dones_lm, has_done)
        feat_lm = gru_out + fused_lm
        if head_start > 0:
            feat_lm = feat_lm[head_start:]
        L_out = int(feat_lm.shape[0])
        feat = feat_lm.reshape(L_out * m, bb.gru_dim)
        n_act = len(MODEL_ACTION_LABELS)
        logits = bb.actor(feat).reshape(L_out, m, n_act) if need_actor else None
        q1 = self.q1(feat).reshape(L_out, m, n_act)
        q2 = self.q2(feat).reshape(L_out, m, n_act)
        return logits, q1, q2, feat_lm


class SequenceReplayBuffer:
    """Компактный Prioritized Sequence Replay Buffer (uint8 карты, fp16 сигналы и h0)."""

    def __init__(
        self,
        capacity: int,
        seq_len: int,
        sig_dim: int,
        map_size: int,
        map_channels: int,
        gru_dim: int,
        *,
        per_alpha: float = SAC_PER_ALPHA,
    ) -> None:
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        Lp1 = self.seq_len + 1
        self.sig = np.empty((self.capacity, Lp1, int(sig_dim)), dtype=np.float16)
        self.map = np.empty((self.capacity, Lp1, int(map_size), int(map_size), int(map_channels)), dtype=np.uint8)
        self.act = np.empty((self.capacity, self.seq_len), dtype=np.int64)
        self.rew = np.empty((self.capacity, self.seq_len), dtype=np.float32)
        self.done = np.empty((self.capacity, self.seq_len), dtype=np.float32)
        self.pdone = np.empty((self.capacity, Lp1), dtype=np.float32)
        self.h0 = np.empty((self.capacity, int(gru_dim)), dtype=np.float16)
        self.prio = np.zeros(self.capacity, dtype=np.float32)
        self.prio_alpha = np.zeros(self.capacity, dtype=np.float64)
        self.prio_mult = np.ones(self.capacity, dtype=np.float32)
        self.per_alpha = float(per_alpha)
        self.size = 0
        self.ptr = 0
        self.max_prio = 1.0

    def push_batch(
        self,
        sig_blp1: np.ndarray,
        map_blp1: np.ndarray,
        act_bl: np.ndarray,
        rew_bl: np.ndarray,
        done_bl: np.ndarray,
        pdone_blp1: np.ndarray,
        h0_bg: np.ndarray,
        endgame_boost: np.ndarray,
    ) -> None:
        B = int(sig_blp1.shape[0])
        if B <= 0:
            return
        sig_f16 = sig_blp1.astype(np.float16, copy=False)
        if map_blp1.dtype == np.uint8:
            map_u8 = map_blp1
        else:
            np.multiply(map_blp1, 255.0, out=map_blp1)
            np.clip(map_blp1, 0.0, 255.0, out=map_blp1)
            map_u8 = map_blp1.astype(np.uint8)
        h0_f16 = h0_bg.astype(np.float16, copy=False)
        mults = endgame_boost.astype(np.float32, copy=False)
        prios = (self.max_prio * mults).astype(np.float32)
        prios_a = prios.astype(np.float64) ** self.per_alpha

        end = self.ptr + B
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.sig[sl] = sig_f16
            self.map[sl] = map_u8
            self.act[sl] = act_bl
            self.rew[sl] = rew_bl
            self.done[sl] = done_bl
            self.pdone[sl] = pdone_blp1
            self.h0[sl] = h0_f16
            self.prio_mult[sl] = mults
            self.prio[sl] = prios
            self.prio_alpha[sl] = prios_a
            self.ptr = end % self.capacity
        else:
            first = self.capacity - self.ptr
            sl1 = slice(self.ptr, self.capacity)
            sl2 = slice(0, B - first)
            self.sig[sl1], self.sig[sl2] = sig_f16[:first], sig_f16[first:]
            self.map[sl1], self.map[sl2] = map_u8[:first], map_u8[first:]
            self.act[sl1], self.act[sl2] = act_bl[:first], act_bl[first:]
            self.rew[sl1], self.rew[sl2] = rew_bl[:first], rew_bl[first:]
            self.done[sl1], self.done[sl2] = done_bl[:first], done_bl[first:]
            self.pdone[sl1], self.pdone[sl2] = pdone_blp1[:first], pdone_blp1[first:]
            self.h0[sl1], self.h0[sl2] = h0_f16[:first], h0_f16[first:]
            self.prio_mult[sl1], self.prio_mult[sl2] = mults[:first], mults[first:]
            self.prio[sl1], self.prio[sl2] = prios[:first], prios[first:]
            self.prio_alpha[sl1], self.prio_alpha[sl2] = prios_a[:first], prios_a[first:]
            self.ptr = B - first
        self.size = min(self.capacity, self.size + B)

    def sample(self, batch_size: int, beta: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        pa = self.prio_alpha[: self.size]
        cumsum = np.cumsum(pa)
        total = float(cumsum[-1])
        if total <= 0.0 or not math.isfinite(total):
            idx = np.random.randint(0, self.size, size=batch_size)
            return idx, np.ones(batch_size, dtype=np.float32)
        seg = total / float(batch_size)
        u = (np.arange(batch_size, dtype=np.float64) + np.random.random(batch_size)) * seg
        idx = np.searchsorted(cumsum, u, side="right")
        np.clip(idx, 0, self.size - 1, out=idx)
        probs = pa[idx] / total
        weights = (self.size * probs) ** (-beta)
        weights = (weights / max(1e-8, float(weights.max()))).astype(np.float32)
        return idx, weights

    def update_priorities(self, idx: np.ndarray, td_err: np.ndarray) -> None:
        vals = np.clip(np.abs(td_err) + 1e-3, 1e-3, 20.0).astype(np.float32)
        boosted = vals * self.prio_mult[idx]
        self.prio[idx] = boosted
        self.prio_alpha[idx] = boosted.astype(np.float64) ** self.per_alpha
        self.max_prio = max(self.max_prio * 0.995, float(vals.max()))


class SACPhaseController:
    """Контроллер Фазы 1 (Recurrent SAC-Discrete v3) поверх PPORecurrentResNet."""

    def __init__(
        self,
        actor_net: PPORecurrentResNet,
        *,
        device: torch.device,
        danger_idx: tuple[int, int, int] | None,
        tail_blocked_idx: tuple[int, int, int] | None,
        endgame_idx: int | None,
        gamma: float = 0.995,
        max_grad_norm: float = 0.5,
        seq_len: int = SAC_SEQ_LEN,
        burn_in: int = SAC_BURN_IN,
        buf_capacity: int = SAC_BUF_CAPACITY,
        batch_seqs: int = SAC_BATCH_SEQS,
        utd: int = SAC_UTD,
        lr_start: float = SAC_LR_START,
        lr_min: float = SAC_LR_MIN,
        alpha_min: float = SAC_ALPHA_MIN,
        alpha_max: float = SAC_ALPHA_MAX,
        ent_start: float = SAC_ENT_START,
        ent_end: float = SAC_ENT_END,
        tb_lambda: float = SAC_TB_LAMBDA,
        lcap_coef: float = SAC_LCAP_COEF,
        lcap_half: float = SAC_LCAP_HALF,
        tau: float = SAC_TAU,
        base_updates: int = SAC_BASE_UPDATES,
    ) -> None:
        self.device = device
        self.actor_net = actor_net
        self.danger_idx = danger_idx
        self.tail_blocked_idx = tail_blocked_idx
        self.endgame_idx = endgame_idx
        self.gamma = float(gamma)
        self.max_grad_norm = float(max_grad_norm)
        self.seq_len = max(4, int(seq_len))
        self.burn_in = min(int(burn_in), max(0, self.seq_len // 2))
        self.buf_capacity = max(32, int(buf_capacity))
        self.batch_seqs = max(2, int(batch_seqs))
        self.utd = max(1, int(utd))
        self.lr_start = float(lr_start)
        self.lr_min = float(lr_min)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.ent_start = float(ent_start)
        self.ent_end = float(ent_end)
        self.tb_lambda = float(tb_lambda)
        self.lcap_coef = float(lcap_coef)
        self.lcap_half = float(lcap_half)
        self.tau = float(tau)
        self.base_updates = max(1, int(base_updates))

        self.shared_net = SharedActorTwinQNet(actor_net).to(device)
        self.q_targ = copy.deepcopy(self.shared_net).to(device)
        for p in self.q_targ.parameters():
            p.requires_grad_(False)
        self._online_params = [p for p in self.shared_net.parameters() if p.requires_grad]
        self._polyak_online = list(self.shared_net.parameters())
        self._polyak_targ = list(self.q_targ.parameters())
        self.opt_all = torch.optim.AdamW(self._online_params, lr=self.lr_start, eps=1e-5, foreach=True)

        self.log_alpha = torch.tensor(math.log(SAC_ALPHA_INIT), dtype=torch.float32, device=device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)

        self.replay: SequenceReplayBuffer | None = None
        self._win_envs = 0
        self._win_ptr = 0
        self._chunks_in_cycle = 0
        self._sig_win: np.ndarray | None = None
        self._map_win: np.ndarray | None = None
        self._act_win: np.ndarray | None = None
        self._rew_win: np.ndarray | None = None
        self._done_win: np.ndarray | None = None
        self._pdone_win: np.ndarray | None = None
        self._h0_win: np.ndarray | None = None
        self._eg_or_death: np.ndarray | None = None

        self.total_grad_steps = 0
        self.last_q_loss = 0.0
        self.last_pi_loss = 0.0
        self.last_ent = 0.0
        self.last_alpha = SAC_ALPHA_INIT
        self._last_q_loss_t: torch.Tensor | None = None
        self._last_pi_loss_t: torch.Tensor | None = None
        self._last_ent_t: torch.Tensor | None = None

    def _ensure_buffers(self, n_envs: int) -> None:
        if self.replay is None:
            self.replay = SequenceReplayBuffer(
                capacity=self.buf_capacity,
                seq_len=self.seq_len,
                sig_dim=self.actor_net.sig_dim,
                map_size=self.actor_net.map_size,
                map_channels=self.actor_net.map_channels,
                gru_dim=self.actor_net.gru_dim,
            )
        if self._win_envs != n_envs or self._sig_win is None:
            L = self.seq_len
            self._win_envs = int(n_envs)
            self._win_ptr = 0
            self._chunks_in_cycle = 0
            self._sig_win = np.empty((n_envs, L + 1, self.actor_net.sig_dim), dtype=np.float32)
            self._map_win = np.empty(
                (n_envs, L + 1, self.actor_net.map_size, self.actor_net.map_size, self.actor_net.map_channels),
                dtype=np.float32,
            )
            self._act_win = np.empty((n_envs, L), dtype=np.int64)
            self._rew_win = np.empty((n_envs, L), dtype=np.float32)
            self._done_win = np.empty((n_envs, L), dtype=np.float32)
            self._pdone_win = np.empty((n_envs, L + 1), dtype=np.float32)
            self._h0_win = np.zeros((n_envs, self.actor_net.gru_dim), dtype=np.float32)
            self._eg_or_death = np.zeros(n_envs, dtype=np.float32)

    def clear_window(self) -> None:
        self._win_ptr = 0
        self._chunks_in_cycle = 0
        if self._eg_or_death is not None:
            self._eg_or_death.fill(0.0)

    def current_lr(self, total_updates: int) -> float:
        p = min(1.0, max(0.0, float(total_updates) / float(max(1, self.base_updates))))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * p))
        return float(self.lr_min + (self.lr_start - self.lr_min) * cos_f)

    def _apply_lr(self, total_updates: int) -> float:
        lr = self.current_lr(total_updates)
        for pg in self.opt_all.param_groups:
            pg["lr"] = lr
        return lr

    def record_step(
        self,
        states: np.ndarray,
        maps_nhwc: np.ndarray,
        actions: np.ndarray,
        scaled_rewards: np.ndarray,
        dones: np.ndarray,
        prev_dones: np.ndarray,
        h_in: torch.Tensor,
        eg_or_death_flags: np.ndarray,
        *,
        next_states: np.ndarray | None = None,
        next_maps_nhwc: np.ndarray | None = None,
        next_prev_dones: np.ndarray | None = None,
    ) -> bool:
        """Записывает 1 шаг в 32-шаговое окно; возвращает True, когда пора делать SAC-цикл (каждые 64 шага)."""
        n_envs = int(states.shape[0])
        self._ensure_buffers(n_envs)
        assert (
            self._sig_win is not None
            and self._map_win is not None
            and self._act_win is not None
            and self._rew_win is not None
            and self._done_win is not None
            and self._pdone_win is not None
            and self._h0_win is not None
            and self._eg_or_death is not None
            and self.replay is not None
        )
        t = self._win_ptr
        if t == 0:
            np.copyto(self._h0_win, h_in.squeeze(0).detach().cpu().numpy())
            self._eg_or_death.fill(0.0)
        self._sig_win[:, t] = states
        self._map_win[:, t] = maps_nhwc
        self._act_win[:, t] = actions
        self._rew_win[:, t] = scaled_rewards
        self._done_win[:, t] = dones
        self._pdone_win[:, t] = prev_dones
        np.maximum(self._eg_or_death, eg_or_death_flags, out=self._eg_or_death)
        self._win_ptr = t + 1
        if self._win_ptr < self.seq_len:
            return False

        # Закрываем окно (L+1) следующим наблюдением
        L = self.seq_len
        if next_states is not None and next_maps_nhwc is not None and next_prev_dones is not None:
            self._sig_win[:, L] = next_states
            self._map_win[:, L] = next_maps_nhwc
            self._pdone_win[:, L] = next_prev_dones
        else:
            self._sig_win[:, L] = states
            self._map_win[:, L] = maps_nhwc
            self._pdone_win[:, L] = dones
        boost = np.where(self._eg_or_death > 0.5, float(SAC_PER_ENDGAME_BOOST), 1.0).astype(np.float32)
        self.replay.push_batch(
            self._sig_win,
            self._map_win,
            self._act_win,
            self._rew_win,
            self._done_win,
            self._pdone_win,
            self._h0_win,
            boost,
        )
        self._win_ptr = 0
        self._chunks_in_cycle += 1
        chunks_per_cycle = max(1, 64 // self.seq_len)
        if self._chunks_in_cycle >= chunks_per_cycle:
            self._chunks_in_cycle = 0
            return True
        return False

    def _masked_probs(
        self,
        logits: torch.Tensor,
        sig: torch.Tensor,
        valid_mask_fn: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = valid_mask_fn(sig, danger_idx=self.danger_idx)
        masked = torch.where(valid, logits, torch.full_like(logits, -1e9))
        log_p = F.log_softmax(masked, dim=-1)
        p = log_p.exp()
        p = torch.where(valid, p, torch.zeros_like(p))
        log_p = torch.where(valid, log_p, torch.zeros_like(log_p))
        return p, log_p, valid

    @torch.no_grad()
    def _compute_tb_targets(
        self,
        q1_t_all: torch.Tensor,
        q2_t_all: torch.Tensor,
        pi_logits_all: torch.Tensor,
        sig_lm: torch.Tensor,
        act_lm: torch.Tensor,
        rew_lm: torch.Tensor,
        done_lm: torch.Tensor,
        alpha: torch.Tensor,
        valid_mask_fn: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Точный off-policy Discrete Soft Tree-Backup(lambda) через O(log T) параллельный скан."""
        T = int(rew_lm.shape[0])
        probs_all, logp_all, valid_all = self._masked_probs(pi_logits_all, sig_lm, valid_mask_fn)
        q_t_min = torch.min(_symexp_torch(q1_t_all), _symexp_torch(q2_t_all))
        q_t_min = torch.where(valid_all, q_t_min, torch.zeros_like(q_t_min))
        v_soft_all = (probs_all * (q_t_min - alpha * logp_all)).sum(dim=-1)

        lam = self.tb_lambda
        if lam > 0.0 and T > 1:
            q_t_taken = q_t_min[:-1].gather(-1, act_lm).squeeze(-1)
            pi_taken = probs_all[:-1].gather(-1, act_lm).squeeze(-1)
            disc = self.gamma * (1.0 - done_lm)

            c_next = lam * pi_taken[1:]
            a = torch.zeros_like(rew_lm)
            a[:-1] = disc[:-1] * c_next
            b = torch.empty_like(rew_lm)
            b[:-1] = rew_lm[:-1] + disc[:-1] * (v_soft_all[1:-1] - c_next * q_t_taken[1:])
            b[T - 1] = rew_lm[T - 1] + disc[T - 1] * v_soft_all[T]

            d = 1
            while d < T:
                b = torch.cat((b[:-d] + a[:-d] * b[d:], b[-d:]), dim=0)
                a = torch.cat((a[:-d] * a[d:], a[-d:]), dim=0)
                d <<= 1
            tb_targets = b
        else:
            tb_targets = rew_lm + self.gamma * (1.0 - done_lm) * v_soft_all[1:]

        return _symlog_torch(tb_targets), v_soft_all[:-1]

    def _train_one_step(
        self,
        progress: float,
        *,
        valid_mask_fn: Any,
        lcap_fn: Any,
    ) -> None:
        if self.replay is None or self.replay.size < self.batch_seqs * 4:
            return
        beta = min(1.0, 0.4 + 0.6 * progress)
        ent_ratio = max(self.ent_end, self.ent_start - (self.ent_start - self.ent_end) * progress)

        idx, w_np = self.replay.sample(self.batch_seqs, beta=beta)
        nb = self.device.type == "cuda"
        has_done = bool(self.replay.pdone[idx].any())

        is_w = torch.from_numpy(w_np).to(self.device, non_blocking=nb)
        sig_ml = torch.from_numpy(self.replay.sig[idx]).to(self.device, dtype=torch.float32, non_blocking=nb)
        map_ml = (
            torch.from_numpy(self.replay.map[idx])
            .to(self.device, dtype=torch.float32, non_blocking=nb)
            .mul_(1.0 / 255.0)
        )
        act_bl = torch.from_numpy(self.replay.act[idx]).to(self.device, non_blocking=nb)
        rew_bl = torch.from_numpy(self.replay.rew[idx]).to(self.device, non_blocking=nb)
        done_bl = torch.from_numpy(self.replay.done[idx]).to(self.device, non_blocking=nb)
        pdone_lm = torch.from_numpy(self.replay.pdone[idx]).to(self.device, non_blocking=nb).transpose(0, 1)
        h0_mb = torch.from_numpy(self.replay.h0[idx]).to(self.device, dtype=torch.float32, non_blocking=nb).unsqueeze(0)

        L = self.seq_len
        bi = self.burn_in
        alpha = self.log_alpha.exp().detach().clamp(self.alpha_min, self.alpha_max)
        sig_lm = sig_ml.transpose(0, 1)
        rew_lm = rew_bl.transpose(0, 1)
        done_lm = done_bl.transpose(0, 1)
        act_lm = act_bl.transpose(0, 1).unsqueeze(-1)

        self.shared_net.train()
        pi_logits_tr, q1_tr, q2_tr, feat_tr = self.shared_net.forward_seq(
            sig_ml, map_ml, h0_mb, pdone_lm, has_done=has_done, head_start=bi, need_actor=True
        )
        assert pi_logits_tr is not None
        with torch.no_grad():
            _, q1_t_tr, q2_t_tr, _ = self.q_targ.forward_seq(
                sig_ml, map_ml, h0_mb, pdone_lm, has_done=has_done, head_start=bi, need_actor=False
            )
            target_sym, v_soft_cur = self._compute_tb_targets(
                q1_t_tr,
                q2_t_tr,
                pi_logits_tr.detach(),
                sig_lm[bi:],
                act_lm[bi:],
                rew_lm[bi:],
                done_lm[bi:],
                alpha,
                valid_mask_fn,
            )

        act_tr = act_lm[bi:]
        q1_pred = q1_tr[:-1].gather(-1, act_tr).squeeze(-1)
        q2_pred = q2_tr[:-1].gather(-1, act_tr).squeeze(-1)
        l1 = F.smooth_l1_loss(q1_pred, target_sym, beta=1.0, reduction="none")
        l2 = F.smooth_l1_loss(q2_pred, target_sym, beta=1.0, reduction="none")
        q_loss = ((l1 + l2).mean(dim=0) * is_w).mean()

        probs, logp, valid = self._masked_probs(pi_logits_tr[:-1], sig_lm[bi:L], valid_mask_fn)
        with torch.no_grad():
            q_min_cur = torch.min(_symexp_torch(q1_tr[:-1].detach()), _symexp_torch(q2_tr[:-1].detach()))
            q_min_cur = torch.where(valid, q_min_cur, torch.zeros_like(q_min_cur))
        pi_per_step = (probs * (alpha * logp - q_min_cur)).sum(dim=-1)
        pi_loss = (pi_per_step.mean(dim=0) * is_w).mean()
        if self.lcap_coef > 0.0:
            lcap_loss = lcap_fn(
                pi_logits_tr[:-1],
                sig_lm[bi:L],
                danger_idx=self.danger_idx,
                tb_idx=self.tail_blocked_idx,
                endgame_idx=self.endgame_idx,
                margin_half_cap=self.lcap_half,
            )
            pi_loss = pi_loss + self.lcap_coef * lcap_loss

        v_ui = self.actor_net.critic(feat_tr[:-1].detach().reshape(-1, self.actor_net.gru_dim)).reshape(L - bi, -1)
        v_ui_loss = F.smooth_l1_loss(v_ui, _symlog_torch(v_soft_cur), beta=1.0)

        total_loss = q_loss + pi_loss + 0.1 * v_ui_loss
        self.opt_all.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._online_params, self.max_grad_norm, foreach=True)
        self.opt_all.step()

        with torch.no_grad():
            td_err = (0.5 * ((q1_pred.detach() - target_sym).abs() + (q2_pred.detach() - target_sym).abs())).max(dim=0).values
            self.replay.update_priorities(idx, td_err.cpu().numpy())
            torch._foreach_lerp_(self._polyak_targ, self._polyak_online, self.tau)

            valid_cnt = valid.sum(dim=-1).to(dtype=probs.dtype)
            multi_f = (valid_cnt >= 2.0).to(dtype=probs.dtype)
            ent_per_step = -(probs * logp).sum(dim=-1)
            tgt_ent = ent_ratio * torch.log(valid_cnt.clamp_min(1.0))
            ent_gap = ((ent_per_step - tgt_ent) * multi_f).sum() / multi_f.sum().clamp_min(1.0)

        alpha_loss = self.log_alpha * ent_gap.detach()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(self.alpha_min), math.log(self.alpha_max))

        self.total_grad_steps += 1
        self._last_q_loss_t = q_loss.detach()
        self._last_pi_loss_t = pi_loss.detach()
        self._last_ent_t = ent_per_step.mean().detach()

    def optimize_cycle(
        self,
        total_updates: int,
        *,
        valid_mask_fn: Any,
        lcap_fn: Any,
    ) -> tuple[float, float, float, float]:
        """Выполняет 1 SAC-цикл (UTD=12 градиентных шагов) и возвращает (total_loss, pi_loss, q_loss, entropy)."""
        progress = min(1.0, max(0.0, float(total_updates) / float(max(1, self.base_updates))))
        self._apply_lr(total_updates)
        if self.replay is not None and self.replay.size >= self.batch_seqs * 4:
            for _ in range(self.utd):
                self._train_one_step(progress, valid_mask_fn=valid_mask_fn, lcap_fn=lcap_fn)
        if self._last_q_loss_t is not None:
            self.last_q_loss = float(self._last_q_loss_t.item())
        if self._last_pi_loss_t is not None:
            self.last_pi_loss = float(self._last_pi_loss_t.item())
        if self._last_ent_t is not None:
            self.last_ent = float(self._last_ent_t.item())
        self.last_alpha = float(self.log_alpha.exp().clamp(self.alpha_min, self.alpha_max).item())
        self.actor_net.eval()
        return self.last_q_loss + self.last_pi_loss, self.last_pi_loss, self.last_q_loss, self.last_ent

    def move_to_device(self, device: torch.device) -> None:
        if device == self.device:
            return
        self.device = device
        self.shared_net = self.shared_net.to(device)
        self.q_targ = self.q_targ.to(device)
        self._online_params = [p for p in self.shared_net.parameters() if p.requires_grad]
        self._polyak_online = list(self.shared_net.parameters())
        self._polyak_targ = list(self.q_targ.parameters())
        move_optimizer_state(self.opt_all, device)
        with torch.no_grad():
            val = float(self.log_alpha.detach().item())
        self.log_alpha = torch.tensor(val, dtype=torch.float32, device=device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)

    def sync_target_from_online(self) -> None:
        with torch.no_grad():
            self.q_targ.load_state_dict(self.shared_net.state_dict())

    def export_state(self) -> dict[str, object]:
        return {
            "q1": {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in self.shared_net.q1.state_dict().items()},
            "q2": {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in self.shared_net.q2.state_dict().items()},
            "q_targ": {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in self.q_targ.state_dict().items()},
            "log_alpha": float(self.log_alpha.detach().item()),
            "total_grad_steps": int(self.total_grad_steps),
        }

    def import_state(self, state: dict[str, object] | None) -> None:
        if not isinstance(state, dict):
            self.sync_target_from_online()
            return
        q1_sd = state.get("q1")
        q2_sd = state.get("q2")
        qt_sd = state.get("q_targ")
        if isinstance(q1_sd, dict):
            try:
                self.shared_net.q1.load_state_dict(q1_sd, strict=True)
            except Exception:
                pass
        if isinstance(q2_sd, dict):
            try:
                self.shared_net.q2.load_state_dict(q2_sd, strict=True)
            except Exception:
                pass
        if isinstance(qt_sd, dict):
            try:
                self.q_targ.load_state_dict(qt_sd, strict=True)
            except Exception:
                self.sync_target_from_online()
        else:
            self.sync_target_from_online()
        if "log_alpha" in state:
            try:
                la = float(state["log_alpha"])
                la = max(math.log(self.alpha_min), min(math.log(self.alpha_max), la))
                with torch.no_grad():
                    self.log_alpha.fill_(la)
            except (TypeError, ValueError):
                pass
        self.total_grad_steps = int(state.get("total_grad_steps", 0) or 0)
        self.last_alpha = float(self.log_alpha.exp().clamp(self.alpha_min, self.alpha_max).item())
