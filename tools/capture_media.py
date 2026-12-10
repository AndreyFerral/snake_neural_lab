"""Универсальный инструмент захвата GIF-реплеев (10×10..100×100+) и UI-скриншотов Snake Neural Lab.

Примеры использования:
  # 1. Одна гифка (например, обновить docs/assets/ppo-victory-10x10.gif):
  .\\venv\\Scripts\\python.exe tools\\capture_media.py gif --board-size 10 --attempts 5 --require-victory --out docs\\assets\\ppo-victory-10x10.gif

  # 2. Серия гифок на разных картах вплоть до 100×100:
  .\\venv\\Scripts\\python.exe tools\\capture_media.py suite --boards 10,15,20,25,35,50,100 --out-dir media_showcase

  # 3. Обновить скриншоты веб-интерфейса (ui-main.png и ui-network.png) в изолированном сервере:
  .\\venv\\Scripts\\python.exe tools\\capture_media.py screenshots --out-dir docs\\assets
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import threading
import time
from typing import Any
import warnings

warnings.filterwarnings("ignore", message=".*A NumPy version.*SciPy.*", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TESTS_DIR = PROJECT_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import numba
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from snake_lab.config import DIRECTIONS, hunger_budget_for
from snake_lab.env import SnakeEnv, relative_to_absolute
from snake_lab.ppo import PPOAgent, ParallelPPORunner


# Цветовая палитра (синхронизирована с frontend/renderers.js и styles.css)
BG_OUTER = (9, 19, 26)
BG_BOARD = (13, 30, 41)
BORDER_OUTER = (28, 48, 60)
BORDER_INNER = (36, 58, 72)
GRID_LINE = (22, 43, 56)
GRID_MAJOR = (30, 56, 72)
TEXT_PRIMARY = (232, 245, 248)
TEXT_MUTED = (128, 162, 176)
TEXT_VICTORY = (108, 240, 194)
TEXT_END = (242, 168, 96)
BAR_TRACK = (26, 48, 61)
BAR_FILL = (92, 214, 173)
BAR_VICTORY = (108, 240, 194)
BAR_END = (242, 168, 96)
SNAKE_SPINE = (68, 200, 162)
SNAKE_BODY = (92, 214, 173)
SNAKE_TAIL = (54, 178, 139)
SNAKE_HEAD = (215, 255, 244)
SNAKE_EYE = (8, 24, 32)
APPLE_FILL = (223, 35, 56)
APPLE_STROKE = (122, 16, 30)
APPLE_STEM = (107, 71, 40)
APPLE_LEAF = (91, 169, 58)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    )
    search_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
    for name in candidates:
        for d in search_dirs:
            p = d / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


class FrameSnapshot:
    __slots__ = ("snake", "food", "direction", "score", "step", "reason", "done")

    def __init__(
        self,
        snake: list[tuple[int, int]],
        food: tuple[int, int] | None,
        direction: int,
        score: int,
        step: int,
        reason: str = "step",
        done: bool = False,
    ) -> None:
        self.snake = snake
        self.food = food
        self.direction = direction
        self.score = score
        self.step = step
        self.reason = reason
        self.done = done


class AdaptiveEpisodeRecorder:
    """Потоковый сборщик кадров с адаптивным темпом: LIVE 1× в ключевых моментах + читаемый timelapse."""

    def __init__(
        self,
        target_frames: int = 750,
        *,
        pacing: str = "auto",
        open_live: int = 45,
        mid_live: int = 90,
        tail_live: int = 110,
        mid_trigger_step: int = 0,
    ) -> None:
        self.target_frames = max(40, int(target_frames))
        self.pacing = str(pacing)
        self.open_live = max(0, int(open_live)) if self.pacing == "auto" else 0
        self.mid_live = max(0, int(mid_live)) if self.pacing == "auto" else 0
        self.tail_live = max(16, int(tail_live)) if self.pacing == "auto" else 36
        self.mid_trigger_step = max(0, int(mid_trigger_step))

        self.max_buffer = max(self.target_frames * 3, 600)
        self.stride = 1
        self.frames: list[FrameSnapshot] = []
        self.open_frames: list[FrameSnapshot] = []
        self.mid_frames: list[FrameSnapshot] = []
        self._mid_started = False
        self.tail_ring: deque[FrameSnapshot] = deque(maxlen=self.tail_live)

    def record(self, snap: FrameSnapshot, *, force: bool = False) -> None:
        self.tail_ring.append(snap)
        if self.pacing == "auto":
            if snap.step <= self.open_live:
                self.open_frames.append(snap)
            if self.mid_live > 0 and self.mid_trigger_step > 0:
                if (not self._mid_started) and snap.step >= self.mid_trigger_step:
                    self._mid_started = True
                if self._mid_started and len(self.mid_frames) < self.mid_live:
                    self.mid_frames.append(snap)
        if force or (snap.step % self.stride == 0):
            self.frames.append(snap)
            if len(self.frames) > self.max_buffer:
                self.frames = [self.frames[0]] + self.frames[1::2]
                self.stride *= 2

    def finalize(self) -> tuple[list[FrameSnapshot], int]:
        if not self.frames:
            return list(self.tail_ring), 1

        total_steps = max(self.frames[-1].step, self.tail_ring[-1].step if self.tail_ring else 0)

        # Короткая партия (напр. 10×10, <= target_frames и stride == 1): отдаём ВСЕ шаги 1-в-1!
        if self.stride == 1 and len(self.frames) <= self.target_frames:
            seen: set[int] = set()
            out: list[FrameSnapshot] = []
            for fr in self.frames:
                if fr.step not in seen:
                    seen.add(fr.step)
                    out.append(fr)
            for fr in self.tail_ring:
                if fr.step not in seen:
                    seen.add(fr.step)
                    out.append(fr)
            out.sort(key=lambda f: f.step)
            return out, 1

        # Длинная партия: в режиме auto собираем [открытие 1×] + [плавный timelapse] + [середина 1×] + [финал 1×]
        if self.pacing == "auto":
            live_steps: dict[int, FrameSnapshot] = {}
            for fr in self.open_frames:
                live_steps[fr.step] = fr
            # Среднюю 1×-вставку включаем только если партия действительно длинная (> 4500 шагов)
            if total_steps >= 4500:
                for fr in self.mid_frames:
                    live_steps[fr.step] = fr
            for fr in self.tail_ring:
                live_steps[fr.step] = fr

            tl_budget = max(120, self.target_frames - len(live_steps))
            tl_candidates = [fr for fr in self.frames if fr.step not in live_steps]
            if len(tl_candidates) > tl_budget:
                idxs = np.linspace(0, len(tl_candidates) - 1, tl_budget, dtype=np.int64)
                tl_picked = [tl_candidates[int(i)] for i in idxs]
            else:
                tl_picked = tl_candidates

            merged_map = dict(live_steps)
            for fr in tl_picked:
                merged_map[fr.step] = fr
            merged = sorted(merged_map.values(), key=lambda f: f.step)
            eff_stride = max(1, int(round(total_steps / max(1, len(merged) - 1))))
            return merged, eff_stride

        # Uniform режим
        seen_steps: set[int] = set()
        merged = []
        for fr in self.frames:
            if fr.step not in seen_steps:
                seen_steps.add(fr.step)
                merged.append(fr)
        tail_list = list(self.tail_ring)
        if tail_list:
            tail_step_stride = max(1, len(tail_list) // 24)
            for idx, fr in enumerate(tail_list):
                if (idx % tail_step_stride == 0 or idx == len(tail_list) - 1) and fr.step not in seen_steps:
                    seen_steps.add(fr.step)
                    merged.append(fr)
        merged.sort(key=lambda f: f.step)
        if len(merged) > self.target_frames:
            keep_tail = min(24, max(4, self.target_frames // 10))
            head_part = merged[:-keep_tail]
            tail_part = merged[-keep_tail:]
            need_head = max(1, self.target_frames - len(tail_part))
            if len(head_part) > need_head:
                idxs = np.linspace(0, len(head_part) - 1, need_head, dtype=np.int64)
                head_part = [head_part[int(i)] for i in idxs]
            merged = head_part + tail_part
        eff_stride = max(1, int(round(merged[-1].step / max(1, len(merged) - 1)))) if len(merged) > 1 else 1
        return merged, eff_stride


def _auto_target_frames(board_size: int) -> int:
    if board_size <= 10:
        return 1200  # 10×10 пишется целиком 1-в-1 (обычно ~750–950 кадров)
    if board_size <= 15:
        return 760
    if board_size <= 25:
        return 780
    return 820


def _auto_mid_trigger_step(board_size: int, max_steps: int) -> int:
    if board_size <= 15:
        return 0
    if board_size <= 20:
        return 5_000
    if board_size <= 25:
        return 14_000
    if max_steps <= 0:
        # Без лимита шагов: запускаем живую 1× вставку на зрелой змейке
        return min(300_000, int(board_size) * int(board_size) * 30)
    return max(15_000, int(max_steps * 0.45))


def _compute_frame_durations(
    frames: list[FrameSnapshot],
    *,
    pacing: str,
    fps_override: float | None,
    end_hold_ms: int,
) -> tuple[list[int], float]:
    """Вычисляет индивидуальную длительность каждого кадра (мс) в зависимости от шага и длины партии."""
    n = len(frames)
    if n == 0:
        return [], 16.0
    if fps_override is not None and fps_override > 0:
        base_ms = max(20, int(round(1000.0 / float(fps_override))))
        durs = [base_ms] * n
        durs[-1] = max(base_ms, int(end_hold_ms))
        return durs, float(fps_override)

    total_steps = frames[-1].step
    # Адаптируем базовый темп: короткие партии спокойнее (16 fps), длинные timelapse — читаемые (12.5 fps), LIVE-вставки — 16 fps
    if total_steps <= 1_400:
        live_ms = 62  # ~16.1 fps
        tl_ms = 62
    elif total_steps <= 8_000:
        live_ms = 58  # ~17.2 fps
        tl_ms = 70    # ~14.3 fps
    else:
        live_ms = 62  # ~16.1 fps в живых 1× вставках
        tl_ms = 82    # ~12.2 fps в timelapse, чтобы глаз успевал считывать рост

    durs = [live_ms] * n
    for i in range(1, n):
        delta = frames[i].step - frames[i - 1].step
        durs[i] = live_ms if (delta <= 1 or pacing == "live") else tl_ms
    durs[-1] = max(live_ms, int(end_hold_ms))
    avg_ms = sum(durs[:-1]) / max(1, len(durs) - 1) if n > 1 else float(live_ms)
    return durs, round(1000.0 / max(1.0, avg_ms), 1)


def _load_ppo_agent(ckpt_path: Path, device: str = "cpu") -> PPOAgent:
    import eval_ppo  # type: ignore[import-not-found]

    agent = eval_ppo.load_ppo_checkpoint(ckpt_path, tail_blocked_logit_bias=0.0)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type != "cpu":
        agent.online_net.to(dev)
        agent.inference_net.to(dev)
        agent.device = dev
    return agent


def run_single_episode(
    agent: PPOAgent,
    *,
    board_size: int,
    seed: int,
    max_steps: int,
    target_frames: int,
    pacing: str = "auto",
    use_hungry_escape: bool = True,
    progress_every: int = 10_000,
) -> dict[str, Any]:
    """Прогоняет один эпизод PPO на карте любого размера и собирает кадры для GIF."""
    use_ema = bool(getattr(agent, "ema_active", False))
    net = agent.inference_net if use_ema else agent.online_net
    net.eval()
    target_dev = next(net.parameters()).device

    ep_rng = random.Random(int(seed) * 1_000_003)
    runner = ParallelPPORunner(
        1,
        int(board_size),
        env_factory=lambda b: SnakeEnv(board_size=b),
        replay_env_count=0,
        gru_dim=agent.gru_dim,
    )
    if runner.h_states.device != target_dev:
        runner.h_states = runner.h_states.to(target_dev)

    env = runner.envs[0]
    env._rng = ep_rng
    env.reset(return_obs=False)
    runner.prev_actions[0] = -1
    runner.h_states.zero_()

    victory_score = int(board_size) * int(board_size) - 3
    recorder = AdaptiveEpisodeRecorder(
        target_frames=target_frames,
        pacing=pacing,
        mid_trigger_step=_auto_mid_trigger_step(board_size, max_steps),
    )
    recorder.record(
        FrameSnapshot(
            snake=list(env.snake),
            food=env.food,
            direction=int(env.direction),
            score=int(env.score),
            step=0,
            reason="start",
            done=False,
        ),
        force=True,
    )

    t0 = time.perf_counter()
    with torch.inference_mode():
        while not env.done and (max_steps <= 0 or env.step_count < max_steps):
            states, maps_nhwc = runner._fill_batch_obs_nhwc(agent)
            risk_sig = runner._batch_risk_states[0] if runner._batch_risk_states is not None else states[0]

            sig_t = torch.from_numpy(states).to(target_dev)
            map_t = torch.from_numpy(maps_nhwc).permute(0, 3, 1, 2).to(target_dev)
            logits_t, _, h_next = net.forward_step(sig_t, map_t, runner.h_states)
            runner.h_states.copy_(h_next)

            logits_np = logits_t[0].detach().cpu().numpy().astype(np.float32, copy=False)
            masked_np = agent._masked_policy_logits_np(logits_np, states[0], risk_sig=risk_sig)
            probs_np = agent._softmax_np(masked_np)

            if use_ema and use_hungry_escape:
                h_ratio = float(env.steps_without_food) / max(
                    1.0, float(hunger_budget_for(env.score, env.board_size))
                )
                act, _, _ = agent._pick_eval_action(
                    probs_np,
                    states[0],
                    masked_np,
                    hunger_ratio=h_ratio,
                    risk_sig=risk_sig,
                    rng=ep_rng,
                )
            else:
                act = int(np.argmax(probs_np))

            abs_dir = relative_to_absolute(env.direction, act)
            env.step(abs_dir, return_obs=False)
            runner.prev_actions[0] = act

            step_now = int(env.step_count)
            hit_cap = (max_steps > 0) and (step_now >= max_steps)
            is_done = bool(env.done or hit_cap)
            reason = str(env.last_reason if env.done else ("step_cap" if is_done else "step"))
            recorder.record(
                FrameSnapshot(
                    snake=list(env.snake),
                    food=None if reason == "victory" else env.food,
                    direction=int(env.direction),
                    score=int(env.score),
                    step=step_now,
                    reason=reason,
                    done=is_done,
                ),
                force=is_done,
            )
            if progress_every > 0 and step_now % progress_every == 0 and not is_done:
                el = time.perf_counter() - t0
                fill_now = 100.0 * (len(env.snake)) / float(board_size * board_size)
                print(
                    f"  [{board_size}x{board_size} seed={seed}] step={step_now:,} score={env.score}/{victory_score} "
                    f"({fill_now:.1f}%) | {step_now/max(1e-6, el):.0f} steps/s",
                    flush=True,
                )

    elapsed_s = time.perf_counter() - t0
    frames, eff_stride = recorder.finalize()
    final_reason = str(env.last_reason if env.done else "step_cap")
    final_fill_pct = 100.0 * float(int(env.score) + 3) / float(board_size * board_size)
    return {
        "board_size": int(board_size),
        "seed": int(seed),
        "score": int(env.score),
        "victory_score": victory_score,
        "victory": final_reason == "victory",
        "reason": final_reason,
        "fill_pct": round(final_fill_pct, 2),
        "steps": int(env.step_count),
        "elapsed_s": round(elapsed_s, 2),
        "steps_per_sec": round(float(env.step_count) / max(1e-6, elapsed_s), 1),
        "frames": frames,
        "frame_count": len(frames),
        "effective_stride": eff_stride,
    }


def _auto_board_px(board_size: int) -> int:
    if board_size <= 20:
        return 400
    if board_size <= 35:
        return 490
    if board_size <= 55:
        return 500
    return 600


class BoardGifRenderer:
    """Адаптивный рендерер в стиле Snake Neural Lab (от 10×10 до 100×100+)."""

    def __init__(
        self,
        *,
        board_size: int,
        board_px: int | None = None,
        title: str = "PPO (19×19 Map + MinGRU)",
        eff_stride: int = 1,
    ) -> None:
        self.board_size = int(board_size)
        raw_px = int(board_px) if board_px else _auto_board_px(self.board_size)
        # Подгоняем board_px под кратность board_size для идеально ровной сетки на больших полях
        if self.board_size >= 30:
            cell_int = max(4, int(round(raw_px / self.board_size)))
            self.board_px = cell_int * self.board_size
        else:
            self.board_px = raw_px
        self.cell = self.board_px / float(self.board_size)
        self.pad = 12
        self.hud_h = 54
        self.width = self.board_px + self.pad * 2
        self.height = self.hud_h + self.board_px + self.pad
        self.board_x = self.pad
        self.board_y = self.hud_h
        self.title = title
        self.eff_stride = max(1, int(eff_stride))
        self.victory_score = self.board_size * self.board_size - 3

        self.font_title = _load_font(16, bold=True)
        self.font_sub = _load_font(12, bold=False)
        self.font_score = _load_font(15, bold=True)

        self.mode = "detailed" if self.cell >= 16.0 else ("medium" if self.cell >= 7.0 else "macro")
        self._bg_template = self._build_background_template()

    def _build_background_template(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), BG_OUTER)
        draw = ImageDraw.Draw(img)
        bx, by, bs = self.board_x, self.board_y, self.board_px
        # Внешняя рамка-свечение
        draw.rectangle([bx - 5, by - 5, bx + bs + 4, by + bs + 4], fill=(15, 31, 41), outline=BORDER_OUTER, width=1)
        # Тело доски
        draw.rectangle([bx, by, bx + bs - 1, by + bs - 1], fill=BG_BOARD, outline=BORDER_INNER, width=1)

        # Сетка
        if self.cell >= 10.0:
            for i in range(1, self.board_size):
                off = int(round(i * self.cell))
                draw.line([(bx + off, by + 1), (bx + off, by + bs - 2)], fill=GRID_LINE, width=1)
                draw.line([(bx + 1, by + off), (bx + bs - 2, by + off)], fill=GRID_LINE, width=1)
        elif self.cell >= 5.0:
            # На крупных картах (50×50..100×100) рисуем крупную сетку каждые 5 или 10 клеток, чтобы не рябило
            step_g = 5 if self.board_size <= 50 else 10
            for i in range(step_g, self.board_size, step_g):
                off = int(round(i * self.cell))
                draw.line([(bx + off, by + 1), (bx + off, by + bs - 2)], fill=GRID_MAJOR, width=1)
                draw.line([(bx + 1, by + off), (bx + bs - 2, by + off)], fill=GRID_MAJOR, width=1)
        return img

    def _draw_hud(self, draw: ImageDraw.ImageDraw, snap: FrameSnapshot, step_delta: int = 1) -> None:
        bx, bs = self.board_x, self.board_px
        # Левый блок: заголовок и подзаголовок
        draw.text((bx, 8), self.title, font=self.font_title, fill=TEXT_PRIMARY)
        fill_pct = 100.0 * float(len(snap.snake)) / float(self.board_size * self.board_size)
        sub = f"{self.board_size}×{self.board_size} • Step {snap.step:,} • {fill_pct:.1f}%"
        draw.text((bx, 30), sub, font=self.font_sub, fill=TEXT_MUTED)
        if self.eff_stride > 1:
            sub_bb = draw.textbbox((bx, 30), sub, font=self.font_sub)
            sx = sub_bb[2] + 6
            if step_delta <= 1:
                draw.text((sx, 30), "• LIVE 1×", font=self.font_sub, fill=TEXT_VICTORY)
            else:
                draw.text((sx, 30), f"• {step_delta}×", font=self.font_sub, fill=(118, 186, 206))

        # Правый блок: счёт/статус + прогресс-бар
        if snap.done and snap.reason == "victory":
            score_txt = f"{snap.score}/{self.victory_score} • VICTORY!"
            score_col = TEXT_VICTORY
            bar_col = BAR_VICTORY
        elif snap.done:
            short_r = snap.reason.replace("_collision", "").replace("_", " ").upper()
            score_txt = f"{snap.score}/{self.victory_score} • {short_r}"
            score_col = TEXT_END
            bar_col = BAR_END
        else:
            score_txt = f"Score {snap.score}/{self.victory_score}"
            score_col = TEXT_PRIMARY
            bar_col = BAR_FILL

        bbox = draw.textbbox((0, 0), score_txt, font=self.font_score)
        tw = bbox[2] - bbox[0]
        right_x = bx + bs
        draw.text((right_x - tw, 8), score_txt, font=self.font_score, fill=score_col)

        bar_w = min(155, max(96, bs // 3))
        bar_h = 7
        bar_x0 = right_x - bar_w
        bar_y0 = 33
        draw.rounded_rectangle([bar_x0, bar_y0, right_x, bar_y0 + bar_h], radius=4, fill=BAR_TRACK)
        ratio = max(0.0, min(1.0, float(snap.score) / max(1.0, float(self.victory_score))))
        fill_w = int(round(bar_w * ratio))
        if fill_w >= 4:
            draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + bar_h], radius=4, fill=bar_col)

    def _draw_board_detailed(self, img: Image.Image, snap: FrameSnapshot) -> None:
        # 2× суперсэмплинг области поля для идеального сглаживания (как Canvas в браузере)
        ss = 2
        bs_hi = self.board_px * ss
        c = self.cell * ss
        patch = self._bg_template.crop(
            (self.board_x, self.board_y, self.board_x + self.board_px, self.board_y + self.board_px)
        ).resize((bs_hi, bs_hi), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(patch)

        # Яблоко
        if snap.food is not None:
            fx, fy = snap.food
            cx = fx * c + c * 0.5
            cy = fy * c + c * 0.52
            a = c * 0.84
            r = a * 0.40
            draw.rounded_rectangle(
                [cx - a * 0.5, cy - a * 0.5, cx + a * 0.5, cy + a * 0.5],
                radius=r,
                fill=APPLE_FILL,
                outline=APPLE_STROKE,
                width=max(2, int(round(c * 0.05))),
            )
            # Черенок и листик
            draw.line(
                [(cx, cy - a * 0.44), (cx + a * 0.09, cy - a * 0.70)],
                fill=APPLE_STEM,
                width=max(2, int(round(c * 0.06))),
            )
            draw.ellipse(
                [cx + a * 0.04, cy - a * 0.64, cx + a * 0.34, cy - a * 0.44],
                fill=APPLE_LEAF,
            )

        # Змейка: соединительный хребет + округлые сегменты
        snake = snap.snake
        if snake:
            if len(snake) > 1:
                spine_w = max(4, int(round(c * 0.58)))
                pts = [(sx * c + c * 0.5, sy * c + c * 0.5) for (sx, sy) in snake]
                draw.line(pts, fill=SNAKE_SPINE, width=spine_w, joint="curve")
                # Подкругляем стыки
                sr = spine_w * 0.5
                for px, py in pts:
                    draw.ellipse([px - sr, py - sr, px + sr, py + sr], fill=SNAKE_SPINE)

            inset = c * 0.04
            seg_sz = c * 0.92
            rad = max(4.0, c * 0.40)
            n = len(snake)
            for idx in range(n - 1, -1, -1):
                sx, sy = snake[idx]
                x0 = sx * c + inset
                y0 = sy * c + inset
                col = SNAKE_HEAD if idx == 0 else (SNAKE_TAIL if idx == n - 1 else SNAKE_BODY)
                draw.rounded_rectangle([x0, y0, x0 + seg_sz, y0 + seg_sz], radius=rad, fill=col)

            # Глаза на голове по направлению движения
            hx, hy = snake[0]
            hcx = hx * c + c * 0.5
            hcy = hy * c + c * 0.5
            dx, dy = DIRECTIONS[snap.direction % 4]
            px_v, py_v = -dy, dx  # перпендикуляр
            fwd = c * 0.16
            side = c * 0.19
            er = max(2.2, c * 0.085)
            for sign in (-1.0, 1.0):
                ex = hcx + dx * fwd + px_v * side * sign
                ey = hcy + dy * fwd + py_v * side * sign
                draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=SNAKE_EYE)

        down = patch.resize((self.board_px, self.board_px), Image.Resampling.LANCZOS)
        img.paste(down, (self.board_x, self.board_y))

    def _draw_board_medium(self, img: Image.Image, snap: FrameSnapshot) -> None:
        draw = ImageDraw.Draw(img)
        bx, by, c = self.board_x, self.board_y, self.cell

        if snap.food is not None:
            fx, fy = snap.food
            x0 = bx + fx * c + c * 0.08
            y0 = by + fy * c + c * 0.08
            sz = c * 0.84
            draw.ellipse([x0, y0, x0 + sz, y0 + sz], fill=APPLE_FILL, outline=APPLE_STROKE, width=1)
            # Блик на яблоке для лучшей заметности
            draw.ellipse([x0 + sz * 0.22, y0 + sz * 0.18, x0 + sz * 0.44, y0 + sz * 0.40], fill=(255, 165, 175))

        snake = snap.snake
        if snake:
            n = len(snake)
            if n > 1:
                spine_w = max(2, int(round(c * 0.58)))
                pts = [(bx + sx * c + c * 0.5, by + sy * c + c * 0.5) for (sx, sy) in snake]
                draw.line(pts, fill=SNAKE_SPINE, width=spine_w)

            inset = max(0.5, c * 0.07)
            sz = max(2.0, c - inset * 2)
            rad = max(1.5, c * 0.32)
            for idx in range(n - 1, -1, -1):
                sx, sy = snake[idx]
                x0 = bx + sx * c + inset
                y0 = by + sy * c + inset
                if idx == 0:
                    col = SNAKE_HEAD
                elif idx == n - 1:
                    col = SNAKE_TAIL
                else:
                    # Лёгкий градиент вдоль тела, чтобы читалась укладка на 35×35..50×50
                    t = idx / max(1, n - 1)
                    col = (
                        int(round(108 - 42 * t)),
                        int(round(230 - 52 * t)),
                        int(round(188 - 44 * t)),
                    )
                draw.rounded_rectangle([x0, y0, x0 + sz, y0 + sz], radius=rad, fill=col)

            # Мини-глаза
            hx, hy = snake[0]
            hcx = bx + hx * c + c * 0.5
            hcy = by + hy * c + c * 0.5
            dx, dy = DIRECTIONS[snap.direction % 4]
            px_v, py_v = -dy, dx
            fwd = c * 0.16
            side = c * 0.18
            er = max(1.0, c * 0.09)
            for sign in (-1.0, 1.0):
                ex = hcx + dx * fwd + px_v * side * sign
                ey = hcy + dy * fwd + py_v * side * sign
                draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=SNAKE_EYE)

    def _draw_board_macro(self, img: Image.Image, snap: FrameSnapshot) -> None:
        """Сверхбыстрый попиксельный NumPy-рендер для гигантских полей (60×60..100×100+)."""
        bs = self.board_px
        ci = int(round(self.cell))
        patch = np.asarray(
            self._bg_template.crop((self.board_x, self.board_y, self.board_x + bs, self.board_y + bs)),
            dtype=np.uint8,
        ).copy()

        snake = snap.snake
        n = len(snake)
        if n > 0:
            # 1px зазор вокруг каждого сегмента + мост только между соседними по телу сегментами!
            # Это позволяет визуально видеть каждую складку змейки на поле 100×100!
            pad = 1 if ci >= 5 else 0
            seg_lo = pad
            seg_hi = ci - pad if ci >= 5 else ci

            for idx in range(n - 1, -1, -1):
                sx, sy = snake[idx]
                if idx == 0:
                    col = (232, 255, 248)
                elif idx == n - 1:
                    col = (44, 146, 114)
                else:
                    t = idx / max(1, n - 1)
                    col = (
                        int(116 - 62 * t),
                        int(238 - 84 * t),
                        int(196 - 68 * t),
                    )
                x0 = sx * ci
                y0 = sy * ci
                patch[y0 + seg_lo : y0 + seg_hi, x0 + seg_lo : x0 + seg_hi] = col

                # Соединительный мостик к предыдущему сегменту (idx - 1)
                if idx > 0 and pad > 0:
                    px, py = snake[idx - 1]
                    dx = px - sx
                    dy = py - sy
                    if dx == 1:
                        patch[y0 + seg_lo : y0 + seg_hi, x0 + seg_hi : x0 + ci + seg_lo] = col
                    elif dx == -1:
                        patch[y0 + seg_lo : y0 + seg_hi, x0 - pad : x0 + seg_lo] = col
                    elif dy == 1:
                        patch[y0 + seg_hi : y0 + ci + seg_lo, x0 + seg_lo : x0 + seg_hi] = col
                    elif dy == -1:
                        patch[y0 - pad : y0 + seg_lo, x0 + seg_lo : x0 + seg_hi] = col

            # Яркое свечение головы на 100×100, чтобы легко следить за ней глазами
            hx, hy = snake[0]
            hx0 = max(0, hx * ci - 1)
            hy0 = max(0, hy * ci - 1)
            hx1 = min(bs, (hx + 1) * ci + 1)
            hy1 = min(bs, (hy + 1) * ci + 1)
            patch[hy0:hy1, hx0:hx1] = (232, 255, 248)

        # Яблоко с контрастным ореолом (чтобы одна клетка из 10 000 всегда была отчётливо видна)
        if snap.food is not None:
            fx, fy = snap.food
            ax0 = fx * ci
            ay0 = fy * ci
            # Мягкий красный ореол на ±2 px вокруг яблока
            ox0 = max(0, ax0 - 2)
            oy0 = max(0, ay0 - 2)
            ox1 = min(bs, ax0 + ci + 2)
            oy1 = min(bs, ay0 + ci + 2)
            patch[oy0:oy1, ox0:ox1] = (140, 24, 42)
            patch[ay0 : ay0 + ci, ax0 : ax0 + ci] = (255, 42, 70)
            if ci >= 4:
                patch[ay0 + 1 : ay0 + ci - 1, ax0 + 1 : ax0 + ci - 1] = (255, 110, 128)

        img.paste(Image.fromarray(patch, mode="RGB"), (self.board_x, self.board_y))

    def render(self, snap: FrameSnapshot, step_delta: int = 1) -> Image.Image:
        img = self._bg_template.copy()
        draw = ImageDraw.Draw(img)
        self._draw_hud(draw, snap, step_delta=step_delta)
        if self.mode == "detailed":
            self._draw_board_detailed(img, snap)
        elif self.mode == "medium":
            self._draw_board_medium(img, snap)
        else:
            self._draw_board_macro(img, snap)
        return img


def save_gif(
    frames_rgb: list[Image.Image],
    out_path: Path,
    *,
    fps: float = 16.0,
    durations_ms: list[int] | None = None,
    end_hold_ms: int = 2200,
    palette_colors: int = 64,
) -> int:
    """Кодирует список RGB-кадров в чёткий GIF с единой адаптивной палитрой и гибким темпом."""
    if not frames_rgb:
        raise ValueError("No frames to save")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Строим общую палитру по выборке из 16 кадров (включая первый, середину и финал)
    sample_idxs = sorted(set(np.linspace(0, len(frames_rgb) - 1, min(16, len(frames_rgb)), dtype=np.int64).tolist()))
    w, h = frames_rgb[0].size
    strip = Image.new("RGB", (w, h * len(sample_idxs)))
    for i, idx in enumerate(sample_idxs):
        strip.paste(frames_rgb[idx], (0, i * h))
    palette_img = strip.quantize(colors=max(16, min(256, int(palette_colors))), method=Image.Quantize.MEDIANCUT)

    dither = Image.Dither.NONE
    quantized = [fr.quantize(palette=palette_img, dither=dither) for fr in frames_rgb]

    if durations_ms is not None and len(durations_ms) == len(quantized):
        durations = list(durations_ms)
    else:
        frame_ms = max(20, int(round(1000.0 / max(1.0, float(fps)))))
        durations = [frame_ms] * len(quantized)
        durations[-1] = max(frame_ms, int(end_hold_ms))

    quantized[0].save(
        out_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_path.stat().st_size


def record_and_render_gif(
    agent: PPOAgent,
    *,
    board_size: int,
    out_path: Path,
    snapshot_out: Path | None = None,
    meta_out: Path | None = None,
    seed: int = 2026,
    attempts: int = 1,
    require_victory: bool = False,
    max_steps: int | None = None,
    board_px: int | None = None,
    target_frames: int | None = None,
    fps: float | None = None,
    pacing: str = "auto",
    end_hold_ms: int = 2200,
    title: str | None = None,
) -> dict[str, Any]:
    """Подбирает лучший эпизод (из attempts) и рендерит GIF с адаптивной скоростью + PNG финала."""
    if max_steps is None:
        eff_max_steps = min(250_000, max(2500, int(board_size) * int(board_size) * 100))
    else:
        eff_max_steps = int(max_steps)  # 0 = без лимита шагов (до естественного финала)
    eff_target_frames = int(target_frames) if target_frames else _auto_target_frames(board_size)
    best_ep: dict[str, Any] | None = None

    for attempt_i in range(max(1, int(attempts))):
        cur_seed = int(seed) + attempt_i
        ep = run_single_episode(
            agent,
            board_size=board_size,
            seed=cur_seed,
            max_steps=eff_max_steps,
            target_frames=eff_target_frames,
            pacing=pacing,
        )
        print(
            f"[{board_size}x{board_size} attempt {attempt_i+1}/{attempts} seed={cur_seed}] "
            f"{'VICTORY' if ep['victory'] else ep['reason']} | score={ep['score']}/{ep['victory_score']} "
            f"({ep['fill_pct']:.1f}%) | steps={ep['steps']:,} | {ep['elapsed_s']:.1f}s ({ep['steps_per_sec']:.0f} st/s)",
            flush=True,
        )
        if best_ep is None or (ep["victory"], ep["score"], -ep["steps"]) > (
            best_ep["victory"],
            best_ep["score"],
            -best_ep["steps"],
        ):
            best_ep = ep
        if require_victory and ep["victory"]:
            break

    assert best_ep is not None
    auto_title = title or f"PPO ({agent.map_size}×{agent.map_size} Map + MinGRU)"
    renderer = BoardGifRenderer(
        board_size=board_size,
        board_px=board_px,
        title=auto_title,
        eff_stride=best_ep["effective_stride"],
    )

    snaps: list[FrameSnapshot] = best_ep["frames"]
    durations_ms, avg_fps = _compute_frame_durations(
        snaps,
        pacing=pacing,
        fps_override=fps,
        end_hold_ms=end_hold_ms,
    )

    t_r0 = time.perf_counter()
    frames_rgb: list[Image.Image] = []
    for i, sn in enumerate(snaps):
        delta = 1 if i == 0 else max(1, sn.step - snaps[i - 1].step)
        frames_rgb.append(renderer.render(sn, step_delta=delta))

    size_bytes = save_gif(frames_rgb, out_path, durations_ms=durations_ms, end_hold_ms=end_hold_ms)
    if snapshot_out is not None:
        snapshot_out.parent.mkdir(parents=True, exist_ok=True)
        frames_rgb[-1].save(snapshot_out)
    render_s = time.perf_counter() - t_r0

    summary = {k: v for k, v in best_ep.items() if k != "frames"}
    summary["gif_path"] = str(out_path)
    summary["gif_file"] = out_path.name
    summary["gif_size_kb"] = round(size_bytes / 1024.0, 1)
    summary["image_size"] = list(frames_rgb[0].size)
    summary["avg_fps"] = avg_fps
    summary["duration_s"] = round(sum(durations_ms) / 1000.0, 1)
    summary["pacing"] = pacing
    summary["render_s"] = round(render_s, 2)
    summary["model_updates"] = int(getattr(agent, "total_updates", 0))
    summary["model_params"] = int(agent.param_count())
    if snapshot_out is not None:
        summary["snapshot_path"] = str(snapshot_out)
        summary["snapshot_file"] = snapshot_out.name
    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  -> saved {out_path} ({summary['gif_size_kb']:.1f} KB, {len(frames_rgb)} frames, "
        f"~{summary['duration_s']}s @ {avg_fps}fps, {frames_rgb[0].size[0]}x{frames_rgb[0].size[1]}, render={render_s:.1f}s)",
        flush=True,
    )
    return summary


def build_html_gallery(
    showcase_dir: Path,
    *,
    out_html: Path | None = None,
    title: str = "Snake Neural Lab — PPO Showcase (10×10 → 100×100)",
    include_ui_assets: bool = True,
) -> Path:
    """Собирает единую красивую HTML-страницу со всеми GIF-ками, таблицей метрик, lightbox и переключением GIF/PNG."""
    import html as html_lib

    showcase_dir = Path(showcase_dir)
    records_by_bs: dict[int, dict[str, Any]] = {}

    # 1. Загружаем индивидуальные мета-файлы ppo_*x*_meta.json и summary.json
    summary_path = showcase_dir / "summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "board_size" in item:
                        records_by_bs[int(item["board_size"])] = item
        except Exception:
            pass

    for mp in sorted(showcase_dir.glob("ppo_*_meta.json")):
        try:
            item = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(item, dict) and "board_size" in item:
                records_by_bs[int(item["board_size"])] = item
        except Exception:
            pass

    # Подхватываем любые ppo_NxN.gif, даже если для них нет meta-json
    for gp in sorted(showcase_dir.glob("ppo_*x*.gif")):
        stem = gp.stem.replace("ppo_", "")
        parts = stem.split("x")
        if len(parts) == 2 and parts[0].isdigit():
            bs = int(parts[0])
            if bs not in records_by_bs:
                snap = showcase_dir / f"ppo_{bs}x{bs}_final.png"
                records_by_bs[bs] = {
                    "board_size": bs,
                    "gif_file": gp.name,
                    "snapshot_file": snap.name if snap.exists() else "",
                    "gif_size_kb": round(gp.stat().st_size / 1024.0, 1),
                    "victory": False,
                    "reason": "unknown",
                    "score": 0,
                    "victory_score": bs * bs - 3,
                    "fill_pct": 0.0,
                    "steps": 0,
                    "frame_count": 0,
                    "avg_fps": 0.0,
                    "duration_s": 0.0,
                }

    items = [records_by_bs[k] for k in sorted(records_by_bs.keys())]
    if not items:
        raise FileNotFoundError(f"No ppo_*x*.gif files found in {showcase_dir}")

    # Сохраняем объединённый summary.json
    summary_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    # Копируем свежие UI-скриншоты рядом в ui_assets/, чтобы HTML работал при открытии с любого пути
    ui_block_html = ""
    if include_ui_assets:
        assets_dir = PROJECT_ROOT / "docs" / "assets"
        ui_main = assets_dir / "ui-main.png"
        ui_net = assets_dir / "ui-network.png"
        if ui_main.exists() and ui_net.exists():
            ui_sub = showcase_dir / "ui_assets"
            ui_sub.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ui_main, ui_sub / "ui-main.png")
            shutil.copy2(ui_net, ui_sub / "ui-network.png")
            ui_block_html = """
      <section class="section">
        <div class="section-head">
          <h2>Веб-интерфейс и граф сети (актуальные скриншоты)</h2>
          <p>48 входных сигналов (A1b_comp_full) + эго-карта 19×19×6 + MinGRU(96)</p>
        </div>
        <div class="ui-grid">
          <figure class="card ui-card">
            <img src="ui_assets/ui-main.png" alt="Главный экран Snake Neural Lab" loading="lazy" onclick="openLightbox(this.src, 'Главный экран — PPO (Map)')" />
            <figcaption>Главный экран: игровое поле, управление весами и статистика</figcaption>
          </figure>
          <figure class="card ui-card">
            <img src="ui_assets/ui-network.png" alt="Нейросеть и аналитика" loading="lazy" onclick="openLightbox(this.src, 'Нейросеть и аналитика — 48 сигналов + 19×19')" />
            <figcaption>Живой граф сети (48 → 96 → 48), эго-карта 19×19 и итог игры 97/97</figcaption>
          </figure>
        </div>
      </section>
"""

    model_updates = max((int(it.get("model_updates", 0)) for it in items), default=0)
    model_params = max((int(it.get("model_params", 86264)) for it in items), default=86264)
    victories_cnt = sum(1 for it in items if it.get("victory"))
    max_board = max(int(it["board_size"]) for it in items)

    table_rows = []
    cards_html = []
    for it in items:
        bs = int(it["board_size"])
        gif_file = it.get("gif_file") or f"ppo_{bs}x{bs}.gif"
        snap_file = it.get("snapshot_file") or f"ppo_{bs}x{bs}_final.png"
        victory = bool(it.get("victory"))
        reason = str(it.get("reason", "step_cap"))
        score = int(it.get("score", 0))
        vscore = int(it.get("victory_score", bs * bs - 3))
        fill_pct = float(it.get("fill_pct", 0.0))
        steps = int(it.get("steps", 0))
        frames = int(it.get("frame_count", 0))
        fps = float(it.get("avg_fps", 0.0))
        dur_s = float(it.get("duration_s", 0.0))
        kb = float(it.get("gif_size_kb", 0.0))
        mb_str = f"{kb / 1024.0:.2f} МБ" if kb >= 1024 else f"{kb:.0f} КБ"
        badge_cls = "badge-win" if victory else "badge-alive"
        badge_txt = "VICTORY 100%" if victory else (f"ЖИВА • {fill_pct:.1f}%" if reason == "step_cap" else f"{reason.upper()} • {fill_pct:.1f}%")
        cat = "victory" if victory else "giant"
        zero_shot = " • zero-shot" if bs > 20 else ""

        table_rows.append(
            f"<tr>"
            f"<td><b>{bs}×{bs}</b>{zero_shot}</td>"
            f"<td><span class='badge {badge_cls}'>{html_lib.escape(badge_txt)}</span></td>"
            f"<td>{score:,} / {vscore:,}</td>"
            f"<td>{fill_pct:.1f}%</td>"
            f"<td>{steps:,}</td>"
            f"<td>{frames} ({dur_s:.0f}с @ {fps:.1f} fps)</td>"
            f"<td>{mb_str}</td>"
            f"</tr>"
        )

        cards_html.append(
            f"""
        <article class="card board-card" data-category="{cat}" data-board="{bs}">
          <div class="card-head">
            <div>
              <h3>{bs}×{bs} <span class="muted">({bs*bs:,} клеток{zero_shot})</span></h3>
            </div>
            <span class="badge {badge_cls}">{html_lib.escape(badge_txt)}</span>
          </div>
          <div class="media-wrap">
            <img
              class="board-img"
              src="{html_lib.escape(gif_file)}"
              data-gif="{html_lib.escape(gif_file)}"
              data-png="{html_lib.escape(snap_file)}"
              data-mode="gif"
              alt="PPO {bs}x{bs}"
              onclick="openLightbox(this.src, 'PPO {bs}×{bs} — {score:,}/{vscore:,} ({fill_pct:.1f}%)')"
            />
          </div>
          <div class="metrics">
            <span><small>Счёт</small><b>{score:,} / {vscore:,}</b></span>
            <span><small>Шагов</small><b>{steps:,}</b></span>
            <span><small>Длительность</small><b>{dur_s:.0f}с ({frames} кадр.)</b></span>
            <span><small>Файл</small><b>{mb_str}</b></span>
          </div>
          <div class="card-actions">
            <button type="button" onclick="restartGif(this)">↺ Сначала</button>
            <button type="button" onclick="toggleMode(this)">Финал (PNG)</button>
            <button type="button" onclick="openCardLightbox(this)">⛶ Во весь экран</button>
          </div>
        </article>
"""
        )

    page_html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html_lib.escape(title)}</title>
  <style>
    :root {{
      --bg: #081219;
      --panel: #0e1e29;
      --panel-2: #122634;
      --border: rgba(255, 255, 255, 0.09);
      --text: #e8f5f8;
      --muted: #86a6b6;
      --mint: #5cd6ad;
      --mint-bright: #7af5cc;
      --amber: #f2a860;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 24px 64px;
      background: radial-gradient(circle at top left, #102634 0%, var(--bg) 52%);
      color: var(--text);
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1440px; margin: 0 auto; }}
    .hero {{
      background: linear-gradient(135deg, rgba(18, 38, 52, 0.96), rgba(11, 24, 34, 0.96));
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 24px 28px;
      margin-bottom: 22px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    .hero h1 {{ margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }}
    .hero p {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      background: rgba(92, 214, 173, 0.10);
      border: 1px solid rgba(92, 214, 173, 0.28);
      color: var(--mint-bright);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
    }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin: 18px 0;
    }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    button {{
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }}
    button:hover {{ background: #183446; border-color: rgba(92, 214, 173, 0.45); }}
    button.active {{
      background: rgba(92, 214, 173, 0.18);
      border-color: var(--mint);
      color: var(--mint-bright);
    }}
    .summary-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px 20px;
      margin-bottom: 24px;
      overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid rgba(255,255,255,0.06); white-space: nowrap; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
    tr:last-child td {{ border-bottom: none; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
      gap: 20px;
    }}
    @media (max-width: 600px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .card.hidden {{ display: none; }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .card-head h3 {{ margin: 0; font-size: 18px; }}
    .muted {{ color: var(--muted); font-weight: 400; font-size: 13px; }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .badge-win {{ background: rgba(92, 214, 173, 0.16); color: var(--mint-bright); border: 1px solid rgba(92, 214, 173, 0.4); }}
    .badge-alive {{ background: rgba(242, 168, 96, 0.14); color: var(--amber); border: 1px solid rgba(242, 168, 96, 0.35); }}
    .media-wrap {{
      background: #09131a;
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 6px;
    }}
    .media-wrap img {{
      max-width: 100%;
      height: auto;
      border-radius: 8px;
      cursor: zoom-in;
      display: block;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      background: rgba(9, 19, 26, 0.65);
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .metrics span {{ display: flex; flex-direction: column; gap: 2px; }}
    .metrics small {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
    .metrics b {{ font-size: 13.5px; }}
    .card-actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .card-actions button {{ flex: 1; min-width: 110px; }}
    .section {{ margin-top: 36px; }}
    .section-head {{ margin-bottom: 14px; }}
    .section-head h2 {{ margin: 0 0 4px; font-size: 20px; }}
    .section-head p {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
    .ui-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
    .ui-card {{ margin: 0; }}
    .ui-card img {{ width: 100%; border-radius: 10px; cursor: zoom-in; }}
    .ui-card figcaption {{ color: var(--muted); font-size: 13px; }}
    .lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(4, 10, 14, 0.92);
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 24px;
      z-index: 9999;
      gap: 12px;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{ max-width: 95vw; max-height: 86vh; border-radius: 12px; border: 1px solid rgba(255,255,255,0.16); }}
    .lightbox-cap {{ color: var(--text); font-size: 15px; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <div>
        <h1>{html_lib.escape(title)}</h1>
        <p>Чистая 1-step политика PPORecurrentResNet (эго-окно 19×19×6 + 48 сигналов + MinGRU 96) • без lookahead и циклов Гамильтона</p>
      </div>
      <div class="pills">
        <span class="pill">Updates: {model_updates:,}</span>
        <span class="pill">Параметров: {model_params:,}</span>
        <span class="pill">Побед 100%: {victories_cnt} / {len(items)}</span>
        <span class="pill">Макс. поле: {max_board}×{max_board}</span>
      </div>
    </header>

    <div class="summary-card">
      <table>
        <thead>
          <tr>
            <th>Карта</th>
            <th>Статус</th>
            <th>Счёт</th>
            <th>Заполнение</th>
            <th>Шагов</th>
            <th>Кадры и темп</th>
            <th>Размер GIF</th>
          </tr>
        </thead>
        <tbody>
          {"".join(table_rows)}
        </tbody>
      </table>
    </div>

    <div class="toolbar">
      <div class="filters">
        <button type="button" class="active" onclick="filterCards('all', this)">Все карты ({len(items)})</button>
        <button type="button" onclick="filterCards('victory', this)">Победы 100% ({victories_cnt})</button>
        <button type="button" onclick="filterCards('giant', this)">Гигантские zero-shot</button>
      </div>
      <button type="button" onclick="restartAllGifs()">↺ Перезапустить все GIF синхронно</button>
    </div>

    <main class="grid">
      {"".join(cards_html)}
    </main>

    {ui_block_html}
  </div>

  <div id="lightbox" class="lightbox" onclick="closeLightbox()">
    <img id="lightboxImg" src="" alt="" />
    <div id="lightboxCap" class="lightbox-cap"></div>
  </div>

  <script>
    function filterCards(kind, btn) {{
      document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      document.querySelectorAll('.board-card').forEach(card => {{
        const bs = Number(card.dataset.board || 0);
        const cat = card.dataset.category;
        let show = true;
        if (kind === 'victory') show = (cat === 'victory');
        else if (kind === 'giant') show = (bs >= 35);
        card.classList.toggle('hidden', !show);
      }});
    }}
    function restartGif(btn) {{
      const img = btn.closest('.board-card').querySelector('.board-img');
      const base = img.dataset.gif;
      img.dataset.mode = 'gif';
      img.src = base + '?t=' + Date.now();
      const toggleBtn = btn.parentElement.children[1];
      if (toggleBtn) toggleBtn.textContent = 'Финал (PNG)';
    }}
    function restartAllGifs() {{
      const ts = Date.now();
      document.querySelectorAll('.board-img').forEach(img => {{
        img.dataset.mode = 'gif';
        img.src = img.dataset.gif + '?t=' + ts;
      }});
    }}
    function toggleMode(btn) {{
      const img = btn.closest('.board-card').querySelector('.board-img');
      if (img.dataset.mode === 'gif') {{
        img.dataset.mode = 'png';
        img.src = img.dataset.png;
        btn.textContent = 'Показать GIF';
      }} else {{
        img.dataset.mode = 'gif';
        img.src = img.dataset.gif + '?t=' + Date.now();
        btn.textContent = 'Финал (PNG)';
      }}
    }}
    function openCardLightbox(btn) {{
      const card = btn.closest('.board-card');
      const img = card.querySelector('.board-img');
      const title = card.querySelector('h3').textContent;
      openLightbox(img.src, title);
    }}
    function openLightbox(src, caption) {{
      document.getElementById('lightboxImg').src = src;
      document.getElementById('lightboxCap').textContent = caption || '';
      document.getElementById('lightbox').classList.add('open');
    }}
    function closeLightbox() {{
      document.getElementById('lightbox').classList.remove('open');
    }}
    document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeLightbox(); }});
  </script>
</body>
</html>
"""
    target_html = out_html or (showcase_dir / "index.html")
    target_html.write_text(page_html, encoding="utf-8")
    print(f"[gallery] saved {target_html} ({len(items)} boards)", flush=True)
    return target_html


def capture_ui_screenshots(
    *,
    out_dir: Path,
    url: str | None = None,
    board_size: int = 10,
    min_score: int = 45,
    viewport_width: int = 1280,
    viewport_height: int = 1080,
    wait_completed_episode: bool = True,
) -> dict[str, Any]:
    """Снимает свежие скриншоты веб-интерфейса (ui-main.png и ui-network.png) через Playwright.

    Если --url не указан, поднимает изолированный временный сервер с копией .runtime/ на свободном порту,
    не затрагивая запущенный пользователем сервер и файлы .runtime/.
    """
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    server_obj = None
    backend = None
    tmp_rt: Path | None = None
    orig_paths = None

    try:
        if url:
            target_url = url.rstrip("/")
        else:
            import socket
            import snake_lab.api as web_api
            import snake_lab.backend as web_backend

            tmp_rt = Path(tempfile.mkdtemp(prefix="snake_media_rt_"))
            real_rt = PROJECT_ROOT / ".runtime"
            # Копируем актуальные веса и статистику в изолированный каталог (read-only для оригинала)
            for fname in ("snake_ppo.pt", "snake_dqn.pt", "snake_model_stats.json", "active_context.json"):
                src = real_rt / fname
                if src.exists():
                    shutil.copy2(src, tmp_rt / fname)
            # Гарантируем старт сразу в PPO AI на нужной карте в безопасном режиме
            ctx_path = tmp_rt / "active_context.json"
            ctx_data: dict[str, Any] = {}
            if ctx_path.exists():
                try:
                    ctx_data = json.loads(ctx_path.read_text(encoding="utf-8"))
                except Exception:
                    ctx_data = {}
            ctx_data.update(
                {
                    "agent_kind": "ppo",
                    "mode": "ai",
                    "board_size": int(board_size),
                    "speed_preset": 4,
                    "running": False,
                }
            )
            ctx_path.write_text(json.dumps(ctx_data, ensure_ascii=False, indent=2), encoding="utf-8")

            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
                web_api.RUNTIME_DIR,
            )
            web_backend.RUNTIME_DIR = tmp_rt
            web_backend.AUX_STATS_PATH = tmp_rt / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp_rt / "active_context.json"
            web_backend.PID_PATH = tmp_rt / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp_rt / "backend_perf.log"
            web_api.RUNTIME_DIR = tmp_rt

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                free_port = int(s.getsockname()[1])

            backend = web_backend.SnakeWebBackend(force_cpu=True)
            backend.handle_command({"type": "set_agent_kind", "value": "ppo"})
            backend.handle_command({"type": "set_mode", "value": "ai"})
            backend.handle_command({"type": "set_board_size", "value": int(board_size)})
            backend.handle_command({"type": "set_speed_preset", "value": 4})
            backend.handle_command({"type": "set_running", "value": False})

            # Даём змейке быстро отыграть хотя бы 1 полную партию (для красивого «Итог игры» 97/97!)
            # и затем дойти до фотогеничной середины следующей партии (score >= min_score)
            t_wait0 = time.perf_counter()
            had_victory_snapshot = False
            with backend.lock:
                while time.perf_counter() - t_wait0 < 25.0:
                    backend._perform_step(training_mode=False)
                    if wait_completed_episode and not had_victory_snapshot:
                        if backend.last_death_snapshot and backend.last_death_snapshot.get("reason") == "victory":
                            had_victory_snapshot = True
                    if (not wait_completed_episode or had_victory_snapshot) and int(backend.game.score) >= int(min_score):
                        break

            server_obj = web_api.SnakeHTTPServer(("127.0.0.1", free_port), web_api.SnakeRequestHandler, backend)
            server_thread = threading.Thread(target=server_obj.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            server_thread.start()
            target_url = f"http://127.0.0.1:{free_port}"

            print(
                f"[screenshots] isolated backend ready on {target_url}: "
                f"score={backend.game.score}, updates={backend.agent.total_updates}, "
                f"outcome_reason={backend.last_death_snapshot.get('reason') if backend.last_death_snapshot else None}",
                flush=True,
            )

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": int(viewport_width), "height": int(viewport_height)}, device_scale_factor=1)
            page.goto(target_url, wait_until="domcontentloaded")
            # Ждём отрисовки живого графа, 48 сигналов и канвасов
            page.wait_for_function(
                "() => { const b = document.getElementById('inputGridBadge'); const np = document.getElementById('networkPanel'); return b && /48/.test(b.textContent || '') && np && !np.hidden; }",
                timeout=15000,
            )
            page.wait_for_timeout(800)

            # 1. Главный экран: от header.hero до низа .game-panel / .control-panel
            hero_box = page.locator("header.hero").bounding_box()
            game_box = page.locator("section.game-panel").bounding_box()
            ctrl_box = page.locator("aside.control-panel").bounding_box()
            assert hero_box and game_box and ctrl_box
            pad = 16.0
            clip_main = {
                "x": max(0.0, min(hero_box["x"], game_box["x"]) - pad),
                "y": max(0.0, hero_box["y"] - pad),
                "width": max(hero_box["x"] + hero_box["width"], ctrl_box["x"] + ctrl_box["width"])
                - min(hero_box["x"], game_box["x"])
                + pad * 2,
                "height": max(game_box["y"] + game_box["height"], ctrl_box["y"] + ctrl_box["height"])
                - hero_box["y"]
                + pad * 2,
            }
            main_path = out_dir / "ui-main.png"
            page.screenshot(path=str(main_path), clip=clip_main)

            # 2. Нижняя секция: Нейросеть и аналитика (#networkPanel)
            net_loc = page.locator("#networkPanel")
            net_loc.scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            scroll_x, scroll_y = page.evaluate("() => [window.scrollX, window.scrollY]")
            net_box = net_loc.bounding_box()
            assert net_box
            clip_net = {
                "x": max(0.0, net_box["x"] + float(scroll_x) - pad),
                "y": max(0.0, net_box["y"] + float(scroll_y) - pad),
                "width": net_box["width"] + pad * 2,
                "height": net_box["height"] + pad * 2,
            }
            # Используем full_page=True с абсолютными координатами документа
            net_path = out_dir / "ui-network.png"
            page.screenshot(path=str(net_path), clip=clip_net, full_page=True)

            browser.close()

        m_im = Image.open(main_path)
        n_im = Image.open(net_path)
        res = {
            "ui_main": {"path": str(main_path), "size": list(m_im.size), "kb": round(main_path.stat().st_size / 1024.0, 1)},
            "ui_network": {"path": str(net_path), "size": list(n_im.size), "kb": round(net_path.stat().st_size / 1024.0, 1)},
        }
        print(f"[screenshots] saved {res}", flush=True)
        return res
    finally:
        if server_obj is not None:
            try:
                server_obj.shutdown()
                server_obj.server_close()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.shutdown(fast=False)
            except Exception:
                pass
        if orig_paths is not None:
            import snake_lab.api as web_api
            import snake_lab.backend as web_backend

            (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
                web_api.RUNTIME_DIR,
            ) = orig_paths
        if tmp_rt is not None:
            shutil.rmtree(tmp_rt, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Snake Neural Lab — универсальный захват GIF и UI-скриншотов")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # --- gif ---
    p_gif = sub.add_parser("gif", help="Записать GIF-реплей одного поля (10×10..100×100+)")
    p_gif.add_argument("--checkpoint", default=str(PROJECT_ROOT / ".runtime" / "snake_ppo.pt"))
    p_gif.add_argument("--board-size", type=int, required=True)
    p_gif.add_argument("--seed", type=int, default=2026)
    p_gif.add_argument("--attempts", type=int, default=1)
    p_gif.add_argument("--require-victory", action="store_true")
    p_gif.add_argument("--max-steps", type=int, default=None)
    p_gif.add_argument("--board-px", type=int, default=None)
    p_gif.add_argument("--target-frames", type=int, default=None, help="По умолчанию адаптивно под длину партии")
    p_gif.add_argument("--fps", type=float, default=None, help="По умолчанию адаптивный темп (16 fps LIVE / 12 fps timelapse)")
    p_gif.add_argument("--pacing", choices=["auto", "uniform", "live"], default="auto")
    p_gif.add_argument("--end-hold-ms", type=int, default=2200)
    p_gif.add_argument("--title", default=None)
    p_gif.add_argument("--out", required=True)
    p_gif.add_argument("--snapshot-out", default=None)
    p_gif.add_argument("--meta-out", default=None)
    p_gif.add_argument("--device", default="cpu")
    p_gif.add_argument("--threads", type=int, default=1)

    # --- suite ---
    p_suite = sub.add_parser("suite", help="Прогнать набор карт (напр. 10,15,20,25,35,50,100) и собрать GIF + HTML-галерею")
    p_suite.add_argument("--checkpoint", default=str(PROJECT_ROOT / ".runtime" / "snake_ppo.pt"))
    p_suite.add_argument("--boards", default="10,15,20,25,35,50,100")
    p_suite.add_argument("--out-dir", required=True)
    p_suite.add_argument("--seed", type=int, default=2026)
    p_suite.add_argument("--attempts", type=int, default=1)
    p_suite.add_argument("--require-victory", action="store_true")
    p_suite.add_argument("--max-steps", type=int, default=None)
    p_suite.add_argument("--target-frames", type=int, default=None)
    p_suite.add_argument("--fps", type=float, default=None)
    p_suite.add_argument("--pacing", choices=["auto", "uniform", "live"], default="auto")
    p_suite.add_argument("--end-hold-ms", type=int, default=2200)
    p_suite.add_argument("--title", default=None)
    p_suite.add_argument("--no-html", action="store_true")
    p_suite.add_argument("--device", default="cpu")
    p_suite.add_argument("--threads", type=int, default=1)

    # --- gallery ---
    p_gal = sub.add_parser("gallery", help="Собрать единую HTML-страницу со всеми GIF-ками в папке")
    p_gal.add_argument("--dir", required=True, help="Папка с ppo_*x*.gif и summary.json / *_meta.json")
    p_gal.add_argument("--out", default=None, help="Путь к HTML (по умолчанию <dir>/index.html)")
    p_gal.add_argument("--title", default="Snake Neural Lab — PPO Showcase (10×10 → 100×100)")
    p_gal.add_argument("--no-ui-assets", action="store_true")

    # --- screenshots ---
    p_ss = sub.add_parser("screenshots", help="Снять актуальные скриншоты веб-интерфейса (ui-main.png, ui-network.png)")
    p_ss.add_argument("--url", default=None, help="URL уже запущенного сервера (если не указан — поднимет изолированный)")
    p_ss.add_argument("--out-dir", default=str(PROJECT_ROOT / "docs" / "assets"))
    p_ss.add_argument("--board-size", type=int, default=10)
    p_ss.add_argument("--min-score", type=int, default=45)
    p_ss.add_argument("--viewport-width", type=int, default=1280)
    p_ss.add_argument("--viewport-height", type=int, default=1080)
    p_ss.add_argument("--no-wait-outcome", action="store_true")

    args = parser.parse_args()

    if args.cmd in ("gif", "suite"):
        torch.set_num_threads(max(1, int(args.threads)))
        numba.set_num_threads(max(1, int(args.threads)))
        agent = _load_ppo_agent(Path(args.checkpoint), device=args.device)

    if args.cmd == "gif":
        record_and_render_gif(
            agent,
            board_size=args.board_size,
            out_path=Path(args.out),
            snapshot_out=Path(args.snapshot_out) if args.snapshot_out else None,
            meta_out=Path(args.meta_out) if args.meta_out else None,
            seed=args.seed,
            attempts=args.attempts,
            require_victory=args.require_victory,
            max_steps=args.max_steps,
            board_px=args.board_px,
            target_frames=args.target_frames,
            fps=args.fps,
            pacing=args.pacing,
            end_hold_ms=args.end_hold_ms,
            title=args.title,
        )
    elif args.cmd == "suite":
        boards = [int(x.strip()) for x in args.boards.split(",") if x.strip()]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        reports: list[dict[str, Any]] = []
        for bs in boards:
            rep = record_and_render_gif(
                agent,
                board_size=bs,
                out_path=out_dir / f"ppo_{bs}x{bs}.gif",
                snapshot_out=out_dir / f"ppo_{bs}x{bs}_final.png",
                meta_out=out_dir / f"ppo_{bs}x{bs}_meta.json",
                seed=args.seed,
                attempts=args.attempts,
                require_victory=args.require_victory,
                max_steps=args.max_steps,
                target_frames=args.target_frames,
                fps=args.fps,
                pacing=args.pacing,
                end_hold_ms=args.end_hold_ms,
                title=args.title,
            )
            reports.append(rep)
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== SUITE SUMMARY -> {summary_path} ===", flush=True)
        for r in reports:
            st = "VICTORY" if r["victory"] else r["reason"]
            print(
                f"  {r['board_size']:3d}x{r['board_size']:<3d}: {st:<16s} | "
                f"score={r['score']:>5}/{r['victory_score']:<5} ({r['fill_pct']:5.1f}%) | "
                f"steps={r['steps']:>7,} | {r['frame_count']} fr (~{r['duration_s']}s @ {r['avg_fps']}fps) | "
                f"gif={r['gif_size_kb']:>7.1f} KB",
                flush=True,
            )
        if not args.no_html:
            build_html_gallery(out_dir)
    elif args.cmd == "gallery":
        build_html_gallery(
            Path(args.dir),
            out_html=Path(args.out) if args.out else None,
            title=args.title,
            include_ui_assets=not args.no_ui_assets,
        )
    elif args.cmd == "screenshots":
        capture_ui_screenshots(
            out_dir=Path(args.out_dir),
            url=args.url,
            board_size=args.board_size,
            min_score=args.min_score,
            viewport_width=args.viewport_width,
            viewport_height=args.viewport_height,
            wait_completed_episode=not args.no_wait_outcome,
        )


if __name__ == "__main__":
    main()
