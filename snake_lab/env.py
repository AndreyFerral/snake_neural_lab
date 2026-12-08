from __future__ import annotations

from collections import deque
import random
from typing import Any, Deque, Literal, Sequence, TypedDict
import numpy as np

from .config import (
    APPLE_REWARD,
    STARTUP_BOARD_SIZE,
    DIRECTIONS,
    DEATH_PENALTY,
    PPO_MAP_SIZE,
    PPO_MAP_CHANNELS,
    PPO_SIGNAL_LABELS,
    hunger_budget_for,
    ppo_feature_indices,
)
from .bfs_numba import (
    PPO_FEATURE_POOL_SIZE,
    _EMPTY_TAIL_TRACK,
    compute_signals_and_ego_numba,
    compute_single_ppo_pool_numba,
)

# Типы для причин завершения игры
GameEndReason = Literal[
    "new_game",
    "wall_collision",
    "body_collision",
    "apple",
    "victory",
    "restart_pending",
    "shutdown_pending",
]

PenaltyReason = Literal[
    "wall_collision",
    "body_collision",
    "looping",
]


class StepInfo(TypedDict):
    score: int
    steps: int
    reason: GameEndReason


class StepFullInfo(StepInfo):
    penalty_reasons: list[PenaltyReason]
    direction: int

# Глобальные кэши для оптимизации
_BOARD_NEIGHBOR_CACHE: dict[int, dict[tuple[int, int], tuple[tuple[int, int], ...]]] = {}
_FLAT_NEIGHBOR_CACHE: dict[int, tuple[tuple[int, ...], ...]] = {}


def board_neighbors(board_size: int) -> dict[tuple[int, int], tuple[tuple[int, int], ...]]:
    cached = _BOARD_NEIGHBOR_CACHE.get(board_size)
    if cached is not None:
        return cached
    neighbors: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for y in range(board_size):
        for x in range(board_size):
            cells: list[tuple[int, int]] = []
            for move_x, move_y in DIRECTIONS:
                next_x, next_y = x + move_x, y + move_y
                if 0 <= next_x < board_size and 0 <= next_y < board_size:
                    cells.append((next_x, next_y))
            neighbors[(x, y)] = tuple(cells)
    _BOARD_NEIGHBOR_CACHE[board_size] = neighbors
    return neighbors


def flat_board_neighbors(board_size: int) -> tuple[tuple[int, ...], ...]:
    cached = _FLAT_NEIGHBOR_CACHE.get(board_size)
    if cached is not None:
        return cached
    flat: list[tuple[int, ...]] = []
    for y in range(board_size):
        for x in range(board_size):
            cells: list[int] = []
            for move_x, move_y in DIRECTIONS:
                next_x, next_y = x + move_x, y + move_y
                if 0 <= next_x < board_size and 0 <= next_y < board_size:
                    cells.append(next_y * board_size + next_x)
            flat.append(tuple(cells))
    result = tuple(flat)
    _FLAT_NEIGHBOR_CACHE[board_size] = result
    return result


def relative_to_absolute(current_direction: int, action: int) -> int:
    if action == 0:
        return current_direction
    if action == 1:
        return (current_direction - 1) % 4
    return (current_direction + 1) % 4





class SnakeEnv:
    def __init__(
        self,
        board_size: int = STARTUP_BOARD_SIZE,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self.board_size = board_size
        self._rng = rng
        self._fast_sync_rev: int = 0
        self._snake: list[tuple[int, int]] = []
        self._tail_track: Deque[tuple[int, int]] = deque(maxlen=4)
        self._recent_heads: Deque[tuple[int, int]] = deque(maxlen=18)
        self._obs_cache_step: int = -1
        self._obs_cache_vec: np.ndarray | None = None
        self._area_ratio_cache_step: int = -1
        self._area_ratio_cache_vec: np.ndarray | None = None
        self._ppo_obs_cache_step: int = -1
        self._ppo_obs_cache_vec: np.ndarray | None = None
        self._ppo_pool_cache_step: int = -1
        self._ppo_pool_cache_vec: np.ndarray | None = None
        self._ego_map_cache_step: int = -1
        self._ego_map_cache_size: int = 0
        self._ego_map_cache_arr: np.ndarray | None = None
        self._all_empty_reachable_step: int = -1
        self._shortest_path_cache_step: int = -1
        self._shortest_path_cache_val: list[tuple[int, int]] | None = None
        self._ensure_bfs_buffers(board_size)
        self.reset()

    @property
    def snake(self) -> list[tuple[int, int]]:
        return self._snake

    @snake.setter
    def snake(self, value: list[tuple[int, int]]) -> None:
        self._snake = value
        self._fast_sync_rev += 1
        self._np_snake_dirty = True
        self._np_occ_dirty = True

    @property
    def tail_track(self) -> Deque[tuple[int, int]]:
        return self._tail_track

    @tail_track.setter
    def tail_track(self, value: Deque[tuple[int, int]]) -> None:
        self._tail_track = value
        self._fast_sync_rev += 1
        self._np_tt_dirty = True

    @property
    def recent_heads(self) -> Deque[tuple[int, int]]:
        return self._recent_heads

    @recent_heads.setter
    def recent_heads(self, value: Deque[tuple[int, int]]) -> None:
        self._recent_heads = value
        self._fast_sync_rev += 1
        self._np_rh_dirty = True

    def _ensure_bfs_buffers(self, board_size: int) -> None:
        total_cells = max(1, board_size * board_size)
        if not hasattr(self, "_bfs_visited") or len(self._bfs_visited) != total_cells:
            self._bfs_visited = [0] * total_cells
            self._bfs_blocked = [0] * total_cells
            self._bfs_parent = [-1] * total_cells
            self._bfs_stamp = 0
            self._block_stamp = 0
            self._flat_neighbors = flat_board_neighbors(board_size)
            self._ego_ttl_buf = np.zeros(total_cells, dtype=np.float32)
            self._ego_reach_buf = np.zeros(total_cells, dtype=np.float32)
            self._nb_blk = np.zeros(total_cells, dtype=np.int32)
            self._nb_visited = np.zeros(total_cells, dtype=np.int32)
            self._nb_queue = np.zeros(total_cells, dtype=np.int32)
            self._nb_parent = np.zeros(total_cells, dtype=np.int32)
            self._nb_sig = np.zeros(34, dtype=np.float32)
            self._nb_area = np.zeros(3, dtype=np.float32)
            self._nb_cand = np.zeros(19, dtype=np.float32)
            self._nb_pool = np.zeros(PPO_FEATURE_POOL_SIZE, dtype=np.float32)
            self._nb_ego = np.zeros((PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE), dtype=np.float32)
            self._nb_ego_win = PPO_MAP_SIZE
            self._np_snake_xy = np.zeros((total_cells, 2), dtype=np.int32)
            self._np_tt_xy = np.zeros((4, 2), dtype=np.int32)
            self._np_occ_grid = np.zeros(total_cells, dtype=np.int32)
            self._np_rh_counts = np.zeros(total_cells, dtype=np.int32)
            self._np_snake_tracked_len = -1
            self._np_tt_tracked_len = -1
            self._np_rh_tracked_len = -1
            self._np_snake_dirty = True
            self._np_occ_dirty = True
            self._np_tt_dirty = True
            self._np_rh_dirty = True
            self._fast_sync_rev += 1

    def _sync_fast_snake_bufs(self) -> None:
        self._ensure_bfs_buffers(self.board_size)
        sl = len(self._snake)
        if self._np_snake_dirty or self._np_snake_tracked_len != sl:
            if sl > 0:
                if sl <= self._np_snake_xy.shape[0]:
                    self._np_snake_xy[:sl] = self._snake
                else:
                    self._np_snake_xy = np.asarray(self._snake, dtype=np.int32)
            self._np_snake_tracked_len = sl
            self._np_snake_dirty = False
            self._np_occ_dirty = True
        if self._np_occ_dirty:
            self._np_occ_grid.fill(0)
            n = self.board_size
            occ = self._np_occ_grid
            for sx, sy in self._snake:
                if 0 <= sx < n and 0 <= sy < n:
                    occ[sy * n + sx] += 1
            self._np_occ_dirty = False

    def _sync_fast_tt_buf(self) -> None:
        tl = len(self._tail_track)
        if self._np_tt_dirty or self._np_tt_tracked_len != tl:
            if tl > 0:
                self._np_tt_xy[:tl] = self._tail_track
            self._np_tt_tracked_len = tl
            self._np_tt_dirty = False

    def _sync_fast_rh_counts(self) -> None:
        self._ensure_bfs_buffers(self.board_size)
        rl = len(self._recent_heads)
        if self._np_rh_dirty or self._np_rh_tracked_len != rl:
            self._np_rh_counts.fill(0)
            n = self.board_size
            rh_grid = self._np_rh_counts
            for rx, ry in self._recent_heads:
                if 0 <= rx < n and 0 <= ry < n:
                    rh_grid[ry * n + rx] += 1
            self._np_rh_tracked_len = rl
            self._np_rh_dirty = False

    def _fast_batch_views(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает готовые int32 срезы состояния для пакетного BFS без O(N^2) конвертации кортежей."""
        self._sync_fast_snake_bufs()
        self._sync_fast_tt_buf()
        self._sync_fast_rh_counts()
        sl = len(self._snake)
        tl = len(self._tail_track)
        cells = max(1, self.board_size * self.board_size)
        s_view = self._np_snake_xy[:sl] if sl > 0 else _EMPTY_TAIL_TRACK
        t_view = self._np_tt_xy[:tl] if tl > 0 else _EMPTY_TAIL_TRACK
        return s_view, t_view, self._np_rh_counts[:cells]

    def _compute_numba_fused(
        self,
        *,
        want_ego: bool,
        win: int = PPO_MAP_SIZE,
        want_ppo_pool: bool = False,
    ) -> None:
        n = self.board_size
        self._ensure_bfs_buffers(n)
        if want_ego and self._nb_ego_win != win:
            self._nb_ego = np.zeros((PPO_MAP_CHANNELS, win, win), dtype=np.float32)
            self._nb_ego_win = win
        snake_xy, tt_xy, _ = self._fast_batch_views()
        h_lim = max(1.0, float(hunger_budget_for(self.score, n)))
        if want_ppo_pool:
            pa = int(getattr(self, "last_relative_action", -1))
            all_reach = compute_single_ppo_pool_numba(
                n,
                snake_xy,
                int(self.direction),
                int(self.food[0]),
                int(self.food[1]),
                int(self.steps_without_food),
                h_lim,
                tt_xy,
                pa,
                int(win),
                bool(want_ego),
                self._nb_blk,
                self._nb_visited,
                self._nb_queue,
                self._nb_parent,
                self._ego_ttl_buf,
                self._ego_reach_buf,
                self._nb_sig,
                self._nb_area,
                self._nb_cand,
                self._nb_ego,
                self._nb_pool,
            )
            self._ppo_pool_cache_step = self.step_count
            self._ppo_pool_cache_vec = self._nb_pool.copy()
        else:
            all_reach = compute_signals_and_ego_numba(
                n,
                snake_xy,
                int(self.direction),
                int(self.food[0]),
                int(self.food[1]),
                int(self.steps_without_food),
                h_lim,
                tt_xy,
                int(win),
                bool(want_ego),
                self._nb_blk,
                self._nb_visited,
                self._nb_queue,
                self._nb_parent,
                self._ego_ttl_buf,
                self._ego_reach_buf,
                self._nb_sig,
                self._nb_area,
                self._nb_ego,
            )
        self._obs_cache_step = self.step_count
        self._obs_cache_vec = self._nb_sig.copy()
        self._area_ratio_cache_step = self.step_count
        self._area_ratio_cache_vec = self._nb_area.copy()
        self._all_empty_reachable_step = self.step_count if all_reach else -1
        if want_ego:
            if self._nb_ego.shape[0] >= 6:
                self._nb_ego[4].fill(0.0)
                self._nb_ego[5].fill(0.0)
                d = int(self.direction)
                if d == 0:
                    dfx, dfy, drx, dry = 0, -1, 1, 0
                elif d == 1:
                    dfx, dfy, drx, dry = 1, 0, 0, 1
                elif d == 2:
                    dfx, dfy, drx, dry = 0, 1, -1, 0
                else:
                    dfx, dfy, drx, dry = -1, 0, 0, -1
                radius = win // 2
                hx, hy = self.snake[0]
                tx, ty = self.snake[-1]
                tdx, tdy = tx - hx, ty - hy
                t_row = radius - (tdx * dfx + tdy * dfy)
                t_col = radius + (tdx * drx + tdy * dry)
                if 0 <= t_row < win and 0 <= t_col < win:
                    self._nb_ego[4, t_row, t_col] = 1.0
                for rx_abs, ry_abs in self.recent_heads:
                    rx, ry = rx_abs - hx, ry_abs - hy
                    h_row = radius - (rx * dfx + ry * dfy)
                    h_col = radius + (rx * drx + ry * dry)
                    if 0 <= h_row < win and 0 <= h_col < win:
                        self._nb_ego[5, h_row, h_col] = min(1.0, float(self._nb_ego[5, h_row, h_col]) + 0.25)
            self._ego_map_cache_step = self.step_count
            self._ego_map_cache_size = win
            self._ego_map_cache_arr = self._nb_ego.copy()

    def _clear_observation_cache(self) -> None:
        self._obs_cache_step = -1
        self._obs_cache_vec = None
        self._area_ratio_cache_step = -1
        self._area_ratio_cache_vec = None
        self._ppo_obs_cache_step = -1
        self._ppo_obs_cache_vec = None
        self._ppo_pool_cache_step = -1
        self._ppo_pool_cache_vec = None
        self._ego_map_cache_step = -1
        self._ego_map_cache_size = 0
        self._ego_map_cache_arr = None
        self._all_empty_reachable_step = -1
        self._shortest_path_cache_step = -1
        self._shortest_path_cache_val = None

    def _neighbors_for(self, cell: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        return board_neighbors(self.board_size).get(cell, ())

    def reset(self, *, return_obs: bool = True) -> np.ndarray:
        self._clear_observation_cache()
        self._ensure_bfs_buffers(self.board_size)
        # Безопасно сохраняем значение ДО сброса (0 при первом запуске, реальное число при смерти)
        self.last_steps_without_food = getattr(self, 'steps_without_food', 0)
        center = self.board_size // 2
        self.direction = 1
        self.last_relative_action = -1
        self.score = 0
        self.step_count = 0
        self.steps_without_food = 0
        self.max_steps_without_food = 0
        self.done = False
        self.last_reward = 0.0
        self.last_reason = "new_game"
        self.last_penalty_reasons = []
        self.eaten_food_trail = deque(maxlen=24)
        self._tail_track = deque(maxlen=4)
        self._snake = [(center, center), (center - 1, center), (center - 2, center)]
        self._recent_heads = deque([self._snake[0]], maxlen=18)
        self.recent_turns = deque(maxlen=8)
        n = self.board_size
        self._np_snake_xy[0, 0], self._np_snake_xy[0, 1] = center, center
        self._np_snake_xy[1, 0], self._np_snake_xy[1, 1] = center - 1, center
        self._np_snake_xy[2, 0], self._np_snake_xy[2, 1] = center - 2, center
        self._np_snake_tracked_len = 3
        self._np_snake_dirty = False
        self._np_tt_tracked_len = 0
        self._np_tt_dirty = False
        self._np_occ_grid.fill(0)
        for sx, sy in self._snake:
            if 0 <= sx < n and 0 <= sy < n:
                self._np_occ_grid[sy * n + sx] += 1
        self._np_occ_dirty = False
        self._np_rh_counts.fill(0)
        if 0 <= center < n:
            self._np_rh_counts[center * n + center] = 1
        self._np_rh_tracked_len = 1
        self._np_rh_dirty = False
        self._fast_sync_rev += 1
        self.food = self._spawn_food()
        if not return_obs:
            return np.empty(0, dtype=np.float32)
        return self.get_observation_grid()

    def _spawn_food(self) -> tuple[int, int]:
        n = self.board_size
        self._sync_fast_snake_bufs()
        occ = self._np_occ_grid
        free_cells = [
            (x, y)
            for y in range(n)
            for x in range(n)
            if occ[y * n + x] == 0
        ]
        chooser = self._rng if self._rng is not None else random
        return chooser.choice(free_cells) if free_cells else (0, 0)

    def _normalize_direction(self, direction: int | None) -> int:
        if direction is None:
            return self.direction
        opposite = (self.direction + 2) % 4
        if len(self._snake) > 1 and direction == opposite:
            return self.direction
        return direction

    def _would_hit_self(self, next_head: tuple[int, int], will_grow: bool) -> bool:
        nx, ny = next_head
        n = self.board_size
        if nx < 0 or nx >= n or ny < 0 or ny >= n:
            return False
        self._sync_fast_snake_bufs()
        sl = len(self._snake)
        if sl <= 0:
            return False
        cnt = int(self._np_occ_grid[ny * n + nx])
        if will_grow:
            return cnt > 0
        if next_head == self._snake[-1]:
            return cnt > 1
        return cnt > 0

    def _next_head_for_direction(self, direction: int) -> tuple[int, int]:
        head_x, head_y = self.snake[0]
        move_x, move_y = DIRECTIONS[direction]
        return head_x + move_x, head_y + move_y

    def _danger_for_relative_action(self, relative_action: int) -> float:
        absolute_direction = relative_to_absolute(self.direction, relative_action)
        next_head = self._next_head_for_direction(absolute_direction)
        will_eat = next_head == self.food
        hits_wall = not (
            0 <= next_head[0] < self.board_size and 0 <= next_head[1] < self.board_size
        )
        hits_body = self._would_hit_self(next_head, will_eat)
        return 1.0 if hits_wall or hits_body else 0.0

    def relative_move_risks(self) -> dict[str, dict[str, float]]:
        signals = self.get_extra_signals()
        areas = self.get_ppo_area_ratios()
        board_cells = self.board_size * self.board_size
        snake_len = len(self.snake)
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        def _space_tight_fast(rel_act: int) -> float:
            if float(signals[8 + rel_act]) >= 0.5:
                return 1.0
            abs_dir = relative_to_absolute(self.direction, rel_act)
            mx, my = DIRECTIONS[abs_dir]
            will_eat = (head_x + mx == food_x) and (head_y + my == food_y)
            new_len = snake_len + (1 if will_eat else 0)
            free_cells = board_cells - new_len
            threshold = min(max(6, new_len - 6), free_cells)
            if threshold <= 0:
                return 0.0
            ar = float(areas[rel_act])
            if ar >= 0.999999:
                return 0.0
            space_size = int(round(ar * max(1, free_cells)))
            return 1.0 if space_size < threshold else 0.0

        return {
            "forward": {
                "danger": float(signals[8]),
                "tail_blocked": float(signals[15]),
                "space_tight": _space_tight_fast(0),
                "area_ratio": float(areas[0]),
            },
            "left": {
                "danger": float(signals[9]),
                "tail_blocked": float(signals[16]),
                "space_tight": _space_tight_fast(1),
                "area_ratio": float(areas[1]),
            },
            "right": {
                "danger": float(signals[10]),
                "tail_blocked": float(signals[17]),
                "space_tight": _space_tight_fast(2),
                "area_ratio": float(areas[2]),
            },
        }



    def step(
        self, direction: int, *, return_obs: bool = True
    ) -> tuple[np.ndarray, float, bool, StepFullInfo]:
        """
        Выполняет один шаг игры. Возвращает базовую награду среды (яблоко, шаг, смерть).
        
        АРХИТЕКТУРНЫЙ СТАНДАРТ ФОРМИРОВАНИЯ НАГРАД (REWARD SHAPING):
        Физика игровой среды (SnakeEnv) должна оставаться «чистой» и независимой от специфики 
        обучения ИИ. Все дополнительные штрафы и бонусы для агентов (DQN, PPO)
        формируются по следующему единому принципу:
        
        1. Определение константы:
           Любой новый штраф или награда (например, TAIL_LOSS_PENALTY = 0.50) ДОЛЖНЫ быть объявлены 
           как централизованная константа в `snake_lab/config.py` рядом с остальными наградами.
           
        2. Регистрация в UI:
           Добавьте описание и значение в PENALTY_CATALOG или REWARD_CATALOG в `snake_lab/config.py`, 
           используя созданную константу, чтобы интерфейс (Лог лидера, правила) отображал её автоматически.
           
        3. Импорт и Применение в Агентах:
           Импортируйте константу из `snake_lab/config.py` в модули агентов/раннеров (например,
           в `snake_lab/backend.py` для DQN или в `snake_lab/ppo.py` для PPO).
           
        4. Расчет рисков:
           Оцените состояние ДО вызова step() с помощью аналитических методов среды:
             - self.relative_move_risks() — возвращает опасности каждого относительного действия.
             - self._is_tail_blocked_after_relative_action(action) — проверяет доступность хвоста.
             - self._is_space_tight_after_relative_action(action) — проверяет тесноту пространства.
           И примените импортированный штраф (например, `reward -= NEW_PENALTY`) к результирующей 
           награде, чтобы она зафиксировалась в логах лидера и использовалась для обучения.
        """
        if self.done:
            return (
                self.get_observation_grid(),
                self.last_reward,
                True,
                {"score": self.score, "steps": self.step_count, "reason": self.last_reason},  # type: ignore[typeddict-item]
            )

        chosen_direction = self._normalize_direction(direction)
        previous_direction = self.direction
        if chosen_direction == previous_direction:
            self.last_relative_action = 0
        elif chosen_direction == (previous_direction - 1) % 4:
            self.last_relative_action = 1
        elif chosen_direction == (previous_direction + 1) % 4:
            self.last_relative_action = 2
        else:
            self.last_relative_action = -1
        self.direction = chosen_direction

        head, move = self.snake[0], DIRECTIONS[chosen_direction]
        next_head = (head[0] + move[0], head[1] + move[1])
        will_eat = next_head == self.food

        # В начале step(), до self.step_count += 1:
        self._clear_observation_cache()

        reward = 0.0
        reason = "step"
        penalty_reasons = []

        self.step_count += 1
        self.steps_without_food += 1
        self.max_steps_without_food = max(self.max_steps_without_food, self.steps_without_food)

        hits_wall = not (
            0 <= next_head[0] < self.board_size and 0 <= next_head[1] < self.board_size
        )
        hunger_limit = hunger_budget_for(self.score, self.board_size)
        if self.steps_without_food > hunger_limit:
            self.done = True
            reward = -DEATH_PENALTY
            reason = "starvation"
            penalty_reasons.append("looping")
        elif hits_wall or self._would_hit_self(next_head, will_eat):
            self.done = True
            reward = -DEATH_PENALTY
            reason = "wall_collision" if hits_wall else "body_collision"
            penalty_reasons.append(reason)
        else:
            self._sync_fast_snake_bufs()
            self._sync_fast_tt_buf()
            self._sync_fast_rh_counts()
            n = self.board_size
            nx, ny = next_head
            head_flat = ny * n + nx
            self._snake.insert(0, next_head)
            sl = len(self._snake)
            if sl > 1:
                self._np_snake_xy[1:sl] = self._np_snake_xy[: sl - 1]
            self._np_snake_xy[0, 0] = nx
            self._np_snake_xy[0, 1] = ny
            self._np_occ_grid[head_flat] += 1
            self._np_snake_tracked_len = sl

            if will_eat:
                self.score += 1
                self.steps_without_food = 0
                reward = APPLE_REWARD
                reason = "apple"
                self.eaten_food_trail.append(self.food)
                self.recent_turns.clear()
                self._recent_heads.clear()
                self._np_rh_counts.fill(0)
                self._np_rh_tracked_len = 0

                # Dynamic recent_heads history size based on snake length (multiplier 2.5 to fit loops twice)
                new_maxlen = max(18, int(sl * 2.5))
                if self._recent_heads.maxlen != new_maxlen:
                    self._recent_heads = deque(maxlen=new_maxlen)

                if sl >= n * n:
                    self.done = True
                    reward = reward + 10.0
                    reason = "victory"
                else:
                    self.food = self._spawn_food()
            else:
                tail = self._snake.pop()
                tx, ty = tail
                self._np_occ_grid[ty * n + tx] -= 1
                self._np_snake_tracked_len = len(self._snake)
                tl_before = len(self._tail_track)
                self._tail_track.append(tail)
                if tl_before < 4:
                    self._np_tt_xy[tl_before, 0] = tx
                    self._np_tt_xy[tl_before, 1] = ty
                    self._np_tt_tracked_len = tl_before + 1
                else:
                    self._np_tt_xy[:3] = self._np_tt_xy[1:4]
                    self._np_tt_xy[3, 0] = tx
                    self._np_tt_xy[3, 1] = ty
                    self._np_tt_tracked_len = 4
                if tail in self.eaten_food_trail:
                    self.eaten_food_trail.remove(tail)

                # Штрафы за петли (O(1) по _np_rh_counts до добавления новой головы)
                loop_penalty = 0.0
                revisit_count = int(self._np_rh_counts[head_flat])
                if revisit_count >= 1:
                    loop_penalty += 0.03 * revisit_count

                turn_delta = (chosen_direction - previous_direction) % 4
                self.recent_turns.append(
                    1 if turn_delta == 1 else (-1 if turn_delta == 3 else 0)
                )

                if loop_penalty > 0:
                    reward -= min(0.35, loop_penalty)
                    penalty_reasons.append("looping")

                # Счётчик голода учитывается выше для завершения эпизода по starvation.
            rh_maxlen = self._recent_heads.maxlen
            if rh_maxlen is not None and len(self._recent_heads) >= rh_maxlen and rh_maxlen > 0:
                ox, oy = self._recent_heads[0]
                self._np_rh_counts[oy * n + ox] -= 1
            self._recent_heads.append(next_head)
            self._np_rh_counts[head_flat] += 1
            self._np_rh_tracked_len = len(self._recent_heads)

        self.last_reward = reward
        self.last_reason = reason
        self.last_penalty_reasons = penalty_reasons

        observation = self.get_observation_grid() if return_obs else np.empty(0, dtype=np.float32)
        return (
            observation,
            reward,
            self.done,
            {
                "score": self.score,
                "steps": self.step_count,
                "reason": reason,  # type: ignore[typeddict-item]
                "penalty_reasons": list(penalty_reasons),
                "direction": chosen_direction,
            },
        )

    def _next_bfs_stamp(self) -> int:
        self._bfs_stamp += 1
        if self._bfs_stamp > 1_000_000_000:
            self._bfs_visited = [0] * len(self._bfs_visited)
            self._bfs_stamp = 1
        return self._bfs_stamp

    def _next_block_stamp(self) -> int:
        self._block_stamp += 1
        if self._block_stamp > 1_000_000_000:
            self._bfs_blocked = [0] * len(self._bfs_blocked)
            self._block_stamp = 1
        return self._block_stamp

    def _fast_has_path(self, start_idx: int, target_idx: int, b_stamp: int) -> bool:
        blocked = self._bfs_blocked
        if blocked[start_idx] == b_stamp or blocked[target_idx] == b_stamp:
            return False
        if start_idx == target_idx:
            return True
        stamp = self._next_bfs_stamp()
        visited = self._bfs_visited
        neighbors = self._flat_neighbors
        visited[start_idx] = stamp
        queue = [start_idx]
        qi = 0
        while qi < len(queue):
            curr = queue[qi]
            qi += 1
            for next_idx in neighbors[curr]:
                if next_idx == target_idx:
                    return True
                if visited[next_idx] != stamp and blocked[next_idx] != b_stamp:
                    visited[next_idx] = stamp
                    queue.append(next_idx)
        return False

    def _fast_reachable_space(self, start_idx: int, b_stamp: int, limit: int | None = None) -> int:
        blocked = self._bfs_blocked
        if blocked[start_idx] == b_stamp:
            return 0
        if limit is not None and limit <= 1:
            return 1
        stamp = self._next_bfs_stamp()
        visited = self._bfs_visited
        neighbors = self._flat_neighbors
        visited[start_idx] = stamp
        queue = [start_idx]
        qi = 0
        while qi < len(queue):
            curr = queue[qi]
            qi += 1
            for next_idx in neighbors[curr]:
                if visited[next_idx] != stamp and blocked[next_idx] != b_stamp:
                    visited[next_idx] = stamp
                    queue.append(next_idx)
                    if limit is not None and len(queue) >= limit:
                        return len(queue)
        return len(queue)

    def _fast_empty_components(self, b_stamp: int) -> int:
        blocked = self._bfs_blocked
        visited = self._bfs_visited
        neighbors = self._flat_neighbors
        stamp = self._next_bfs_stamp()
        total = len(blocked)
        comps = 0
        for start in range(total):
            if blocked[start] != b_stamp and visited[start] != stamp:
                comps += 1
                visited[start] = stamp
                queue = [start]
                qi = 0
                while qi < len(queue):
                    curr = queue[qi]
                    qi += 1
                    for nxt in neighbors[curr]:
                        if blocked[nxt] != b_stamp and visited[nxt] != stamp:
                            visited[nxt] = stamp
                            queue.append(nxt)
        return comps

    def _has_path(self, start: tuple[int, int], target: tuple[int, int], blocked: set[tuple[int, int]]) -> bool:
        if start in blocked or target in blocked:
            return False
        if start == target:
            return True
        self._ensure_bfs_buffers(self.board_size)
        n = self.board_size
        b_stamp = self._next_block_stamp()
        blk = self._bfs_blocked
        for bx, by in blocked:
            if 0 <= bx < n and 0 <= by < n:
                blk[by * n + bx] = b_stamp
        return self._fast_has_path(start[1] * n + start[0], target[1] * n + target[0], b_stamp)

    def _reachable_space_size(self, start: tuple[int, int], blocked: set[tuple[int, int]], limit: int | None = None) -> int:
        if start in blocked:
            return 0
        self._ensure_bfs_buffers(self.board_size)
        n = self.board_size
        b_stamp = self._next_block_stamp()
        blk = self._bfs_blocked
        for bx, by in blocked:
            if 0 <= bx < n and 0 <= by < n:
                blk[by * n + bx] = b_stamp
        return self._fast_reachable_space(start[1] * n + start[0], b_stamp, limit=limit)

    def _is_tail_blocked_after_relative_action(self, relative_action: int) -> float:
        absolute_direction = relative_to_absolute(self.direction, relative_action)
        next_head = self._next_head_for_direction(absolute_direction)
        will_eat = next_head == self.food
        hits_wall = not (0 <= next_head[0] < self.board_size and 0 <= next_head[1] < self.board_size)
        if hits_wall or self._would_hit_self(next_head, will_eat):
            return 1.0
        if will_eat and (len(self.snake) + 1) >= (self.board_size * self.board_size):
            return 0.0

        # Симулируем тело после хода: при обычном ходе хвост освобождается,
        # при яблоке остаётся на месте и продолжает блокировать клетку.
        if will_eat:
            simulated_snake = [next_head] + self.snake
        else:
            simulated_snake = [next_head] + self.snake[:-1]

        tail_target = simulated_snake[-1]
        blocked = set(simulated_snake[1:])
        blocked.discard(tail_target)
        has_path = self._has_path(next_head, tail_target, blocked)
        return 0.0 if has_path else 1.0

    def _is_space_tight_after_relative_action(self, relative_action: int) -> float:
        """Возвращает 1.0 если доступное пространство после хода меньше динамического порога (с ограничением снизу)."""
        absolute_direction = relative_to_absolute(self.direction, relative_action)
        next_head = self._next_head_for_direction(absolute_direction)
        will_eat = next_head == self.food
        hits_wall = not (0 <= next_head[0] < self.board_size and 0 <= next_head[1] < self.board_size)
        if hits_wall or self._would_hit_self(next_head, will_eat):
            return 1.0
        if will_eat and (len(self.snake) + 1) >= (self.board_size * self.board_size):
            return 0.0
            
        if will_eat:
            simulated_snake = [next_head] + self.snake
        else:
            simulated_snake = [next_head] + self.snake[:-1]
            
        blocked = set(simulated_snake[1:])
        
        free_cells = (self.board_size * self.board_size) - len(simulated_snake)
        # Динамический порог с вычитанием 6 клеток и ограничением снизу в 6 клеток
        thresh = max(6, len(simulated_snake) - 6)
        threshold = min(thresh, free_cells)
        
        space_size = self._reachable_space_size(next_head, blocked, limit=threshold)
        return 1.0 if space_size < threshold else 0.0

    def _is_currently_partitioned(self) -> bool:
        """Возвращает True, если еда недоступна из головы в текущем состоянии."""
        head = self.snake[0]
        blocked = set(self.snake[1:])  # тело без головы
        return not self._has_path(head, self.food, blocked)

    def _is_food_reachable(self) -> float:
        """Возвращает 1.0, если путь от головы до еды существует, иначе 0.0."""
        head = self.snake[0]
        food = self.food
        if head == food:
            return 1.0
        self._ensure_bfs_buffers(self.board_size)
        n = self.board_size
        b_stamp = self._next_block_stamp()
        blk = self._bfs_blocked
        for bx, by in self.snake[1:]:
            blk[by * n + bx] = b_stamp
        return 1.0 if self._fast_has_path(head[1] * n + head[0], food[1] * n + food[0], b_stamp) else 0.0

    def _is_space_partitioned_after_relative_action(self, relative_action: int) -> float:
        """Возвращает 1.0 если после хода еда становится недоступна из головы."""
        absolute_direction = relative_to_absolute(self.direction, relative_action)
        next_head = self._next_head_for_direction(absolute_direction)
        will_eat = next_head == self.food
        if will_eat:
            return 0.0
        hits_wall = not (0 <= next_head[0] < self.board_size and 0 <= next_head[1] < self.board_size)
        if hits_wall or self._would_hit_self(next_head, will_eat):
            return 1.0
        if will_eat and (len(self.snake) + 1) >= (self.board_size * self.board_size):
            return 0.0
        simulated_snake = [next_head] + self.snake[:-1]
        blocked = set(simulated_snake[1:])  # тело без головы
        if not self._has_path(next_head, self.food, blocked):
            return 1.0
        return 0.0

    def _shortest_path_to_tail(self) -> list[tuple[int, int]] | None:
        if self.step_count == self._shortest_path_cache_step:
            return self._shortest_path_cache_val

        head = self.snake[0]
        tail = self.snake[-1]
        if head == tail:
            self._shortest_path_cache_step = self.step_count
            self._shortest_path_cache_val = []
            return []

        self._ensure_bfs_buffers(self.board_size)
        n = self.board_size
        b_stamp = self._next_block_stamp()
        blk = self._bfs_blocked
        for bx, by in self.snake[1:-1]:
            blk[by * n + bx] = b_stamp

        head_idx = head[1] * n + head[0]
        tail_idx = tail[1] * n + tail[0]
        stamp = self._next_bfs_stamp()
        visited = self._bfs_visited
        parent = self._bfs_parent
        neighbors = self._flat_neighbors
        visited[head_idx] = stamp
        parent[head_idx] = -1
        queue = [head_idx]
        qi = 0
        found = False
        while qi < len(queue):
            curr = queue[qi]
            qi += 1
            for next_idx in neighbors[curr]:
                if visited[next_idx] != stamp and blk[next_idx] != b_stamp:
                    visited[next_idx] = stamp
                    parent[next_idx] = curr
                    if next_idx == tail_idx:
                        found = True
                        break
                    queue.append(next_idx)
            if found:
                break

        path_found: list[tuple[int, int]] | None = None
        if found:
            rev_path: list[tuple[int, int]] = []
            cur = tail_idx
            while cur != head_idx and cur != -1:
                rev_path.append((cur % n, cur // n))
                cur = parent[cur]
            rev_path.reverse()
            path_found = rev_path

        self._shortest_path_cache_step = self.step_count
        self._shortest_path_cache_val = path_found
        return path_found

    def _is_tail_close_after_relative_action(self, relative_action: int) -> float:
        absolute_direction = relative_to_absolute(self.direction, relative_action)
        next_head = self._next_head_for_direction(absolute_direction)
        
        # Наказываем, если следующая клетка головы — это текущий хвост ИЛИ лежит на недавних следах хвоста
        if next_head != self.snake[-1] and next_head not in self.tail_track:
            return 0.0
            
        path = self._shortest_path_to_tail()
        if not path or len(path) >= 3:
            return 0.0
            
        head = self.snake[0]
        p_1 = path[0]
        dx = p_1[0] - head[0]
        dy = p_1[1] - head[1]
        path_direction = DIRECTIONS.index((dx, dy))
        
        if absolute_direction == path_direction:
            # Не штрафуем, если нет безопасных альтернатив (вынужденный ход для выживания)
            alternatives = [a for a in (0, 1, 2) if a != relative_action]
            has_safe_alternative = False
            for alt_act in alternatives:
                if self._danger_for_relative_action(alt_act) < 0.5:
                    has_safe_alternative = True
                    break
            if not has_safe_alternative:
                return 0.0
            return 1.0
        return 0.0



    def get_extra_signals(self, target_size: int = STARTUP_BOARD_SIZE) -> np.ndarray:
        """Возвращает 34 базовых сигнала (единый Numba-движок BFS с кэшем на шаг)."""
        if self.step_count == self._obs_cache_step and self._obs_cache_vec is not None:
            return self._obs_cache_vec
        self._compute_numba_fused(want_ego=False)
        assert self._obs_cache_vec is not None
        return self._obs_cache_vec

    def get_egocentric_map(self, window_size: int = PPO_MAP_SIZE) -> np.ndarray:
        """
        Возвращает эгоцентричную карту (6, W, W) вокруг головы, повёрнутую по курсу:
          0: wall (стена / граница поля)
          1: body_ttl (1.0 у головы -> ~0 у хвоста; сколько ходов клетка ещё занята)
          2: food (1.0 в клетке яблока, если оно в окне)
          3: reachable (1.0 для достижимых из головы свободных клеток / кончика хвоста)
          4: tail_tip (1.0 в клетке кончика хвоста, если он в окне)
          5: revisit_heat (накопленный след недавних посещений головы, +0.25 до 1.0)
        Верх окна (row=0) — впереди змеи, лево — слева, право — справа.
        """
        win = max(3, int(window_size))
        if (
            self.step_count == self._ego_map_cache_step
            and self._ego_map_cache_size == win
            and self._ego_map_cache_arr is not None
        ):
            return self._ego_map_cache_arr
        self._compute_numba_fused(want_ego=True, win=win)
        assert self._ego_map_cache_arr is not None
        return self._ego_map_cache_arr

    def get_ppo_area_ratios(self) -> np.ndarray:
        """Возвращает 3 признака свободной достижимой площади после каждого относительного хода."""
        if self.step_count == self._area_ratio_cache_step and self._area_ratio_cache_vec is not None:
            return self._area_ratio_cache_vec
        self.get_extra_signals()
        assert self._area_ratio_cache_vec is not None
        return self._area_ratio_cache_vec

    def get_ppo_feature_pool(self) -> np.ndarray:
        """Возвращает полный кэшируемый на шаге пул всех зарегистрированных PPO-признаков."""
        if self.step_count == self._ppo_pool_cache_step and self._ppo_pool_cache_vec is not None:
            return self._ppo_pool_cache_vec
        self._compute_numba_fused(want_ego=True, win=PPO_MAP_SIZE, want_ppo_pool=True)
        assert self._ppo_pool_cache_vec is not None
        return self._ppo_pool_cache_vec

    def get_ppo_signals(
        self,
        target_size: int = STARTUP_BOARD_SIZE,
        *,
        signal_labels: Sequence[str] | None = None,
        feature_ids: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Возвращает вектор PPO-сигналов по активной или кастомной A/B-схеме."""
        if signal_labels is None and feature_ids is None:
            if self.step_count == self._ppo_obs_cache_step and self._ppo_obs_cache_vec is not None:
                return self._ppo_obs_cache_vec
            pool = self.get_ppo_feature_pool()
            ids = np.asarray(ppo_feature_indices(PPO_SIGNAL_LABELS), dtype=np.int32)
            vec = pool[ids].astype(np.float32, copy=True)
            self._ppo_obs_cache_step = self.step_count
            self._ppo_obs_cache_vec = vec
            return vec

        pool = self.get_ppo_feature_pool()
        ids_arr = (
            np.asarray(feature_ids, dtype=np.int32)
            if feature_ids is not None
            else np.asarray(ppo_feature_indices(tuple(signal_labels or PPO_SIGNAL_LABELS)), dtype=np.int32)
        )
        return pool[ids_arr].astype(np.float32, copy=True)

    def get_observation_grid(self, target_size: int = STARTUP_BOARD_SIZE) -> np.ndarray:
        # Возвращаем вектор сигналов (общая база признаков для DQN).
        return self.get_extra_signals(target_size)

    def export_fast_snapshot(self) -> dict[str, object]:
        """Лёгкий снимок состояния в памяти для Failure-Replay без лишней конвертации кортежей в списки."""
        return {
            "board_size": self.board_size,
            "direction": self.direction,
            "last_relative_action": int(getattr(self, "last_relative_action", -1)),
            "score": self.score,
            "step_count": self.step_count,
            "steps_without_food": self.steps_without_food,
            "last_steps_without_food": getattr(self, "last_steps_without_food", 0),
            "max_steps_without_food": self.max_steps_without_food,
            "done": self.done,
            "last_reward": self.last_reward,
            "last_reason": self.last_reason,
            "last_penalty_reasons": list(self.last_penalty_reasons),
            "eaten_food_trail": list(self.eaten_food_trail),
            "tail_track": list(self.tail_track),
            "snake": list(self.snake),
            "food": self.food,
            "recent_heads": list(self.recent_heads),
            "recent_turns": list(self.recent_turns),
        }

    def export_state(self) -> dict[str, object]:
        return {
            "board_size": self.board_size,
            "direction": self.direction,
            "last_relative_action": int(getattr(self, "last_relative_action", -1)),
            "score": self.score,
            "step_count": self.step_count,
            "steps_without_food": self.steps_without_food,
            "last_steps_without_food": getattr(self, 'last_steps_without_food', 0),  # <-- ДОБАВИТЬ ЭТУ СТРОКУ
            "max_steps_without_food": self.max_steps_without_food,
            "done": self.done,
            "last_reward": self.last_reward,
            "last_reason": self.last_reason,
            "last_penalty_reasons": list(self.last_penalty_reasons),
            "eaten_food_trail": [[x, y] for x, y in self.eaten_food_trail],
            "tail_track": [[x, y] for x, y in self.tail_track],
            "snake": [[x, y] for x, y in self.snake],
            "food": [self.food[0], self.food[1]],
            "recent_heads": [[x, y] for x, y in self.recent_heads],
            "recent_turns": list(self.recent_turns),
        }

    def load_state(self, payload: dict[str, object], target_size: int = STARTUP_BOARD_SIZE) -> np.ndarray:
        try:
            self.board_size = int(payload.get("board_size", STARTUP_BOARD_SIZE))
            self._ensure_bfs_buffers(self.board_size)
            self.snake = [(int(p[0]), int(p[1])) for p in payload.get("snake", [])]
            self.food = (int(payload["food"][0]), int(payload["food"][1]))
            self.direction = int(payload.get("direction", 1))
            self.last_relative_action = int(payload.get("last_relative_action", -1))
            self.score = int(payload.get("score", 0))
            self.step_count = int(payload.get("step_count", 0))
            self.steps_without_food = int(payload.get("steps_without_food", 0))
            self.last_steps_without_food = int(payload.get("last_steps_without_food", 0))
            self.max_steps_without_food = int(payload.get("max_steps_without_food", 0))
            self.done = bool(payload.get("done", False))
            self.last_reward = float(payload.get("last_reward", 0.0))
            self.last_reason = str(payload.get("last_reason", "new_game"))
            raw_penalties = payload.get("last_penalty_reasons", [])
            self.last_penalty_reasons = [str(x) for x in raw_penalties] if isinstance(raw_penalties, list) else []

            eft = payload.get("eaten_food_trail", [])
            self.eaten_food_trail = deque([(int(p[0]), int(p[1])) for p in eft], maxlen=24)
            tt = payload.get("tail_track", [])
            self.tail_track = deque([(int(p[0]), int(p[1])) for p in tt], maxlen=4)
            rh = payload.get("recent_heads", [])
            self.recent_heads = deque([(int(p[0]), int(p[1])) for p in rh], maxlen=max(18, int(len(self._snake) * 2.5)))
            rt = payload.get("recent_turns", [])
            self.recent_turns = deque([int(t) for t in rt], maxlen=8)
            self._sync_fast_snake_bufs()
            self._sync_fast_tt_buf()
            self._sync_fast_rh_counts()

            self._clear_observation_cache()
            return self.get_observation_grid(target_size)
        except Exception:
            return self.reset()
