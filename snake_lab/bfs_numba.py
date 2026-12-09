from __future__ import annotations

import math
import warnings
import numpy as np

try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*A NumPy version.*SciPy.*", category=UserWarning)
        from numba import get_num_threads as _numba_get_threads, njit, prange
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - fallback when numba is unavailable
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def _decorator(fn):
            return fn
        return _decorator

    def prange(*args):  # type: ignore[no-redef]
        return range(*args)

    def _numba_get_threads() -> int:
        return 1


def numba_get_num_threads() -> int:
    """Возвращает текущее число потоков Numba (или 1 без Numba)."""
    if not NUMBA_AVAILABLE:
        return 1
    try:
        return max(1, int(_numba_get_threads()))
    except Exception:
        return 1


@njit(cache=True, nogil=True)
def _tail_parity_imbal_numba(
    ev_t: int,
    cs_t: int,
    nx: int,
    ny: int,
    has_tail_path: bool,
    free_cells_ratio: int,
) -> float:
    """Доля клеток с недостижимым перекосом шахматной чётности в хвост-компоненте."""
    if not has_tail_path:
        return 1.0
    if free_cells_ratio < 1 or cs_t <= 0:
        return 0.0
    od_t = cs_t - ev_t
    if ((nx + ny) & 1) == 0:
        cnt_same = ev_t
        cnt_opp = od_t
    else:
        cnt_same = od_t
        cnt_opp = ev_t
    if cnt_same > cnt_opp:
        stranded = cnt_same - cnt_opp
    elif cnt_opp > cnt_same + 1:
        stranded = cnt_opp - cnt_same - 1
    else:
        stranded = 0
    val = float(stranded) / float(free_cells_ratio)
    return 1.0 if val > 1.0 else val


@njit(cache=True, nogil=True)
def _compute_signals_and_ego_core_numba(
    n: int,
    snake_xy: np.ndarray,
    direction: int,
    food_x: int,
    food_y: int,
    steps_without_food: int,
    hunger_limit: float,
    tail_track_xy: np.ndarray,
    win: int,
    want_ego: bool,
    want_cand: bool,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
    parent: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    out_sig: np.ndarray,
    out_area: np.ndarray,
    out_cand: np.ndarray,
    out_ego: np.ndarray,
) -> bool:
    """Единое компилируемое ядро BFS: 34 базовых сигнала, 3 area_ratio, 19 PPO-кандидатов и (опц.) эго-карта."""
    board_cells = n * n
    snake_len = snake_xy.shape[0]
    head_x = int(snake_xy[0, 0])
    head_y = int(snake_xy[0, 1])
    tail_x = int(snake_xy[snake_len - 1, 0])
    tail_y = int(snake_xy[snake_len - 1, 1])

    # Направление еды и хвоста в относительной системе координат
    dx = food_x - head_x
    dy = food_y - head_y
    tx = tail_x - head_x
    ty = tail_y - head_y
    if direction == 0:
        fwd = -dy
        rgt = dx
        t_fwd = -ty
        t_rgt = tx
    elif direction == 1:
        fwd = dx
        rgt = dy
        t_fwd = tx
        t_rgt = ty
    elif direction == 2:
        fwd = dy
        rgt = -dx
        t_fwd = ty
        t_rgt = -tx
    else:
        fwd = -dx
        rgt = -dy
        t_fwd = -tx
        t_rgt = -ty

    f_fwd_proj = 0.0
    f_rgt_proj = 0.0
    t_fwd_proj = 0.0
    t_rgt_proj = 0.0
    if want_cand:
        f_hypot = math.sqrt(float(fwd * fwd + rgt * rgt))
        if f_hypot > 0.0:
            f_fwd_proj = float(fwd) / f_hypot
            f_rgt_proj = float(rgt) / f_hypot
        t_hypot = math.sqrt(float(t_fwd * t_fwd + t_rgt * t_rgt))
        if t_hypot > 0.0:
            t_fwd_proj = float(t_fwd) / t_hypot
            t_rgt_proj = float(t_rgt) / t_hypot

    for i in range(board_cells):
        blk[i] = 0
        visited[i] = 0

    total_board_even = (board_cells + 1) // 2
    occupied_no_tail = 0
    occupied_no_tail_even = 0
    for i in range(snake_len - 1):
        sx = int(snake_xy[i, 0])
        sy = int(snake_xy[i, 1])
        fidx = sy * n + sx
        if blk[fidx] == 0:
            blk[fidx] = 1
            occupied_no_tail += 1
            if ((sx + sy) & 1) == 0:
                occupied_no_tail_even += 1

    head_idx = head_y * n + head_x
    food_idx = food_y * n + food_x
    tail_idx = tail_y * n + tail_x
    empty_no_tail = board_cells - occupied_no_tail

    # 1. Объединённый BFS от головы: food_reachable и current_comps
    saved_tail_cur = blk[tail_idx]
    tail_was_free = saved_tail_cur == 0
    blk[tail_idx] = 1
    total_empty_cur = empty_no_tail - (1 if tail_was_free else 0)

    v_stamp = 1
    current_comps = 0
    visited_empty_cur = 0
    visited_from_head = 0

    if snake_len == 1:
        food_reachable = 1.0
        for start in range(board_cells):
            if blk[start] == 0 and visited[start] != v_stamp:
                current_comps += 1
                visited[start] = v_stamp
                q_head = 0
                q_tail = 1
                queue[0] = start
                while q_head < q_tail:
                    curr = queue[q_head]
                    q_head += 1
                    cx = curr % n
                    cy = curr // n
                    if cy > 0:
                        nxt = curr - n
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cx + 1 < n:
                        nxt = curr + 1
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cy + 1 < n:
                        nxt = curr + n
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cx > 0:
                        nxt = curr - 1
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                visited_empty_cur += q_tail
                if visited_empty_cur >= total_empty_cur:
                    break
    else:
        # 4 соседа головы в порядке DIRECTIONS: UP, RIGHT, DOWN, LEFT
        for d_i in range(4):
            if d_i == 0:
                if head_y <= 0:
                    continue
                nb = head_idx - n
            elif d_i == 1:
                if head_x + 1 >= n:
                    continue
                nb = head_idx + 1
            elif d_i == 2:
                if head_y + 1 >= n:
                    continue
                nb = head_idx + n
            else:
                if head_x <= 0:
                    continue
                nb = head_idx - 1

            if blk[nb] == 0 and visited[nb] != v_stamp:
                current_comps += 1
                visited[nb] = v_stamp
                q_head = 0
                q_tail = 1
                queue[0] = nb
                while q_head < q_tail:
                    curr = queue[q_head]
                    q_head += 1
                    cx = curr % n
                    cy = curr // n
                    if cy > 0:
                        nxt = curr - n
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cx + 1 < n:
                        nxt = curr + 1
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cy + 1 < n:
                        nxt = curr + n
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                    if cx > 0:
                        nxt = curr - 1
                        if blk[nxt] == 0 and visited[nxt] != v_stamp:
                            visited[nxt] = v_stamp
                            queue[q_tail] = nxt
                            q_tail += 1
                visited_empty_cur += q_tail

        if head_idx == food_idx:
            food_reachable = 1.0
        elif head_x == tail_x and head_y == tail_y:
            food_reachable = 0.0
        else:
            food_reachable = 1.0 if visited[food_idx] == v_stamp else 0.0

        visited_from_head = visited_empty_cur
        if visited_empty_cur < total_empty_cur:
            for start in range(board_cells):
                if blk[start] == 0 and visited[start] != v_stamp:
                    current_comps += 1
                    visited[start] = v_stamp
                    q_head = 0
                    q_tail = 1
                    queue[0] = start
                    while q_head < q_tail:
                        curr = queue[q_head]
                        q_head += 1
                        cx = curr % n
                        cy = curr // n
                        if cy > 0:
                            nxt = curr - n
                            if blk[nxt] == 0 and visited[nxt] != v_stamp:
                                visited[nxt] = v_stamp
                                queue[q_tail] = nxt
                                q_tail += 1
                        if cx + 1 < n:
                            nxt = curr + 1
                            if blk[nxt] == 0 and visited[nxt] != v_stamp:
                                visited[nxt] = v_stamp
                                queue[q_tail] = nxt
                                q_tail += 1
                        if cy + 1 < n:
                            nxt = curr + n
                            if blk[nxt] == 0 and visited[nxt] != v_stamp:
                                visited[nxt] = v_stamp
                                queue[q_tail] = nxt
                                q_tail += 1
                        if cx > 0:
                            nxt = curr - 1
                            if blk[nxt] == 0 and visited[nxt] != v_stamp:
                                visited[nxt] = v_stamp
                                queue[q_tail] = nxt
                                q_tail += 1
                    visited_empty_cur += q_tail
                    if visited_empty_cur >= total_empty_cur:
                        break

    blk[tail_idx] = saved_tail_cur
    board_split = 1.0 if current_comps > 1 else 0.0
    all_empty_reachable = (
        current_comps == 1
        and snake_len >= 2
        and total_empty_cur > 0
        and visited_from_head == total_empty_cur
    )

    endgame = 1.0 if (float(snake_len) / float(board_cells)) >= 0.75 else 0.0
    h_lim = hunger_limit if hunger_limit > 1.0 else 1.0
    hunger_ratio = float(steps_without_food) / h_lim
    hunger_high = 1.0 if hunger_ratio >= 0.65 else 0.0
    hunger_critical = 1.0 if hunger_ratio >= 0.85 else 0.0

    # Предвычисляем 3 относительных хода (0=fwd, 1=left, 2=right)
    nx_arr = np.empty(3, dtype=np.int32)
    ny_arr = np.empty(3, dtype=np.int32)
    nidx_arr = np.empty(3, dtype=np.int32)
    eat_arr = np.zeros(3, dtype=np.int32)
    dng_arr = np.zeros(3, dtype=np.int32)

    for act in range(3):
        if act == 0:
            abs_dir = direction
        elif act == 1:
            abs_dir = (direction - 1) % 4
        else:
            abs_dir = (direction + 1) % 4

        if abs_dir == 0:
            nx = head_x
            ny = head_y - 1
        elif abs_dir == 1:
            nx = head_x + 1
            ny = head_y
        elif abs_dir == 2:
            nx = head_x
            ny = head_y + 1
        else:
            nx = head_x - 1
            ny = head_y

        nx_arr[act] = nx
        ny_arr[act] = ny
        will_eat = (nx == food_x and ny == food_y)
        eat_arr[act] = 1 if will_eat else 0

        if nx < 0 or nx >= n or ny < 0 or ny >= n:
            dng_arr[act] = 1
            nidx_arr[act] = -1
        else:
            next_idx = ny * n + nx
            nidx_arr[act] = next_idx
            is_dng = (blk[next_idx] == 1) or (will_eat and next_idx == tail_idx)
            dng_arr[act] = 1 if is_dng else 0

    tail_blocked_0 = 0.0
    tail_blocked_1 = 0.0
    tail_blocked_2 = 0.0
    part_0 = 0.0
    part_1 = 0.0
    part_2 = 0.0
    ps_0 = 0.0
    ps_1 = 0.0
    ps_2 = 0.0
    pm_0 = 0.0
    pm_1 = 0.0
    pm_2 = 0.0
    tcr_0 = 0.0
    tcr_1 = 0.0
    tcr_2 = 0.0
    lcr_0 = 0.0
    lcr_1 = 0.0
    lcr_2 = 0.0
    tfsc_0 = 0.0
    tfsc_1 = 0.0
    tfsc_2 = 0.0
    tp_0 = 0.0
    tp_1 = 0.0
    tp_2 = 0.0
    out_area[0] = 0.0
    out_area[1] = 0.0
    out_area[2] = 0.0

    # 2. Объединённый BFS (с O(1) fast-path) на каждое безопасное действие
    for act in range(3):
        nx = int(nx_arr[act])
        ny = int(ny_arr[act])
        next_idx = int(nidx_arr[act])
        will_eat = eat_arr[act] == 1
        is_danger = dng_arr[act] == 1
        tcr_v = 0.0
        lcr_v = 0.0
        tfsc_v = 0.0
        tp_v = 0.0

        if is_danger:
            tb_v = 1.0
            pt_v = 0.0 if will_eat else 1.0
            ps_v = 1.0
            pm_v = 0.0
            ar_v = 0.0
            tp_v = 1.0
        elif will_eat and (snake_len + 1) >= board_cells:
            # Победный шаг на последнее пустое яблоко завершает игру — тупика/хвоста нет
            tb_v = 0.0
            pt_v = 0.0
            ps_v = 0.0
            pm_v = 0.0
            ar_v = 1.0
            tcr_v = 1.0
            lcr_v = 1.0
            tfsc_v = 1.0
            tp_v = 0.0
        else:
            if will_eat:
                saved_tail = blk[tail_idx]
                blk[tail_idx] = 1
                tail_target_idx = tail_idx
                new_len = snake_len + 1
                empty_after = empty_no_tail - (1 if saved_tail == 0 else 0) - 1
            else:
                saved_tail = 0
                if snake_len >= 2:
                    tail_target_idx = int(snake_xy[snake_len - 2, 1]) * n + int(snake_xy[snake_len - 2, 0])
                else:
                    tail_target_idx = next_idx
                new_len = snake_len
                empty_after = empty_no_tail - 1

            saved_nh = blk[next_idx]
            blk[next_idx] = 1

            # O(1) fast-path для не-точки сочленения при связном поле
            fast_ok = False
            if current_comps == 1 and empty_after > 0:
                tail_connected = will_eat or (next_idx == tail_idx)
                if not tail_connected:
                    if tail_y > 0 and blk[tail_idx - n] == 0:
                        tail_connected = True
                    elif tail_x + 1 < n and blk[tail_idx + 1] == 0:
                        tail_connected = True
                    elif tail_y + 1 < n and blk[tail_idx + n] == 0:
                        tail_connected = True
                    elif tail_x > 0 and blk[tail_idx - 1] == 0:
                        tail_connected = True

                if tail_connected:
                    e_up = ny > 0 and blk[next_idx - n] == 0
                    e_dn = ny + 1 < n and blk[next_idx + n] == 0
                    e_lt = nx > 0 and blk[next_idx - 1] == 0
                    e_rt = nx + 1 < n and blk[next_idx + 1] == 0
                    k_free = (1 if e_up else 0) + (1 if e_dn else 0) + (1 if e_lt else 0) + (1 if e_rt else 0)
                    if k_free == 1:
                        fast_ok = True
                    elif k_free == 2:
                        if e_up and e_rt:
                            fast_ok = blk[next_idx - n + 1] == 0
                        elif e_rt and e_dn:
                            fast_ok = blk[next_idx + n + 1] == 0
                        elif e_dn and e_lt:
                            fast_ok = blk[next_idx + n - 1] == 0
                        elif e_lt and e_up:
                            fast_ok = blk[next_idx - n - 1] == 0
                    elif k_free == 3:
                        if not e_lt:
                            fast_ok = (blk[next_idx - n + 1] == 0) and (blk[next_idx + n + 1] == 0)
                        elif not e_rt:
                            fast_ok = (blk[next_idx - n - 1] == 0) and (blk[next_idx + n - 1] == 0)
                        elif not e_up:
                            fast_ok = (blk[next_idx + n - 1] == 0) and (blk[next_idx + n + 1] == 0)
                        else:
                            fast_ok = (blk[next_idx - n - 1] == 0) and (blk[next_idx - n + 1] == 0)
                    elif k_free == 4:
                        diags = (
                            (1 if blk[next_idx - n - 1] == 0 else 0)
                            + (1 if blk[next_idx - n + 1] == 0 else 0)
                            + (1 if blk[next_idx + n - 1] == 0 else 0)
                            + (1 if blk[next_idx + n + 1] == 0 else 0)
                        )
                        fast_ok = diags >= 3

            if fast_ok:
                free_cells_ratio = board_cells - new_len
                if free_cells_ratio < 1:
                    ar_v = 1.0
                else:
                    ar_v = float(empty_after) / float(free_cells_ratio)
                    if ar_v > 1.0:
                        ar_v = 1.0
                pt_v = 0.0
                tail_in_comp = False
                tail_touches_next = False
                if next_idx == tail_target_idx:
                    tail_touches_next = True
                    tail_in_comp = True
                elif blk[tail_target_idx] == 0:
                    tail_in_comp = True
                else:
                    tt_x = tail_target_idx % n
                    tt_y = tail_target_idx // n
                    if tt_y > 0:
                        nb_t = tail_target_idx - n
                        if nb_t == next_idx:
                            tail_touches_next = True
                        elif blk[nb_t] == 0:
                            tail_in_comp = True
                    if tt_x + 1 < n:
                        nb_t = tail_target_idx + 1
                        if nb_t == next_idx:
                            tail_touches_next = True
                        elif blk[nb_t] == 0:
                            tail_in_comp = True
                    if tt_y + 1 < n:
                        nb_t = tail_target_idx + n
                        if nb_t == next_idx:
                            tail_touches_next = True
                        elif blk[nb_t] == 0:
                            tail_in_comp = True
                    if tt_x > 0:
                        nb_t = tail_target_idx - 1
                        if nb_t == next_idx:
                            tail_touches_next = True
                        elif blk[nb_t] == 0:
                            tail_in_comp = True
                has_tail_path = tail_in_comp or tail_touches_next
                tb_v = 0.0 if has_tail_path else 1.0
                ps_v = 0.0
                pm_v = 0.0
                lcr_v = ar_v
                if not has_tail_path:
                    tcr_v = 0.0
                    tfsc_v = 0.0
                else:
                    if tail_in_comp:
                        tcr_v = ar_v
                    elif free_cells_ratio < 1:
                        tcr_v = 1.0
                    else:
                        tcr_v = 1.0 / float(free_cells_ratio)
                        if tcr_v > 1.0:
                            tcr_v = 1.0
                    tfsc_v = 1.0 if (will_eat or tail_in_comp) else 0.0
                if want_cand:
                    if tail_in_comp:
                        occ_even_after = occupied_no_tail_even
                        if will_eat and saved_tail == 0 and ((tail_x + tail_y) & 1) == 0:
                            occ_even_after += 1
                        if ((nx + ny) & 1) == 0:
                            occ_even_after += 1
                        ev_t = total_board_even - occ_even_after
                        tp_v = _tail_parity_imbal_numba(
                            ev_t,
                            empty_after,
                            nx,
                            ny,
                            has_tail_path,
                            free_cells_ratio,
                        )
                    else:
                        tp_v = 0.0 if has_tail_path else 1.0
            else:
                v_base = v_stamp
                next_comps = 0
                reach_nbs = 0
                cs_1 = 0
                cs_2 = 0
                cs_3 = 0
                cs_4 = 0
                ev_1 = 0
                ev_2 = 0
                ev_3 = 0
                ev_4 = 0
                for d_i in range(4):
                    if d_i == 0:
                        if ny <= 0:
                            continue
                        nb = next_idx - n
                    elif d_i == 1:
                        if nx + 1 >= n:
                            continue
                        nb = next_idx + 1
                    elif d_i == 2:
                        if ny + 1 >= n:
                            continue
                        nb = next_idx + n
                    else:
                        if nx <= 0:
                            continue
                        nb = next_idx - 1

                    if blk[nb] == 0 and visited[nb] <= v_base:
                        next_comps += 1
                        c_stamp = v_base + next_comps
                        visited[nb] = c_stamp
                        q_head = 0
                        q_tail = 1
                        queue[0] = nb
                        ev_cur = 1 if ((nx + ny) & 1) != 0 else 0
                        while q_head < q_tail:
                            curr = queue[q_head]
                            q_head += 1
                            cx = curr % n
                            cy = curr // n
                            nxt_even = ((cx + cy) & 1) != 0
                            if cy > 0:
                                nxt = curr - n
                                if blk[nxt] == 0 and visited[nxt] <= v_base:
                                    visited[nxt] = c_stamp
                                    queue[q_tail] = nxt
                                    q_tail += 1
                                    if nxt_even:
                                        ev_cur += 1
                            if cx + 1 < n:
                                nxt = curr + 1
                                if blk[nxt] == 0 and visited[nxt] <= v_base:
                                    visited[nxt] = c_stamp
                                    queue[q_tail] = nxt
                                    q_tail += 1
                                    if nxt_even:
                                        ev_cur += 1
                            if cy + 1 < n:
                                nxt = curr + n
                                if blk[nxt] == 0 and visited[nxt] <= v_base:
                                    visited[nxt] = c_stamp
                                    queue[q_tail] = nxt
                                    q_tail += 1
                                    if nxt_even:
                                        ev_cur += 1
                            if cx > 0:
                                nxt = curr - 1
                                if blk[nxt] == 0 and visited[nxt] <= v_base:
                                    visited[nxt] = c_stamp
                                    queue[q_tail] = nxt
                                    q_tail += 1
                                    if nxt_even:
                                        ev_cur += 1
                        if next_comps == 1:
                            cs_1 = q_tail
                            ev_1 = ev_cur
                        elif next_comps == 2:
                            cs_2 = q_tail
                            ev_2 = ev_cur
                        elif next_comps == 3:
                            cs_3 = q_tail
                            ev_3 = ev_cur
                        else:
                            cs_4 = q_tail
                            ev_4 = ev_cur
                        reach_nbs += q_tail

                free_cells_ratio = board_cells - new_len
                if free_cells_ratio < 1:
                    ar_v = 1.0
                else:
                    ar_v = float(reach_nbs) / float(free_cells_ratio)
                    if ar_v > 1.0:
                        ar_v = 1.0
                if will_eat:
                    pt_v = 0.0
                else:
                    food_st = visited[food_idx] - v_base
                    pt_v = 0.0 if (1 <= food_st <= 4) else 1.0

                tc_1 = False
                tc_2 = False
                tc_3 = False
                tc_4 = False
                touches_next = False
                if next_idx == tail_target_idx:
                    has_tail_path = True
                    touches_next = True
                    if cs_1 > 0:
                        tc_1 = True
                    if cs_2 > 0:
                        tc_2 = True
                    if cs_3 > 0:
                        tc_3 = True
                    if cs_4 > 0:
                        tc_4 = True
                elif blk[tail_target_idx] == 0:
                    st = visited[tail_target_idx] - v_base
                    if 1 <= st <= 4:
                        has_tail_path = True
                        if st == 1:
                            tc_1 = True
                        elif st == 2:
                            tc_2 = True
                        elif st == 3:
                            tc_3 = True
                        else:
                            tc_4 = True
                    else:
                        has_tail_path = False
                else:
                    tt_x = tail_target_idx % n
                    tt_y = tail_target_idx // n
                    has_tail_path = False
                    if tt_y > 0:
                        nb_t = tail_target_idx - n
                        if nb_t == next_idx:
                            has_tail_path = True
                            touches_next = True
                        else:
                            st = visited[nb_t] - v_base
                            if 1 <= st <= 4:
                                has_tail_path = True
                                if st == 1:
                                    tc_1 = True
                                elif st == 2:
                                    tc_2 = True
                                elif st == 3:
                                    tc_3 = True
                                else:
                                    tc_4 = True
                    if tt_x + 1 < n:
                        nb_t = tail_target_idx + 1
                        if nb_t == next_idx:
                            has_tail_path = True
                            touches_next = True
                        else:
                            st = visited[nb_t] - v_base
                            if 1 <= st <= 4:
                                has_tail_path = True
                                if st == 1:
                                    tc_1 = True
                                elif st == 2:
                                    tc_2 = True
                                elif st == 3:
                                    tc_3 = True
                                else:
                                    tc_4 = True
                    if tt_y + 1 < n:
                        nb_t = tail_target_idx + n
                        if nb_t == next_idx:
                            has_tail_path = True
                            touches_next = True
                        else:
                            st = visited[nb_t] - v_base
                            if 1 <= st <= 4:
                                has_tail_path = True
                                if st == 1:
                                    tc_1 = True
                                elif st == 2:
                                    tc_2 = True
                                elif st == 3:
                                    tc_3 = True
                                else:
                                    tc_4 = True
                    if tt_x > 0:
                        nb_t = tail_target_idx - 1
                        if nb_t == next_idx:
                            has_tail_path = True
                            touches_next = True
                        else:
                            st = visited[nb_t] - v_base
                            if 1 <= st <= 4:
                                has_tail_path = True
                                if st == 1:
                                    tc_1 = True
                                elif st == 2:
                                    tc_2 = True
                                elif st == 3:
                                    tc_3 = True
                                else:
                                    tc_4 = True
                tb_v = 0.0 if has_tail_path else 1.0

                if want_cand:
                    max_cs = cs_1
                    if cs_2 > max_cs:
                        max_cs = cs_2
                    if cs_3 > max_cs:
                        max_cs = cs_3
                    if cs_4 > max_cs:
                        max_cs = cs_4
                    best_t_cs = 0
                    best_t_ev = 0
                    if tc_1 and cs_1 > best_t_cs:
                        best_t_cs = cs_1
                        best_t_ev = ev_1
                    if tc_2 and cs_2 > best_t_cs:
                        best_t_cs = cs_2
                        best_t_ev = ev_2
                    if tc_3 and cs_3 > best_t_cs:
                        best_t_cs = cs_3
                        best_t_ev = ev_3
                    if tc_4 and cs_4 > best_t_cs:
                        best_t_cs = cs_4
                        best_t_ev = ev_4
                    tp_v = _tail_parity_imbal_numba(
                        best_t_ev,
                        best_t_cs,
                        nx,
                        ny,
                        has_tail_path,
                        free_cells_ratio,
                    )
                    if free_cells_ratio < 1:
                        lcr_v = 1.0
                        tcr_v = 1.0 if has_tail_path else 0.0
                    else:
                        lcr_v = float(max_cs) / float(free_cells_ratio)
                        if lcr_v > 1.0:
                            lcr_v = 1.0
                        if not has_tail_path:
                            tcr_v = 0.0
                        elif best_t_cs > 0:
                            tcr_v = float(best_t_cs) / float(free_cells_ratio)
                            if tcr_v > 1.0:
                                tcr_v = 1.0
                        elif touches_next:
                            tcr_v = 1.0 / float(free_cells_ratio)
                            if tcr_v > 1.0:
                                tcr_v = 1.0
                        else:
                            tcr_v = 0.0

                    if not has_tail_path:
                        tfsc_v = 0.0
                    elif will_eat:
                        tfsc_v = 1.0
                    else:
                        f_st = visited[food_idx] - v_base
                        if f_st == 1:
                            tfsc_v = 1.0 if tc_1 else 0.0
                        elif f_st == 2:
                            tfsc_v = 1.0 if tc_2 else 0.0
                        elif f_st == 3:
                            tfsc_v = 1.0 if tc_3 else 0.0
                        elif f_st == 4:
                            tfsc_v = 1.0 if tc_4 else 0.0
                        else:
                            tfsc_v = 0.0

                v_scan = v_base + 5
                if reach_nbs < empty_after:
                    visited_total = reach_nbs
                    for start in range(board_cells):
                        if blk[start] == 0 and visited[start] <= v_base:
                            next_comps += 1
                            visited[start] = v_scan
                            q_head = 0
                            q_tail = 1
                            queue[0] = start
                            while q_head < q_tail:
                                curr = queue[q_head]
                                q_head += 1
                                cx = curr % n
                                cy = curr // n
                                if cy > 0:
                                    nxt = curr - n
                                    if blk[nxt] == 0 and visited[nxt] <= v_base:
                                        visited[nxt] = v_scan
                                        queue[q_tail] = nxt
                                        q_tail += 1
                                if cx + 1 < n:
                                    nxt = curr + 1
                                    if blk[nxt] == 0 and visited[nxt] <= v_base:
                                        visited[nxt] = v_scan
                                        queue[q_tail] = nxt
                                        q_tail += 1
                                if cy + 1 < n:
                                    nxt = curr + n
                                    if blk[nxt] == 0 and visited[nxt] <= v_base:
                                        visited[nxt] = v_scan
                                        queue[q_tail] = nxt
                                        q_tail += 1
                                if cx > 0:
                                    nxt = curr - 1
                                    if blk[nxt] == 0 and visited[nxt] <= v_base:
                                        visited[nxt] = v_scan
                                        queue[q_tail] = nxt
                                        q_tail += 1
                            visited_total += q_tail
                            if visited_total >= empty_after:
                                break
                v_stamp = v_scan
                ps_v = 1.0 if next_comps > current_comps else 0.0
                pm_v = 1.0 if next_comps < current_comps else 0.0

            blk[next_idx] = saved_nh
            if will_eat:
                blk[tail_idx] = saved_tail

        out_area[act] = np.float32(ar_v)
        if act == 0:
            tail_blocked_0 = tb_v
            part_0 = pt_v
            ps_0 = ps_v
            pm_0 = pm_v
            tcr_0 = tcr_v
            lcr_0 = lcr_v
            tfsc_0 = tfsc_v
            tp_0 = tp_v
        elif act == 1:
            tail_blocked_1 = tb_v
            part_1 = pt_v
            ps_1 = ps_v
            pm_1 = pm_v
            tcr_1 = tcr_v
            lcr_1 = lcr_v
            tfsc_1 = tfsc_v
            tp_1 = tp_v
        else:
            tail_blocked_2 = tb_v
            part_2 = pt_v
            ps_2 = ps_v
            pm_2 = pm_v
            tcr_2 = tcr_v
            lcr_2 = lcr_v
            tfsc_2 = tfsc_v
            tp_2 = tp_v

    # 3. Ленивый расчёт tail_close (BFS кратчайшего пути к хвосту с блокировкой snake[1:-1])
    tc_0 = 0.0
    tc_1 = 0.0
    tc_2 = 0.0
    tcs_0 = 0.0
    tcs_1 = 0.0
    tcs_2 = 0.0
    tt_len = tail_track_xy.shape[0]
    need_tail_close = False
    hit_tt = np.zeros(3, dtype=np.int32)
    for act in range(3):
        nx = int(nx_arr[act])
        ny = int(ny_arr[act])
        if nx == tail_x and ny == tail_y:
            hit_tt[act] = 1
            need_tail_close = True
        else:
            for ti in range(tt_len):
                if nx == int(tail_track_xy[ti, 0]) and ny == int(tail_track_xy[ti, 1]):
                    hit_tt[act] = 1
                    need_tail_close = True
                    break

    if need_tail_close and head_idx != tail_idx:
        # В _shortest_path_to_tail блокируется snake[1:-1], т.е. blk без головы (если голова не дублируется в [1:-1])
        # Валидный способ без модификации blk: используем отдельный флаг через v_stamp
        head_dup_in_mid = False
        for i in range(1, snake_len - 1):
            if int(snake_xy[i, 0]) == head_x and int(snake_xy[i, 1]) == head_y:
                head_dup_in_mid = True
                break
        saved_head_blk = blk[head_idx]
        if not head_dup_in_mid:
            blk[head_idx] = 0
        # Хвост тоже должен быть открыт (он уже не в snake[:-1], но на всякий случай сохраняем)
        saved_tail_blk2 = blk[tail_idx]
        tail_dup_in_mid = False
        for i in range(1, snake_len - 1):
            if int(snake_xy[i, 0]) == tail_x and int(snake_xy[i, 1]) == tail_y:
                tail_dup_in_mid = True
                break
        if not tail_dup_in_mid:
            blk[tail_idx] = 0

        v_stamp += 1
        found_t = False
        plen = 0
        if blk[tail_idx] == 0:
            visited[tail_idx] = v_stamp
            parent[tail_idx] = 0
            q_head = 0
            q_tail = 1
            queue[0] = tail_idx
            while q_head < q_tail and not found_t:
                curr = queue[q_head]
                q_head += 1
                cur_d = parent[curr]
                if cur_d >= 3:
                    continue
                cx = curr % n
                cy = curr // n
                for d_i in range(4):
                    if d_i == 0:
                        if cy <= 0:
                            continue
                        nxt = curr - n
                    elif d_i == 1:
                        if cx + 1 >= n:
                            continue
                        nxt = curr + 1
                    elif d_i == 2:
                        if cy + 1 >= n:
                            continue
                        nxt = curr + n
                    else:
                        if cx <= 0:
                            continue
                        nxt = curr - 1
                    if visited[nxt] != v_stamp:
                        if nxt == head_idx:
                            visited[nxt] = v_stamp
                            parent[nxt] = cur_d + 1
                            plen = cur_d + 1
                            found_t = True
                            break
                        elif blk[nxt] == 0:
                            visited[nxt] = v_stamp
                            parent[nxt] = cur_d + 1
                            if cur_d + 1 < 3:
                                queue[q_tail] = nxt
                                q_tail += 1

        blk[head_idx] = saved_head_blk
        blk[tail_idx] = saved_tail_blk2

        if found_t and 0 < plen < 4:
            tcs_val = (4.0 - float(plen)) / 3.0
            if tcs_val > 1.0:
                tcs_val = 1.0
            elif tcs_val < 0.0:
                tcs_val = 0.0
            target_nb_dist = plen - 1
            for act in range(3):
                if hit_tt[act] == 0:
                    continue
                nb_idx = int(nidx_arr[act])
                if nb_idx < 0:
                    continue
                if visited[nb_idx] == v_stamp and parent[nb_idx] == target_nb_dist:
                    has_safe_alt = False
                    for alt in range(3):
                        if alt != act and dng_arr[alt] == 0:
                            alt_tb = tail_blocked_0 if alt == 0 else (tail_blocked_1 if alt == 1 else tail_blocked_2)
                            if alt_tb < 0.5:
                                has_safe_alt = True
                                break
                    if has_safe_alt:
                        if act == 0:
                            tcs_0 = tcs_val
                            if plen < 3:
                                tc_0 = 1.0
                        elif act == 1:
                            tcs_1 = tcs_val
                            if plen < 3:
                                tc_1 = 1.0
                        else:
                            tcs_2 = tcs_val
                            if plen < 3:
                                tc_2 = 1.0

    # Заполняем 34 выходных сигнала
    out_sig[0] = 1.0 if fwd > 0 else 0.0
    out_sig[1] = 1.0 if rgt < 0 else 0.0
    out_sig[2] = 1.0 if rgt > 0 else 0.0
    out_sig[3] = 1.0 if fwd < 0 else 0.0
    out_sig[4] = float(eat_arr[0])
    out_sig[5] = float(eat_arr[1])
    out_sig[6] = float(eat_arr[2])
    out_sig[7] = food_reachable
    out_sig[8] = float(dng_arr[0])
    out_sig[9] = float(dng_arr[1])
    out_sig[10] = float(dng_arr[2])
    out_sig[11] = 1.0 if t_fwd > 0 else 0.0
    out_sig[12] = 1.0 if t_rgt < 0 else 0.0
    out_sig[13] = 1.0 if t_rgt > 0 else 0.0
    out_sig[14] = 1.0 if t_fwd < 0 else 0.0
    out_sig[15] = tail_blocked_0
    out_sig[16] = tail_blocked_1
    out_sig[17] = tail_blocked_2
    out_sig[18] = tc_0
    out_sig[19] = tc_1
    out_sig[20] = tc_2
    out_sig[21] = part_0
    out_sig[22] = part_1
    out_sig[23] = part_2
    out_sig[24] = endgame
    out_sig[25] = ps_0
    out_sig[26] = ps_1
    out_sig[27] = ps_2
    out_sig[28] = hunger_high
    out_sig[29] = hunger_critical
    out_sig[30] = board_split
    out_sig[31] = pm_0
    out_sig[32] = pm_1
    out_sig[33] = pm_2
    if want_cand:
        out_cand[0] = np.float32(tcr_0)
        out_cand[1] = np.float32(tcr_1)
        out_cand[2] = np.float32(tcr_2)
        out_cand[3] = np.float32(lcr_0)
        out_cand[4] = np.float32(lcr_1)
        out_cand[5] = np.float32(lcr_2)
        out_cand[6] = np.float32(tfsc_0)
        out_cand[7] = np.float32(tfsc_1)
        out_cand[8] = np.float32(tfsc_2)
        out_cand[9] = np.float32(tcs_0)
        out_cand[10] = np.float32(tcs_1)
        out_cand[11] = np.float32(tcs_2)
        out_cand[12] = np.float32(f_fwd_proj)
        out_cand[13] = np.float32(f_rgt_proj)
        out_cand[14] = np.float32(t_fwd_proj)
        out_cand[15] = np.float32(t_rgt_proj)
        out_cand[16] = np.float32(tp_0)
        out_cand[17] = np.float32(tp_1)
        out_cand[18] = np.float32(tp_2)

    # 4. Опционально строим эго-карту (4, win, win) за тот же проход, переиспользуя blk!
    if want_ego:
        inv_len = 1.0 / float(snake_len if snake_len > 0 else 1)
        for i in range(board_cells):
            ttl_buf[i] = 0.0
            reach_buf[i] = 0.0
        for i in range(snake_len):
            fidx = int(snake_xy[i, 1]) * n + int(snake_xy[i, 0])
            ttl_buf[fidx] = np.float32(float(snake_len - i) * inv_len)

        if all_empty_reachable:
            for i in range(board_cells):
                if blk[i] == 0:
                    reach_buf[i] = 1.0
            # Кончик хвоста достижим, только если рядом с ним есть свободная клетка или голова
            tail_reach = False
            if tail_y > 0 and (tail_idx - n == head_idx or blk[tail_idx - n] == 0):
                tail_reach = True
            elif tail_x + 1 < n and (tail_idx + 1 == head_idx or blk[tail_idx + 1] == 0):
                tail_reach = True
            elif tail_y + 1 < n and (tail_idx + n == head_idx or blk[tail_idx + n] == 0):
                tail_reach = True
            elif tail_x > 0 and (tail_idx - 1 == head_idx or blk[tail_idx - 1] == 0):
                tail_reach = True
            if not tail_reach:
                reach_buf[tail_idx] = 0.0
        else:
            v_stamp += 1
            visited[head_idx] = v_stamp
            if blk[head_idx] == 0:
                reach_buf[head_idx] = 1.0
            q_head = 0
            q_tail = 1
            queue[0] = head_idx
            while q_head < q_tail:
                curr = queue[q_head]
                q_head += 1
                cx = curr % n
                cy = curr // n
                if cy > 0:
                    nxt = curr - n
                    if visited[nxt] != v_stamp and blk[nxt] == 0:
                        visited[nxt] = v_stamp
                        reach_buf[nxt] = 1.0
                        queue[q_tail] = nxt
                        q_tail += 1
                if cx + 1 < n:
                    nxt = curr + 1
                    if visited[nxt] != v_stamp and blk[nxt] == 0:
                        visited[nxt] = v_stamp
                        reach_buf[nxt] = 1.0
                        queue[q_tail] = nxt
                        q_tail += 1
                if cy + 1 < n:
                    nxt = curr + n
                    if visited[nxt] != v_stamp and blk[nxt] == 0:
                        visited[nxt] = v_stamp
                        reach_buf[nxt] = 1.0
                        queue[q_tail] = nxt
                        q_tail += 1
                if cx > 0:
                    nxt = curr - 1
                    if visited[nxt] != v_stamp and blk[nxt] == 0:
                        visited[nxt] = v_stamp
                        reach_buf[nxt] = 1.0
                        queue[q_tail] = nxt
                        q_tail += 1

        # Ориентация окна (DIRECTIONS: 0=up, 1=right, 2=down, 3=left)
        if direction == 0:
            fx, fy, rx, ry = 0, -1, 1, 0
        elif direction == 1:
            fx, fy, rx, ry = 1, 0, 0, 1
        elif direction == 2:
            fx, fy, rx, ry = 0, 1, -1, 0
        else:
            fx, fy, rx, ry = -1, 0, 0, -1

        radius = win // 2
        for row in range(win):
            f_off = radius - row
            for col in range(win):
                r_off = col - radius
                wx = head_x + f_off * fx + r_off * rx
                wy = head_y + f_off * fy + r_off * ry
                out_ego[2, row, col] = 0.0
                if 0 <= wx < n and 0 <= wy < n:
                    fidx = wy * n + wx
                    out_ego[0, row, col] = 0.0
                    out_ego[1, row, col] = ttl_buf[fidx]
                    out_ego[3, row, col] = reach_buf[fidx]
                else:
                    out_ego[0, row, col] = 1.0
                    out_ego[1, row, col] = 0.0
                    out_ego[3, row, col] = 0.0

        f_row = radius - (dx * fx + dy * fy)
        f_col = radius + (dx * rx + dy * ry)
        if 0 <= f_row < win and 0 <= f_col < win:
            out_ego[2, f_row, f_col] = 1.0

    return all_empty_reachable


@njit(cache=True, nogil=True)
def compute_signals_and_ego_numba(
    n: int,
    snake_xy: np.ndarray,
    direction: int,
    food_x: int,
    food_y: int,
    steps_without_food: int,
    hunger_limit: float,
    tail_track_xy: np.ndarray,
    win: int,
    want_ego: bool,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
    parent: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    out_sig: np.ndarray,
    out_area: np.ndarray,
    out_ego: np.ndarray,
) -> bool:
    """Обратно-совместимая обёртка BFS-ядра (34 сигнала + 3 area_ratio + эго-карта)."""
    dummy_cand = np.empty(19, dtype=np.float32)
    return _compute_signals_and_ego_core_numba(
        n,
        snake_xy,
        direction,
        food_x,
        food_y,
        steps_without_food,
        hunger_limit,
        tail_track_xy,
        win,
        want_ego,
        False,
        blk,
        visited,
        queue,
        parent,
        ttl_buf,
        reach_buf,
        out_sig,
        out_area,
        dummy_cand,
        out_ego,
    )


@njit(cache=True, nogil=True)
def compute_signals_and_ego_with_cand_numba(
    n: int,
    snake_xy: np.ndarray,
    direction: int,
    food_x: int,
    food_y: int,
    steps_without_food: int,
    hunger_limit: float,
    tail_track_xy: np.ndarray,
    win: int,
    want_ego: bool,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
    parent: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    out_sig: np.ndarray,
    out_area: np.ndarray,
    out_cand: np.ndarray,
    out_ego: np.ndarray,
) -> bool:
    """Единое BFS-ядро + расчёт 19 PPO-кандидатов за тот же проход."""
    return _compute_signals_and_ego_core_numba(
        n,
        snake_xy,
        direction,
        food_x,
        food_y,
        steps_without_food,
        hunger_limit,
        tail_track_xy,
        win,
        want_ego,
        True,
        blk,
        visited,
        queue,
        parent,
        ttl_buf,
        reach_buf,
        out_sig,
        out_area,
        out_cand,
        out_ego,
    )


_EMPTY_TAIL_TRACK = np.empty((0, 2), dtype=np.int32)


@njit(cache=True, nogil=True)
def ppo_map_forward_single_numba(
    signals: np.ndarray,
    ego_map: np.ndarray,
    c1_w: np.ndarray,
    c1_b: np.ndarray,
    c2_w: np.ndarray,
    c2_b: np.ndarray,
    mp_w: np.ndarray,
    mp_b: np.ndarray,
    ah1_w: np.ndarray,
    ah1_b: np.ndarray,
    ah2_w: np.ndarray,
    ah2_b: np.ndarray,
    out_w: np.ndarray,
    out_b: np.ndarray,
    ch1_w: np.ndarray,
    ch1_b: np.ndarray,
    ch2_w: np.ndarray,
    ch2_b: np.ndarray,
    val_w: np.ndarray,
    val_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Сверхбыстрый batch=1 forward для PPOMapNetwork без PyTorch OpenMP и без Python GIL."""
    in_c = ego_map.shape[0]
    h = ego_map.shape[1]
    w = ego_map.shape[2]
    c1_out = c1_w.shape[0]
    c2_out = c2_w.shape[0]

    # Conv1: kernel=3x3, padding=1, stride=1 + ReLU
    conv1 = np.empty((c1_out, h, w), dtype=np.float32)
    for oc in range(c1_out):
        bias = c1_b[oc]
        for y in range(h):
            for x in range(w):
                acc = bias
                for ic in range(in_c):
                    for ky in range(3):
                        iy = y + ky - 1
                        if iy < 0 or iy >= h:
                            continue
                        for kx in range(3):
                            ix = x + kx - 1
                            if ix < 0 or ix >= w:
                                continue
                            acc += c1_w[oc, ic, ky, kx] * ego_map[ic, iy, ix]
                conv1[oc, y, x] = acc if acc > 0.0 else 0.0

    # Conv2: kernel=3x3, padding=0, stride=2 + ReLU -> flattened
    oh = (h - 3) // 2 + 1
    ow = (w - 3) // 2 + 1
    flat_len = c2_out * oh * ow
    flat = np.empty(flat_len, dtype=np.float32)
    fidx = 0
    for oc in range(c2_out):
        bias = c2_b[oc]
        for oy in range(oh):
            iy0 = oy * 2
            for ox in range(ow):
                ix0 = ox * 2
                acc = bias
                for ic in range(c1_out):
                    for ky in range(3):
                        iy = iy0 + ky
                        for kx in range(3):
                            acc += c2_w[oc, ic, ky, kx] * conv1[ic, iy, ix0 + kx]
                flat[fidx] = acc if acc > 0.0 else 0.0
                fidx += 1

    # map_proj + tanh
    mf_dim = mp_w.shape[0]
    map_feat = np.empty(mf_dim, dtype=np.float32)
    for i in range(mf_dim):
        acc = mp_b[i]
        for j in range(flat_len):
            acc += mp_w[i, j] * flat[j]
        map_feat[i] = np.tanh(acc)

    # fused = concat(signals, map_feat)
    sig_dim = signals.shape[0]
    fused_dim = sig_dim + mf_dim
    fused = np.empty(fused_dim, dtype=np.float32)
    for i in range(sig_dim):
        fused[i] = signals[i]
    for i in range(mf_dim):
        fused[sig_dim + i] = map_feat[i]

    # Actor branch: h1 -> h2 -> logits
    ah1_dim = ah1_w.shape[0]
    actor_h1 = np.empty(ah1_dim, dtype=np.float32)
    for i in range(ah1_dim):
        acc = ah1_b[i]
        for j in range(fused_dim):
            acc += ah1_w[i, j] * fused[j]
        actor_h1[i] = np.tanh(acc)

    ah2_dim = ah2_w.shape[0]
    actor_h2 = np.empty(ah2_dim, dtype=np.float32)
    for i in range(ah2_dim):
        acc = ah2_b[i]
        for j in range(ah1_dim):
            acc += ah2_w[i, j] * actor_h1[j]
        actor_h2[i] = np.tanh(acc)

    out_dim = out_w.shape[0]
    logits = np.empty(out_dim, dtype=np.float32)
    for i in range(out_dim):
        acc = out_b[i]
        for j in range(ah2_dim):
            acc += out_w[i, j] * actor_h2[j]
        logits[i] = acc

    # Critic branch: h1 -> h2 -> value
    ch1_dim = ch1_w.shape[0]
    critic_h1 = np.empty(ch1_dim, dtype=np.float32)
    for i in range(ch1_dim):
        acc = ch1_b[i]
        for j in range(fused_dim):
            acc += ch1_w[i, j] * fused[j]
        critic_h1[i] = np.tanh(acc)

    ch2_dim = ch2_w.shape[0]
    critic_h2 = np.empty(ch2_dim, dtype=np.float32)
    for i in range(ch2_dim):
        acc = ch2_b[i]
        for j in range(ch1_dim):
            acc += ch2_w[i, j] * critic_h1[j]
        critic_h2[i] = np.tanh(acc)

    val_dim = val_w.shape[0]
    value = np.empty(val_dim, dtype=np.float32)
    for i in range(val_dim):
        acc = val_b[i]
        for j in range(ch2_dim):
            acc += val_w[i, j] * critic_h2[j]
        value[i] = acc

    return map_feat, actor_h1, actor_h2, critic_h1, critic_h2, logits, value


@njit(cache=True, nogil=True)
def compute_batch_ppo_obs_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_ego: np.ndarray,
    out_ppo_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
) -> None:
    """Пакетный расчёт 40 PPO-сигналов и NHWC эго-карт (B, win, win, 4) без конфликта OpenMP с PyTorch."""
    batch_size = board_sizes.shape[0]
    for b in range(batch_size):
        n = int(board_sizes[b])
        sl = int(snake_lens[b])
        tl = int(tt_lens[b])
        s_view = snakes_xy[b, :sl, :]
        t_view = tt_xy[b, :tl, :]
        compute_signals_and_ego_numba(
            n,
            s_view,
            int(dirs[b]),
            int(foods_xy[b, 0]),
            int(foods_xy[b, 1]),
            int(steps_no_food[b]),
            float(hunger_lims[b]),
            t_view,
            win,
            True,
            blk_buf,
            vis_buf,
            q_buf,
            par_buf,
            ttl_buf,
            reach_buf,
            tmp_sig,
            tmp_area,
            tmp_ego,
        )
        for i in range(34):
            out_ppo_sig[b, i] = tmp_sig[i]
        out_ppo_sig[b, 34] = tmp_area[0]
        out_ppo_sig[b, 35] = tmp_area[1]
        out_ppo_sig[b, 36] = tmp_area[2]
        bc = n * n
        out_ppo_sig[b, 37] = float(sl) / float(bc if bc > 1 else 1)
        md = float(2 * (n - 1)) if n > 1 else 1.0
        hx = int(s_view[0, 0])
        hy = int(s_view[0, 1])
        tx = int(s_view[sl - 1, 0])
        ty = int(s_view[sl - 1, 1])
        fx = int(foods_xy[b, 0])
        fy = int(foods_xy[b, 1])
        out_ppo_sig[b, 38] = float(abs(fx - hx) + abs(fy - hy)) / md
        out_ppo_sig[b, 39] = float(abs(tx - hx) + abs(ty - hy)) / md
        for r in range(win):
            for c in range(win):
                out_ego_nhwc[b, r, c, 0] = tmp_ego[0, r, c]
                out_ego_nhwc[b, r, c, 1] = tmp_ego[1, r, c]
                out_ego_nhwc[b, r, c, 2] = tmp_ego[2, r, c]
                out_ego_nhwc[b, r, c, 3] = tmp_ego[3, r, c]


@njit(cache=True, nogil=True)
def _compute_bfs_food_tail_dists_core_numba(
    n: int,
    snake_xy: np.ndarray,
    food_x: int,
    food_y: int,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
) -> tuple[int, int, float, float]:
    """Вычисляет сырые (fdist, tdist) и нормированные [0, 1] BFS-дистанции до еды и хвоста."""
    board_cells = n * n
    snake_len = snake_xy.shape[0]
    if board_cells <= 0 or snake_len <= 0:
        return 1_000_000_000, 1_000_000_000, 1.0, 1.0

    for i in range(board_cells):
        blk[i] = 0
        visited[i] = 0

    for i in range(snake_len - 1):
        idx = int(snake_xy[i, 1]) * n + int(snake_xy[i, 0])
        blk[idx] = 1

    head_x = int(snake_xy[0, 0])
    head_y = int(snake_xy[0, 1])
    tail_x = int(snake_xy[snake_len - 1, 0])
    tail_y = int(snake_xy[snake_len - 1, 1])
    head_idx = head_y * n + head_x
    food_idx = food_y * n + food_x
    tail_idx = tail_y * n + tail_x
    bc_f = float(board_cells if board_cells > 1 else 1)

    # 1. Кратчайшая статическая BFS-дистанция от головы до еды (по свободным клеткам + кончику хвоста)
    fdist_head = 1_000_000_000
    if head_idx == food_idx:
        fdist_head = 0
    elif 0 <= food_x < n and 0 <= food_y < n and blk[food_idx] == 0:
        visited[head_idx] = 1
        qh = 0
        qt = 0
        for d_i in range(4):
            if d_i == 0:
                if head_y <= 0:
                    continue
                nb = head_idx - n
            elif d_i == 1:
                if head_x + 1 >= n:
                    continue
                nb = head_idx + 1
            elif d_i == 2:
                if head_y + 1 >= n:
                    continue
                nb = head_idx + n
            else:
                if head_x <= 0:
                    continue
                nb = head_idx - 1
            if blk[nb] == 0 and visited[nb] != 1:
                if nb == food_idx:
                    fdist_head = 1
                    break
                visited[nb] = 1
                queue[qt] = nb
                qt += 1

        if fdist_head > 1 and qh < qt:
            depth = 1
            layer_end = qt
            found_f = False
            while qh < qt and not found_f:
                cur = queue[qh]
                qh += 1
                cx = cur % n
                cy = cur // n
                if cy > 0:
                    nxt = cur - n
                    if blk[nxt] == 0 and visited[nxt] != 1:
                        if nxt == food_idx:
                            fdist_head = depth + 1
                            found_f = True
                            break
                        visited[nxt] = 1
                        queue[qt] = nxt
                        qt += 1
                if cx + 1 < n:
                    nxt = cur + 1
                    if blk[nxt] == 0 and visited[nxt] != 1:
                        if nxt == food_idx:
                            fdist_head = depth + 1
                            found_f = True
                            break
                        visited[nxt] = 1
                        queue[qt] = nxt
                        qt += 1
                if cy + 1 < n:
                    nxt = cur + n
                    if blk[nxt] == 0 and visited[nxt] != 1:
                        if nxt == food_idx:
                            fdist_head = depth + 1
                            found_f = True
                            break
                        visited[nxt] = 1
                        queue[qt] = nxt
                        qt += 1
                if cx > 0:
                    nxt = cur - 1
                    if blk[nxt] == 0 and visited[nxt] != 1:
                        if nxt == food_idx:
                            fdist_head = depth + 1
                            found_f = True
                            break
                        visited[nxt] = 1
                        queue[qt] = nxt
                        qt += 1
                if qh == layer_end:
                    depth += 1
                    layer_end = qt

    food_norm = 1.0 if fdist_head >= 999_999 else min(1.0, float(fdist_head) / bc_f)

    # 2. Кратчайшая статическая BFS-дистанция от головы до хвоста (голова/хвост открыты, середина тела заблокирована)
    if head_idx == tail_idx:
        tdist_head = 0
    else:
        head_dup = False
        tail_dup = False
        for i in range(1, snake_len - 1):
            sx = int(snake_xy[i, 0])
            sy = int(snake_xy[i, 1])
            if sx == head_x and sy == head_y:
                head_dup = True
            if sx == tail_x and sy == tail_y:
                tail_dup = True
        saved_hb = blk[head_idx]
        if not head_dup:
            blk[head_idx] = 0
        saved_tb = blk[tail_idx]
        if not tail_dup:
            blk[tail_idx] = 0

        visited[head_idx] = 2
        queue[0] = head_idx
        qh = 0
        qt = 1
        depth = 0
        layer_end = 1
        tdist_head = 1_000_000_000
        found_t = False
        while qh < qt and not found_t:
            cur = queue[qh]
            qh += 1
            cx = cur % n
            cy = cur // n
            if cy > 0:
                nxt = cur - n
                if blk[nxt] == 0 and visited[nxt] != 2:
                    if nxt == tail_idx:
                        tdist_head = depth + 1
                        found_t = True
                        break
                    visited[nxt] = 2
                    queue[qt] = nxt
                    qt += 1
            if cx + 1 < n:
                nxt = cur + 1
                if blk[nxt] == 0 and visited[nxt] != 2:
                    if nxt == tail_idx:
                        tdist_head = depth + 1
                        found_t = True
                        break
                    visited[nxt] = 2
                    queue[qt] = nxt
                    qt += 1
            if cy + 1 < n:
                nxt = cur + n
                if blk[nxt] == 0 and visited[nxt] != 2:
                    if nxt == tail_idx:
                        tdist_head = depth + 1
                        found_t = True
                        break
                    visited[nxt] = 2
                    queue[qt] = nxt
                    qt += 1
            if cx > 0:
                nxt = cur - 1
                if blk[nxt] == 0 and visited[nxt] != 2:
                    if nxt == tail_idx:
                        tdist_head = depth + 1
                        found_t = True
                        break
                    visited[nxt] = 2
                    queue[qt] = nxt
                    qt += 1
            if qh == layer_end:
                depth += 1
                layer_end = qt

        blk[head_idx] = saved_hb
        blk[tail_idx] = saved_tb

    tail_norm = 1.0 if tdist_head >= 999_999 else min(1.0, float(tdist_head) / bc_f)
    return int(fdist_head), int(tdist_head), float(food_norm), float(tail_norm)


@njit(cache=True, nogil=True)
def compute_bfs_food_tail_dists_numba(
    n: int,
    snake_xy: np.ndarray,
    food_x: int,
    food_y: int,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
) -> tuple[float, float]:
    """Обратно-совместимая обёртка (food_bfs_dist_norm, tail_bfs_dist_norm)."""
    _, _, food_norm, tail_norm = _compute_bfs_food_tail_dists_core_numba(
        n,
        snake_xy,
        food_x,
        food_y,
        blk,
        visited,
        queue,
    )
    return float(food_norm), float(tail_norm)


PPO_FEATURE_POOL_SIZE = 74


@njit(cache=True, nogil=True)
def fill_ppo_feature_pool_numba(
    n: int,
    sl: int,
    hx: int,
    hy: int,
    fx: int,
    fy: int,
    tx: int,
    ty: int,
    snf: int,
    h_lim: float,
    pa: int,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_cand: np.ndarray,
    fdist_head: int,
    tdist_head: int,
    food_bfs_norm: float,
    tail_bfs_norm: float,
    out_pool: np.ndarray,
) -> None:
    """Заполняет полный пул из 74 PPO-признаков строго в порядке backend_config.ALL_PPO_FEATURE_LABELS."""
    for i in range(34):
        out_pool[i] = tmp_sig[i]
    out_pool[34] = tmp_area[0]
    out_pool[35] = tmp_area[1]
    out_pool[36] = tmp_area[2]

    bc = n * n
    out_pool[37] = np.float32(float(sl) / float(bc if bc > 1 else 1))
    md = float(2 * (n - 1)) if n > 1 else 1.0
    out_pool[38] = np.float32(float(abs(fx - hx) + abs(fy - hy)) / md)
    out_pool[39] = np.float32(float(abs(tx - hx) + abs(ty - hy)) / md)

    safe_h_lim = h_lim if h_lim > 1.0 else 1.0
    hr = float(snf) / safe_h_lim
    if hr > 1.5:
        hr = 1.5
    out_pool[40] = np.float32(hr)

    out_pool[41] = np.float32(1.0 if pa == 0 else 0.0)
    out_pool[42] = np.float32(1.0 if pa == 1 else 0.0)
    out_pool[43] = np.float32(1.0 if pa == 2 else 0.0)
    out_pool[44] = np.float32(food_bfs_norm)
    out_pool[45] = np.float32(tail_bfs_norm)

    # 46..61: 16 кандидатов из _compute_signals_and_ego_core_numba
    for i in range(16):
        out_pool[46 + i] = tmp_cand[i]

    # 62: food_bfs_near
    if fdist_head >= 999_999:
        out_pool[62] = np.float32(0.0)
    else:
        out_pool[62] = np.float32(1.0 / (1.0 + float(fdist_head)))

    # 63: tail_bfs_near
    if tdist_head >= 999_999:
        out_pool[63] = np.float32(0.0)
    else:
        out_pool[63] = np.float32(1.0 / (1.0 + float(tdist_head)))

    # 64: hunger_slack = min(1.5, food_bfs_dist / max(1, remaining_hunger_budget))
    remaining_h = safe_h_lim - float(snf)
    if remaining_h < 1.0:
        remaining_h = 1.0
    if fdist_head >= 999_999:
        slack_val = 1.5
    else:
        slack_val = float(fdist_head) / remaining_h
        if slack_val > 1.5:
            slack_val = 1.5
    out_pool[64] = np.float32(slack_val)

    # 65: hunger_slack_endgame = hunger_slack * clamp((fill_ratio - 0.55) / 0.25, 0, 1)
    fill_val = float(sl) / float(bc if bc > 1 else 1)
    eg_gate = (fill_val - 0.55) / 0.25
    if eg_gate < 0.0:
        eg_gate = 0.0
    elif eg_gate > 1.0:
        eg_gate = 1.0
    out_pool[65] = np.float32(slack_val * eg_gate)

    # 66: hunger_slack_urgent = clamp((hunger_slack - 0.35) / 0.85, 0, 1.5)
    urg = (slack_val - 0.35) / 0.85
    if urg < 0.0:
        urg = 0.0
    elif urg > 1.5:
        urg = 1.5
    out_pool[66] = np.float32(urg)

    # 67: hunger_ramp = clamp((steps_no_food / hunger_lim - 0.55) / 0.45, 0, 1)
    hr_raw = float(snf) / safe_h_lim
    ramp = (hr_raw - 0.55) / 0.45
    if ramp < 0.0:
        ramp = 0.0
    elif ramp > 1.0:
        ramp = 1.0
    out_pool[67] = np.float32(ramp)

    # 68..70: tail_parity_imbal_forward/left/right из tmp_cand[16..18]
    out_pool[68] = tmp_cand[16]
    out_pool[69] = tmp_cand[17]
    out_pool[70] = tmp_cand[18]

    # 71..73: явные признаки нечётности доски и совпадения шахматной чётности с едой/хвостом
    out_pool[71] = np.float32(1.0 if (n & 1) == 1 else 0.0)
    h_par = (hx + hy) & 1
    out_pool[72] = np.float32(1.0 if h_par == ((fx + fy) & 1) else 0.0)
    out_pool[73] = np.float32(1.0 if h_par == ((tx + ty) & 1) else 0.0)


@njit(cache=True, nogil=True)
def _compute_single_ppo_pool_core_numba(
    n: int,
    snake_xy: np.ndarray,
    direction: int,
    food_x: int,
    food_y: int,
    steps_without_food: int,
    hunger_limit: float,
    tail_track_xy: np.ndarray,
    prev_action: int,
    win: int,
    want_ego: bool,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
    parent: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_cand: np.ndarray,
    out_ego: np.ndarray,
    out_pool: np.ndarray,
) -> tuple[bool, int]:
    """Одиночный расчёт сигналов, эго-карты (4ch), пула 68 PPO-сигналов и расстояния до хвоста."""
    all_reach = _compute_signals_and_ego_core_numba(
        n,
        snake_xy,
        direction,
        food_x,
        food_y,
        steps_without_food,
        hunger_limit,
        tail_track_xy,
        win,
        want_ego,
        True,
        blk,
        visited,
        queue,
        parent,
        ttl_buf,
        reach_buf,
        tmp_sig,
        tmp_area,
        tmp_cand,
        out_ego,
    )
    fdist_h, tdist_h, f_bfs_n, t_bfs_n = _compute_bfs_food_tail_dists_core_numba(
        n,
        snake_xy,
        food_x,
        food_y,
        blk,
        visited,
        queue,
    )
    sl = snake_xy.shape[0]
    hx = int(snake_xy[0, 0])
    hy = int(snake_xy[0, 1])
    tx = int(snake_xy[sl - 1, 0])
    ty = int(snake_xy[sl - 1, 1])
    fill_ppo_feature_pool_numba(
        n,
        sl,
        hx,
        hy,
        food_x,
        food_y,
        tx,
        ty,
        steps_without_food,
        hunger_limit,
        prev_action,
        tmp_sig,
        tmp_area,
        tmp_cand,
        fdist_h,
        tdist_h,
        f_bfs_n,
        t_bfs_n,
        out_pool,
    )
    return all_reach, tdist_h


@njit(cache=True, nogil=True)
def compute_single_ppo_pool_numba(
    n: int,
    snake_xy: np.ndarray,
    direction: int,
    food_x: int,
    food_y: int,
    steps_without_food: int,
    hunger_limit: float,
    tail_track_xy: np.ndarray,
    prev_action: int,
    win: int,
    want_ego: bool,
    blk: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
    parent: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_cand: np.ndarray,
    out_ego: np.ndarray,
    out_pool: np.ndarray,
) -> bool:
    """Одиночный расчёт всех 34 базовых сигналов, 3 area_ratio, эго-карты (4ch) и пула 74 PPO-сигналов."""
    all_reach, _ = _compute_single_ppo_pool_core_numba(
        n,
        snake_xy,
        direction,
        food_x,
        food_y,
        steps_without_food,
        hunger_limit,
        tail_track_xy,
        prev_action,
        win,
        want_ego,
        blk,
        visited,
        queue,
        parent,
        ttl_buf,
        reach_buf,
        tmp_sig,
        tmp_area,
        tmp_cand,
        out_ego,
        out_pool,
    )
    return all_reach


@njit(cache=True, nogil=True)
def _pack_ppo_spec_row_core_numba(
    b: int,
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_xy: np.ndarray,
    rh_lens: np.ndarray,
    rh_counts: np.ndarray,
    use_rh_grid: bool,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    sig_out_dim: int,
    radius: int,
    blk_row: np.ndarray,
    vis_row: np.ndarray,
    q_row: np.ndarray,
    par_row: np.ndarray,
    ttl_row: np.ndarray,
    reach_row: np.ndarray,
    tmp_sig_row: np.ndarray,
    tmp_area_row: np.ndarray,
    tmp_cand_row: np.ndarray,
    tmp_ego_row: np.ndarray,
    tmp_pool_row: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
    out_tail_dists: np.ndarray,
) -> None:
    n = int(board_sizes[b])
    sl = int(snake_lens[b])
    tl = int(tt_lens[b])
    d = int(dirs[b])
    fx = int(foods_xy[b, 0])
    fy = int(foods_xy[b, 1])
    snf = int(steps_no_food[b])
    h_lim = float(hunger_lims[b])
    if h_lim < 1.0:
        h_lim = 1.0

    s_view = snakes_xy[b, :sl, :]
    t_view = tt_xy[b, :tl, :]
    _, tdist_h = _compute_single_ppo_pool_core_numba(
        n,
        s_view,
        d,
        fx,
        fy,
        snf,
        h_lim,
        t_view,
        int(prev_actions[b]),
        win,
        True,
        blk_row,
        vis_row,
        q_row,
        par_row,
        ttl_row,
        reach_row,
        tmp_sig_row,
        tmp_area_row,
        tmp_cand_row,
        tmp_ego_row,
        tmp_pool_row,
    )
    out_tail_dists[b] = -2 if tdist_h >= 999_999 else int(tdist_h)

    for i in range(34):
        out_base_sig[b, i] = tmp_sig_row[i]
    for k in range(sig_out_dim):
        out_sig[b, k] = tmp_pool_row[int(feature_ids[k])]

    hx = int(s_view[0, 0])
    hy = int(s_view[0, 1])
    tx = int(s_view[sl - 1, 0])
    ty = int(s_view[sl - 1, 1])

    if d == 0:
        dfx, dfy, drx, dry = 0, -1, 1, 0
    elif d == 1:
        dfx, dfy, drx, dry = 1, 0, 0, 1
    elif d == 2:
        dfx, dfy, drx, dry = 0, 1, -1, 0
    else:
        dfx, dfy, drx, dry = -1, 0, 0, -1

    for r in range(win):
        f_off = radius - r
        for c in range(win):
            r_off = c - radius
            out_ego_nhwc[b, r, c, 0] = tmp_ego_row[0, r, c]
            out_ego_nhwc[b, r, c, 1] = tmp_ego_row[1, r, c]
            out_ego_nhwc[b, r, c, 2] = tmp_ego_row[2, r, c]
            out_ego_nhwc[b, r, c, 3] = tmp_ego_row[3, r, c]
            out_ego_nhwc[b, r, c, 4] = np.float32(0.0)
            if use_rh_grid:
                wx = hx + f_off * dfx + r_off * drx
                wy = hy + f_off * dfy + r_off * dry
                if 0 <= wx < n and 0 <= wy < n:
                    cnt = int(rh_counts[b, wy * n + wx])
                    if cnt > 0:
                        v = float(cnt) * 0.25
                        if v > 1.0:
                            v = 1.0
                        out_ego_nhwc[b, r, c, 5] = np.float32(v)
                    else:
                        out_ego_nhwc[b, r, c, 5] = np.float32(0.0)
                else:
                    out_ego_nhwc[b, r, c, 5] = np.float32(0.0)
            else:
                out_ego_nhwc[b, r, c, 5] = np.float32(0.0)

    tdx = tx - hx
    tdy = ty - hy
    t_row = radius - (tdx * dfx + tdy * dfy)
    t_col = radius + (tdx * drx + tdy * dry)
    if 0 <= t_row < win and 0 <= t_col < win:
        out_ego_nhwc[b, t_row, t_col, 4] = np.float32(1.0)

    if not use_rh_grid:
        rl = int(rh_lens[b])
        for hi in range(rl):
            rx = int(rh_xy[b, hi, 0]) - hx
            ry = int(rh_xy[b, hi, 1]) - hy
            h_row = radius - (rx * dfx + ry * dfy)
            h_col = radius + (rx * drx + ry * dry)
            if 0 <= h_row < win and 0 <= h_col < win:
                v = float(out_ego_nhwc[b, h_row, h_col, 5]) + 0.25
                if v > 1.0:
                    v = 1.0
                out_ego_nhwc[b, h_row, h_col, 5] = np.float32(v)


@njit(cache=True, nogil=True)
def compute_batch_ppo_spec_with_tdist_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_xy: np.ndarray,
    rh_lens: np.ndarray,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_ego: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
    out_tail_dists: np.ndarray,
) -> None:
    """Пакетный расчёт произвольной PPO-схемы, 34 риск-сигналов, (B, win, win, 6) карт и tail_dist."""
    batch_size = board_sizes.shape[0]
    sig_out_dim = feature_ids.shape[0]
    radius = win // 2
    tmp_cand = np.empty(19, dtype=np.float32)
    tmp_pool = np.empty(74, dtype=np.float32)
    dummy_rh_counts = np.empty((1, 1), dtype=np.int32)

    for b in range(batch_size):
        _pack_ppo_spec_row_core_numba(
            b,
            board_sizes,
            snakes_xy,
            snake_lens,
            dirs,
            foods_xy,
            steps_no_food,
            hunger_lims,
            tt_xy,
            tt_lens,
            rh_xy,
            rh_lens,
            dummy_rh_counts,
            False,
            prev_actions,
            feature_ids,
            win,
            sig_out_dim,
            radius,
            blk_buf,
            vis_buf,
            q_buf,
            par_buf,
            ttl_buf,
            reach_buf,
            tmp_sig,
            tmp_area,
            tmp_cand,
            tmp_ego,
            tmp_pool,
            out_sig,
            out_base_sig,
            out_ego_nhwc,
            out_tail_dists,
        )


@njit(cache=True, nogil=True, parallel=True)
def compute_batch_ppo_spec_with_tdist_parallel_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_xy: np.ndarray,
    rh_lens: np.ndarray,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_cand: np.ndarray,
    tmp_ego: np.ndarray,
    tmp_pool: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
    out_tail_dists: np.ndarray,
) -> None:
    """Многопоточный пакетный расчёт (prange) произвольной PPO-схемы и (B, win, win, 6) карт."""
    batch_size = board_sizes.shape[0]
    sig_out_dim = feature_ids.shape[0]
    radius = win // 2
    dummy_rh_counts = np.empty((1, 1), dtype=np.int32)

    for b in prange(batch_size):
        _pack_ppo_spec_row_core_numba(
            b,
            board_sizes,
            snakes_xy,
            snake_lens,
            dirs,
            foods_xy,
            steps_no_food,
            hunger_lims,
            tt_xy,
            tt_lens,
            rh_xy,
            rh_lens,
            dummy_rh_counts,
            False,
            prev_actions,
            feature_ids,
            win,
            sig_out_dim,
            radius,
            blk_buf[b],
            vis_buf[b],
            q_buf[b],
            par_buf[b],
            ttl_buf[b],
            reach_buf[b],
            tmp_sig[b],
            tmp_area[b],
            tmp_cand[b],
            tmp_ego[b],
            tmp_pool[b],
            out_sig,
            out_base_sig,
            out_ego_nhwc,
            out_tail_dists,
        )


@njit(cache=True, nogil=True)
def compute_batch_ppo_spec_rhgrid_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_counts: np.ndarray,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_ego: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
    out_tail_dists: np.ndarray,
) -> None:
    """Пакетный расчёт PPO через O(1) плотную карту посещений rh_counts без копирования списков."""
    batch_size = board_sizes.shape[0]
    sig_out_dim = feature_ids.shape[0]
    radius = win // 2
    tmp_cand = np.empty(19, dtype=np.float32)
    tmp_pool = np.empty(74, dtype=np.float32)
    dummy_rh_xy = np.empty((1, 1, 2), dtype=np.int32)
    dummy_rh_lens = np.empty(1, dtype=np.int32)

    for b in range(batch_size):
        _pack_ppo_spec_row_core_numba(
            b,
            board_sizes,
            snakes_xy,
            snake_lens,
            dirs,
            foods_xy,
            steps_no_food,
            hunger_lims,
            tt_xy,
            tt_lens,
            dummy_rh_xy,
            dummy_rh_lens,
            rh_counts,
            True,
            prev_actions,
            feature_ids,
            win,
            sig_out_dim,
            radius,
            blk_buf,
            vis_buf,
            q_buf,
            par_buf,
            ttl_buf,
            reach_buf,
            tmp_sig,
            tmp_area,
            tmp_cand,
            tmp_ego,
            tmp_pool,
            out_sig,
            out_base_sig,
            out_ego_nhwc,
            out_tail_dists,
        )


@njit(cache=True, nogil=True, parallel=True)
def compute_batch_ppo_spec_rhgrid_parallel_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_counts: np.ndarray,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_cand: np.ndarray,
    tmp_ego: np.ndarray,
    tmp_pool: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
    out_tail_dists: np.ndarray,
) -> None:
    """Многопоточный пакетный расчёт PPO (prange) через O(1) карту посещений rh_counts."""
    batch_size = board_sizes.shape[0]
    sig_out_dim = feature_ids.shape[0]
    radius = win // 2
    dummy_rh_xy = np.empty((1, 1, 2), dtype=np.int32)
    dummy_rh_lens = np.empty(1, dtype=np.int32)

    for b in prange(batch_size):
        _pack_ppo_spec_row_core_numba(
            b,
            board_sizes,
            snakes_xy,
            snake_lens,
            dirs,
            foods_xy,
            steps_no_food,
            hunger_lims,
            tt_xy,
            tt_lens,
            dummy_rh_xy,
            dummy_rh_lens,
            rh_counts,
            True,
            prev_actions,
            feature_ids,
            win,
            sig_out_dim,
            radius,
            blk_buf[b],
            vis_buf[b],
            q_buf[b],
            par_buf[b],
            ttl_buf[b],
            reach_buf[b],
            tmp_sig[b],
            tmp_area[b],
            tmp_cand[b],
            tmp_ego[b],
            tmp_pool[b],
            out_sig,
            out_base_sig,
            out_ego_nhwc,
            out_tail_dists,
        )


@njit(cache=True, nogil=True)
def compute_batch_ppo_spec_obs_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_xy: np.ndarray,
    rh_lens: np.ndarray,
    prev_actions: np.ndarray,
    feature_ids: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_ego: np.ndarray,
    out_sig: np.ndarray,
    out_base_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
) -> None:
    """Обратно-совместимая обёртка пакетного расчёта PPO-схемы без возврата out_tail_dists."""
    dummy_td = np.empty(board_sizes.shape[0], dtype=np.int32)
    compute_batch_ppo_spec_with_tdist_numba(
        board_sizes,
        snakes_xy,
        snake_lens,
        dirs,
        foods_xy,
        steps_no_food,
        hunger_lims,
        tt_xy,
        tt_lens,
        rh_xy,
        rh_lens,
        prev_actions,
        feature_ids,
        win,
        blk_buf,
        vis_buf,
        q_buf,
        par_buf,
        ttl_buf,
        reach_buf,
        tmp_sig,
        tmp_area,
        tmp_ego,
        out_sig,
        out_base_sig,
        out_ego_nhwc,
        dummy_td,
    )


@njit(cache=True, nogil=True)
def compute_batch_ppo_v2_obs_numba(
    board_sizes: np.ndarray,
    snakes_xy: np.ndarray,
    snake_lens: np.ndarray,
    dirs: np.ndarray,
    foods_xy: np.ndarray,
    steps_no_food: np.ndarray,
    hunger_lims: np.ndarray,
    tt_xy: np.ndarray,
    tt_lens: np.ndarray,
    rh_xy: np.ndarray,
    rh_lens: np.ndarray,
    prev_actions: np.ndarray,
    win: int,
    blk_buf: np.ndarray,
    vis_buf: np.ndarray,
    q_buf: np.ndarray,
    par_buf: np.ndarray,
    ttl_buf: np.ndarray,
    reach_buf: np.ndarray,
    tmp_sig: np.ndarray,
    tmp_area: np.ndarray,
    tmp_ego: np.ndarray,
    out_sig: np.ndarray,
    out_ego_nhwc: np.ndarray,
) -> None:
    """Обратно-совместимый пакетный расчёт 46 базовых PPO-v2 сигналов и (B, win, win, 6) карт."""
    feature_ids = np.arange(46, dtype=np.int32)
    dummy_base = np.empty((board_sizes.shape[0], 34), dtype=np.float32)
    compute_batch_ppo_spec_obs_numba(
        board_sizes,
        snakes_xy,
        snake_lens,
        dirs,
        foods_xy,
        steps_no_food,
        hunger_lims,
        tt_xy,
        tt_lens,
        rh_xy,
        rh_lens,
        prev_actions,
        feature_ids,
        win,
        blk_buf,
        vis_buf,
        q_buf,
        par_buf,
        ttl_buf,
        reach_buf,
        tmp_sig,
        tmp_area,
        tmp_ego,
        out_sig,
        dummy_base,
        out_ego_nhwc,
    )
