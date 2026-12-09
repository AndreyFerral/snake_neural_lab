from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snake_lab.config import (
    ALL_PPO_FEATURE_LABELS,
    APPLE_REWARD,
    DEATH_PENALTY,
    GLOBAL_SIGNAL_LABELS,
    PPO_LEGACY_SIGNAL_LABELS,
    PPO_MAP_CHANNELS,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
    build_ppo_signal_labels,
)
from snake_lab.env import SnakeEnv, relative_to_absolute


class TestSnakeEnv(unittest.TestCase):
    def test_reset_initial_state_and_observation_shape(self) -> None:
        env = SnakeEnv(board_size=10)
        obs = env.reset()
        self.assertEqual(obs.shape, (len(GLOBAL_SIGNAL_LABELS),))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(len(env.snake), 3)
        self.assertNotIn(env.food, env.snake)
        self.assertFalse(env.done)

    def test_opposite_direction_ignored(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        env.direction = 1  # right
        _, _, done, info = env.step(3)  # opposite: left
        self.assertFalse(done)
        self.assertEqual(info["direction"], 1)

    def test_wall_collision_gives_death_penalty(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        env.snake = [(9, 5), (8, 5), (7, 5)]
        env.direction = 1
        env.food = (0, 0)
        env._clear_observation_cache()
        _, reward, done, info = env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["reason"], "wall_collision")
        self.assertEqual(reward, -DEATH_PENALTY)

    def test_eating_apple_grows_snake_and_gives_reward(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        env.snake = [(4, 5), (3, 5), (2, 5)]
        env.direction = 1
        env.food = (5, 5)
        env._clear_observation_cache()
        _, reward, done, info = env.step(1)
        self.assertFalse(done)
        self.assertEqual(info["reason"], "apple")
        self.assertEqual(reward, APPLE_REWARD)
        self.assertEqual(env.score, 1)
        self.assertEqual(len(env.snake), 4)

    def test_relative_move_risks_matches_observation_signals(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        obs = env.get_observation_grid()
        areas = env.get_ppo_area_ratios()
        risks = env.relative_move_risks()
        for idx, key in enumerate(("forward", "left", "right")):
            self.assertEqual(risks[key]["danger"], float(obs[8 + idx]))
            self.assertEqual(risks[key]["tail_blocked"], float(obs[15 + idx]))
            self.assertEqual(risks[key]["space_tight"], env._is_space_tight_after_relative_action(idx))
            self.assertAlmostEqual(risks[key]["area_ratio"], float(areas[idx]), places=5)

    def test_export_load_state_round_trip(self) -> None:
        env = SnakeEnv(board_size=15)
        env.reset()
        for act in (0, 2, 0, 1):
            env.step(relative_to_absolute(env.direction, act))
        exported = env.export_state()

        restored = SnakeEnv(board_size=10)
        obs_restored = restored.load_state(exported)
        self.assertEqual(restored.board_size, 15)
        self.assertEqual(restored.snake, env.snake)
        self.assertEqual(restored.food, env.food)
        self.assertEqual(restored.max_steps_without_food, env.max_steps_without_food)
        self.assertTrue(np.array_equal(obs_restored, env.get_observation_grid()))

    def test_endgame_and_pocket_split_signals(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        # Snake cutting across column x=5 with head at (5, 1) moving up (dir=0):
        # Forward (5,0) touches wall edge and splits left/right empty regions -> pocket_split_forward = 1.0
        env.snake = [(5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9), (4, 9)]
        env.direction = 0
        env.food = (1, 1)
        env._clear_observation_cache()
        obs = env.get_observation_grid()
        idx_endgame = GLOBAL_SIGNAL_LABELS.index("endgame")
        idx_split_fwd = GLOBAL_SIGNAL_LABELS.index("pocket_split_forward")
        idx_split_left = GLOBAL_SIGNAL_LABELS.index("pocket_split_left")
        self.assertEqual(float(obs[idx_endgame]), 0.0)
        self.assertEqual(float(obs[idx_split_fwd]), 1.0)
        self.assertEqual(float(obs[idx_split_left]), 0.0)

        # Length >= 75 on 10x10 triggers endgame = 1.0
        snake_75 = []
        for y in range(10):
            xs = range(10) if y % 2 == 0 else range(9, -1, -1)
            for x in xs:
                snake_75.append((x, y))
                if len(snake_75) >= 75:
                    break
            if len(snake_75) >= 75:
                break
        snake_75.reverse()
        env.snake = snake_75
        env.direction = 1
        env.food = (9, 9)
        env._clear_observation_cache()
        obs_end = env.get_observation_grid()
        self.assertEqual(float(obs_end[idx_endgame]), 1.0)

        # Binary hunger threshold signals
        idx_h_high = GLOBAL_SIGNAL_LABELS.index("hunger_high")
        idx_h_crit = GLOBAL_SIGNAL_LABELS.index("hunger_critical")
        env.steps_without_food = 0
        env._clear_observation_cache()
        obs_fed = env.get_observation_grid()
        self.assertEqual(float(obs_fed[idx_h_high]), 0.0)
        self.assertEqual(float(obs_fed[idx_h_crit]), 0.0)
        env.steps_without_food = 1000
        env._clear_observation_cache()
        obs_starving = env.get_observation_grid()
        self.assertEqual(float(obs_starving[idx_h_high]), 1.0)
        self.assertEqual(float(obs_starving[idx_h_crit]), 1.0)

        # Already split board sets board_split = 1.0
        idx_board_split = GLOBAL_SIGNAL_LABELS.index("board_split")
        env.snake = [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9)]
        env.direction = 1
        env.food = (1, 1)
        env._clear_observation_cache()
        obs_split = env.get_observation_grid()
        self.assertEqual(float(obs_split[idx_board_split]), 1.0)

    def test_egocentric_map_shape_rotation_and_channels(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        # Head at (9, 5), moving RIGHT (dir=1): ahead (x=10) is out of bounds -> row=3, col=4 wall=1.0
        # Food 2 cells ahead? Wait: put food to the LEFT of head -> (9, 4) -> row=4, col=3 food=1.0
        env.snake = [(9, 5), (8, 5), (7, 5)]
        env.direction = 1
        env.food = (9, 4)
        env._clear_observation_cache()
        ego_map = env.get_egocentric_map()
        self.assertEqual(ego_map.shape, (PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE))
        self.assertEqual(ego_map.dtype, np.float32)

        center = PPO_MAP_SIZE // 2
        # Wall ahead (row = center - 1, col = center)
        self.assertEqual(float(ego_map[0, center - 1, center]), 1.0)
        # Head TTL at center = 1.0, body behind at row=center, col=center-1 is blocked? Wait:
        # direction=1 (right) -> behind is LEFT column (col = center - 1? No! fwd=-1 is row = center + 1!)
        self.assertAlmostEqual(float(ego_map[1, center, center]), 1.0)
        self.assertGreater(float(ego_map[1, center + 1, center]), 0.5)
        self.assertGreater(float(ego_map[1, center + 2, center]), 0.1)
        # Food at (9, 4): when moving right, y-1 is LEFT -> col = center - 1, row = center
        self.assertEqual(float(ego_map[2, center, center - 1]), 1.0)
        # Reachable open cell at (9, 4) -> reach=1.0; wall cell has reach=0.0
        self.assertEqual(float(ego_map[3, center, center - 1]), 1.0)
        self.assertEqual(float(ego_map[3, center - 1, center]), 0.0)

    def test_ppo_area_ratios_and_extended_signals_do_not_change_dqn_signals(self) -> None:
        env = SnakeEnv(board_size=10)
        env.reset()
        # Head at right wall (9, 5) facing right -> forward is wall (0.0), left/right open (> 0.5)
        env.snake = [(9, 5), (8, 5), (7, 5)]
        env.direction = 1
        env.food = (2, 2)
        env._clear_observation_cache()

        dqn_obs = env.get_observation_grid()
        self.assertEqual(dqn_obs.shape, (len(GLOBAL_SIGNAL_LABELS),))
        self.assertEqual(len(GLOBAL_SIGNAL_LABELS), 34)

        ratios = env.get_ppo_area_ratios()
        self.assertEqual(ratios.shape, (3,))
        self.assertEqual(float(ratios[0]), 0.0)
        self.assertGreater(float(ratios[1]), 0.8)
        self.assertGreater(float(ratios[2]), 0.8)

        ppo_obs = env.get_ppo_signals()
        self.assertEqual(len(PPO_SIGNAL_LABELS), 48)
        self.assertEqual(ppo_obs.shape, (len(PPO_SIGNAL_LABELS),))
        dqn_idx = {name: i for i, name in enumerate(GLOBAL_SIGNAL_LABELS)}
        ppo_idx = {name: i for i, name in enumerate(PPO_SIGNAL_LABELS)}
        for name, d_i in dqn_idx.items():
            if name in ppo_idx:
                self.assertEqual(float(ppo_obs[ppo_idx[name]]), float(dqn_obs[d_i]))
        self.assertNotIn("board_split", ppo_idx)
        self.assertNotIn("pocket_split_forward", ppo_idx)
        self.assertNotIn("pocket_merge_forward", ppo_idx)
        for comp_name in ("tail_comp_ratio_forward", "tail_food_same_comp_forward", "largest_comp_ratio_forward"):
            self.assertIn(comp_name, ppo_idx)
        self.assertTrue(
            np.array_equal(
                np.array([ppo_obs[ppo_idx[f"area_ratio_{d}"]] for d in ("forward", "left", "right")], dtype=np.float32),
                ratios,
            )
        )
        # Scale-invariant signals + Gen-2 hunger_ratio + prev_action one-hot + BFS corridor distances
        self.assertAlmostEqual(float(ppo_obs[ppo_idx["fill_ratio"]]), 3.0 / 100.0, places=5)
        self.assertAlmostEqual(float(ppo_obs[ppo_idx["food_dist_norm"]]), (7 + 3) / 18.0, places=5)
        self.assertAlmostEqual(float(ppo_obs[ppo_idx["tail_dist_norm"]]), 2.0 / 18.0, places=5)
        self.assertEqual(float(ppo_obs[ppo_idx["hunger_ratio"]]), 0.0)
        for prev_name in ("prev_act_forward", "prev_act_left", "prev_act_right"):
            self.assertEqual(float(ppo_obs[ppo_idx[prev_name]]), 0.0)
        self.assertAlmostEqual(float(ppo_obs[ppo_idx["food_bfs_dist_norm"]]), 10.0 / 100.0, places=5)
        self.assertAlmostEqual(float(ppo_obs[ppo_idx["tail_bfs_dist_norm"]]), 4.0 / 100.0, places=5)
        self.assertEqual(PPO_MAP_SIZE, 19)
        self.assertEqual(PPO_MAP_CHANNELS, 6)

    def test_numba_bfs_fused_consistency_across_boards(self) -> None:
        import random as _rnd
        from snake_lab.bfs_numba import NUMBA_AVAILABLE

        self.assertTrue(NUMBA_AVAILABLE)
        _rnd.seed(12345)
        shared_pairs = [
            (PPO_SIGNAL_LABELS.index(name), i)
            for i, name in enumerate(GLOBAL_SIGNAL_LABELS)
            if name in PPO_SIGNAL_LABELS
        ]
        for board_size in (10, 15, 20):
            env = SnakeEnv(board_size=board_size)
            env.reset(return_obs=False)
            for step_i in range(120):
                # Fused PPO call (computes 48 A1b PPO signals + 19x19 ego map)
                env._clear_observation_cache()
                ppo_sig = env.get_ppo_signals().copy()
                ego_fused = env.get_egocentric_map().copy()

                # Separate base + ego calls must match fused results identically
                env._clear_observation_cache()
                base_sig = env.get_extra_signals().copy()
                ego_sep = env.get_egocentric_map().copy()

                self.assertEqual(ppo_sig.shape, (48,))
                self.assertEqual(ego_fused.shape, (PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE))
                for p_i, b_i in shared_pairs:
                    self.assertAlmostEqual(
                        float(ppo_sig[p_i]),
                        float(base_sig[b_i]),
                        places=6,
                        msg=f"Base signal mismatch on {board_size}x{board_size} step {step_i}",
                    )
                self.assertTrue(
                    np.allclose(ego_fused, ego_sep, atol=1e-6),
                    f"Ego map mismatch on {board_size}x{board_size} step {step_i}",
                )
                self.assertTrue(np.all(np.isfinite(ppo_sig)))
                self.assertTrue(np.all(np.isfinite(ego_fused)))

                safe_dirs = []
                for rel in (0, 1, 2):
                    if ppo_sig[8 + rel] < 0.5:
                        d = env.direction if rel == 0 else ((env.direction - 1) % 4 if rel == 1 else (env.direction + 1) % 4)
                        safe_dirs.append(d)
                chosen = _rnd.choice(safe_dirs) if safe_dirs else env.direction
                _, _, done, _ = env.step(chosen, return_obs=False)
                if done:
                    env.reset(return_obs=False)

    def test_victory_move_not_tail_blocked_and_bfs_detour_signals(self) -> None:
        # 1. Final apple filling the entire board (victory) must not set tail_blocked=1 or area_ratio=0
        env = SnakeEnv(board_size=10)
        env.reset(return_obs=False)
        path = []
        for y in range(10):
            xs = range(10) if y % 2 == 0 else range(9, -1, -1)
            path.extend((x, y) for x in xs)
        # On 10x10 (last row y=9 is odd -> ends at (0, 9)), pick food=(0, 9), head=(1, 9), tail=(0, 0)
        body = list(reversed(path[:-1]))
        self.assertEqual(len(body), 99)
        self.assertEqual(body[0], (1, 9))
        env.snake = body
        env.direction = 3  # LEFT toward (0, 9)
        env.food = (0, 9)
        env.score = 96
        env._clear_observation_cache()
        ppo_idx = {name: i for i, name in enumerate(PPO_SIGNAL_LABELS)}
        ppo_win = env.get_ppo_signals()
        self.assertEqual(float(ppo_win[ppo_idx["tail_blocked_forward"]]), 0.0)
        self.assertEqual(float(ppo_win[ppo_idx["partition_forward"]]), 0.0)
        self.assertEqual(float(ppo_win[ppo_idx["tail_comp_ratio_forward"]]), 1.0)
        self.assertEqual(float(ppo_win[ppo_idx["tail_food_same_comp_forward"]]), 1.0)
        self.assertEqual(float(ppo_win[ppo_idx["largest_comp_ratio_forward"]]), 1.0)
        self.assertEqual(float(ppo_win[ppo_idx["area_ratio_forward"]]), 1.0)
        self.assertEqual(env.relative_move_risks()["forward"]["tail_blocked"], 0.0)

        # 2. Detour around snake body yields true BFS corridor length > Manhattan
        env2 = SnakeEnv(board_size=5)
        env2.reset(return_obs=False)
        env2.snake = [(1, 2), (2, 2), (2, 3), (2, 4), (3, 4), (4, 4)]
        env2.direction = 0
        env2.food = (3, 2)
        env2.score = 3
        env2._clear_observation_cache()
        ppo_detour = env2.get_ppo_signals()
        self.assertAlmostEqual(float(ppo_detour[ppo_idx["food_bfs_dist_norm"]]), 4.0 / 25.0, places=5)
        self.assertGreater(float(ppo_detour[ppo_idx["tail_bfs_dist_norm"]]), 0.0)
        self.assertLess(float(ppo_detour[ppo_idx["tail_bfs_dist_norm"]]), 1.0)
        self.assertTrue(np.all(np.isfinite(ppo_detour)))

    def test_batch_ppo_v2_matches_single_env_signals(self) -> None:
        import torch
        from snake_lab.ppo import PPOAgent, ParallelPPORunner

        agent = PPOAgent(device=torch.device("cpu"))
        runner = ParallelPPORunner(4, 10, board_sizes=(10, 10, 15, 15), replay_env_count=0)
        for idx, env in enumerate(runner.envs):
            env.reset(return_obs=False)
            for _ in range(idx * 5 + 3):
                _, _, d, _ = env.step(env.direction, return_obs=False)
                if d:
                    env.reset(return_obs=False)
            runner.prev_actions[idx] = int(getattr(env, "last_relative_action", -1))
        states, _ = runner._fill_batch_obs_nhwc(agent)
        self.assertEqual(states.shape, (4, len(PPO_SIGNAL_LABELS)))
        for idx, env in enumerate(runner.envs):
            env._clear_observation_cache()
            single = env.get_ppo_signals()
            self.assertTrue(np.allclose(states[idx], single, atol=1e-5))

    def test_ppo_candidate_feature_pool_and_split_invariants(self) -> None:
        from snake_lab.bfs_numba import PPO_FEATURE_POOL_SIZE

        self.assertEqual(len(ALL_PPO_FEATURE_LABELS), 74)
        self.assertEqual(PPO_FEATURE_POOL_SIZE, 74)
        with self.assertRaises(ValueError):
            build_ppo_signal_labels(add=("unknown_signal",))

        # 1. Cut-through split between two pockets adjacent to next_idx:
        # area_ratio sees 1.00 (sum of both), partition=0, tail_blocked=0,
        # while tail_comp_ratio < 1.0 and tail_food_same_comp == 0.0!
        env = SnakeEnv(board_size=7)
        env.reset(return_obs=False)
        # Moving DOWN to (3, 2) seals column x=3 across y=0..6:
        # left pocket (x=0..2) has 21 empty cells + food=(1, 3),
        # right pocket (x=4..5) has 8 empty cells + tail_target=(4, 3).
        env.snake = [
            (3, 1), (3, 0), (4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
            (6, 3), (6, 4), (6, 5), (6, 6), (5, 6), (4, 6), (3, 6),
            (3, 5), (3, 4), (3, 3), (4, 3), (4, 4),
        ]
        env.direction = 2  # DOWN toward (3,2)
        env.food = (1, 3)
        env.score = len(env.snake) - 3
        env.steps_without_food = 10
        env._clear_observation_cache()

        pool = env.get_ppo_feature_pool()
        idx_map = {name: i for i, name in enumerate(ALL_PPO_FEATURE_LABELS)}
        # Forward action (0 -> (3, 2)) splits Left(21 + food) from Right(9 + tail) out of 30 empty cells:
        self.assertEqual(float(pool[idx_map["danger_forward"]]), 0.0)
        self.assertEqual(float(pool[idx_map["tail_blocked_forward"]]), 0.0)
        self.assertEqual(float(pool[idx_map["partition_forward"]]), 0.0)
        self.assertAlmostEqual(float(pool[idx_map["area_ratio_forward"]]), 1.0, places=5)
        self.assertAlmostEqual(float(pool[idx_map["tail_comp_ratio_forward"]]), 9.0 / 30.0, places=4)
        self.assertAlmostEqual(float(pool[idx_map["largest_comp_ratio_forward"]]), 21.0 / 30.0, places=4)
        self.assertEqual(float(pool[idx_map["tail_food_same_comp_forward"]]), 0.0)

        # Unit projections: food=(1,3) from head=(3,1) facing DOWN -> dx=-2 (right=+2), dy=+2 (fwd=+2)
        self.assertAlmostEqual(float(pool[idx_map["food_fwd_proj"]]), np.sqrt(0.5), places=4)
        self.assertAlmostEqual(float(pool[idx_map["food_right_proj"]]), np.sqrt(0.5), places=4)
        self.assertAlmostEqual(
            float(pool[idx_map["tail_fwd_proj"]]) ** 2 + float(pool[idx_map["tail_right_proj"]]) ** 2,
            1.0,
            places=4,
        )
        self.assertGreater(float(pool[idx_map["food_bfs_near"]]), 0.0)
        self.assertLess(float(pool[idx_map["food_bfs_near"]]), 1.0)
        self.assertGreater(float(pool[idx_map["tail_bfs_near"]]), 0.0)
        self.assertGreater(float(pool[idx_map["hunger_slack"]]), 0.0)
        self.assertEqual(float(pool[idx_map["hunger_slack_endgame"]]), 0.0)  # fill=20/49 < 0.55
        self.assertGreaterEqual(float(pool[idx_map["hunger_slack_urgent"]]), 0.0)
        self.assertEqual(float(pool[idx_map["hunger_ramp"]]), 0.0)  # steps=10 << 0.55*budget
        self.assertEqual(float(pool[idx_map["board_odd"]]), 1.0)
        self.assertEqual(float(pool[idx_map["food_same_parity"]]), 1.0)
        self.assertEqual(float(pool[idx_map["tail_same_parity"]]), 1.0)
        # Right pocket has (5E, 4O) and next_idx=(3,2) is O -> cnt_opp=5 == cnt_same+1 -> 0 stranded
        self.assertEqual(float(pool[idx_map["tail_parity_imbal_forward"]]), 0.0)
        self.assertTrue(np.all(np.isfinite(pool)))

        # 1b. Odd checkerboard trap on 5x5: tail reachable (tail_blocked=0), yet tail component has 2E vs 1O
        # from E next_idx -> 1 cell physically stranded -> tail_parity_imbal_forward = 1 / 7.
        env_p = SnakeEnv(board_size=5)
        env_p.reset(return_obs=False)
        env_p.snake = [
            (1, 2), (2, 2), (2, 1), (1, 1), (1, 0), (2, 0),
            (3, 0), (4, 0), (4, 1), (3, 1), (3, 2), (4, 2),
            (4, 3), (3, 3), (2, 3), (2, 4), (1, 4), (1, 3),
        ]
        env_p.direction = 3  # LEFT -> fwd=(0,2)
        env_p.food = (4, 4)
        env_p.score = len(env_p.snake) - 3
        env_p._clear_observation_cache()
        pool_p = env_p.get_ppo_feature_pool()
        self.assertEqual(float(pool_p[idx_map["board_odd"]]), 1.0)
        self.assertEqual(float(pool_p[idx_map["food_same_parity"]]), 0.0)  # (1,2)=O vs (4,4)=E
        self.assertEqual(float(pool_p[idx_map["tail_same_parity"]]), 0.0)  # (1,2)=O vs (1,3)=E
        self.assertEqual(float(pool_p[idx_map["tail_blocked_forward"]]), 0.0)
        self.assertAlmostEqual(float(pool_p[idx_map["tail_parity_imbal_forward"]]), 1.0 / 7.0, places=4)
        self.assertEqual(float(pool_p[idx_map["tail_parity_imbal_right"]]), 1.0)  # collision -> 1.0

        # Even 6x6 board -> board_odd == 0.0
        env_even = SnakeEnv(board_size=6)
        env_even.reset(return_obs=False)
        self.assertEqual(float(env_even.get_ppo_feature_pool()[idx_map["board_odd"]]), 0.0)

        # 2. Custom schema extraction matches between single-env and Numba batch kernel
        import torch
        from snake_lab.ppo import PPOAgent, ParallelPPORunner

        custom_labels = build_ppo_signal_labels(
            base_labels=PPO_LEGACY_SIGNAL_LABELS,
            replace={
                "food_ahead": ("food_fwd_proj", "food_right_proj"),
                "food_left": (),
                "food_right": (),
                "food_behind": (),
                "pocket_split_forward": ("tail_comp_ratio_forward",),
                "pocket_split_left": ("tail_comp_ratio_left",),
                "pocket_split_right": ("tail_comp_ratio_right",),
            },
            remove=("endgame", "hunger_high", "hunger_critical"),
            add=("hunger_slack", "tail_food_same_comp_forward"),
        )
        c_agent = PPOAgent(signal_labels=custom_labels, device=torch.device("cpu"))
        c_runner = ParallelPPORunner(3, 10, board_sizes=(10, 10, 15), replay_env_count=0)
        c_runner.envs[0].load_state(env.export_state())
        b_states, _ = c_runner._fill_batch_obs_nhwc(c_agent)
        self.assertEqual(b_states.shape, (3, len(custom_labels)))
        self.assertEqual(c_runner._batch_risk_states.shape, (3, 34))
        self.assertTrue(np.allclose(b_states[0], env.get_ppo_signals(signal_labels=custom_labels), atol=1e-5))

        # 3. Precomputed Numba tdist agrees exactly with _evaluate_ppo_pre_step_risks
        from snake_lab.dqn import evaluate_pre_step_risks
        from snake_lab.ppo import _evaluate_ppo_pre_step_risks

        risks_arr = c_runner._batch_risk_states
        tds = c_runner._batch_tail_dists
        self.assertIsNotNone(tds)
        for bi, b_env in enumerate(c_runner.envs):
            for act in (0, 1, 2):
                self.assertEqual(
                    _evaluate_ppo_pre_step_risks(b_env, risks_arr[bi], act, precomputed_tail_dist=int(tds[bi])),
                    evaluate_pre_step_risks(b_env, risks_arr[bi], act),
                )

    def test_fast_o1_buffers_and_parallel_rhgrid_parity(self) -> None:
        from collections import deque
        import random
        import torch
        from snake_lab.ppo import PPOAgent, ParallelPPORunner

        # 1. _would_hit_self normal vs doubled tail + O(1) recent_heads eviction
        env = SnakeEnv(board_size=10, rng=random.Random(17))
        env.reset()
        env.snake = [(5, 2), (4, 2), (3, 2), (2, 2)]
        env.direction = 1  # RIGHT

        # Before eating: tail=(2, 2) is distinct from (3, 2)
        self.assertFalse(env._would_hit_self((2, 2), will_grow=False))
        self.assertTrue(env._would_hit_self((2, 2), will_grow=True))
        self.assertTrue(env._would_hit_self((4, 2), will_grow=False))

        # Doubled tail: occ[(2, 2)] == 2 -> moving onto tail is fatal even without growth,
        # and advancing one non-eating step decrements occ[(2, 2)] from 2 to 1.
        env.snake = [(5, 2), (4, 2), (3, 2), (2, 2), (2, 2)]
        env.direction = 1
        env.food = (0, 0)
        self.assertTrue(env._would_hit_self((2, 2), will_grow=False))
        _, _, done, _ = env.step(2)  # head -> (5, 3), pops one (2, 2)
        self.assertFalse(done)
        self.assertEqual(env.snake, [(5, 3), (5, 2), (4, 2), (3, 2), (2, 2)])
        self.assertFalse(env._would_hit_self((2, 2), will_grow=False))
        self.assertTrue(env._would_hit_self((3, 2), will_grow=False))

        env.snake = [(5, 2), (4, 2), (3, 2), (2, 2)]
        env.direction = 1  # RIGHT
        env.food = (5, 3)  # eaten on first step DOWN
        env.recent_heads = deque(maxlen=env.recent_heads.maxlen)
        score_before = env.score

        loop_moves = (
            2, 2, 2,     # down: (5,3), (5,4), (5,5)
            3, 3, 3,     # left: (4,5), (3,5), (2,5)
            0, 0, 0,     # up:   (2,4), (2,3), (2,2)
            1, 1, 1,     # right:(3,2), (4,2), (5,2)
        )
        for step_idx in range(28):
            act = loop_moves[step_idx % len(loop_moves)]
            _, _, done, _ = env.step(act)
            self.assertFalse(done)
            if step_idx == 0:
                self.assertEqual(len(env.snake), 5)
                self.assertEqual(env.score, score_before + 1)

            _, _, rh_grid = env._fast_batch_views()
            self.assertEqual(rh_grid.shape, (100,))
            for y in range(10):
                for x in range(10):
                    self.assertEqual(int(rh_grid[y * 10 + x]), env.recent_heads.count((x, y)))

            clone = SnakeEnv(board_size=10)
            clone.load_state(env.export_state())
            np.testing.assert_array_equal(env.get_egocentric_map(), clone.get_egocentric_map())
            np.testing.assert_array_equal(env.get_ppo_signals(), clone.get_ppo_signals())

        # External setter mutation must invalidate sync revision & buffers
        prev_rev = env._fast_sync_rev
        env.snake = [(1, 1), (1, 2), (1, 3)]
        env.tail_track = [(9, 9)]
        env.recent_heads = [(1, 1), (1, 1), (1, 2)]
        self.assertGreater(env._fast_sync_rev, prev_rev)
        s_xy, tt_xy, rh_grid = env._fast_batch_views()
        self.assertEqual(tuple(map(tuple, s_xy.tolist())), ((1, 1), (1, 2), (1, 3)))
        self.assertEqual(tuple(map(tuple, tt_xy.tolist())), ((9, 9),))
        self.assertEqual(int(rh_grid[1 * 10 + 1]), 2)
        self.assertEqual(int(rh_grid[2 * 10 + 1]), 1)

        # 2. Mixed-board ParallelPPORunner fast rhgrid parity + slot cache invalidation
        torch.manual_seed(11)
        agent = PPOAgent(num_envs=3, gru_dim=32)
        runner = ParallelPPORunner(
            num_envs=3,
            board_size=10,
            board_sizes=(10, 14, 20),
            replay_env_count=0,
            gru_dim=32,
        )
        runner.reset_all()
        for step_idx in range(6):
            states, maps_nhwc = runner._fill_batch_obs_nhwc(agent)
            risks = runner._batch_risk_states
            self.assertIsNotNone(risks)
            for bi, b_env in enumerate(runner.envs):
                np.testing.assert_array_equal(states[bi], b_env.get_ppo_signals())
                np.testing.assert_array_equal(maps_nhwc[bi], b_env.get_egocentric_map().transpose(1, 2, 0))
                np.testing.assert_array_equal(risks[bi], b_env.get_extra_signals())
            for bi, b_env in enumerate(runner.envs):
                # Place food right ahead on iteration 2 to cover apple growth in batch runner
                if step_idx == 2:
                    hx, hy = b_env.snake[0]
                    # relative action 0 = straight along current direction
                    vx, vy = ((0, -1), (1, 0), (0, 1), (-1, 0))[b_env.direction]
                    cand = (hx + vx, hy + vy)
                    if 0 <= cand[0] < b_env.board_size and 0 <= cand[1] < b_env.board_size and cand not in b_env.snake:
                        b_env.food = cand
                abs_dir = relative_to_absolute(b_env.direction, 0)
                _, _, done, _ = b_env.step(abs_dir)
                if done:
                    b_env.reset()
                    runner.prev_actions[bi] = -1
                else:
                    runner.prev_actions[bi] = 0

        # Mutate slot 1 externally (same snake length, different positions) and check cache invalidation
        runner.envs[1].snake = [(2, 2), (2, 3), (2, 4)]
        runner.envs[1].recent_heads = [(2, 2), (2, 2), (2, 2)]
        runner.prev_actions[1] = runner.envs[1].last_relative_action
        states_mut, maps_mut = runner._fill_batch_obs_nhwc(agent)
        np.testing.assert_array_equal(states_mut[1], runner.envs[1].get_ppo_signals())
        np.testing.assert_array_equal(maps_mut[1], runner.envs[1].get_egocentric_map().transpose(1, 2, 0))

    def test_eval_ppo_batch_determinism(self) -> None:
        import torch
        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        import eval_ppo
        from snake_lab.ppo import PPOAgent, PPO_EMA_MIN_UPDATES

        torch.manual_seed(123)
        agent = PPOAgent(num_envs=4, gru_dim=32)

        for use_ema in (False, True):
            if use_ema:
                agent.ema_policy_state = {
                    k: v.detach().clone() for k, v in agent.online_net.state_dict().items()
                }
                agent.ema_updates = PPO_EMA_MIN_UPDATES
                agent.sync_inference_net()
            else:
                agent.ema_policy_state = None
                agent.ema_updates = 0

            res_seq = eval_ppo.evaluate_ppo(
                agent,
                episodes=6,
                board_size=8,
                seed=2026,
                diagnose_failures=True,
                batch_size=1,
            )
            res_batched = eval_ppo.evaluate_ppo(
                agent,
                episodes=6,
                board_size=8,
                seed=2026,
                diagnose_failures=True,
                batch_size=4,
            )
            self.assertLess(res_seq["victories"], 6)
            for key in ("victories", "win_rate_pct", "avg_score", "avg_steps", "reasons", "failure_classes", "failure_samples"):
                self.assertEqual(res_seq[key], res_batched[key])

    def test_normalize_torch_device_and_runner_h_states(self) -> None:
        from unittest.mock import patch
        import torch
        from snake_lab.ppo import PPOAgent, ParallelPPORunner, _normalize_torch_device

        self.assertEqual(_normalize_torch_device(None), torch.device("cpu"))
        self.assertEqual(_normalize_torch_device("cpu"), torch.device("cpu"))
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.current_device", return_value=2):
            self.assertEqual(_normalize_torch_device(torch.device("cuda")), torch.device("cuda", 2))
            self.assertEqual(_normalize_torch_device("cuda"), torch.device("cuda", 2))
            self.assertEqual(_normalize_torch_device(torch.device("cuda", 1)), torch.device("cuda", 1))

        torch.manual_seed(77)
        agent = PPOAgent(num_envs=2, gru_dim=32, device="cpu")
        runner = ParallelPPORunner(num_envs=2, board_size=8, replay_env_count=0, gru_dim=32)

        runner.step_alive(agent)
        h_after_step1 = runner.h_states.detach().clone()
        self.assertGreater(float(h_after_step1.abs().max().item()), 1e-5)

        runner.step_alive(agent)
        h_after_step2 = runner.h_states.detach().clone()
        self.assertFalse(torch.allclose(h_after_step1, h_after_step2))

        # Check prev_dones selectively zeroes slot 0 while preserving slot 1's recurrent h_in
        runner.h_states.copy_(h_after_step1)
        runner.prev_dones = [1.0, 0.0]
        agent_ref = PPOAgent(num_envs=2, gru_dim=32, device="cpu")
        agent_ref.online_net.load_state_dict(agent.online_net.state_dict())
        runner_ref = ParallelPPORunner(num_envs=2, board_size=8, replay_env_count=0, gru_dim=32)
        for i in range(2):
            runner_ref.envs[i].load_state(runner.envs[i].export_fast_snapshot())
            runner_ref.prev_actions[i] = runner.prev_actions[i]
        runner_ref.prev_dones = [0.0, 0.0]
        runner_ref.h_states[:, 0, :].zero_()
        runner_ref.h_states[:, 1, :].copy_(h_after_step1[:, 1, :])

        with torch.no_grad():
            s_a, m_a = runner._fill_batch_obs_nhwc(agent)
            s_b, m_b = runner_ref._fill_batch_obs_nhwc(agent_ref)
            np.testing.assert_allclose(s_a, s_b, atol=1e-6)
            h_in_a = runner.h_states.clone()
            h_in_a[:, 0, :].zero_()
            _, _, h_next_a = agent.online_net.forward_step(
                torch.from_numpy(s_a),
                torch.from_numpy(m_a).permute(0, 3, 1, 2),
                h_in_a,
            )
            _, _, h_next_b = agent_ref.online_net.forward_step(
                torch.from_numpy(s_b),
                torch.from_numpy(m_b).permute(0, 3, 1, 2),
                runner_ref.h_states,
            )
            self.assertTrue(torch.allclose(h_next_a, h_next_b, atol=1e-6))

    def test_ppo_showcase_snapshot_and_failure_replay_prev_action(self) -> None:
        import torch
        from snake_lab.ppo import PPOAgent, ParallelPPORunner, mine_greedy_failures_ponr

        torch.manual_seed(99)
        agent = PPOAgent(num_envs=4, gru_dim=32, device="cpu")
        env = SnakeEnv(board_size=8)
        env.reset()
        sig = env.get_ppo_signals()
        ego = env.get_egocentric_map()
        act, _, _, _ = agent.select_showcase_action(sig, ego_map=ego)
        self.assertGreater(float(agent._showcase_h.abs().max().item()), 1e-5)

        h_before_snap = agent._showcase_h.detach().clone()
        acts = agent.snapshot(sig, ego, use_inference_net=True)
        self.assertIn("output", acts)
        self.assertIn("value", acts)
        self.assertTrue(torch.allclose(agent._showcase_h, h_before_snap))

        agent.reset_showcase_state()
        self.assertEqual(float(agent._showcase_h.abs().max().item()), 0.0)

        # Verify Failure-Replay snapshot preserves last_relative_action -> runner.prev_actions
        env.step(relative_to_absolute(env.direction, 1), return_obs=False)
        self.assertEqual(env.last_relative_action, 1)
        snap = env.export_fast_snapshot()

        runner = ParallelPPORunner(num_envs=4, board_size=8, replay_env_count=1, gru_dim=32)
        runner.failure_buffers_by_board[8].append({"state": snap, "fill": 0.5, "fails": 0})
        runner._reset_env_slot(runner.num_envs - 1, active_replay_count=1)
        self.assertEqual(runner.envs[-1].last_relative_action, 1)
        self.assertEqual(runner.prev_actions[-1], 1)

        mine_res = mine_greedy_failures_ponr(
            agent,
            runner,
            board_size=6,
            episodes=2,
            batch_envs=2,
            mine_seed=1234,
        )
        self.assertEqual(mine_res["episodes"], 2)
        self.assertFalse(mine_res["aborted"])

    def test_bugfix_regressions_bfs_ego_fast_ok_starvation_and_tail_close(self) -> None:
        from collections import deque
        from snake_lab.config import hunger_budget_for

        ppo_idx = {name: i for i, name in enumerate(PPO_SIGNAL_LABELS)}
        pool_idx = {name: i for i, name in enumerate(ALL_PPO_FEATURE_LABELS)}

        # 1. Bug #1 (all_empty_reachable): head surrounded by body/walls (0 empty neighbors),
        #    while isolated empty cells {(4,3), (4,4)} form 1 component -> ego ch3 (reachable) must be 0 there!
        env1 = SnakeEnv(board_size=5)
        env1.reset(return_obs=False)
        body1 = [
            (0, 0), (1, 0), (2, 0), (3, 0), (4, 0),
            (4, 1), (4, 2), (3, 2), (3, 1), (2, 1), (1, 1),
            (0, 1), (0, 2), (1, 2), (2, 2), (2, 3), (3, 3),
            (3, 4), (2, 4), (1, 4), (0, 4), (0, 3), (1, 3),
        ]
        env1.snake = body1
        env1.direction = 1  # RIGHT
        env1.food = (4, 4)
        env1.score = len(body1) - 3
        env1._clear_observation_cache()
        sig1 = env1.get_extra_signals()
        ego1 = env1.get_egocentric_map()
        self.assertEqual(float(sig1[GLOBAL_SIGNAL_LABELS.index("food_reachable")]), 0.0)
        self.assertEqual(float(ego1[3].sum()), 0.0)
        center = PPO_MAP_SIZE // 2
        # Facing RIGHT (dir=1): food at (4,4) -> dx=4 (fwd=4 -> row=center-4), dy=4 (rgt=4 -> col=center+4)
        self.assertEqual(float(ego1[2, center - 4, center + 4]), 1.0)
        self.assertEqual(float(ego1[3, center - 4, center + 4]), 0.0)

        # 2. Bug #2 (fast_ok): stepping onto tail when new tail has 0 empty neighbors (touches only new head)
        #    must yield tail_comp_ratio = 1 / free_cells, tail_food_same_comp = 0.0, tail_parity_imbal = 0.0
        env2 = SnakeEnv(board_size=10)
        env2.reset(return_obs=False)
        env2.snake = [
            (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8),
            (7, 9), (6, 9), (5, 9), (4, 9), (3, 9), (2, 9), (1, 9), (0, 9), (0, 8),
        ]
        env2.direction = 3  # LEFT -> forward is (0, 8) == tail; new tail is (0, 9) walled in corner!
        env2.food = (1, 1)
        env2.score = len(env2.snake) - 3
        env2._clear_observation_cache()
        pool2 = env2.get_ppo_feature_pool()
        free2 = 100 - len(env2.snake)
        self.assertEqual(float(pool2[pool_idx["tail_blocked_forward"]]), 0.0)
        self.assertAlmostEqual(float(pool2[pool_idx["tail_comp_ratio_forward"]]), 1.0 / float(free2), places=5)
        self.assertEqual(float(pool2[pool_idx["tail_food_same_comp_forward"]]), 0.0)
        self.assertEqual(float(pool2[pool_idx["tail_parity_imbal_forward"]]), 0.0)
        self.assertAlmostEqual(float(pool2[pool_idx["largest_comp_ratio_forward"]]), 1.0, places=5)

        # 3. Bug #4 (starvation on apple): stepping onto apple at steps_without_food == hunger_limit eats it!
        env3 = SnakeEnv(board_size=10)
        env3.reset(return_obs=False)
        env3.snake = [(5, 5), (4, 5), (3, 5)]
        env3.direction = 1
        env3.food = (6, 5)
        env3.score = 0
        h_lim = int(hunger_budget_for(0, 10))
        env3.steps_without_food = h_lim
        _, rew3, done3, info3 = env3.step(1, return_obs=False)
        self.assertFalse(done3)
        self.assertEqual(info3["reason"], "apple")
        self.assertEqual(rew3, APPLE_REWARD)
        self.assertEqual(env3.score, 1)
        self.assertEqual(env3.steps_without_food, 0)

        # 4. Bug #5 (tail_close tie symmetry & env helper parity):
        #    head=(3,3) facing UP (dir=0), tail=(4,2) (dist=2 via BOTH (3,2) [forward] and (4,3) [right]),
        #    left=(2,3) is safe & tb=0 alternative, and both (3,2) and (4,3) are in tail_track -> BOTH get tc=1.0!
        env4 = SnakeEnv(board_size=8)
        env4.reset(return_obs=False)
        env4.snake = [(3, 3), (3, 4), (4, 4), (5, 4), (5, 3), (5, 2), (4, 2)]
        env4.direction = 0  # UP: fwd=(3,2), left=(2,3), right=(4,3)
        env4.food = (0, 0)
        env4.tail_track = deque([(3, 2), (4, 3)], maxlen=4)
        env4._clear_observation_cache()
        sig4 = env4.get_extra_signals()
        tc_base = GLOBAL_SIGNAL_LABELS.index("tail_close_forward")
        self.assertEqual(float(sig4[tc_base + 0]), 1.0)  # forward
        self.assertEqual(float(sig4[tc_base + 1]), 0.0)  # left (safe alt)
        self.assertEqual(float(sig4[tc_base + 2]), 1.0)  # right (tied shortest path!)
        for a in (0, 1, 2):
            self.assertEqual(env4._is_tail_close_after_relative_action(a), float(sig4[tc_base + a]))


if __name__ == "__main__":
    unittest.main()
