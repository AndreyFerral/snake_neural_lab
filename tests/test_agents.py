from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snake_lab.config import (
    APPLE_REWARD,
    APPLE_STEP_START_IDX,
    DANGER_START_IDX,
    GLOBAL_SIGNAL_LABELS,
    HUNGER_CRITICAL_IDX,
    PPO_LEGACY_SIGNAL_LABELS,
    PPO_MAP_CHANNELS,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
    PPO_VICTORY_EXTRA_BONUS,
    TAIL_BLOCKED_START_IDX,
    TAIL_LOSS_PENALTY,
    build_ppo_signal_labels,
)
from snake_lab.dqn import (
    DQNAgent,
    apply_step_risk_shaping,
    compute_dqn_priority_scale,
    evaluate_pre_step_risks,
    filter_dqn_random_action,
)
from snake_lab.ppo import (
    PPOAgent,
    PPO_EARLY_C3_START_UPDATES,
    PPO_POLISH_ENT_START,
    PPO_POLISH_LOGIT_CAP_COEF,
    PPO_POLISH_LOGIT_HALF_CAP,
    PPO_POLISH_LR_START,
    PPO_POLISH_MIN_FILL,
    PPO_SPLIT_APPLE_LOCK_PENALTY,
    PPO_USE_SYMLOG_CRITIC,
    ParallelPPORunner,
    build_multiboard_layout,
    compute_endgame_tb0_logit_cap_loss,
    compute_ppo_v2_shaped_reward,
    detect_endgame_split_apple_fork,
    format_multiboard_summary,
    symexp_np,
    symexp_torch,
    symlog_torch,
)
from snake_lab.env import SnakeEnv


class TestAgents(unittest.TestCase):
    def test_dqn_sumtree_permanent_buffer_and_optimize(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        agent = DQNAgent(device=torch.device("cpu"), batch_size=16)
        s = np.zeros(agent.global_signal_count, dtype=np.float32)

        for i in range(40):
            scale = 4.0 if i % 10 == 0 else (3.0 if i % 7 == 0 else 1.0)
            agent.remember(s, i % 3, float(i % 4), s, i % 15 == 0, priority_scale=scale)

        self.assertEqual(len(agent.replay_buffer), 40)
        self.assertGreater(agent.replay_buffer._perm_size, 0)
        self.assertGreater(float(agent.replay_buffer._perm_tree[1]), 0.0)
        self.assertLess(agent.replay_buffer.max_priority, 100.0)
        _, _, _, _, _, indices, weights, _, _ = agent.replay_buffer.sample(24)
        self.assertTrue(np.any(indices < 0))
        self.assertTrue(np.all(np.isfinite(weights)))
        loss = agent.optimize()
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))

        # NumPy fast path in select_action must match QNetwork.forward within 1e-5 even after weight changes
        probe = np.linspace(-0.5, 0.7, agent.global_signal_count, dtype=np.float32)
        with torch.no_grad():
            agent.online_net.hidden1_layer.weight.add_(0.05)
            ref_q = agent.online_net(torch.from_numpy(probe).unsqueeze(0)).squeeze(0).numpy()
        act, fast_q, was_rand, greedy = agent.select_action(probe, training=False)
        self.assertFalse(was_rand)
        self.assertEqual(act, greedy)
        self.assertEqual(greedy, int(np.argmax(ref_q)))
        self.assertTrue(np.allclose(fast_q, ref_q, atol=1e-5, rtol=1e-5))

    def test_replay_buffer_no_exponential_priority_explosion(self) -> None:
        agent = DQNAgent(device=torch.device("cpu"))
        s = np.zeros(agent.global_signal_count, dtype=np.float32)
        for _ in range(100):
            agent.remember(s, 0, -35.0, s, True, priority_scale=5.0)
        self.assertLess(agent.replay_buffer.max_priority, 10.0)

    def test_dqn_checkpoint_round_trip_float16_and_float32(self) -> None:
        agent = DQNAgent(device=torch.device("cpu"))
        with torch.no_grad():
            agent.online_net.hidden1_layer.weight.fill_(0.25)
        ckpt = agent.export_checkpoint()
        self.assertEqual(ckpt["online_net"]["hidden1_layer.weight"].dtype, torch.float32)

        # Simulate legacy float16 checkpoint
        legacy_ckpt = {
            "online_net": {k: v.to(torch.float16) for k, v in ckpt["online_net"].items()},
            "target_net": {k: v.to(torch.float16) for k, v in ckpt["target_net"].items()},
            "optimizer": ckpt["optimizer"],
        }
        restored = DQNAgent(device=torch.device("cpu"))
        restored.import_checkpoint(legacy_ckpt)
        self.assertAlmostEqual(float(restored.online_net.hidden1_layer.weight[0, 0].detach()), 0.25, places=3)

    def test_ppo_map_agent_action_mask_optimize_and_checkpoint(self) -> None:
        torch.manual_seed(7)
        np.random.seed(7)
        agent = PPOAgent(
            device=torch.device("cpu"),
            num_envs=2,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=2,
            epochs=2,
        )
        sig = np.zeros(agent.global_signal_count, dtype=np.float32)
        sig[DANGER_START_IDX + 0] = 1.0
        sig[DANGER_START_IDX + 1] = 1.0  # only right (2) is safe
        ego = np.zeros((PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE), dtype=np.float32)

        for _ in range(10):
            act, probs, _, greedy = agent.select_action(sig, ego_map=ego, training=True)
            self.assertEqual(act, 2)
            self.assertEqual(greedy, 2)
            self.assertAlmostEqual(float(probs[0]), 0.0, places=4)
            self.assertAlmostEqual(float(probs[1]), 0.0, places=4)
            self.assertAlmostEqual(float(probs[2]), 1.0, places=4)

        runner = ParallelPPORunner(2, 10, env_factory=SnakeEnv, gru_dim=agent.gru_dim)
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 1)
        self.assertTrue(np.isfinite(agent.last_loss))

        with torch.no_grad():
            agent.online_net.fuse[0].weight.fill_(0.15)
            agent.online_net.critic[0].weight.fill_(-0.25)
        self.assertEqual(agent.global_signal_count, len(PPO_SIGNAL_LABELS))
        snap = agent.snapshot(sig, ego_map=ego)
        self.assertIn("critic_hidden2", snap)
        self.assertEqual(snap["hidden1"].shape[0], agent.online_net.hidden1_size)
        self.assertEqual(snap["hidden2"].shape[0], agent.online_net.hidden2_size)

        ckpt = agent.export_checkpoint()
        self.assertEqual(ckpt["arch"], "PPO-v2-MinGRU")
        self.assertEqual(agent.param_count(), 86264)
        restored = PPOAgent(device=torch.device("cpu"), num_envs=2, rollout_steps=8)
        restored.import_checkpoint(ckpt)
        self.assertEqual(restored.total_updates, agent.total_updates)
        self.assertAlmostEqual(float(restored.online_net.fuse[0].weight[0, 0].detach()), 0.15, places=4)
        self.assertAlmostEqual(float(restored.online_net.critic[0].weight[0, 0].detach()), -0.25, places=4)

    def test_ppo_kl_early_stop_unbiased_logits_and_best_snapshot_protection(self) -> None:
        torch.manual_seed(11)
        np.random.seed(11)
        agent = PPOAgent(
            device=torch.device("cpu"),
            num_envs=2,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=1,
            epochs=6,
            lr=0.05,
            target_kl=0.001,
        )
        # Pure unbiased policy logits: tail_blocked does NOT shift logits externally
        with torch.no_grad():
            agent.online_net.actor[2].weight.zero_()
            agent.online_net.actor[2].bias.zero_()
        sig = np.zeros(agent.global_signal_count, dtype=np.float32)
        sig[TAIL_BLOCKED_START_IDX + 0] = 1.0  # forward tail_blocked; left & right OK
        ego = np.zeros((PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE), dtype=np.float32)
        _, probs, _, _ = agent.select_action(sig, ego_map=ego, training=False)
        self.assertAlmostEqual(float(probs[0]), float(probs[1]), places=5)
        self.assertAlmostEqual(float(probs[1]), float(probs[2]), places=5)
        # Lethal danger masking still suppresses deadly actions cleanly
        sig[DANGER_START_IDX + 0] = 1.0
        _, probs_masked, _, _ = agent.select_action(sig, ego_map=ego, training=False)
        self.assertLess(float(probs_masked[0]), 1e-6)
        self.assertAlmostEqual(float(probs_masked[1]), 0.5, places=4)

        # Large lr + tight target_kl should trigger KL early stopping cleanly
        runner = ParallelPPORunner(2, 10, env_factory=SnakeEnv, gru_dim=agent.gru_dim)
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 1)
        self.assertGreaterEqual(agent.kl_early_stops, 1)
        self.assertTrue(np.isfinite(agent.last_approx_kl))

        # Best policy snapshot & soft rollback on sustained degradation
        with torch.no_grad():
            agent.online_net.actor[0].weight.fill_(0.42)
        for _ in range(agent.best_min_episodes):
            agent.record_full_episode(40, "body_collision")
        self.assertIsNotNone(agent.best_policy_state)
        self.assertAlmostEqual(agent.best_avg_score, 40.0, places=3)

        # Corrupt policy weights and feed low episode scores to trigger soft restore
        with torch.no_grad():
            agent.online_net.actor[0].weight.fill_(-0.99)
        for _ in range(35):
            agent.record_full_episode(5, "wall_collision")
        self.assertGreaterEqual(agent.restores_from_best, 1)
        self.assertAlmostEqual(float(agent.online_net.actor[0].weight[0, 0].detach()), 0.42, places=4)

        # Best policy snapshot survives checkpoint round-trip
        ckpt = agent.export_checkpoint()
        self.assertIn("best_policy_net", ckpt)
        restored = PPOAgent(device=torch.device("cpu"))
        restored.import_checkpoint(ckpt)
        self.assertIsNotNone(restored.best_policy_state)
        self.assertAlmostEqual(restored.best_avg_score, 40.0, places=3)

    def test_parallel_ppo_runner_failure_replay_and_honest_stats(self) -> None:
        torch.manual_seed(3)
        np.random.seed(3)
        agent = PPOAgent(device=torch.device("cpu"), num_envs=4, rollout_steps=64)
        runner = ParallelPPORunner(
            4,
            10,
            env_factory=SnakeEnv,
            replay_env_count=1,
            failure_min_score=25,
            failure_snapshot_interval=2,
            failure_rewind_target=4,
        )
        # Seed env 0 with score >= 25 and several snapshots, then force imminent wall collision
        env0 = runner.envs[0]
        env0.reset()
        env0.score = 30
        env0.step_count = 10
        env0.snake = [(5, 5), (4, 5), (3, 5)]
        env0.direction = 1
        env0.food = (0, 0)
        env0._clear_observation_cache()
        runner._state_snapshots[0].append((10, env0.export_state()))
        # Move env0 into a doomed position (all 3 moves blocked: wall, wall, non-tail body) at step 22
        env0.step_count = 22
        env0.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
        env0.direction = 1
        env0.food = (0, 9)
        env0._clear_observation_cache()

        completed = runner.step_alive(agent)
        honest_indices = [c["index"] for c in completed]
        self.assertIn(0, honest_indices)
        self.assertEqual(len(runner.failure_replay_buffer), 1)

        # Force replay slot (index 3) to finish its initial game and load from failure buffer
        env3 = runner.envs[3]
        env3.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
        env3.direction = 1
        env3.food = (0, 9)
        env3._clear_observation_cache()
        runner.step_alive(agent)
        self.assertTrue(runner.is_replay_env[3])

        # Now kill the replay episode on slot 3: it must NOT appear in `completed`
        env3.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
        env3.direction = 1
        env3.food = (0, 9)
        env3._clear_observation_cache()
        completed_after = runner.step_alive(agent)
        self.assertNotIn(3, [c["index"] for c in completed_after])
        self.assertGreaterEqual(runner.failure_replays_completed, 1)

        # Board size change / reset_all clears failure replay buffer
        runner.reset_all(board_size=15)
        self.assertEqual(len(runner.failure_replay_buffer), 0)
        self.assertEqual(len(runner.endgame_failure_buffer), 0)
        self.assertFalse(any(runner.is_replay_env))

    def test_ppo_board_switch_ema_and_endgame_failure_replay(self) -> None:
        agent = PPOAgent(device=torch.device("cpu"))
        self.assertFalse(hasattr(agent, "effective_tail_bias"))
        self.assertFalse(hasattr(agent, "tail_blocked_logit_bias"))

        # Board size switch adapts LR/entropy on unseen larger map and preserves per-board fill
        agent.total_updates = 600
        for _ in range(agent.best_min_episodes):
            agent.record_full_episode(90, "body_collision", board_size=10)
        self.assertGreater(agent.best_fill_by_board.get(10, 0.0), 0.90)
        ent_before_switch = agent._current_ent_coef()

        agent.on_board_size_changed(15)
        self.assertAlmostEqual(agent._board_adapt_boost, 1.0, places=4)
        self.assertEqual(agent._critic_warmup_updates, 6)
        self.assertLessEqual(agent._current_lr(), 1.31e-4)
        self.assertLessEqual(agent._current_ent_coef(), max(ent_before_switch, 0.0031))

        for _ in range(agent.best_min_episodes):
            agent.record_full_episode(150, "starvation", board_size=15)
        self.assertGreater(agent.best_fill_by_board.get(15, 0.0), 0.60)
        ckpt = agent.export_checkpoint()
        restored = PPOAgent(device=torch.device("cpu"))
        restored.import_checkpoint(ckpt)
        self.assertAlmostEqual(restored.best_fill_by_board.get(15, 0.0), agent.best_fill_by_board[15], places=4)

        # SWA->EMA averaging activates once fill >= 0.90, feeds inference_net, round-trips, and resets on board switch
        ema_agent = PPOAgent(device=torch.device("cpu"))
        ema_agent.best_fill_ratio = 0.95
        with torch.no_grad():
            ema_agent.online_net.actor[2].weight.fill_(1.0)
        for _ in range(4):
            ema_agent._update_ema_policy()
        with torch.no_grad():
            ema_agent.online_net.actor[2].weight.fill_(3.0)
        for _ in range(4):
            ema_agent._update_ema_policy()
        ema_agent.sync_inference_net()
        self.assertTrue(ema_agent.ema_active)
        self.assertEqual(ema_agent.ema_updates, 8)
        # Running SWA mean of four 1.0s and four 3.0s is exactly 2.0
        self.assertAlmostEqual(float(ema_agent.inference_net.actor[2].weight[0, 0].detach()), 2.0, places=4)
        ema_ckpt = ema_agent.export_checkpoint()
        ema_restored = PPOAgent(device=torch.device("cpu"))
        ema_restored.import_checkpoint(ema_ckpt)
        self.assertTrue(ema_restored.ema_active)
        self.assertEqual(ema_restored.ema_updates, 8)
        self.assertAlmostEqual(float(ema_restored.inference_net.actor[2].weight[0, 0].detach()), 2.0, places=4)
        ema_restored.on_board_size_changed(20)
        self.assertFalse(ema_restored.ema_active)
        self.assertEqual(ema_restored.ema_updates, 0)

        # Gen-2 M-fast defaults & polish_mode schedule transition
        batch_agent = PPOAgent(device=torch.device("cpu"))
        self.assertEqual(batch_agent.num_envs, 32)
        self.assertEqual(batch_agent.online_net.hidden1_size, 96)
        self.assertEqual(batch_agent.online_net.hidden2_size, 48)
        self.assertEqual(batch_agent.effective_rollout_steps(), 64)
        batch_agent.polish_mode = True
        batch_agent.polish_updates = 0
        self.assertAlmostEqual(batch_agent._current_lr(), PPO_POLISH_LR_START, places=7)
        self.assertAlmostEqual(batch_agent._current_clip_coef(), 0.12, places=4)

        # Anti-drift: Quality-Gated EMA freezes on drop > 3.5%, and tight endgame rollback fires on -7.5% drop
        drift_agent = PPOAgent(device=torch.device("cpu"))
        for _ in range(drift_agent.best_min_episodes):
            drift_agent.record_full_episode(95, "body_collision", board_size=10)
        self.assertGreaterEqual(drift_agent.best_fill_ratio, 0.97)
        with torch.no_grad():
            drift_agent.online_net.actor[2].weight.fill_(1.0)
        for _ in range(6):
            drift_agent._update_ema_policy()
        ema_before = float(drift_agent.ema_policy_state["actor.2.weight"][0, 0].detach())
        # Simulate degradation (score 85 -> fill 0.88 vs best 0.98 -> drop 0.10 > 0.035 & > 0.075)
        with torch.no_grad():
            drift_agent.online_net.actor[2].weight.fill_(-5.0)
        for _ in range(drift_agent.best_min_episodes):
            drift_agent.record_full_episode(85, "body_collision", board_size=10)
        # EMA must stay frozen while degraded
        drift_agent._update_ema_policy()
        self.assertAlmostEqual(float(drift_agent.ema_policy_state["actor.2.weight"][0, 0].detach()), ema_before, places=4)
        # Sustained endgame drift triggers rollback without waiting for score 67
        for _ in range(48):
            drift_agent.record_full_episode(85, "body_collision", board_size=10)
        self.assertGreaterEqual(drift_agent.restores_from_best, 1)
        self.assertGreater(drift_agent._post_restore_cooldown, 0)

        # Ceiling refresh: once best_fill_ratio == 1.0, best_policy_updates still refreshes after >= 50 updates
        ceil_agent = PPOAgent(device=torch.device("cpu"))
        ceil_agent.total_updates = 100
        for _ in range(ceil_agent.best_min_episodes):
            ceil_agent.record_full_episode(97, "victory", board_size=10)
        self.assertEqual(ceil_agent.best_fill_ratio, 1.0)
        self.assertEqual(ceil_agent.best_policy_updates, 100)
        ceil_agent.total_updates = 160
        refreshed = ceil_agent.record_full_episode(97, "victory", board_size=10)
        self.assertTrue(refreshed)
        self.assertEqual(ceil_agent.best_policy_updates, 160)

        # Two-tier endgame failure replay + stale pruning after 6 failures
        runner = ParallelPPORunner(4, 10, env_factory=SnakeEnv, replay_env_count=1, failure_min_score=25)
        env0 = runner.envs[0]
        env0.reset()
        env0.score = 82
        env0.step_count = 10
        env0.snake = [(5, 5), (4, 5), (3, 5)]
        env0.direction = 1
        env0.food = (0, 0)
        env0._clear_observation_cache()
        runner._state_snapshots[0].append((10, env0.export_state()))
        env0.step_count = 25
        env0.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
        env0.direction = 1
        env0.food = (0, 9)
        env0._clear_observation_cache()
        runner.step_alive(agent)
        self.assertEqual(len(runner.endgame_failure_buffer), 1)
        entry = runner.endgame_failure_buffer[0]
        entry["fails"] = 5
        runner.is_replay_env[3] = True
        runner._active_replay_entry[3] = entry
        env3 = runner.envs[3]
        env3.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
        env3.direction = 1
        env3.food = (0, 9)
        env3._clear_observation_cache()
        runner.step_alive(agent)
        self.assertEqual(len(runner.endgame_failure_buffer), 0)

    def test_ppo_multiboard_layout_and_runner(self) -> None:
        torch.manual_seed(17)
        np.random.seed(17)
        lay10 = build_multiboard_layout(10, 16)
        self.assertEqual(len(lay10), 16)
        self.assertEqual(lay10[0], 10)
        self.assertEqual(lay10[-1], 10)
        self.assertEqual(format_multiboard_summary(lay10, primary_board=10), "8×10 + 4×15 + 4×20")

        lay15 = build_multiboard_layout(15, 16)
        self.assertEqual(lay15[0], 15)
        self.assertEqual(lay15[-1], 15)
        self.assertEqual(format_multiboard_summary(lay15, primary_board=15), "8×15 + 5×10 + 3×20")

        lay20 = build_multiboard_layout(20, 16)
        self.assertEqual(lay20[0], 20)
        self.assertEqual(lay20[-1], 20)
        self.assertEqual(format_multiboard_summary(lay20, primary_board=20), "7×20 + 6×10 + 3×15")

        lay25 = build_multiboard_layout(25, 16)
        self.assertEqual(lay25[0], 25)
        self.assertEqual(lay25[-1], 25)
        self.assertEqual(format_multiboard_summary(lay25, primary_board=25), "6×25 + 6×10 + 2×15 + 2×20")

        lay32 = build_multiboard_layout(10, 32)
        self.assertEqual(format_multiboard_summary(lay32, primary_board=10), "16×10 + 8×15 + 8×20")

        # ParallelPPORunner runs mixed board sizes & optimizes cleanly with per-board failure buffers
        mb_slots = build_multiboard_layout(10, 8)
        agent = PPOAgent(device=torch.device("cpu"), num_envs=8, rollout_steps=6, chunk_len=3, minibatch_chunks=4, epochs=2)
        runner = ParallelPPORunner(8, 10, board_sizes=mb_slots, env_factory=SnakeEnv, gru_dim=agent.gru_dim)
        self.assertTrue(runner.is_multiboard)
        self.assertEqual([int(env.board_size) for env in runner.envs], list(mb_slots))
        self.assertEqual(set(runner.failure_buffers_by_board.keys()), set(mb_slots))
        for _ in range(7):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 1)
        self.assertTrue(np.isfinite(agent.last_loss))

    def test_ppo_v2_step_vs_seq_2a_shaping_fix2_and_suppressed_snapshots(self) -> None:
        # 1. step-vs-seq equivalence across episode reset boundaries
        torch.manual_seed(21)
        agent = PPOAgent(device=torch.device("cpu"))
        net = agent.online_net
        net.eval()
        T, B = 10, 4
        sig_tb = torch.randn(T, B, agent.global_signal_count)
        map_tb = torch.randn(T, B, agent.map_channels, agent.map_size, agent.map_size)
        prev_dones = torch.zeros(T, B)
        prev_dones[3, 1] = 1.0
        prev_dones[6, 0] = 1.0
        prev_dones[6, 2] = 1.0
        h0 = torch.randn(1, B, agent.gru_dim)
        with torch.no_grad():
            seq_l, seq_v, seq_h = net.forward_seq(sig_tb, map_tb, h0.clone(), prev_dones)
            h_cur = h0.clone()
            step_ls, step_vs = [], []
            for t in range(T):
                h_cur = h_cur * (1.0 - prev_dones[t]).view(1, B, 1)
                lt, vt, h_cur = net.forward_step(sig_tb[t], map_tb[t], h_cur)
                step_ls.append(lt)
                step_vs.append(vt)
        self.assertLess(float((seq_l - torch.stack(step_ls)).abs().max()), 1e-5)
        self.assertLess(float((seq_v - torch.stack(step_vs)).abs().max()), 1e-5)
        self.assertLess(float((seq_h - h_cur).abs().max()), 1e-5)

        # Verify fast NHWC sequence path + associative scan backward parity vs step loop
        net_step = type(net)(resblocks=net.resblocks, gru_dim=net.gru_dim)
        net_step.load_state_dict(net.state_dict())
        net.zero_grad(set_to_none=True)
        net_step.zero_grad(set_to_none=True)
        sig_ml = sig_tb.transpose(0, 1).contiguous()
        map_ml_nhwc = map_tb.transpose(0, 1).permute(0, 1, 3, 4, 2).contiguous()
        fast_l, fast_v, fast_h = net._forward_seq_nhwc_ml_to_lm(sig_ml, map_ml_nhwc, h0.clone(), prev_dones, has_done=True)
        self.assertLess(float((fast_l - seq_l).detach().abs().max()), 1e-5)
        self.assertLess(float((fast_v - seq_v).detach().abs().max()), 1e-5)
        self.assertLess(float((fast_h - seq_h).detach().abs().max()), 1e-5)
        (fast_l.square().mean() + fast_v.square().mean() + 0.1 * fast_h.square().mean()).backward()

        h_step = h0.clone()
        st_ls, st_vs = [], []
        for t in range(T):
            h_step = h_step * (1.0 - prev_dones[t]).view(1, B, 1)
            lt, vt, h_step = net_step.forward_step(sig_tb[t], map_tb[t], h_step)
            st_ls.append(lt)
            st_vs.append(vt)
        (torch.stack(st_ls).square().mean() + torch.stack(st_vs).square().mean() + 0.1 * h_step.square().mean()).backward()
        max_gdiff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(net.parameters(), net_step.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        self.assertLess(max_gdiff, 1e-5)

        # 2. 2A-v1 suicidal tb=1 apple shaping vs victory bonus
        r_tb_apple, _ = compute_ppo_v2_shaped_reward(
            float(APPLE_REWARD),
            "apple",
            98,
            (True, False, -1, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=False,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=0,
            done=False,
            voluntary_tb=True,
            tb_conflict_partition=False,
            use_2a_v1_shaping=True,
        )
        self.assertAlmostEqual(r_tb_apple, float(APPLE_REWARD) - float(TAIL_LOSS_PENALTY), places=5)
        r_victory, _ = compute_ppo_v2_shaped_reward(
            float(APPLE_REWARD),
            "victory",
            100,
            (True, False, -1, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=False,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=0,
            done=True,
            voluntary_tb=True,
            tb_conflict_partition=False,
            use_2a_v1_shaping=True,
        )
        self.assertAlmostEqual(r_victory, float(APPLE_REWARD) + float(PPO_VICTORY_EXTRA_BONUS), places=5)

        # 2b. Terminal death must NOT stack extra shaping penalties (tail_loss/partition/pocket_split) on top of -DEATH_PENALTY
        for death_reason in ("wall_collision", "body_collision", "starvation"):
            for use_2a in (False, True):
                r_death, p_death = compute_ppo_v2_shaped_reward(
                    -35.0,
                    death_reason,
                    98,
                    (True, True, 1, True),
                    is_endgame=True,
                    is_pocket_split=True,
                    is_pocket_merge=False,
                    is_hunger_critical=True,
                    food_reachable=True,
                    old_food_dist=5,
                    new_food_dist=5,
                    done=True,
                    voluntary_tb=True,
                    tb_conflict_partition=False,
                    use_2a_v1_shaping=use_2a,
                )
                self.assertAlmostEqual(r_death, -35.0, places=5)
                self.assertEqual(p_death, [])

        # 3. Fix #2 safe tb=0 hungry mask never chooses tb=1 when safe tb=0 exists
        sig_h = np.zeros(agent.global_signal_count, dtype=np.float32)
        sig_h[DANGER_START_IDX : DANGER_START_IDX + 3] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sig_h[TAIL_BLOCKED_START_IDX : TAIL_BLOCKED_START_IDX + 3] = np.array([0.0, 1.0, 1.0], dtype=np.float32)
        sig_h[HUNGER_CRITICAL_IDX] = 1.0
        masked = np.array([2.0, -1e9, 1.0], dtype=np.float32)
        probs = agent._softmax_np(masked)
        for _ in range(30):
            act, _, _ = agent._pick_eval_action(probs, sig_h, masked, hunger_ratio=0.95)
            self.assertEqual(act, 0)

        # 4. Polish speed optimization skips snapshot copies for suppressed boards
        opt_runner = ParallelPPORunner(
            4,
            10,
            board_sizes=[10, 10, 20, 20],
            env_factory=SnakeEnv,
            gru_dim=agent.gru_dim,
            suppress_stochastic_boards={10},
        )
        for _ in range(5):
            opt_runner.step_alive(agent)
        self.assertEqual(len(opt_runner._state_snapshots[0]), 0)
        self.assertEqual(len(opt_runner._ponr_ring[0]), 0)
        self.assertGreaterEqual(len(opt_runner._state_snapshots[2]), 1)
        self.assertGreaterEqual(len(opt_runner._ponr_ring[2]), 1)

    def test_shared_dqn_step_helpers(self) -> None:
        env = SnakeEnv(board_size=10)
        obs = env.reset()

        # Random filter overrides dangerous random move with greedy move
        bad_state = np.zeros_like(obs)
        bad_state[DANGER_START_IDX + 1] = 1.0
        bad_state[APPLE_STEP_START_IDX + 0] = 1.0
        act, rnd = filter_dqn_random_action(bad_state, predicted_action=1, greedy_action=0, was_random=True)
        self.assertEqual(act, 0)
        self.assertFalse(rnd)

        # Risk shaping and priority scale
        risks = evaluate_pre_step_risks(env, obs, 0)
        shaped, reasons = apply_step_risk_shaping(0.0, "step", len(env.snake), (True, False, -1, False))
        self.assertEqual(shaped, -TAIL_LOSS_PENALTY)
        self.assertEqual(reasons, ["tail_loss"])
        split_shaped, split_reasons = apply_step_risk_shaping(
            0.0,
            "step",
            80,
            (False, False, -1, False),
            is_endgame=True,
            is_pocket_split=True,
            endgame_split_penalty=0.45,
        )
        self.assertAlmostEqual(split_shaped, -0.45)
        self.assertEqual(split_reasons, ["pocket_split"])
        merge_shaped, _ = apply_step_risk_shaping(
            0.0,
            "step",
            80,
            (False, False, -1, False),
            is_endgame=True,
            is_pocket_merge=True,
            endgame_merge_bonus=0.25,
        )
        self.assertAlmostEqual(merge_shaped, 0.25)
        self.assertEqual(compute_dqn_priority_scale(False, "apple", False, (0, 0), 10), 4.0)
        self.assertEqual(compute_dqn_priority_scale(True, "wall_collision", False, (0, 1), 10), 5.0)
        self.assertEqual(
            compute_dqn_priority_scale(
                False,
                "step",
                False,
                (2, 2),
                10,
                is_pocket_split=True,
                is_endgame=True,
                pocket_split_priority=2.5,
                endgame_priority=2.0,
            ),
            2.5,
        )
        self.assertEqual(len(risks), 4)

    def test_dqn_nstep_and_critical_hunger_shaping(self) -> None:
        agent = DQNAgent(device=torch.device("cpu"), gamma=0.9, batch_size=4, n_step=3)
        obs = np.zeros(agent.global_signal_count, dtype=np.float32)
        agent.remember(obs, 0, 1.0, obs, False)
        agent.remember(obs, 1, 2.0, obs, False)
        self.assertEqual(len(agent.replay_buffer), 0)
        agent.remember(obs, 2, 3.0, obs, True, priority_scale=5.0)
        # Episode end flushes all 3 queued transitions (3-step, 2-step, 1-step)
        self.assertEqual(len(agent.replay_buffer), 3)
        self.assertAlmostEqual(float(agent.replay_buffer._rewards[0]), 1.0 + 0.9 * 2.0 + 0.81 * 3.0, places=5)
        self.assertAlmostEqual(float(agent.replay_buffer._discounts[0]), 0.9 ** 3, places=5)
        agent.remember(obs, 0, 0.5, obs, True)
        self.assertEqual(len(agent.replay_buffer), 4)
        loss = agent.optimize()
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))

        hungry_reward, _ = apply_step_risk_shaping(
            0.0,
            "step",
            40,
            (False, False, -1, False),
            is_hunger_critical=True,
            critical_hunger_penalty=0.08,
        )
        self.assertAlmostEqual(hungry_reward, -0.08)

    def test_dqn_soft_target_and_cosine_lr_decay(self) -> None:
        agent = DQNAgent(
            device=torch.device("cpu"),
            batch_size=8,
            learning_rate=0.0008,
            lr_min=0.0002,
            lr_decay_updates=10,
            target_tau=0.05,
        )
        obs = np.zeros(agent.global_signal_count, dtype=np.float32)
        for i in range(10):
            agent.remember(obs, i % 3, 1.0, obs, False)
        before_target = [p.detach().clone() for p in agent.target_net.parameters()]
        agent.optimize()
        self.assertLess(agent.optimizer.param_groups[0]["lr"], 0.0008)
        self.assertTrue(
            any(not torch.equal(b, a.detach()) for b, a in zip(before_target, agent.target_net.parameters()))
        )

    def test_dqn_custom_hidden_sizes_and_frame_stack(self) -> None:
        agent = DQNAgent(device=torch.device("cpu"), hidden1=32, hidden2=16, frame_stack=2)
        self.assertEqual(agent.input_size, agent.global_signal_count * 2)
        self.assertEqual(agent.online_net.hidden1_layer.out_features, 32)
        self.assertEqual(agent.online_net.hidden2_layer.out_features, 16)
        obs = np.zeros(agent.input_size, dtype=np.float32)
        act, q_vals, was_rnd, greedy = agent.select_action(obs, training=False)
        self.assertIn(act, (0, 1, 2))
        self.assertEqual(q_vals.shape, (3,))
        self.assertFalse(was_rnd)
        self.assertEqual(act, greedy)
        ckpt = agent.export_checkpoint()
        self.assertEqual(ckpt["arch_meta"]["hidden1"], 32)
        self.assertEqual(ckpt["arch_meta"]["frame_stack"], 2)

    def test_dqn_delayed_lr_decay_start(self) -> None:
        agent = DQNAgent(
            device=torch.device("cpu"),
            batch_size=4,
            learning_rate=0.001,
            lr_min=0.0001,
            lr_decay_updates=4,
            lr_decay_start_update=2,
        )
        obs = np.zeros(agent.global_signal_count, dtype=np.float32)
        for i in range(6):
            agent.remember(obs, i % 3, 1.0, obs, False)
        agent.optimize()
        agent.optimize()
        self.assertAlmostEqual(agent.optimizer.param_groups[0]["lr"], 0.001, places=7)
        agent.optimize()
        self.assertLess(agent.optimizer.param_groups[0]["lr"], 0.001)

    def test_ppo_secondary_board_rolling_avg_prevents_lr_freeze(self) -> None:
        agent = PPOAgent(device=torch.device("cpu"))
        agent.total_updates = 800
        lr_before = agent._current_lr()
        # A single lucky 15x15 victory must NOT set best_fill_by_board[15]=1.0 or freeze LR
        agent.record_secondary_episode(222, board_size=15)
        self.assertEqual(agent.best_fill_by_board.get(15, 0.0), 0.0)
        self.assertAlmostEqual(agent._current_lr(), lr_before, places=8)
        # 10 consistent high episodes DO update best_fill_by_board[15] via rolling mean
        for _ in range(9):
            agent.record_secondary_episode(200, board_size=15)
        self.assertGreater(agent.best_fill_by_board.get(15, 0.0), 0.90)
        self.assertLess(agent.best_fill_by_board.get(15, 0.0), 0.95)

    def test_ppo_polish_mode_gated_on_fill_readiness_with_pre_polish_floor(self) -> None:
        agent = PPOAgent(
            device=torch.device("cpu"),
            num_envs=2,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=1,
            epochs=1,
            schedule_updates=20.0,
            polish_start_updates=10,
            polish_min_fill=PPO_POLISH_MIN_FILL,
        )
        runner = ParallelPPORunner(2, 10, env_factory=SnakeEnv, gru_dim=agent.gru_dim)

        # Past polish_start_updates & schedule_updates, but fill < 85%: stay out of polish with LR/ent floor
        agent.total_updates = 25
        agent.best_fill_ratio = 0.50
        self.assertFalse(agent.polish_mode)
        self.assertGreaterEqual(agent._current_lr(), PPO_POLISH_LR_START - 1e-9)
        self.assertGreaterEqual(agent._current_ent_coef(), PPO_POLISH_ENT_START - 1e-9)

        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 26)
        self.assertFalse(agent.polish_mode)

        # Once global fill reaches >= 85%, next optimize() activates polish_mode cleanly
        agent.best_fill_ratio = 0.86
        for _ in range(9):
            runner.step_alive(agent)
        self.assertTrue(agent.polish_mode)
        self.assertEqual(agent.polish_updates, 0)

        # Legacy checkpoints without explicit "polish_mode" key obey the readiness gate too
        legacy_low = agent.export_checkpoint()
        legacy_low.pop("polish_mode", None)
        legacy_low["best_fill_ratio"] = 0.60
        legacy_low["best_fill_by_board"] = {"15": 0.60}
        legacy_low["best_avg_score"] = 0.0
        restored_low = PPOAgent(device=torch.device("cpu"), polish_start_updates=10)
        restored_low.import_checkpoint(legacy_low)
        self.assertFalse(restored_low.polish_mode)

        legacy_ready = dict(legacy_low)
        legacy_ready["best_fill_ratio"] = 0.90
        legacy_ready["best_fill_by_board"] = {"15": 0.90}
        restored_ready = PPOAgent(device=torch.device("cpu"), polish_start_updates=10)
        restored_ready.import_checkpoint(legacy_ready)
        self.assertTrue(restored_ready.polish_mode)

        # Explicit polish_mode=True in checkpoint is always honored
        explicit_ckpt = dict(legacy_low)
        explicit_ckpt["polish_mode"] = True
        restored_explicit = PPOAgent(device=torch.device("cpu"), polish_start_updates=10)
        restored_explicit.import_checkpoint(explicit_ckpt)
        self.assertTrue(restored_explicit.polish_mode)

        # Multiboard readiness requires ALL active boards >= polish_min_fill (min across active boards)
        mb_agent = PPOAgent(
            device=torch.device("cpu"),
            num_envs=4,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=1,
            epochs=1,
            schedule_updates=20.0,
            polish_start_updates=10,
            polish_min_fill=PPO_POLISH_MIN_FILL,
        )
        mb_agent.total_updates = 25
        mb_agent.best_fill_ratio = 1.0
        mb_agent.best_fill_by_board = {10: 1.0, 15: 0.92, 20: 0.45}
        mb_runner = ParallelPPORunner(4, 10, board_sizes=[10, 10, 15, 20], env_factory=SnakeEnv, gru_dim=mb_agent.gru_dim)
        mb_agent.set_active_training_boards(mb_runner.slot_boards, primary_board=10)
        self.assertEqual(mb_agent.polish_readiness_status(), (0.45, 20))
        self.assertGreaterEqual(mb_agent._current_lr(), PPO_POLISH_LR_START - 1e-9)
        for _ in range(9):
            mb_runner.step_alive(mb_agent)
        self.assertFalse(mb_agent.polish_mode)

        # Switching off multiboard back to single 10x10 (100%) immediately satisfies readiness
        single_runner = ParallelPPORunner(4, 10, env_factory=SnakeEnv, gru_dim=mb_agent.gru_dim)
        for _ in range(9):
            single_runner.step_alive(mb_agent)
        self.assertTrue(mb_agent.polish_mode)

    def test_ppo_custom_signal_schema_decoupled_from_dqn(self) -> None:
        import tempfile
        from tests.eval_ppo import evaluate_ppo, load_ppo_checkpoint

        self.assertEqual(len(GLOBAL_SIGNAL_LABELS), 34)
        self.assertIn("board_split", GLOBAL_SIGNAL_LABELS)
        self.assertEqual(len(PPO_SIGNAL_LABELS), 48)
        self.assertIn("tail_comp_ratio_forward", PPO_SIGNAL_LABELS)
        self.assertNotIn("board_split", PPO_SIGNAL_LABELS)

        custom_labels = build_ppo_signal_labels(
            base_labels=PPO_LEGACY_SIGNAL_LABELS,
            replace={
                "food_ahead": ("food_fwd_proj", "food_right_proj"),
                "food_left": (),
                "food_right": (),
                "food_behind": (),
                "tail_ahead": ("tail_fwd_proj", "tail_right_proj"),
                "tail_left": (),
                "tail_right": (),
                "tail_behind": (),
                "pocket_split_forward": ("tail_comp_ratio_forward",),
                "pocket_split_left": ("tail_comp_ratio_left",),
                "pocket_split_right": ("tail_comp_ratio_right",),
            },
            remove=("endgame", "hunger_high", "hunger_critical", "board_split"),
            add=("hunger_slack", "tail_bfs_near"),
        )
        self.assertNotIn("endgame", custom_labels)
        self.assertIn("tail_comp_ratio_forward", custom_labels)

        agent = PPOAgent(
            signal_labels=custom_labels,
            device=torch.device("cpu"),
            num_envs=3,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=2,
            epochs=2,
        )
        self.assertEqual(agent.global_signal_count, len(custom_labels))
        self.assertIsNotNone(agent.feature_ids_array)

        env = SnakeEnv(board_size=10)
        env.reset(return_obs=False)
        dqn_obs = env.get_extra_signals()
        ppo_obs0 = env.get_ppo_signals(signal_labels=custom_labels)
        self.assertEqual(dqn_obs.shape, (len(GLOBAL_SIGNAL_LABELS),))
        self.assertEqual(ppo_obs0.shape, (len(custom_labels),))
        self.assertTrue(agent._is_episode_start_sig(ppo_obs0))

        env.step(env.direction, return_obs=False)
        ppo_obs1 = env.get_ppo_signals(signal_labels=custom_labels)
        self.assertFalse(agent._is_episode_start_sig(ppo_obs1))

        runner = ParallelPPORunner(3, 10, env_factory=SnakeEnv, replay_env_count=1, gru_dim=agent.gru_dim)
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 1)
        self.assertTrue(np.isfinite(agent.last_loss))

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "custom_ppo.pt"
            torch.save(agent.export_checkpoint(), ckpt_path)
            loaded = load_ppo_checkpoint(ckpt_path)
            self.assertEqual(loaded.signal_labels, custom_labels)
            self.assertEqual(loaded.global_signal_count, len(custom_labels))
            rep = evaluate_ppo(loaded, episodes=2, board_size=10, seed=2026, max_steps_cap=30)
            self.assertEqual(rep["signal_count"], len(custom_labels))

    def test_ppo_forensic_bugfix_regressions(self) -> None:
        from collections import deque
        from snake_lab.ppo import PPO_POLISH_MINE_INTERVAL

        # 1. import_checkpoint() must not leak transient state on in-place agent reuse
        a1 = PPOAgent(device=torch.device("cpu"))
        a1._post_restore_cooldown = 35
        a1._secondary_fill_windows[15] = deque([0.99] * 15, maxlen=20)
        a1._last_recent_avg_fill = 0.42
        a1.last_value = 9.99

        a2 = PPOAgent(device=torch.device("cpu"))
        a2.total_updates = 100
        a2.best_fill_by_board = {10: 0.50, 15: 0.30}
        a1.import_checkpoint(a2.export_checkpoint())
        self.assertEqual(a1._post_restore_cooldown, 0)
        self.assertEqual(len(a1._secondary_fill_windows), 0)
        self.assertEqual(a1._last_recent_avg_fill, 0.0)
        self.assertEqual(a1.last_value, 0.0)
        # Single weak 15x15 episode must NOT inherit the old model's 0.99 fill window
        self.assertAlmostEqual(a1.record_secondary_episode(score=5, board_size=15), 0.30, places=4)

        # 2. restore_best_policy() mid-rollout forces runner to reset h_states and prev_dones
        agent_r = PPOAgent(device=torch.device("cpu"), num_envs=4, rollout_steps=16, chunk_len=8, minibatch_chunks=2)
        agent_r.best_policy_state = {k: v.detach().cpu().clone() for k, v in agent_r.online_net.state_dict().items()}
        agent_r.best_fill_ratio = 0.95
        runner_r = ParallelPPORunner(4, 10, env_factory=SnakeEnv, replay_env_count=0, gru_dim=agent_r.gru_dim)
        for _ in range(5):
            runner_r.step_alive(agent_r)
        self.assertGreater(float(runner_r.h_states.norm().item()), 0.0)
        self.assertTrue(agent_r.restore_best_policy())
        self.assertEqual(agent_r._rb_ptr, 0)
        # Next step_alive must see _policy_restore_gen change, zero h_in_snap, and mark prev_dones=1.0
        runner_r.step_alive(agent_r)
        assert agent_r._rb_h_in is not None and agent_r._rb_prev_done is not None
        self.assertEqual(float(np.max(np.abs(agent_r._rb_h_in[0]))), 0.0)
        self.assertTrue(np.all(agent_r._rb_prev_done[0] == 1.0))

        # 3. C3_pen2_ponr endgame [1,1] split-apple lock fix in polish_mode (2A-v1)
        # Forward (act=0) eats apple at (5,4) with tcr=0.50 (split), while left (act=1) is safe tb=0 non-apple with tcr=0.67
        ate_split, skip_tcr, is_split = detect_endgame_split_apple_fork(
            direction=0,
            head_pos=(5, 5),
            food_pos=(5, 4),
            is_endgame=True,
            chosen_action=0,
            dangers_3=(0.0, 0.0, 1.0),
            tail_blocked_3=(0.0, 0.0, 1.0),
            tcr_3=(0.50, 0.67, 0.0),
        )
        self.assertTrue(ate_split)
        self.assertFalse(skip_tcr)
        self.assertTrue(is_split)

        # In polish_mode: suppresses false endgame_merge_bonus AND gives net -2.0 on split apple
        r_lock, pens_lock = compute_ppo_v2_shaped_reward(
            APPLE_REWARD,
            "apple",
            95,
            (False, False, -1, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=True,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=0,
            done=False,
            use_2a_v1_shaping=True,
            ate_split_with_better_alt=ate_split,
            skipped_split_apple_for_tcr=skip_tcr,
            is_split_after_chosen=is_split,
        )
        self.assertAlmostEqual(r_lock, -float(PPO_SPLIT_APPLE_LOCK_PENALTY), places=5)
        self.assertIn("split_apple_lock", pens_lock)

        # Under critical hunger, split apple lock penalty is exempted (still suppresses fake merge)
        r_hungry, pens_hungry = compute_ppo_v2_shaped_reward(
            APPLE_REWARD,
            "apple",
            95,
            (False, False, -1, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=True,
            is_hunger_critical=True,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=0,
            done=False,
            use_2a_v1_shaping=True,
            ate_split_with_better_alt=ate_split,
            skipped_split_apple_for_tcr=skip_tcr,
            is_split_after_chosen=is_split,
        )
        self.assertAlmostEqual(r_hungry, float(APPLE_REWARD), places=5)
        self.assertNotIn("split_apple_lock", pens_hungry)

        # Choosing the saving skip move (act=1, tcr=0.67 > 0.50) waives TAIL_CLOSE_PENALTY
        ate_s2, skip_s2, _ = detect_endgame_split_apple_fork(
            direction=0,
            head_pos=(5, 5),
            food_pos=(5, 4),
            is_endgame=True,
            chosen_action=1,
            dangers_3=(0.0, 0.0, 1.0),
            tail_blocked_3=(0.0, 0.0, 1.0),
            tcr_3=(0.50, 0.67, 0.0),
        )
        self.assertFalse(ate_s2)
        self.assertTrue(skip_s2)
        r_skip, pens_skip = compute_ppo_v2_shaped_reward(
            0.0,
            "step",
            95,
            (False, True, 2, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=False,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=2,
            done=False,
            use_2a_v1_shaping=True,
            ate_split_with_better_alt=ate_s2,
            skipped_split_apple_for_tcr=skip_s2,
            is_split_after_chosen=True,
        )
        self.assertAlmostEqual(r_skip, 0.0, places=5)
        self.assertNotIn("tail_close", pens_skip)

        # 4. Switching 15x15 -> 10x10 must recalibrate best_avg_score to 10x10 scale
        agent_sw = PPOAgent(device=torch.device("cpu"))
        for _ in range(agent_sw.best_min_episodes):
            agent_sw.record_full_episode(90, "body_collision", board_size=10)
        agent_sw.on_board_size_changed(15)
        for _ in range(agent_sw.best_min_episodes):
            agent_sw.record_full_episode(180, "body_collision", board_size=15)
        self.assertGreater(agent_sw.best_avg_score, 150.0)
        agent_sw.on_board_size_changed(10)
        self.assertLessEqual(agent_sw.best_avg_score, 97.0)
        self.assertAlmostEqual(agent_sw.best_avg_score, 90.0, places=3)

        # 5. Restarting runner on a polish_mode=True checkpoint resumes _polish_sweep_idx from polish_updates
        agent_pol = PPOAgent(device=torch.device("cpu"), num_envs=4, rollout_steps=16)
        agent_pol.polish_mode = True
        agent_pol.polish_updates = PPO_POLISH_MINE_INTERVAL * 2
        runner_pol = ParallelPPORunner(4, 10, env_factory=SnakeEnv, gru_dim=agent_pol.gru_dim)
        runner_pol.step_alive(agent_pol, should_abort=lambda: True)
        self.assertEqual(runner_pol._polish_sweep_idx, 2)

    def test_ppo_early_c3_and_soft_a1b_endgame_logit_cap(self) -> None:
        from snake_lab.backend import PPO_ARCH_SIGNATURE
        from snake_lab.telemetry import build_reward_rules_payload

        # Defaults & arch signature stability
        self.assertEqual(PPO_EARLY_C3_START_UPDATES, 2000)
        self.assertAlmostEqual(PPO_POLISH_LOGIT_CAP_COEF, 0.002, places=6)
        self.assertAlmostEqual(PPO_POLISH_LOGIT_HALF_CAP, 3.0, places=6)
        self.assertEqual(
            PPO_ARCH_SIGNATURE,
            "ppo_v2_mingru96_s2_rb1_c20_32_f64_map6x19_sig48_a3aa4e91",
        )

        # 1. Early C3 active in base phase (use_2a_v1_shaping=False, use_c3_shaping=True)
        #    Must apply split_apple_lock (-2 net) and suppress false merge, WITHOUT adding 2A-v1 voluntary_tb penalty
        r_c3_base, pens_c3_base = compute_ppo_v2_shaped_reward(
            APPLE_REWARD,
            "apple",
            95,
            (False, False, -1, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=True,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=0,
            done=False,
            voluntary_tb=True,
            use_2a_v1_shaping=False,
            use_c3_shaping=True,
            ate_split_with_better_alt=True,
            skipped_split_apple_for_tcr=False,
            is_split_after_chosen=True,
        )
        self.assertAlmostEqual(r_c3_base, -float(PPO_SPLIT_APPLE_LOCK_PENALTY), places=5)
        self.assertIn("split_apple_lock", pens_c3_base)
        self.assertNotIn("tail_loss", pens_c3_base)

        # Waives tail_close on saving skip move in base + C3
        r_skip_base, pens_skip_base = compute_ppo_v2_shaped_reward(
            0.0,
            "step",
            95,
            (False, True, 2, False),
            is_endgame=True,
            is_pocket_split=False,
            is_pocket_merge=False,
            is_hunger_critical=False,
            food_reachable=True,
            old_food_dist=1,
            new_food_dist=2,
            done=False,
            use_2a_v1_shaping=False,
            use_c3_shaping=True,
            ate_split_with_better_alt=False,
            skipped_split_apple_for_tcr=True,
            is_split_after_chosen=True,
        )
        self.assertAlmostEqual(r_skip_base, 0.0, places=5)
        self.assertNotIn("tail_close", pens_skip_base)

        # Death invariant: non-victory death still returns exact raw_reward with no extra penalties
        r_death, pens_death = compute_ppo_v2_shaped_reward(
            -35.0,
            "starvation",
            95,
            (True, True, 1, True),
            is_endgame=True,
            is_pocket_split=True,
            is_pocket_merge=False,
            is_hunger_critical=True,
            food_reachable=False,
            old_food_dist=2,
            new_food_dist=2,
            done=True,
            use_2a_v1_shaping=False,
            use_c3_shaping=True,
            ate_split_with_better_alt=True,
        )
        self.assertAlmostEqual(r_death, -35.0, places=5)
        self.assertEqual(pens_death, [])

        # 2. Soft A1b_eg_tb0 logit cap loss properties
        agent = PPOAgent(device=torch.device("cpu"), num_envs=2, rollout_steps=8, chunk_len=4, minibatch_chunks=2)
        eg_idx = agent._endgame_idx
        assert eg_idx is not None and agent._danger_idx is not None and agent._tail_blocked_idx is not None
        sig_dim = agent.global_signal_count

        # (a) Non-endgame: zero loss even for huge logits
        sig_mid = torch.zeros((2, 1, sig_dim), dtype=torch.float32)
        logits_huge = torch.tensor([[[12.0, -12.0, 0.0]], [[15.0, -15.0, 0.0]]], dtype=torch.float32, requires_grad=True)
        loss_mid = compute_endgame_tb0_logit_cap_loss(
            logits_huge,
            sig_mid,
            danger_idx=agent._danger_idx,
            tb_idx=agent._tail_blocked_idx,
            endgame_idx=eg_idx,
            margin_half_cap=3.0,
        )
        self.assertAlmostEqual(float(loss_mid.item()), 0.0, places=6)

        # (b) Endgame with only 1 tb=0 action (action 0 safe tb=0, action 1 tb=1, action 2 danger): must NOT compress tb=0 vs tb=1
        sig_one_tb0 = torch.zeros((1, 1, sig_dim), dtype=torch.float32)
        sig_one_tb0[0, 0, eg_idx] = 1.0
        sig_one_tb0[0, 0, agent._tail_blocked_idx[1]] = 1.0
        sig_one_tb0[0, 0, agent._danger_idx[2]] = 1.0
        logits_one = torch.tensor([[[10.0, -10.0, -5.0]]], dtype=torch.float32, requires_grad=True)
        loss_one = compute_endgame_tb0_logit_cap_loss(
            logits_one,
            sig_one_tb0,
            danger_idx=agent._danger_idx,
            tb_idx=agent._tail_blocked_idx,
            endgame_idx=eg_idx,
            margin_half_cap=3.0,
        )
        self.assertAlmostEqual(float(loss_one.item()), 0.0, places=6)

        # (c) Endgame with 2 tb=0 actions (0, 1) and 1 tb=1 action (2): compresses ONLY (0, 1), zero grad on action 2
        sig_two_tb0 = torch.zeros((1, 1, sig_dim), dtype=torch.float32)
        sig_two_tb0[0, 0, eg_idx] = 1.0
        sig_two_tb0[0, 0, agent._tail_blocked_idx[2]] = 1.0
        logits_two = torch.tensor([[[8.0, -8.0, -20.0]]], dtype=torch.float32, requires_grad=True)
        loss_two = compute_endgame_tb0_logit_cap_loss(
            logits_two,
            sig_two_tb0,
            danger_idx=agent._danger_idx,
            tb_idx=agent._tail_blocked_idx,
            endgame_idx=eg_idx,
            margin_half_cap=3.0,
        )
        self.assertGreater(float(loss_two.item()), 0.0)
        loss_two.backward()
        assert logits_two.grad is not None
        self.assertGreater(float(logits_two.grad[0, 0, 0].item()), 0.0)
        self.assertLess(float(logits_two.grad[0, 0, 1].item()), 0.0)
        self.assertAlmostEqual(float(logits_two.grad[0, 0, 2].item()), 0.0, places=6)

        # (d) End-to-end polish optimize step with soft A1b active
        agent.polish_mode = True
        agent.total_updates = 7324
        runner = ParallelPPORunner(2, 10, env_factory=SnakeEnv, replay_env_count=0, gru_dim=agent.gru_dim)
        runner._polish_mining_initialized = True
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 7325)
        self.assertTrue(np.isfinite(agent.last_loss))

        # (e) UI reward rules payload reflects early C3 in base mode and full rules in polish mode
        rules_early = build_reward_rules_payload("ppo", "ai", polish_mode=False, c3_active=True)
        self.assertTrue(any(p["id"] == "split_apple_lock" for p in rules_early["penalties"]))
        self.assertIn("u2000", rules_early["note"])
        rules_polish = build_reward_rules_payload("ppo", "ai", polish_mode=True, c3_active=True)
        self.assertIn("soft A1b", rules_polish["note"])

    def test_ppo_symlog_critic_and_legacy_checkpoint_warmup(self) -> None:
        self.assertTrue(PPO_USE_SYMLOG_CRITIC)
        vals = torch.tensor([-3.5, -1.0, 0.0, 1.0, 3.4], dtype=torch.float32)
        roundtrip = symexp_torch(symlog_torch(vals))
        self.assertTrue(torch.allclose(roundtrip, vals, atol=1e-5))
        # Clamp safety against overflow
        self.assertTrue(torch.isfinite(symexp_torch(torch.tensor([100.0, -100.0]))).all())
        self.assertTrue(np.isfinite(symexp_np(np.array([100.0, -100.0], dtype=np.float32))).all())

        # Symlog critic converts raw head output via symexp in estimate_values / select_batch_actions / snapshot
        agent = PPOAgent(device=torch.device("cpu"), num_envs=2, rollout_steps=8, chunk_len=4, minibatch_chunks=2)
        self.assertTrue(agent.use_symlog_critic)
        with torch.no_grad():
            agent.online_net.critic[2].weight.zero_()
            agent.online_net.critic[2].bias.fill_(1.0)
        sig = np.zeros((2, agent.global_signal_count), dtype=np.float32)
        ego = np.zeros((2, PPO_MAP_CHANNELS, PPO_MAP_SIZE, PPO_MAP_SIZE), dtype=np.float32)
        expected_v = float(np.expm1(1.0))
        est = agent.estimate_values(sig, ego)
        self.assertAlmostEqual(float(est[0]), expected_v, places=4)
        _, _, batch_v, _, _, _ = agent.select_batch_actions(sig, ego, training=False)
        self.assertAlmostEqual(float(batch_v[0]), expected_v, places=4)
        snap = agent.snapshot(sig[0], ego[0])
        self.assertAlmostEqual(float(snap["value"][0]), expected_v, places=4)
        self.assertAlmostEqual(agent.last_value, expected_v, places=4)

        # Optimize step with symlog critic stays finite and exports value_transform="symlog"
        runner = ParallelPPORunner(2, 10, env_factory=SnakeEnv, replay_env_count=0, gru_dim=agent.gru_dim)
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 1)
        self.assertTrue(np.isfinite(agent.last_loss))
        ckpt = agent.export_checkpoint()
        self.assertEqual(ckpt["value_transform"], "symlog")

        # Loading a symlog checkpoint keeps critic warmup at 0
        restored = PPOAgent(device=torch.device("cpu"))
        restored.import_checkpoint(ckpt)
        self.assertEqual(restored._critic_warmup_updates, 0)

        # Loading a legacy linear-critic checkpoint (missing value_transform) activates 6-update critic warmup
        legacy_ckpt = dict(ckpt)
        legacy_ckpt.pop("value_transform", None)
        restored_legacy = PPOAgent(device=torch.device("cpu"))
        restored_legacy.import_checkpoint(legacy_ckpt)
        self.assertEqual(restored_legacy._critic_warmup_updates, 6)

    def test_gen4_sac_v3_to_ppo_no2a_pipeline_and_checkpoint_roundtrip(self) -> None:
        from snake_lab.sac import SAC_BASE_UPDATES, SAC_EARLY_C3_START_UPDATES, SAC_HANDOFF_CRITIC_WARMUP
        from snake_lab.telemetry import build_reward_rules_payload

        torch.manual_seed(17)
        np.random.seed(17)
        agent = PPOAgent(
            device=torch.device("cpu"),
            num_envs=4,
            rollout_steps=8,
            chunk_len=4,
            minibatch_chunks=2,
            use_sac_base=True,
            polish_start_updates=1,
            polish_min_fill=0.0,
            sac_buf_capacity=128,
            sac_utd=2,
        )
        self.assertEqual(agent.param_count(), 86264)
        self.assertTrue(agent.sac_active)
        self.assertTrue(agent.polish_no2a)
        self.assertEqual(agent.early_c3_start_updates, SAC_EARLY_C3_START_UPDATES)
        self.assertFalse(agent.use_2a_v1_shaping)

        # Default SAC base schedule check
        default_sac = PPOAgent(device=torch.device("cpu"), use_sac_base=True)
        self.assertEqual(default_sac.polish_start_updates, SAC_BASE_UPDATES)
        self.assertEqual(default_sac.early_c3_start_updates, SAC_EARLY_C3_START_UPDATES)
        self.assertIsNone(default_sac._sac_ctrl)  # Lazy allocation: 0 extra RAM before training

        # Run 32 steps to fill 1 SAC window and verify mid-SAC checkpoint roundtrip
        runner = ParallelPPORunner(4, 10, env_factory=SnakeEnv, replay_env_count=0, gru_dim=agent.gru_dim)
        agent.polish_start_updates = 2  # stay in SAC on cycle 1, handoff on cycle 2
        for _ in range(64):
            runner.step_alive(agent)
        self.assertEqual(agent.total_updates, 1)
        self.assertTrue(agent.sac_active)
        self.assertIsNotNone(agent._sac_ctrl)
        self.assertTrue(np.isfinite(agent.last_loss))

        mid_ckpt = agent.export_checkpoint()
        self.assertEqual(mid_ckpt["training_stage"], "sac")
        self.assertIn("sac_state", mid_ckpt)
        restored_sac = PPOAgent(device=torch.device("cpu"), use_sac_base=True, sac_buf_capacity=128, sac_utd=2)
        restored_sac.import_checkpoint(mid_ckpt)
        self.assertTrue(restored_sac.sac_active)
        self.assertEqual(restored_sac.total_updates, 1)
        self.assertIsNotNone(restored_sac._sac_ctrl)

        # Next 64 steps trigger cycle 2 and automatic handoff SAC -> PPO-Polish (no2a)
        for _ in range(64):
            runner.step_alive(agent)
        self.assertEqual(agent.total_updates, 2)
        self.assertFalse(agent.sac_active)
        self.assertEqual(agent.training_stage, "ppo")
        self.assertTrue(agent.polish_mode)
        self.assertTrue(agent.polish_no2a)
        self.assertIsNone(agent._sac_ctrl)
        self.assertEqual(agent._critic_warmup_updates, SAC_HANDOFF_CRITIC_WARMUP)
        self.assertFalse(agent.use_2a_v1_shaping)
        self.assertTrue(agent.c3_active)

        # Subsequent steps run PPO-Polish (no2a) updates cleanly
        runner._polish_mining_initialized = True
        for _ in range(9):
            runner.step_alive(agent)
        self.assertGreaterEqual(agent.total_updates, 3)
        self.assertGreaterEqual(agent.polish_updates, 1)
        self.assertTrue(np.isfinite(agent.last_loss))

        # Reset returns cleanly to Stage 1 SAC
        agent.reset_progress_tracker(keep_best_snapshot=False)
        self.assertTrue(agent.sac_active)
        self.assertFalse(agent.polish_mode)
        self.assertIsNone(agent._sac_ctrl)

        # Telemetry reward rules reflect SAC, SAC-Polish, and PPO-Polish (no2a)
        r_sac = build_reward_rules_payload("ppo", "ai", polish_mode=False, c3_active=False, training_stage="sac")
        self.assertIn("SAC-v3", r_sac["note"])
        r_no2a = build_reward_rules_payload("ppo", "ai", polish_mode=True, c3_active=True, polish_no2a=True)
        self.assertIn("no2a", r_no2a["note"])
        tl_entry = next(p for p in r_no2a["penalties"] if p["id"] == "tail_loss")
        self.assertNotIn("2A-v1", str(tl_entry.get("formula", "")))


if __name__ == "__main__":
    unittest.main()
