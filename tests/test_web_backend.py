from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import snake_lab.api as web_api
import snake_lab.backend as web_backend
from snake_lab.config import (
    GLOBAL_SIGNAL_LABELS,
    PPO_MAP_CHANNELS,
    PPO_MAP_SIZE,
    PPO_SIGNAL_LABELS,
    SPEED_PRESET_VERSION,
    coerce_speed_preset,
    get_speed_preset,
)
from snake_lab.dqn import DQNAgent
from snake_lab.ppo import PPOAgent


def _reject_nonfinite_json(constant: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {constant}")


class TestWebBackendAndApi(unittest.TestCase):
    def test_preload_switching_ai_json_and_smart_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                dqn = DQNAgent(device=torch.device("cpu"))
                with torch.no_grad():
                    dqn.online_net.hidden1_layer.weight.fill_(0.1234)
                    dqn.target_net.hidden1_layer.weight.fill_(0.1234)
                dqn_ckpt = dqn.export_checkpoint()
                dqn_ckpt["arch_signature"] = web_backend.ARCH_SIGNATURE
                torch.save(dqn_ckpt, tmp / "snake_dqn.pt")

                ppo = PPOAgent(device=torch.device("cpu"))
                with torch.no_grad():
                    ppo.online_net.fuse[0].weight.fill_(-0.2345)
                ppo_ckpt = ppo.export_checkpoint()
                ppo_ckpt["arch_signature"] = web_backend.PPO_ARCH_SIGNATURE
                self.assertIn("mingru", web_backend.PPO_ARCH_SIGNATURE)
                self.assertFalse(
                    web_backend.is_checkpoint_payload_compatible(
                        {"arch_signature": web_backend.PPO_ARCH_SIGNATURE.replace("mingru", "gru")},
                        "ppo",
                    )
                )
                torch.save(ppo_ckpt, tmp / "snake_ppo.pt")

                (tmp / "active_context.json").write_text(
                    json.dumps({"agent_kind": "ppo", "mode": "manual", "board_size": 10}),
                    encoding="utf-8",
                )

                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    ppo_w = float(backend.agent.online_net.fuse[0].weight[0, 0].detach())
                    self.assertAlmostEqual(ppo_w, -0.2345, places=4)
                    ppo_snap = backend.state_snapshot(include_network=True, include_details=True)
                    ego_map = ppo_snap["network"]["ego_map"]
                    self.assertIsNotNone(ego_map)
                    self.assertEqual(len(ego_map), PPO_MAP_CHANNELS)
                    self.assertEqual(len(ego_map[0]), PPO_MAP_SIZE)
                    self.assertEqual(ppo_snap["ppo_map_size"], PPO_MAP_SIZE)
                    self.assertEqual(ppo_snap["model_input_size"], len(PPO_SIGNAL_LABELS))
                    self.assertEqual(len(ppo_snap["global_signals"]["labels"]), len(PPO_SIGNAL_LABELS))

                    # Failure-replay episodes in PPO runner must NOT leak into UI stats/history
                    assert backend.training_runner is not None
                    saved_state = backend.training_runner.envs[0].export_state()
                    backend.training_runner.failure_replay_buffer.append(saved_state)
                    replay_slot = backend.training_runner.num_envs - 1
                    backend.training_runner.is_replay_env[replay_slot] = True
                    r_env = backend.training_runner.envs[replay_slot]
                    r_env.score = 77
                    r_env.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                    r_env.direction = 1
                    r_env.food = (0, 9)
                    r_env._clear_observation_cache()
                    with backend.lock:
                        backend._perform_parallel_training_step()
                    self.assertGreaterEqual(backend.training_runner.failure_replays_completed, 1)
                    self.assertEqual(backend.episode_counter, 0)
                    self.assertEqual(backend.best_score, 0)
                    self.assertEqual(len(backend.history), 0)

                    # PPO showcase death populates last_death_snapshot with recent_steps & move_risks
                    # without inflating honest episode stats, and background completions do not overwrite it
                    with backend.lock:
                        backend.game.score = 12
                        backend.game.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                        backend.game.direction = 1
                        backend.game.food = (0, 9)
                        backend.game._clear_observation_cache()
                        backend._perform_ppo_showcase_step()
                        self.assertEqual(backend.episode_counter, 0)
                        self.assertIsNotNone(backend.last_death_snapshot)
                        self.assertEqual(backend.last_death_snapshot["score"], 12)
                        self.assertGreaterEqual(len(backend.last_death_snapshot["recent_steps"]), 1)
                        self.assertIn("move_risks", backend.last_death_snapshot["recent_steps"][-1])
                        backend._record_training_completion(
                            {"score": 99, "step_count": 200, "reason": "wall_collision"},
                            update_death_snapshot=False,
                        )
                        self.assertEqual(backend.last_death_snapshot["score"], 12)
                        self.assertEqual(backend.episode_counter, 1)

                    # Changing board size clears PPO failure replay buffer and updates multi-board layout
                    self.assertTrue(backend.ppo_multiboard)
                    self.assertEqual(backend._ppo_multiboard_summary(), "16×10 + 8×15 + 8×20")
                    # Secondary-board completion must NOT leak into active board best_score or history
                    with backend.lock:
                        ep_before_mb = backend.episode_counter
                        best_before_mb = backend.best_score
                        hist_len_before_mb = len(backend.history)
                        backend._record_training_completion(
                            {"score": 350, "step_count": 1200, "reason": "wall_collision", "board_size": 20},
                            update_death_snapshot=False,
                        )
                        self.assertEqual(backend.episode_counter, ep_before_mb)
                        self.assertEqual(backend.best_score, best_before_mb)
                        self.assertEqual(len(backend.history), hist_len_before_mb)
                        self.assertEqual(backend.board_best_scores.get(20), 350)
                        self.assertEqual([item.score for item in backend.board_histories.get(20, [])], [350])

                    res_board = backend.handle_command({"type": "set_board_size", "value": 15})
                    self.assertTrue(res_board["ok"])
                    self.assertEqual(len(backend.training_runner.failure_replay_buffer), 0)
                    self.assertEqual(len(backend.training_runner.endgame_failure_buffer), 0)
                    self.assertEqual(backend._ppo_multiboard_summary(), "16×15 + 10×10 + 6×20")

                    # Toggling Multi-Board off/on rebuilds runner and persists in active_context.json
                    res_mb_off = backend.handle_command({"type": "set_ppo_multiboard", "value": False})
                    self.assertTrue(res_mb_off["ok"])
                    self.assertFalse(backend.ppo_multiboard)
                    self.assertFalse(backend.training_runner.is_multiboard)
                    self.assertEqual(backend._ppo_multiboard_summary(), "")
                    ctx_saved = json.loads((tmp / "active_context.json").read_text(encoding="utf-8"))
                    self.assertFalse(ctx_saved["ppo_multiboard"])
                    res_mb_on = backend.handle_command({"type": "set_ppo_multiboard", "value": True})
                    self.assertTrue(res_mb_on["ok"])
                    self.assertTrue(backend.ppo_multiboard)
                    self.assertTrue(backend.training_runner.is_multiboard)
                    backend.handle_command({"type": "set_board_size", "value": 10})

                    # Greedy eval runs cleanly without polluting episode stats or history
                    ep_before = backend.episode_counter
                    res_eval = backend.handle_command({"type": "eval_greedy", "value": {"episodes": 3, "sync": True}})
                    self.assertTrue(res_eval["ok"])
                    eval_data = backend.last_eval_result
                    self.assertIsNotNone(eval_data)
                    self.assertEqual(eval_data["agent_kind"], "ppo")
                    self.assertEqual(eval_data["episodes"], 3)
                    self.assertEqual(eval_data["board_size"], 10)
                    self.assertTrue(eval_data["pure_policy"])
                    self.assertEqual(backend.episode_counter, ep_before)

                    # Agent-specific reward rules: PPO has +30 victory and hunger_critical
                    ppo_rules = backend.state_snapshot(include_network=False, include_details=True)["reward_rules"]
                    ppo_bonus_map = {b["id"]: b["value"] for b in ppo_rules["bonuses"]}
                    ppo_pen_ids = {p["id"] for p in ppo_rules["penalties"]}
                    self.assertEqual(ppo_bonus_map["victory"], "+30")
                    self.assertIn("pocket_merge", ppo_bonus_map)
                    self.assertIn("hunger_critical", ppo_pen_ids)

                    # Switching agent cancels/clears PPO eval result so it never leaks to DQN
                    res = backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    self.assertTrue(res["ok"])
                    self.assertIsNone(backend.last_eval_result)
                    self.assertFalse(backend._eval_running)
                    dqn_w = float(backend.agent.online_net.hidden1_layer.weight[0, 0].detach())
                    self.assertAlmostEqual(dqn_w, 0.1234, places=4)
                    dqn_snap = backend.state_snapshot(include_network=True, include_details=True)
                    self.assertEqual(dqn_snap["model_input_size"], len(GLOBAL_SIGNAL_LABELS))
                    self.assertIsNone(dqn_snap["stats"]["last_eval_result"])
                    dqn_bonus_map = {b["id"]: b["value"] for b in dqn_snap["reward_rules"]["bonuses"]}
                    dqn_pen_ids = {p["id"] for p in dqn_snap["reward_rules"]["penalties"]}
                    self.assertEqual(dqn_bonus_map["victory"], "+10")
                    self.assertIn("pocket_merge", dqn_bonus_map)
                    self.assertNotIn("hunger_critical", dqn_pen_ids)

                    # Legacy manual mode in active_context.json coerces cleanly to ai
                    self.assertEqual(backend.mode, "ai")
                    res_unknown = backend.handle_command({"type": "manual_action", "value": 1})
                    self.assertFalse(res_unknown["ok"])
                    backend.handle_command({"type": "set_mode", "value": "ai"})
                    with backend.lock:
                        backend._perform_step(training_mode=False)
                        self.assertIn(backend.last_action, (0, 1, 2))

                    backend._save_state()
                    raw_json = (tmp / "snake_model_stats.json").read_text(encoding="utf-8")
                    json.loads(raw_json, parse_constant=_reject_nonfinite_json)

                    backend.mode = "smart"
                    smart_net_snap = backend.state_snapshot(include_network=True, include_details=True)
                    self.assertEqual(smart_net_snap["model_input_size"], 40)
                    self.assertEqual(len(smart_net_snap["network"]["global_signals"]["labels"]), 40)
                    self.assertEqual(smart_net_snap["network"]["global_signals"]["labels"][0], "sm_food_east")
                    self.assertIn("sm_sim_fwd_area", smart_net_snap["signal_labels"])
                    res_smart = backend.handle_command({"type": "reset_agent"})
                    self.assertTrue(res_smart["ok"])
                    self.assertIn("state", res_smart)
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_http_endpoints_and_utf8_debug_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
                web_api.RUNTIME_DIR,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"
            (tmp / ".runtime").mkdir(parents=True, exist_ok=True)
            log_text = '{"msg":"Привет, мир!"}\n'
            (tmp / ".runtime" / "debug_log.jsonl").write_text(log_text, encoding="utf-8")
            web_api.RUNTIME_DIR = tmp / ".runtime"

            backend = web_backend.SnakeWebBackend(force_cpu=True)
            server = web_api.SnakeHTTPServer(("127.0.0.1", 0), web_api.SnakeRequestHandler, backend)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"ok": True})

                with urlopen(f"http://127.0.0.1:{port}/api/state?network=1&details=1", timeout=2) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(state["model_input_size"], len(GLOBAL_SIGNAL_LABELS))
                    self.assertIsNotNone(state["network"])

                with urlopen(f"http://127.0.0.1:{port}/api/frame_stream", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    first_line = resp.readline().decode("utf-8")
                    self.assertTrue(first_line.startswith("data: "))
                    streamed = json.loads(first_line[6:])
                    self.assertIn("game", streamed)
                    self.assertIn("visual_speed", streamed)

                with urlopen(f"http://127.0.0.1:{port}/api/debug_log", timeout=2) as resp:
                    body = resp.read()
                    self.assertEqual(int(resp.headers["Content-Length"]), len(log_text.encode("utf-8")))
                    self.assertEqual(body.decode("utf-8"), log_text)

                for asset in ("/", "/styles.css", "/config.js", "/renderers.js", "/app.js", "/snake.ico"):
                    with urlopen(f"http://127.0.0.1:{port}{asset}", timeout=2) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertGreater(len(resp.read()), 0)
            finally:
                server.shutdown()
                server.server_close()
                backend.shutdown(fast=True)
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                    web_api.RUNTIME_DIR,
                ) = orig_paths


    def test_installed_runtime_ppo_v2_checkpoint_loads_cleanly(self) -> None:
        ckpt_path = PROJECT_ROOT / ".runtime" / "snake_ppo.pt"
        if not ckpt_path.exists():
            self.skipTest("No .runtime/snake_ppo.pt present")
        payload = torch.load(ckpt_path, map_location="cpu")
        self.assertEqual(payload.get("arch_signature"), web_backend.PPO_ARCH_SIGNATURE)
        agent = PPOAgent(device=torch.device("cpu"))
        agent.import_checkpoint(payload)
        if payload.get("polish_mode"):
            self.assertTrue(agent.ema_active)
            self.assertTrue(agent.polish_mode)
        from snake_lab.env import SnakeEnv
        env = SnakeEnv(board_size=10)
        sig = env.get_ppo_signals()
        ego = env.get_egocentric_map(agent.map_size)
        act, probs, _, greedy = agent.select_showcase_action(sig, ego_map=ego, hunger_ratio=0.0)
        self.assertIn(act, (0, 1, 2))
        self.assertIn(greedy, (0, 1, 2))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        snap = agent.snapshot(sig, ego_map=ego, use_inference_net=True)
        self.assertEqual(snap["hidden1"].shape[0], agent.gru_dim)

    def test_speed_presets_coercion_commands_and_legacy_migration(self) -> None:
        self.assertEqual(coerce_speed_preset(1), 1)
        self.assertEqual(coerce_speed_preset(5), 5)
        self.assertEqual(coerce_speed_preset(0), 1)
        self.assertEqual(coerce_speed_preset(-3), 1)
        self.assertEqual(coerce_speed_preset("bad"), 2)
        self.assertEqual(coerce_speed_preset(True), 2)

        # Legacy 1..64 scale mapping
        self.assertEqual(coerce_speed_preset(1, legacy=True), 1)
        self.assertEqual(coerce_speed_preset(8, legacy=True), 2)
        self.assertEqual(coerce_speed_preset(20, legacy=True), 3)
        self.assertEqual(coerce_speed_preset(32, legacy=True), 4)
        self.assertEqual(coerce_speed_preset(64, legacy=True), 5)
        self.assertEqual(coerce_speed_preset(64), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                # Legacy active_context without speed_preset_version: 8 -> 2
                (tmp / "active_context.json").write_text(
                    json.dumps({"agent_kind": "ppo", "mode": "ai", "board_size": 10, "speed": 8}),
                    encoding="utf-8",
                )
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertEqual(backend.speed, 2)
                    self.assertEqual(backend._visual_speed(), get_speed_preset(2)["ai_fps"])

                    # Switch to preset 5 (Турбо) and preset 4 (Макс) and check PPO training vs AI visual speed
                    res_turbo = backend.handle_command({"type": "set_speed", "value": 5})
                    self.assertTrue(res_turbo["ok"])
                    self.assertEqual(backend.speed, 5)
                    self.assertEqual(backend._visual_speed(), 60.0 if backend.training else 64.0)
                    backend.training = True
                    self.assertEqual(backend._visual_speed(), 60.0)
                    res_max = backend.handle_command({"type": "set_speed", "value": 4})
                    self.assertTrue(res_max["ok"])
                    self.assertEqual(backend._visual_speed(), 36.0)
                    backend.training = False

                    # Switch to DQN and check burst sizes & dynamic 1-thread mode
                    self.assertEqual(torch.get_num_threads(), web_backend._CPU_TORCH_THREADS)
                    backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    self.assertEqual(torch.get_num_threads(), 1)
                    self.assertEqual(backend._training_burst(), 16)
                    backend.handle_command({"type": "set_speed", "value": 5})
                    self.assertEqual(backend._training_burst(), 32)
                    backend.handle_command({"type": "set_speed", "value": 1})
                    self.assertEqual(backend._training_burst(), 1)
                    self.assertEqual(backend._visual_speed(), 1.5)
                    backend.handle_command({"type": "set_agent_kind", "value": "ppo"})
                    self.assertEqual(torch.get_num_threads(), web_backend._CPU_TORCH_THREADS)
                    backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    self.assertEqual(torch.get_num_threads(), 1)

                    # Bool must be ignored cleanly
                    backend.handle_command({"type": "set_speed", "value": 4})
                    backend.handle_command({"type": "set_speed", "value": True})
                    self.assertEqual(backend.speed, 4)

                    saved_ctx = json.loads((tmp / "active_context.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_ctx["speed"], 4)
                    self.assertEqual(saved_ctx["speed_preset_version"], SPEED_PRESET_VERSION)
                finally:
                    backend.shutdown(fast=False)

                # Reloading saved v2 context must keep preset 4 as 4 (not re-map legacy 4 -> 2)
                backend2 = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertEqual(backend2.speed, 4)
                    snap = backend2.state_snapshot(include_network=False, include_details=False)
                    self.assertEqual(snap["speed"], 4)
                    self.assertEqual(snap["speed_preset"]["key"], "max")
                    self.assertEqual(snap["visual_speed"], 45.0)
                finally:
                    backend2.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_ai_mode_does_not_pollute_training_stats_and_enriches_outcome_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    # 1. PPO in AI mode (training_mode=False): death updates last_death_snapshot, NOT training stats
                    backend.handle_command({"type": "set_agent_kind", "value": "ppo"})
                    with backend.lock:
                        backend.game.score = 15
                        backend.game.snake = [(9, 0), (8, 0), (7, 0)]
                        backend.game.direction = 1
                        backend.game.food = (0, 9)
                        backend.game._clear_observation_cache()
                        # Make wall the only move or force wall death directly by forcing action in _finish_episode test:
                        # Wait: in _perform_step, network might turn right instead of hitting wall. Let's box head in!
                        # Put head at (9,0), body blocking (9,1) and wall on top/right -> ALL 3 relative moves are wall/body!
                        backend.game.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                        backend.game.direction = 1
                        backend.game._clear_observation_cache()
                        backend._perform_step(training_mode=False)

                    self.assertEqual(backend.episode_counter, 0)
                    self.assertEqual(backend.best_score, 0)
                    self.assertEqual(len(backend.history), 0)
                    self.assertEqual(sum(backend.decision_stats["deaths"]["all"].values()), 0)
                    self.assertEqual(sum(backend.decision_stats["steps"]["all"].values()), 0)
                    snap_ppo = backend.last_death_snapshot
                    self.assertIsNotNone(snap_ppo)
                    self.assertEqual(snap_ppo["source"], "ai")
                    self.assertEqual(snap_ppo["agent_kind"], "ppo")
                    self.assertGreater(snap_ppo["fill_ratio"], 0.0)
                    last_step = snap_ppo["recent_steps"][-1]
                    self.assertEqual(len(last_step["action_scores"]), 3)
                    self.assertIn("area_ratio", last_step["move_risks"]["forward"])

                    # 2. DQN in AI mode (training_mode=False): isolated from training stats too
                    backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    with backend.lock:
                        backend.game.score = 7
                        backend.game.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                        backend.game.direction = 1
                        backend.game.food = (0, 9)
                        backend.game._clear_observation_cache()
                        backend._perform_step(training_mode=False)

                    self.assertEqual(backend.episode_counter, 0)
                    self.assertEqual(backend.best_score, 0)
                    self.assertEqual(len(backend.history), 0)
                    self.assertIsNotNone(backend.last_death_snapshot)
                    self.assertEqual(backend.last_death_snapshot["source"], "ai")
                    self.assertEqual(backend.last_death_snapshot["agent_kind"], "dqn")

                    # 3. DQN in Training mode (training_mode=True): DOES record stats
                    with backend.lock:
                        backend.game.score = 9
                        backend.game.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                        backend.game.direction = 1
                        backend.game.food = (0, 9)
                        backend.game._clear_observation_cache()
                        backend._perform_step(training_mode=True)

                    self.assertEqual(backend.episode_counter, 1)
                    self.assertEqual(backend.best_score, 9)
                    self.assertEqual(len(backend.history), 1)
                    self.assertEqual(backend.last_death_snapshot["source"], "training")

                    # 4. Mode/agent switching ppo -> smart -> dqn -> ppo updates mode and network_source cleanly
                    res_ppo = backend.handle_command({"type": "set_agent_kind", "value": "ppo"})
                    self.assertTrue(res_ppo["ok"])
                    self.assertEqual(res_ppo["state"]["mode"], "ai")
                    self.assertEqual(res_ppo["state"]["agent_kind"], "ppo")
                    self.assertIn("PPO", res_ppo["state"]["network_source"])

                    res_smart = backend.handle_command({"type": "set_mode", "value": "smart"})
                    self.assertTrue(res_smart["ok"])
                    self.assertEqual(res_smart["state"]["mode"], "smart")
                    self.assertFalse(res_smart["state"]["training"])
                    self.assertIn("Zmey-smart", res_smart["state"]["network_source"])

                    res_dqn = backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    self.assertTrue(res_dqn["ok"])
                    self.assertEqual(res_dqn["state"]["mode"], "ai")
                    self.assertEqual(res_dqn["state"]["agent_kind"], "dqn")
                    self.assertIn("DQN", res_dqn["state"]["network_source"])

                    res_back_ppo = backend.handle_command({"type": "set_agent_kind", "value": "ppo"})
                    self.assertTrue(res_back_ppo["ok"])
                    self.assertEqual(res_back_ppo["state"]["mode"], "ai")
                    self.assertEqual(res_back_ppo["state"]["agent_kind"], "ppo")
                    self.assertIn("PPO", res_back_ppo["state"]["network_source"])
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_restart_server_boot_id_and_single_shutdown_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    frame_snap = backend.frame_snapshot()
                    full_snap = backend.state_snapshot(include_network=False, include_details=False)
                    self.assertTrue(bool(frame_snap.get("boot_id")))
                    self.assertEqual(frame_snap["boot_id"], full_snap.get("boot_id"))
                    self.assertFalse(frame_snap["restart_pending"])

                    write_calls = 0
                    orig_write = backend._write_save_payloads

                    def _counted_write(*args, **kwargs):
                        nonlocal write_calls
                        write_calls += 1
                        return orig_write(*args, **kwargs)

                    backend._write_save_payloads = _counted_write  # type: ignore[method-assign]
                    res = backend.handle_command({"type": "restart_server"})
                    self.assertTrue(res["ok"])
                    self.assertTrue(res["state"]["restart_pending"])
                    self.assertTrue(backend._saved_for_shutdown)
                    self.assertEqual(write_calls, 1)

                    backend.shutdown(fast=True)
                    self.assertEqual(write_calls, 1)
                finally:
                    if not backend.stop_event.is_set():
                        backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_per_board_history_switching_and_legacy_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    with backend.lock:
                        backend._record_training_completion(
                            {"score": 90, "step_count": 300, "reason": "wall_collision", "board_size": 10},
                            update_death_snapshot=False,
                        )
                        backend._record_training_completion(
                            {"score": 97, "step_count": 340, "reason": "victory", "board_size": 10},
                            update_death_snapshot=False,
                        )
                        backend._record_training_completion(
                            {"score": 350, "step_count": 1200, "reason": "wall_collision", "board_size": 20},
                            update_death_snapshot=False,
                        )
                        backend._record_training_completion(
                            {"score": 210, "step_count": 700, "reason": "body_collision", "board_size": 15},
                            update_death_snapshot=False,
                        )
                        snap10 = backend.state_snapshot(include_network=False, include_details=True)
                        self.assertEqual(snap10["stats"]["best_score"], 97)
                        self.assertEqual([h["score"] for h in snap10["history"]], [90, 97])
                        self.assertAlmostEqual(snap10["stats"]["average_score_100"], 97.0, places=3)

                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 20})["ok"])
                    snap20 = backend.state_snapshot(include_network=False, include_details=True)
                    self.assertEqual(snap20["stats"]["best_score"], 350)
                    self.assertEqual([h["score"] for h in snap20["history"]], [350])
                    self.assertAlmostEqual(snap20["stats"]["average_score_100"], 350.0, places=3)

                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 15})["ok"])
                    snap15 = backend.state_snapshot(include_network=False, include_details=True)
                    self.assertEqual(snap15["stats"]["best_score"], 210)
                    self.assertEqual([h["score"] for h in snap15["history"]], [210])
                    self.assertAlmostEqual(snap15["stats"]["average_score_100"], 210.0, places=3)

                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 25})["ok"])
                    snap25 = backend.state_snapshot(include_network=False, include_details=True)
                    self.assertEqual(snap25["stats"]["best_score"], 0)
                    self.assertEqual(snap25["history"], [])
                    self.assertAlmostEqual(snap25["stats"]["average_score_100"], 0.0, places=3)

                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 10})["ok"])
                    snap10_back = backend.state_snapshot(include_network=False, include_details=True)
                    self.assertEqual(snap10_back["stats"]["best_score"], 97)
                    self.assertEqual([h["score"] for h in snap10_back["history"]], [90, 97])

                    packed = backend._pack_aux_stats()
                    self.assertIn("bhist", packed)
                    self.assertNotIn("hist", packed)
                    self.assertNotIn("rt", packed)
                    self.assertNotIn("ds", packed)
                    self.assertIn("d", packed)
                    self.assertIsInstance(packed["d"]["r"], str)
                    self.assertEqual(packed["d"]["r"], "wv")
                    self.assertEqual(packed["d"]["a"], {"w": 1, "v": 1})
                    self.assertIn("10", packed["bhist"])
                    self.assertIn("15", packed["bhist"])
                    self.assertIn("20", packed["bhist"])
                    self.assertEqual(len(packed["bhist"]["10"][0]), 4)

                    backend._reset_aux_stats()
                    backend._unpack_aux_stats(packed)
                    self.assertEqual([h.score for h in backend.board_histories[10]], [90, 97])
                    self.assertEqual([h.score for h in backend.board_histories[15]], [210])
                    self.assertEqual([h.score for h in backend.board_histories[20]], [350])
                    self.assertEqual(list(backend.decision_stats["deaths"]["recent"]), ["wall_collision", "victory"])

                    # Legacy v1 stats on disk should auto-migrate once to v2 (inferring board 10 for legacy hist)
                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 20})["ok"])
                    legacy_v1_store = {
                        "models": {
                            "snake_dqn": {
                                "ep": 4,
                                "bs": 97,
                                "bbs": {"10": 97, "20": 0},
                                "fit": -0.123456,
                                "hist": [
                                    [1, 90, 300, "w", -0.25, 310.456, 0.1, 0.25, 90],
                                    [2, 97, 340, "v", -0.12, 420.789, 0.05, 0.12, 97],
                                ],
                                "ds": {
                                    "c": {"a": {"Вперед": 10}, "r": ["^"]},
                                    "s": {"a": {"step": 5}, "r": ["s"]},
                                    "d": {"a": {"wall_collision": 1, "victory": 1, "body_collision": 0}, "r": ["w", "v"]},
                                },
                                "ag": {
                                    "epsilon": 0.123456,
                                    "total_updates": 42,
                                    "last_loss": 0.054321,
                                    "best_score": 97,
                                    "best_fitness": 12.3456,
                                    "last_fitness": 9.8765,
                                },
                                "rt": {"game": {"board_size": 10, "snake": [[0, 0]]}, "speed": 5},
                            }
                        }
                    }
                    web_backend.AUX_STATS_PATH.write_text(json.dumps(legacy_v1_store), encoding="utf-8")
                    migrated_store = web_backend.load_aux_stats_store()
                    self.assertEqual(migrated_store.get("v"), web_backend.runtime_storage_version if hasattr(web_backend, "runtime_storage_version") else 2)
                    disk_migrated = json.loads(web_backend.AUX_STATS_PATH.read_text(encoding="utf-8"))
                    self.assertEqual(disk_migrated.get("v"), 2)
                    m_dqn = disk_migrated["models"]["snake_dqn"]
                    self.assertNotIn("hist", m_dqn)
                    self.assertNotIn("rt", m_dqn)
                    self.assertNotIn("ds", m_dqn)
                    self.assertEqual(m_dqn["bbs"], {"10": 97})
                    self.assertIn("10", m_dqn["bhist"])
                    self.assertEqual(len(m_dqn["bhist"]["10"][0]), 4)
                    self.assertEqual(m_dqn["d"], {"a": {"w": 1, "v": 1}, "r": "wv"})
                    self.assertEqual(m_dqn["ag"], {"eps": 0.1235, "u": 42, "l": 0.0543, "bs": 97, "lf": 9.877, "bf": 12.346})

                    backend._reset_aux_stats()
                    backend._unpack_aux_stats(m_dqn)
                    self.assertEqual([h.score for h in backend.board_histories.get(10, [])], [90, 97])
                    self.assertEqual(backend.board_histories.get(20, []), [])
                    self.assertEqual(backend.history, [])
                    self.assertEqual(backend.decision_stats["deaths"]["all"].get("victory"), 1)
                    self.assertEqual(list(backend.decision_stats["deaths"]["recent"]), ["wall_collision", "victory"])
                    self.assertAlmostEqual(backend.agent.epsilon, 0.1235, places=4)
                    self.assertEqual(backend.agent.total_updates, 42)
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_eval_greedy_progress_callbacks_and_batched_ppo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "ppo"})["ok"])
                    ppo_events: list[dict[str, object]] = []
                    ppo_res = backend._run_greedy_eval_sync(episodes=4, progress_callback=ppo_events.append)
                    self.assertIsNotNone(ppo_res)
                    assert ppo_res is not None
                    self.assertEqual(ppo_res["agent_kind"], "ppo")
                    self.assertEqual(ppo_res["episodes"], 4)
                    self.assertGreaterEqual(len(ppo_events), 2)
                    self.assertTrue(all(bool(ev.get("batched")) for ev in ppo_events))
                    self.assertEqual(ppo_events[-1]["completed_episodes"], 4)
                    self.assertEqual(ppo_events[-1]["total_episodes"], 4)
                    self.assertAlmostEqual(float(ppo_events[-1]["progress_pct"]), 100.0, places=1)
                    pcts = [float(ev["progress_pct"]) for ev in ppo_events]
                    self.assertEqual(pcts, sorted(pcts))

                    self.assertTrue(backend.handle_command({"type": "eval_greedy", "value": {"episodes": 3, "sync": True}})["ok"])
                    snap_after = backend.frame_snapshot()
                    self.assertFalse(snap_after["stats"]["eval_running"])
                    self.assertIsNone(snap_after["stats"]["eval_progress"])
                    self.assertIsNotNone(snap_after["stats"]["last_eval_result"])
                    self.assertEqual(snap_after["stats"]["last_eval_result"]["episodes"], 3)

                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "dqn"})["ok"])
                    dqn_events: list[dict[str, object]] = []
                    dqn_res = backend._run_greedy_eval_sync(episodes=3, progress_callback=dqn_events.append)
                    self.assertIsNotNone(dqn_res)
                    assert dqn_res is not None
                    self.assertEqual(dqn_res["agent_kind"], "dqn")
                    self.assertEqual(dqn_res["episodes"], 3)
                    self.assertGreaterEqual(len(dqn_events), 2)
                    self.assertTrue(all(not bool(ev.get("batched")) for ev in dqn_events))
                    self.assertEqual(dqn_events[-1]["completed_episodes"], 3)
                    self.assertAlmostEqual(float(dqn_events[-1]["progress_pct"]), 100.0, places=1)
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_weight_files_create_copy_switch_delete_and_multiboard_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "ppo"})["ok"])
                    snap_def = backend.frame_snapshot()
                    self.assertEqual(snap_def["weights"]["active"], "snake_ppo.pt")
                    self.assertTrue(snap_def["weights"]["is_default"])
                    self.assertNotIn("files", snap_def["weights"])
                    state_lite = backend.state_snapshot(include_network=False, include_details=False, include_weights=False)
                    self.assertNotIn("files", state_lite["weights"])
                    state_def = backend.state_snapshot(include_network=False, include_details=True)
                    self.assertEqual(state_def["weights"]["active"], "snake_ppo.pt")
                    self.assertTrue(state_def["weights"]["files"])
                    self.assertFalse(backend.handle_command({"type": "delete_weight_file", "value": "snake_ppo.pt"})["ok"])

                    with backend.lock:
                        backend._record_training_completion(
                            {"score": 88, "step_count": 310, "reason": "wall_collision", "board_size": 10},
                            update_death_snapshot=False,
                        )
                        self.assertEqual(backend.best_score, 88)
                        self.assertTrue(backend.ppo_multiboard)

                    res_new = backend.handle_command({"type": "create_weight_file", "value": {"name": "no_multi", "copy": False}})
                    self.assertTrue(res_new["ok"])
                    self.assertTrue((tmp / "snake_ppo_no_multi.pt").exists())
                    self.assertEqual(res_new["state"]["weights"]["active"], "snake_ppo_no_multi.pt")
                    self.assertFalse(res_new["state"]["weights"]["is_default"])
                    self.assertEqual(backend.best_score, 0)
                    self.assertEqual(len(backend.history), 0)

                    self.assertTrue(backend.handle_command({"type": "set_ppo_multiboard", "value": False})["ok"])
                    with backend.lock:
                        backend._record_training_completion(
                            {"score": 19, "step_count": 70, "reason": "body_collision", "board_size": 10},
                            update_death_snapshot=False,
                        )

                    # Switching back to default restores default weights stats AND ppo_multiboard=True
                    res_back_def = backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})
                    self.assertTrue(res_back_def["ok"])
                    self.assertTrue(backend.ppo_multiboard)
                    self.assertTrue(backend.training_runner.is_multiboard)
                    self.assertEqual(backend.best_score, 88)
                    self.assertEqual([h.score for h in backend.history], [88])

                    # Switching back to no_multi restores ppo_multiboard=False AND no_multi's stats
                    res_to_nm = backend.handle_command({"type": "set_weight_file", "value": "snake_ppo_no_multi.pt"})
                    self.assertTrue(res_to_nm["ok"])
                    self.assertFalse(backend.ppo_multiboard)
                    self.assertFalse(backend.training_runner.is_multiboard)
                    self.assertEqual(backend.best_score, 19)
                    self.assertEqual([h.score for h in backend.history], [19])

                    # Check per-file multiboard and episodes metadata in weights.files
                    files_by_name = {item["name"]: item for item in res_to_nm["state"]["weights"]["files"]}
                    self.assertTrue(files_by_name["snake_ppo.pt"]["multiboard"])
                    self.assertEqual(files_by_name["snake_ppo.pt"]["episodes"], 1)
                    self.assertFalse(files_by_name["snake_ppo_no_multi.pt"]["multiboard"])
                    self.assertEqual(files_by_name["snake_ppo_no_multi.pt"]["episodes"], 1)

                    # Clone an INACTIVE file explicitly via source while snake_ppo.pt is active
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    res_clone_src = backend.handle_command({
                        "type": "create_weight_file",
                        "value": {"name": "nm_clone", "copy": True, "source": "snake_ppo_no_multi.pt"},
                    })
                    self.assertTrue(res_clone_src["ok"])
                    self.assertTrue((tmp / "snake_ppo_nm_clone.pt").exists())
                    self.assertFalse(backend.ppo_multiboard)
                    self.assertEqual(backend.best_score, 19)

                    # Rename active clone -> nm_renamed, and reject renaming default weights
                    self.assertFalse(
                        backend.handle_command({
                            "type": "rename_weight_file",
                            "value": {"old_name": "snake_ppo.pt", "new_name": "bad"},
                        })["ok"]
                    )
                    res_ren_active = backend.handle_command({
                        "type": "rename_weight_file",
                        "value": {"old_name": "snake_ppo_nm_clone.pt", "new_name": "nm_renamed"},
                    })
                    self.assertTrue(res_ren_active["ok"])
                    self.assertFalse((tmp / "snake_ppo_nm_clone.pt").exists())
                    self.assertTrue((tmp / "snake_ppo_nm_renamed.pt").exists())
                    self.assertEqual(res_ren_active["state"]["weights"]["active"], "snake_ppo_nm_renamed.pt")

                    # Copy default into 20x20_ft, then rename inactive nm_renamed -> nm_final
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    res_copy = backend.handle_command({"type": "create_weight_file", "value": {"name": "20x20_ft", "copy": True}})
                    self.assertTrue(res_copy["ok"])
                    self.assertTrue((tmp / "snake_ppo_20x20_ft.pt").exists())
                    self.assertEqual(backend.best_score, 88)
                    self.assertTrue(backend.ppo_multiboard)
                    self.assertFalse(backend.handle_command({"type": "create_weight_file", "value": {"name": "20x20_ft", "copy": True}})["ok"])
                    res_ren_inactive = backend.handle_command({
                        "type": "rename_weight_file",
                        "value": {"old_name": "snake_ppo_nm_renamed.pt", "new_name": "nm_final"},
                    })
                    self.assertTrue(res_ren_inactive["ok"])
                    self.assertFalse((tmp / "snake_ppo_nm_renamed.pt").exists())
                    self.assertTrue((tmp / "snake_ppo_nm_final.pt").exists())
                    self.assertEqual(res_ren_inactive["state"]["weights"]["active"], "snake_ppo_20x20_ft.pt")
                    stats_after_rename = json.loads((tmp / "snake_model_stats.json").read_text(encoding="utf-8"))
                    self.assertIn("snake_ppo_nm_final", stats_after_rename.get("models", {}))
                    self.assertNotIn("snake_ppo_nm_renamed", stats_after_rename.get("models", {}))

                    # Switch across DQN without losing PPO weight stats in snake_model_stats.json
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "dqn"})["ok"])
                    res_dqn_new = backend.handle_command({"type": "create_weight_file", "value": {"name": "exp1", "copy": False}})
                    self.assertTrue(res_dqn_new["ok"])
                    self.assertTrue((tmp / "snake_dqn_exp1.pt").exists())
                    self.assertTrue(backend.handle_command({"type": "delete_weight_file", "value": "snake_dqn_exp1.pt"})["ok"])
                    self.assertFalse((tmp / "snake_dqn_exp1.pt").exists())
                    self.assertEqual(backend._checkpoint_path().name, "snake_dqn.pt")

                    # Create file with explicit multiboard=False while active default stays multiboard=True
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "ppo"})["ok"])
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    self.assertTrue(backend.ppo_multiboard)
                    res_explicit = backend.handle_command({
                        "type": "create_weight_file",
                        "value": {"name": "nm_explicit", "copy": False, "multiboard": False},
                    })
                    self.assertTrue(res_explicit["ok"])
                    self.assertFalse(backend.ppo_multiboard)
                    exp_files = {item["name"]: item for item in res_explicit["state"]["weights"]["files"]}
                    self.assertTrue(exp_files["snake_ppo.pt"]["multiboard"])
                    self.assertFalse(exp_files["snake_ppo_nm_explicit.pt"]["multiboard"])

                    # Switch back to default, then toggle inactive nm_explicit multiboard=True without altering default
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    res_toggle_inactive = backend.handle_command({
                        "type": "set_ppo_multiboard",
                        "value": {"value": True, "file": "snake_ppo_nm_explicit.pt"},
                    })
                    self.assertTrue(res_toggle_inactive["ok"])
                    self.assertTrue(backend.ppo_multiboard)
                    toggled_files = {item["name"]: item for item in res_toggle_inactive["state"]["weights"]["files"]}
                    self.assertTrue(toggled_files["snake_ppo_nm_explicit.pt"]["multiboard"])
                    self.assertTrue(backend.handle_command({"type": "delete_weight_file", "value": "snake_ppo_nm_explicit.pt"})["ok"])

                    # Delete snake_ppo_no_multi.pt while active -> deletes file & stats key and falls back to snake_ppo.pt
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "ppo"})["ok"])
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo_no_multi.pt"})["ok"])
                    res_del = backend.handle_command({"type": "delete_weight_file", "value": "snake_ppo_no_multi.pt"})
                    self.assertTrue(res_del["ok"])
                    self.assertFalse((tmp / "snake_ppo_no_multi.pt").exists())
                    self.assertEqual(backend._checkpoint_path().name, "snake_ppo.pt")

                    # Greedy eval result persists per weight file across switches and backend restarts
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo_20x20_ft.pt"})["ok"])
                    res_eval = backend.handle_command({"type": "eval_greedy", "value": {"episodes": 2, "sync": True}})
                    self.assertTrue(res_eval["ok"])
                    saved_eval = res_eval["state"]["stats"]["last_eval_result"]
                    self.assertIsNotNone(saved_eval)
                    self.assertEqual(saved_eval["episodes"], 2)

                    # Switching to snake_ppo.pt clears view (no eval saved there); switching back restores 20x20_ft's eval
                    self.assertTrue(backend.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    self.assertIsNone(backend.last_eval_result)
                    res_back_ft = backend.handle_command({"type": "set_weight_file", "value": "snake_ppo_20x20_ft.pt"})
                    self.assertTrue(res_back_ft["ok"])
                    self.assertIsNotNone(backend.last_eval_result)
                    self.assertEqual(backend.last_eval_result["episodes"], 2)

                    stats_store = json.loads((tmp / "snake_model_stats.json").read_text(encoding="utf-8"))
                    models = stats_store.get("models", {})
                    self.assertNotIn("snake_ppo_no_multi", models)
                    self.assertIn("snake_ppo_20x20_ft", models)
                    self.assertIn("snake_ppo", models)
                    self.assertIn("ev", models["snake_ppo_20x20_ft"])
                finally:
                    backend.shutdown(fast=False)

                # Restarting backend restores last_eval_result from snake_model_stats.json while training episode hasn't changed
                backend_restarted = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertEqual(backend_restarted._checkpoint_path().name, "snake_ppo_20x20_ft.pt")
                    self.assertIsNotNone(backend_restarted.last_eval_result)
                    self.assertEqual(backend_restarted.last_eval_result["episodes"], 2)
                    self.assertEqual(backend_restarted.last_eval_result["model_episode"], backend_restarted.episode_counter)

                    # Simulate further training -> switching/saving & restarting must prune stale eval
                    with backend_restarted.lock:
                        backend_restarted._record_training_completion(
                            {"score": 90, "step_count": 320, "reason": "apple_cap", "board_size": 10},
                            update_death_snapshot=False,
                        )
                    self.assertTrue(backend_restarted.handle_command({"type": "set_weight_file", "value": "snake_ppo.pt"})["ok"])
                    self.assertTrue(backend_restarted.handle_command({"type": "set_weight_file", "value": "snake_ppo_20x20_ft.pt"})["ok"])
                    self.assertIsNone(backend_restarted.last_eval_result)
                    stats_pruned = json.loads((tmp / "snake_model_stats.json").read_text(encoding="utf-8"))
                    self.assertNotIn("ev", stats_pruned.get("models", {}).get("snake_ppo_20x20_ft", {}))
                finally:
                    backend_restarted.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths

    def test_polish_mining_aborts_immediately_and_switches_cancel_eval(self) -> None:
        import time
        from snake_lab.ppo import ParallelPPORunner, mine_greedy_failures_ponr

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    self.assertTrue(backend.handle_command({"type": "set_agent_kind", "value": "ppo"})["ok"])
                    assert isinstance(backend.agent, PPOAgent)
                    assert isinstance(backend.training_runner, ParallelPPORunner)

                    # 1. Polish mining must abort immediately when should_abort() turns True
                    t0 = time.perf_counter()
                    abort_res = mine_greedy_failures_ponr(
                        backend.agent,
                        backend.training_runner,
                        board_size=10,
                        episodes=192,
                        batch_envs=64,
                        mine_seed=12345,
                        should_abort=lambda: True,
                    )
                    self.assertTrue(abort_res["aborted"])
                    self.assertLess(time.perf_counter() - t0, 0.5)

                    # 2. Switching board size or agent cancels a running async greedy eval immediately
                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 30})["ok"])
                    started_eval = backend._start_greedy_eval(episodes=20, sync=False)
                    self.assertTrue(started_eval)
                    self.assertTrue(backend._eval_running)
                    cancel_evt = backend._eval_cancel_event

                    res_board = backend.handle_command({"type": "set_board_size", "value": 10})
                    self.assertTrue(res_board["ok"])
                    self.assertTrue(cancel_evt.is_set())
                    self.assertFalse(backend._eval_running)
                    self.assertIsNone(backend._eval_progress)
                    self.assertIsNone(backend.last_eval_result)

                    self.assertTrue(backend.handle_command({"type": "set_board_size", "value": 30})["ok"])
                    started_eval2 = backend._start_greedy_eval(episodes=20, sync=False)
                    self.assertTrue(started_eval2)
                    cancel_evt2 = backend._eval_cancel_event
                    res_agent = backend.handle_command({"type": "set_agent_kind", "value": "dqn"})
                    self.assertTrue(res_agent["ok"])
                    self.assertTrue(cancel_evt2.is_set())
                    self.assertFalse(backend._eval_running)
                    self.assertIsNone(backend._eval_progress)
                    self.assertIsNone(backend.last_eval_result)
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths


    def test_module_restart_command_uses_dash_m(self) -> None:
        from unittest.mock import patch

        args = web_api.argparse.Namespace(host="127.0.0.1", port=8000, force_cpu=True, allow_gpu=False)
        with patch.object(sys, "argv", [str(PROJECT_ROOT / "snake_lab" / "__main__.py")]):
            cmd = web_api.backend_process_command(args)
        self.assertEqual(cmd[:3], [sys.executable, "-m", "snake_lab"])
        self.assertIn("--force-cpu", cmd)

    def test_ppo_checkpoint_stats_precedence_and_showcase_death_reward(self) -> None:
        from snake_lab.config import DEATH_PENALTY

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_paths = (
                web_backend.RUNTIME_DIR,
                web_backend.AUX_STATS_PATH,
                web_backend.ACTIVE_CONTEXT_PATH,
                web_backend.PID_PATH,
                web_backend.PERF_LOG_PATH,
            )
            web_backend.RUNTIME_DIR = tmp
            web_backend.AUX_STATS_PATH = tmp / "snake_model_stats.json"
            web_backend.ACTIVE_CONTEXT_PATH = tmp / "active_context.json"
            web_backend.PID_PATH = tmp / ".web_backend.pid"
            web_backend.PERF_LOG_PATH = tmp / "backend_perf.log"

            try:
                ppo = PPOAgent(device=torch.device("cpu"))
                ppo.total_updates = 5123
                ppo.best_fill_ratio = 0.45
                ppo.best_fill_by_board = {10: 0.45}
                ppo.best_avg_score = 42.0
                ckpt = ppo.export_checkpoint()
                ckpt["arch_signature"] = web_backend.PPO_ARCH_SIGNATURE
                torch.save(ckpt, tmp / "snake_ppo.pt")

                # Write stale snake_model_stats.json with conflicting total_updates / best_fill_ratio
                (tmp / "snake_model_stats.json").write_text(
                    json.dumps({
                        "v": 2,
                        "models": {
                            "snake_ppo": {
                                "ep": 10,
                                "bs": 50,
                                "bbs": {"10": 50},
                                "fit": -0.5,
                                "mb": True,
                                "ag": {"u": 99, "bas": 95.0, "bfr": 0.98, "v": 1.25},
                            }
                        },
                    }),
                    encoding="utf-8",
                )
                (tmp / "active_context.json").write_text(
                    json.dumps({"agent_kind": "ppo", "mode": "ai", "board_size": 10}),
                    encoding="utf-8",
                )

                backend = web_backend.SnakeWebBackend(force_cpu=True)
                try:
                    assert isinstance(backend.agent, PPOAgent)
                    # .pt checkpoint must win over stale stats.json for training state
                    self.assertEqual(backend.agent.total_updates, 5123)
                    self.assertAlmostEqual(backend.agent.best_fill_ratio, 0.45, places=4)
                    self.assertAlmostEqual(backend.agent.best_avg_score, 42.0, places=3)
                    self.assertEqual(backend.episode_counter, 10)

                    # Showcase PPO death must produce exact -DEATH_PENALTY with no phantom risk penalties
                    with backend.lock:
                        backend.game.score = 12
                        backend.game.snake = [(9, 0), (8, 0), (8, 1), (9, 1), (9, 2)]
                        backend.game.direction = 1
                        backend.game.food = (0, 9)
                        backend.game._clear_observation_cache()
                        backend._perform_ppo_showcase_step()
                        self.assertAlmostEqual(backend.live_reward, -float(DEATH_PENALTY), places=4)
                        self.assertNotIn("tail_loss", backend.last_penalty_reasons)
                        self.assertNotIn("tail_close", backend.last_penalty_reasons)
                        self.assertNotIn("partition", backend.last_penalty_reasons)
                        self.assertNotIn("pocket_split", backend.last_penalty_reasons)
                finally:
                    backend.shutdown(fast=False)
            finally:
                (
                    web_backend.RUNTIME_DIR,
                    web_backend.AUX_STATS_PATH,
                    web_backend.ACTIVE_CONTEXT_PATH,
                    web_backend.PID_PATH,
                    web_backend.PERF_LOG_PATH,
                ) = orig_paths


if __name__ == "__main__":
    unittest.main()
