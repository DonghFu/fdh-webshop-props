"""AppWorld split/group/tail/reward/span contracts without GPU dependencies."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_system.appworld_client import AppWorldClient
from agent_system.evaluation.appworld import appworld_episode_metrics
from benchmark.appworld_matrix import (
    command,
    resolve,
    validate_checkpoint,
    archive_startup_failure,
    MODELS,
    METHODS,
    ROOT,
)
from agent_system.appworld_protocol import PROTOCOL, ENGINE_VERSION, state_anchor


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AppWorldTest(unittest.TestCase):
    def test_retry_archives_only_matching_pretraining_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "gigpo"
            run.mkdir()
            (run / "failed.json").write_text('{"error":"Address already in use"}')
            (run / "resolved.yaml").write_text("original configuration")
            self.assertIsNone(archive_startup_failure(run, True, True, False))
            self.assertIsNone(archive_startup_failure(run, False, True, True))
            self.assertIsNone(archive_startup_failure(run, True, False, True))
            archived = archive_startup_failure(run, True, True, True)
            self.assertFalse(run.exists())
            self.assertEqual(
                (archived / "resolved.yaml").read_text(), "original configuration"
            )
            self.assertEqual(
                json.loads((archived / "failed.json").read_text())["error"],
                "Address already in use",
            )
            for artifact in [
                "train.log",
                "completed.json",
                "latest_checkpointed_iteration.txt",
                "global_step_1",
            ]:
                run.mkdir()
                (run / "failed.json").write_text("{}")
                path = run / artifact
                (
                    path.mkdir()
                    if artifact.startswith("global_step_")
                    else path.write_text("existing")
                )
                self.assertIsNone(
                    archive_startup_failure(run, True, True, True), artifact
                )
                self.assertTrue(path.exists())
                path.rmdir() if path.is_dir() else path.unlink()
                (run / "failed.json").unlink()
                run.rmdir()

    def test_checkpoint_refuses_wrong_method_model_or_incomplete_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            path = run / "global_step_150"
            (path / "actor").mkdir(parents=True)
            model = run / "Qwen3-4B"
            (run / "launch.json").write_text(
                json.dumps(
                    dict(
                        method="grpo",
                        model=str(model),
                        protocol=PROTOCOL,
                        engine_version=ENGINE_VERSION,
                    )
                )
            )
            (run / "latest_checkpointed_iteration.txt").write_text("150")
            for i in range(8):
                (path / "actor" / f"model_world_size_8_rank_{i}.pt").write_bytes(
                    b"fixture"
                )
            self.assertEqual(validate_checkpoint(path, "grpo", model), path.resolve())
            with self.assertRaises(ValueError):
                validate_checkpoint(path, "sdar", model)
            with self.assertRaises(ValueError):
                validate_checkpoint(path, "grpo", run / "Qwen3-8B")
            (path / "actor/model_world_size_8_rank_7.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_checkpoint(path, "grpo", model)

    def test_three_scales_seven_methods_smoke_full_and_common_envelope(self):
        for size in MODELS:
            for method in METHODS:
                for stage in ("smoke", "full"):
                    with self.subTest(size=size, method=method, stage=stage):
                        cfg = resolve(
                            command(
                                size,
                                method,
                                Path("/tmp/app") / size / method,
                                "/tmp/data",
                                stage=stage,
                            )
                        )
                        self.assertEqual(cfg.env.env_name, "appworld")
                        self.assertEqual(cfg.env.appworld.eval_split, "dev")
                        self.assertEqual(
                            (
                                cfg.env.max_steps,
                                cfg.env.rollout.n,
                                cfg.env.history_length,
                            ),
                            (50, 8, 4),
                        )
                        self.assertEqual(cfg.data.val_batch_size, 8)
                        self.assertEqual(
                            cfg.trainer.test_freq, 1 if stage == "smoke" else 20
                        )
                        self.assertTrue(cfg.trainer.val_before_train)
                        self.assertEqual(
                            cfg.trainer.total_training_steps,
                            1 if stage == "smoke" else 150,
                        )
                        self.assertEqual(
                            Path(cfg.actor_rollout_ref.model.path).name, MODELS[size]
                        )
                        self.assertEqual(
                            (cfg.data.max_prompt_length, cfg.data.max_response_length),
                            (8192, 1024),
                        )
                        self.assertEqual(cfg.actor_rollout_ref.rollout.n, 1)
                        self.assertFalse(
                            cfg.actor_rollout_ref.rollout.val_kwargs.do_sample
                        )
                        self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                        self.assertEqual(cfg.trainer.n_gpus_per_node, 8)
                        self.assertEqual(cfg.trainer.resume_mode, "disable")
                        self.assertNotIn("scienceworld", cfg.env)
                        if method in ("rlsd", "sdar", "agentopsd", "esopd"):
                            key = {"agentopsd": "opsd", "esopd": "es_opd"}.get(
                                method, method
                            )
                            self.assertEqual(
                                Path(cfg.algorithm[key].skills_dir),
                                ROOT / "skills/appworld",
                            )
                        if method == "gigpo":
                            self.assertEqual(cfg.algorithm.adv_estimator, "gigpo")
                        if method == "stepopsd":
                            self.assertEqual(
                                cfg.algorithm.step_opsd.stale_refresh_steps,
                                cfg.trainer.save_freq,
                            )
                        if method == "esopd":
                            self.assertEqual(cfg.algorithm.es_opd.divergence, "fkl")

    def test_test_splits_are_eval_only_and_checkpoint_is_explicit(self):
        for split in ("test_normal", "test_challenge"):
            with self.assertRaises(ValueError):
                command("4b", "grpo", "/tmp/run", "/tmp/data", eval_split=split)
            cfg = resolve(
                command(
                    "4b",
                    "grpo",
                    "/tmp/eval",
                    "/tmp/data",
                    mode="eval",
                    eval_split=split,
                    checkpoint="/tmp/global_step_150",
                )
            )
            self.assertTrue(cfg.trainer.val_only)
            self.assertEqual(cfg.trainer.resume_mode, "resume_path")
            self.assertTrue(cfg.data.val_files.endswith(f"/{split}.parquet"))
        with self.assertRaises(ValueError):
            command("4b", "grpo", "/tmp/run", "/tmp/data", checkpoint="/tmp/ckpt")

    def test_native_outcome_once_absorbing_done_and_invalid_never_executes(self):
        class Fake(AppWorldClient):
            def __init__(self):
                super().__init__("http://127.0.0.1:1", "fake", max_steps=2)
                self.calls = []

            def request(self, path, payload=None):
                self.calls.append((path, payload))
                if path == "/initialize":
                    return dict(task_id="a_1", instruction="synthetic", supervisor={})
                if path == "/execute":
                    return "synthetic observation"
                if path == "/task_completed":
                    return False
                if path == "/evaluate":
                    return dict(success=True, num_tests=1)

        c = Fake()
        c.reset("a_1")
        self.assertEqual(c.step("print(1)")[1], 0)
        self.assertEqual(c.step("", False)[1:3], (10.0, True))
        before = list(c.calls)
        self.assertEqual(c.step("mutate()")[1:3], (0.0, True))
        self.assertEqual(c.calls, before)
        self.assertEqual(sum(p == "/execute" for p, _ in c.calls), 1)
        self.assertTrue(
            next(v for p, v in c.calls if p == "/evaluate")["suppress_errors"]
        )
        self.assertNotIn(
            "ground_truth_mode", next(v for p, v in c.calls if p == "/initialize")
        )

    def test_protocol_nonempty_code_case_and_no_unsafe_fallback(self):
        mod = load_file(
            "appworld_projection_test",
            ROOT / "agent_system/environments/env_package/appworld/projection.py",
        )
        samples = [
            '<code>myID = "AbC"\nprint(myID)</code>',
            "<think>x</think>print(1)",
            "<code>  </code>",
            "<code>x=1</code><code>x=2</code>",
            "<code>print(2)",
        ]
        code, valid = mod.appworld_projection(samples)
        self.assertEqual(valid, [1, 0, 0, 0, 0])
        self.assertEqual(code[0], 'myID = "AbC"\nprint(myID)')
        self.assertEqual(code[1:], [""] * 4)

    def test_reset_follows_dataset_ids_groups_seed_and_short_last_batch(self):
        # Equal API return strings can hide different persistent REPL values.
        left = [dict(action="x=1", text_obs="")]
        right = [dict(action="x=2", text_obs="")]
        self.assertEqual(state_anchor("a_1", left), state_anchor("a_1", left))
        self.assertNotEqual(state_anchor("a_1", left), state_anchor("a_1", right))
        mod = load_file(
            "appworld_env_test",
            ROOT / "agent_system/environments/env_package/appworld/envs.py",
        )

        class Fake:
            def __init__(self, url, name, horizon, seed):
                self.seed = seed
                self.ids = []

            def reset(self, task):
                self.ids.append(task)
                return task, dict(supervisor={})

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/datasets").mkdir(parents=True)
            (root / "data/datasets/train.txt").write_text("a_1\na_2\nb_1\n")
            for t in ("a_1", "a_2", "b_1"):
                folder = root / "data/tasks" / t
                folder.mkdir(parents=True)
                (folder / "specs.json").write_text("{}")
            pool = root / "pool.json"
            pool.write_text(
                json.dumps(dict(urls=[f"http://127.0.0.1:{i}" for i in range(8)]))
            )
            with patch.object(mod, "AppWorldClient", Fake):
                env = mod.AppWorldEnvs(
                    "train", 50, 42, 2, 4, 0, port_file=pool, root=root
                )
                try:
                    args = [
                        dict(task_id=t, split="train")
                        for t in ["a_2"] * 4 + ["b_1"] * 4
                    ]
                    obs, _ = env.reset(args)
                    self.assertEqual(obs, ["a_2"] * 4 + ["b_1"] * 4)
                    self.assertEqual([w.seed for w in env.workers], [42] * 8)
                    obs, _ = env.reset(args[:4])
                    self.assertEqual(len(obs), 4)
                    with self.assertRaises(ValueError):
                        env.reset([dict(task_id="test_1", split="dev")] * 4)
                    with self.assertRaises(ValueError):
                        env.reset(args[:3])
                    with self.assertRaises(ValueError):
                        env.reset(None)
                finally:
                    env.close()

    def test_metrics_deduplicate_turns_keep57th_task_and_scenario_weights(self):
        tasks = [f"g{i//3}_{i%3+1}" for i in range(57)]
        ids = []
        ts = []
        outcomes = []
        for i, t in enumerate(tasks):
            n = i % 5 + 1
            ids += [str(i)] * n
            ts += [t] * n
            outcomes += [i != 56] * n
        result = appworld_episode_metrics(ids, ts, outcomes, tasks, tasks)
        self.assertEqual(result["val/appworld/episode_count"], 57)
        self.assertEqual(result["val/appworld/tgc"], 56 / 57)
        self.assertEqual(result["val/appworld/sgc"], 18 / 19)
        with self.assertRaises(ValueError):
            appworld_episode_metrics(ids[:-2], ts[:-2], outcomes[:-2], tasks, tasks)
        with self.assertRaises(ValueError):
            appworld_episode_metrics(
                ["x", "x"], ["a_1", "a_1"], [True, False], ["a_1"], ["a_1"]
            )
        partial = appworld_episode_metrics(
            ["x"], ["a_1"], [True], ["a_1"], ["a_1", "a_2"]
        )
        self.assertNotIn("val/appworld/sgc", partial)

    def test_stepopsd_uses_code_not_action_spans(self):
        spans = load_file(
            "appworld_span_test", ROOT / "verl/trainer/ppo/step_opsd_spans.py"
        )
        self.assertEqual(spans.span_mode("appworld"), "code_only")
        text = '<think>plan</think><code>print("CaseSensitive")</code>'
        self.assertEqual(
            spans.peer_step_text(text, "appworld"), 'print("CaseSensitive")'
        )
        self.assertIsNone(spans.peer_step_text("<action>look</action>", "appworld"))


if __name__ == "__main__":
    unittest.main()
