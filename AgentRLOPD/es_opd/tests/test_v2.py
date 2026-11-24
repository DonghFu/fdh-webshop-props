import json
import sys
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from es_opd.core import EntropySchedule, blend_route_with_uniform, late_stage_progress
from es_opd.health import ValidationHealth
from es_opd.evaluation import check_fixed_game, select_panel, write_panel
from es_opd.launch import ROOT, make_overrides, verify_fork_config
from es_opd.tests.test_integration_cpu import Proto, batch, body
from es_opd.validation import validate_config


def test_report_deduplicates_steps_and_separates_eval_time(tmp_path, capsys):
    from es_opd.report import report

    rows = [
        {"step": 1, "val/success_rate": .1, "timing_s/step": 999},
        {"step": 1, "val/success_rate": .5, "timing_s/step": 100, "timing_s/testing": 20},
        {"step": 2, "val/success_rate": .25, "timing_s/step": 80, "timing_s/save_checkpoint": 10},
    ]
    (tmp_path / "iteration_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "global_step_1/actor").mkdir(parents=True)
    report(tmp_path)
    output = capsys.readouterr().out
    assert "2 completed steps" in output
    assert "BEST step=1 success=50.00% checkpoint_exists=True" in output
    assert "LAST step=2 success=25.00%" in output
    assert "subtract eval/save): 75.00 sec" in output


def test_fixed_panel_reproducibility_uniqueness_and_existing_manifest(tmp_path):
    games = [f"/tasks/{i}/game.tw-pddl" for i in range(140)]
    selected = select_panel(games, 128, 1000)
    assert selected == select_panel(games[::-1], 128, 1000)
    assert len(set(selected)) == 128
    assert select_panel(games, 16, 1000) == selected[:16]
    path = tmp_path / "eval_panel.json"
    write_panel(path, selected, 1000)
    write_panel(path, selected, 1000)
    assert json.loads(path.read_text())["count"] == 128
    with pytest.raises(ValueError, match="changed"):
        write_panel(path, selected[::-1], 1000)
    with pytest.raises(ValueError, match="unique tasks"):
        select_panel(games, 200, 1000)
    check_fixed_game({"extra.gamefile": [selected[0]]}, selected[0])
    with pytest.raises(RuntimeError):
        check_fixed_game({"extra.gamefile": [selected[1]]}, selected[0])


def test_actual_worker_pins_task_and_reseeds_without_mutating_base():
    class Env:
        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            return ["observation"], {"extra.gamefile": [self.game]}

    class Base:
        game_files = ["first", "second"]

        def init_env(self, batch_size):
            e = Env()
            e.game = self.game_files[0]
            return e

    import ast
    path = ROOT / "agent_system/environments/env_package/alfworld/envs.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AlfworldWorker")
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    base = Base()
    worker = ns["AlfworldWorker"]({}, 1000, base, fixed_game_file="second")
    for _ in range(3):
        assert worker.reset()[1]["extra.gamefile"] == ["second"]
    assert base.game_files == ["first", "second"]


@pytest.mark.parametrize("preset", ["grpo", "sdar", "sdar_matched", "full", "fkl_uniform_v2", "fkl_route_v2", "ab_route_v2", "fkl_route_to_uniform", "fkl_route_decay_coef"])
def test_v2_launch_protocol_and_controlled_presets(preset):
    args = SimpleNamespace(env="alfworld", smoke=False, preset=preset, model="/models/Qwen", name="v2", seed=2, resume=False, v2=True)
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="es_opd", overrides=make_overrides(args, []))
    validate_config(cfg)
    assert cfg.env.alfworld.fixed_eval and cfg.env.alfworld.eval_panel_seed == 1000
    assert not cfg.actor_rollout_ref.rollout.val_kwargs.do_sample
    assert cfg.algorithm.es_opd.policy_global_token_mean
    assert cfg.algorithm.es_opd.reuse_distribution_forward
    assert cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 4


def test_8b_stable_preset_preserves_route_objective_and_sets_recovery_guards():
    args = SimpleNamespace(env="alfworld", smoke=False, preset="fkl_route_8b_stable",
                           model="/models/Qwen3-8B", name="8b_stable", seed=0,
                           resume=False, v2=True)
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="es_opd", overrides=make_overrides(args, []))
    validate_config(cfg)
    assert cfg.algorithm.es_opd.method == "es_opd"
    assert cfg.algorithm.es_opd.routing == "quadrant"
    assert cfg.algorithm.es_opd.divergence == "fkl"
    assert cfg.algorithm.es_opd.successful_episodes_only
    assert cfg.algorithm.es_opd.use_gap_gate
    assert not cfg.actor_rollout_ref.actor.use_invalid_action_penalty
    assert cfg.actor_rollout_ref.actor.entropy_coeff == .005
    assert cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 2
    assert cfg.actor_rollout_ref.rollout.temperature == .7
    assert cfg.actor_rollout_ref.rollout.top_p == .8
    assert cfg.actor_rollout_ref.rollout.top_k == 20
    assert not cfg.actor_rollout_ref.rollout.val_kwargs.do_sample
    args.v2 = False
    with pytest.raises(ValueError, match="requires --v2"):
        make_overrides(args, [])


def test_late_stage_schedule_and_weight_blend_preserve_endpoint_objectives():
    import torch.nn.functional as F

    mask = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.bool)
    route = torch.tensor([[0., .25, 99., 0.], [1., 99., .5, 0.]])
    assert [late_stage_progress(s, 80, 130) for s in (1, 80, 105, 130, 150)] == [0, 0, .5, 1, 1]
    z = torch.randn(2, 4, 6, requires_grad=True)
    q = F.log_softmax(torch.randn(2, 4, 6), -1)
    loss_at_token = (q.exp() * (q - F.log_softmax(z, -1))).sum(-1)
    route_mean = (route.masked_fill(~mask, 0) * loss_at_token).sum() / route.masked_fill(~mask, 0).sum()
    uniform_mean = (mask * loss_at_token).sum() / mask.sum()
    for fraction in (0, .25, .5, 1):
        mixed = blend_route_with_uniform(route, mask, fraction)
        actual = (mixed * loss_at_token).sum() / mixed.sum()
        expected = (1 - fraction) * route_mean + fraction * uniform_mean
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, z, retain_graph=True)[0],
                                   torch.autograd.grad(expected, z, retain_graph=True)[0])
        assert mixed[~mask].sum() == 0
        assert mixed.sum() == mask.sum()
    torch.testing.assert_close(blend_route_with_uniform(torch.zeros_like(route), mask, 0), mask.float())
    with pytest.raises(ValueError):
        late_stage_progress(90, 130, 80)


@pytest.mark.parametrize("preset", ["fkl_route_to_uniform", "fkl_route_decay_coef"])
def test_late_stage_presets_only_change_late_mode(preset):
    from es_opd.validation import configure_preset

    original = configure_preset({}, "fkl_route_v2")
    late = configure_preset({}, preset)
    assert {k: v for k, v in late.items() if k != "late_stage_mode"} == original


def test_late_stage_invalid_window_rejected():
    args = SimpleNamespace(env="alfworld", smoke=False, preset="fkl_route_to_uniform",
                           model="/models/Qwen", name="bad", seed=0, resume=False, v2=True)
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="es_opd", overrides=make_overrides(args, []))
    cfg.algorithm.es_opd.late_stage_end = cfg.algorithm.es_opd.late_stage_start
    with pytest.raises(ValueError, match="late_stage_start"):
        validate_config(cfg)


def test_explicit_late_stage_fork_launch_sets_source_and_requires_new_method(tmp_path):
    source = tmp_path / "global_step_80"
    (source / "actor").mkdir(parents=True)
    (source / "es_opd_state.json").write_text(json.dumps({"schedule": {"step": 80}}))
    (source / "data.pt").touch()
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (source / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").touch()
    args = SimpleNamespace(env="alfworld", smoke=False, preset="fkl_route_to_uniform",
                           model="/models/Qwen", name="fork", seed=0, resume=False,
                           v2=True, fork_from=str(source))
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        args.preset, args.fork_from = "fkl_route_v2", None
        source_cfg = compose(config_name="es_opd", overrides=make_overrides(args, []))
        OmegaConf.save(source_cfg, source.parent / "es_opd_resolved.yaml")
        args.preset, args.fork_from = "fkl_route_to_uniform", str(source)
        cfg = compose(config_name="es_opd", overrides=make_overrides(args, []))
        validate_config(cfg)
        verify_fork_config(cfg, source)
        assert cfg.trainer.resume_mode == "resume_path"
        assert cfg.trainer.resume_from_path == str(source)
        assert cfg.algorithm.es_opd.allow_late_stage_fork
        cfg.actor_rollout_ref.actor.optim.lr = .003
        with pytest.raises(ValueError, match="differs beyond"):
            verify_fork_config(cfg, source)
        args.preset = "fkl_route_v2"
        with pytest.raises(ValueError, match="late-stage preset"):
            validate_config(compose(config_name="es_opd", overrides=make_overrides(args, [])))


def test_existing_v2_checkpoint_resumes_with_new_optional_defaults(tmp_path):
    import ast
    from pathlib import Path

    source = ROOT / "es_opd/trainer.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ESOPDRayTrainer")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_load_checkpoint")

    class Base:
        def _load_checkpoint(self):
            return "base-result"

    synthetic = ast.ClassDef(name="ESOPDRayTrainer", bases=[ast.Name(id="Base", ctx=ast.Load())],
                             keywords=[], body=[method], decorator_list=[])
    ns = {"Base": Base, "Path": Path, "json": json, "EntropySchedule": EntropySchedule,
          "ValidationHealth": ValidationHealth}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[synthetic], type_ignores=[])), str(source), "exec"), ns)
    owner = ns["ESOPDRayTrainer"]()
    owner.global_steps = 5
    owner.config = OmegaConf.create({"trainer": {"resume_mode": "disable", "default_local_dir": str(tmp_path)}})
    owner.es_cfg = {"method": "es_opd", "coef": .001, "late_stage_mode": "none",
                    "late_stage_start": 80, "late_stage_end": 130, "allow_late_stage_fork": False,
                    "successful_episodes_only": False, "abort_on_collapse": False,
                    "collapse_min_best": .5, "collapse_max_current": .1, "collapse_patience": 2}
    old_cfg = {"method": "es_opd", "coef": .001}
    state = {"config": old_cfg, "schedule": {"ema": .5, "step": 5, "coefficient": .001}}
    folder = tmp_path / "global_step_5"
    folder.mkdir()
    (folder / "es_opd_state.json").write_text(json.dumps(state))
    assert owner._load_checkpoint() == "base-result"
    assert owner.es_schedule.step == 5
    assert owner.es_health.best == 0
    owner.es_cfg["late_stage_mode"] = "route_to_uniform"
    with pytest.raises(ValueError, match="config differs"):
        owner._load_checkpoint()
    owner.config.trainer.resume_mode = "resume_path"
    owner.config.trainer.resume_from_path = str(folder)
    owner.es_cfg["allow_late_stage_fork"] = True
    assert owner._load_checkpoint() == "base-result"
    owner.es_cfg["coef"] = .003
    with pytest.raises(ValueError, match="config differs"):
        owner._load_checkpoint()


@pytest.mark.parametrize("late_mode,step", [("none", 1), ("route_to_uniform", 105), ("coef_decay", 105)])
def test_distribution_cache_replaces_old_forward_without_changing_routes(monkeypatch, tmp_path, late_mode, step):
    from es_opd.core import build_routes

    fake = ModuleType("verl")
    fake.DataProto = SimpleNamespace(from_dict=lambda tensors, meta_info=None: SimpleNamespace(batch=tensors, meta_info=meta_info))
    monkeypatch.setitem(sys.modules, "verl", fake)
    ns = dict(torch=torch, build_routes=build_routes, json=json,
              blend_route_with_uniform=blend_route_with_uniform, late_stage_progress=late_stage_progress)
    from pathlib import Path
    ns["Path"] = Path
    old = body("es_opd/trainer.py", "_compute_old_log_probs", ns)
    teacher = body("es_opd/trainer.py", "_get_training_teacher_log_probs", ns)

    class Owner:
        pass

    owner = Owner()
    owner.es_cfg = {"method": "es_opd", "reuse_distribution_forward": True, "coef": .01,
                    "schedule": "fixed", "late_stage_mode": late_mode,
                    "late_stage_start": 80, "late_stage_end": 130}
    owner.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"temperature": 1.}}, "trainer": {"default_local_dir": str(tmp_path)}})
    owner.es_schedule = EntropySchedule()
    owner.global_steps = step
    owner._es_forward_cache = None
    calls = []
    lp = torch.randn(4, 3, 4).log_softmax(-1)
    p = SimpleNamespace(batch={"es_logp": lp, "es_entropy": torch.rand(4, 3), "es_sample_logp": lp[..., 0]})
    q = SimpleNamespace(batch={"es_logp": torch.randn(4, 3, 4).log_softmax(-1), "es_sample_logp": lp[..., 0] + .2, "es_entropy": torch.rand(4, 3)})
    def collect(self, batch):
        calls.append("teacher_and_student")
        return q, p, {}
    owner._collect_distributions = MethodType(collect, owner)
    data = Proto(batch())
    data.batch["response_mask"] = data.batch["loss_mask"][:, -3:]
    result = old(owner, data)
    torch.testing.assert_close(result.batch["old_log_probs"], p.batch["es_sample_logp"])
    data.batch["old_log_probs"] = result.batch["old_log_probs"]
    _, metrics = teacher(owner, data)
    expected, alpha, zones, _ = build_routes(p.batch["es_entropy"], p.batch["es_logp"], q.batch["es_logp"],
        q.batch["es_sample_logp"] - p.batch["es_sample_logp"], data.batch["response_mask"].bool(), owner.es_cfg)
    if late_mode == "route_to_uniform":
        expected = blend_route_with_uniform(expected, data.batch["response_mask"].bool(), .5)
    torch.testing.assert_close(data.batch["es_weights"], expected)
    torch.testing.assert_close(data.batch["es_alpha"], alpha)
    torch.testing.assert_close(data.batch["es_zone"], zones)
    assert owner._es_forward_cache is None and len(calls) == 1
    assert metrics["es_opd/enabled"] == 1
    if late_mode == "coef_decay":
        assert owner.es_schedule.coefficient == pytest.approx(.005)
    elif late_mode == "route_to_uniform":
        assert metrics["es_opd/late_stage_progress"] == .5
        assert owner.es_schedule.coefficient == pytest.approx(.01)
