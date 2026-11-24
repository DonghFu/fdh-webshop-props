import json

import pytest

from es_opd.check_run import check


def test_checker_rejects_teacher_forward_only(tmp_path):
    (tmp_path / "es_opd_metrics.jsonl").write_text('{"step": 1}\n')
    with pytest.raises(FileNotFoundError, match="train.log"):
        check(tmp_path)


@pytest.mark.parametrize("eager,free_cache", [(False, False), (True, False), (False, True), (True, True)])
def test_vllm_cache_and_cuda_graph_compatibility(eager, free_cache):
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    from es_opd.launch import ROOT, make_overrides
    from es_opd.validation import validate_config

    args = SimpleNamespace(env="alfworld", smoke=True, preset="full", model="/models/Qwen", name="test", seed=0, resume=False)
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd", overrides=make_overrides(args, []))
    # The shipping defaults must satisfy this backend's actual constraint.
    assert config.actor_rollout_ref.rollout.enforce_eager
    assert config.actor_rollout_ref.rollout.free_cache_engine
    config.actor_rollout_ref.rollout.enforce_eager = eager
    config.actor_rollout_ref.rollout.free_cache_engine = free_cache
    if free_cache and not eager:
        with pytest.raises(ValueError, match="enforce_eager=True"):
            validate_config(config)
    else:
        validate_config(config)


def test_checker_requires_completed_update_and_checkpoint(tmp_path):
    row = {"actor/grad_norm": 1., "es_opd/enabled": 1., "es_opd/q1_ratio": .2,
           "es_opd/q2_ratio": .3, "es_opd/q3_ratio": .1, "es_opd/q4_ratio": .4,
           "es_opd/q4_weight": 0., "es_opd/q2_weight": 0.}
    (tmp_path / "iteration_metrics.jsonl").write_text("\n".join(json.dumps({"step": i, **row}) for i in [1, 2]))
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2")
    step = tmp_path / "global_step_2"
    step.mkdir()
    (step / "es_opd_state.json").write_text(json.dumps({"config": {"method": "es_opd", "routing": "quadrant", "q2_weight": 0}, "schedule": {"step": 2}}))
    check(tmp_path)
    row["es_opd/q4_weight"] = .1
    (tmp_path / "iteration_metrics.jsonl").write_text("\n".join(json.dumps({"step": i, **row}) for i in [1, 2]))
    with pytest.raises(ValueError, match="skipped quadrant"):
        check(tmp_path)
    (step / "es_opd_state.json").write_text(json.dumps({"config": {
        "method": "es_opd", "routing": "quadrant", "q2_weight": 0,
        "late_stage_mode": "route_to_uniform"}, "schedule": {"step": 2}}))
    check(tmp_path)
