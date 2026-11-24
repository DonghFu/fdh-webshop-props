"""Resume must fail closed on missing state or changed experiment settings."""
import json

import pytest
from omegaconf import OmegaConf

from es_opd.belief_resume import check_checkpoint


@pytest.fixture
def restore(tmp_path):
    source = tmp_path / 'full'
    checkpoint = source / 'global_step_90'
    (checkpoint / 'actor').mkdir(parents=True)
    cfg = OmegaConf.create(dict(
        trainer=dict(resume_mode='disable', resume_from_path=None,
                     default_local_dir=str(source), total_training_steps=150,
                     n_gpus_per_node=8, nnodes=1, val_before_train=True),
        algorithm=dict(es_opd=dict(coef=.001, belief_route=dict(strength=.5))),
        data=dict(apply_chat_template_kwargs=dict(enable_thinking=True)),
        actor_rollout_ref=dict(actor=dict(optim=dict(lr=1e-6))),
        ray_init=dict(namespace='original')))
    OmegaConf.save(cfg, source / 'resolved.yaml')
    (checkpoint / 'es_opd_state.json').write_text(json.dumps(dict(
        schedule=dict(step=90), config=OmegaConf.to_container(cfg.algorithm.es_opd))))
    (checkpoint / 'data.pt').write_text('fixture')
    for rank in range(8):
        for kind in ('model', 'optim', 'extra_state'):
            (checkpoint / 'actor' / f'{kind}_world_size_8_rank_{rank}.pt').write_text('fixture')
    cfg.trainer.resume_mode = 'resume_path'
    cfg.trainer.resume_from_path = str(checkpoint)
    cfg.trainer.default_local_dir = str(tmp_path / 'continuation')
    cfg.trainer.val_before_train = False
    cfg.ray_init.namespace = 'continuation'
    return cfg, checkpoint


def test_same_recipe_restore(restore):
    cfg, checkpoint = restore
    assert check_checkpoint(cfg) == (checkpoint, 90)
    assert cfg.data.apply_chat_template_kwargs.enable_thinking is True


def test_requires_every_optimizer_shard(restore):
    cfg, checkpoint = restore
    (checkpoint / 'actor' / 'optim_world_size_8_rank_7.pt').unlink()
    with pytest.raises(FileNotFoundError, match='optim_world_size_8_rank_7'):
        check_checkpoint(cfg)


@pytest.mark.parametrize('key,value', [
    ('algorithm.es_opd.belief_route.strength', .25),
    ('actor_rollout_ref.actor.optim.lr', 2e-6),
    ('trainer.n_gpus_per_node', 4),
    ('trainer.total_training_steps', 240),
    ('data.apply_chat_template_kwargs.enable_thinking', False),
])
def test_reject_recipe_change(restore, key, value):
    cfg, _ = restore
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError):
        check_checkpoint(cfg)


def test_reject_schedule_mismatch(restore):
    cfg, checkpoint = restore
    path = checkpoint / 'es_opd_state.json'
    state = json.loads(path.read_text())
    state['schedule']['step'] = 89
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='schedule'):
        check_checkpoint(cfg)
