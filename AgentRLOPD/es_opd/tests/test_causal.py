import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from es_opd.actor import distribution_from_logits
from es_opd.causal import ARMS, allow_causal_restore, arm_config, checkpoint_inventory, digest, normalized_es, protocol_record, validate_arm, validate_source
from es_opd.causal_audit import fkl_watch_descent
from es_opd.core import project_topk_tail
from es_opd.tests.test_integration_cpu import actor, batch, training_batch
from es_opd.validation import validate_config

ROOT = Path(__file__).resolve().parents[2]


def original():
    text = json.loads((ROOT / 'analysis/esopd_cases_export.json').read_text())['runs']['esopd_alfworld_8b_route_s0']['configs']['es_opd_resolved.yaml']
    return OmegaConf.to_container(OmegaConf.create(text), resolve=True)


def fake_checkpoint(tmp_path):
    source = tmp_path / 'old/global_step_50'
    (source / 'actor').mkdir(parents=True)
    (source.parent / 'latest_checkpointed_iteration.txt').write_text('150')
    state = dict(schedule=dict(step=50), config=original()['algorithm']['es_opd'])
    (source / 'es_opd_state.json').write_text(json.dumps(state))
    for kind in ('model', 'optim', 'extra_state'):
        for rank in range(8):
            (source / 'actor' / f'{kind}_world_size_8_rank_{rank}.pt').write_bytes(b'fixture-only')
    (source / 'data.pt').write_bytes(b'fixture-only')
    return source, state


def test_matrix_original_config_and_hydra_roundtrip(tmp_path):
    src, state = fake_checkpoint(tmp_path)
    saved = original()
    validate_source(saved, state)
    configs = []
    for arm, (coef, entropy) in ARMS.items():
        cfg = arm_config(saved, src, tmp_path / arm, arm, 80, tmp_path / 'probes.json', 'hash')
        validate_arm(cfg, saved)
        validate_config(OmegaConf.create(cfg))
        assert cfg['trainer']['total_training_steps'] == saved['trainer']['total_training_steps'] == 150
        assert cfg['actor_rollout_ref']['actor']['optim'] == saved['actor_rollout_ref']['actor']['optim']
        assert cfg['actor_rollout_ref']['rollout'] == saved['actor_rollout_ref']['rollout']
        assert cfg['data'] == saved['data'] and cfg['env'] == saved['env']
        assert cfg['actor_rollout_ref']['actor']['ppo_micro_batch_size_per_gpu'] == 2
        assert cfg['algorithm']['es_opd']['method'] == 'es_opd'
        assert cfg['algorithm']['es_opd']['coef'] == coef
        assert cfg['actor_rollout_ref']['actor']['entropy_coeff'] == entropy
        folder = tmp_path / arm
        folder.mkdir()
        OmegaConf.save(OmegaConf.create(cfg), folder / 'es_opd_resolved.yaml')
        with initialize_config_dir(config_dir=str(folder), version_base=None):
            actual = compose(config_name='es_opd_resolved')
        assert OmegaConf.to_container(actual, resolve=True) == cfg
        configs.append(cfg)
    broken = copy.deepcopy(configs[0])
    broken['actor_rollout_ref']['rollout']['temperature'] = .7
    with pytest.raises(ValueError, match='beyond'):
        validate_arm(broken, saved)


def test_restore_whitelist_rejects_drift_and_wrong_source(tmp_path):
    src, state = fake_checkpoint(tmp_path)
    for arm in ARMS:
        cfg = arm_config(original(), src, tmp_path / arm, arm, 80, tmp_path / 'probes.json', 'hash')
        target = cfg['algorithm']['es_opd']
        assert allow_causal_restore(state['config'], target, 'resume_path', str(src))
        assert not allow_causal_restore(state['config'], target, 'auto', str(src))
        assert not allow_causal_restore(state['config'], target, 'resume_path', str(src.parent / 'global_step_60'))
        target['use_gap_gate'] = True
        assert not allow_causal_restore(state['config'], target, 'resume_path', str(src))


def test_checkpoint_inventory_rejects_failed_or_empty_save(tmp_path):
    src, _ = fake_checkpoint(tmp_path)
    step, _, inventory = checkpoint_inventory(src)
    assert step == 50 and len(inventory) == 26
    (src / 'actor/optim_world_size_8_rank_7.pt').write_bytes(b'')
    with pytest.raises(FileNotFoundError, match='empty'):
        checkpoint_inventory(src)
    (src.parent / 'latest_checkpointed_iteration.txt').write_text('40')
    with pytest.raises(ValueError, match='completion'):
        checkpoint_inventory(src)


@pytest.mark.parametrize('remove_padding', [False, True])
def test_watch_forward_exact_probabilities_no_changed_loss(remove_padding):
    obj, b = actor(remove_padding=remove_padding), batch()
    _, _, plain = obj._forward_micro_batch(b, .7, calculate_entropy=True, distribution_config={'topk': 3})
    _, _, watched = obj._forward_micro_batch(b, .7, calculate_entropy=True, distribution_config={'topk': 3, 'watch_token_ids': [1, 9]})
    assert torch.equal(plain['es_support'], watched['es_support'])
    assert torch.equal(plain['es_logp'], watched['es_logp'])
    logits = obj.actor_module.emb(b['input_ids']).detach()[:, -4:-1] / .7
    expected = logits.softmax(-1)[..., [1, 9]]
    valid = b['attention_mask'][:, -3:].bool()
    assert torch.allclose(watched['es_watch_prob'][valid], expected[valid], atol=1e-7)
    assert not watched['es_watch_prob'].requires_grad


def test_fkl_watch_direction_matches_autograd_inside_and_outside_support():
    z = torch.tensor([.4, 1.3, -.2, .8, 2.0], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([1.2, -.1, .2, .5, .9], dtype=torch.float64)
    ids = torch.tensor([0, 4])
    pl, ql = project_topk_tail(z, ids), project_topk_tail(teacher, ids)
    loss = (ql.exp() * (ql - pl)).sum()
    grad = torch.autograd.grad(loss, z)[0]
    p, q = pl.exp().tolist(), ql.exp().tolist()
    for token_id in range(5):
        expected = fkl_watch_descent(float(z.detach().softmax(-1)[token_id]), p[-1], q[-1], ids.tolist(), p[:-1], q[:-1], token_id)
        assert expected == pytest.approx(float(-grad[token_id]), abs=1e-10)


def test_zero_kd_path_still_routes_but_policy_matches_reference():
    a, b = actor(), actor()
    a.config.pg_loss_coef = b.config.pg_loss_coef = 1.
    a.config.es_opd.policy_global_token_mean = b.config.es_opd.policy_global_token_mean = True
    data_a, data_b = training_batch(), training_batch()
    data_a.meta_info['es_opd_coef'] = data_b.meta_info['es_opd_coef'] = 0.
    b.config.use_es_opd_loss = False
    a.update_policy(data_a)
    b.update_policy(data_b)
    for pa, pb in zip(a.actor_module.parameters(), b.actor_module.parameters()):
        assert torch.allclose(pa, pb, atol=1e-7)


def test_protocol_matches_actual_projection_for_edge_cases():
    import importlib.util
    spec = importlib.util.spec_from_file_location('actual_projection', ROOT / 'agent_system/environments/env_package/alfworld/projection.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for response in ('<action>go to fridge 1</action>', '<think></think><action></action>',
                     '<think></think><ACTION>GO TO FRIDGE 1</ACTION>', '</action><think></think><action>x',
                     '<think>中文</think><action>go to fridge 1</action>', '</think>' * 12):
        _, flags = module.alfworld_projection([response], [[]])
        audit = protocol_record(response)
        assert bool(audit['format_flag']) == bool(flags[0])
    assert protocol_record('<think></think><action></action>')['empty_action']
    assert protocol_record('</think>' * 12)['missing_action']


def test_partial_report_only_matched_steps(tmp_path):
    from analysis.analyze_esopd_causal import export, write_report, comparisons
    manifest = dict(source='old/global_step_50', start_step=50, stop_step=80)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    for arm, rows in {'A': [dict(step=55, **{'val/success_rate': .6}), dict(step=60, **{'val/success_rate': .7})],
                      'B': [dict(step=55, **{'val/success_rate': .2})]}.items():
        (tmp_path / arm).mkdir()
        (tmp_path / arm / 'iteration_metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n{incomplete')
    payload = export(tmp_path)
    _, pairs, interaction = comparisons(payload)
    assert pairs[0]['points'] == [dict(step=55, delta_pp=pytest.approx(-40))]
    assert not interaction
    lines = write_report(payload, tmp_path / 'report', plots=False)
    assert '暂不输出因果结论' in '\n'.join(lines)
    assert payload['arms']['A']['warnings']


def test_cpu_probe_and_real_route_case_export(monkeypatch, tmp_path):
    import sys
    from types import ModuleType
    import numpy as np
    from tensordict import TensorDict
    from es_opd.actor import compute_distribution
    from es_opd.causal_audit import CausalAudit
    from es_opd.tests.test_integration_cpu import Proto

    fake = ModuleType('verl')
    def from_dict(tensors, meta_info=None, non_tensors=None):
        return Proto(TensorDict(tensors, batch_size=[next(iter(tensors.values())).shape[0]]), non_tensors, meta_info)
    fake.DataProto = SimpleNamespace(from_dict=from_dict)
    monkeypatch.setitem(sys.modules, 'verl', fake)
    model = ModuleType('verl.utils.model')
    model.compute_position_id_with_mask = lambda m: (m.cumsum(-1) - 1).clamp_min(0)
    monkeypatch.setitem(sys.modules, 'verl.utils.model', model)

    class Tokenizer:
        pad_token_id = 0
        def encode(self, text, add_special_tokens=False):
            special = {'</think>': 1, '<think>': 2, '<|im_end|>': 3}
            return [special[text]] if text in special else [ord(x) % 14 + 3 for x in text]
        def decode(self, ids, skip_special_tokens=False):
            return ''.join('</think>' if int(i) == 1 else f't{int(i)} ' for i in ids)
    cases = dict(cases=[dict(id=str(i), source_step=50, prompt='prompt' + str(i),
                            response='</think>' if i == 0 else 'reply') for i in range(8)])
    path = tmp_path / 'probes.json'
    path.write_text(json.dumps(cases))
    lm = actor()
    cfg = OmegaConf.create(dict(data=dict(max_prompt_length=96),
                                actor_rollout_ref=dict(rollout=dict(temperature=.7)),
                                trainer=dict(default_local_dir=str(tmp_path / 'run'))))
    owner = SimpleNamespace(config=cfg, es_cfg=dict(teacher_source='skills', max_hint_tokens=16, topk=3,
                            causal_pilot=dict(probes_path=str(path), probes_hash=digest(cases), start_step=50)),
                            global_steps=50, tokenizer=Tokenizer(),
                            skill_provider=SimpleNamespace(skill_contents={}, get_privileged_info_from_prompt=lambda p: 'hint'))
    def score(data):
        data.meta_info['temperature'] = .7
        return compute_distribution(lm, data)
    owner.actor_rollout_wg = SimpleNamespace(compute_es_distribution=score)
    audit = CausalAudit(owner)
    audit.probe()
    record = json.loads((tmp_path / 'run/fixed_probes.jsonl').read_text())
    assert record['stage'] == 'baseline' and record['watch_ids']['</think>'] == 1
    assert len(record['cases']) == 8 and record['tokens']
    assert record['tokens'][0]['route_weight'] is None
    assert len(record['cases'][0]['teacher_prefix_ids_hash']) == 64
    data = audit._batch()
    data.non_tensor_batch['gamefile'] = np.array([None] * 8, dtype=object)
    data.batch['response_mask'] = data.batch['attention_mask'][:, -128:]
    data.meta_info['es_distribution'] = dict(topk=3, micro_batch_size=1, watch_token_ids=list(audit.watch.values()))
    p = score(data)
    weights = data.batch['response_mask'].float()
    audit.training_teacher(data, p, p, weights, torch.full_like(weights, 3))
    train = json.loads((tmp_path / 'run/training_teacher.jsonl').read_text())
    assert train['stage'] == 'pre_update'
    assert train['sampled_close_tokens'] == train['active_close_tokens'] == 1
    assert train['cases'] and train['cases'][0]['teacher_prefix']
    assert all(abs(t['watches']['</think>']['fkl_logit_descent']) < 1e-6 for t in train['tokens'])
    stats = audit.responses(data, 'train')
    assert stats['audit/train/missing_action'] == 1
