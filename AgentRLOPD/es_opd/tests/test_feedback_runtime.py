"""Actual actor/collector paths on CPU, including two-process DP gradients.

Mocks replace unavailable Ray/CUDA transport, not the actor method bodies.
These tests do not claim eight-H100/FSDP validation.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from es_opd.feedback_runtime import (FeedbackPilot, action_mask, capture_transition,
    fixed_mass, observation_loss_sum, shuffle_episode_feedback)
from es_opd.tests.test_integration_cpu import actor, training_batch, Proto, configure_v2_actor, v2_batch


@pytest.mark.parametrize('scores', [[0., 0., 0.], [1., 0., 1000.], [1e-10, 1., 1e10]])
def test_pilot_has_fixed_mass_without_loss_denominator_cancelling_gates(scores):
    values = torch.tensor(scores)
    gates, fallback = fixed_mass(values, torch.tensor([1, 1, 0], dtype=torch.bool))
    assert float(gates.sum()) == pytest.approx(.2, abs=1e-6)
    assert gates[-1] == 0
    assert fallback == (sum(scores[:2]) <= 1e-12)
    lp = torch.zeros(3, 2, requires_grad=True)
    loss = observation_loss_sum(lp, lp.detach(), torch.ones_like(lp), gates) / 2
    loss.backward()
    assert lp.grad[-1].abs().sum() == 0
    assert float(lp.grad.sum()) == pytest.approx(-.1)


def test_episode_shuffle_preserves_source_length_pattern_and_global_rng():
    meta = dict(traj_uid=np.array(['a','a','b','b','c','copy']),
        data_source=np.array(['q','q','q','q','other','q']),
        turn_step=np.array([0,1,0,1,0,0]), es_original_row=np.arange(6),
        es_padding=np.array([False]*5+[True]))
    f = torch.tensor([.1,.2,.3,.4,.8,.9])
    known = torch.tensor([True,False,True,False,True,True])
    rng = torch.random.get_rng_state().clone()
    out, donors, fraction = shuffle_episode_feedback(f, known, meta, 0)
    torch.testing.assert_close(out[:2], f[2:4])
    torch.testing.assert_close(out[2:4], f[:2])
    assert out[4] == f[4] and out[5] == f[5]
    assert donors == {'a':'b','b':'a','c':'c'}
    assert fraction == pytest.approx(2/3)
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_capture_retains_raw_anchor_never_assembled_prompt():
    batch = Proto(training_batch().batch[:2])
    capture_transition(batch, {'anchor':['before a','before b']},
        {'anchor':['raw a','raw b'], 'text':['LEAK FULL PROMPT']*2},
        [{'task_score':1},{'task_score':2}], [{'question':'a'},{'question':'b'}], np.array([0,1]))
    assert list(batch.non_tensor_batch['fb_next_observation']) == ['raw a','raw b']
    assert batch.non_tensor_batch['fb_reset_kwargs'][1]['question'] == 'b'
    assert batch.non_tensor_batch['fb_done'][1]


class CharacterTokenizer:
    pad_token_id, eos_token_id, bos_token_id = 0, 1, 2
    is_fast = True
    def encode(self, text, **kwargs):
        return [ord(x)+3 for x in text]
    def decode(self, ids, **kwargs):
        return ''.join(chr(int(x)-3) for x in ids)
    def __call__(self, text, **kwargs):
        return dict(input_ids=self.encode(text), offset_mapping=[(i,i+1) for i in range(len(text))])


def test_action_entropy_mask_excludes_reasoning_and_uses_search_body(monkeypatch):
    name = 'verl.trainer.ppo.step_opsd_spans'
    path = Path(__file__).resolve().parents[2] / 'verl/trainer/ppo/step_opsd_spans.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    tk = CharacterTokenizer()
    response = '<think>reason</think><SEARCH>query</SEARCH>'
    ids = torch.tensor([tk.encode(response)])
    b = SimpleNamespace(batch=dict(responses=ids, attention_mask=torch.ones_like(ids)))
    class Batch:
        batch = b.batch
        def __len__(self): return 1
    selected = action_mask(Batch(), tk, 'search')
    assert tk.decode(ids[0][selected[0]]) == 'query'


def test_matched_replay_has_exact_causal_ids_and_never_uses_labels(monkeypatch):
    from es_opd import feedback_runtime as runtime
    fake = ModuleType('verl')
    fake.DataProto = SimpleNamespace(from_dict=lambda tensors: SimpleNamespace(batch=tensors, meta_info={}))
    monkeypatch.setitem(sys.modules, 'verl', fake)
    monkeypatch.setattr(runtime, 'privileged_texts', lambda *args: (['fixed skills'], {}))
    owner = object.__new__(FeedbackPilot)
    owner.t = SimpleNamespace(tokenizer=CharacterTokenizer(), skill_provider=None)
    owner.cfg = dict(skills_tokens=8, observation_slot=16)
    class Batch:
        batch = dict(input_ids=torch.tensor([[0,44,55,66,77]]), responses=torch.tensor([[66,77]]),
                     attention_mask=torch.tensor([[0,1,1,1,1]]))
        non_tensor_batch = dict(ground_truth=['SECRET ANSWER'], episode_rewards=[100.])
        def __len__(self): return 1
    full, null, _ = owner.replay(Batch(), ['raw observation'])
    assert full.batch['input_ids'].shape == null.batch['input_ids'].shape
    assert torch.equal(full.batch['attention_mask'], null.batch['attention_mask'])
    assert full.batch['input_ids'][0,-4:].tolist() == [44,55,66,77]
    assert null.batch['input_ids'][0,-4:].tolist() == [44,55,66,77]
    text = owner.t.tokenizer.decode(full.batch['input_ids'][0][full.batch['attention_mask'][0].bool()])
    assert 'SECRET ANSWER' not in text and 'raw observation' in text


def test_observation_batch_preserves_prefix_and_labels_only_raw_next_observation(monkeypatch):
    from tensordict import TensorDict
    fake = ModuleType('verl')
    fake.DataProto = SimpleNamespace(from_dict=lambda tensors: Proto(TensorDict(tensors,
        batch_size=[len(tensors['responses'])])))
    protocol = ModuleType('verl.protocol')
    protocol.pad_dataproto_to_divisor = lambda data, divisor: (data, 0)
    protocol.unpad_dataproto = lambda data, padding: data
    monkeypatch.setitem(sys.modules,'verl',fake)
    monkeypatch.setitem(sys.modules,'verl.protocol',protocol)
    tk = CharacterTokenizer()
    batch = training_batch()
    batch.non_tensor_batch.update(es_padding=np.array([False,False,False,True]),
        es_original_row=np.arange(4),fb_next_observation=np.array(['abc','xyz',None,'COPY'],dtype=object))
    calls = []
    def score(data):
        calls.append(data)
        return Proto(TensorDict({'old_log_probs':torch.full_like(data.batch['responses'],-2.,dtype=torch.float)},batch_size=[len(data)]))
    owner = object.__new__(FeedbackPilot)
    owner.t = SimpleNamespace(tokenizer=tk,global_steps=1,config=OmegaConf.create({'env':{'seed':0}}),
        actor_rollout_wg=SimpleNamespace(world_size=1,compute_log_prob=score))
    owner.cfg = dict(observation_turns=1,observation_tokens=3)
    owner.pending = dict(action_known=torch.ones(4,dtype=torch.bool))
    selected = owner.observation_batch(batch)
    assert selected.sum() == 1 and not selected[-1]
    i = int(selected.nonzero()[0])
    b = batch.batch
    prefix = b['input_ids'][i][b['attention_mask'][i].bool()].tolist()+tk.encode('\n[Environment observation]\n')
    size = b['fb_obs_input_ids'].shape[-1]-3
    assert b['fb_obs_input_ids'][i,size-len(prefix):size].tolist() == prefix
    assert tk.decode(b['fb_obs_responses'][i]) == batch.non_tensor_batch['fb_next_observation'][i]
    assert int(b['fb_obs_mask'].sum()) == 3
    assert (b['fb_obs_old_log_probs'][i] == -2).all()
    assert len(calls)==1 and len(calls[0])==1
    assert (b['fb_obs_attention_mask'][~selected].sum(-1) == 2).all()


def test_calibration_signature_detects_model_or_context_change_but_not_arm(tmp_path):
    model, skills = tmp_path/'model', tmp_path/'skills'
    model.mkdir();skills.mkdir()
    (model/'config.json').write_text('{}')
    (skills/'task.md').write_text('fixed skills')
    owner = object.__new__(FeedbackPilot)
    owner.root = tmp_path
    owner.cfg = dict(observation_slot=256,skills_tokens=64,arm='P0')
    owner.t = SimpleNamespace(es_cfg=dict(skills_dir=str(skills),topk=128),config=OmegaConf.create(dict(
        actor_rollout_ref=dict(model=dict(path=str(model)),rollout=dict(temperature=1.)),
        env=dict(env_name='search',history_length=4,max_steps=4),
        data=dict(max_prompt_length=4096,max_response_length=512,apply_chat_template_kwargs=dict(enable_thinking=False)))))
    initial = owner.make_signature()
    owner.cfg['arm']='P4'
    assert initial == owner.make_signature()
    owner.cfg['observation_slot']=128
    assert initial != owner.make_signature()
    owner.cfg['observation_slot']=256
    (model/'config.json').write_text('{"changed":true}')
    assert initial != owner.make_signature()
    saved = json.loads((tmp_path/'feedback_signature.json').read_text())
    assert 'torch' in saved['packages'] and len(saved['code'])==5


def feedback_actor(micro=1, remove_padding=False, obs_coef=.01):
    a = actor(micro=micro, remove_padding=remove_padding)
    configure_v2_actor(a)
    a.config.es_opd.feedback_pilot = dict(mode='train', obs_coef=obs_coef, obs_clip=.2)
    return a


def feedback_batch(a):
    data = v2_batch(a)
    b = data.batch
    inputs = torch.tensor([[0,4,5,6,7], [0,0,8,9,10], [0,0,0,1,1], [0,0,0,1,1]])
    attn = (inputs != 0).long()
    b['fb_obs_input_ids'] = inputs
    b['fb_obs_attention_mask'] = attn
    b['fb_obs_position_ids'] = (attn.cumsum(-1)-1).clamp_min(0)
    b['fb_obs_responses'] = inputs[:,-2:]
    b['fb_obs_mask'] = torch.tensor([[1,1],[1,1],[0,0],[0,0]], dtype=torch.bool)
    b['fb_obs_gate'] = torch.tensor([.2,.3,0.,0.])
    b['fb_real_turn'] = torch.tensor([True,True,True,False])
    obs = {k: b['fb_obs_'+k] for k in ('input_ids','attention_mask','position_ids','responses')}
    with torch.no_grad():
        _, lp = a._forward_micro_batch(obs, 1.)
    b['fb_obs_old_log_probs'] = lp
    b['es_weights'] = (b['es_weights'] > 0).float()
    b['es_weights'] /= b['es_weights'].sum(-1).clamp_min(1)[:,None]
    b['es_weights'] *= .1
    return data


@pytest.mark.parametrize('micro', [1,2,4])
@pytest.mark.parametrize('remove_padding', [False,True])
def test_actual_joint_actor_has_microbatch_and_padding_invariant_gradients(micro, remove_padding):
    a, b = feedback_actor(micro,remove_padding), feedback_actor(4)
    a.update_policy(feedback_batch(a))
    b.update_policy(feedback_batch(b))
    torch.testing.assert_close(a.actor_module.emb.weight, b.actor_module.emb.weight, atol=1e-7,rtol=1e-6)
    assert a.steps == b.steps == 1


def test_zero_observation_coefficient_matches_p0_gradient_exactly():
    a, b = feedback_actor(obs_coef=0.), feedback_actor(obs_coef=.01)
    first, second = feedback_batch(a), feedback_batch(b)
    second.batch['fb_obs_gate'].zero_()
    a.update_policy(first)
    b.update_policy(second)
    torch.testing.assert_close(a.actor_module.emb.weight,b.actor_module.emb.weight,rtol=0,atol=0)


def _worker(rank, init_path, output):
    from torch.nn.parallel import DistributedDataParallel
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://'+init_path, rank=rank, world_size=2)
    try:
        a = feedback_actor()
        full = feedback_batch(a)
        a.actor_module = DistributedDataParallel(a.actor_module)
        # Rank 1 has ZERO observation labels, but must take every forward/backward.
        a.update_policy(Proto(full.batch[rank*2:(rank+1)*2], meta_info=full.meta_info))
        if rank == 0:
            torch.save(a.actor_module.module.emb.weight.detach(), output)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Gloo unavailable')
def test_two_process_dp_with_empty_observation_rank_matches_single_process(tmp_path):
    import torch.multiprocessing as mp
    out = tmp_path/'weights.pt'
    mp.spawn(_worker,args=(str(tmp_path/'init'),str(out)),nprocs=2,join=True)
    single = feedback_actor()
    single.update_policy(feedback_batch(single))
    torch.testing.assert_close(torch.load(out,weights_only=True),single.actor_module.emb.weight.detach(),atol=1e-7,rtol=1e-6)
