"""Unknown action alignment retains RL, uses Null KD, and records raw IDs."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from es_opd.feedback_runtime import FeedbackPilot, action_mask
from es_opd.tests.test_feedback_runtime import CharacterTokenizer


def spans(monkeypatch):
    name = 'verl.trainer.ppo.step_opsd_spans'
    path = Path(__file__).resolve().parents[2] / 'verl/trainer/ppo/step_opsd_spans.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class Batch:
    def __init__(self, env='scienceworld'):
        tk = CharacterTokenizer()
        tag = 'search' if env == 'search' else 'action'
        texts = [f'<think>bad alignment</think><{tag}>look around</{tag}>',
                 f'<think>valid prefix</think><{tag}>look around</{tag}>']
        ids = [tk.encode(t) for t in texts]
        size = max(map(len, ids))
        self.batch = dict(responses=torch.tensor([row+[0]*(size-len(row)) for row in ids]),
            attention_mask=torch.tensor([[1]*len(row)+[0]*(size-len(row)) for row in ids]),
            response_mask=torch.tensor([[1]*len(row)+[0]*(size-len(row)) for row in ids]))
        self.non_tensor_batch = dict(es_padding=np.zeros(2, bool), traj_uid=np.array(['a','b']),
            turn_step=np.array([0,0]), data_source=np.array(['measure']*2),
            es_episode_success=np.zeros(2, bool), episode_rewards=np.zeros(2),
            fb_next_observation=np.array(['real error','real progress']))
        self.meta_info = {}
    def __len__(self):
        return 2


@pytest.mark.parametrize('env', ['scienceworld', 'search', 'alfworld', 'webshop'])
def test_only_unverifiable_row_is_unknown_without_dropping_policy_tokens(monkeypatch, env):
    module = spans(monkeypatch)
    original = module.causal_token_indices
    def verify(ids, tokenizer, *args, **kwargs):
        if 'bad alignment' in tokenizer.decode(ids):
            raise module.TokenAlignmentError('unverifiable generated token prefix')
        return original(ids, tokenizer, *args, **kwargs)
    monkeypatch.setattr(module, 'causal_token_indices', verify)
    batch = Batch(env)
    old_ids, old_mask = batch.batch['responses'].clone(), batch.batch['response_mask'].clone()
    mask = action_mask(batch, CharacterTokenizer(), env)
    assert not mask[0].any()
    assert CharacterTokenizer().decode(batch.batch['responses'][1][mask[1]]) == 'look around'
    assert batch.non_tensor_batch['fb_action_alignment'].tolist() == ['unverified_alignment','aligned']
    torch.testing.assert_close(batch.batch['responses'], old_ids)
    torch.testing.assert_close(batch.batch['response_mask'], old_mask)


def test_other_value_errors_are_not_hidden_as_alignment_unknown(monkeypatch):
    module = spans(monkeypatch)
    def broken(*args, **kwargs):
        raise ValueError('unrelated implementation bug')
    monkeypatch.setattr(module,'causal_token_indices',broken)
    with pytest.raises(ValueError, match='unrelated implementation bug'):
        action_mask(Batch(), CharacterTokenizer(), 'scienceworld')


def test_actual_scoring_and_training_fallback_preserves_rl_and_exports_bad_ids(monkeypatch, tmp_path):
    module = spans(monkeypatch)
    original = module.causal_token_indices
    def verify(ids, tokenizer, *args, **kwargs):
        if 'bad alignment' in tokenizer.decode(ids):
            raise module.TokenAlignmentError('unverifiable generated token prefix')
        return original(ids, tokenizer, *args, **kwargs)
    monkeypatch.setattr(module, 'causal_token_indices', verify)
    batch, tk = Batch(), CharacterTokenizer()
    old_mask = batch.batch['response_mask'].clone()
    owner = object.__new__(FeedbackPilot)
    owner.t = SimpleNamespace(tokenizer=tk, global_steps=19, es_cfg={'coef':.001},
        config=OmegaConf.create({'env':{'env_name':'scienceworld','seed':0}}))
    owner.root, owner.cfg = tmp_path, {'arm':'P3','gate_mean':.1}
    owner.calibration = {'h_range':[0.,1.], 'd_range':[0.,1.], 'f_scale':1.}
    n, r = batch.batch['responses'].shape
    def distribution(probs, sample):
        return SimpleNamespace(batch={'es_logp':torch.tensor(probs).log().expand(n,r,3).clone(),
            'es_support':torch.zeros(n,r,2,dtype=torch.long),
            'es_sample_logp':torch.full((n,r),sample), 'es_entropy':torch.ones(n,r)})
    full, null, student = distribution([.6,.3,.1],-.5), distribution([.1,.3,.6],-1.), distribution([.2,.4,.4],-1.2)
    outputs = iter([full,null,student])
    owner.replay = lambda *args: (SimpleNamespace(batch={}),SimpleNamespace(batch={}),[False,False])
    owner.distribution = lambda *args: next(outputs)
    q, p, metrics = owner.score(batch)
    assert not owner.pending['action_known'][0] and not owner.pending['known'][0]
    assert metrics['feedback/action_alignment_failed_turns'] == 1
    assert metrics['feedback/action_alignment_failed_ratio'] == .5
    error = json.loads((tmp_path/'feedback_alignment_errors.jsonl').read_text())
    assert error['response_ids'] == batch.batch['responses'][0][batch.batch['attention_mask'][0].bool()].tolist()
    assert error['step'] == 19
    def observations(*args):
        selected = owner.pending['action_known'].clone()
        batch.batch['fb_obs_mask'] = batch.batch['response_mask'].bool() & selected[:,None]
        return selected
    owner.observation_batch = observations
    owner.records = lambda *args, **kwargs: None
    owner.training(batch,q,p,metrics)
    torch.testing.assert_close(batch.batch['es_teacher_logp'][0],null.batch['es_logp'][0])
    torch.testing.assert_close(batch.batch['es_teacher_logp'][1],full.batch['es_logp'][1])
    assert batch.batch['fb_obs_gate'][0] == 0
    assert batch.batch['fb_obs_gate'][1] > 0
    torch.testing.assert_close(batch.batch['response_mask'],old_mask)
    with gzip.open(tmp_path/'feedback_features.jsonl.gz','rt') as stream:
        features=[json.loads(line) for line in stream]
    assert features[0]['h'] is features[0]['d'] is features[0]['f'] is None
    assert features[0]['action_alignment'] == 'unverified_alignment'


def test_alignment_diagnostics_are_in_the_normal_return_package(tmp_path):
    from benchmark.feedback_pilot_return import collect
    path = tmp_path/'repo/checkpoints/feedback_pilot_scienceworld_4b_20_alignment_v2_x/P0'
    path.mkdir(parents=True)
    (path/'feedback_alignment_errors.jsonl').write_text('{"response_ids":[1,2,3]}\n')
    manifest=collect(tmp_path/'repo',tmp_path/'returned')
    assert len(manifest['files'])==1
    dest=tmp_path/'returned'/manifest['files'][0]['saved']
    with gzip.open(dest,'rt') as stream:
        assert json.loads(stream.read())['response_ids']==[1,2,3]
