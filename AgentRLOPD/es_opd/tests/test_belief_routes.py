import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf, open_dict
from es_opd.belief_routes import recursive_routes
from es_opd.core import alpha_beta_divergence
from es_opd.belief_runtime import EnvironmentBeliefRoute
from benchmark.esopd_belief_alfworld import configuration, verify
from benchmark.onep7_comparison import resolve, build_command
from es_opd.validation import validate_config


def call(w,e,known=None,real=None,ids=None,turns=None,**kwargs):
    n=len(e)
    return recursive_routes(w,torch.tensor(e,dtype=torch.float32),
        torch.tensor(known or [True]*n),torch.tensor(real or [True]*n),
        ids or ['a']*n,turns or list(range(n)),**kwargs)


def test_disabled_preserves_exact_original_loss_and_gradient():
    w=torch.tensor([[.1,0,.3],[.2,.4,0.]])
    result,_=call(w,[2.,-1.],strength=0)
    assert result is w
    z=torch.randn(2,3,4,requires_grad=True)
    q=torch.randn(2,3,4).log_softmax(-1)
    kl=alpha_beta_divergence(z.log_softmax(-1),q,torch.full_like(w,.5),'fkl')
    base=(w*kl).sum()/w.sum()
    changed=(result*kl).sum()/result.sum()
    assert torch.equal(base,changed)
    assert torch.equal(torch.autograd.grad(base,z,retain_graph=True)[0],torch.autograd.grad(changed,z)[0])


def test_unknown_and_zero_evidence_preserve_weights_and_zero_regions():
    w=torch.tensor([[0.,.4],[.2,0],[0,.1]])
    out,state=call(w,[1.,float('nan'),0.],known=[True,False,True])
    assert torch.equal(out[1:],w[1:])
    assert torch.equal(out==0,w==0)
    assert 1<=float(state['multiplier'][0])<=1.5
    assert not out.requires_grad


def test_recursion_orders_turns_and_does_not_leak_across_episodes():
    w=torch.ones(4,2)
    _,r=call(w,[1.,1.,-1.,1.],ids=['b','a','a','b'],turns=[1,0,1,0])
    assert torch.allclose(r['belief'][2],torch.tensor(.5))
    assert torch.allclose(r['belief'][0],torch.sigmoid(torch.tensor(2.)))
    assert torch.allclose(r['belief'][1],torch.sigmoid(torch.tensor(1.)))


def test_forgetting_is_not_observation_revision_and_padding_does_not_update():
    w=torch.ones(3,2)
    out,r=call(w,[2.,100.,0.],real=[True,False,True],turns=[0,1,2],gamma=.5)
    assert r['f'][2]==0
    assert torch.allclose(r['belief'][2],torch.sigmoid(torch.tensor(1.)))
    assert torch.equal(out[1],w[1])


def test_duplicate_real_turns_are_rejected():
    with pytest.raises(ValueError,match='Duplicate'):
        call(torch.ones(2,2),[1.,1.],turns=[0,0])


def test_launcher_preserves_original_onep7_recipe():
    base=resolve(build_command('alfworld','esopd',Path('/out'),0,150))
    cfg=configuration(Path('/out'))
    a=OmegaConf.to_container(base,resolve=True);b=OmegaConf.to_container(cfg,resolve=True)
    b['algorithm']['es_opd'].pop('belief_route')
    for c in (a,b):
        c['trainer'].pop('project_name');c['trainer'].pop('experiment_name')
        c.pop('ray_init')  # Isolated scheduler resources do not alter the objective.
    assert a==b
    assert cfg.algorithm.es_opd.max_hint_tokens==384
    assert cfg.algorithm.es_opd.aux_normalization=='weight_sum'
    assert cfg.algorithm.es_opd.granularity=='token'
    assert 'seed' not in cfg.actor_rollout_ref.rollout
    assert cfg.trainer.n_gpus_per_node==8 and cfg.env.max_steps==50
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size==2


def test_incompatible_interventions_and_fixed_request_seed_rejected():
    for key,value in [('feedback_pilot',{'mode':'train'}),('granularity','turn')]:
        cfg=configuration(Path('/out'))
        with open_dict(cfg):cfg.algorithm.es_opd[key]=value
        with pytest.raises(ValueError):validate_config(cfg)
    cfg=configuration(Path('/out'))
    with open_dict(cfg):cfg.actor_rollout_ref.rollout.seed=0
    with pytest.raises(ValueError,match='request seed'):validate_config(cfg)


class Batch:
    def __init__(self):
        self.batch={'responses':torch.tensor([[1,2],[3,4]]),'response_mask':torch.ones(2,2),
                    'advantages':torch.tensor([[1.,1.],[-1.,-1.]])}
        self.non_tensor_batch={'es_padding':np.array([False,False]),'fb_next_observation':['obs','obs2'],
            'traj_uid':np.array(['a','a']),'uid':np.array(['q','q']),
            'turn_step':np.array([0,1]),'es_original_row':np.arange(2)}

    def __len__(self):return len(self.batch['responses'])


def test_measurement_replay_preserves_ids_and_matches_slots_without_labels():
    import sys
    from es_opd.feedback_runtime import FeedbackPilot
    b=Batch()
    b.batch['input_ids']=torch.tensor([[11,12,1,2],[21,22,3,4]])
    b.batch['attention_mask']=torch.ones(2,4,dtype=torch.long)
    b.non_tensor_batch['ground_truth']=['DO_NOT_FEED','DO_NOT_FEED']
    tokenizer=SimpleNamespace(encode=lambda s,**kw:[ord(c)+10 for c in s],pad_token_id=0,eos_token_id=1,bos_token_id=2)
    proto=SimpleNamespace(from_dict=lambda tensors:SimpleNamespace(batch=tensors))
    view=SimpleNamespace(t=SimpleNamespace(tokenizer=tokenizer,skill_provider=None,es_cfg={'teacher_source':'skills'}),
                         cfg={'skills_tokens':8,'observation_slot':8})
    with patch.dict(sys.modules,{'verl':SimpleNamespace(DataProto=proto)}),patch('es_opd.feedback_runtime.privileged_texts',return_value=(['skill','skill'],{})):
        full,null,truncated=FeedbackPilot.replay(view,b,['a long observation','ok'])
    assert full.batch['input_ids'].shape==null.batch['input_ids'].shape
    assert torch.equal(full.batch['attention_mask'],null.batch['attention_mask'])
    assert torch.equal(full.batch['responses'],b.batch['responses'])
    assert torch.equal(full.batch['input_ids'][:,-4:],b.batch['input_ids'])
    assert torch.equal(null.batch['input_ids'][:,-4:],b.batch['input_ids'])
    assert truncated==[True,False]


def test_runtime_keeps_teacher_alpha_advantages_and_original_weights():
    with tempfile.TemporaryDirectory() as tmp:
        cfg=configuration(Path(tmp));es=OmegaConf.to_container(cfg.algorithm.es_opd,resolve=True)
        scored=[SimpleNamespace(batch={'old_log_probs':torch.tensor([[-1.,-1.],[-2.,-2.]])}),
                SimpleNamespace(batch={'old_log_probs':torch.tensor([[-2.,-2.],[-1.,-1.]])})]
        worker=SimpleNamespace(compute_log_prob=lambda x:scored.pop(0))
        t=SimpleNamespace(es_cfg=es,config=cfg,tokenizer=None,actor_rollout_wg=worker,global_steps=1)
        cfg.trainer.default_local_dir=tmp
        runtime=EnvironmentBeliefRoute(t);batch=Batch()
        batch.batch.update(es_teacher_logp=torch.randn(2,2,3),es_alpha=torch.rand(2,2),es_zone=torch.tensor([[1,3],[3,4]]))
        before={k:v.clone() for k,v in batch.batch.items()}
        def mask(*args):
            batch.non_tensor_batch['fb_action_alignment']=['aligned']*2
            return torch.ones(2,2,dtype=torch.bool)
        with patch('es_opd.belief_runtime.action_mask',side_effect=mask),patch('es_opd.belief_runtime.FeedbackPilot.replay',return_value=(object(),object(),[False,False])):
            weights=torch.tensor([[.5,0.],[1.,0.]])
            out=runtime.apply(batch,weights,{})
        assert out[0,0]>weights[0,0]
        for k,v in before.items():assert torch.equal(batch.batch[k],v),k
        assert torch.equal(out==0,weights==0)
        assert (Path(tmp)/'belief_route_features.jsonl.gz').is_file()


def test_zero_advantage_monitor_stops_without_mutating_advantages():
    with tempfile.TemporaryDirectory() as tmp:
        cfg=configuration(Path(tmp));cfg.trainer.default_local_dir=tmp
        es=OmegaConf.to_container(cfg.algorithm.es_opd,resolve=True);es['belief_route']['zero_adv_patience']=2
        runtime=EnvironmentBeliefRoute(SimpleNamespace(es_cfg=es,config=cfg,global_steps=1))
        b=Batch();b.batch['advantages'].zero_();runtime.advantages(b,{})
        with pytest.raises(RuntimeError,match='zero task advantages'):runtime.advantages(b,{})
        assert (b.batch['advantages']==0).all()


def test_outcome_diversity_deduplicates_turns_by_trajectory():
    with tempfile.TemporaryDirectory() as tmp:
        cfg=configuration(Path(tmp));cfg.trainer.default_local_dir=tmp
        t=SimpleNamespace(es_cfg=OmegaConf.to_container(cfg.algorithm.es_opd,resolve=True),config=cfg,global_steps=1)
        b=Batch();b.non_tensor_batch['traj_uid']=np.array(['a','b'])
        b.non_tensor_batch['es_episode_success']=np.array([True,False])
        metrics={};EnvironmentBeliefRoute(t).advantages(b,metrics)
        assert metrics['belief_route/mixed_outcome_group_fraction']==1.


def test_smoke_cannot_pass_from_completion_marker_alone():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'latest_checkpointed_iteration.txt').write_text('1');(p/'eval_panel.json').write_text('{}')
        row={'step':1,'belief_route/nonzero_advantage_token_fraction':0.,'belief_route/known_ratio':.5,
             'belief_route/mean_unique_responses_per_group_turn':1.}
        (p/'iteration_metrics.jsonl').write_text(json.dumps(row)+'\n')
        with pytest.raises(RuntimeError,match='no task RL advantages'):verify(p,1,True)
