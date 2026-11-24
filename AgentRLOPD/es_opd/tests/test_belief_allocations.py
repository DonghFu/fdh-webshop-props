import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from omegaconf import OmegaConf
from benchmark.esopd_belief_alfworld import configuration, process_environment, preflight_allocation, gpu_devices, stream_training


def test_four_card_jobs_have_disjoint_devices_and_ray_instances():
    a=configuration(Path('/runs/job4'),model='4b',gpus='0,1,2,3')
    b=configuration(Path('/runs/job8'),model='8b',gpus='4,5,6,7')
    ea=process_environment('/runs/job4','0,1,2,3');eb=process_environment('/runs/job8','4,5,6,7')
    assert set(ea['CUDA_VISIBLE_DEVICES'].split(',')).isdisjoint(eb['CUDA_VISIBLE_DEVICES'].split(','))
    assert ea['RAY_TMPDIR']!=eb['RAY_TMPDIR']
    assert a.ray_init.namespace!=b.ray_init.namespace
    for c in (a,b):
        assert c.ray_init.address=='local' and c.ray_init.num_gpus==4
        assert c.trainer.n_gpus_per_node==4 and c.actor_rollout_ref.rollout.tensor_model_parallel_size==2
        assert c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu==1
        assert c.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu==1
        assert c.algorithm.es_opd.forward_micro_batch_size==1
        assert c.data.apply_chat_template_kwargs.enable_thinking is False
        assert c.env.rollout.n==8 and c.data.train_batch_size==16
        assert c.algorithm.es_opd.aux_normalization=='weight_sum'
        assert 'seed' not in c.actor_rollout_ref.rollout


def test_two_real_cpu_subprocesses_keep_their_selected_environments(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import sys
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    cmd=[sys.executable,'-c','import os,json; print(json.dumps({k:os.environ[k] for k in ["CUDA_VISIBLE_DEVICES","RAY_ADDRESS","RAY_TMPDIR"]}))']
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(stream_training,cmd,a,'0,1,2,3'),pool.submit(stream_training,cmd,b,'4,5,6,7')]
        for job in jobs:job.result()
    x=json.loads((a/'train.log').read_text());y=json.loads((b/'train.log').read_text())
    assert x['CUDA_VISIBLE_DEVICES']=='0,1,2,3' and y['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    assert x['RAY_ADDRESS']==y['RAY_ADDRESS']=='local'
    assert x['RAY_TMPDIR']!=y['RAY_TMPDIR']


@pytest.mark.parametrize('size',['1.7b','4b','8b'])
def test_thinking_is_explicit_and_non_thinking_is_default(size):
    a=configuration(Path('/runs/default'),model=size)
    b=configuration(Path('/runs/historical'),model=size,thinking=True)
    assert a.data.apply_chat_template_kwargs.enable_thinking is False
    assert b.data.apply_chat_template_kwargs.enable_thinking is True


@pytest.mark.parametrize('size,gpus',[('4b','0,1,2,3'),('8b','4,5,6,7')])
def test_pinned_historical_objective_and_global_budget_are_preserved(size,gpus):
    root=Path(__file__).resolve().parents[2]
    old=OmegaConf.load(root/f'benchmark/recipes/esopd_alfworld_{size}_route_think.yaml')
    cfg=configuration(Path('/runs/new'),model=size,gpus=gpus)
    a=OmegaConf.to_container(old.algorithm.es_opd,resolve=True)
    b=OmegaConf.to_container(cfg.algorithm.es_opd,resolve=True)
    b.pop('belief_route')
    for x in (a,b):
        x.pop('skills_dir');x.pop('forward_micro_batch_size')
    assert a==b
    for key in ('lr','lr_warmup_steps_ratio','weight_decay'):
        assert old.actor_rollout_ref.actor.optim[key]==cfg.actor_rollout_ref.actor.optim[key]
    for key in ('ppo_mini_batch_size','kl_loss_coef','entropy_coeff'):
        assert old.actor_rollout_ref.actor[key]==cfg.actor_rollout_ref.actor[key]
    assert cfg.trainer.total_training_steps==150
    assert old.data.train_batch_size==cfg.data.train_batch_size
    assert old.env.max_steps==cfg.env.max_steps==50
    assert old.trainer.test_freq==cfg.trainer.test_freq


@pytest.mark.parametrize('size',['4b','8b'])
def test_eight_card_jobs_restore_pinned_microbatches_without_changing_objective(size):
    root=Path(__file__).resolve().parents[2]
    old=OmegaConf.load(root/f'benchmark/recipes/esopd_alfworld_{size}_route_think.yaml')
    cfg=configuration(Path('/runs/eight'),model=size,gpus='0,1,2,3,4,5,6,7')
    keys={'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu':4,
          'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu':8,
          'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu':8,
          'algorithm.es_opd.forward_micro_batch_size':4}
    for key,value in keys.items():
        assert OmegaConf.select(cfg,key)==OmegaConf.select(old,key)==value
    # Restore execution microbatches, never enlarge the task/global PPO budget.
    for key in ('data.train_batch_size','env.rollout.n',
                'actor_rollout_ref.actor.ppo_mini_batch_size',
                'actor_rollout_ref.actor.ppo_epochs','actor_rollout_ref.actor.optim.lr',
                'actor_rollout_ref.actor.kl_loss_coef','algorithm.es_opd.coef',
                'algorithm.es_opd.aux_normalization'):
        assert OmegaConf.select(cfg,key)==OmegaConf.select(old,key)
    assert cfg.trainer.n_gpus_per_node==cfg.ray_init.num_gpus==8
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size==2
    assert cfg.algorithm.es_opd.belief_route.strength==.5


def test_preflight_does_not_require_the_other_four_cards_to_be_idle():
    cfg=configuration(Path('/runs/job8'),model='8b',gpus='4,5,6,7')
    # Return only the requested card inventory. Import preflight is stopped
    # after the allocation check, since local CPU CI has no H100/runtime image.
    with patch('benchmark.esopd_belief_alfworld.subprocess.run',return_value=SimpleNamespace(stdout='4, 0\n5, 0\n6, 0\n7, 0\n')) as smi, \
         patch('torch.cuda.is_available',return_value=False):
        with pytest.raises(RuntimeError,match='Visible GPU count'):preflight_allocation(cfg,'4,5,6,7')
    assert smi.call_args.args[0][2]=='4,5,6,7'


@pytest.mark.parametrize('devices',['0,0,1,2','0,1','4,5,6,8','0,1,2,3;bad'])
def test_invalid_device_allocations_rejected(devices):
    with pytest.raises(ValueError):gpu_devices(devices)


def successful_smoke(root):
    from benchmark.esopd_belief_alfworld import code_identity
    smoke=root/'smoke';smoke.mkdir(parents=True)
    cfg=configuration(smoke,3,0,.5,True,'4b','0,1,2,3',48)
    OmegaConf.save(cfg,smoke/'resolved.yaml',resolve=True)
    (smoke/'completed.json').write_text(json.dumps(dict(status='completed',stage='smoke',
        protocol='esopd_environment_belief_v1',steps=3,code_sha256=code_identity(),
        model='4b',seed=0,training_gpus='0,1,2,3')))
    (smoke/'latest_checkpointed_iteration.txt').write_text('3')
    (smoke/'eval_panel.json').write_text('{}')
    rows=[dict(step=i,**{'belief_route/nonzero_advantage_token_fraction':.1,
        'belief_route/mean_unique_responses_per_group_turn':2,
        'belief_route/known_ratio':.9,'belief_route/mixed_outcome_group_fraction':.1}) for i in range(1,4)]
    (smoke/'iteration_metrics.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    return smoke


def test_full_gate_accepts_matching_smoke_and_rejects_changed_settings(tmp_path):
    from benchmark.esopd_belief_alfworld import verify_prior_smoke
    successful_smoke(tmp_path)
    verify_prior_smoke(tmp_path,0,.5,'4b','0,1,2,3',48)
    for args in [(1,.5,'4b','0,1,2,3',48),(0,.25,'4b','0,1,2,3',48),
                 (0,.5,'8b','0,1,2,3',48),(0,.5,'4b','4,5,6,7',48)]:
        with pytest.raises(RuntimeError,match='settings differ'):verify_prior_smoke(tmp_path,*args)


def test_full_gate_rejects_changed_code_and_missing_learning_signal(tmp_path):
    from benchmark.esopd_belief_alfworld import verify_prior_smoke
    smoke=successful_smoke(tmp_path)
    with patch('benchmark.esopd_belief_alfworld.code_identity',return_value={}):
        with pytest.raises(RuntimeError,match='code changed'):verify_prior_smoke(tmp_path,0,.5,'4b','0,1,2,3',48)
    rows=[dict(step=i) for i in range(1,4)]
    (smoke/'iteration_metrics.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(RuntimeError,match='no task RL advantages'):verify_prior_smoke(tmp_path,0,.5,'4b','0,1,2,3',48)


@pytest.mark.parametrize('stage',['smoke','full'])
def test_stage_launches_only_requested_job(tmp_path,stage):
    import sys
    from benchmark import esopd_belief_alfworld as launcher
    root=tmp_path/'run'
    if stage=='full':root.mkdir()
    with patch.object(sys,'argv',['launcher','--model','4b','--stage',stage,'--output-root',str(root)]), \
         patch.object(launcher,'preflight_allocation'),patch.object(launcher,'verify_prior_smoke'), \
         patch.object(launcher,'run_one') as run,patch.object(launcher,'ROOT',tmp_path), \
         patch.object(launcher,'code_identity',return_value={}), \
         patch.dict(sys.modules,{'es_opd.launch':SimpleNamespace(prepare_data=lambda *a:None)}):
        # Configuration still needs pinned files at the actual repository.
        with patch.object(launcher,'configuration',return_value=OmegaConf.create({})):
            launcher.main()
    assert run.call_count==1
    assert run.call_args.args[0]==root/stage
    assert run.call_args.args[4] is (stage=='smoke')
    assert (root/'workflow_completed.json').exists() is (stage=='full')


def test_direct_full_explicitly_skips_smoke_and_keeps_preflight(tmp_path):
    import sys
    from benchmark import esopd_belief_alfworld as launcher
    root=tmp_path/'direct'
    argv=['launcher','--model','4b','--stage','full','--skip-smoke','--output-root',str(root)]
    with patch.object(sys,'argv',argv),patch.object(launcher,'preflight_allocation') as preflight, \
         patch.object(launcher,'verify_prior_smoke') as gate,patch.object(launcher,'run_one') as run, \
         patch.object(launcher,'ROOT',tmp_path),patch.object(launcher,'code_identity',return_value={}), \
         patch.object(launcher,'configuration',return_value=OmegaConf.create({})), \
         patch.dict(sys.modules,{'es_opd.launch':SimpleNamespace(prepare_data=lambda *a:None)}):
        launcher.main()
    preflight.assert_called_once();gate.assert_not_called();run.assert_called_once()
    assert run.call_args.args[0]==root/'full' and run.call_args.args[1]==150
    assert run.call_args.kwargs['smoke_check']=='skipped_explicitly'
    assert not (root/'smoke').exists()
    assert json.loads((root/'workflow_completed.json').read_text())['smoke_check']=='skipped_explicitly'


@pytest.mark.parametrize('stage',['all','smoke'])
def test_skip_smoke_requires_full_stage(tmp_path,stage):
    import sys
    from benchmark import esopd_belief_alfworld as launcher
    with patch.object(sys,'argv',['launcher','--stage',stage,'--skip-smoke','--output-root',str(tmp_path)]):
        with pytest.raises(SystemExit) as error:launcher.main()
    assert error.value.code==2


def test_direct_full_cannot_overwrite_existing_root(tmp_path):
    import sys
    from benchmark import esopd_belief_alfworld as launcher
    (tmp_path/'preserved.txt').write_text('old evidence')
    with patch.object(sys,'argv',['launcher','--model','4b','--stage','full','--skip-smoke','--output-root',str(tmp_path)]), \
         patch.object(launcher,'preflight_allocation') as preflight:
        with pytest.raises(FileExistsError,match='fresh output root'):launcher.main()
    preflight.assert_not_called()
    assert (tmp_path/'preserved.txt').read_text()=='old evidence'
