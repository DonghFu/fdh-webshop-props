"""ALFWorld ESOPD belief routes, with isolated four/eight GPU allocations."""
import argparse
import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path
import shlex
import sys
from omegaconf import OmegaConf, open_dict
from benchmark.onep7_comparison import build_command, resolve
from benchmark import alfworld_matrix
from es_opd.validation import validate_config

ROOT=Path(__file__).resolve().parents[1]

def code_identity():
    paths=['es_opd/trainer.py','es_opd/core.py','es_opd/teacher.py','es_opd/belief_routes.py',
        'es_opd/belief_runtime.py','es_opd/feedback_runtime.py','es_opd/feedback_space.py',
        'verl/workers/actor/dp_actor.py','agent_system/multi_turn_rollout/rollout_loop.py',
        'benchmark/onep7_comparison.py','benchmark/esopd_belief_alfworld.py']
    paths += ['benchmark/recipes/esopd_alfworld_'+s+'_route_think.yaml' for s in ('4b','8b')]
    paths += ['benchmark/recipes/esopd_alfworld_route_think_sources.json']
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}


def gpu_devices(value):
    parts=value.split(',')
    if (len(parts) not in (4,8) or any(not x.isdigit() or int(x)>7 for x in parts)
            or len(set(map(int,parts)))!=len(parts)):
        raise ValueError('Select four or eight distinct GPU indices in 0..7; TP stays 2')
    return ','.join(str(int(x)) for x in parts)


def configuration(output,steps=150,seed=0,strength=.5,smoke=False,model='1.7b',gpus='0,1,2,3,4,5,6,7',ray_cpus=48,thinking=False):
    gpus=gpu_devices(gpus)
    if model=='1.7b':
        cfg=resolve(build_command('alfworld','esopd',Path(output),seed,steps))
    else:
        sources=json.loads((ROOT/'benchmark/recipes/esopd_alfworld_route_think_sources.json').read_text())
        path=ROOT/'benchmark/recipes'/sources[model]['config']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sources[model]['sha256']:
            raise ValueError('Pinned ESOPD source recipe changed')
        cfg=OmegaConf.load(path)
    with open_dict(cfg):
        if model!='1.7b':
            for key in ('train_files','val_files'):
                cfg.data[key]=str(ROOT/Path(cfg.data[key]).relative_to('/gemini/space/sqs1/AgentRLOPD'))
            cfg.algorithm.es_opd.skills_dir=str(ROOT/'skills/alfworld')
            cfg.actor_rollout_ref.model.path=str(Path(os.getenv('MODELS_ROOT','/gemini/space/sqs1/models'))/f'Qwen3-{model.upper()}')
            # An eight-card job keeps the pinned historical ESOPD microbatches
            # (actor/distribution 4, actor/ref log-prob 8). Only a four-card
            # allocation uses the conservative memory profile.
            if len(gpus.split(','))==4:
                cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
                cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
                cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
                cfg.algorithm.es_opd.forward_micro_batch_size=1
            cfg.actor_rollout_ref.rollout.gpu_memory_utilization=.4 if model=='8b' else .5
            cfg.actor_rollout_ref.actor.checkpoint.serial_rank_saves=True
            cfg.actor_rollout_ref.rollout.enforce_eager=True
            cfg.actor_rollout_ref.rollout.free_cache_engine=True
            cfg.trainer.resume_mode='disable';cfg.trainer.resume_from_path=None
            cfg.trainer.default_local_dir=str(output)
            cfg.trainer.total_training_steps=steps;cfg.trainer.total_epochs=steps
            cfg.trainer.max_actor_ckpt_to_keep=2
            cfg.env.seed=seed
        cfg.trainer.n_gpus_per_node=len(gpus.split(','))
        cfg.actor_rollout_ref.rollout.tensor_model_parallel_size=2
        # New runs explicitly use the user's non-thinking protocol. Historical
        # thinking runs remain reproducible through --thinking or saved-config restore.
        cfg.data.apply_chat_template_kwargs.enable_thinking=bool(thinking)
    # All baselines inherit the existing loss/batch/teacher; this isolated Ray
    # head advertises only the job's visible devices and cannot attach elsewhere.
    with open_dict(cfg):
        cfg.algorithm.es_opd.belief_route=dict(version=1,mode='magnitude',strength=strength,
            gamma=1.,prior=.5,evidence_scale=1.,observation_slot=256,record_turns=128,
            zero_adv_patience=10)
        cfg.trainer.project_name='esopd_belief_alfworld_v1'
        cfg.trainer.experiment_name=Path(output).name
        cfg.ray_init.address='local';cfg.ray_init.num_cpus=ray_cpus
        cfg.ray_init.num_gpus=len(gpus.split(','));cfg.ray_init.include_dashboard=False
        tag=hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:12]
        cfg.ray_init.namespace='esopd_belief_'+tag
        cfg.ray_init._temp_dir='/tmp/ebr_'+tag
        if smoke:
            cfg.trainer.val_before_train=False
            cfg.trainer.test_freq=steps
            cfg.trainer.save_freq=steps
    validate_config(cfg)
    return cfg


def preflight_allocation(cfg,gpus):
    result=subprocess.run(['nvidia-smi','-i',gpus,'--query-gpu=index,memory.used',
        '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    lines=result.stdout.strip().splitlines()
    if len(lines)!=len(gpus.split(',')) or any(int(x.split(',')[-1])>1024 for x in lines):
        raise RuntimeError('Selected GPU allocation is not idle; no jobs were stopped: '+result.stdout)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=len(gpus.split(',')):
        raise RuntimeError('Visible GPU count differs from selected allocation')
    if any('H100' not in torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())):
        raise RuntimeError('This resource profile targets H100 80GB')
    for name in ('ray','vllm','hydra','datasets','flash_attn','tensordict'):__import__(name)
    if os.getenv('CONDA_DEFAULT_ENV')!='verl-agent':raise RuntimeError('Activate verl-agent')
    if not (Path(cfg.actor_rollout_ref.model.path)/'config.json').is_file():raise FileNotFoundError(cfg.actor_rollout_ref.model.path)
    if not Path(os.getenv('ALFWORLD_DATA','/gemini/space/sqs1/datasets/alfworld')).is_dir():raise FileNotFoundError('ALFWORLD_DATA')


def process_environment(output,gpus):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu_devices(gpus),RAY_ADDRESS='local',
        RAY_TMPDIR='/tmp/ebr_'+hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:12],
        PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH']=str(ROOT)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def stream_training(command,output,gpus):
    with (output/'train.log').open('w') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=process_environment(output,gpus),
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in child.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            status=child.wait()
        except BaseException:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
        finally:child.stdout.close()
    if status:raise RuntimeError(f'Training exited {status}; see {output}/train.log')


def verify(output,steps,smoke=False):
    output=Path(output)
    if (output/'latest_checkpointed_iteration.txt').read_text().strip()!=str(steps):
        raise RuntimeError('Belief run final checkpoint marker mismatch')
    rows=[json.loads(x) for x in (output/'iteration_metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in rows]!=list(range(1,steps+1)):
        raise RuntimeError('Belief run has incomplete update history')
    if not (output/'eval_panel.json').is_file():raise RuntimeError('Missing fixed ALFWorld evaluation panel')
    if smoke:
        if not any(r.get('belief_route/nonzero_advantage_token_fraction',0)>0 for r in rows):
            raise RuntimeError('Smoke has no task RL advantages; do not proceed to full training')
        if not any(r.get('belief_route/mean_unique_responses_per_group_turn',0)>1 for r in rows):
            raise RuntimeError('Smoke shows no within-group response diversity')
        if not any(r.get('belief_route/known_ratio',0)>0 for r in rows):
            raise RuntimeError('Smoke has no usable observation evidence')
        if not any(r.get('belief_route/mixed_outcome_group_fraction',0)>0 for r in rows):
            raise RuntimeError('Smoke has no group with different task outcomes; inspect sampling before full training')


def run_one(output,steps,seed,strength,smoke=False,model='1.7b',gpus='0,1,2,3,4,5,6,7',ray_cpus=48,smoke_check='not_applicable',thinking=False):
    cfg=configuration(output,steps,seed,strength,smoke,model,gpus,ray_cpus,thinking=thinking)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));dashboard_port=sock.getsockname()[1]
    with open_dict(cfg):cfg.ray_init.dashboard_port=dashboard_port
    output.mkdir(exist_ok=False)
    for name in ('resolved.yaml','es_opd_resolved.yaml'):OmegaConf.save(cfg,output/name,resolve=True)
    command=[sys.executable,'-u','-m','verl.trainer.main_es_opd','--config-path',str(output.resolve()),'--config-name','resolved']
    metadata=dict(task='alfworld',model=model,method='esopd_belief',steps=steps,seed=seed,
        command=command,protocol='esopd_environment_belief_v1',stage='smoke' if smoke else 'full',
        kind='pilot' if smoke else 'training',smoke_check=smoke_check,
        initialization='fresh base; onep7 recipe' if model=='1.7b' else 'fresh base; historical Route recipe with explicit thinking mode',
        training_gpus=gpus,training_world_size=len(gpus.split(',')),rollout_tp=2,
        enable_thinking=bool(thinking),
        ray_namespace=cfg.ray_init.namespace,ray_tmpdir=cfg.ray_init._temp_dir,
        preserved='original token H/D routing, skills KD teacher, FKL, weight_sum, GRPO advantage',
        belief_route=OmegaConf.to_container(cfg.algorithm.es_opd.belief_route,resolve=True))
    metadata['code_sha256']=code_identity()
    (output/'launch.json').write_text(json.dumps(metadata,indent=2)+'\n')
    env=process_environment(output,gpus)
    (output/'launch.sh').write_text('#!/usr/bin/env bash\nset -eo pipefail\ncd '+shlex.quote(str(ROOT))+'\n'+
        ''.join('export '+k+'='+shlex.quote(env[k])+'\n' for k in ('CUDA_VISIBLE_DEVICES','RAY_ADDRESS','RAY_TMPDIR','PYTHONPATH'))+shlex.join(command)+'\n')
    try:
        stream_training(command,output,gpus)
        verify(output,steps,smoke)
    except BaseException as exc:
        (output/'failed.json').write_text(json.dumps(dict(error=str(exc),**metadata),indent=2)+'\n')
        raise
    (output/'completed.json').write_text(json.dumps(dict(status='completed',**metadata),indent=2)+'\n')


def verify_prior_smoke(root,seed,strength,model,gpus,ray_cpus,thinking=False):
    """Gate an independent full launch on this root's unchanged, successful smoke."""
    output=Path(root)/'smoke'
    if (output/'failed.json').exists():raise RuntimeError('Smoke failed; inspect it before full training')
    record=json.loads((output/'completed.json').read_text())
    if (record.get('status')!='completed' or record.get('stage')!='smoke'
            or record.get('protocol')!='esopd_environment_belief_v1'):
        raise RuntimeError('A completed belief smoke is required before full training')
    if record.get('code_sha256')!=code_identity():
        raise RuntimeError('Shared code changed since smoke; run a new smoke in a fresh output root')
    if (record.get('model')!=model or record.get('seed')!=seed
            or record.get('training_gpus')!=gpus):
        raise RuntimeError('Full launch settings differ from the verified smoke')
    steps=record['steps']
    expected=OmegaConf.to_container(configuration(output,steps,seed,strength,True,model,gpus,ray_cpus,thinking=thinking),resolve=True)
    actual=OmegaConf.to_container(OmegaConf.load(output/'resolved.yaml'),resolve=True)
    # A free port is chosen independently for every process; all experiment
    # settings, including allocation, model, data paths and strength, must match.
    actual.get('ray_init',{}).pop('dashboard_port',None)
    if actual!=expected:raise RuntimeError('Full launch settings differ from the verified smoke')
    verify(output,steps,True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--model',choices=('1.7b','4b','8b'),default='1.7b')
    p.add_argument('--gpus',help='Physical GPU indices; default eight for 1.7B, 0-3 for 4B, 4-7 for 8B')
    p.add_argument('--ray-cpus',type=int,default=48)
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--strength',type=float,default=.5)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--thinking',action='store_true',help='Explicit historical thinking-mode reproduction; default is non-thinking')
    mode.add_argument('--no-thinking',dest='thinking',action='store_false',help='Explicit non-thinking mode (default)')
    p.set_defaults(thinking=False)
    p.add_argument('--smoke-steps',type=int,default=3)
    p.add_argument('--stage',choices=('all','smoke','full'),default='all',
        help='smoke only; full only after a successful smoke in the same output root; or both')
    p.add_argument('--skip-smoke',action='store_true',
        help='Explicitly start fresh full training without prior smoke; requires --stage full and a new output root')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.skip_smoke and a.stage!='full':p.error('--skip-smoke requires --stage full')
    if a.steps<1 or a.smoke_steps<1 or a.ray_cpus<1:p.error('Positive step/CPU budgets required')
    a.gpus=gpu_devices(a.gpus or ('0,1,2,3' if a.model=='4b' else '4,5,6,7' if a.model=='8b' else '0,1,2,3,4,5,6,7'))
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpus
    root=a.output_root.resolve()
    is_smoke=a.stage=='smoke'
    cfg=configuration(root/('smoke' if is_smoke else 'full'),a.smoke_steps if is_smoke else a.steps,
        a.seed,a.strength,is_smoke,model=a.model,gpus=a.gpus,ray_cpus=a.ray_cpus,thinking=a.thinking)
    if a.dry_run:
        print(OmegaConf.to_yaml(cfg,resolve=True));return
    if a.strength<=0:p.error('Use original ESOPD entry for training without belief modulation')
    if a.stage=='full':
        if (root/'full').exists():raise FileExistsError('Full output already exists; old experiments are preserved')
        if a.skip_smoke:
            if root.exists():raise FileExistsError('Direct full training requires a fresh output root; old experiments are preserved')
            print('[belief] Prior smoke explicitly skipped; starting fresh full training after resource/data preflight.',flush=True)
        else:
            verify_prior_smoke(root,a.seed,a.strength,a.model,a.gpus,a.ray_cpus,thinking=a.thinking)
    elif root.exists():raise FileExistsError('Use a fresh belief output root; old experiments are preserved')
    preflight_allocation(cfg,a.gpus)
    import fcntl
    (ROOT/'data').mkdir(exist_ok=True)
    with (ROOT/'data/.belief_prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.model=='1.7b':alfworld_matrix.prepare_data('full')
        else:
            from es_opd.launch import prepare_data
            prepare_data(cfg,'alfworld')
    root.mkdir(exist_ok=a.stage=='full')
    initial_code=code_identity()
    if a.stage!='full':
        run_one(root/'smoke',a.smoke_steps,a.seed,a.strength,True,a.model,a.gpus,a.ray_cpus,thinking=a.thinking)
        if code_identity()!=initial_code:raise RuntimeError('Shared code changed during smoke; use a new output root')
        if a.stage=='smoke':
            print(f'Smoke passed. Full training was not started. Reuse --output-root {root} with --stage full.',flush=True)
            return
    if code_identity()!=initial_code:raise RuntimeError('Shared code changed during preparation; rerun smoke')
    if not a.skip_smoke:verify_prior_smoke(root,a.seed,a.strength,a.model,a.gpus,a.ray_cpus,thinking=a.thinking)
    # Smoke weights/optimizer are deliberately not used for the full run.
    smoke_check='skipped_explicitly' if a.skip_smoke else 'verified'
    run_one(root/'full',a.steps,a.seed,a.strength,False,a.model,a.gpus,a.ray_cpus,smoke_check=smoke_check,thinking=a.thinking)
    (root/'workflow_completed.json').write_text(json.dumps(dict(steps=a.steps,
        protocol='esopd_environment_belief_v1',smoke_check=smoke_check))+'\n')


if __name__=='__main__':main()
