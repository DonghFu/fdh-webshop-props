"""Resume 1635 PROPS and validate the selected memory settings on archived turns."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import tempfile

import ray
from omegaconf import OmegaConf
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

ROOT = Path(__file__).resolve().parent

@ray.remote(num_cpus=1)
def train(cfg):
    from verl.trainer.main_sdar import SDARTaskRunner
    import verl.workers.fsdp_workers as workers
    from webshop_online_props.trainer import OnlineWebshopTrainer
    from probe_worker import ReplayWorker
    from replay_probe import validate_then_fit

    workers.ActorRolloutRefWorker = ReplayWorker
    base_fit = OnlineWebshopTrainer.fit
    def fit(trainer):
        validate_then_fit(trainer, base_fit)
    OnlineWebshopTrainer.fit = fit
    return SDARTaskRunner.__ray_metadata__.modified_class.run(None, cfg)

def main():
    run = Path(os.environ['PROPS_RUN'])
    attempt = run/'attempts'/os.environ['PROPS_ATTEMPT']
    config = OmegaConf.load(os.environ['PROPS_PREVIOUS_CONFIG'])
    c = run/'checkpoints'
    checkpoint = c/'global_step_35'
    assert (c/'latest_checkpointed_iteration.txt').read_text().strip()=='35'
    assert json.loads((checkpoint/'checkpoint_complete.json').read_text())['global_step']==35
    assert all((checkpoint/'actor'/f'{kind}_world_size_4_rank_{i}.pt').stat().st_size for i in range(4) for kind in ('model','optim','extra_state'))
    assert (checkpoint/'data.pt').stat().st_size and (checkpoint/'es_opd_state.json').stat().st_size
    cfg_excluded=set(config.algorithm.props.excluded_task_ids)
    assert cfg_excluded <= set(json.loads((run/'excluded_train_tasks.json').read_text())['task_ids'])
    config.trainer.val_before_train=False
    config.trainer.resume_mode='resume_path'
    config.trainer.resume_from_path=str(checkpoint)
    config.actor_rollout_ref.actor.prefetch_minibatches=True
    config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    config.ray_init._temp_dir=tempfile.mkdtemp(prefix='wprops-mem-',dir='/tmp')
    with open('/tmp/webshop-online-props-gpu-0-3.lock','a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).split()
        assert len(memory)==4 and max(map(int,memory))<1024, memory
        old=attempt/'superseded'
        if not (old/'archive_complete').is_file():
            old.mkdir(parents=True,exist_ok=True)
            metrics=c/'iteration_metrics.jsonl'
            backup=old/metrics.name
            if not backup.exists():shutil.copy2(metrics,backup)
            lines=[s for s in backup.read_text().splitlines() if json.loads(s)['step']<=35]
            assert json.loads(lines[-1])['step']==35
            temp=metrics.with_suffix('.resume.tmp'); temp.write_text('\n'.join(lines)+'\n');temp.replace(metrics)
            for folder in (c/'props_rollouts',c/'props/online_skills',run/'rollouts',c/'rejected_rollouts'):
                if folder.exists():
                    for f in folder.iterdir():
                        step=f.stem.removeprefix('iteration_')
                        if step.isdecimal() and int(step)>35:
                            target=old/f.relative_to(run)
                            target.parent.mkdir(parents=True,exist_ok=True)
                            f.rename(target)
            for f in (c/'sampling_progress.json',c/'teacher_api_calls.jsonl'):
                if f.is_file():f.rename(old/f.name)
            shutil.copy2(run/'eval_panel.json',attempt/'prior_eval_panel.json')
            (old/'archive_complete').touch()
        OmegaConf.save(config,attempt/'resolved.yaml',resolve=True)
        print('Restoring step 35; archived old step 36 and partial 37 in',old,flush=True)
        kwargs=OmegaConf.to_container(config.ray_init,resolve=True)
        ray.init(runtime_env=get_ppo_ray_runtime_env(),**kwargs)
        try:ray.get(train.remote(config))
        finally:ray.shutdown()
        import time
        for _ in range(60):
            used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            if max(map(int,used.split()))<1024:break
            time.sleep(1)
        else:raise RuntimeError('Replay workers did not release the four GPUs')
        cfg=OmegaConf.load(attempt/'resolved.yaml')
        cfg.ray_init._temp_dir=tempfile.mkdtemp(prefix='wprops-prod-',dir='/tmp')
        OmegaConf.save(cfg,attempt/'resolved.yaml',resolve=True)
        from verl.trainer.main_sdar import run_sdar
        print('Formal production resume from checkpoint 35; fresh Ray workers, microbatch',
              cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,'prefetch',
              cfg.actor_rollout_ref.actor.prefetch_minibatches,flush=True)
        try:run_sdar(cfg)
        finally:ray.shutdown()
if __name__=='__main__': main()
