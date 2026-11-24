"""Validate a full-state, same-recipe belief ESOPD checkpoint before restore."""
import json
from pathlib import Path


def check_checkpoint(config):
    from omegaconf import OmegaConf

    if config.trainer.resume_mode != 'resume_path':
        raise ValueError('Belief restore requires an explicit resume_path')
    checkpoint = Path(config.trainer.resume_from_path).resolve()
    if not checkpoint.name.startswith('global_step_'):
        raise ValueError('Select a global_step_N checkpoint')
    step = int(checkpoint.name.removeprefix('global_step_'))
    source = OmegaConf.load(checkpoint.parent / 'resolved.yaml')
    state_path = checkpoint / 'es_opd_state.json'
    state = json.loads(state_path.read_text())
    if state['schedule']['step'] != step:
        raise ValueError('Checkpoint step differs from ESOPD schedule')
    if state['config'] != OmegaConf.to_container(config.algorithm.es_opd, resolve=True):
        raise ValueError('ESOPD recipe differs from checkpoint')
    # A continuation changes only process/output settings, not the experiment.
    old = OmegaConf.to_container(source, resolve=True)
    new = OmegaConf.to_container(config, resolve=True)
    for item in (old, new):
        item.pop('ray_init', None)
        for key in ('default_local_dir', 'experiment_name', 'resume_mode',
                    'resume_from_path', 'val_before_train'):
            item['trainer'].pop(key, None)
    if old != new:
        raise ValueError('Training recipe differs from source resolved.yaml')
    if step >= int(config.trainer.total_training_steps):
        raise ValueError('Checkpoint already reaches the requested total steps')
    world = int(source.trainer.n_gpus_per_node) * int(source.trainer.nnodes)
    required = [checkpoint / 'data.pt', state_path]
    for rank in range(world):
        for kind in ('model', 'optim', 'extra_state'):
            required.append(checkpoint / 'actor' / f'{kind}_world_size_{world}_rank_{rank}.pt')
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError('Incomplete full-state checkpoint: ' + ', '.join(missing))
    return checkpoint, step
