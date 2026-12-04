import json
import os
import tempfile
from pathlib import Path
from omegaconf import OmegaConf
import ray
from verl.trainer.main_sdar import run_sdar
from storage_retry import shared_open
import builtins

def main():
    assert builtins.open is shared_open
    root = Path(os.environ['PROPS_RUN'])
    step = int(os.environ['PROPS_CHECKPOINT_STEP'])
    attempt = Path(os.environ['PROPS_IO_ATTEMPT'])
    launch = Path(os.environ['PROPS_TRY_DIR'])
    cfg = OmegaConf.load(os.environ['PROPS_PREVIOUS_CONFIG'])
    cfg.trainer.resume_from_path = str(root/'checkpoints'/f'global_step_{step}') if step else None
    cfg.trainer.val_before_train = False
    cfg.trainer.resume_mode = 'resume_path' if step else 'disable'
    cfg.ray_init._temp_dir = tempfile.mkdtemp(prefix='wprops-io-',dir='/tmp')
    assert cfg.algorithm.props.distill_coef == 0.1 and cfg.algorithm.props.guided_coef == 1.0
    assert cfg.algorithm.props.api_workers == 4 and cfg.trainer.total_training_steps == 150 and cfg.data.val_batch_size == 128
    assert (root/'eval_panel.json').read_bytes() == (attempt/'prior_eval_panel.json').read_bytes()
    OmegaConf.save(cfg, launch/'resolved.yaml', resolve=True)
    if not (attempt/'resolved.yaml').exists():
        OmegaConf.save(cfg, attempt/'resolved.yaml', resolve=True)
    start = f'Restoring checkpoint {step}' if step else 'Starting from Qwen3-1.7B base weights'
    print(f'{start}; next step {step+1}; shared storage retries active', flush=True)
    try:
        run_sdar(cfg)
    finally:
        ray.shutdown()

if __name__=='__main__':
    main()
