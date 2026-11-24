"""Continue the saved ALFWorld belief recipe in a fresh evidence directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys

from omegaconf import OmegaConf, open_dict

from benchmark.esopd_belief_alfworld import ROOT, code_identity, gpu_devices, preflight_allocation, stream_training, verify
from es_opd.belief_resume import check_checkpoint
from es_opd.validation import validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Original full directory')
    parser.add_argument('--checkpoint-step', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError('Use a fresh continuation directory; source evidence is preserved')
    gpus = gpu_devices(args.gpus)
    cfg = OmegaConf.load(source / 'resolved.yaml')
    record = json.loads((source / 'launch.json').read_text())
    if record.get('protocol') != 'esopd_environment_belief_v1' or record.get('stage') != 'full':
        raise ValueError('Expected a full belief ESOPD run')
    current_code = code_identity()
    for path, digest in record['code_sha256'].items():
        # The sole changed historical file admits this checked restore path;
        # its fresh-run and weight computation behavior are unchanged.
        # The builder's new-run thinking default is irrelevant here: this
        # launcher loads and exactly validates the source's saved configuration.
        if path not in {'es_opd/belief_routes.py', 'benchmark/esopd_belief_alfworld.py'} and current_code.get(path) != digest:
            raise ValueError('Training code changed since source run: ' + path)
    if len(gpus.split(',')) != int(cfg.trainer.n_gpus_per_node) or int(cfg.trainer.nnodes) != 1:
        raise ValueError('Keep the original single-node FSDP world size')
    checkpoint = source / f'global_step_{args.checkpoint_step}'
    tag = hashlib.sha256(str(output).encode()).hexdigest()[:12]
    with open_dict(cfg):
        cfg.trainer.resume_mode = 'resume_path'
        cfg.trainer.resume_from_path = str(checkpoint)
        cfg.trainer.default_local_dir = str(output)
        # Avoid an extra validation before the next training update.
        cfg.trainer.val_before_train = False
        cfg.ray_init.address = 'local'
        cfg.ray_init.namespace = 'esopd_belief_' + tag
        cfg.ray_init._temp_dir = '/tmp/ebr_' + tag
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            cfg.ray_init.dashboard_port = sock.getsockname()[1]
    validate_config(cfg)
    _, step = check_checkpoint(cfg)
    # Copy only durable history through the restored step, so an interrupted,
    # unsaved update is not counted twice. Original files are never modified.
    histories = {}
    for name in ('iteration_metrics.jsonl', 'es_opd_metrics.jsonl', 'belief_route_metrics.jsonl'):
        path = source / name
        histories[name] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        histories[name] = [row for row in histories[name] if int(row['step']) <= step]
    if [row['step'] for row in histories['iteration_metrics.jsonl']] != list(range(1, step + 1)):
        raise ValueError('Source has incomplete or duplicate durable iteration history')
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus
    preflight_allocation(cfg, gpus)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in histories.items():
        (output / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    for name in ('eval_panel.json', 'initial_validation.json'):
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)
    for name in ('resolved.yaml', 'es_opd_resolved.yaml'):
        OmegaConf.save(cfg, output / name, resolve=True)
    command = [sys.executable, '-B', '-u', '-m', 'verl.trainer.main_es_opd',
               '--config-path', str(output), '--config-name', 'resolved']
    record.update(command=command, initialization='full-state checkpoint continuation',
                  resume_from=str(checkpoint), resumed_step=step, source_run=str(source),
                  training_gpus=gpus, steps=int(cfg.trainer.total_training_steps))
    record['source_code_sha256'] = record['code_sha256']
    record['code_sha256'] = current_code
    record['resume_code_sha256'] = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in ('benchmark/resume_belief_alfworld.py', 'es_opd/belief_resume.py')
    }
    for key in ('status', 'error'):
        record.pop(key, None)
    (output / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'[resume] Restore step {step}; next update {step + 1}; total {cfg.trainer.total_training_steps}', flush=True)
    print(f'[resume] Evidence: {output}; original run preserved: {source}', flush=True)
    try:
        stream_training(command, output, gpus)
        verify(output, int(cfg.trainer.total_training_steps))
    except BaseException as exc:
        (output / 'failed.json').write_text(json.dumps(dict(record, error=str(exc)), indent=2) + '\n')
        raise
    (output / 'completed.json').write_text(json.dumps(dict(record, status='completed'), indent=2) + '\n')


if __name__ == '__main__':
    main()
