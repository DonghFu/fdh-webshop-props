"""Continue existing A/B/C/D arms without rerunning their first 30 updates."""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from es_opd.causal import ARMS, arm_config, checkpoint_inventory, continuation_config, digest
from es_opd.launch import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('checkpoints/esopd_causal_8b_s0'))
    parser.add_argument('--to-step', type=int, default=150)
    parser.add_argument('--arm', choices=['all', *ARMS], default='all')
    parser.add_argument('--print-command', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('ALFWORLD_DATA', '/gemini/space/sqs1/datasets/alfworld')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from omegaconf import OmegaConf
    from es_opd.validation import validate_config

    root = args.root.resolve()
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    plans = {}
    for arm in (list(ARMS) if args.arm == 'all' else [args.arm]):
        out = root / arm
        step = int((out / 'latest_checkpointed_iteration.txt').read_text().strip())
        checkpoint = out / f'global_step_{step}'
        _, state, inventory = checkpoint_inventory(checkpoint)
        cfg = OmegaConf.to_container(OmegaConf.load(out / 'es_opd_resolved.yaml'), resolve=True)
        pilot = cfg['algorithm']['es_opd']['causal_pilot']
        if pilot['arm'] != arm or step < 80:
            raise ValueError(f'{arm}: expected the completed step80 pilot or a later continuation')
        if digest(json.loads(Path(pilot['probes_path']).read_text())) != manifest['probes_hash']:
            raise ValueError('Fixed probes differ from the original matrix')
        expected = arm_config(manifest['source_config'], manifest['source'], out, arm,
                              pilot['stop_step'], pilot['probes_path'], manifest['probes_hash'])
        # The only prior continuation changes are restoration and duplicate
        # initial validation; all experimental settings must still match.
        expected['trainer']['resume_mode'] = cfg['trainer']['resume_mode']
        expected['trainer']['resume_from_path'] = cfg['trainer']['resume_from_path']
        expected['trainer']['val_before_train'] = cfg['trainer']['val_before_train']
        if cfg != expected:
            raise ValueError(f'{arm}: saved configuration drifted from the original matrix')
        target = continuation_config(cfg, state, checkpoint, args.to_step)
        validate_config(OmegaConf.create(target))
        if step == args.to_step:
            print(f'[{arm}] already at step {step}; skip', flush=True)
            continue
        command = [sys.executable, '-u', '-m', 'verl.trainer.main_es_opd',
                   '--config-path', str(out), '--config-name', 'es_opd_resolved']
        print(f'[{arm}] lambda={ARMS[arm][0]} beta={ARMS[arm][1]} step {step} -> {args.to_step}', flush=True)
        print(shlex.join(command), flush=True)
        plans[arm] = (target, checkpoint, inventory, command)
    if args.print_command or not plans:
        return
    with (root / '.matrix.lock').open('a') as lock:
        # Hold the matrix lock throughout: two resume jobs cannot write the same arm.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError('Matrix changed during planning; rerun the command')
        for arm, (cfg, checkpoint, inventory, command) in plans.items():
            if checkpoint_inventory(checkpoint)[2] != inventory:
                raise RuntimeError(f'{arm}: resume checkpoint changed during planning')
        manifest['stop_step'] = args.to_step
        manifest.setdefault('continuations', []).append(dict(
            stop_step=args.to_step, sources={arm: str(plan[1]) for arm, plan in plans.items()},
            changes=['extend stop step only', 'resume saved model/optimizer/LR/dataloader/ES state',
                     'skip duplicate initial validation; preserve original step50 evidence']))
        temporary = root / 'manifest.resume.tmp'
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        temporary.replace(manifest_path)
        statuses = {}
        for arm, (cfg, checkpoint, inventory, command) in plans.items():
            out = root / arm
            saved = out / 'es_opd_resolved.yaml'
            backup = out / f'es_opd_resolved.before_resume_{checkpoint.name}.yaml'
            if not backup.exists():
                backup.write_bytes(saved.read_bytes())
            OmegaConf.save(OmegaConf.create(cfg), saved, resolve=True)
            with (out / 'train.log').open('a') as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    statuses[arm] = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait()
                    raise
            (out / 'exit_status.json').write_text(json.dumps(dict(exit_code=statuses[arm])))
            print(f'[{arm}] exit={statuses[arm]}', flush=True)
    from analysis.analyze_esopd_causal import export, write_report
    write_report(export(root), ROOT / 'analysis/esopd_causal_results_150', plots=False)
    raise SystemExit(1 if any(statuses.values()) else 0)


if __name__ == '__main__':
    main()
