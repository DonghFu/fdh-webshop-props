"""Run a strictly matched 2x2 continuation through the original ESOPD trainer."""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from es_opd.causal import ARMS, arm_config, checkpoint_inventory, digest, validate_arm, validate_source
from es_opd.launch import ROOT, preflight, prepare_data
from es_opd.validation import validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Published healthy original 8B Route checkpoint (e.g. step 50)')
    parser.add_argument('--output', type=Path, default=Path('checkpoints/esopd_causal_8b_s0'))
    parser.add_argument('--arm', choices=['all', *ARMS], default='all')
    parser.add_argument('--updates', type=int, default=30)
    parser.add_argument('--print-command', action='store_true', help='Validate and print; no GPU imports or output writes')
    parser.add_argument('--check', action='store_true', help='Validate environment and data; no training')
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('ALFWORLD_DATA', '/gemini/space/sqs1/datasets/alfworld')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from omegaconf import OmegaConf
    source, root = args.source.resolve(), args.output.resolve()
    step, state, inventory = checkpoint_inventory(source)
    source_cfg = OmegaConf.to_container(OmegaConf.load(source.parent / 'es_opd_resolved.yaml'), resolve=True)
    validate_source(source_cfg, state)
    probes = json.loads((ROOT / 'analysis/esopd_causal_probes.json').read_text())
    probe_path = root / 'probes.json'
    chosen = list(ARMS) if args.arm == 'all' else [args.arm]
    configs = {}
    for arm in chosen:
        cfg = arm_config(source_cfg, source, root / arm, arm, step + args.updates, probe_path, digest(probes))
        validate_arm(cfg, source_cfg)
        validate_config(OmegaConf.create(cfg))
        configs[arm] = cfg
        # Fully resolved saved original config, same training entry point; no guessed preset defaults.
        command = [sys.executable, '-u', '-m', 'verl.trainer.main_es_opd', '--config-path',
                   str(root / arm), '--config-name', 'es_opd_resolved']
        print(f'[{arm}] coef={ARMS[arm][0]} entropy_coeff={ARMS[arm][1]} 8 GPUs step {step} -> {step + args.updates}')
        print(shlex.join(command), flush=True)
    if args.print_command:
        return
    for cfg in configs.values():
        preflight(OmegaConf.create(cfg), 'alfworld')
        prepare_data(OmegaConf.create(cfg), 'alfworld')
    if args.check:
        return
    manifest = dict(schema=1, source=str(source), source_config=source_cfg,
                    source_config_hash=digest(source_cfg), inventory=inventory,
                    probes_hash=digest(probes), start_step=step, stop_step=step + args.updates,
                    arms={arm: dict(coef=values[0], entropy_coeff=values[1]) for arm, values in ARMS.items()},
                    common_changes=['actor microbatch=2 (8 GPUs)', 'serial checkpoint writes',
                                    'evaluate/probe every 5 steps', 'save every 10 steps; retain 2',
                                    'stop early without changing original LR horizon'])
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    # Separate platform jobs may share a matrix root. Reserve their arm dirs and
    # write shared metadata under one lock; never read a half-written manifest.
    with (root / '.matrix.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Existing matrix has different source/config/probes; choose a new output root')
        for arm in chosen:
            if (root / arm).exists():
                raise FileExistsError(f'Pilot destination already exists: {root / arm}; choose a new --output')
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        probe_path.write_text(json.dumps(probes, ensure_ascii=False, indent=2))
        for arm in chosen:
            (root / arm).mkdir()
    statuses = {}
    for arm, cfg in configs.items():
        # Catch source mutation between sequential arms, including shared-storage saves.
        if checkpoint_inventory(source)[2] != inventory:
            raise RuntimeError('Source checkpoint changed since planning; abort unmatched fork')
        out = root / arm
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(cfg), out / 'es_opd_resolved.yaml', resolve=True)
        command = [sys.executable, '-u', '-m', 'verl.trainer.main_es_opd', '--config-path', str(out), '--config-name', 'es_opd_resolved']
        (out / 'launch.json').write_text(json.dumps(dict(command=command, source=str(source),
                                                       source_config_hash=digest(source_cfg), arm=arm), indent=2))
        with (out / 'train.log').open('a') as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        statuses[arm] = status
        (out / 'exit_status.json').write_text(json.dumps(dict(exit_code=status)))
        print(f'[{arm}] exit={status}', flush=True)
    from analysis.analyze_esopd_causal import export, write_report
    payload = export(root)
    write_report(payload, ROOT / 'analysis/esopd_causal_results', plots=False)
    raise SystemExit(1 if any(statuses.values()) else 0)


if __name__ == '__main__':
    main()
