"""Train-side signal audit and five matched, opt-in, 4B short experiments.

No SSH, Git, package installation, broad process cleanup or checkpoint deletion.
Development machine pulls code; this runner is for a fresh eight-GPU allocation.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'analysis/esopd_trajectory_return_20261026_123437_3688399/evidence/runs'
SOURCES = {'alfworld': ('8b529dbe7b60dd9d', 'es_opd_resolved.yaml.gz'),
           'scienceworld': ('aa35dcfba1ab74b4', 'resolved.yaml.gz'),
           'search': ('5441f1eebed556cd', 'resolved.yaml.gz'),
           'webshop': ('510d7ac3bc07dd2b', 'resolved.yaml.gz')}
ARMS = ('P0', 'P1', 'P2', 'P3', 'P4')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_config(task):
    from omegaconf import OmegaConf
    run, name = SOURCES[task]
    path = EVIDENCE / run / name
    with gzip.open(path, 'rt') as f:
        cfg = OmegaConf.create(f.read())
    cfg.actor_rollout_ref.model.path = str(Path(os.getenv('MODELS_ROOT', '/gemini/space/sqs1/models')) / 'Qwen3-4B')
    cfg.algorithm.es_opd.skills_dir = str(ROOT / 'skills' / task)
    # Audit/short-pilot intervention is intentionally independent from the
    # ScienceWorld recovery recipe's 20-update no-KD warmup.
    es = cfg.algorithm.es_opd
    es.coef = .001
    es.aux_warmup_steps = es.aux_ramp_steps = 0
    es.scienceworld_audit = False
    es.forward_micro_batch_size = 1
    es.successful_episodes_only = es.abort_on_collapse = False
    es.reuse_distribution_forward = es.policy_global_token_mean = True
    es.teacher_source, es.schedule, es.divergence = 'skills', 'fixed', 'fkl'
    es.late_stage_mode = 'none'
    cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 1
    cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 1
    cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = 1
    cfg.actor_rollout_ref.rollout.enforce_eager = True
    cfg.actor_rollout_ref.rollout.free_cache_engine = True
    cfg.actor_rollout_ref.rollout.gpu_memory_utilization = .4
    # This vLLM adapter copies every SamplingParams-compatible rollout key
    # into each request. A fixed request seed makes repeated group prompts
    # generate identical continuations, eliminating GRPO reward differences.
    # Leave the request seed unset; the engine already defaults to seed=0.
    # Environment/data seeds below still freeze task selection and ordering.
    cfg.actor_rollout_ref.rollout.pop('seed', None)
    cfg.trainer.resume_mode, cfg.trainer.resume_from_path = 'disable', None
    cfg.trainer.logger = ['console']
    cfg.trainer.log_val_generations = 0
    cfg.trainer.log_progress = cfg.trainer.report_episode_metrics = True
    cfg.actor_rollout_ref.actor.checkpoint.serial_rank_saves = True
    cfg.trainer.max_actor_ckpt_to_keep = 1
    cfg.env.alfworld.fixed_eval = False
    cfg.env.seed = 0
    cfg.data.seed = 0
    if task == 'scienceworld':
        cfg.data.train_files = str(Path(os.getenv('SCIENCEWORLD_DATA_ROOT', '/gemini/space/sqs1/datasets')) / 'scienceworld_agentgym/train_disjoint.parquet')
    elif task == 'search':
        cfg.data.train_files = str(Path(os.getenv('SEARCH_PROCESSED', '/gemini/space/sqs1/datasets/searchR1_processed_direct')) / 'train.parquet')
    return cfg, dict(run_id=run, file=str(path.relative_to(ROOT)), sha256=sha(path))


def task_identity(task, row):
    kw = row.get('env_kwargs') or {}
    if isinstance(kw, str):
        kw = json.loads(kw)
    if task == 'search':
        value = kw.get('question')
        if not value:
            raise ValueError('Search row has no actual env_kwargs.question')
        # Same question across data_source is still the same held-out task.
        return hashlib.sha256(str(value).strip().encode()).hexdigest()
    if task == 'scienceworld':
        if kw.get('item_id') is None:
            raise ValueError('ScienceWorld row has no actual item_id')
        return str(kw['item_id'])
    return str(row.get('extra_info', {}).get('index', 0))


def split_data(task, cfg, output):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    output.mkdir()
    src = Path(str(cfg.data.train_files))
    if task == 'webshop':
        # Official WebShop parquet rows contain no goals. The train environment
        # chooses goals; never claim that placeholder row IDs are goal IDs.
        rows = [dict(data_source='text', prompt=[dict(role='user', content='')], ability='agent',
                     extra_info=dict(split='train', index=i)) for i in range(16)]
        table = pa.Table.from_pylist(rows)
        source = dict(kind='official-template-rows', task_ids_from='training environment reset')
    else:
        table = pq.read_table(src)
        source = dict(path=str(src), sha256=sha(src), rows=len(table))
    if task in {'search', 'scienceworld'}:
        minimal = table.select([k for k in ('env_kwargs', 'data_source') if k in table.column_names]).to_pylist()
        identities = [task_identity(task, row) for row in minimal]
        unique, groups = {}, {}
        for i, (identity, row) in enumerate(zip(identities, minimal)):
            if identity not in unique:
                unique[identity] = i
                groups.setdefault(str(row.get('data_source', 'unknown')), []).append(identity)
        rng = np.random.default_rng(0)
        for values in groups.values():
            rng.shuffle(values)
        # Round robin sources, then deterministic split at TASK level.
        ordered = []
        keys = sorted(groups)
        for i in range(max(map(len, groups.values()))):
            ordered += [groups[k][i] for k in keys if i < len(groups[k])]
        if len(ordered) < 16+32+int(cfg.data.train_batch_size):
            raise ValueError('Insufficient disjoint training task identities for audit16/dev32/train')
        audit_ids, dev_ids = ordered[:16], ordered[16:48]
        excluded = set(audit_ids + dev_ids)
        indices = {'audit': [unique[x] for x in audit_ids], 'dev': [unique[x] for x in dev_ids],
                   'train': [i for i, identity in enumerate(identities) if identity not in excluded]}
        source.update(audit_task_ids=audit_ids, dev_task_ids=dev_ids,
                      disjoint_by_actual_task=True, seed=0)
    else:
        if len(table) < 16:
            raise ValueError('Need at least sixteen template rows')
        indices = {'audit': list(range(16))}
        source.update(disjoint_by_actual_task=False, reason='Template rows do not identify environment tasks')
    for split, ids in indices.items():
        pq.write_table(table.take(pa.array(ids, type=pa.int64())), output / (split+'.parquet'))
    source['files'] = {split: dict(path=str(output/(split+'.parquet')), rows=len(ids),
                      sha256=sha(output/(split+'.parquet'))) for split, ids in indices.items()}
    (output / 'manifest.json').write_text(json.dumps(source, indent=2))
    return output


def config_for(task, base, data, output, *, mode='train', arm='P3', steps=20, calibration=None, search_url=None):
    from omegaconf import OmegaConf, open_dict
    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    with open_dict(cfg):
        cfg.algorithm.es_opd.feedback_pilot = dict(version=1, mode=mode, arm=arm,
            calibration=str(calibration) if calibration else None, observation_slot=256, skills_tokens=64,
            observation_tokens=128, observation_turns=64, record_turns=64,
            obs_coef=.01, obs_clip=.2, gate_mean=.1)
        cfg.trainer.default_local_dir = str(output)
        cfg.trainer.experiment_name = output.name
        cfg.trainer.project_name = 'esopd_feedback_pilot_v1'
        cfg.trainer.val_only = mode == 'audit'
        cfg.trainer.val_before_train = True
        cfg.trainer.total_training_steps = steps
        cfg.trainer.total_epochs = steps
        cfg.trainer.test_freq = steps
        cfg.trainer.save_freq = steps
        cfg.data.train_files = str(data/'train.parquet' if mode == 'train' else data/'audit.parquet')
        cfg.data.val_files = str(data/'dev.parquet' if mode == 'train' else data/'audit.parquet')
        cfg.data.val_batch_size = 32 if mode == 'train' else 16
        # Greedy fixed training-side panel for all pilot arms, not paper scores.
        cfg.actor_rollout_ref.rollout.val_kwargs.do_sample = False
        cfg.actor_rollout_ref.rollout.val_kwargs.temperature = 0.
        cfg.actor_rollout_ref.rollout.val_kwargs.n = 1
        if mode == 'audit':
            cfg.data.train_batch_size = 16
            cfg.env.rollout.n = 1
        if search_url:
            cfg.env.search.search_url = search_url
    from es_opd.validation import validate_config
    validate_config(cfg)
    return cfg


def stream(command, cwd, env, output):
    with (output/'train.log').open('w') as log:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
        finally:
            child.stdout.close()
        if status:
            raise RuntimeError(f'Exit {status}; see {output / "train.log"}')


@contextmanager
def retriever(task, output):
    if task != 'search':
        yield None
        return
    from benchmark.search_webshop_smoke import (search_paths, available_port,
        retriever_command, wait_for_retriever)
    corpus, _, model = search_paths()
    port = available_port()
    log_path = output/'retriever.log'
    with log_path.open('w') as log:
        child = subprocess.Popen(retriever_command(corpus, model, port), cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='4,5,6,7'), stdout=log, stderr=subprocess.STDOUT)
        try:
            yield wait_for_retriever(child, port, log_path)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def run_one(task, cfg, output, source):
    from omegaconf import OmegaConf
    output.mkdir()
    cwd = ROOT
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(ROOT), RAY_ADDRESS='local',
        RAY_TMPDIR='/tmp/fb_'+hashlib.sha256(str(output).encode()).hexdigest()[:12],
        CUDA_VISIBLE_DEVICES='0,1,2,3' if task == 'search' else '0,1,2,3,4,5,6,7',
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    if task == 'webshop':
        from benchmark.webshop_official_reference import prepare
        from benchmark.webshop_remaining import local_overlay
        from benchmark.webshop_java import configure_java
        record = prepare(output/'official', Path(cfg.actor_rollout_ref.model.path), 'sdar', 'eval',
                         layout='paper8', retrieval='catalog1k', model_size='4b')
        cwd = Path(record['source_directory'])
        record['feedback_overlay'] = local_overlay(cwd)
        (output/'official/reference.json').write_text(json.dumps(record, indent=2))
        cfg.algorithm.es_opd.skills_dir = str(cwd/'skills/webshop')
        env['PYTHONPATH'] = str(cwd)
        configure_java(env)
        env.setdefault('_JAVA_OPTIONS', '-XX:+UseSerialGC -Xss512k -Xmx1g')
        for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
            env.pop(key, None)
    OmegaConf.save(cfg, output/'resolved.yaml', resolve=True)
    command = [sys.executable, '-u', '-m', 'verl.trainer.main_es_opd',
               '--config-path', str(output), '--config-name', 'resolved']
    launch = dict(task=task, source=source, command=command, cwd=str(cwd),
        time_utc=datetime.now(timezone.utc).isoformat(), initialization='fresh Qwen3-4B base, no optimizer/checkpoint restore',
        feedback=OmegaConf.to_container(cfg.algorithm.es_opd.feedback_pilot),
        model=cfg.actor_rollout_ref.model.path, training_gpus=env['CUDA_VISIBLE_DEVICES'])
    (output/'launch.json').write_text(json.dumps(launch, indent=2))
    (output/'launch.sh').write_text('#!/usr/bin/env bash\nset -eo pipefail\ncd '+shlex.quote(str(cwd))+'\n'+
        '\n'.join('export '+k+'='+shlex.quote(v) for k, v in env.items() if k in
            ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'RAY_ADDRESS', 'RAY_TMPDIR'))+'\n'+shlex.join(command)+'\n')
    print(f'[feedback] {task}/{output.name}; log={output / "train.log"}', flush=True)
    try:
        stream(command, cwd, env, output)
        mode = cfg.algorithm.es_opd.feedback_pilot.mode
        if mode == 'audit':
            if not (output/'audit_completed.json').is_file():
                raise RuntimeError('Driver exited without a complete audit/calibration marker')
        else:
            verify_training(output, int(cfg.trainer.total_training_steps), cfg.algorithm.es_opd.feedback_pilot.arm)
        (output/'completed.json').write_text(json.dumps(dict(status='completed', **launch), indent=2))
    except BaseException as exc:
        tail=''
        log_path=output/'train.log'
        if log_path.is_file():
            with log_path.open('rb') as log:
                log.seek(max(0,log_path.stat().st_size-65536))
                tail=log.read().decode('utf-8',errors='replace')
        (output/'failed.json').write_text(json.dumps(dict(error=str(exc),train_log_tail=tail, **launch), indent=2))
        raise


def verify_training(output, steps, arm):
    marker = output/'latest_checkpointed_iteration.txt'
    if not marker.exists() or marker.read_text().strip() != str(steps):
        raise RuntimeError('Final checkpoint publication marker missing/mismatched')
    rows = [json.loads(line) for line in (output/'iteration_metrics.jsonl').read_text().splitlines()]
    if not rows or int(rows[-1]['step']) != steps:
        raise RuntimeError('Missing iteration metrics for final update')
    for row in rows:
        for key, val in row.items():
            if isinstance(val, (float, int)) and not math.isfinite(val):
                raise RuntimeError(f'Nonfinite metric {key}')
        if row.get('feedback/obs_target_tokens', 0) <= 0 or 'feedback/obs_loss_scaled' not in row:
            raise RuntimeError('Observation tensors did not reach the actor update')
        if arm != 'P0' and row.get('feedback/obs_gate_sum', 0) <= 0:
            raise RuntimeError('Observation objective has zero realized mass')
        if not math.isfinite(float(row.get('actor/grad_norm', float('nan')))):
            raise RuntimeError('Actor gradient norm was not recorded/finite')
    if arm == 'P4' and max(row.get('feedback/shuffled_episode_fraction', 0) for row in rows) == 0:
        raise RuntimeError('P4 had no exchangeable episode strata; shuffled-F contrast is invalid')


def verified_audit_data(output):
    """Reuse only the immutable split recorded by this same task directory."""
    folder = output/'data'
    manifest = json.loads((folder/'manifest.json').read_text())
    for split, item in manifest['files'].items():
        path = folder/(split+'.parquet')
        if Path(item['path']).resolve() != path.resolve() or sha(path) != item['sha256']:
            raise ValueError(f'Frozen audit split changed: {path}')
    return folder


def completed_audit_action(output, task, base, source, *, skip_completed=False, retry_failed=False):
    """Never infer success from a directory or rerun a possibly active driver."""
    from omegaconf import OmegaConf
    run = output/'audit'
    if run.is_symlink():
        raise ValueError(f'Audit run must be an owned directory: {run}')
    saved_source = json.loads((output/'source.json').read_text())
    if saved_source != source:
        raise ValueError('Audit source recipe changed; use a fresh --output-root')
    saved = OmegaConf.load(run/'resolved.yaml')
    current = config_for(task, base, output/'data', run, mode='audit', arm='P0',
        search_url=saved.env.search.search_url if task=='search' else None)
    if task=='webshop':
        expected_skills=run/'official/source/skills/webshop'
        if Path(saved.algorithm.es_opd.skills_dir).resolve()!=expected_skills.resolve():
            raise ValueError('Unexpected isolated WebShop skill directory')
        current.algorithm.es_opd.skills_dir=str(expected_skills)
    if OmegaConf.to_container(current,resolve=True)!=OmegaConf.to_container(saved,resolve=True):
        raise ValueError('Saved audit configuration differs; use a fresh --output-root')
    verified_audit_data(output)
    complete = all((run/name).is_file() for name in ('completed.json','audit_completed.json','calibration.json'))
    failed = (run/'failed.json').is_file()
    if complete and failed:
        raise ValueError(f'Conflicting completed/failed markers; inspect {run}')
    if complete:
        if not skip_completed:
            raise FileExistsError(f'Completed audit exists; pass --skip-completed to verify and reuse: {run}')
        launch=json.loads((run/'completed.json').read_text())
        calibration=json.loads((run/'calibration.json').read_text())
        marker=json.loads((run/'audit_completed.json').read_text())
        details=json.loads((run/'feedback_signature.json').read_text())
        signature=hashlib.sha256(json.dumps(details,sort_keys=True,default=str).encode()).hexdigest()
        if launch.get('task')!=task or launch.get('feedback',{}).get('mode')!='audit' or not (
                signature==calibration.get('signature')==marker.get('signature')):
            raise ValueError('Audit completion identity/signature is inconsistent')
        expected_code={'es_opd/feedback_runtime.py','es_opd/feedback_space.py','verl/workers/actor/dp_actor.py',
                       'agent_system/multi_turn_rollout/rollout_loop.py','verl/trainer/ppo/step_opsd_spans.py'}
        changed=sorted(set(details['code']) ^ expected_code | {
            name for name in expected_code & set(details['code']) if sha(ROOT/name)!=details['code'][name]})
        if changed:
            raise ValueError('Feedback scoring code changed: '+', '.join(changed)+
                '; re-audit under a fresh --output-root. Recovery: bash '
                f'examples/es_opd/run_feedback_pilot_recover.sh {task}')
        model=Path(current.actor_rollout_ref.model.path)
        for name,value in details.get('model_files',{}).items():
            if name not in {'config.json','model.safetensors.index.json','tokenizer_config.json'} or sha(model/name)!=value:
                raise ValueError('Audited model metadata changed')
        skill_root=Path(current.algorithm.es_opd.skills_dir)
        for name,value in details['skills'].items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or sha(skill_root/relative)!=value:
                raise ValueError('Audited skill contents changed')
        from importlib.metadata import PackageNotFoundError, version
        for name,value in details.get('packages',{}).items():
            try: actual=version(name)
            except PackageNotFoundError: actual=None
            if actual!=value:raise ValueError(f'Audit environment package changed: {name}')
        return 'skip'
    if failed:
        if not retry_failed:
            raise FileExistsError(f'Failed audit retained; pass --retry-failed after diagnosing: {run}')
        record=json.loads((run/'failed.json').read_text())
        if record.get('task')!=task or record.get('feedback',{}).get('mode')!='audit':
            raise ValueError('Failure marker does not belong to this task audit')
        return 'retry'
    raise FileExistsError(f'Unmarked audit may be active; refusing to overwrite: {run}')


def verify_matrix_audit(audit_root, task, base, source):
    """Fail on stale calibration before starting retriever, Ray or GPU models.

    Repeat between arms because a development-machine pull can modify the
    shared source while the existing matrix driver remains alive.
    The worker still retains its exact runtime signature check as a final guard.
    """
    audit_root=Path(audit_root).resolve()
    calibration=audit_root/'audit/calibration.json'
    for required in (calibration, audit_root/'audit/audit_completed.json', audit_root/'audit/completed.json'):
        if not required.is_file():
            raise FileNotFoundError(f'Finish the signal audit first: {required}')
    if completed_audit_action(audit_root,task,base,source,skip_completed=True)!='skip':
        raise ValueError('A completed and compatible signal audit is required')
    data=verified_audit_data(audit_root)
    manifest=json.loads((data/'manifest.json').read_text())
    if not {'audit','dev','train'} <= set(manifest['files']):
        raise ValueError('Matrix audit must include immutable audit/dev/train splits')
    return data, calibration


@contextmanager
def audit_lock(output):
    import fcntl
    with (output/'.audit.lock').open('a') as handle:
        try:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another audit launcher owns {output}') from exc
        try:yield
        finally:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def run_audit(task, base, source, output, check_idle, *, skip_completed=False, retry_failed=False):
    existed=output.exists()
    if not existed:
        check_idle()
        output.mkdir(parents=True)  # Atomic creation rejects racing launchers.
    with audit_lock(output):
        if existed:
            action=completed_audit_action(output,task,base,source,
                skip_completed=skip_completed,retry_failed=retry_failed)
            if action=='skip':
                print(f'[feedback] SKIP verified completed {task}: {output / "audit"}',flush=True)
                return
            check_idle()
            data=verified_audit_data(output)
            archived=output/'failed_attempts'/('audit_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
            archived.parent.mkdir(exist_ok=True)
            (output/'audit').rename(archived)
            print(f'[feedback] retained failed attempt: {archived}',flush=True)
        else:
            data=split_data(task,base,output/'data')
            (output/'source.json').write_text(json.dumps(source,indent=2))
        with retriever(task,output) as url:
            cfg=config_for(task,base,data,output/'audit',mode='audit',arm='P0',search_url=url)
            run_one(task,cfg,output/'audit',source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('audit', 'matrix'))
    parser.add_argument('--task', choices=SOURCES, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--skip-completed',action='store_true',help='Audit only: verify and reuse completed tasks')
    parser.add_argument('--retry-failed',action='store_true',help='Audit only: archive a marked failed attempt before retry')
    args = parser.parse_args()
    if args.steps != 20:
        parser.error('This preregistered matrix has exactly twenty updates per arm')
    if args.mode == 'matrix' and (args.task not in {'search', 'scienceworld'} or not args.audit_root):
        parser.error('Matrix requires search/scienceworld and --audit-root')
    if args.mode!='audit' and (args.skip_completed or args.retry_failed):
        parser.error('--skip-completed/--retry-failed apply only to signal audits')
    base, source = source_config(args.task)
    output = args.output_root.resolve()
    if args.dry_run:
        # Compose/validate all paths and arms without GPUs/data/source mutations.
        for arm in (ARMS if args.mode == 'matrix' else ('P0',)):
            cfg = config_for(args.task, base, output/'data', output/arm,
                mode='train' if args.mode == 'matrix' else 'audit', arm=arm,
                calibration=(args.audit_root/'audit/calibration.json') if args.audit_root else None)
            print(json.dumps(dict(task=args.task, arm=arm, source=source,
                train_batch=cfg.data.train_batch_size, group=cfg.env.rollout.n,
                model=cfg.actor_rollout_ref.model.path, mode=cfg.algorithm.es_opd.feedback_pilot.mode)))
        return
    expected = {'scienceworld': 'verl-scienceworld', 'webshop': 'verl-webshop'}.get(args.task, 'verl-agent')
    if os.getenv('CONDA_DEFAULT_ENV') != expected:
        raise RuntimeError(f'Activate {expected}; current={os.getenv("CONDA_DEFAULT_ENV")}')
    from benchmark.search_matrix import check_idle_allocation
    if args.mode=='audit':
        run_audit(args.task,base,source,output,check_idle_allocation,
                  skip_completed=args.skip_completed,retry_failed=args.retry_failed)
        return
    if output.exists():
        raise FileExistsError(f'Use a fresh output; no run was overwritten: {output}')
    audit_root=args.audit_root.resolve()
    data,calibration=verify_matrix_audit(audit_root,args.task,base,source)
    if not (Path(base.actor_rollout_ref.model.path)/'config.json').is_file():
        raise FileNotFoundError(base.actor_rollout_ref.model.path)
    check_idle_allocation()
    output.mkdir(parents=True)
    if args.mode == 'matrix':
        with retriever(args.task, output) as url:
            smoke = output/'smoke_P3'
            cfg = config_for(args.task, base, data, smoke, steps=1, calibration=calibration, search_url=url)
            run_one(args.task, cfg, smoke, source)
            for arm in ARMS:
                verify_matrix_audit(audit_root,args.task,base,source)
                cfg = config_for(args.task, base, data, output/arm, arm=arm, calibration=calibration, search_url=url)
                run_one(args.task, cfg, output/arm, source)
        (output/'matrix_completed.json').write_text(json.dumps(dict(task=args.task, arms=ARMS, steps=20, seed=0,
            calibration=str(calibration), calibration_sha256=sha(calibration))))


if __name__ == '__main__':
    main()
