"""Restart only I/O-failed PROPS runs, after verifying a committed full checkpoint."""
import errno
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from storage_retry import retry as retry_read

def retry(op, name):
    for delay in (30, 60, 120, 240, None):
        try:
            return retry_read(op, name)
        except OSError as exc:
            if exc.errno != errno.EIO or delay is None:
                raise
            print(f"Storage unavailable during {name}; waiting {delay}s", flush=True)
            time.sleep(delay)


RUN = Path(os.environ['PROPS_RUN'])
CK = RUN/'checkpoints'
FINAL_STEP = 150
ATTEMPT = Path(os.environ['PROPS_IO_ATTEMPT'])
LOCAL = Path(os.environ['PROPS_IO_LOCAL'])
SLICES = ('model', 'optim', 'extra_state')
EIO = re.compile(r'\[Errno 5\]|\bInput/output error\b|\bInput/output exception\b', re.I)

def atomic_text(path, body):
    tmp = path.with_name(path.name+'.pending')
    tmp.write_text(body)
    os.replace(tmp,path)

def checkpoint():
    folders = sorted((p for p in CK.glob('global_step_*') if p.name.split('_')[-1].isdigit()),key=lambda p:int(p.name.split('_')[-1]),reverse=True)
    committed = []
    for folder in folders:
        step=int(folder.name.split('_')[-1])
        marker=folder/'checkpoint_complete.json'
        if not marker.exists() or json.loads(marker.read_text())['global_step'] != step:
            continue
        committed.append(step)
        parts=[folder/'data.pt',folder/'es_opd_state.json']+[folder/'actor'/f'{k}_world_size_4_rank_{i}.pt' for k in SLICES for i in range(4)]
        if all(p.is_file() and p.stat().st_size for p in parts):
            sampler = ATTEMPT/'sampler_states'/f'{step}.json'
            if not sampler.is_file() or not sampler.stat().st_size:
                raise RuntimeError(f'No task RNG state for complete checkpoint {step}')
            return step
    if committed:
        raise RuntimeError(f'Committed checkpoints have missing shards: {committed}')
    return 0

def archive_for_restart(step, dest):
    dest.mkdir(parents=True,exist_ok=True)
    metrics=CK/'iteration_metrics.jsonl'
    backup=dest/metrics.name
    if metrics.exists() or backup.exists():
        if not backup.exists():
            tmp=backup.with_suffix('.copying')
            shutil.copyfile(metrics,tmp)
            os.replace(tmp,backup)
        lines=[]
        raw=backup.read_text().splitlines()
        for index,line in enumerate(raw):
            try: n=json.loads(line)['step']
            except json.JSONDecodeError:
                if index == len(raw)-1: break
                raise
            if n<=step:lines.append(line)
        atomic_text(metrics, '\n'.join(lines)+'\n' if lines else '')
    for folder in (CK/'props_rollouts',CK/'props/online_skills',CK/'props/gates',CK/'rejected_rollouts',RUN/'rollouts',CK):
        if not folder.is_dir(): continue
        for f in folder.iterdir():
            if folder==CK and not re.fullmatch('global_step_[0-9]+',f.name):continue
            n=f.stem.removeprefix('iteration_').removeprefix('global_step_')
            if n.isdecimal() and int(n)>step:
                target=dest/f.relative_to(RUN)
                target.parent.mkdir(parents=True,exist_ok=True)
                f.rename(target)
    for f in (CK/'sampling_progress.json', CK/'teacher_api_calls.jsonl'):
        if f.exists():f.rename(dest/f.name)
    tracker=CK/'latest_checkpointed_iteration.txt'
    if step:
        atomic_text(tracker,str(step)+'\n')
    elif tracker.exists():
        tracker.rename(dest/tracker.name)

def final_is_complete():
    marker=CK/f'global_step_{FINAL_STEP}/checkpoint_complete.json'
    policy=CK/'checkpoint_retention.json'
    return (marker.is_file() and json.loads(marker.read_text()).get('final') is True and
            json.loads(policy.read_text()).get('final')==FINAL_STEP and
            (CK/'final').resolve()==marker.parent.resolve() and checkpoint()==FINAL_STEP)

def is_storage_failure(log):
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-256*1024))
        text=stream.read().decode(errors='replace')
    # Inspect the terminating traceback, not earlier successful read retries.
    pos=text.rfind('Traceback (most recent call last)')
    tail=text[pos:] if pos>=0 else '\n'.join(text.splitlines()[-30:])
    return bool(EIO.search(tail))

def is_cuda_oom(log):
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 256 * 1024))
        text = stream.read().decode(errors='replace')
    return bool(re.search(
        r'(?:OutOfMemoryError:\s*CUDA out of memory|RuntimeError:\s*CUDA (?:error:\s*)?out of memory)',
        text, re.I,
    ))


def fallback_microbatch_after_oom():
    from omegaconf import OmegaConf

    path = Path(os.environ['PROPS_PREVIOUS_CONFIG'])
    config = OmegaConf.load(path)
    actor = config.actor_rollout_ref.actor
    previous = actor.ppo_micro_batch_size_per_gpu
    smaller = {4: 2, 2: 1}.get(previous)
    if smaller is None:
        return None
    actor.ppo_micro_batch_size_per_gpu = smaller
    atomic_text(path, OmegaConf.to_yaml(config, resolve=True))
    return previous, smaller


def available():
    used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).split()
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    return len(used)==4 and max(map(int,used))<1024 and not processes.strip()

def run():
    with open('/tmp/webshop-online-props-gpu-0-3.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        io_retries = 0
        prior_attempts = (
            int(path.name.removeprefix('try_'))
            for path in ATTEMPT.glob('try_*')
            if path.is_dir() and path.name.removeprefix('try_').isdigit()
        )
        first_attempt = max(prior_attempts, default=0) + 1
        for number in range(first_attempt, first_attempt + 9):
            step=retry(checkpoint,'inspect full checkpoint')
            if step==FINAL_STEP:
                if retry(final_is_complete,'verify final checkpoint'):return 0
                raise RuntimeError('Final checkpoint needs metadata verification')
            for _ in range(60):
                if available(): break
                time.sleep(3)
            else:raise RuntimeError('Four GPUs are not available for this PROPS launch')
            dest=ATTEMPT/f'try_{number:02}'
            retry(lambda:archive_for_restart(step,dest/'superseded'),'archive interrupted run')
            env=dict(os.environ, PROPS_CHECKPOINT_STEP=str(step),PROPS_TRY_DIR=str(dest))
            out=LOCAL/f'try_{number:02}.log'
            shared_log=Path(os.environ['PROPS_LOG'])
            print(f'Launch {number} from checkpoint {step}; local log {out}',flush=True)
            atomic_text(LOCAL/'current_log.txt',str(out)+'\n')
            # A local log survives a shared-storage interruption in native code.
            with out.open('xb') as handle, open(os.devnull,'rb') as empty:
                proc=subprocess.Popen([sys.executable,'-u',str(LOCAL/'train.py')],env=env,stdout=handle,stderr=subprocess.STDOUT,stdin=empty)
                offset=0
                while proc.poll() is None:
                    try: offset=mirror(out,shared_log,offset)
                    except OSError as ex:
                        if ex.errno!=errno.EIO:
                            print(f'Could not mirror live log: {ex.strerror}; local copy retained',flush=True)
                    time.sleep(10)
                code=proc.returncode
            retry(lambda:mirror(out,shared_log,offset),'persist current training log')
            retry(lambda:shutil.copyfile(out,dest/'train.log'),'archive attempt log')
            retry(lambda:atomic_text(dest/'exit.txt',str(code)+'\n'),'record attempt exit')
            if code==0:
                if not retry(final_is_complete,'verify final checkpoint'):
                    raise RuntimeError('Normal process exit without a complete final checkpoint')
                return 0
            if is_cuda_oom(out):
                changed = retry(fallback_microbatch_after_oom, 'persist CUDA OOM microbatch fallback')
                if changed is not None:
                    previous, smaller = changed
                    print(f'CUDA OOM at microbatch {previous}; persisted microbatch {smaller}, '
                          'resuming from latest complete checkpoint', flush=True)
                    continue
                print(f'CUDA OOM with no smaller configured microbatch; inspect {out}', flush=True)
                return code
            if not is_storage_failure(out) or io_retries == 7:
                print(f'Training exited with {code}; inspect {out}',flush=True)
                return code
            delay = min(30 * 2**io_retries, 300)
            io_retries += 1
            print(f'Training stopped on I/O failure; checking latest checkpoint again in {delay}s',flush=True)
            time.sleep(delay)

def mirror(local, shared, offset):
    # Each new process starts a new live log; previous segments are in try_XX/train.log.
    with local.open('rb') as src:
        src.seek(offset)
        chunk=src.read()
    if chunk:
        with shared.open('r+b' if shared.exists() else 'w+b') as dst:
            dst.seek(offset);dst.write(chunk);dst.truncate();dst.flush()
        return offset+len(chunk)
    return offset

if __name__=='__main__':
    import signal
    def stop(signum, frame):
        signal.signal(signum,signal.SIG_IGN)
        os.killpg(os.getpgrp(),signum)
        raise SystemExit(128+signum)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    code=1
    try:
        code=run()
    finally:
        (LOCAL/'supervisor.exit').write_text(str(code)+'\n')
        retry(lambda:atomic_text(Path(os.environ['PROPS_LOG']).with_suffix('.exit'),str(code)+'\n'),'record exit')
    sys.exit(code)
