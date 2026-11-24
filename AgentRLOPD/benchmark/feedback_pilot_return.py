"""Return feedback audit/pilot evidence, never weights or simulator assets."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {'source.json', 'manifest.json', 'launch.json', 'resolved.yaml', 'train.log',
         'initial_validation.json', 'iteration_metrics.jsonl', 'feedback_metrics.jsonl',
         'feedback_turns.jsonl.gz', 'feedback_features.jsonl.gz', 'feedback_signature.json', 'calibration.json', 'audit_summary.json', 'audit_completed.json',
         'feedback_alignment_errors.jsonl',
         'matrix_completed.json', 'completed.json', 'failed.json', 'retriever.log',
         'latest_checkpointed_iteration.txt', 'full_protocol.json', 'full_completed.json', 'dataset_profile.json',
         'belief_route_features.jsonl.gz', 'belief_route_metrics.jsonl', 'eval_panel.json', 'workflow_completed.json'}


def evidence_files(root):
    """Bounded walk includes archived attempts, but never follows asset links."""
    for current,dirs,files in os.walk(root,followlinks=False):
        folder=Path(current)
        depth=len(folder.relative_to(root).parts)
        dirs[:]=[name for name in dirs if depth<3 and name not in {'official','source','actor','critic','.git'}
                 and not name.startswith(('global_step_','.')) and not (folder/name).is_symlink()]
        for name in sorted(files):
            path=folder/name
            if name in FILES and not path.is_symlink():yield path


def collect(root,output):
    root=Path(root).resolve()
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    roots=sorted(set(root.glob('checkpoints/feedback_signal_audit_4b_*')) |
                 set(root.glob('checkpoints/feedback_pilot_*_4b_20_*')) |
                 set(root.glob('checkpoints/feedback_full_search_4b_*')) |
                 set(root.glob('checkpoints/esopd_belief_alfworld_1p7b_*')) |
                 set(root.glob('checkpoints/esopd_belief_alfworld_4b_*')) |
                 set(root.glob('checkpoints/esopd_belief_alfworld_8b_*')))
    roots=[p for p in roots if p.is_dir() and not p.is_symlink()]
    launches=sorted([p for pattern in ('feedback_audit_*_launch.txt','feedback_pilot_*_launch.txt','esopd_belief_alfworld_*_launch.txt')
                     for p in (root/'analysis').glob(pattern) if p.is_file() and not p.is_symlink()],
                    key=lambda p:p.stat().st_mtime_ns,reverse=True)[:32]
    if not roots and not launches:raise FileNotFoundError('No feedback output or launcher logs found')
    output.mkdir(parents=True)
    rows=[]
    candidates=[(path,output/batch.name/path.relative_to(batch)) for batch in roots for path in evidence_files(batch)]
    candidates += [(path,output/'launcher_logs'/path.name) for path in launches]
    for path,dest in candidates:
        dest.parent.mkdir(parents=True,exist_ok=True)
        before=path.stat()
        size=before.st_size
        limit=32*1024*1024
        if path.suffix=='.gz':
            if size>128*1024*1024:
                rows.append(dict(path=str(path),skipped='compressed file exceeds evidence limit',size=size))
                continue
            content=path.read_bytes()
            dest.write_bytes(content)
        else:
            with path.open('rb') as f:
                if size>limit:
                    f.seek(size-limit)
                    f.readline()
                content=f.read()
            dest=dest.with_suffix(dest.suffix+'.gz')
            dest.write_bytes(gzip.compress(content,mtime=0))
        after=path.stat()
        rows.append(dict(source=str(path),saved=str(dest.relative_to(output)),original_size=size,
            tail_only=size>limit and path.suffix!='.gz',saved_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            changed_while_reading=(before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns)))
    manifest=dict(time=datetime.now().isoformat(),roots=list(map(str,roots)),files=rows,
                  read_model_weights=False,modified_training=False)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'[feedback-return] {len(rows)} evidence files -> {output}',flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    collect(ROOT,args.output)


if __name__ == '__main__':
    main()
