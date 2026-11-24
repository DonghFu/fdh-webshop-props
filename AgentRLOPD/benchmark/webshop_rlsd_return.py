"""Return bounded WebShop8B RLSD logs and format diagnostics; never reads weights."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path


def collect(root, output):
    roots=[root/'webshop_ref_8b_20261020_093829',*sorted(root.glob('webshop_8b_rlsd_stable_*')),
           *sorted(root.glob('webshop_8b_agentopsd_*'))]
    records=[]
    for cohort in roots:
        for method in ('rlsd','agentopsd'):
            folder=cohort/method
            paths=[folder/n for n in ('train.log','reference.json','exit.json','resolved.yaml','completed.json','failed.json')]
            paths += [folder/'validation_diagnostics/format_diagnostics.jsonl']
            for path in paths:
                if not path.is_file():continue
                before=path.stat(); cap=32*1024*1024
                with path.open('rb') as f:
                    f.seek(max(before.st_size-cap,0));raw=f.read(cap)
                relative=path.relative_to(root)
                target=output/(str(relative)+'.gz');target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(gzip.compress(raw,mtime=0))
                records.append({'source':str(path),'saved':str(target.relative_to(output)),
                    'source_size':before.st_size,'tail_only':before.st_size>cap,
                    'sha256_read':hashlib.sha256(raw).hexdigest(),
                    'changed_while_reading':path.stat().st_mtime_ns!=before.st_mtime_ns})
    if not records:raise RuntimeError('No matching logs found; nothing to return')
    (output/'manifest.json').write_text(json.dumps({'created_at':datetime.now().isoformat(),
        'files':records,'read_weights':False},ensure_ascii=False,indent=2)+'\n')
    print(f'Returned {len(records)} evidence files to {output}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('checkpoints'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();collect(a.root,a.output)
