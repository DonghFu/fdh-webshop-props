"""Fresh Search-QA 4B HDF/P3 training on original full train/test files."""
import argparse
import json
import os
from pathlib import Path
from omegaconf import OmegaConf, open_dict
from benchmark.feedback_pilot_matrix import (ROOT, source_config, config_for,
    verify_matrix_audit, retriever, run_one, sha)


def full_config(base, output, calibration, processed, steps=150, search_url=None):
    cfg=config_for('search',base,processed,output,arm='P3',steps=steps,
                   calibration=calibration,search_url=search_url)
    with open_dict(cfg):
        cfg.algorithm.es_opd.feedback_pilot.scope='official_full'
        cfg.data.train_files=str(processed/'train.parquet')
        cfg.data.val_files=str(processed/'test.parquet')
        cfg.data.val_batch_size=512
        cfg.actor_rollout_ref.rollout.val_kwargs=OmegaConf.to_container(base.actor_rollout_ref.rollout.val_kwargs,resolve=True)
        cfg.trainer.project_name='esopd_feedback_full_search_v1'
        cfg.trainer.save_freq=10
        cfg.trainer.max_actor_ckpt_to_keep=2
    from es_opd.validation import validate_config
    validate_config(cfg)
    return cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--audit-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.steps<20 or a.steps%10:p.error('Use >=20 updates divisible by 10')
    base,source=source_config('search')
    processed=Path(os.getenv('SEARCH_PROCESSED','/gemini/space/sqs1/datasets/searchR1_processed_direct')).resolve()
    output=a.output_root.resolve()
    if a.dry_run:
        cfg=full_config(base,output/'P3',a.audit_root/'audit/calibration.json',processed,a.steps)
        print(OmegaConf.to_yaml(cfg,resolve=True));return
    if os.getenv('CONDA_DEFAULT_ENV')!='verl-agent':raise RuntimeError('Activate verl-agent')
    if output.exists():raise FileExistsError(f'Use a new output directory: {output}')
    data,calibration=verify_matrix_audit(a.audit_root,'search',base,source)
    from benchmark.search_matrix import check_idle_allocation,dataset_profile
    profile=dataset_profile(processed)
    if profile['train']['rows']<128 or profile['test']['rows']!=51713 or set(profile['test']['data_sources'])!={
        'nq','triviaqa','popqa','hotpotqa','2wikimultihopqa','musique','bamboogle'}:
        raise ValueError('Expected the original full Search-QA data and seven-source 51713-row test')
    if not (Path(base.actor_rollout_ref.model.path)/'config.json').is_file():raise FileNotFoundError(base.actor_rollout_ref.model.path)
    check_idle_allocation()
    output.mkdir(parents=True)
    profile['protocol']='feedback_official_full_v1'
    (output/'dataset_profile.json').write_text(json.dumps(profile,indent=2))
    (output/'full_protocol.json').write_text(json.dumps(dict(task='search',model='Qwen3-4B',arm='P3',steps=a.steps,
        initialization='fresh base for smoke and full separately',calibration=str(calibration),
        calibration_sha256=sha(calibration),train_sha256=sha(processed/'train.parquet'),
        test_sha256=sha(processed/'test.parquet'),validation='original source sampling; initial and endpoint only',
        selection='no test-based checkpoint or recipe selection',source=source),indent=2))
    with retriever('search',output) as url:
        smoke=config_for('search',base,data,output/'smoke_P3',arm='P3',steps=1,calibration=calibration,search_url=url)
        run_one('search',smoke,output/'smoke_P3',source)
        verify_matrix_audit(a.audit_root,'search',base,source)
        cfg=full_config(base,output/'P3',calibration,processed,a.steps,url)
        run_one('search',cfg,output/'P3',source)
    (output/'full_completed.json').write_text(json.dumps(dict(task='search',arm='P3',steps=a.steps,protocol='feedback_official_full_v1')))


if __name__=='__main__':main()
