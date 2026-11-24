"""No-GPU config composition and actual-task train/development separation."""
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
import hashlib
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from benchmark.feedback_pilot_matrix import (ARMS, ROOT, source_config, config_for, split_data, task_identity,
    completed_audit_action, run_audit, audit_lock, verify_matrix_audit, main)
from es_opd.validation import validate_config


class PilotMatrixTests(unittest.TestCase):
    def saved_audit(self, root, task='alfworld'):
        root=root.resolve()
        output=root/'existing'
        output.mkdir()
        data=output/'data';data.mkdir()
        content=b'frozen split'
        (data/'audit.parquet').write_bytes(content)
        (data/'manifest.json').write_text(json.dumps(dict(files=dict(audit=dict(path=str(data/'audit.parquet'),
            sha256=hashlib.sha256(content).hexdigest())))))
        base,source=source_config(task)
        model=root/'model';model.mkdir();(model/'config.json').write_text('{}')
        base.actor_rollout_ref.model.path=str(model)
        (output/'source.json').write_text(json.dumps(source))
        run=output/'audit';run.mkdir()
        OmegaConf.save(config_for(task,base,data,run,mode='audit',arm='P0'),run/'resolved.yaml')
        names=('es_opd/feedback_runtime.py','es_opd/feedback_space.py','verl/workers/actor/dp_actor.py',
               'agent_system/multi_turn_rollout/rollout_loop.py','verl/trainer/ppo/step_opsd_spans.py')
        details=dict(code={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names},
                     model_files={'config.json':hashlib.sha256(b'{}').hexdigest()},skills={},packages={})
        signature=hashlib.sha256(json.dumps(details,sort_keys=True,default=str).encode()).hexdigest()
        (run/'feedback_signature.json').write_text(json.dumps(details))
        (run/'calibration.json').write_text(json.dumps(dict(signature=signature)))
        (run/'audit_completed.json').write_text(json.dumps(dict(signature=signature)))
        (run/'completed.json').write_text(json.dumps(dict(task=task,feedback=dict(mode='audit'))))
        return output,base,source

    def matrix_audit(self, root):
        output,base,source=self.saved_audit(root,task='search')
        data=output/'data'
        manifest=json.loads((data/'manifest.json').read_text())
        for split in ('train','dev'):
            path=data/(split+'.parquet');path.write_bytes(('frozen '+split).encode())
            manifest['files'][split]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (data/'manifest.json').write_text(json.dumps(manifest))
        return output,base,source

    def make_scoring_code_stale(self, output):
        run=output/'audit'
        details=json.loads((run/'feedback_signature.json').read_text())
        details['code']['es_opd/feedback_runtime.py']='old scoring code'
        (run/'feedback_signature.json').write_text(json.dumps(details))
        signature=hashlib.sha256(json.dumps(details,sort_keys=True,default=str).encode()).hexdigest()
        for name in ('calibration.json','audit_completed.json'):
            (run/name).write_text(json.dumps(dict(signature=signature)))

    def test_matrix_preflight_accepts_matching_audit_and_rejects_changed_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.matrix_audit(Path(tmp))
            data,calibration=verify_matrix_audit(output,'search',base,source)
            self.assertEqual(data,output/'data')
            self.assertEqual(calibration,output/'audit/calibration.json')
            (data/'dev.parquet').write_bytes(b'changed holdout')
            with self.assertRaisesRegex(ValueError,'split changed'):
                verify_matrix_audit(output,'search',base,source)

    def test_stale_matrix_fails_before_gpu_retriever_or_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audit,base,source=self.matrix_audit(root)
            self.make_scoring_code_stale(audit)
            output=root/'matrix'
            argv=['feedback_pilot','matrix','--task','search','--audit-root',str(audit),'--output-root',str(output)]
            with patch.object(sys,'argv',argv),patch.dict(os.environ,{'CONDA_DEFAULT_ENV':'verl-agent'}), \
                    patch('benchmark.feedback_pilot_matrix.source_config',return_value=(base,source)), \
                    patch('benchmark.search_matrix.check_idle_allocation') as gpu, \
                    patch('benchmark.feedback_pilot_matrix.retriever') as retrieval, \
                    patch('benchmark.feedback_pilot_matrix.run_one') as train:
                with self.assertRaisesRegex(ValueError,'feedback_runtime.py.*run_feedback_pilot_recover.sh search'):
                    main()
                gpu.assert_not_called();retrieval.assert_not_called();train.assert_not_called()
            self.assertFalse(output.exists())

    def test_matrix_rechecks_shared_scoring_code_before_every_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audit,base,source=self.matrix_audit(root)
            output=root/'matrix';calls=[]
            def run(task,cfg,path,recipe):
                calls.append(path.name)
                if path.name=='P0':
                    self.make_scoring_code_stale(audit)
            argv=['feedback_pilot','matrix','--task','search','--audit-root',str(audit),'--output-root',str(output)]
            with patch.object(sys,'argv',argv),patch.dict(os.environ,{'CONDA_DEFAULT_ENV':'verl-agent'}), \
                    patch('benchmark.feedback_pilot_matrix.source_config',return_value=(base,source)), \
                    patch('benchmark.search_matrix.check_idle_allocation'), \
                    patch('benchmark.feedback_pilot_matrix.retriever',return_value=nullcontext('http://127.0.0.1:1')), \
                    patch('benchmark.feedback_pilot_matrix.run_one',side_effect=run):
                with self.assertRaisesRegex(ValueError,'scoring code changed'):
                    main()
            self.assertEqual(calls,['smoke_P3','P0'])
            self.assertFalse((output/'matrix_completed.json').exists())

    def test_completed_audit_is_verified_and_skipped_without_gpu_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.saved_audit(Path(tmp))
            check=Mock(side_effect=AssertionError('GPU probe should not run for a verified skip'))
            run_audit('alfworld',base,source,output,check,skip_completed=True)
            check.assert_not_called()
            self.assertTrue((output/'audit/completed.json').exists())

    def test_skip_refuses_changed_scoring_code_or_modified_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.saved_audit(Path(tmp))
            signature_path=output/'audit/feedback_signature.json'
            details=json.loads(signature_path.read_text())
            details['code']['es_opd/feedback_runtime.py']='different'
            digest=hashlib.sha256(json.dumps(details,sort_keys=True,default=str).encode()).hexdigest()
            signature_path.write_text(json.dumps(details))
            for name in ('calibration.json','audit_completed.json'):
                (output/'audit'/name).write_text(json.dumps(dict(signature=digest)))
            with self.assertRaisesRegex(ValueError,'scoring code changed'):
                completed_audit_action(output,'alfworld',base,source,skip_completed=True)
            (output/'data/audit.parquet').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'split changed'):
                completed_audit_action(output,'alfworld',base,source,skip_completed=True)

    def failed_audit(self, root):
        output,base,source=self.saved_audit(root)
        for name in ('calibration.json','audit_completed.json','completed.json'):
            (output/'audit'/name).unlink()
        (output/'audit/failed.json').write_text(json.dumps(dict(task='alfworld',feedback=dict(mode='audit'))))
        (output/'audit/train.log').write_text('ORIGINAL TRACEBACK')
        return output,base,source

    def test_retry_archives_old_failure_and_preserves_frozen_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.failed_audit(Path(tmp))
            original=(output/'data/audit.parquet').read_bytes()
            def execute(task,cfg,path,recipe):
                path.mkdir()
                (path/'train.log').write_text('NEW ATTEMPT')
            with patch('benchmark.feedback_pilot_matrix.retriever',return_value=nullcontext(None)), \
                    patch('benchmark.feedback_pilot_matrix.run_one',side_effect=execute) as runner:
                check=Mock()
                run_audit('alfworld',base,source,output,check,retry_failed=True)
                runner.assert_called_once();check.assert_called_once()
            archived=list((output/'failed_attempts').glob('*/train.log'))
            self.assertEqual(len(archived),1)
            self.assertEqual(archived[0].read_text(),'ORIGINAL TRACEBACK')
            self.assertEqual((output/'audit/train.log').read_text(),'NEW ATTEMPT')
            self.assertEqual((output/'data/audit.parquet').read_bytes(),original)

    def test_busy_gpu_prevents_retry_before_archiving(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.failed_audit(Path(tmp))
            with self.assertRaisesRegex(RuntimeError,'busy'):
                run_audit('alfworld',base,source,output,Mock(side_effect=RuntimeError('busy')),retry_failed=True)
            self.assertEqual((output/'audit/train.log').read_text(),'ORIGINAL TRACEBACK')
            self.assertFalse((output/'failed_attempts').exists())

    def test_unmarked_or_unapproved_retry_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,base,source=self.failed_audit(Path(tmp))
            with self.assertRaises(FileExistsError):completed_audit_action(output,'alfworld',base,source)
            (output/'audit/failed.json').unlink()
            with self.assertRaisesRegex(FileExistsError,'may be active'):
                completed_audit_action(output,'alfworld',base,source,skip_completed=True,retry_failed=True)

    def test_audit_lock_rejects_concurrent_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            with audit_lock(Path(tmp)):
                with self.assertRaisesRegex(RuntimeError,'Another audit launcher'):
                    with audit_lock(Path(tmp)):pass

    def test_four_audits_are_train_environment_only_and_have_no_updates(self):
        for task in ('alfworld','scienceworld','search','webshop'):
            cfg, source = source_config(task)
            audit = config_for(task,cfg,Path('/tmp/data'),Path('/tmp/out'),mode='audit')
            self.assertTrue(audit.trainer.val_only)
            self.assertEqual(audit.env.rollout.n,1)
            self.assertEqual(audit.data.train_batch_size,16)
            self.assertEqual(audit.data.val_files,'/tmp/data/audit.parquet')
            self.assertEqual(audit.actor_rollout_ref.model.path.split('/')[-1],'Qwen3-4B')
            self.assertEqual(len(source['sha256']),64)

    def test_ten_arms_share_every_configuration_except_arm_and_output_identity(self):
        for task, batch in [('search',128),('scienceworld',16)]:
            base,_=source_config(task)
            comparable=[]
            for arm in ARMS:
                cfg=config_for(task,base,Path('/tmp/data'),Path('/tmp')/arm,arm=arm,
                    calibration=Path('/tmp/calibration.json'))
                self.assertEqual(cfg.data.train_batch_size,batch)
                self.assertEqual(cfg.env.rollout.n,8)
                self.assertEqual(cfg.trainer.total_training_steps,20)
                self.assertEqual(cfg.algorithm.es_opd.aux_warmup_steps,0)
                self.assertEqual(cfg.trainer.resume_mode,'disable')
                self.assertEqual(cfg.data.val_files,'/tmp/data/dev.parquet')
                self.assertFalse(cfg.actor_rollout_ref.rollout.val_kwargs.do_sample)
                d=OmegaConf.to_container(cfg,resolve=True)
                d['algorithm']['es_opd']['feedback_pilot'].pop('arm')
                d['trainer'].pop('default_local_dir')
                d['trainer'].pop('experiment_name')
                comparable.append(d)
            self.assertTrue(all(d==comparable[0] for d in comparable))

    def test_resolved_hydra_file_is_loadable_by_actual_entrypoint_contract(self):
        from hydra import compose,initialize_config_dir
        base,_=source_config('search')
        with tempfile.TemporaryDirectory() as tmp:
            cfg=config_for('search',base,Path(tmp)/'data',Path(tmp)/'out',calibration=Path(tmp)/'cal.json')
            OmegaConf.save(cfg,Path(tmp)/'resolved.yaml',resolve=True)
            with initialize_config_dir(config_dir=tmp,version_base=None):
                loaded=compose(config_name='resolved')
            validate_config(loaded)
            self.assertEqual(loaded,cfg)

    def test_split_excludes_all_duplicate_question_rows_even_across_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[dict(env_kwargs=dict(question=f'q{i}',ground_truth='answer'),data_source=f's{i%3}') for i in range(220)]
            rows+= [dict(env_kwargs=dict(question=f'q{i}',ground_truth='answer'),data_source='another') for i in range(220)]
            path=root/'original.parquet'
            pq.write_table(pa.Table.from_pylist(rows),path)
            cfg=OmegaConf.create(dict(data=dict(train_files=str(path),train_batch_size=128)))
            split_data('search',cfg,root/'split')
            ids=lambda name: {task_identity('search',r) for r in pq.read_table(root/'split'/f'{name}.parquet').to_pylist()}
            a,d,t=ids('audit'),ids('dev'),ids('train')
            self.assertEqual((len(a),len(d)),(16,32))
            self.assertFalse(a&d or a&t or d&t)
            self.assertEqual(len(t),220-48)
            manifest=json.loads((root/'split/manifest.json').read_text())
            self.assertTrue(manifest['disjoint_by_actual_task'])

    def test_scienceworld_split_uses_item_ids_not_displayed_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'original.parquet'
            rows=[dict(env_kwargs=dict(item_id=i),data_source=f'category{i%5}',prompt='same template') for i in range(100)]
            pq.write_table(pa.Table.from_pylist(rows),path)
            cfg=OmegaConf.create(dict(data=dict(train_files=str(path),train_batch_size=16)))
            split_data('scienceworld',cfg,root/'split')
            self.assertEqual(len(pq.read_table(root/'split/train.parquet')),52)

    def test_webshop_templates_never_claim_task_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=OmegaConf.create(dict(data=dict(train_files='/missing/old/run',train_batch_size=16)))
            root=split_data('webshop',cfg,Path(tmp)/'split')
            manifest=json.loads((root/'manifest.json').read_text())
            self.assertFalse(manifest['disjoint_by_actual_task'])
            self.assertEqual(len(pq.read_table(root/'audit.parquet')),16)

    def test_forbidden_combinations_fail_early(self):
        base,_=source_config('search')
        cfg=config_for('search',base,Path('/tmp/data'),Path('/tmp/out'),calibration=Path('/tmp/cal'))
        cfg.algorithm.es_opd.aux_warmup_steps=20
        with self.assertRaises(ValueError): validate_config(cfg)
        cfg.algorithm.es_opd.aux_warmup_steps=0
        cfg.trainer.resume_mode='auto'
        with self.assertRaises(ValueError): validate_config(cfg)


if __name__=='__main__':
    unittest.main()
