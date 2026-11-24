import gzip,json,tempfile,unittest
from pathlib import Path
from omegaconf import OmegaConf
from benchmark.feedback_full import full_config
from benchmark.feedback_pilot_matrix import source_config,config_for
from benchmark.feedback_pilot_return import collect
from analysis.export_training_refresh import identity

class FullFeedbackTests(unittest.TestCase):
    def test_group_sampling_does_not_pin_identical_request_rng(self):
        for task in ('search', 'scienceworld', 'alfworld', 'webshop'):
            with self.subTest(task=task):
                base,_=source_config(task)
                audit=task in ('alfworld','webshop')
                cfg=config_for(task,base,Path('/data'),Path('/out'),mode='audit' if audit else 'train',
                               calibration=Path('/audit/calibration.json'))
                self.assertNotIn('seed',cfg.actor_rollout_ref.rollout)
                self.assertEqual(cfg.env.seed,0)
                self.assertEqual(cfg.data.seed,0)
                self.assertTrue(cfg.actor_rollout_ref.rollout.do_sample)
                self.assertEqual(cfg.env.rollout.n,1 if audit else 8)
        base,_=source_config('search')
        full=full_config(base,Path('/out'),Path('/audit/calibration.json'),Path('/data'))
        self.assertNotIn('seed',full.actor_rollout_ref.rollout)

    def test_full_keeps_p3_objective_and_restores_official_data(self):
        base,_=source_config('search');root=Path('/data/processed');cal=Path('/audit/calibration.json')
        pilot=config_for('search',base,root,Path('/out'),calibration=cal)
        full=full_config(base,Path('/out'),cal,root)
        self.assertEqual(full.data.train_files,'/data/processed/train.parquet')
        self.assertEqual(full.data.val_files,'/data/processed/test.parquet')
        self.assertEqual(full.data.val_batch_size,512)
        self.assertEqual(full.trainer.total_training_steps,150)
        self.assertEqual(full.trainer.test_freq,150)
        self.assertEqual(full.trainer.save_freq,10)
        self.assertEqual(full.trainer.resume_mode,'disable')
        self.assertEqual(full.actor_rollout_ref.rollout.val_kwargs,base.actor_rollout_ref.rollout.val_kwargs)
        actual=OmegaConf.to_container(full.algorithm.es_opd,resolve=True)
        actual['feedback_pilot'].pop('scope')
        self.assertEqual(actual,OmegaConf.to_container(pilot.algorithm.es_opd,resolve=True))
        self.assertEqual(full.actor_rollout_ref.actor.optim.lr_warmup_steps_ratio,.1)

    def test_full_protocol_is_distinct_from_short_matrix(self):
        meta={'launch.json':dict(task='search',model='Qwen3-4B',feedback=dict(mode='train',arm='P3',scope='official_full'))}
        self.assertEqual(identity(Path('/out/P3'),meta,{},True)[3],'feedback_official_full_v1')
        meta['launch.json']['feedback'].pop('scope')
        self.assertEqual(identity(Path('/out/P3'),meta,{},True)[3],'feedback_train_dev_pilot_v1')

    def test_full_return_has_protocol_and_logs_but_no_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();run=root/'checkpoints/feedback_full_search_4b_150_stamp/P3';run.mkdir(parents=True)
            (run/'train.log').write_text('full run')
            (run.parent/'full_protocol.json').write_text('{"steps":150}')
            weights=run/'global_step_150/actor';weights.mkdir(parents=True);(weights/'model.pt').write_bytes(b'not evidence')
            result=collect(root,root/'returned')
            names=[r['source'] for r in result['files']]
            self.assertIn(str(run/'train.log'),names)
            self.assertIn(str(run.parent/'full_protocol.json'),names)
            self.assertFalse(any(n.endswith('.pt') for n in names))

if __name__=='__main__':unittest.main()
