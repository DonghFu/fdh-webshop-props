"""CPU/stdlib checks for extending existing pilots, independent of CUDA/Ray."""
import copy
import unittest
from pathlib import Path

from es_opd.causal import ARMS, allow_causal_restore, arm_config, continuation_config


class ContinuationTests(unittest.TestCase):
    def fixture(self, arm='A'):
        base = dict(algorithm=dict(es_opd=dict(coef=.001, divergence='fkl', schedule='fixed',
                                             routing='quadrant', teacher_source='skills')),
                    actor_rollout_ref=dict(actor=dict(entropy_coeff=0,
                                                      optim=dict(lr=1e-6),
                                                      ppo_micro_batch_size_per_gpu=4),
                                           rollout=dict(temperature=1., top_k=-1)),
                    trainer=dict(total_training_steps=150, n_gpus_per_node=8, nnodes=1))
        root = Path('/tmp/causal_continuation_fixture')
        cfg = arm_config(base, root / 'old/global_step_50', root / arm, arm,
                         80, root / 'probes.json', 'unchanged-probes')
        state = dict(schedule=dict(step=80), config=copy.deepcopy(cfg['algorithm']['es_opd']))
        return cfg, state, root / arm / 'global_step_80'

    def test_all_arms_change_only_stop_and_restore_settings(self):
        for arm in ARMS:
            cfg, state, path = self.fixture(arm)
            target = continuation_config(cfg, state, path, 150)
            self.assertEqual(target['actor_rollout_ref'], cfg['actor_rollout_ref'])
            self.assertEqual(target['trainer']['total_training_steps'], 150)
            self.assertEqual(target['trainer']['resume_from_path'], str(path.resolve()))
            self.assertFalse(target['trainer']['val_before_train'])
            self.assertEqual(target['algorithm']['es_opd']['causal_pilot']['stop_step'], 150)
            self.assertTrue(allow_causal_restore(state['config'], target['algorithm']['es_opd'],
                                                 'resume_path', str(path)))
            target['algorithm']['es_opd']['causal_pilot']['stop_step'] = 80
            self.assertEqual(target['algorithm'], cfg['algorithm'])

    def test_restore_rejects_other_changes_wrong_arm_or_mode(self):
        cfg, state, path = self.fixture('B')
        es = continuation_config(cfg, state, path, 150)['algorithm']['es_opd']
        for key, value in [('coef', 0.), ('routing', 'uniform'), ('teacher_source', 'other')]:
            changed = copy.deepcopy(es)
            changed[key] = value
            self.assertFalse(allow_causal_restore(state['config'], changed, 'resume_path', str(path)))
        for key, value in [('source', '/different'), ('probes_hash', 'different'), ('start_step', 60)]:
            changed = copy.deepcopy(es)
            changed['causal_pilot'][key] = value
            self.assertFalse(allow_causal_restore(state['config'], changed, 'resume_path', str(path)))
        self.assertFalse(allow_causal_restore(state['config'], es, 'auto', str(path)))
        self.assertFalse(allow_causal_restore(state['config'], es, 'resume_path', str(path.parent.parent / 'A/global_step_80')))

    def test_resume_interrupted_extension_keeps_extended_state(self):
        cfg, state, path = self.fixture('D')
        extended = continuation_config(cfg, state, path, 150)
        later_state = dict(schedule=dict(step=100), config=extended['algorithm']['es_opd'])
        later_path = path.parent / 'global_step_100'
        resumed = continuation_config(extended, later_state, later_path, 150)
        self.assertEqual(resumed['algorithm']['es_opd'], later_state['config'])
        self.assertEqual(resumed['actor_rollout_ref'], cfg['actor_rollout_ref'])

    def test_reject_invalid_horizon_or_state_and_factor_drift(self):
        cfg, state, path = self.fixture()
        for stop in (79, 151):
            with self.assertRaises(ValueError):
                continuation_config(cfg, state, path, stop)
        changed = copy.deepcopy(cfg)
        changed['actor_rollout_ref']['actor']['entropy_coeff'] = .005
        with self.assertRaises(ValueError):
            continuation_config(changed, state, path, 150)
        changed = copy.deepcopy(state)
        changed['config']['routing'] = 'uniform'
        with self.assertRaises(ValueError):
            continuation_config(cfg, changed, path, 150)

    def test_original_step50_fork_whitelist_still_works(self):
        cfg, _, path = self.fixture('C')
        original_es = copy.deepcopy(cfg['algorithm']['es_opd'])
        original_es.pop('causal_pilot')
        original_es['coef'] = .001
        self.assertTrue(allow_causal_restore(original_es, cfg['algorithm']['es_opd'],
                                             'resume_path', cfg['algorithm']['es_opd']['causal_pilot']['source']))


if __name__ == '__main__':
    unittest.main()
