"""Replay the returned H100 audit failure without Ray, CUDA or a simulator."""
import ast
import contextlib
import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch

from agent_system.evaluation.scienceworld import (
    scienceworld_episode_metrics, scienceworld_feedback_panel,
    scienceworld_metrics, print_scienceworld_metrics,
)
from agent_system.scienceworld_protocol import EVAL_CATEGORIES, TRAIN_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'analysis/feedback_pilot_return_20261027_103910_4028300/feedback_signal_audit_4b_s0_v1/scienceworld/audit/feedback_turns.jsonl.gz'


def returned_rows():
    with gzip.open(EVIDENCE, 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def columns(rows):
    return ([row['episode'] for row in rows],
            [row['transition']['task_score'] for row in rows],
            [row['source'] for row in rows])


class FeedbackScienceWorldEvaluationTest(unittest.TestCase):
    def test_official_contract_stays_strict_and_unchanged(self):
        scores = [-100, 0, 50, 100, 80]
        sources = ['scienceworld/' + key for key in EVAL_CATEGORIES]
        original = scienceworld_metrics(scores, sources)
        self.assertEqual(original, scienceworld_metrics(scores, sources, panel='official'))
        self.assertNotIn('val/scienceworld/training_panel', original)
        self.assertEqual(original['val/scienceworld/overall/score'], 26)
        for extra in set(TRAIN_CATEGORIES) - set(EVAL_CATEGORIES):
            with self.assertRaisesRegex(ValueError, 'Unexpected ScienceWorld'):
                scienceworld_metrics([0], [extra])
        with self.assertRaisesRegex(ValueError, 'Unexpected ScienceWorld'):
            scienceworld_metrics([0], ['misspelled'], panel='training')
        with self.assertRaisesRegex(ValueError, 'Unknown ScienceWorld'):
            scienceworld_metrics([0], ['measure'], panel='typo')

    def test_explicit_opt_in_for_audit_and_pilot_only(self):
        config = OmegaConf.create({'algorithm': {}})
        self.assertEqual(scienceworld_feedback_panel(config), 'official')
        for mode in ('audit', 'train'):
            config.algorithm.es_opd = {'feedback_pilot': {'version': 1, 'mode': mode}}
            self.assertEqual(scienceworld_feedback_panel(config), 'training')
        for version, mode in ((2, 'audit'), (1, 'typo')):
            config.algorithm.es_opd = {'feedback_pilot': {'version': version, 'mode': mode}}
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                scienceworld_feedback_panel(config)

    def assert_native_replay(self, result):
        self.assertEqual(result['val/scienceworld/overall/count'], 16)
        self.assertEqual(result['val/scienceworld/overall/score'], -30.1875)
        self.assertEqual(result['val/success_rate'], 0)
        self.assertEqual(result['val/scienceworld/overall/positive_score_rate'], 3 / 16)
        self.assertEqual(result['val/scienceworld/training_panel'], 1)
        for category in TRAIN_CATEGORIES:
            self.assertEqual(result[f'val/scienceworld/{category}/count'], 2)

    def test_real_196_turns_reproduce_old_error_and_preserve_native_scores(self):
        rows = returned_rows()
        self.assertEqual(len(rows), 196)
        with self.assertRaisesRegex(ValueError, 'Unexpected ScienceWorld evaluation categories'):
            scienceworld_episode_metrics(*columns(rows))
        result = scienceworld_episode_metrics(*columns(rows), panel='training')
        self.assert_native_replay(result)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            print_scienceworld_metrics(result, panel='training')
        for name in ('Training-side', 'power=', 'life_stages=', 'state_change='):
            self.assertIn(name, stream.getvalue())

    def test_actual_trainer_validation_path_on_returned_turns(self):
        # Compile the actual method body: no reimplementation of its routing.
        tree = ast.parse((ROOT / 'verl/trainer/ppo/ray_trainer.py').read_text())
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == '_validate')
        method.decorator_list = []
        rows = returned_rows()
        uids, scores, sources = columns(rows)

        class InputBatch:
            batch = {'input_ids': torch.ones(16, 1, dtype=torch.long)}
            non_tensor_batch = {}
            def repeat(self, **kwargs):
                return self
            def pop(self, **kwargs):
                return self

        output = SimpleNamespace(
            batch={'responses': torch.ones(len(rows), 1, dtype=torch.long)},
            non_tensor_batch={'traj_uid': np.array(uids), 'data_source': np.array(sources),
                              'scienceworld_score': np.array(scores),
                              'tool_callings': np.zeros(len(rows))})
        namespace = {'np': np, 'torch': torch,
                     'DataProto': SimpleNamespace(from_single_dict=lambda _: InputBatch())}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<actual _validate>', 'exec'), namespace)
        config = OmegaConf.create({
            'env': {'env_name': 'scienceworld'}, 'algorithm': {},
            'trainer': {'report_episode_metrics': False, 'log_progress': False},
            'reward_model': {'enable': False},
            'actor_rollout_ref': {'rollout': {'val_kwargs': {'n': 1, 'do_sample': False}}},
        })
        owner = SimpleNamespace(
            config=config, val_dataloader=[{}], actor_rollout_wg=None, val_envs=None,
            tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: '', eos_token_id=1, pad_token_id=0),
            traj_collector=SimpleNamespace(multi_turn_loop=lambda **kwargs: output),
            val_reward_fn=lambda *args, **kwargs: {'reward_tensor': torch.zeros(len(rows), 1)},
            _maybe_log_val_generations=lambda **kwargs: None,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Unexpected ScienceWorld'):
                namespace['_validate'](owner)
            for mode in ('audit', 'train'):
                config.algorithm.es_opd = {'feedback_pilot': {'version': 1, 'mode': mode}}
                self.assert_native_replay(namespace['_validate'](owner))


if __name__ == '__main__':
    unittest.main()
