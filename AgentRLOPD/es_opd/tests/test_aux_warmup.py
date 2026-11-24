"""CPU autograd checks for zero-KD warmup and unchanged default scheduling."""
import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from es_opd.core import EntropySchedule, alpha_beta_divergence
from es_opd.scienceworld_audit import action_kind, record_actions


class AuxWarmupTest(unittest.TestCase):
    def test_fixed_and_entropy_defaults_preserve_previous_coefficients(self):
        for mode, expected in (("fixed", .001), ("entropy", .0005)):
            schedule = EntropySchedule()
            for step in (1, 2, 150):
                metrics = schedule.update(.2, step, {"schedule": mode, "coef": .001})
                self.assertAlmostEqual(metrics["es_opd/coef"], expected)
                self.assertEqual(metrics["es_opd/aux_time_gate"], 1.)

    def test_exact_warmup_ramp_and_checkpoint_roundtrip(self):
        cfg = dict(schedule="fixed", coef=.0003, aux_warmup_steps=20, aux_ramp_steps=10)
        schedule = EntropySchedule()
        for step, fraction in ((1, 0.), (20, 0.), (21, .1), (25, .5), (30, 1.), (150, 1.)):
            metrics = schedule.update(.2, step, cfg)
            self.assertAlmostEqual(metrics["es_opd/coef"], .0003 * fraction)
            restored = EntropySchedule(**schedule.state_dict())
            self.assertEqual(restored.state_dict(), schedule.state_dict())
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            EntropySchedule().update(.2, 1, {"aux_warmup_steps": True})
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            EntropySchedule().update(.2, 1, {"aux_ramp_steps": -.5})

    def test_zero_kd_coefficient_leaves_policy_gradient_exactly_unchanged(self):
        logits = torch.tensor([[.2, .3, .5]], requires_grad=True)
        p = logits.log_softmax(-1)
        q = torch.tensor([[.5, .4, .1]]).log()
        policy = -p[0, 1]
        kd = alpha_beta_divergence(p, q, .5, "fkl").sum()
        pure = torch.autograd.grad(policy, logits, retain_graph=True)[0]
        combined = torch.autograd.grad(policy + 0. * kd, logits)[0]
        torch.testing.assert_close(pure, combined, rtol=0, atol=0)

    def test_actions_are_classified_without_treating_every_wait_as_an_error(self):
        self.assertEqual(action_kind("<action>wait1</action>"), ("wait1", "wait"))
        self.assertEqual(action_kind("<action>use thermometer on water</action>")[1], "other")
        self.assertEqual(action_kind("<action>look around</action>")[1], "inspect")
        self.assertEqual(action_kind("<action>0</action>")[1], "disambiguate")

    def test_action_audit_excludes_padding_deduplicates_episodes_and_does_not_use_rng(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return "<action>wait</action>" if int(ids[0]) == 1 else "<action>look around</action>"
        class Batch:
            batch = dict(responses=torch.tensor([[1, 0], [2, 0], [1, 0], [1, 0]]),
                         input_ids=torch.tensor([[3, 4, 1, 0]] * 4),
                         attention_mask=torch.tensor([[1, 1, 1, 0]] * 4),
                         response_mask=torch.tensor([[1, 0]] * 4))
            non_tensor_batch = dict(traj_uid=["a", "a", "b", "padding"], turn_step=[0, 1, 0, 0],
                scienceworld_score=[0, 10, 0, 0], episode_rewards=[.1, .1, 0, 0],
                episode_lengths=[2, 2, 1, 1], es_episode_success=[False] * 4,
                es_padding=[False, False, False, True])
            def __len__(self): return 4
        with tempfile.TemporaryDirectory() as tmp:
            trainer = SimpleNamespace(tokenizer=Tokenizer(), global_steps=25,
                                      config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=tmp)))
            q = SimpleNamespace(batch={"es_sample_logp": torch.full((4, 2), -.9)})
            p = SimpleNamespace(batch={"es_sample_logp": torch.full((4, 2), -1.2)})
            before = torch.random.get_rng_state().clone()
            metrics = record_actions(trainer, Batch(), "train", q, p, torch.ones(4, 2))
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            record = json.loads((Path(tmp) / "scienceworld_actions.jsonl").read_text())
            self.assertEqual(record["turns"], 3)
            self.assertEqual(record["episodes"], 2)
            self.assertEqual(record["known_progress_turns"], 1)
            self.assertEqual(record["positive_progress_turns"], 1)
            self.assertEqual(record["action_counts"]["wait"], 2)
            self.assertAlmostEqual(metrics["es_audit/train/wait_turn_ratio"], 2 / 3)
            self.assertAlmostEqual(record["teacher_by_action"]["wait"]["gap_mean"], .3, places=6)


if __name__ == "__main__":
    unittest.main()
