"""Execute the trainer's actual warmdown guards without importing GPU/Ray."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


SOURCE = Path(__file__).resolve().parents[1] / "verl/trainer/ppo/step_opsd_ray_trainer.py"
CLASS = next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.ClassDef))
FIT = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == "fit")


def execute(node, scope):
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), scope)


class WarmdownTest(unittest.TestCase):
    def test_expired_shaping_never_decodes_actions_or_forwards_teacher(self):
        method = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == "_get_step_lambda")
        scope = {}
        execute(method, scope)
        state = SimpleNamespace(step_lambda_init=.2, step_warmdown_steps=50)
        lam = lambda step: scope["_get_step_lambda"](state, step)
        self.assertGreater(lam(50), 0)
        self.assertEqual(lam(51), 0)
        self.assertEqual(lam(120), 0)
        teacher_guard = next(n for n in ast.walk(FIT) if isinstance(n, ast.If)
            and any(isinstance(c, ast.Attribute) and c.attr == "_compute_teacher_log_probs" for c in ast.walk(n))
            and ast.unparse(n.test) == "current_lambda > 0")
        select = next(n for n in ast.walk(FIT) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "selected" for t in n.targets))
        for step in (1, 50, 51, 110, 120):
            calls = []
            def teacher(batch):
                calls.append("teacher")
                return torch.ones((1, 3))
            def mask(*args):
                calls.append("mask")
                # Reproduce the observed alignment exception if erroneously
                # invoked during the zero-lambda step 120.
                if step >= 51:
                    raise ValueError("StepOPSD cannot align response token offsets")
                return torch.tensor([[False, True, False]])
            batch = SimpleNamespace(batch={})
            env = dict(current_lambda=lam(step), batch=batch, timing_raw={}, torch=torch,
                response_mask=torch.ones((1, 3)), action_token_mask=mask,
                _timer=lambda *a: nullcontext(), self=SimpleNamespace(
                    _compute_teacher_log_probs=teacher, tokenizer=None,
                    config=SimpleNamespace(env=SimpleNamespace(env_name="scienceworld"))))
            execute(teacher_guard, env)
            execute(select, env)
            self.assertEqual(calls, ["teacher", "mask"] if step <= 50 else [])
            self.assertEqual(bool(env["selected"].any()), step <= 50)
            self.assertEqual("teacher_log_probs" in batch.batch, step <= 50)

    def test_resume_and_refresh_do_not_load_teacher_after_expiry(self):
        guards = [n.test for n in ast.walk(FIT) if isinstance(n, ast.If)
                  and "self._get_step_lambda(self.global_steps + 1)" in ast.unparse(n.test)]
        self.assertEqual(len(guards), 2)  # Initial restore and checkpoint refresh.
        for guard in guards:
            for step, active in ((40, True), (50, False), (110, False)):
                state = SimpleNamespace(global_steps=step, stale_refresh_steps=10,
                    _get_step_lambda=lambda n: .2 * max(0., 1. - (n - 1) / 50))
                result = eval(compile(ast.Expression(guard), str(SOURCE), "eval"),
                    dict(self=state, is_last_step=False))
                self.assertEqual(result, active)


if __name__ == "__main__":
    unittest.main()
