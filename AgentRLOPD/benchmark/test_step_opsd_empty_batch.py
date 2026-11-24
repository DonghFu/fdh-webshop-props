"""Actual StepOPSD advantage math, isolated from optional GPU/Ray imports."""

import ast
from collections import defaultdict
from pathlib import Path
import unittest

import torch


source = Path(__file__).resolve().parents[1] / "verl/trainer/ppo/step_opsd_utils.py"
tree = ast.parse(source.read_text())
function = next(
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "compute_step_advantage"
)
namespace = dict(torch=torch, defaultdict=defaultdict)
exec(
    compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
    namespace,
)
compute = namespace["compute_step_advantage"]


class StepOPSDNoCodeTest(unittest.TestCase):
    def test_zero_lambda_needs_no_teacher_and_ignores_nonfinite_teacher(self):
        advantage = torch.tensor([[1., -2., 3.]], requires_grad=True)
        response = torch.tensor([[1, 1, 0]])
        for teacher in (None, torch.full_like(advantage, float("nan"))):
            result = compute(advantage, None, teacher, response, None, ["a"], mix_lambda=0)
            self.assertTrue(torch.equal(result, advantage * response))
            self.assertFalse(result.requires_grad)

    def test_empty_and_malformed_action_batch_retains_grpo_and_padding(self):
        advantage = torch.tensor([[1.0, -1.0, 2.0], [-2.0, 0.0, 3.0]])
        response = torch.tensor([[1, 1, 0], [1, 1, 1]])
        result = compute(
            advantage,
            torch.zeros_like(advantage),
            torch.full_like(advantage, 10),
            response,
            torch.zeros_like(response),
            ["a", "b"],
        )
        self.assertTrue(torch.equal(result, advantage * response))
        self.assertTrue(torch.isfinite(result).all())

    def test_mixed_valid_invalid_rows_change_only_code_tokens_and_preserve_sign(self):
        advantage = torch.tensor([[1.0, -1.0, 2.0], [-2.0, 1.0, 3.0]])
        selected = torch.tensor([[0, 1, 1], [0, 0, 0]])
        response = torch.ones_like(selected)
        result = compute(
            advantage,
            torch.zeros_like(advantage),
            torch.ones_like(advantage),
            response,
            selected,
            ["a", "b"],
        )
        self.assertTrue(torch.equal(result[selected == 0], advantage[selected == 0]))
        self.assertTrue(torch.equal(result.sign(), advantage.sign()))
        self.assertTrue(torch.all((result / advantage - 1).abs() <= 0.040001))


if __name__ == "__main__":
    unittest.main()
