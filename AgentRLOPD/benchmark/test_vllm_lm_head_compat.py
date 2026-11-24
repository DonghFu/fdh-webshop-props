"""Regression coverage for omitted untied heads and TP weight loading."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

_path = Path(__file__).resolve().parents[1] / "verl/utils/vllm_compat.py"
_spec = importlib.util.spec_from_file_location("vllm_compat_under_test", _path)
compat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compat)


class Parameter:
    def __init__(self):
        self.value = None


def default_loader(param, value):
    param.value = list(value)


class FallbackModel:
    def __init__(self, rank=0, tied=False):
        self.config = SimpleNamespace(model_type="qwen3", tie_word_embeddings=tied)
        self.norm = Parameter()
        self.head = Parameter()
        # Representative vocab TP loader: each rank copies only its own rows.
        def head_loader(param, tensor):
            param.value = list(tensor[rank*4:(rank+1)*4])
        self.head.weight_loader = head_loader

    def named_parameters(self):
        yield "model.norm.weight", self.norm
        if not self.config.tie_word_embeddings:
            yield "lm_head.weight", self.head


def buggy_prefix_loader(model, weights):
    # v0.8.2's fallback rewrites the outer head as model.lm_head.weight.
    parameters = dict(model.named_parameters())
    loaded = set()
    for name, tensor in weights:
        normalized = name if name.startswith("model") else "model." + name
        if normalized in parameters:
            param = parameters[normalized]
            getattr(param, "weight_loader", default_loader)(param, tensor)
            loaded.add(normalized)
    return loaded


class LMHeadCompatTest(unittest.TestCase):
    def test_regression_and_two_rank_output_head_shards(self):
        weights = [("model.norm.weight", [1, 2]), ("lm_head.weight", list(range(8)))]
        old_model = FallbackModel()
        old_loaded = buggy_prefix_loader(old_model, iter(weights))
        self.assertIsNone(old_model.head.value)
        with self.assertRaisesRegex(RuntimeError, "refusing inference"):
            compat.require_loaded_output_head(old_model, old_loaded)
        fixed = compat.wrap_transformers_weight_loader(buggy_prefix_loader, default_loader)
        for rank in (0, 1):
            model = FallbackModel(rank=rank)
            loaded = fixed(model, iter(weights))
            compat.require_loaded_output_head(model, loaded)
            self.assertEqual(model.head.value, list(range(rank*4, (rank+1)*4)))
            self.assertEqual(model.norm.value, [1, 2])
            # A later synchronization must replace the head, not retain old values.
            fixed(model, iter([("lm_head.weight", list(range(10, 18)))]))
            self.assertEqual(model.head.value, list(range(10+rank*4, 10+(rank+1)*4)))

    def test_tied_head_keeps_original_loader_and_no_head_requirement(self):
        model = FallbackModel(tied=True)
        fixed = compat.wrap_transformers_weight_loader(buggy_prefix_loader, default_loader)
        loaded = fixed(model, iter([("model.norm.weight", [3]), ("lm_head.weight", [9]*8)]))
        self.assertEqual(loaded, {"model.norm.weight"})
        self.assertIsNone(model.head.value)
        compat.require_loaded_output_head(model, loaded)

    def test_missing_head_and_pipeline_stage(self):
        fixed = compat.wrap_transformers_weight_loader(buggy_prefix_loader, default_loader)
        model = FallbackModel()
        loaded = fixed(model, iter([("model.norm.weight", [1])]))
        with self.assertRaisesRegex(RuntimeError, "lm_head.weight"):
            compat.require_loaded_output_head(model, loaded)
        with self.assertRaises(RuntimeError):
            compat.require_loaded_output_head(model, None)
        # A pipeline stage with no local lm_head does not require that tensor.
        stage = FallbackModel(tied=True)
        stage.named_parameters = lambda: iter([("model.norm.weight", stage.norm)])
        stage.config.tie_word_embeddings = False
        compat.require_loaded_output_head(stage, {"model.norm.weight"})

    def test_version_gate_and_spawn_worker_extension(self):
        cfg = SimpleNamespace(model_type="qwen3", tie_word_embeddings=False)
        with patch.object(compat, "version", return_value="0.8.5"), patch.object(compat, "install_vllm_082_lm_head_fix") as install:
            self.assertEqual(compat.configure_lm_head_compat(cfg, {"swap_space": 2}), {"swap_space": 2})
            install.assert_not_called()
        with patch.object(compat, "version", return_value="0.8.2"), patch.object(compat, "install_vllm_082_lm_head_fix") as install:
            result = compat.configure_lm_head_compat(cfg, {"swap_space": 2})
            self.assertEqual(result["worker_extension_cls"], compat.EXTENSION)
            self.assertEqual(result["swap_space"], 2)
            install.assert_called_once()
            cfg.tie_word_embeddings = True
            self.assertEqual(compat.configure_lm_head_compat(cfg, {}), {})

    def test_process_installation_is_idempotent(self):
        class Backend(FallbackModel):
            load_weights = buggy_prefix_loader
        model_module = ModuleType("vllm.model_executor.models.transformers")
        model_module.TransformersModel = Backend
        utils_module = ModuleType("vllm.model_executor.model_loader.weight_utils")
        utils_module.default_weight_loader = default_loader
        with patch.object(compat, "version", return_value="0.8.2"), patch.dict(sys.modules, {
            model_module.__name__: model_module, utils_module.__name__: utils_module,
        }):
            self.assertTrue(compat.install_vllm_082_lm_head_fix())
            loader = Backend.load_weights
            self.assertFalse(compat.install_vllm_082_lm_head_fix())
            self.assertIs(Backend.load_weights, loader)
            model = Backend(rank=1)
            loaded = model.load_weights(iter([("lm_head.weight", list(range(8)))]))
            self.assertEqual(model.head.value, [4, 5, 6, 7])
            compat.require_loaded_output_head(model, loaded)


if __name__ == "__main__":
    unittest.main()
