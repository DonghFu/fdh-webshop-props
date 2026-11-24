"""CPU subprocess regression for the actual WebShop execute environment.

External model/GPU/data services are replaced; Popen and child environment
inheritance remain real. No Torch/vLLM import or GPU allocation is needed.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark import webshop_official_reference as launch


class AllocatorLaunchTest(unittest.TestCase):
    def test_real_driver_drops_both_allocator_aliases_and_records_them(self):
        keys = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        for inherited in ({}, {keys[0]: "expandable_segments:True"},
                          {keys[1]: "expandable_segments:True"},
                          {keys[0]: "max_split_size_mb:128,expandable_segments:True",
                           keys[1]: "expandable_segments:True"}):
            with self.subTest(inherited=inherited), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, model, output = (root / name for name in ("source", "model", "run"))
                for folder in (source, model, output):
                    folder.mkdir()
                (model / "config.json").write_text('{}')
                # The real child sees precisely what CUDA/vLLM would inherit.
                command = [sys.executable, "-c", "import os,json;print(json.dumps({"
                           "k:os.environ.get(k) for k in " + repr(keys) + "}))"]
                record = dict(source_directory=str(source), layout="paper8", method="esopd",
                              mode="train", model_size="1.7b", command=command)
                dataset = SimpleNamespace(Dataset=SimpleNamespace(from_list=lambda rows:
                    SimpleNamespace(to_parquet=lambda path: Path(path).write_text("fixture"))))
                def java(env):
                    env.update(JAVA_HOME="/fake/java", JVM_PATH="/fake/java/lib/server/libjvm.so")
                environment = {k: v for k, v in os.environ.items() if k not in keys}
                environment.update(inherited)
                with patch.dict(os.environ, environment, clear=True), \
                     patch.dict(sys.modules, {"datasets": dataset}), \
                     patch.object(launch, "check_model"), patch.object(launch, "check_free_gpus", return_value="idle"), \
                     patch.object(launch.shutil, "which", return_value=sys.executable), \
                     patch.object(launch, "version", return_value="fixture"), \
                     patch.object(launch, "inspect_module_sources", return_value={}), \
                     patch("benchmark.webshop_java.configure_java", side_effect=java):
                    launch.execute(record, output, model, "0,1,2,3,4,5,6,7")
                    # Only the child environment is changed, not the caller.
                    self.assertEqual({k: os.environ[k] for k in keys if k in os.environ}, inherited)
                self.assertEqual(json.loads((output / "train.log").read_text()), dict.fromkeys(keys))
                saved = json.loads((output / "reference.json").read_text())
                self.assertEqual(saved["allocator_environment"]["removed"], inherited)
                for key in keys:
                    self.assertIsNone(saved["execution_environment"][key])
                self.assertEqual(json.loads((output / "exit.json").read_text())["exit_code"], 0)


if __name__ == "__main__":
    unittest.main()
