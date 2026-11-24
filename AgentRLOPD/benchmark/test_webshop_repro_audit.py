"""CPU checks for the retrieval mismatch diagnostic and source fingerprints."""

from pathlib import Path
import json
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark.webshop_repro_audit import catalog_ids, file_info, filter_hits, query_samples, search_probe


class WebShopReproAuditTest(unittest.TestCase):
    def test_global_top_k_can_become_empty_after_catalog_filter(self):
        products = [{"asin": "A", "query": "blue shirt"}, {"asin": "B", "name": "red shoe"},
                    {"asin": "nan"}, {"asin": "too_long_identifier"}, {"asin": "A", "query": "blue shirt"}]
        ids = catalog_ids(products)
        self.assertEqual(ids, {"A", "B"})
        self.assertEqual(filter_hits(["C", "D"], ids), [])
        self.assertEqual(filter_hits(["A", "C"], ids), ["A"])
        self.assertEqual(query_samples(products), ["blue shirt", "red shoe"])

    def test_file_audit_does_not_require_or_load_model_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.safetensors"
            self.assertFalse(file_info(path)["exists"])
            path.write_text("not a model")
            self.assertNotIn("sha256", file_info(path, False))
            self.assertEqual(len(file_info(path)["sha256"]), 64)

    def test_bm25_probe_uses_java_api_without_importing_dense_faiss(self):
        class Searcher:
            def __init__(self, index):
                self.closed = False
                self.similarity = "default"
            def getTotalNumDocuments(self): return 3
            def getSimilarity(self): return self.similarity
            def setBM25(self, k1, b): self.similarity = f"{k1}/{b}"
            def search(self, query, k):
                self.requested_k = k
                return [SimpleNamespace(docid="A"), SimpleNamespace(docid="C")]
            def document(self, docid):
                if docid == "B": return None
                return {"raw": json.dumps({"id": docid})}
            def close(self): self.closed = True

        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            catalog.write_text(json.dumps([{"asin": "A"}, {"asin": "B"}]))
            instance = Searcher(tmp)
            module = ModuleType("pyserini.pyclass")
            module.autoclass = lambda name: lambda index: instance
            with patch.dict(sys.modules, {"pyserini.pyclass": module}), \
                 patch("benchmark.webshop_java.configure_java", return_value={"JAVA_HOME": "fixture"}):
                result = search_probe(Path(tmp), catalog, ["shirt"])
            self.assertTrue(instance.closed)
            self.assertEqual(instance.requested_k, 50)
            self.assertEqual(result["num_docs"], 3)
            self.assertEqual(result["catalog_ids_present"], 1)
            self.assertEqual(result["conditions"][0]["total_retained_hits"], 1)
            self.assertEqual(result["conditions"][1]["similarity"], "1.5/0.75")


if __name__ == "__main__":
    unittest.main()
