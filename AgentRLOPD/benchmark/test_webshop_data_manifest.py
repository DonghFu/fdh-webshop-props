"""Exercise actual pinned goal helpers using small input fixtures, without ML imports."""

import json
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from benchmark.webshop_data_manifest import FILES, UpstreamGoals, canonical_comparison, collect, expected_documents, index_content_probe
from benchmark.webshop_official_reference import extract_snapshot


def write_fixture(path, sizes=("Small", "Large")):
    product = {"asin": "A1", "name": "Cotton shirt", "category": "fashion", "query": "Shirts",
               "product_category": "Clothing > Shirts", "full_description": "Cotton shirt",
               "small_description": ["Cotton"], "pricing": "$10.00 to $20.00", "images": ["image"],
               "customization_options": {"Color": [{"value": c} for c in ("Red", "Blue")],
                                         "Size": [{"value": s} for s in sizes]}}
    (path / FILES[0]).write_text(json.dumps([product]))
    (path / FILES[1]).write_text(json.dumps({"A1": {"attributes": ["cotton"],
        "instruction": "Find me a cotton shirt", "instruction_attributes": ["cotton"]}}))
    (path / FILES[2]).write_text("{}")


class DataManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.temp.name) / "source"
        extract_snapshot(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_products_expand_to_goals_and_seed_replays_prices_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_fixture(data)
            before = random.getstate()
            builder = UpstreamGoals(self.source, data)
            goals = builder.for_seed(7)
            self.assertEqual(len(builder.products), 1)
            self.assertEqual(len(goals), 4)
            self.assertEqual({tuple(sorted(g["goal_options"].items())) for g in goals}, {
                (("color", c), ("size", s)) for c in ("red", "blue") for s in ("small", "large")})
            self.assertEqual(goals, builder.for_seed(7))
            self.assertTrue(all(g["price_upper"] in (20., 30., 40., 50., 60.) for g in goals))
            self.assertTrue(all("price lower than" in g["instruction_text"] for g in goals))
            self.assertEqual(random.getstate(), before)
            docs = expected_documents(self.source, builder.products)
            self.assertEqual(docs, {"A1": "cotton shirt cotton shirt cotton color: red, blue, and size: small, large"})

    def test_copy_verification_does_not_assume_filenames_prove_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, other = Path(tmp) / "live", Path(tmp) / "download"
            data.mkdir(); other.mkdir()
            write_fixture(data); write_fixture(other)
            self.assertTrue(all(r["provided_copy_byte_match"] for r in canonical_comparison(data, other).values()))
            (other / FILES[2]).write_text('{"changed":1}')
            self.assertFalse(canonical_comparison(data, other)[FILES[2]]["provided_copy_byte_match"])
            self.assertTrue(all(r["provided_copy_byte_match"] is None for r in canonical_comparison(data).values()))
            with self.assertRaises(ValueError):
                canonical_comparison(data, data)

    def test_manifest_records_worker_identity_and_does_not_claim_paper_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_fixture(data, sizes=tuple(str(i) for i in range(300)))
            result = collect(self.source, data)
            self.assertEqual(result["goals_per_worker"], 600)
            self.assertFalse(result["paper_exact_split_verified"])
            self.assertEqual(result["train"]["local_index_range"], [500, 600])
            self.assertEqual(len(result["train"]["workers"]), 16)
            indices = result["validation"]["first_two_reset_indices"]
            self.assertEqual(len(set(indices[0])), 128)
            self.assertNotEqual(indices[0], indices[1])
            records = result["validation"]["first_two_reset_records"]
            self.assertEqual(records[0][0]["worker_seed"], 1000)
            self.assertEqual(records[0][-1]["worker_seed"], 1127)
            self.assertIn("price_upper", records[0][0]["goal"])

    def test_index_contents_comparison_detects_missing_and_mismatched_documents(self):
        class Searcher:
            closed = False
            def getTotalNumDocuments(self): return 3
            def document(self, asin):
                if asin == "B": return None
                return {"raw": json.dumps({"id": asin, "contents": "correct" if asin == "A" else "different"})}
            def close(self): self.closed = True
        searcher = Searcher()
        module = ModuleType("pyserini.pyclass")
        module.autoclass = lambda name: lambda index: searcher
        with patch.dict(sys.modules, {"pyserini.pyclass": module}), \
             patch("benchmark.webshop_java.configure_java", return_value={}):
            result = index_content_probe(Path("/fixture"), {"A": "correct", "B": "missing", "C": "expected"})
        self.assertEqual(result["exact_contents_matches"], 1)
        self.assertEqual(result["missing_ids"], ["B"])
        self.assertEqual(result["contents_mismatch_count"], 1)
        self.assertTrue(searcher.closed)


if __name__ == "__main__":
    unittest.main()
