import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from benchmark.search_alfworld_followup import corpus_probe, panel_probe, game_profile, alfworld_probe


class FollowupTest(unittest.TestCase):
    def test_official_style_gnu_tar_with_jsonl_name_and_gzip_wrapper(self):
        raw = b'{"id":"0","contents":"Example"}\n'
        # GNU base-256 length at offset124 resembles the released 14GB tar.
        member = tarfile.TarInfo("data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl")
        member.size = 14393573105
        prefix = member.tobuf(format=tarfile.GNU_FORMAT) + raw
        prefix += b"\0" * (10240 - len(prefix))
        self.assertEqual(prefix[124], 0x80)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wiki-18.jsonl"
            for data, kind in ((prefix, "tar"), (gzip.compress(prefix), "gzip+tar")):
                path.write_bytes(data)
                value = corpus_probe(path)
                self.assertTrue(value["first_record_valid_json"], value)
                self.assertEqual(value["detected_container"], kind)
                self.assertEqual(value["tar_member_bytes"], member.size)
                self.assertEqual(value["first_record_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertFalse(value["full_scan_or_alignment_verified"])

    def test_tar_link_is_not_followed(self):
        member = tarfile.TarInfo("link")
        member.type = tarfile.SYMTYPE
        member.linkname = "/etc/passwd"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive"
            path.write_bytes(member.tobuf() + b"\0" * 10240)
            value = corpus_probe(path)
            self.assertFalse(value["first_record_valid_json"])
            self.assertIn("not a regular file", value["error"])

    def test_plain_and_gzip_with_jsonl_extension(self):
        raw = b'{"id":"0","title":"Example","contents":"text"}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wiki-18.jsonl"
            for data, kind in ((raw, "plain_or_unknown"), (gzip.compress(raw), "gzip")):
                path.write_bytes(data)
                value = corpus_probe(path)
                self.assertTrue(value["first_record_valid_json"])
                self.assertEqual(value["detected_container"], kind)
                self.assertEqual(value["first_record_sha256"], hashlib.sha256(raw).hexdigest())

    def test_binary_invalid_and_oversized_records_remain_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus"
            for raw in (b"PAR1binary", b"{\x80}", b"a" * (1024 * 1024 + 1), b"[]"):
                path.write_bytes(raw)
                value = corpus_probe(path)
                self.assertFalse(value["first_record_valid_json"])
                self.assertIn("first_32_bytes_hex", value)
                self.assertFalse(value["full_scan_or_alignment_verified"])

    def test_panel_identity_ignores_mount_prefix(self):
        relative = "json_2.1.1/valid_seen/task/trial/game.tw-pddl"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval_panel.json"
            for root in ("/gemini/space/sqs", "/gemini/space/sqs1"):
                games = [root + "/datasets/alfworld/" + relative]
                path.write_text(json.dumps({"games": games, "seed": 1000,
                    "sha256": hashlib.sha256("\n".join(games).encode()).hexdigest()}))
                result = panel_probe(tmp, [relative])
                self.assertTrue(result["ordered_tasks_match_reference"])
                self.assertTrue(result["stored_sha256_matches"])
            self.assertFalse(panel_probe(tmp, [relative + "other"])["task_set_matches_reference"])

    def test_game_formatting_and_actual_logic_changes_are_distinguished(self):
        original = {"solvable": True, "pddl_problem": "original", "walkthrough": ["take apple"]}
        reference = {"files": {"game.tw-pddl": game_profile(json.dumps(original).encode())}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game.tw-pddl"
            path.write_text(json.dumps(original, sort_keys=True, indent=4))
            result = alfworld_probe(tmp, reference)
            self.assertEqual(result["raw_matches_042"], 0)
            self.assertEqual(result["parsed_json_matches_042"], 1)
            original["pddl_problem"] = "changed"
            path.write_text(json.dumps(original))
            result = alfworld_probe(tmp, reference)
            self.assertEqual(result["parsed_json_matches_042"], 0)
            self.assertEqual(result["games"][0]["different_fields"], ["pddl_problem"])
            self.assertEqual(result["changed_game_examples"][0]["different_field_values"], {"pddl_problem": "changed"})


if __name__ == "__main__":
    unittest.main()
