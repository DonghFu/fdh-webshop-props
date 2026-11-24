"""Check the paper-motivated causal span rules without loading GPU libraries."""

import importlib.util
import json
from pathlib import Path
import unittest


# Load the pure span helper without importing verl's GPU/Ray runtime.
_path = Path(__file__).resolve().parents[1] / "verl/trainer/ppo/step_opsd_spans.py"
_spec = importlib.util.spec_from_file_location("step_opsd_spans_under_test", _path)
_spans = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_spans)
peer_step_text = _spans.peer_step_text
span_mode = _spans.span_mode


class StepOPSDSpanRulesTest(unittest.TestCase):
    def test_noncanonical_qwen_utf8_with_invisible_padded_vocabulary_id(self):
        fixture = json.loads((_path.parents[3] / 'benchmark/fixtures/feedback_alignment_qwen3.json').read_text())

        class QwenReplay:
            is_fast = True
            pieces = dict(zip(fixture['ids'], fixture['pieces']))
            prefixes = {tuple(fixture['ids'][:i]): text for i, text in enumerate(fixture['prefixes'])}

            def decode(self, ids, **kwargs):
                if tuple(ids) in self.prefixes:
                    return self.prefixes[tuple(ids)]
                decoder = _spans._byte_decoder()
                return b''.join(bytes(decoder[c] for c in self.pieces[i])
                                if self.pieces[i] is not None else b'' for i in ids).decode('utf-8', errors='replace')

            def convert_ids_to_tokens(self, ids):
                return [self.pieces[i] for i in ids]

            def __call__(self, text, **kwargs):
                assert text == fixture['text']
                return fixture['canonical']

        tokenizer = QwenReplay()
        self.assertNotEqual(fixture['canonical']['input_ids'], fixture['ids'])
        self.assertEqual(_spans.causal_token_indices(fixture['ids'], tokenizer, 'scienceworld'), fixture['expected'])
        # An invisible padded-vocab token inside an action has zero text width.
        action_ids = fixture['ids'][:10] + [151900] + fixture['ids'][10:]
        expected = [i + (i >= 10) for i in fixture['expected']]
        self.assertEqual(_spans.causal_token_indices(action_ids, tokenizer, 'scienceworld'), expected)

    def test_appworld_tag_boundary_merges_in_real_qwen3_bpe(self):
        # Exact Qwen3-1.7B tokenizer IDs/pieces (tokenizer JSON SHA256
        # aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4).
        class QwenFixture:
            is_fast = True
            pieces = {
                27: "<",
                1851: "code",
                29: ">",
                397: ">Ċ",
                1350: "print",
                7: "(",
                16: "1",
                17: "2",
                340: ")Ċ",
                522: "</",
                12533: ")</",
                198: "Ċ",
                8: ")",
            }
            cases = {
                "<code>\nprint(1)\n</code>": [
                    27,
                    1851,
                    397,
                    1350,
                    7,
                    16,
                    340,
                    522,
                    1851,
                    29,
                ],
                "<code>print(2)</code>": [27, 1851, 29, 1350, 7, 17, 12533, 1851, 29],
            }

            def convert_ids_to_tokens(self, ids):
                return [self.pieces[i] for i in ids]

            def decode(self, ids, **kwargs):
                return "".join(self.pieces[i] for i in ids).replace("Ċ", "\n")

            def __call__(self, text, **kwargs):
                ids = self.cases[text]
                offsets, cursor = [], 0
                for i in ids:
                    end = cursor + len(self.pieces[i])
                    offsets.append((cursor, end))
                    cursor = end
                return dict(input_ids=ids, offset_mapping=offsets)

        tokenizer = QwenFixture()
        first = tokenizer.cases["<code>\nprint(1)\n</code>"]
        second = tokenizer.cases["<code>print(2)</code>"]
        # Old standalone '<code>' IDs [27,1851,29] are absent from first;
        # old standalone '</code>' IDs [522,1851,29] are absent from second.
        self.assertEqual(
            _spans.causal_token_indices(first, tokenizer, "appworld"), [3, 4, 5, 6]
        )
        self.assertEqual(
            _spans.causal_token_indices(second, tokenizer, "appworld"), [3, 4, 5, 6]
        )
        # Model-generated IDs need not be canonical re-encodings of decoded text.
        split_ids = [27, 1851, 29, 198, 1350, 7, 16, 8, 198, 522, 1851, 29]
        self.assertEqual(
            _spans.causal_token_indices(split_ids, tokenizer, "appworld"), [4, 5, 6, 7]
        )

        class LossyByteFixture(QwenFixture):
            is_fast = False
            pieces = dict(QwenFixture.pieces, **{})
            pieces[999] = "ÿ"  # Byte 0xff: a noncanonical model-sampled token.

            def decode(self, ids, **kwargs):
                decoder = _spans._byte_decoder()
                data = bytes(decoder[c] for i in ids for c in self.pieces[i])
                return data.decode("utf-8", errors="replace")

        self.assertEqual(
            _spans.causal_token_indices(
                [27, 1851, 29, 999, 522, 1851, 29], LossyByteFixture(), "appworld"
            ),
            [3],
        )

    def test_appworld_rejects_multiple_empty_truncated_blocks_for_peer_and_mask(self):
        for response in (
            "<code> </code>",
            "<code>x=1",
            "<action>look</action>",
            "<code>x=1</code><code>x=2</code>",
        ):
            self.assertIsNone(_spans.causal_text_span(response, "appworld"))
            self.assertIsNone(peer_step_text(response, "appworld"))
        text = '<think>private plan</think><code>\n  print("案例") \n</code>observation'
        span = _spans.causal_text_span(text, "appworld")
        self.assertEqual(text[slice(*span)], 'print("案例")')

    def test_search_keeps_generated_reasoning_and_action(self):
        response = "<think>Need a source.</think><search>first query</search>"
        self.assertEqual(span_mode("search"), "clean_step_no_observation")
        self.assertEqual(peer_step_text(response, "search"), response)
        self.assertEqual(
            peer_step_text("<think>Done.</think><answer>yes</answer>", "search"),
            "<think>Done.</think><answer>yes</answer>",
        )

    def test_alfworld_keeps_only_action_content(self):
        response = "<think>Ignore this reasoning.</think><action>click[item]</action>"
        self.assertEqual(span_mode("alfworld"), "action_only")
        self.assertEqual(peer_step_text(response, "alfworld"), "click[item]")
        self.assertIsNone(peer_step_text("<think>No action</think>", "alfworld"))

    def test_webshop_keeps_generated_step_without_action_tags(self):
        response = "<think>Choose the first product.</think>"
        self.assertEqual(span_mode("Webshop"), "clean_step_no_observation")
        self.assertEqual(peer_step_text(response, "Webshop"), response)


if __name__ == "__main__":
    unittest.main()
