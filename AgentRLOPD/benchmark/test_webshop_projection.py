"""WebShop action parsing for Qwen3 responses with prompt-prefilled thinking."""

import importlib.util
from pathlib import Path
import unittest


_path = Path(__file__).resolve().parents[1] / "agent_system/environments/env_package/webshop/projection.py"
_spec = importlib.util.spec_from_file_location("webshop_projection_under_test", _path)
_projection = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_projection)


class WebShopProjectionTest(unittest.TestCase):
    def test_action_is_valid_when_thinking_opened_in_prompt(self):
        actions, valid = _projection.webshop_projection(
            ["</think>\n<action>click[back to search]</action>"])
        self.assertEqual(actions, ["click[back to search]"])
        self.assertEqual(valid, [1])

    def test_missing_action_and_cjk_still_invalid(self):
        actions, valid = _projection.webshop_projection(
            ["</think>no action", "<action>click[商品]</action>"])
        self.assertEqual(valid, [0, 0])


if __name__ == "__main__":
    unittest.main()
