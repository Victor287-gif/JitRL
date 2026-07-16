import unittest

from src import jitrl_agent


class ActionNormalizationTests(unittest.TestCase):
    def test_null_action_option_falls_back_to_look(self):
        normalize = getattr(
            jitrl_agent, "normalize_action_option", lambda action: action
        )
        self.assertEqual(normalize(None), "look")


