import sys
import unittest
from unittest.mock import patch

from paper_library_runner import parse_paper_args


class PaperRunnerConfigTest(unittest.TestCase):
    def test_library_config_matches_paper(self):
        with patch.object(sys, "argv", ["paper_library_runner.py"]):
            args = parse_paper_args()

        self.assertEqual(args.env_step_limit, 60)
        self.assertEqual(args.eval_runs, 50)
        self.assertEqual(args.top_actions, 3)
        self.assertEqual(args.llm_temperature, 0.8)
        self.assertEqual(args.gamma, 0.5)
        self.assertEqual(args.retrieval_top_k, 10)
        self.assertEqual(args.retrieval_threshold, 0.95)
        self.assertEqual(args.exploration_rate, 0.65)
        self.assertEqual(args.exploration_alpha, 5.0)
        self.assertTrue(getattr(args, "paper_faithful_policy", False))
        self.assertEqual(getattr(args, "policy_beta", None), 1.0)
        self.assertFalse(getattr(args, "confidence_advantage", True))
        self.assertEqual(getattr(args, "confidence_prior_strength", None), 1.0)

    def test_paper_eval_override_is_optional(self):
        with patch.object(sys, "argv", ["paper_library_runner.py"]):
            args = parse_paper_args()

        self.assertIsNone(
            getattr(args, "paper_eval_runs", "missing")
        )

    def test_paper_eval_override_controls_pilot_length(self):
        with patch.object(
            sys,
            "argv",
            ["paper_library_runner.py", "--paper_eval_runs", "10"],
        ):
            args = parse_paper_args()

        self.assertEqual(args.eval_runs, 10)

if __name__ == "__main__":
    unittest.main()
