import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rapm_pilot_runner as runner
from src.rapm_agent import RapmJitRLAgent


class RapmPilotRunnerTests(unittest.TestCase):
    def test_runner_locks_single_variable_configuration(self):
        with patch.object(sys, "argv", ["rapm_pilot_runner.py"]):
            args = runner.parse_rapm_args()

        self.assertEqual(
            args.output_path, "output/exp_rapm_qwen3_library_10"
        )
        self.assertEqual(args.eval_runs, 10)
        self.assertEqual(args.seed, 0)
        self.assertEqual(args.env_step_limit, 60)
        self.assertEqual(args.llm_model, "qwen3-32b")
        self.assertEqual(args.eval_llm_model, "qwen3-32b")
        self.assertEqual(args.eval_max_tokens, 12000)
        self.assertEqual(args.top_actions, 3)
        self.assertEqual(args.gamma, 0.5)
        self.assertEqual(args.retrieval_top_k, 10)
        self.assertEqual(args.retrieval_threshold, 0.95)
        self.assertEqual(args.exploration_rate, 0.65)
        self.assertEqual(args.exploration_alpha, 5.0)
        self.assertFalse(args.update_guiding_prompt)
        self.assertTrue(args.enable_cross_mem)

    def test_install_replaces_only_evaluator_agent_binding(self):
        original = runner.evaluation_module.JitRLAgent
        try:
            installed = runner.install_rapm_agent()
            self.assertIs(installed, RapmJitRLAgent)
            self.assertIs(
                runner.evaluation_module.JitRLAgent, RapmJitRLAgent
            )
        finally:
            runner.evaluation_module.JitRLAgent = original

    def test_fresh_output_guard_accepts_missing_or_empty_directory(self):
        with tempfile.TemporaryDirectory() as parent:
            missing = os.path.join(parent, "missing")
            runner.ensure_fresh_output(missing)

            empty = os.path.join(parent, "empty")
            os.makedirs(empty)
            runner.ensure_fresh_output(empty)

    def test_fresh_output_guard_rejects_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as path:
            Path(path, "old.txt").write_text("old", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                runner.ensure_fresh_output(path)


if __name__ == "__main__":
    unittest.main()
