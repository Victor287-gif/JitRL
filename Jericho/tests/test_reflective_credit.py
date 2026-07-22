import json
import sys
import types
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch


helpers = types.ModuleType("src.openai_helpers")
helpers.chat_completion_with_retries = lambda *args, **kwargs: None
helpers.claude_completion_with_retries = lambda *args, **kwargs: None
helpers.get_embedding_with_retries = lambda *args, **kwargs: None
sys.modules.setdefault("src.openai_helpers", helpers)

from src import utils
from src import cross_episode_memory as memory_module
from src import jitrl_agent as agent_module


def evaluator_response(step_analyses):
    payload = {
        "step_analysis": step_analyses,
        "overall_assessment": "Useful trajectory.",
    }
    message = SimpleNamespace(content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])



def make_history(size):
    return [
        {"state": f"state-{i}", "action": f"action-{i}", "reward": i % 3}
        for i in range(size)
    ]

def evaluator_range_response(start, end):
    return evaluator_response(
        [
            {
                "step": i,
                "action": f"action-{i}",
                "detailed_reasoning": f"Full-trajectory consequence analysis for step {i}.",
                "score": i % 7,
            }
            for i in range(start, end)
        ]
    )


class ReflectiveEvaluatorTests(unittest.TestCase):
    def test_prompt_repeats_hard_contract_on_initial_request_and_retry(self):
        history = make_history(15)
        incomplete = evaluator_range_response(0, 14)
        complete = evaluator_range_response(0, 15)

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=[incomplete, complete]
        ) as completion:
            utils.evaluate_step_scores_with_llm(
                history, "final-state", 5, False, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(completion.call_count, 2)
        for call in completion.call_args_list:
            prompt = call.kwargs["prompt"]
            self.assertIn("HARD OUTPUT CONTRACT", prompt)
            self.assertIn(
                "Return EXACTLY 15 step_analysis objects - no fewer and no more.",
                prompt,
            )
            self.assertIn(
                "score must be an unquoted JSON number from -10 through 10",
                prompt,
            )
            self.assertIn("Valid score examples: -10, 0, 3.5, 10", prompt)
            self.assertIn(
                "overall_assessment is REQUIRED and must be a JSON string",
                prompt,
            )
            self.assertIn(
                "Never omit overall_assessment and never return null, an object, or an array",
                prompt,
            )

        retry_prompt = completion.call_args_list[1].kwargs["prompt"]
        self.assertIn("incomplete_batch_coverage:14/15", retry_prompt)
        self.assertIn("CHECK EVERY RULE AGAIN BEFORE SUBMITTING", retry_prompt)


    def test_sixty_steps_use_four_batches_with_full_trajectory_context(self):
        history = make_history(60)
        responses = [
            evaluator_range_response(0, 15),
            evaluator_range_response(15, 30),
            evaluator_range_response(30, 45),
            evaluator_range_response(45, 60),
        ]

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=responses
        ) as completion:
            scores, reasonings, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "final-state", 26, True, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [i % 7 for i in range(60)])
        self.assertEqual(len(reasonings), 60)
        self.assertEqual(diagnostic, {
            "source": "llm_reflective",
            "valid_steps": 60,
            "fallback_reason": None,
        })
        self.assertEqual(completion.call_count, 4)
        expected_ranges = [(0, 14), (15, 29), (30, 44), (45, 59)]
        for call, (start, end) in zip(completion.call_args_list, expected_ranges):
            prompt = call.kwargs["prompt"]
            self.assertIn("Step 0:", prompt)
            self.assertIn("Step 59:", prompt)
            self.assertIn("Step: 60:", prompt)
            self.assertIn(f"steps {start} through {end}", prompt)

    def test_incomplete_batch_retries_only_that_batch(self):
        history = make_history(60)
        responses = [
            evaluator_range_response(0, 15),
            evaluator_range_response(15, 29),
            evaluator_range_response(15, 30),
            evaluator_range_response(30, 45),
            evaluator_range_response(45, 60),
        ]

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=responses
        ) as completion:
            scores, _, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "final-state", 26, True, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [i % 7 for i in range(60)])
        self.assertEqual(diagnostic["valid_steps"], 60)
        self.assertEqual(completion.call_count, 5)
        retry_prompt = completion.call_args_list[2].kwargs["prompt"]
        self.assertIn("steps 15 through 29", retry_prompt)
        self.assertIn("incomplete_batch_coverage:14/15", retry_prompt)

    def test_out_of_batch_and_duplicate_steps_retry_current_batch(self):
        history = make_history(15)
        out_of_batch = evaluator_range_response(1, 16)
        duplicate_items = [
            {
                "step": i,
                "action": f"action-{i}",
                "detailed_reasoning": "reason",
                "score": 1,
            }
            for i in range(14)
        ]
        duplicate_items.append(dict(duplicate_items[-1]))

        with patch.object(
            utils,
            "chat_completion_with_retries",
            side_effect=[out_of_batch, evaluator_response(duplicate_items), evaluator_range_response(0, 15)],
        ) as completion:
            scores, _, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "final-state", 5, False, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [i % 7 for i in range(15)])
        self.assertEqual(diagnostic["source"], "llm_reflective")
        self.assertEqual(completion.call_count, 3)
        self.assertIn("step_out_of_batch", completion.call_args_list[1].kwargs["prompt"])
        self.assertIn("duplicate_step", completion.call_args_list[2].kwargs["prompt"])

    def test_batch_fails_closed_after_three_incomplete_responses(self):
        history = make_history(30)
        responses = [
            evaluator_range_response(0, 15),
            evaluator_range_response(15, 29),
            evaluator_range_response(15, 29),
            evaluator_range_response(15, 29),
        ]

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=responses
        ) as completion:
            with self.assertRaisesRegex(
                RuntimeError,
                "reflective_evaluator_batch_15_29_failed_after_3_attempts:"
                "incomplete_batch_coverage:14/15",
            ):
                utils.evaluate_step_scores_with_llm(
                    history, "final-state", 5, False, llm_model="qwen3-32b", max_tokens=12000
                )

        self.assertEqual(completion.call_count, 4)


    def test_success_uses_configured_token_limit_and_reports_reflective_source(self):
        history = [
            {"state": "lobby", "action": "west", "reward": 0},
            {"state": "stacks", "action": "take book", "reward": 5},
        ]
        response = evaluator_response(
            [
                {
                    "step": 0,
                    "action": "west",
                    "detailed_reasoning": "This opens the route to the useful stacks.",
                    "score": 2,
                },
                {
                    "step": 1,
                    "action": "take book",
                    "detailed_reasoning": "This directly obtains the target book.",
                    "score": 5,
                },
            ]
        )

        with patch.object(utils, "chat_completion_with_retries", return_value=response) as completion:
            scores, reasonings, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "done", 5, True, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [2, 5])
        self.assertEqual(len(reasonings), 2)
        self.assertEqual(diagnostic["source"], "llm_reflective")
        self.assertEqual(diagnostic["valid_steps"], 2)
        self.assertIsNone(diagnostic["fallback_reason"])
        self.assertEqual(completion.call_args.kwargs["max_tokens"], 12000)

    def test_repeated_api_errors_fail_closed(self):
        history = [{"state": "lobby", "action": "look", "reward": -1}]

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=RuntimeError("token limit")
        ) as completion:
            with self.assertRaisesRegex(RuntimeError, "llm_call_failed"):
                utils.evaluate_step_scores_with_llm(
                    history, "lobby", 0, False, llm_model="qwen3-32b", max_tokens=12000
                )

        self.assertEqual(completion.call_count, 3)

    def test_repeated_invalid_responses_fail_closed(self):
        history = [{"state": "lobby", "action": "look", "reward": 3}]
        malformed = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{not-json"))]
        )
        missing_analysis = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"overall_assessment": "missing steps"})
                    )
                )
            ]
        )
        legacy_list = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps([9])))]
        )
        cases = [
            ("malformed_json", malformed, "json_decode_failed"),
            ("missing_analysis", missing_analysis, "missing_step_analysis"),
            ("empty_response", None, "invalid_llm_response"),
            ("legacy_list", legacy_list, "unexpected_json_format"),
        ]

        for name, response, expected_reason in cases:
            with self.subTest(name=name), patch.object(
                utils, "chat_completion_with_retries", return_value=response
            ) as completion:
                with self.assertRaisesRegex(RuntimeError, expected_reason):
                    utils.evaluate_step_scores_with_llm(
                        history, "lobby", 3, False, llm_model="qwen3-32b", max_tokens=12000
                    )

            self.assertEqual(completion.call_count, 3)
    def test_incomplete_step_coverage_retries_until_reflective(self):
        history = [
            {"state": "lobby", "action": "west", "reward": 1},
            {"state": "stacks", "action": "take book", "reward": 2},
        ]
        incomplete = evaluator_response(
            [{"step": 0, "action": "west", "detailed_reasoning": "Route.", "score": 3}]
        )
        complete = evaluator_response(
            [
                {"step": 0, "action": "west", "detailed_reasoning": "Route.", "score": 3},
                {"step": 1, "action": "take book", "detailed_reasoning": "Goal.", "score": 4},
            ]
        )

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=[incomplete, complete]
        ) as completion:
            scores, reasonings, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "done", 3, False, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [3, 4])
        self.assertEqual(diagnostic["source"], "llm_reflective")
        self.assertEqual(completion.call_count, 2)

    def test_malformed_step_item_retries_until_reflective(self):
        history = [
            {"state": "lobby", "action": "west", "reward": 1},
            {"state": "stacks", "action": "take book", "reward": 2},
        ]
        malformed = evaluator_response(
            [
                {"step": 0, "action": "west", "detailed_reasoning": "Route.", "score": 3},
                "malformed evaluator item",
            ]
        )
        complete = evaluator_response(
            [
                {"step": 0, "action": "west", "detailed_reasoning": "Route.", "score": 3},
                {"step": 1, "action": "take book", "detailed_reasoning": "Goal.", "score": 4},
            ]
        )

        with patch.object(
            utils, "chat_completion_with_retries", side_effect=[malformed, complete]
        ) as completion:
            scores, reasonings, diagnostic = utils.evaluate_step_scores_with_llm(
                history, "done", 3, False, llm_model="qwen3-32b", max_tokens=12000
            )

        self.assertEqual(scores, [3, 4])
        self.assertEqual(diagnostic["source"], "llm_reflective")
        self.assertEqual(completion.call_count, 2)

    def test_repeated_malformed_step_items_fail_closed(self):
        history = [{"state": "lobby", "action": "look", "reward": 0}]
        malformed = evaluator_response(["malformed evaluator item"])

        with patch.object(
            utils, "chat_completion_with_retries", return_value=malformed
        ) as completion:
            with self.assertRaisesRegex(RuntimeError, "malformed_step_analysis_item"):
                utils.evaluate_step_scores_with_llm(
                    history, "done", 0, False, llm_model="qwen3-32b", max_tokens=12000
                )

        self.assertEqual(completion.call_count, 3)
    def test_memory_accepts_configurable_evaluator_token_limit(self):
        with patch.object(memory_module.CrossEpisodeMemory, "_init_vector_database"):
            with tempfile.TemporaryDirectory() as base_dir:
                memory = memory_module.CrossEpisodeMemory(
                    base_dir, llm_model="qwen3-32b", eval_max_tokens=12000
                )

        self.assertEqual(memory.eval_max_tokens, 12000)
    def test_memory_rejects_evaluator_limit_above_provider_cap(self):
        with patch.object(memory_module.CrossEpisodeMemory, "_init_vector_database"):
            with tempfile.TemporaryDirectory() as base_dir:
                with self.assertRaises(ValueError):
                    memory_module.CrossEpisodeMemory(
                        base_dir, llm_model="qwen3-32b", eval_max_tokens=16385
                    )
    def test_add_episode_passes_limit_and_persists_evaluator_diagnostics(self):
        memory = memory_module.CrossEpisodeMemory.__new__(
            memory_module.CrossEpisodeMemory
        )
        memory.eval_llm_model = "qwen3-32b"
        memory.eval_max_tokens = 12000
        memory.current_episode_number = 0
        memory.base_dir = "pilot-run"
        memory.episodes_path = "episodes.jsonl"
        memory.step_summaries = []
        memory.step_context_cache = []
        memory.load_episodes = lambda: []
        memory._store_step_in_vector_db = lambda *args, **kwargs: None
        memory._save_vector_database = lambda: None
        captured = {}
        memory._append_jsonl = lambda path, episode: captured.update(
            {"path": path, "episode": episode}
        )
        history = [
            {"state": "lobby", "action": "west", "reward": 0, "score": 0},
            {"state": "stacks", "action": "take book", "reward": 5, "score": 5},
        ]
        diagnostic = {
            "source": "llm_reflective",
            "valid_steps": 2,
            "fallback_reason": None,
        }

        with patch.object(
            memory_module,
            "evaluate_step_scores_with_llm",
            return_value=([2, 5], ["route", "goal"], diagnostic),
        ) as evaluator:
            memory.add_episode(history, "done", final_score=5, success=False)

        self.assertEqual(evaluator.call_args.kwargs["max_tokens"], 12000)
        episode = captured["episode"]
        self.assertEqual(episode["step_score_source"], "llm_reflective")
        self.assertEqual(episode["evaluator_valid_steps"], 2)
        self.assertIsNone(episode["evaluator_fallback_reason"])
        self.assertEqual(
            [step["step_score_source"] for step in episode["steps"]],
            ["llm_reflective", "llm_reflective"],
        )
    def test_agent_passes_evaluator_limit_to_cross_episode_memory(self):
        args = SimpleNamespace(
            enable_cross_mem=True,
            update_guiding_prompt=False,
            output_path="output/pilot",
            game_name="library",
            llm_model="qwen3-32b",
            eval_llm_model="qwen3-32b",
            eval_max_tokens=12000,
            agent_type="jitrl",
            gamma=0.5,
        )

        with patch.object(agent_module, "CrossEpisodeMemory") as memory_class:
            agent_module.JitRLAgent(args)

        self.assertEqual(memory_class.call_args.kwargs["eval_max_tokens"], 12000)
    def test_main_parser_defaults_evaluator_limit_to_12000(self):
        evaluation_stub = types.ModuleType("src.evaluation")
        evaluation_stub.GameEvaluator = object

        with patch.dict(sys.modules, {"src.evaluation": evaluation_stub}):
            import main as main_module

        with patch.object(sys, "argv", ["main.py"]):
            args = main_module.parse_args()

        self.assertEqual(args.eval_max_tokens, 12000)
    def test_reflective_future_rewards_preserve_legitimate_zero_scores(self):
        class FakeVector:
            def reshape(self, *shape):
                return self

        class FakeIndex:
            def __init__(self):
                self.ntotal = 0

            def add(self, vector):
                self.ntotal += 1

        memory = memory_module.CrossEpisodeMemory.__new__(
            memory_module.CrossEpisodeMemory
        )
        memory.history_index = FakeIndex()
        memory.state_index = FakeIndex()
        memory.encoder_available = True
        memory.step_context_cache = [
            ("trajectory", "state", FakeVector(), FakeVector())
        ]
        memory.current_episode_number = 1
        memory.step_metadata = []
        episode = {
            "timestamp": "pilot",
            "final_score": 5,
            "success": True,
            "step_score_source": "llm_reflective",
            "steps": [
                {"action": "prepare", "reward": 0, "llm_step_score": 4},
                {"action": "wait", "reward": 5, "llm_step_score": 0},
                {"action": "finish", "reward": 0, "llm_step_score": 2},
            ],
        }

        memory._store_step_in_vector_db(
            ["s0", "s1", "s2"], ["prepare", "wait", "finish"], 0, episode
        )

        self.assertEqual(memory.step_metadata[0]["future_rewards"], [4, 0, 2])
    def test_discounted_return_uses_each_future_reward_without_zero_fill(self):
        memory = memory_module.CrossEpisodeMemory.__new__(
            memory_module.CrossEpisodeMemory
        )
        memory.gamma = 0.5

        self.assertEqual(memory._calculate_discounted_return([4, 0, 2]), 4.5)
    def test_pilot_runner_locks_isolated_qwen_10_episode_config(self):
        evaluation_stub = types.ModuleType("src.evaluation")
        evaluation_stub.GameEvaluator = object

        with patch.dict(sys.modules, {"src.evaluation": evaluation_stub}):
            import importlib

            pilot_runner = importlib.import_module(
                "reflective_credit_pilot_runner"
            )

        with patch.object(sys, "argv", ["reflective_credit_pilot_runner.py"]):
            args = pilot_runner.parse_pilot_args()

        self.assertEqual(args.output_path, "output/exp_reflective_credit_qwen3_library_10")
        self.assertEqual(args.eval_runs, 10)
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
    def test_empty_history_returns_consistent_fallback_diagnostic(self):
        scores, reasonings, diagnostic = utils.evaluate_step_scores_with_llm(
            [], "lobby", 0, False, llm_model="qwen3-32b", max_tokens=12000
        )

        self.assertEqual(scores, [])
        self.assertEqual(reasonings, [])
        self.assertEqual(diagnostic["source"], "environment_fallback")
        self.assertEqual(diagnostic["valid_steps"], 0)
        self.assertEqual(diagnostic["fallback_reason"], "empty_game_history")
