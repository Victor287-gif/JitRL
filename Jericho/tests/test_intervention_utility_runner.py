import importlib
import sys
import types
from unittest.mock import patch


def _import_modules():
    evaluation_stub = types.ModuleType("src.evaluation")
    evaluation_stub.GameEvaluator = object
    with patch.dict(sys.modules, {"src.evaluation": evaluation_stub}):
        main_module = importlib.import_module("main")
        runner = importlib.import_module("intervention_utility_pilot_runner")
    return main_module, runner


def test_main_parser_defaults_m2_off():
    main_module, _ = _import_modules()

    with patch.object(sys, "argv", ["main.py"]):
        args = main_module.parse_args()

    assert args.intervention_utility_gate is False
    assert args.utility_kappa == 1.0
    assert args.utility_prior_variance == 25.0
    assert args.utility_z == 1.0


def test_m2_runner_changes_only_the_new_gate_on_top_of_m1():
    _, runner = _import_modules()

    with patch.object(sys, "argv", ["intervention_utility_pilot_runner.py"]):
        args = runner.parse_intervention_utility_args()

    assert args.output_path == (
        "output/exp_m2_intervention_utility_qwen3_library_10"
    )
    assert args.game_name == "library"
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.env_step_limit == 60
    assert args.llm_model == "qwen3-32b"
    assert args.eval_llm_model == "qwen3-32b"
    assert args.eval_max_tokens == 12000
    assert args.confidence_mode == "verbalized"
    assert args.enable_cross_mem is True
    assert args.update_guiding_prompt is False
    assert args.confidence_advantage is True
    assert args.confidence_prior_strength == 1.0
    assert args.intervention_utility_gate is True
    assert args.utility_kappa == 1.0
    assert args.utility_prior_variance == 25.0
    assert args.utility_z == 1.0


def test_m2_runner_supports_one_episode_smoke_override():
    _, runner = _import_modules()

    with patch.object(
        sys,
        "argv",
        ["intervention_utility_pilot_runner.py", "--paper_eval_runs", "1"],
    ):
        args = runner.parse_intervention_utility_args()

    assert args.eval_runs == 1
