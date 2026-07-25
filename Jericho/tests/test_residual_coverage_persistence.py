import sys
from unittest.mock import patch

from src import cross_episode_memory as memory_module


def test_main_parser_defaults_residual_memory_off():
    import main

    with patch.object(sys, "argv", ["main.py"]):
        args = main.parse_args()

    assert args.residual_coverage_memory is False
    assert args.residual_kappa == 1.0
    assert args.residual_no_progress_horizon == 8


def test_cross_episode_memory_persists_residual_diagnostics():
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
        {
            "state": "Lobby",
            "action": "give card id",
            "reward": 5,
            "score": 5,
            "residual_memory_enabled": True,
            "completed_achievement_ids": ["key"],
            "target_achievement_id": "key",
            "target_reward": 5,
            "target_priority": 3.2,
            "target_support": 2,
            "target_historical_distance": 0,
            "target_conditioned_return": 5.0,
            "target_decision": "target_completed",
            "target_timeout_count": 0,
            "target_completed_this_step": True,
            "unknown_reward_event": False,
        }
    ]
    diagnostic = {
        "source": "llm_reflective",
        "valid_steps": 1,
        "fallback_reason": None,
    }

    with patch.object(
        memory_module,
        "evaluate_step_scores_with_llm",
        return_value=([5], ["Obtains the key."], diagnostic),
    ):
        memory.add_episode(
            history, "The attendant gives you a key.", 5, False
        )

    step = captured["episode"]["steps"][0]
    assert step["target_achievement_id"] == "key"
    assert step["target_completed_this_step"] is True
    assert step["target_conditioned_return"] == 5.0
    assert step["step_score_source"] == "llm_reflective"
