from unittest.mock import patch

from src import cross_episode_memory as memory_module


def _memory():
    memory = memory_module.CrossEpisodeMemory.__new__(
        memory_module.CrossEpisodeMemory
    )
    memory.eval_llm_model = "qwen3-32b"
    memory.eval_max_tokens = 12000
    memory.current_episode_number = 0
    memory.base_dir = "m2-pilot"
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
    return memory, captured


def _evaluation(size):
    return (
        [1] * size,
        ["reflection"] * size,
        {
            "source": "llm_reflective",
            "valid_steps": size,
            "fallback_reason": None,
        },
    )


def test_add_episode_persists_intervention_outcomes():
    memory, captured = _memory()
    history = [
        {
            "state": "library",
            "action": "look",
            "reward": 0,
            "score": 0,
            "score_before_action": 0,
            "base_action": "look",
            "memory_action": "west",
            "executed_action": "look",
            "memory_intervened": True,
            "gate_decision": "reject_memory",
            "utility_raw": -3.0,
            "utility_mean": -1.5,
            "utility_se": 1.0,
            "utility_lcb": -2.5,
            "utility_ucb": -0.5,
            "matched_base_episodes": [1],
            "matched_memory_episodes": [2],
            "base_score": -0.2,
            "memory_corrected_score": 0.8,
            "memory_action_was_injected": True,
            "memory_action_won_due_to_zero_logit": True,
        },
        {
            "state": "stacks",
            "action": "take book",
            "reward": 5,
            "score": 5,
            "score_before_action": 0,
        },
    ]

    with patch.object(
        memory_module,
        "evaluate_step_scores_with_llm",
        return_value=_evaluation(2),
    ):
        memory.add_episode(history, "done", final_score=5, success=False)

    step = captured["episode"]["steps"][0]
    assert step["base_action"] == "look"
    assert step["memory_action"] == "west"
    assert step["environment_final_score"] == 5
    assert step["environment_future_gain"] == 5
    assert step["gate_decision"] == "reject_memory"
    assert step["memory_action_won_due_to_zero_logit"] is True


def test_add_episode_keeps_old_m1_history_compatible():
    memory, captured = _memory()
    history = [
        {
            "state": "library",
            "action": "look",
            "reward": 0,
            "score": 0,
        }
    ]

    with patch.object(
        memory_module,
        "evaluate_step_scores_with_llm",
        return_value=_evaluation(1),
    ):
        memory.add_episode(history, "done", final_score=0, success=False)

    step = captured["episode"]["steps"][0]
    assert step["action"] == "look"
    assert step["environment_final_score"] == 0
    assert step["environment_future_gain"] == 0
    assert "base_action" not in step
