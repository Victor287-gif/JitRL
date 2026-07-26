import sys
from unittest.mock import Mock, patch

import main
from src import cross_episode_memory as memory_module


M4_FIELDS = {
    "verified_replay_enabled": True,
    "base_action": "west",
    "replay_candidate_count": 2,
    "replay_applied": True,
    "replay_record_id": "record-1",
    "replay_reward_event_id": "event-1",
    "replay_source_episode": 3,
    "replay_source_final_score": 21,
    "replay_distance_to_reward": 1,
    "replay_expected_reward": 5,
    "replay_expected_next_state_key": "the key appears",
    "replay_transition_verified": True,
    "replay_block_reason": None,
    "replay_event_completed": True,
    "replay_event_blocked": False,
    "replay_inventory": "a library card",
    "replay_valid_actions": ["west", "give card id"],
}


def test_main_parser_defaults_verified_replay_off():
    with patch.object(sys, "argv", ["main.py"]):
        args = main.parse_args()

    assert args.verified_reward_suffix_replay is False
    assert args.verified_replay_horizon == 12
    assert args.verified_replay_min_state_tokens == 8


def test_cross_episode_memory_persists_only_fixed_m4_diagnostics(
    tmp_path,
):
    memory = memory_module.CrossEpisodeMemory.__new__(
        memory_module.CrossEpisodeMemory
    )
    memory.base_dir = str(tmp_path)
    memory.eval_llm_model = "qwen3-32b"
    memory.eval_max_tokens = 12000
    memory.current_episode_number = 0
    memory.step_summaries = []
    memory.step_context_cache = []
    memory.episodes_path = str(tmp_path / "episodes.jsonl")
    memory.load_episodes = Mock(return_value=[])
    memory._store_step_in_vector_db = Mock()
    memory._append_jsonl = Mock()
    memory._save_vector_database = Mock()
    history_entry = {
        "state": "A detailed library state with enough stable anchor tokens.",
        "action": "give card id",
        "reward": 5,
        "score": 5,
        "unapproved_replay_field": "must not persist",
        **M4_FIELDS,
    }
    evaluator_result = (
        [7.0],
        ["The action made verified progress."],
        {
            "source": "llm_reflective",
            "valid_steps": 1,
            "fallback_reason": None,
        },
    )

    with patch.object(
        memory_module,
        "evaluate_step_scores_with_llm",
        return_value=evaluator_result,
    ):
        memory.add_episode(
            game_history=[history_entry],
            state="The key appears.",
            final_score=5,
            success=False,
        )

    episode = memory._append_jsonl.call_args.args[1]
    persisted = episode["steps"][0]
    for field, value in M4_FIELDS.items():
        assert persisted[field] == value
    assert "unapproved_replay_field" not in persisted
