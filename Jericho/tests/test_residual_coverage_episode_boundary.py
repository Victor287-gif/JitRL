import json
from types import SimpleNamespace
from unittest.mock import patch

from src import cross_episode_memory as memory_module
from src.jitrl_agent import JitRLAgent
from src.residual_coverage import ResidualCoverageMemory


def test_end_episode_rebuilds_archive_after_reflective_episode(tmp_path):
    cross_memory = memory_module.CrossEpisodeMemory.__new__(
        memory_module.CrossEpisodeMemory
    )
    cross_memory.eval_llm_model = "qwen3-32b"
    cross_memory.eval_max_tokens = 12000
    cross_memory.current_episode_number = 0
    cross_memory.base_dir = str(tmp_path)
    cross_memory.episodes_path = str(tmp_path / "episodes.jsonl")
    cross_memory.step_summaries = []
    cross_memory.step_context_cache = []
    cross_memory._store_step_in_vector_db = lambda *args, **kwargs: None
    cross_memory._save_vector_database = lambda: None

    archive_path = tmp_path / "achievement_archive.json"
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.args = SimpleNamespace(gamma=0.5)
    agent.game_history = [
        {
            "state": "Lobby circulation attendant",
            "action": "give card id",
            "full_response": "Give the attendant the ID card.",
            "reward": 5,
            "score": 5,
            "residual_memory_enabled": True,
            "completed_achievement_ids": ["live-key"],
            "unknown_reward_event": True,
            "completed_achievement_id": "live-key",
        }
    ]
    agent.cross_mem = cross_memory
    agent.enable_cross_mem = True
    agent.update_guiding_prompt = False
    agent.use_history_prompt = True
    agent.guiding_prompt = "Explore."
    agent.residual_coverage_memory = True
    agent.residual_kappa = 1.0
    agent.residual_no_progress_horizon = 8
    agent.residual_archive_path = str(archive_path)
    agent.residual_memory = ResidualCoverageMemory()

    evaluator_diagnostic = {
        "source": "llm_reflective",
        "valid_steps": 1,
        "fallback_reason": None,
    }
    with patch.object(
        memory_module,
        "evaluate_step_scores_with_llm",
        return_value=([5], ["The card earns the rare-room key."],
                      evaluator_diagnostic),
    ):
        agent.end_episode("The attendant hands over a key.", 5)

    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    assert len(archive["achievements"]) == 1
    assert archive["achievements"][0]["successful_actions"] == {
        "give card id": 1
    }
    assert len(agent.residual_memory.achievements) == 1
