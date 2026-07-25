from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.jitrl_agent import JitRLAgent


def bare_agent(*, enabled):
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.residual_coverage_memory = enabled
    agent.residual_memory = None
    return agent


def scoring_agent(retrieved, residual_memory=None):
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.paper_faithful_policy = True
    agent.policy_beta = 1.0
    agent.confidence_advantage = True
    agent.confidence_prior_strength = 1.0
    agent.exploration_rate = 0.65
    agent.exploration_alpha = 5.0
    agent.enable_cross_mem = True
    agent.game_history = []
    agent.cross_mem = SimpleNamespace(
        retrieve_similar=lambda **_: retrieved,
        current_episode_number=1,
    )
    agent.residual_coverage_memory = residual_memory is not None
    agent.residual_memory = residual_memory
    return agent


def test_m3_disabled_keeps_retrieved_returns_unchanged():
    agent = bare_agent(enabled=False)
    retrieved = [
        (0.99, 4.0, {"action": "west", "discounted_reward": 4.0})
    ]

    assert agent._condition_retrieval_for_residual_target(retrieved) is retrieved


def test_active_target_is_added_to_existing_prompt():
    memory = Mock()
    memory.format_target_prompt.return_value = (
        "\n[RESIDUAL TARGET]\n"
        "Goal: obtain rare-room key\n"
        "Use currently valid actions.\n"
    )
    agent = bare_agent(enabled=True)
    agent.residual_memory = memory

    prompt = agent._residual_target_prompt()

    assert "[RESIDUAL TARGET]" in prompt
    assert "obtain rare-room key" in prompt
    assert "currently valid actions" in prompt


def test_update_scores_uses_target_conditioned_returns():
    retrieved = [
        (
            0.99,
            100.0,
            {
                "action": "give card id",
                "discounted_reward": 100.0,
            },
        ),
        (
            0.98,
            100.0,
            {"action": "west", "discounted_reward": 100.0},
        ),
    ]
    memory = Mock()
    memory.current_target_id = "key"
    memory.condition_retrieval.return_value = [
        (
            0.99,
            5.0,
            {
                "action": "give card id",
                "discounted_reward": 5.0,
                "target_conditioned_return": 5.0,
            },
        ),
        (
            0.98,
            0.0,
            {
                "action": "west",
                "discounted_reward": 0.0,
                "target_conditioned_return": 0.0,
            },
        ),
    ]
    agent = scoring_agent(retrieved, residual_memory=memory)

    updated = agent.update_scores(
        state_node=SimpleNamespace(state="Lobby"),
        options_with_logits={
            1: {
                "action": "give card id",
                "logprob": -1.0,
                "normalized_prob": 0.3,
            },
            2: {
                "action": "west",
                "logprob": -0.5,
                "normalized_prob": 0.6,
            },
        },
        k=10,
        r=0.95,
        memory_text="",
        info={"score": 0},
    )

    memory.condition_retrieval.assert_called_once_with(retrieved, "key")
    assert updated[1]["target_conditioned_return"] == 5.0
    assert updated[2]["target_conditioned_return"] == 0.0
    assert updated[1]["corrected_logprob"] > updated[2]["corrected_logprob"]


def test_get_prompts_appends_residual_target_without_extra_llm_call():
    args = SimpleNamespace(
        use_valid_actions=True,
        llm_model="qwen3-32b",
        confidence_mode="verbalized",
        top_actions=3,
    )
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.args = args
    agent.game_history = []
    agent.guiding_prompt = "Explore."
    agent.residual_coverage_memory = True
    agent.residual_memory = Mock()
    agent.residual_memory.select_target.return_value = object()
    agent.residual_memory.format_target_prompt.return_value = (
        "\n[RESIDUAL TARGET]\nGoal: obtain key\n"
    )

    _, user_prompt, _ = agent.get_prompts(
        SimpleNamespace(state="Lobby"),
        info={
            "valid": ["give card id", "west", "north"],
            "inv": "an ID card",
            "score": 0,
        },
    )

    assert "[RESIDUAL TARGET]" in user_prompt
    assert "Goal: obtain key" in user_prompt
    agent.residual_memory.select_target.assert_called_once()


def test_reward_update_extinguishes_target_and_persists_snapshot():
    memory = Mock()
    memory.observe_reward.return_value = {
        "target_completed_this_step": True,
        "unknown_reward_event": False,
        "completed_achievement_id": "key",
    }
    memory.diagnostic_snapshot.return_value = {
        "residual_memory_enabled": True,
        "completed_achievement_ids": ["key"],
        "target_achievement_id": None,
        "target_reward": None,
        "target_priority": None,
        "target_support": 0,
        "target_timeout_count": 0,
    }
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.enable_cross_mem = True
    agent.residual_coverage_memory = True
    agent.residual_memory = memory
    agent.game_history = [
        {
            "state": "Lobby circulation attendant",
            "action": "give card id",
        }
    ]
    agent._recent_scores = []

    agent.update_game_history_reward(5, 5)

    memory.observe_reward.assert_called_once_with(
        state="Lobby circulation attendant",
        action="give card id",
        delta_score=5,
        step_index=0,
    )
    row = agent.game_history[-1]
    assert row["target_completed_this_step"] is True
    assert row["completed_achievement_ids"] == ["key"]


def test_zero_reward_advances_target_timeout():
    memory = Mock()
    memory.observe_no_progress.return_value = True
    memory.diagnostic_snapshot.return_value = {
        "residual_memory_enabled": True,
        "completed_achievement_ids": [],
        "target_achievement_id": None,
        "target_reward": None,
        "target_priority": None,
        "target_support": 0,
        "target_timeout_count": 1,
    }
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.enable_cross_mem = True
    agent.residual_coverage_memory = True
    agent.residual_memory = memory
    agent.game_history = [{"state": "Stacks", "action": "north"}]
    agent._recent_scores = []

    agent.update_game_history_reward(0, 0)

    memory.observe_no_progress.assert_called_once()
    assert agent.game_history[-1]["target_decision"] == "target_timeout"


def test_constructor_defaults_m3_off_without_changing_m1():
    with patch("src.jitrl_agent.CrossEpisodeMemory") as memory_class:
        agent = JitRLAgent(
            SimpleNamespace(
                enable_cross_mem=False,
                paper_faithful_policy=True,
                policy_beta=1.0,
            )
        )

    memory_class.assert_not_called()
    assert agent.residual_coverage_memory is False
    assert agent.residual_memory is None
