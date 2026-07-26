from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.jitrl_agent import JitRLAgent


def bare_agent(enabled=False, replay=None):
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.verified_reward_suffix_replay = enabled
    agent.verified_replay = replay
    agent.game_history = []
    agent._last_replay_diagnostic = {}
    return agent


def replay_record():
    return SimpleNamespace(
        action="give card id",
        record_id="r1",
        reward_event_id="key",
        source_episode_index=3,
        source_final_score=21,
        distance_to_reward=0,
        reward=5,
        next_state_key="the attendant gives you a key",
    )


def test_m4_disabled_preserves_m1_action():
    agent = bare_agent(enabled=False)

    action = agent._apply_verified_replay(
        state="Lobby",
        base_action="west",
        info={"valid": ["west"]},
    )

    assert action == "west"
    assert agent._last_replay_diagnostic["verified_replay_enabled"] is False


def test_verified_replay_overrides_only_with_valid_record():
    record = replay_record()
    replay = Mock()
    replay.verify_pending_state.return_value = {
        "verified": None,
        "record_id": None,
    }
    replay.recommend.return_value = record
    replay.diagnostic_snapshot.return_value = {
        "replay_applied": True,
        "replay_record_id": "r1",
    }
    agent = bare_agent(enabled=True, replay=replay)

    action = agent._apply_verified_replay(
        state="Lobby circulation attendant at the wooden desk.",
        base_action="west",
        info={
            "valid": ["west", "give card id"],
            "inv": "a library card",
        },
    )

    assert action == "give card id"
    replay.recommend.assert_called_once_with(
        "Lobby circulation attendant at the wooden desk.",
        ["west", "give card id"],
    )
    replay.mark_applied.assert_called_once_with(
        record,
        base_action="west",
    )
    assert agent._last_replay_diagnostic["base_action"] == "west"
    assert agent._last_replay_diagnostic["replay_inventory"] == (
        "a library card"
    )
    assert agent._last_replay_diagnostic["replay_valid_actions"] == [
        "west",
        "give card id",
    ]


def test_transition_verification_is_written_to_previous_action():
    replay = Mock()
    replay.verify_pending_state.return_value = {
        "verified": False,
        "record_id": "r-old",
        "block_reason": "next_state_mismatch",
    }
    replay.recommend.return_value = None
    replay.diagnostic_snapshot.return_value = {
        "replay_applied": False,
        "replay_record_id": None,
    }
    agent = bare_agent(enabled=True, replay=replay)
    agent.game_history = [{"state": "old", "action": "west"}]

    action = agent._apply_verified_replay(
        state="A different room",
        base_action="look",
        info={"valid": ["look"]},
    )

    assert action == "look"
    assert agent.game_history[-1]["replay_transition_verified"] is False
    assert agent.game_history[-1]["replay_block_reason"] == (
        "next_state_mismatch"
    )


def test_reward_update_observes_delta_and_merges_event_diagnostics():
    replay = Mock()
    replay.observe_outcome.return_value = {
        "event_completed": True,
        "event_blocked": False,
        "block_reason": None,
    }
    replay.diagnostic_snapshot.return_value = {
        "replay_event_completed": True,
        "replay_event_blocked": False,
    }
    agent = bare_agent(enabled=True, replay=replay)
    agent.enable_cross_mem = True
    agent._recent_scores = []
    agent.game_history = [
        {
            "state": "the technician room",
            "action": "examine printers",
        }
    ]

    agent.update_game_history_reward(reward=5, score=5)

    replay.observe_outcome.assert_called_once_with(
        state="the technician room",
        action="examine printers",
        delta_score=5,
    )
    assert agent.game_history[-1]["replay_event_completed"] is True


def test_constructor_rebuilds_separate_cache_from_persisted_episodes(
    tmp_path,
):
    cross_mem = Mock()
    cross_mem.load_episodes.return_value = [{"steps": []}]
    replay = Mock()
    args = SimpleNamespace(
        enable_cross_mem=True,
        update_guiding_prompt=False,
        output_path=str(tmp_path),
        game_name="library",
        llm_model="qwen3-32b",
        eval_llm_model="qwen3-32b",
        eval_max_tokens=12000,
        agent_type="jitrl",
        gamma=0.5,
        verified_reward_suffix_replay=True,
        verified_replay_horizon=12,
        verified_replay_min_state_tokens=8,
    )

    with (
        patch(
            "src.jitrl_agent.CrossEpisodeMemory",
            return_value=cross_mem,
        ),
        patch(
            "src.jitrl_agent.VerifiedRewardSuffixReplay.from_episodes",
            return_value=replay,
        ) as compile_replay,
    ):
        agent = JitRLAgent(args)

    compile_replay.assert_called_once_with(
        [{"steps": []}],
        reward_horizon=12,
        min_state_tokens=8,
    )
    replay.save.assert_called_once()
    assert agent.verified_replay is replay
    assert str(agent.verified_replay_cache_path).endswith(
        "verified_reward_suffix_cache.json"
    )
