from types import SimpleNamespace

from src.jitrl_agent import JitRLAgent


def _agent_with_retrieval(rows):
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.paper_faithful_policy = True
    agent.confidence_advantage = True
    agent.confidence_prior_strength = 1.0
    agent.policy_beta = 1.0
    agent.exploration_rate = 0.65
    agent.exploration_alpha = 5.0
    agent.enable_cross_mem = False
    agent.game_history = []
    agent.cross_mem = SimpleNamespace(retrieve_similar=lambda **_: rows)
    return agent


def test_update_scores_can_return_retrieval_without_changing_m1_scores():
    retrieved = [
        (
            0.99,
            4.0,
            {"action": "good", "discounted_reward": 4.0},
        ),
        (
            0.98,
            0.0,
            {"action": "bad", "discounted_reward": 0.0},
        ),
    ]
    state_node = SimpleNamespace(state="library")
    options = {
        1: {"action": "good", "normalized_prob": 0.5},
        2: {"action": "bad", "normalized_prob": 0.5},
    }
    agent = _agent_with_retrieval(retrieved)

    plain = agent.update_scores(
        state_node, {key: value.copy() for key, value in options.items()},
        10, 0.95, "",
    )
    with_context, rows = agent.update_scores(
        state_node, {key: value.copy() for key, value in options.items()},
        10, 0.95, "", return_retrieval=True,
    )

    assert with_context == plain
    assert rows == retrieved


def test_return_retrieval_preserves_empty_memory_behavior():
    agent = _agent_with_retrieval([])

    updated, rows = agent.update_scores(
        SimpleNamespace(state="library"),
        {1: {"action": "look", "normalized_prob": 1.0}},
        10,
        0.95,
        "",
        return_retrieval=True,
    )

    assert updated == {}
    assert rows == []
