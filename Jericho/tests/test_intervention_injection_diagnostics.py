from types import SimpleNamespace

from src.jitrl_agent import JitRLAgent


def test_update_scores_marks_retrieved_action_injection_without_score_drift():
    retrieved = [
        (0.99, 4.0, {"action": "open case", "discounted_reward": 4.0}),
        (0.98, 0.0, {"action": "go west", "discounted_reward": 0.0}),
    ]
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.paper_faithful_policy = True
    agent.confidence_advantage = True
    agent.confidence_prior_strength = 1.0
    agent.policy_beta = 1.0
    agent.exploration_rate = 0.65
    agent.exploration_alpha = 5.0
    agent.enable_cross_mem = False
    agent.game_history = []
    agent.cross_mem = SimpleNamespace(retrieve_similar=lambda **_: retrieved)
    options = {
        1: {
            "action": "go west",
            "logprob": -0.2,
            "normalized_prob": 0.8,
        }
    }

    updated = agent.update_scores(
        SimpleNamespace(state="library"),
        options,
        k=10,
        r=0.95,
        memory_text="",
        info={},
    )
    injected = next(
        option for option in updated.values()
        if option["action"] == "open case"
    )

    assert injected["memory_action_was_injected"] is True
    assert injected["base_logit"] == 0.0
    assert injected["normalized_prob"] == 0
