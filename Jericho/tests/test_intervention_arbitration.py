from types import SimpleNamespace
from unittest.mock import patch

from src.jitrl_agent import JitRLAgent


def _agent(gate_enabled=True):
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.intervention_utility_gate = gate_enabled
    agent.utility_kappa = 1.0
    agent.utility_prior_variance = 25.0
    agent.utility_z = 1.0
    agent.args = SimpleNamespace(retrieval_threshold=0.95)
    agent.game_history = []
    return agent


def _diagnostic(decision):
    return {
        "gate_decision": decision,
        "utility_raw": -10.0 if decision == "reject_memory" else 10.0,
        "utility_mean": -5.0 if decision == "reject_memory" else 5.0,
        "utility_se": 2.0,
        "utility_lcb": -7.0 if decision == "reject_memory" else 3.0,
        "utility_ucb": -3.0 if decision == "reject_memory" else 7.0,
        "matched_base_episodes": [1],
        "matched_memory_episodes": [2],
        "utility_match_threshold": 0.95,
    }


def test_gate_disabled_preserves_m1_action_without_estimation():
    agent = _agent(gate_enabled=False)

    selected, diagnostic = agent._arbitrate_memory_action(
        "go west", "open case", []
    )

    assert selected == "open case"
    assert diagnostic["gate_decision"] == "gate_disabled"
    assert diagnostic["memory_intervened"] is True


def test_action_agreement_skips_intervention_estimation():
    agent = _agent()

    selected, diagnostic = agent._arbitrate_memory_action(
        "open case", "open case", []
    )

    assert selected == "open case"
    assert diagnostic["gate_decision"] == "no_disagreement"
    assert diagnostic["memory_intervened"] is False


def test_negative_intervention_utility_restores_base_action():
    agent = _agent()
    rejected = _diagnostic("reject_memory")

    with patch(
        "src.jitrl_agent.estimate_intervention_utility",
        return_value=rejected,
    ):
        selected, diagnostic = agent._arbitrate_memory_action(
            "go west", "open case", []
        )

    assert selected == "go west"
    assert diagnostic["gate_decision"] == "reject_memory"
    assert diagnostic["memory_intervened"] is True


def test_positive_or_uncertain_utility_preserves_m1_action():
    agent = _agent()
    for decision in ("accept_memory", "fallback_m1"):
        with patch(
            "src.jitrl_agent.estimate_intervention_utility",
            return_value=_diagnostic(decision),
        ):
            selected, diagnostic = agent._arbitrate_memory_action(
                "go west", "open case", []
            )

        assert selected == "open case"
        assert diagnostic["gate_decision"] == decision
