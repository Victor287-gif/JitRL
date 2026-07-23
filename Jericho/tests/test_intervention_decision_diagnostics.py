from src.jitrl_agent import JitRLAgent


def test_decision_diagnostic_exposes_zero_logit_injection():
    agent = JitRLAgent.__new__(JitRLAgent)
    updated = {
        1: {
            "action": "go west",
            "base_logit": -0.2,
            "corrected_logprob": -0.7,
            "normalized_prob": 0.8,
            "memory_action_was_injected": False,
        },
        2: {
            "action": "open case",
            "base_logit": 0.0,
            "corrected_logprob": 0.5,
            "normalized_prob": 0,
            "memory_action_was_injected": True,
        },
    }

    diagnostic = agent._build_decision_diagnostic(
        base_action="go west",
        memory_action="open case",
        executed_action="open case",
        updated_options=updated,
        info={"score": 7},
        utility_diagnostic={"gate_decision": "fallback_m1"},
    )

    assert diagnostic["base_score"] == -0.2
    assert diagnostic["memory_corrected_score"] == 0.5
    assert diagnostic["memory_action_base_logit"] == 0.0
    assert diagnostic["memory_action_normalized_prob"] == 0
    assert diagnostic["memory_action_was_injected"] is True
    assert diagnostic["memory_action_won_due_to_zero_logit"] is True
    assert diagnostic["score_before_action"] == 7
