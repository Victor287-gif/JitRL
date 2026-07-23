import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.jitrl_agent import JitRLAgent


def _response():
    payload = {
        "progress_analysis": "testing",
        "next_objective": "continue",
        "reasoning1": "base choice",
        "option1": "go west",
        "confidence1": 80,
        "reasoning2": "alternative",
        "option2": "open case",
        "confidence2": 20,
        "best_action": 1,
    }
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload)),
                logprobs=None,
            )
        ]
    )


def test_generate_action_records_base_memory_and_executed_actions():
    agent = JitRLAgent.__new__(JitRLAgent)
    agent.args = SimpleNamespace(
        confidence_mode="verbalized",
        top_actions=2,
        llm_model="test-model",
        llm_temperature=0.0,
        retrieval_top_k=10,
        retrieval_threshold=0.95,
    )
    agent.game_history = []
    agent.get_prompts = Mock(return_value=("system", "user", "memory"))
    retrieved = [(0.99, 1.0, {"action": "open case"})]
    agent.update_scores = Mock(
        return_value=(
            {
                1: {"action": "go west", "corrected_logprob": 0.1},
                2: {"action": "open case", "corrected_logprob": 0.9},
            },
            retrieved,
        )
    )
    diagnostic = {
        "gate_decision": "reject_memory",
        "memory_intervened": True,
        "utility_raw": -2.0,
    }
    agent._arbitrate_memory_action = Mock(
        return_value=("go west", diagnostic)
    )

    with patch(
        "src.jitrl_agent.chat_completion_with_retries",
        return_value=_response(),
    ):
        action, _ = agent.generate_action(
            SimpleNamespace(state="library"),
            info={"score": 7},
        )

    assert action == "go west"
    agent.update_scores.assert_called_once()
    assert agent.update_scores.call_args.kwargs["return_retrieval"] is True
    agent._arbitrate_memory_action.assert_called_once_with(
        "go west", "open case", retrieved
    )
    assert agent.game_history[-1]["base_action"] == "go west"
    assert agent.game_history[-1]["memory_action"] == "open case"
    assert agent.game_history[-1]["executed_action"] == "go west"
    assert agent.game_history[-1]["score_before_action"] == 7
    assert agent.game_history[-1]["gate_decision"] == "reject_memory"
