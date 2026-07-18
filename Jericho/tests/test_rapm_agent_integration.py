import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch


helpers = types.ModuleType("src.openai_helpers")
helpers.chat_completion_with_retries = lambda *args, **kwargs: None
helpers.claude_completion_with_retries = lambda *args, **kwargs: None
helpers.get_embedding_with_retries = lambda *args, **kwargs: None
sys.modules.setdefault("src.openai_helpers", helpers)

from src import jitrl_agent as base_agent_module
from src.rapm_agent import RapmJitRLAgent


def make_args():
    return SimpleNamespace(
        enable_cross_mem=True,
        update_guiding_prompt=False,
        exploration_rate=0.65,
        exploration_alpha=5.0,
        use_history_prompt=True,
        output_path="output/rapm-test",
        game_name="library",
        llm_model="qwen3-32b",
        eval_llm_model="qwen3-32b",
        eval_max_tokens=12000,
        agent_type="jitrl",
        gamma=0.5,
        use_valid_actions=False,
        confidence_mode="verbalized",
        top_actions=3,
        max_memory=20,
        retrieval_top_k=10,
        retrieval_threshold=0.95,
    )


def elite_episode():
    return {
        "final_score": 5,
        "num_steps": 1,
        "steps": [
            {
                "step_num": 0,
                "state": "A useful room.",
                "action": "take key",
                "delta_score": 5,
            }
        ],
    }


class RapmAgentIntegrationTests(unittest.TestCase):
    def test_base_agent_prompt_remains_unchanged(self):
        with patch.object(base_agent_module, "CrossEpisodeMemory"):
            agent = base_agent_module.JitRLAgent(make_args())

        _system, user, memory_text = agent.get_prompts(
            SimpleNamespace(state="Lobby"), info={}
        )

        self.assertNotIn("RAPM PROCEDURAL MEMORY", user)
        self.assertNotIn("RAPM PROCEDURAL MEMORY", memory_text)

    def test_adapter_start_episode_refreshes_current_run_episodes(self):
        stored = [elite_episode()]
        with patch.object(
            base_agent_module, "CrossEpisodeMemory"
        ) as memory_class:
            memory_class.return_value.load_episodes.return_value = stored
            agent = RapmJitRLAgent(make_args())
            with patch.object(agent.rapm, "refresh") as refresh:
                agent.start_episode()

        refresh.assert_called_once_with(stored)

    def test_adapter_adds_hint_without_changing_vector_memory_text(self):
        with patch.object(
            base_agent_module, "CrossEpisodeMemory"
        ) as memory_class:
            memory_class.return_value.load_episodes.return_value = [
                elite_episode()
            ]
            agent = RapmJitRLAgent(make_args())
            agent.start_episode()

        _system, user, memory_text = agent.get_prompts(
            SimpleNamespace(state="Lobby"), info={}
        )

        self.assertIn("RAPM PROCEDURAL MEMORY", user)
        self.assertNotIn("RAPM PROCEDURAL MEMORY", memory_text)

    def test_adapter_without_prior_anchors_preserves_prompt(self):
        with patch.object(
            base_agent_module, "CrossEpisodeMemory"
        ) as memory_class:
            memory_class.return_value.load_episodes.return_value = []
            agent = RapmJitRLAgent(make_args())
            agent.start_episode()

        _system, user, memory_text = agent.get_prompts(
            SimpleNamespace(state="Lobby"), info={}
        )

        self.assertNotIn("RAPM PROCEDURAL MEMORY", user)
        self.assertNotIn("RAPM PROCEDURAL MEMORY", memory_text)


if __name__ == "__main__":
    unittest.main()
