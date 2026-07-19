import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.jitrl_agent import JitRLAgent


class PaperFaithfulPolicyTests(unittest.TestCase):
    def test_exploration_lambda_is_used_as_fixed_probability(self):
        agent = JitRLAgent.__new__(JitRLAgent)
        agent.paper_faithful_policy = True
        agent.exploration_rate = 0.65

        probability = agent.calculate_exploration_probability(
            nearest_trajectories=[],
            action_rewards={"take book": [10.0, 10.0]},
        )

        self.assertEqual(probability, 0.65)

    def test_state_baseline_and_advantage_normalization_follow_paper_equations(self):
        retrieved = [
            (0.99, 4.0, {"action": "known good", "discounted_reward": 4.0}),
            (0.98, 2.0, {"action": "known good", "discounted_reward": 2.0}),
            (0.97, 0.0, {"action": "known bad", "discounted_reward": 0.0}),
        ]
        agent = JitRLAgent.__new__(JitRLAgent)
        agent.paper_faithful_policy = True
        agent.exploration_rate = 0.65
        agent.exploration_alpha = 5.0
        agent.enable_cross_mem = False
        agent.game_history = []
        agent.cross_mem = SimpleNamespace(
            retrieve_similar=lambda **_: retrieved,
        )
        options = {
            1: {"action": "known good", "normalized_prob": 0.5},
            2: {"action": "known bad", "normalized_prob": 0.5},
            3: {"action": "unseen", "normalized_prob": 0.5},
        }

        with patch("src.jitrl_agent.random.random", return_value=0.9):
            updated = agent.update_scores(
                state_node=SimpleNamespace(state="library"),
                options_with_logits=options,
                k=10,
                r=0.95,
                memory_text="",
                info={},
            )

        self.assertEqual(updated[1]["raw_advantage"], 1.0)
        self.assertEqual(updated[2]["raw_advantage"], -2.0)
        self.assertEqual(updated[3]["raw_advantage"], -2.0)
        self.assertEqual(updated[1]["normalized_advantage"], 0.5)
        self.assertEqual(updated[2]["normalized_advantage"], -1.0)
        self.assertEqual(updated[3]["normalized_advantage"], -1.0)

    def test_policy_update_adds_advantage_to_raw_logprob(self):
        retrieved = [
            (0.99, 2.0, {"action": "good", "discounted_reward": 2.0}),
            (0.98, 0.0, {"action": "bad", "discounted_reward": 0.0}),
        ]
        agent = JitRLAgent.__new__(JitRLAgent)
        agent.paper_faithful_policy = True
        agent.exploration_rate = 0.65
        agent.exploration_alpha = 5.0
        agent.enable_cross_mem = False
        agent.game_history = []
        agent.cross_mem = SimpleNamespace(
            retrieve_similar=lambda **_: retrieved,
        )
        options = {
            1: {
                "action": "good",
                "logprob": -2.0,
                "normalized_prob": 0.1353352832,
            },
            2: {
                "action": "bad",
                "logprob": -0.5,
                "normalized_prob": 0.6065306597,
            },
        }

        updated = agent.update_scores(
            state_node=SimpleNamespace(state="library"),
            options_with_logits=options,
            k=10,
            r=0.95,
            memory_text="",
            info={},
        )

        self.assertEqual(updated[1]["corrected_logprob"], -1.0)
        self.assertEqual(updated[2]["corrected_logprob"], -1.5)

    def test_agent_reads_explicit_paper_policy_configuration(self):
        agent = JitRLAgent(
            SimpleNamespace(
                enable_cross_mem=False,
                paper_faithful_policy=True,
                policy_beta=0.75,
            )
        )

        self.assertTrue(getattr(agent, "paper_faithful_policy", False))
        self.assertEqual(getattr(agent, "policy_beta", None), 0.75)

    def test_m1_shrinks_known_action_advantages_by_support(self):
        retrieved = [
            (0.99, 4.0, {"action": "rare good", "discounted_reward": 4.0}),
            (0.98, 0.0, {"action": "common bad", "discounted_reward": 0.0}),
            (0.97, 0.0, {"action": "common bad", "discounted_reward": 0.0}),
            (0.96, 0.0, {"action": "common bad", "discounted_reward": 0.0}),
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
        agent.cross_mem = SimpleNamespace(
            retrieve_similar=lambda **_: retrieved,
        )
        options = {
            1: {"action": "rare good", "normalized_prob": 0.5},
            2: {"action": "common bad", "normalized_prob": 0.5},
        }

        updated = agent.update_scores(
            state_node=SimpleNamespace(state="library"),
            options_with_logits=options,
            k=10,
            r=0.95,
            memory_text="",
            info={},
        )

        self.assertEqual(updated[1].get("memory_support"), 1)
        self.assertEqual(updated[1].get("confidence_weight"), 0.5)
        self.assertEqual(updated[1]["normalized_advantage"], 0.5)
        self.assertEqual(updated[2].get("memory_support"), 3)
        self.assertEqual(updated[2].get("confidence_weight"), 0.75)
        self.assertEqual(updated[2]["normalized_advantage"], -0.25)


if __name__ == "__main__":
    unittest.main()
