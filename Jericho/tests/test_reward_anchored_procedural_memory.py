import unittest

from src.reward_anchored_procedural_memory import RewardAnchoredProceduralMemory


def episode(score, steps):
    return {
        "final_score": score,
        "num_steps": len(steps),
        "steps": steps,
    }


class RewardAnchoredProceduralMemoryTests(unittest.TestCase):
    def test_extracts_only_positive_environment_anchors_and_ordered_bridge(self):
        memory = RewardAnchoredProceduralMemory(max_bridge_actions=2)
        memory.refresh(
            [
                episode(
                    7,
                    [
                        {
                            "state": "start",
                            "action": "north",
                            "delta_score": 0,
                            "llm_step_score": 9,
                        },
                        {
                            "state": "hall",
                            "action": "open door",
                            "delta_score": 0,
                        },
                        {
                            "state": "vault",
                            "action": "take key",
                            "delta_score": 2,
                            "step_summary": "Reached the vault.",
                        },
                        {
                            "state": "stacks",
                            "action": "take book",
                            "delta_score": 5,
                        },
                    ],
                )
            ]
        )

        self.assertEqual(
            [anchor["action"] for anchor in memory.anchors],
            ["take key", "take book"],
        )
        self.assertEqual(
            memory.anchors[0]["bridge_actions"], ["open door", "take key"]
        )
        self.assertEqual(memory.anchors[1]["bridge_actions"], ["take book"])
        self.assertEqual(memory.anchors[0]["state_cue"], "Reached the vault.")

    def test_selects_highest_score_then_shorter_episode(self):
        memory = RewardAnchoredProceduralMemory()
        long_episode = episode(
            9,
            [
                {"action": "wait", "delta_score": 0},
                {"action": "take key", "delta_score": 2},
            ],
        )
        short_episode = episode(
            9, [{"action": "take book", "delta_score": 5}]
        )

        memory.refresh(
            [
                episode(8, [{"action": "open door", "delta_score": 1}]),
                long_episode,
                short_episode,
            ]
        )

        self.assertEqual(memory.elite_score, 9.0)
        self.assertEqual(
            [anchor["action"] for anchor in memory.anchors], ["take book"]
        )

    def test_matches_reward_actions_as_ordered_prefix_and_returns_next_anchor(self):
        memory = RewardAnchoredProceduralMemory()
        memory.refresh(
            [
                episode(
                    7,
                    [
                        {"action": "take key", "delta_score": 2},
                        {"action": "open door", "delta_score": 0},
                        {"action": "take book", "delta_score": 5},
                    ],
                )
            ]
        )

        hint = memory.build_hint(
            [
                {"action": "take coin", "reward": 1},
                {"action": "take key", "reward": 2},
            ]
        )

        self.assertEqual(hint["matched_anchors"], 1)
        self.assertEqual(hint["total_anchors"], 2)
        self.assertEqual(hint["next_anchor"]["action"], "take book")

    def test_returns_none_without_valid_procedure_or_after_completion(self):
        memory = RewardAnchoredProceduralMemory()
        self.assertIsNone(memory.build_hint([]))

        memory.refresh(
            [episode(2, [{"action": "take key", "delta_score": 2}])]
        )

        self.assertIsNone(
            memory.build_hint([{"action": "take key", "reward": 2}])
        )

    def test_format_is_bounded_and_reinforces_valid_action_constraint(self):
        memory = RewardAnchoredProceduralMemory(state_cue_limit=20)
        memory.refresh(
            [
                episode(
                    2,
                    [
                        {
                            "state": "x" * 80,
                            "action": "take key",
                            "delta_score": 2,
                        }
                    ],
                )
            ]
        )

        text = memory.format_hint(memory.build_hint([]))

        self.assertIn("RAPM PROCEDURAL MEMORY", text)
        self.assertIn("REFERENCE ACTIONS", text)
        self.assertNotIn("x" * 21, text)


if __name__ == "__main__":
    unittest.main()
