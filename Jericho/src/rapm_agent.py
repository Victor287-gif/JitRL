from .jitrl_agent import JitRLAgent
from .reward_anchored_procedural_memory import RewardAnchoredProceduralMemory


class RapmJitRLAgent(JitRLAgent):
    """JitRL adapter that adds a prompt-only procedural memory hint."""

    def __init__(self, args, guiding_prompt: str = None):
        super().__init__(args, guiding_prompt=guiding_prompt)
        self.rapm = RewardAnchoredProceduralMemory()

    def start_episode(self):
        super().start_episode()
        if self.cross_mem is not None:
            self.rapm.refresh(self.cross_mem.load_episodes())
        if self.rapm.anchors:
            print(
                f"[RAPM] refreshed elite_score={self.rapm.elite_score:g} "
                f"anchors={len(self.rapm.anchors)}"
            )

    def get_prompts(self, state_node, info=None):
        sys_prompt, user_prompt, memory_text = super().get_prompts(
            state_node, info=info
        )
        hint = self.rapm.build_hint(self.game_history)
        rapm_text = self.rapm.format_hint(hint)
        if not rapm_text:
            return sys_prompt, user_prompt, memory_text

        print(
            f"[RAPM] elite_score={hint['elite_score']:g} "
            f"next_anchor={hint['matched_anchors'] + 1} "
            f"matched={hint['matched_anchors']}/{hint['total_anchors']}"
        )
        return (
            sys_prompt,
            f"{user_prompt}\n\n{rapm_text}",
            memory_text,
        )
