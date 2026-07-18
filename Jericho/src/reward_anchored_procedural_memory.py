from typing import Any, Dict, List, Optional


class RewardAnchoredProceduralMemory:
    """Track the next positive-reward landmark from the best prior episode."""

    def __init__(
        self, max_bridge_actions: int = 8, state_cue_limit: int = 400
    ):
        self.max_bridge_actions = max_bridge_actions
        self.state_cue_limit = state_cue_limit
        self.elite_score: Optional[float] = None
        self.anchors: List[Dict[str, Any]] = []

    @staticmethod
    def _number(value: Any) -> float:
        try:
            return float(value or 0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _normalize_action(action: Any) -> str:
        return " ".join(str(action or "").lower().split())

    def _state_cue(self, step: Dict[str, Any]) -> str:
        text = step.get("step_summary") or step.get("state") or ""
        return " ".join(str(text).split())[: self.state_cue_limit]

    def _extract_anchors(
        self, episode: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        anchors = []
        segment_actions: List[str] = []

        for step_index, step in enumerate(episode.get("steps", [])):
            action = " ".join(str(step.get("action") or "").split())
            if action:
                segment_actions.append(action)

            delta_score = self._number(step.get("delta_score", 0))
            if delta_score <= 0:
                continue

            anchors.append(
                {
                    "step_num": int(step.get("step_num", step_index)),
                    "action": action,
                    "delta_score": delta_score,
                    "state_cue": self._state_cue(step),
                    "bridge_actions": segment_actions[
                        -self.max_bridge_actions :
                    ],
                }
            )
            segment_actions = []

        return anchors

    def refresh(self, episodes: List[Dict[str, Any]]) -> None:
        candidates = []

        for episode_index, episode in enumerate(episodes or []):
            anchors = self._extract_anchors(episode)
            if not anchors:
                continue

            score = self._number(episode.get("final_score", 0))
            num_steps = int(
                episode.get("num_steps", len(episode.get("steps", [])))
            )
            candidates.append(
                (score, -num_steps, -episode_index, anchors)
            )

        if not candidates:
            self.elite_score = None
            self.anchors = []
            return

        score, _negative_steps, _negative_index, anchors = max(
            candidates, key=lambda item: item[:3]
        )
        self.elite_score = score
        self.anchors = anchors

    def _matched_prefix(self, game_history: List[Dict[str, Any]]) -> int:
        positive_actions = [
            self._normalize_action(step.get("action"))
            for step in game_history or []
            if self._number(
                step.get("delta_score", step.get("reward", 0))
            )
            > 0
        ]
        cursor = 0
        matched = 0

        for anchor in self.anchors:
            target = self._normalize_action(anchor.get("action"))
            while (
                cursor < len(positive_actions)
                and positive_actions[cursor] != target
            ):
                cursor += 1
            if cursor >= len(positive_actions):
                return matched
            cursor += 1
            matched += 1

        return matched

    def build_hint(
        self, game_history: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if not self.anchors:
            return None

        matched = self._matched_prefix(game_history)
        if matched >= len(self.anchors):
            return None

        return {
            "elite_score": self.elite_score,
            "matched_anchors": matched,
            "total_anchors": len(self.anchors),
            "next_anchor": self.anchors[matched],
        }

    def format_hint(self, hint: Optional[Dict[str, Any]]) -> str:
        if not hint:
            return ""

        anchor = hint["next_anchor"]
        bridge = " -> ".join(anchor["bridge_actions"])
        return (
            "[RAPM PROCEDURAL MEMORY]\n"
            f"Best prior episode score: {hint['elite_score']:g}\n"
            f"Completed reward anchors: "
            f"{hint['matched_anchors']}/{hint['total_anchors']}\n"
            f"Next reward anchor action: {anchor['action']} "
            f"(+{anchor['delta_score']:g})\n"
            f"State cue from the successful episode: "
            f"{anchor['state_cue']}\n"
            f"Successful bridge actions: {bridge}\n"
            "Use this only as a high-level procedural hint. The current "
            "state and REFERENCE ACTIONS take priority; never issue an "
            "unavailable action or repeat a failed action blindly."
        )
