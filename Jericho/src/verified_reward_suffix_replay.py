"""Conservative replay records compiled from evaluator-valid episodes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
import re


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "in",
    "is",
    "of",
    "on",
    "the",
    "to",
    "with",
}


def normalize_state(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def normalize_action(text: Any) -> str:
    return normalize_state(text)


def _stable_id(prefix: str, *parts: Any) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:16]}"


@dataclass
class ReplayRecord:
    record_id: str
    reward_event_id: str
    source_episode_index: int
    source_final_score: float
    source_step_index: int
    reward_step_index: int
    distance_to_reward: int
    reward: float
    state_key: str
    action: str
    next_state_key: str
    supporting_episode_ids: set[int] = field(default_factory=set)

    @property
    def support(self) -> int:
        return len(self.supporting_episode_ids)


class VerifiedRewardSuffixReplay:
    """Compile short state-action suffixes that led to positive reward."""

    def __init__(
        self,
        reward_horizon: int = 12,
        min_state_tokens: int = 8,
    ) -> None:
        self.reward_horizon = max(0, int(reward_horizon))
        self.min_state_tokens = max(1, int(min_state_tokens))
        self.records: list[ReplayRecord] = []
        self.valid_episode_count = 0
        self.invalid_episode_count = 0
        self._index: dict[str, list[ReplayRecord]] = {}

    @classmethod
    def from_episodes(
        cls,
        episodes: Iterable[dict[str, Any]] | None,
        reward_horizon: int = 12,
        min_state_tokens: int = 8,
    ) -> "VerifiedRewardSuffixReplay":
        replay = cls(reward_horizon, min_state_tokens)
        replay.rebuild(list(episodes or []))
        return replay

    def rebuild(self, episodes: Iterable[dict[str, Any]]) -> None:
        self.records = []
        self.valid_episode_count = 0
        self.invalid_episode_count = 0
        for episode_index, item in enumerate(episodes):
            if not self._valid_episode(item):
                self.invalid_episode_count += 1
                continue
            self.valid_episode_count += 1
            self._compile_episode(episode_index, item)
        self._merge_support()
        self._build_index()
        self.reset_episode()

    @staticmethod
    def _valid_episode(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        steps = item.get("steps")
        if not isinstance(steps, list) or not steps:
            return False
        return (
            item.get("step_score_source") == "llm_reflective"
            and item.get("evaluator_valid_steps") == len(steps)
            and item.get("evaluator_fallback_reason") is None
        )

    def _compile_episode(
        self,
        episode_index: int,
        item: dict[str, Any],
    ) -> None:
        steps = item["steps"]
        final_score = float(item.get("final_score", 0) or 0)
        for reward_step_index, reward_step in enumerate(steps):
            reward = reward_step.get("delta_score", 0)
            if not isinstance(reward, (int, float)) or reward <= 0:
                continue
            terminal_state_key = normalize_state(reward_step.get("state"))
            terminal_action = normalize_action(reward_step.get("action"))
            reward_event_id = _stable_id(
                "event",
                terminal_state_key,
                terminal_action,
                float(reward),
            )
            first_step = max(0, reward_step_index - self.reward_horizon)
            for source_step_index in range(first_step, reward_step_index + 1):
                source_step = steps[source_step_index]
                state_key = normalize_state(source_step.get("state"))
                action = normalize_action(source_step.get("action"))
                next_state_key = ""
                if source_step_index + 1 < len(steps):
                    next_state_key = normalize_state(
                        steps[source_step_index + 1].get("state")
                    )
                if not self._is_anchored(state_key) or not action:
                    continue
                source_reward = source_step.get("delta_score", 0)
                if (
                    not isinstance(source_reward, (int, float))
                    or source_reward <= 0
                ) and state_key == next_state_key:
                    continue
                record_id = _stable_id(
                    "record",
                    state_key,
                    action,
                    reward_event_id,
                )
                self.records.append(
                    ReplayRecord(
                        record_id=record_id,
                        reward_event_id=reward_event_id,
                        source_episode_index=episode_index,
                        source_final_score=final_score,
                        source_step_index=source_step_index,
                        reward_step_index=reward_step_index,
                        distance_to_reward=(
                            reward_step_index - source_step_index
                        ),
                        reward=float(reward),
                        state_key=state_key,
                        action=action,
                        next_state_key=next_state_key,
                        supporting_episode_ids={episode_index},
                    )
                )

    def _merge_support(self) -> None:
        merged: dict[str, ReplayRecord] = {}
        for record in self.records:
            existing = merged.get(record.record_id)
            if existing is None:
                merged[record.record_id] = record
                continue
            existing.supporting_episode_ids.update(
                record.supporting_episode_ids
            )
            if record.source_final_score > existing.source_final_score:
                record.supporting_episode_ids = (
                    existing.supporting_episode_ids.copy()
                )
                merged[record.record_id] = record
        self.records = list(merged.values())

    def _build_index(self) -> None:
        self._index = {}
        for record in self.records:
            self._index.setdefault(record.state_key, []).append(record)

    def _is_anchored(self, state_key: str) -> bool:
        content_tokens = [
            token
            for token in state_key.split()
            if token not in _STOPWORDS
            and token not in {"taken", "dropped"}
        ]
        return len(content_tokens) >= self.min_state_tokens

    def recommend(
        self,
        state: Any,
        valid_actions: Iterable[Any] | None,
    ) -> ReplayRecord | None:
        self.verify_pending_state(state)
        self.last_applied_record = None
        self.last_event_completed = False
        self.last_event_blocked = False
        self.last_candidate_count = 0
        state_key = normalize_state(state)
        normalized_valid = {
            normalize_action(action): action
            for action in (valid_actions or [])
            if normalize_action(action)
        }
        candidates = [
            record
            for record in self._index.get(state_key, [])
            if record.action in normalized_valid
            and record.record_id
            not in getattr(self, "blocked_record_ids", set())
            and record.reward_event_id
            not in getattr(self, "blocked_event_ids", set())
            and record.reward_event_id
            not in getattr(self, "completed_event_ids", set())
        ]
        self.last_candidate_count = len(candidates)
        if not candidates:
            return None
        self.opportunity_count += 1
        best = min(
            candidates,
            key=lambda record: (
                -record.source_final_score,
                record.distance_to_reward,
                -record.reward,
                -record.support,
                record.source_step_index,
                record.record_id,
            ),
        )
        return replace(best, action=str(normalized_valid[best.action]))

    def reset_episode(self) -> None:
        self.completed_event_ids: set[str] = set()
        self.blocked_event_ids: set[str] = set()
        self.blocked_record_ids: set[str] = set()
        self.pending_record: ReplayRecord | None = None
        self.last_applied_record: ReplayRecord | None = None
        self.opportunity_count = 0
        self.applied_count = 0
        self.disagreement_count = 0
        self.transition_success_count = 0
        self.transition_failure_count = 0
        self.reward_completion_count = 0
        self.last_candidate_count = 0
        self.last_transition_verified: bool | None = None
        self.last_block_reason: str | None = None
        self.last_event_completed = False
        self.last_event_blocked = False

    def mark_applied(
        self,
        record: ReplayRecord | None,
        base_action: Any = "",
    ) -> dict[str, Any]:
        if record is None:
            return {"applied": False, "record_id": None}
        self.applied_count += 1
        if normalize_action(base_action) != normalize_action(record.action):
            self.disagreement_count += 1
        self.pending_record = record
        self.last_applied_record = record
        self.last_transition_verified = None
        self.last_block_reason = None
        self.last_event_completed = False
        self.last_event_blocked = False
        return {
            "applied": True,
            "record_id": record.record_id,
            "reward_event_id": record.reward_event_id,
        }

    def verify_pending_state(self, state: Any) -> dict[str, Any]:
        record = self.pending_record
        if record is None:
            return {"verified": None, "record_id": None}
        verified = normalize_state(state) == record.next_state_key
        if verified:
            self.transition_success_count += 1
            self.last_block_reason = None
        else:
            self.transition_failure_count += 1
            self.blocked_record_ids.add(record.record_id)
            self.last_block_reason = "next_state_mismatch"
        self.last_transition_verified = verified
        self.pending_record = None
        return {
            "verified": verified,
            "record_id": record.record_id,
            "expected_next_state_key": record.next_state_key,
            "actual_state_key": normalize_state(state),
            "block_reason": self.last_block_reason,
        }

    def observe_outcome(
        self,
        state: Any,
        action: Any,
        delta_score: Any,
    ) -> dict[str, Any]:
        state_key = normalize_state(state)
        action_key = normalize_action(action)
        try:
            observed_reward = float(delta_score or 0)
        except (TypeError, ValueError):
            observed_reward = 0.0

        matching_events = {
            record.reward_event_id
            for record in self.records
            if record.distance_to_reward == 0
            and record.state_key == state_key
            and normalize_action(record.action) == action_key
            and observed_reward > 0
            and abs(record.reward - observed_reward) < 1e-9
        }
        new_completions = matching_events - self.completed_event_ids
        if new_completions:
            self.completed_event_ids.update(new_completions)
            self.blocked_event_ids.difference_update(new_completions)
            self.reward_completion_count += len(new_completions)

        blocked_event_id = None
        applied = self.last_applied_record
        if (
            applied is not None
            and applied.distance_to_reward == 0
            and applied.state_key == state_key
            and normalize_action(applied.action) == action_key
            and applied.reward_event_id not in matching_events
        ):
            blocked_event_id = applied.reward_event_id
            self.blocked_event_ids.add(blocked_event_id)
            self.last_block_reason = "terminal_reward_mismatch"

        self.last_event_completed = bool(new_completions)
        self.last_event_blocked = blocked_event_id is not None
        return {
            "event_completed": self.last_event_completed,
            "completed_event_ids": sorted(new_completions),
            "event_blocked": self.last_event_blocked,
            "blocked_event_id": blocked_event_id,
            "block_reason": self.last_block_reason,
        }

    def diagnostic_snapshot(
        self,
        record: ReplayRecord | None = None,
    ) -> dict[str, Any]:
        selected = record or self.last_applied_record
        return {
            "replay_candidate_count": self.last_candidate_count,
            "replay_applied": selected is not None,
            "replay_record_id": selected.record_id if selected else None,
            "replay_reward_event_id": (
                selected.reward_event_id if selected else None
            ),
            "replay_source_episode": (
                selected.source_episode_index if selected else None
            ),
            "replay_source_final_score": (
                selected.source_final_score if selected else None
            ),
            "replay_distance_to_reward": (
                selected.distance_to_reward if selected else None
            ),
            "replay_expected_reward": (
                selected.reward if selected else None
            ),
            "replay_expected_next_state_key": (
                selected.next_state_key if selected else None
            ),
            "replay_transition_verified": self.last_transition_verified,
            "replay_block_reason": self.last_block_reason,
            "replay_event_completed": self.last_event_completed,
            "replay_event_blocked": self.last_event_blocked,
        }

    def json_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "reward_horizon": self.reward_horizon,
            "min_state_tokens": self.min_state_tokens,
            "valid_episode_count": self.valid_episode_count,
            "invalid_episode_count": self.invalid_episode_count,
            "records": [
                {
                    "record_id": record.record_id,
                    "reward_event_id": record.reward_event_id,
                    "source_episode_index": record.source_episode_index,
                    "source_final_score": record.source_final_score,
                    "source_step_index": record.source_step_index,
                    "reward_step_index": record.reward_step_index,
                    "distance_to_reward": record.distance_to_reward,
                    "reward": record.reward,
                    "state_key": record.state_key,
                    "action": record.action,
                    "next_state_key": record.next_state_key,
                    "supporting_episode_ids": sorted(
                        record.supporting_episode_ids
                    ),
                }
                for record in self.records
            ],
            "episode_ledger": {
                "opportunities": self.opportunity_count,
                "applied": self.applied_count,
                "disagreements": self.disagreement_count,
                "transition_successes": self.transition_success_count,
                "transition_failures": self.transition_failure_count,
                "reward_completions": self.reward_completion_count,
                "completed_event_ids": sorted(self.completed_event_ids),
                "blocked_event_ids": sorted(self.blocked_event_ids),
                "blocked_record_ids": sorted(self.blocked_record_ids),
            },
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.tmp")
        temporary.write_text(
            json.dumps(self.json_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(destination)
