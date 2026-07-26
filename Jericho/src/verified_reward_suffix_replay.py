"""Conservative replay records compiled from evaluator-valid episodes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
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
        if not candidates:
            return None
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
