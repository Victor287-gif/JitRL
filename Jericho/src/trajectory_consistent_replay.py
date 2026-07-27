"""Progress-contracted replay built on M4's verified replay cache."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

from .verified_reward_suffix_replay import (
    ReplayRecord,
    VerifiedRewardSuffixReplay,
    normalize_action,
    normalize_state,
)


class TrajectoryConsistentReplay(VerifiedRewardSuffixReplay):
    """Replay only while one historical proof path makes strict progress."""

    def __init__(
        self,
        reward_horizon: int = 12,
        min_state_tokens: int = 8,
        cooldown_steps: int = 3,
    ) -> None:
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.historical_frontier = 0.0
        super().__init__(reward_horizon, min_state_tokens)

    def rebuild(self, episodes: Iterable[dict[str, Any]]) -> None:
        super().rebuild(episodes)
        self._refresh_historical_frontier()

    def _refresh_historical_frontier(self) -> float:
        self.historical_frontier = max(
            (
                float(record.source_final_score)
                for record in self.records
            ),
            default=0.0,
        )
        return self.historical_frontier

    def reset_episode(self) -> None:
        super().reset_episode()
        self.active_option_key: tuple[str, int] | None = None
        self.option_previous_source_step: int | None = None
        self.option_previous_distance: int | None = None
        self.option_visited_state_keys: set[str] = set()
        self.blocked_option_keys: set[tuple[str, int]] = set()
        self.replayed_state_action_pairs: set[tuple[str, str]] = set()
        self.option_start_count = 0
        self.option_completion_count = 0
        self.option_failure_count = 0
        self.option_blocked_count = 0
        self.pair_tabu_count = 0
        self.cooldown_remaining = 0
        self.cooldown_decision_count = 0
        self.current_episode_score = 0.0
        self.frontier_released = False
        self.last_option_progress_verified: bool | None = None
        self.last_option_termination_reason: str | None = None

    @staticmethod
    def _option_key(record: ReplayRecord) -> tuple[str, int]:
        return (
            record.reward_event_id,
            record.source_episode_index,
        )

    def _terminate_option(
        self,
        reason: str,
        *,
        block: bool,
        cooldown: bool,
        completed: bool = False,
    ) -> None:
        key = self.active_option_key
        if key is not None:
            if completed:
                self.option_completion_count += 1
            elif reason not in {
                "historical_frontier_reached",
                "test_release",
            }:
                self.option_failure_count += 1
            if block and key not in self.blocked_option_keys:
                self.blocked_option_keys.add(key)
                self.option_blocked_count += 1
        if cooldown:
            self.cooldown_remaining = max(
                self.cooldown_remaining,
                self.cooldown_steps,
            )
        self.active_option_key = None
        self.option_previous_source_step = None
        self.option_previous_distance = None
        self.option_visited_state_keys = set()
        self.last_option_progress_verified = False
        self.last_option_termination_reason = reason

    def _base_candidates(
        self,
        state_key: str,
        normalized_valid: dict[str, Any],
    ) -> list[ReplayRecord]:
        candidates = []
        for record in self._index.get(state_key, []):
            option_key = self._option_key(record)
            pair = (record.state_key, normalize_action(record.action))
            if record.action not in normalized_valid:
                continue
            if record.record_id in self.blocked_record_ids:
                continue
            if record.reward_event_id in self.blocked_event_ids:
                continue
            if record.reward_event_id in self.completed_event_ids:
                continue
            if option_key in self.blocked_option_keys:
                continue
            if record.source_final_score <= self.current_episode_score:
                continue
            if pair in self.replayed_state_action_pairs:
                self.pair_tabu_count += 1
                continue
            candidates.append(record)
        return candidates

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

        if self.frontier_released:
            return None
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self.cooldown_decision_count += 1
            return None

        state_key = normalize_state(state)
        if (
            self.active_option_key is not None
            and state_key in self.option_visited_state_keys
        ):
            self._terminate_option(
                "state_revisit",
                block=True,
                cooldown=True,
            )
            return None

        normalized_valid = {
            normalize_action(action): action
            for action in (valid_actions or [])
            if normalize_action(action)
        }
        candidates = self._base_candidates(state_key, normalized_valid)
        self.last_candidate_count = len(candidates)

        if self.active_option_key is not None:
            same_option = [
                record
                for record in candidates
                if self._option_key(record) == self.active_option_key
            ]
            forward = [
                record
                for record in same_option
                if record.source_step_index
                > int(self.option_previous_source_step)
            ]
            descending = [
                record
                for record in forward
                if record.distance_to_reward
                < int(self.option_previous_distance)
            ]
            if not descending:
                if same_option and not forward:
                    reason = "no_forward_progress"
                elif forward:
                    reason = "no_potential_descent"
                elif candidates:
                    reason = "trajectory_switch_rejected"
                else:
                    reason = "no_coherent_continuation"
                self._terminate_option(
                    reason,
                    block=True,
                    cooldown=True,
                )
                return None
            candidates = descending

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

    def mark_applied(
        self,
        record: ReplayRecord | None,
        base_action: Any = "",
    ) -> dict[str, Any]:
        if record is None:
            return super().mark_applied(record, base_action)
        key = self._option_key(record)
        if self.active_option_key is None:
            self.active_option_key = key
            self.option_start_count += 1
        elif self.active_option_key != key:
            self._terminate_option(
                "trajectory_switch_rejected",
                block=True,
                cooldown=True,
            )
            return {"applied": False, "record_id": None}

        self.option_previous_source_step = record.source_step_index
        self.option_previous_distance = record.distance_to_reward
        self.option_visited_state_keys.add(record.state_key)
        self.replayed_state_action_pairs.add(
            (record.state_key, normalize_action(record.action))
        )
        self.last_option_progress_verified = True
        self.last_option_termination_reason = None
        return super().mark_applied(record, base_action)

    def verify_pending_state(self, state: Any) -> dict[str, Any]:
        result = super().verify_pending_state(state)
        if result.get("verified") is False and self.active_option_key:
            self._terminate_option(
                "next_state_mismatch",
                block=True,
                cooldown=True,
            )
        return result

    def observe_outcome(
        self,
        state: Any,
        action: Any,
        delta_score: Any,
    ) -> dict[str, Any]:
        try:
            observed_delta = float(delta_score or 0)
        except (TypeError, ValueError):
            observed_delta = 0.0
        self.current_episode_score += observed_delta
        result = super().observe_outcome(state, action, delta_score)

        completed_ids = set(result.get("completed_event_ids", []))
        if (
            self.active_option_key is not None
            and self.active_option_key[0] in completed_ids
        ):
            self._terminate_option(
                "reward_completed",
                block=False,
                cooldown=False,
                completed=True,
            )
        elif result.get("event_blocked") and self.active_option_key:
            self._terminate_option(
                "terminal_reward_mismatch",
                block=True,
                cooldown=True,
            )

        if (
            self.historical_frontier > 0
            and self.current_episode_score >= self.historical_frontier
        ):
            self.frontier_released = True
            if self.active_option_key is not None:
                self._terminate_option(
                    "historical_frontier_reached",
                    block=False,
                    cooldown=False,
                )
        return result

    def diagnostic_snapshot(
        self,
        record: ReplayRecord | None = None,
    ) -> dict[str, Any]:
        snapshot = super().diagnostic_snapshot(record)
        option_event = (
            self.active_option_key[0]
            if self.active_option_key is not None
            else None
        )
        option_episode = (
            self.active_option_key[1]
            if self.active_option_key is not None
            else None
        )
        snapshot.update(
            {
                "replay_option_active": self.active_option_key is not None,
                "replay_option_event_id": option_event,
                "replay_option_source_episode": option_episode,
                "replay_option_previous_source_step": (
                    self.option_previous_source_step
                ),
                "replay_option_previous_distance": (
                    self.option_previous_distance
                ),
                "replay_option_progress_verified": (
                    self.last_option_progress_verified
                ),
                "replay_option_termination_reason": (
                    self.last_option_termination_reason
                ),
                "replay_option_start_count": self.option_start_count,
                "replay_option_completion_count": (
                    self.option_completion_count
                ),
                "replay_option_failure_count": self.option_failure_count,
                "replay_option_blocked_count": self.option_blocked_count,
                "replay_pair_tabu_count": self.pair_tabu_count,
                "replay_cooldown_remaining": self.cooldown_remaining,
                "replay_cooldown_decisions": (
                    self.cooldown_decision_count
                ),
                "replay_current_score": self.current_episode_score,
                "replay_historical_frontier": self.historical_frontier,
                "replay_frontier_released": self.frontier_released,
            }
        )
        return snapshot

    def json_dict(self) -> dict[str, Any]:
        payload = super().json_dict()
        payload["version"] = 2
        payload["cooldown_steps"] = self.cooldown_steps
        payload["historical_frontier"] = self.historical_frontier
        payload["progress_contract_ledger"] = {
            "option_starts": self.option_start_count,
            "option_completions": self.option_completion_count,
            "option_failures": self.option_failure_count,
            "option_blocks": self.option_blocked_count,
            "pair_tabu_count": self.pair_tabu_count,
            "cooldown_decisions": self.cooldown_decision_count,
            "current_episode_score": self.current_episode_score,
            "frontier_released": self.frontier_released,
            "blocked_option_keys": [
                [event_id, episode_index]
                for event_id, episode_index in sorted(
                    self.blocked_option_keys
                )
            ],
        }
        return payload
