"""Residual reward-coverage memory for JitRL.

The component treats positive environment score changes as one-time
achievements.  It selects an unfinished achievement for the current episode
and conditions retrieved transition credit on the historical distance to that
achievement.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterable


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "for",
    "from",
    "here",
    "in",
    "is",
    "it",
    "of",
    "on",
    "player",
    "room",
    "the",
    "this",
    "to",
    "with",
    "you",
}


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _tokens(text: Any) -> set[str]:
    if not isinstance(text, str):
        return set()
    return {
        token
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS and len(token) > 1
    }


def _normalize_action(action: Any) -> str:
    if not isinstance(action, str):
        return ""
    return " ".join(_TOKEN_RE.findall(action.lower()))


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


@dataclass
class AchievementPrototype:
    achievement_id: str
    reward: float
    supporting_episode_ids: set[int] = field(default_factory=set)
    successful_actions: Counter = field(default_factory=Counter)
    state_tokens: set[str] = field(default_factory=set)
    reasoning_tokens: set[str] = field(default_factory=set)
    success_steps: list[int] = field(default_factory=list)
    best_final_score: float = 0.0
    prerequisite_achievement_ids: set[str] = field(default_factory=set)
    route_exemplars: list[list[str]] = field(default_factory=list)

    @property
    def support(self) -> int:
        return len(self.supporting_episode_ids)

    @property
    def median_success_step(self) -> float:
        return float(median(self.success_steps)) if self.success_steps else 0.0

    @property
    def description(self) -> str:
        if self.successful_actions:
            action, _ = self.successful_actions.most_common(1)[0]
            return f"complete the reward event associated with `{action}`"
        concepts = sorted(self.reasoning_tokens | self.state_tokens)
        return "complete " + " ".join(concepts[:8])

    def json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["supporting_episode_ids"] = sorted(
            self.supporting_episode_ids
        )
        payload["successful_actions"] = dict(self.successful_actions)
        payload["state_tokens"] = sorted(self.state_tokens)
        payload["reasoning_tokens"] = sorted(self.reasoning_tokens)
        payload["prerequisite_achievement_ids"] = sorted(
            self.prerequisite_achievement_ids
        )
        return payload


@dataclass(frozen=True)
class AchievementOccurrence:
    achievement_id: str
    episode_index: int
    step_index: int
    reward: float


class ResidualCoverageMemory:
    """Achievement archive plus an episode-local residual completion ledger."""

    VERSION = 1

    def __init__(
        self,
        gamma: float = 0.5,
        kappa: float = 1.0,
        no_progress_horizon: int = 8,
    ):
        self.gamma = float(gamma)
        self.kappa = max(0.0, float(kappa))
        self.no_progress_horizon = max(1, int(no_progress_horizon))
        self.achievements: dict[str, AchievementPrototype] = {}
        self.occurrences: dict[
            tuple[int, int], list[AchievementOccurrence]
        ] = {}
        self.invalid_episode_count = 0
        self.reset_episode()

    @classmethod
    def from_episodes(
        cls,
        episodes: Iterable[dict[str, Any]],
        gamma: float = 0.5,
        kappa: float = 1.0,
        no_progress_horizon: int = 8,
    ) -> "ResidualCoverageMemory":
        memory = cls(
            gamma=gamma,
            kappa=kappa,
            no_progress_horizon=no_progress_horizon,
        )
        memory.rebuild(list(episodes or []))
        return memory

    def reset_episode(self) -> None:
        self.completed_achievement_ids: set[str] = set()
        self.unknown_live_achievements: set[str] = set()
        self.current_target_id: str | None = None
        self.current_target_priority: float | None = None
        self.steps_without_progress = 0
        self.target_timeout_count = 0
        self.cooldown_achievement_ids: set[str] = set()
        self.target_selection_count = 0
        self.target_completion_count = 0

    def rebuild(self, episodes: list[dict[str, Any]]) -> None:
        self.achievements = {}
        self.occurrences = {}
        self.invalid_episode_count = 0

        for episode_index, episode in enumerate(episodes):
            if not self._valid_episode(episode):
                self.invalid_episode_count += 1
                continue
            self._add_episode(episode_index, episode)
        self._consolidate_prototypes()

        self.reset_episode()

    @staticmethod
    def _valid_episode(episode: Any) -> bool:
        if not isinstance(episode, dict):
            return False
        steps = episode.get("steps")
        return (
            isinstance(steps, list)
            and episode.get("step_score_source") == "llm_reflective"
            and episode.get("evaluator_valid_steps") == len(steps)
            and episode.get("evaluator_fallback_reason") is None
        )

    def _add_episode(
        self, episode_index: int, episode: dict[str, Any]
    ) -> None:
        completed_before: list[str] = []
        actions: list[str] = []
        final_score = episode.get("final_score", 0)
        if not _finite_number(final_score):
            final_score = 0

        for fallback_step, step in enumerate(episode.get("steps", [])):
            if not isinstance(step, dict):
                continue
            action = _normalize_action(step.get("action"))
            actions.append(action)
            delta = step.get("delta_score", 0)
            if not _finite_number(delta) or delta <= 0:
                continue

            step_index = step.get("step_num", fallback_step)
            if not isinstance(step_index, int):
                step_index = fallback_step
            state = step.get("state", "")
            reasoning = step.get("llm_reasoning", "")
            prototype = self._find_match(
                reward=float(delta),
                action=action,
                state=state,
                reasoning=reasoning,
            )
            if prototype is None:
                achievement_id = self._stable_id(
                    float(delta), action, state, reasoning
                )
                prototype = AchievementPrototype(
                    achievement_id=achievement_id,
                    reward=float(delta),
                )
                self.achievements[achievement_id] = prototype

            self._update_prototype(
                prototype=prototype,
                episode_index=episode_index,
                step_index=step_index,
                action=action,
                state=state,
                reasoning=reasoning,
                final_score=float(final_score),
                prerequisites=completed_before,
                route_actions=actions,
            )
            occurrence = AchievementOccurrence(
                achievement_id=prototype.achievement_id,
                episode_index=episode_index,
                step_index=step_index,
                reward=float(delta),
            )
            self.occurrences.setdefault(
                (episode_index, step_index), []
            ).append(occurrence)
            if prototype.achievement_id not in completed_before:
                completed_before.append(prototype.achievement_id)

    @staticmethod
    def _prototype_action_tokens(prototype):
        action_tokens = set()
        for action in prototype.successful_actions:
            action_tokens.update(_tokens(action))
        return action_tokens

    def _should_consolidate(self, left, right):
        if not math.isclose(left.reward, right.reward):
            return False
        action_similarity = _jaccard(
            self._prototype_action_tokens(left),
            self._prototype_action_tokens(right),
        )
        state_similarity = _jaccard(left.state_tokens, right.state_tokens)
        reasoning_similarity = _jaccard(
            left.reasoning_tokens, right.reasoning_tokens
        )
        action_alias = (
            action_similarity >= 0.50
            and state_similarity >= 0.30
            and reasoning_similarity >= 0.15
        )
        context_alias = (
            state_similarity >= 0.35
            and reasoning_similarity >= 0.25
        )
        return action_alias or context_alias

    def _consolidate_prototypes(self):
        while True:
            merge_pair = None
            identifiers = sorted(self.achievements)
            for position, left_id in enumerate(identifiers):
                left = self.achievements[left_id]
                for right_id in identifiers[position + 1:]:
                    right = self.achievements[right_id]
                    if self._should_consolidate(left, right):
                        merge_pair = (left_id, right_id)
                        break
                if merge_pair:
                    break
            if not merge_pair:
                return

            left_id, right_id = merge_pair
            left = self.achievements[left_id]
            right = self.achievements[right_id]
            target, source = sorted(
                (left, right),
                key=lambda item: (-item.support, item.achievement_id),
            )
            target.supporting_episode_ids.update(
                source.supporting_episode_ids
            )
            target.successful_actions.update(source.successful_actions)
            target.state_tokens.update(source.state_tokens)
            target.reasoning_tokens.update(source.reasoning_tokens)
            target.success_steps.extend(source.success_steps)
            target.best_final_score = max(
                target.best_final_score, source.best_final_score
            )
            target.prerequisite_achievement_ids.update(
                source.prerequisite_achievement_ids
            )
            target.route_exemplars.extend(source.route_exemplars)
            target.route_exemplars.sort(key=lambda item: (len(item), item))
            target.route_exemplars = target.route_exemplars[:3]
            source_id = source.achievement_id
            target_id = target.achievement_id
            del self.achievements[source_id]

            for key, occurrences in list(self.occurrences.items()):
                self.occurrences[key] = [
                    AchievementOccurrence(
                        achievement_id=(
                            target_id
                            if item.achievement_id == source_id
                            else item.achievement_id
                        ),
                        episode_index=item.episode_index,
                        step_index=item.step_index,
                        reward=item.reward,
                    )
                    for item in occurrences
                ]
            for prototype in self.achievements.values():
                if source_id in prototype.prerequisite_achievement_ids:
                    prototype.prerequisite_achievement_ids.remove(source_id)
                    prototype.prerequisite_achievement_ids.add(target_id)
                prototype.prerequisite_achievement_ids.discard(
                    prototype.achievement_id
                )

    def _find_match(
        self,
        *,
        reward: float,
        action: Any,
        state: Any,
        reasoning: Any,
        allow_missing_reasoning: bool = False,
    ) -> AchievementPrototype | None:
        normalized_action = _normalize_action(action)
        state_tokens = _tokens(state)
        reasoning_tokens = _tokens(reasoning)
        candidates: list[tuple[float, str, AchievementPrototype]] = []

        for achievement_id, prototype in self.achievements.items():
            if not math.isclose(prototype.reward, reward):
                continue
            action_match = normalized_action in prototype.successful_actions
            prototype_action_tokens = set()
            for historical_action in prototype.successful_actions:
                prototype_action_tokens.update(_tokens(historical_action))
            action_similarity = _jaccard(
                _tokens(normalized_action), prototype_action_tokens
            )
            state_similarity = _jaccard(
                state_tokens, prototype.state_tokens
            )
            reasoning_similarity = _jaccard(
                reasoning_tokens, prototype.reasoning_tokens
            )
            strong_state_match = state_similarity >= 0.80
            semantic_action_match = (
                action_similarity >= 0.50
                and state_similarity >= 0.20
                and (
                    reasoning_similarity >= 0.10
                    or (allow_missing_reasoning and not reasoning_tokens)
                )
            )
            semantic_context_match = (
                state_similarity >= 0.55
                and reasoning_similarity >= 0.20
            )
            context_match = (
                strong_state_match
                or semantic_action_match
                or semantic_context_match
            )
            if not action_match and not context_match:
                continue
            score = (
                (1.0 if action_match else 0.0)
                + 0.75 * action_similarity
                + state_similarity
                + 0.5 * reasoning_similarity
            )
            candidates.append((score, achievement_id, prototype))

        if not candidates:
            return None
        candidates.sort(key=lambda row: (-row[0], row[1]))
        return candidates[0][2]

    @staticmethod
    def _stable_id(
        reward: float, action: str, state: Any, reasoning: Any
    ) -> str:
        concepts = sorted(_tokens(state) | _tokens(reasoning))
        payload = json.dumps(
            [reward, action, concepts[:24]],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
        return f"achievement-{digest}"

    @staticmethod
    def _update_prototype(
        *,
        prototype: AchievementPrototype,
        episode_index: int,
        step_index: int,
        action: str,
        state: Any,
        reasoning: Any,
        final_score: float,
        prerequisites: list[str],
        route_actions: list[str],
    ) -> None:
        prototype.supporting_episode_ids.add(episode_index)
        if action:
            prototype.successful_actions[action] += 1
        prototype.state_tokens.update(_tokens(state))
        prototype.reasoning_tokens.update(_tokens(reasoning))
        prototype.success_steps.append(step_index)
        prototype.best_final_score = max(
            prototype.best_final_score, final_score
        )
        prototype.prerequisite_achievement_ids.update(prerequisites)
        route = [item for item in route_actions[-8:] if item]
        if route and route not in prototype.route_exemplars:
            prototype.route_exemplars.append(route)
            prototype.route_exemplars.sort(key=lambda item: (len(item), item))
            del prototype.route_exemplars[3:]

    def unfinished(self) -> list[AchievementPrototype]:
        return [
            prototype
            for achievement_id, prototype in self.achievements.items()
            if achievement_id not in self.completed_achievement_ids
            and achievement_id not in self.cooldown_achievement_ids
        ]

    def mark_completed(self, achievement_id: str) -> None:
        self.completed_achievement_ids.add(achievement_id)
        self.steps_without_progress = 0
        if self.current_target_id == achievement_id:
            self.current_target_id = None
            self.current_target_priority = None
            self.target_completion_count += 1

    def _target_priority(
        self, prototype: AchievementPrototype, current_state: Any
    ) -> float:
        support = prototype.support
        confidence = (
            support / (support + self.kappa)
            if support + self.kappa > 0
            else 0.0
        )
        context = 1.0 + 0.5 * _jaccard(
            _tokens(current_state), prototype.state_tokens
        )
        elite_bonus = 1.0 + min(
            max(prototype.best_final_score, 0.0), 30.0
        ) / 60.0
        cost = 1.0 + prototype.median_success_step
        missing_prerequisites = (
            prototype.prerequisite_achievement_ids
            - self.completed_achievement_ids
        )
        prerequisite_factor = 0.35 if missing_prerequisites else 1.0
        return (
            prototype.reward
            * confidence
            * context
            * elite_bonus
            * prerequisite_factor
            / cost
        )

    def select_target(
        self,
        current_state: Any,
        current_score: float,
        step_count: int,
    ) -> AchievementPrototype | None:
        del current_score, step_count
        if (
            self.current_target_id
            and self.current_target_id in self.achievements
            and self.current_target_id
            not in self.completed_achievement_ids
            and self.current_target_id
            not in self.cooldown_achievement_ids
        ):
            return self.achievements[self.current_target_id]

        ranked = []
        for prototype in self.unfinished():
            priority = self._target_priority(prototype, current_state)
            ranked.append(
                (
                    -priority,
                    -prototype.reward,
                    -prototype.support,
                    prototype.median_success_step,
                    prototype.achievement_id,
                    prototype,
                )
            )
        if not ranked:
            self.current_target_id = None
            self.current_target_priority = None
            return None

        ranked.sort()
        selected = ranked[0][-1]
        self.current_target_id = selected.achievement_id
        self.current_target_priority = -ranked[0][0]
        self.target_selection_count += 1
        self.steps_without_progress = 0
        return selected

    def observe_reward(
        self,
        *,
        state: Any,
        action: Any,
        delta_score: float,
        step_index: int,
    ) -> dict[str, Any]:
        del step_index
        event = {
            "target_completed_this_step": False,
            "unknown_reward_event": False,
            "completed_achievement_id": None,
        }
        if not _finite_number(delta_score) or delta_score <= 0:
            return event

        prototype = self._find_match(
            reward=float(delta_score),
            action=action,
            state=state,
            reasoning="",
            allow_missing_reasoning=True,
        )
        if prototype is None:
            unknown_id = "live-" + self._stable_id(
                float(delta_score), _normalize_action(action), state, ""
            ).split("-", 1)[1]
            self.unknown_live_achievements.add(unknown_id)
            self.completed_achievement_ids.add(unknown_id)
            self.steps_without_progress = 0
            event.update(
                {
                    "unknown_reward_event": True,
                    "completed_achievement_id": unknown_id,
                }
            )
            return event

        target_completed = (
            prototype.achievement_id == self.current_target_id
        )
        self.mark_completed(prototype.achievement_id)
        event.update(
            {
                "target_completed_this_step": target_completed,
                "completed_achievement_id": prototype.achievement_id,
            }
        )
        return event

    def observe_no_progress(self) -> bool:
        if not self.current_target_id:
            return False
        self.steps_without_progress += 1
        if self.steps_without_progress < self.no_progress_horizon:
            return False
        timed_out = self.current_target_id
        self.cooldown_achievement_ids.add(timed_out)
        self.current_target_id = None
        self.current_target_priority = None
        self.steps_without_progress = 0
        self.target_timeout_count += 1
        return True

    def _target_distance(
        self, episode_index: int, step_index: int, target_id: str
    ) -> int | None:
        target_steps = []
        for (candidate_episode, candidate_step), occurrences in (
            self.occurrences.items()
        ):
            if candidate_episode != episode_index:
                continue
            if candidate_step < step_index:
                continue
            if any(
                item.achievement_id == target_id for item in occurrences
            ):
                target_steps.append(candidate_step)
        if not target_steps:
            return None
        return min(target_steps) - step_index

    def target_return(
        self, episode_index: int, step_index: int, target_id: str
    ) -> float:
        prototype = self.achievements.get(target_id)
        if prototype is None:
            return 0.0
        distance = self._target_distance(
            episode_index, step_index, target_id
        )
        if distance is None:
            return 0.0
        return prototype.reward * (self.gamma ** max(0, distance))

    def condition_retrieval(
        self, rows: Any, target_id: str | None = None
    ) -> list[tuple[float, float, dict[str, Any]]]:
        active_target = target_id or self.current_target_id
        if not active_target:
            return list(rows or [])

        conditioned = []
        for item in rows or []:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                continue
            similarity, _, result = item
            if not isinstance(result, dict):
                continue
            episode_number = result.get("episode_number")
            step_index = result.get("step_index")
            if not isinstance(episode_number, int) or not isinstance(
                step_index, int
            ):
                episode_index = -1
            else:
                episode_index = (
                    episode_number - 1
                    if episode_number >= 1
                    else episode_number
                )
            distance = self._target_distance(
                episode_index, step_index, active_target
            )
            target_value = self.target_return(
                episode_index, step_index, active_target
            )
            updated = result.copy()
            updated.update(
                {
                    "discounted_reward": target_value,
                    "target_achievement_id": active_target,
                    "target_historical_distance": distance,
                    "target_conditioned_return": target_value,
                }
            )
            conditioned.append((similarity, target_value, updated))
        return conditioned

    def format_target_prompt(self) -> str:
        if not self.current_target_id:
            return ""
        prototype = self.achievements.get(self.current_target_id)
        if prototype is None:
            return ""
        actions = ", ".join(
            action
            for action, _ in prototype.successful_actions.most_common(3)
        )
        concepts = " ".join(sorted(prototype.state_tokens)[:16])
        missing = sorted(
            prototype.prerequisite_achievement_ids
            - self.completed_achievement_ids
        )
        satisfied = sorted(
            prototype.prerequisite_achievement_ids
            & self.completed_achievement_ids
        )
        return (
            "\n[RESIDUAL TARGET]\n"
            f"Goal: {prototype.description}\n"
            f"Reward: {prototype.reward:g} environment points\n"
            f"Known context: {concepts or 'unknown'}\n"
            f"Known successful actions (advisory only): {actions or 'none'}\n"
            f"Satisfied prerequisites: {', '.join(satisfied) or 'none'}\n"
            f"Missing prerequisites: {', '.join(missing) or 'none'}\n"
            "Prioritize progress toward this unfinished goal using only "
            "currently valid actions. Do not repeat already completed "
            "achievements. Historical actions are advisory; the current "
            "state and valid actions take precedence.\n"
        )

    def diagnostic_snapshot(self) -> dict[str, Any]:
        prototype = self.achievements.get(self.current_target_id or "")
        return {
            "residual_memory_enabled": True,
            "completed_achievement_ids": sorted(
                self.completed_achievement_ids
            ),
            "target_achievement_id": self.current_target_id,
            "target_reward": prototype.reward if prototype else None,
            "target_priority": self.current_target_priority,
            "target_support": prototype.support if prototype else 0,
            "target_timeout_count": self.target_timeout_count,
        }

    def json_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "gamma": self.gamma,
            "kappa": self.kappa,
            "no_progress_horizon": self.no_progress_horizon,
            "invalid_episode_count": self.invalid_episode_count,
            "achievements": [
                self.achievements[key].json_dict()
                for key in sorted(self.achievements)
            ],
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                self.json_dict(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
