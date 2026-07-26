"""Read-only feasibility diagnostics for verified reward-suffix replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.verified_reward_suffix_replay import (
    VerifiedRewardSuffixReplay,
    normalize_action,
    normalize_state,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    episodes = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                episodes.append(item)
    return episodes


def _rank(records):
    return min(
        records,
        key=lambda record: (
            -record.source_final_score,
            record.distance_to_reward,
            -record.reward,
            -record.support,
            record.source_step_index,
            record.record_id,
        ),
    )


def _valid_episode(item):
    steps = item.get("steps") if isinstance(item, dict) else None
    return (
        isinstance(steps, list)
        and bool(steps)
        and item.get("step_score_source") == "llm_reflective"
        and item.get("evaluator_valid_steps") == len(steps)
        and item.get("evaluator_fallback_reason") is None
    )


def _count_compiler_exclusions(
    episodes,
    horizon,
    min_state_tokens,
):
    probe = VerifiedRewardSuffixReplay(
        reward_horizon=horizon,
        min_state_tokens=min_state_tokens,
    )
    self_loops = 0
    short_states = 0
    for item in episodes:
        if not _valid_episode(item):
            continue
        steps = item["steps"]
        for reward_index, reward_step in enumerate(steps):
            reward = reward_step.get("delta_score", 0)
            if not isinstance(reward, (int, float)) or reward <= 0:
                continue
            first_index = max(0, reward_index - horizon)
            for source_index in range(first_index, reward_index + 1):
                source = steps[source_index]
                state_key = normalize_state(source.get("state"))
                if not probe._is_anchored(state_key):
                    short_states += 1
                    continue
                next_state_key = ""
                if source_index + 1 < len(steps):
                    next_state_key = normalize_state(
                        steps[source_index + 1].get("state")
                    )
                source_reward = source.get("delta_score", 0)
                if (
                    not isinstance(source_reward, (int, float))
                    or source_reward <= 0
                ) and state_key == next_state_key:
                    self_loops += 1
    return self_loops, short_states


def analyze_episode_file(
    path,
    horizon=12,
    min_state_tokens=8,
):
    source_path = Path(path)
    episodes = _load_jsonl(source_path)
    compiled = VerifiedRewardSuffixReplay.from_episodes(
        episodes,
        reward_horizon=horizon,
        min_state_tokens=min_state_tokens,
    )
    valid_scores = sorted(
        float(item.get("final_score", 0) or 0)
        for item in episodes
        if _valid_episode(item)
    )

    prior_episodes = []
    opportunities = 0
    disagreements = 0
    known_valid_action_opportunities = 0
    for item in episodes:
        prior = VerifiedRewardSuffixReplay.from_episodes(
            prior_episodes,
            reward_horizon=horizon,
            min_state_tokens=min_state_tokens,
        )
        if _valid_episode(item):
            for step in item["steps"]:
                state_key = normalize_state(step.get("state"))
                candidates = list(prior._index.get(state_key, []))
                valid_actions = step.get("replay_valid_actions")
                if isinstance(valid_actions, list):
                    valid_keys = {
                        normalize_action(action)
                        for action in valid_actions
                    }
                    candidates = [
                        record
                        for record in candidates
                        if record.action in valid_keys
                    ]
                if not candidates:
                    continue
                opportunities += 1
                if isinstance(valid_actions, list):
                    known_valid_action_opportunities += 1
                selected = _rank(candidates)
                if selected.action != normalize_action(step.get("action")):
                    disagreements += 1
            prior_episodes.append(item)

    self_loops, short_states = _count_compiler_exclusions(
        episodes,
        horizon,
        min_state_tokens,
    )
    return {
        "source_path": str(source_path),
        "episode_count": len(episodes),
        "valid_episode_count": compiled.valid_episode_count,
        "invalid_episode_count": compiled.invalid_episode_count,
        "compiled_record_count": len(compiled.records),
        "anchored_exact_opportunities": opportunities,
        "known_valid_action_opportunities": (
            known_valid_action_opportunities
        ),
        "action_disagreements": disagreements,
        "source_score_distribution": valid_scores,
        "excluded_zero_reward_self_loops": self_loops,
        "excluded_short_or_transient_states": short_states,
        "reward_horizon": horizon,
        "min_state_tokens": min_state_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes_jsonl")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--min-state-tokens", type=int, default=8)
    args = parser.parse_args()
    result = analyze_episode_file(
        args.episodes_jsonl,
        horizon=args.horizon,
        min_state_tokens=args.min_state_tokens,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
