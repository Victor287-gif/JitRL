"""Read-only validation and summary for M5 episode output."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from src.verified_reward_suffix_replay import (
    normalize_action,
    normalize_state,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    episodes = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    episodes.append(item)
    return episodes


def analyze_episode_file(path) -> dict[str, Any]:
    source = Path(path)
    episodes = _load_jsonl(source)
    scores = [
        float(item.get("final_score", 0) or 0)
        for item in episodes
    ]
    evaluator_60_60_count = 0
    fallback_episodes = []
    m5_diagnostic_steps = 0
    replay_applied_steps = 0
    progress_violations = []
    repeated_replay_pairs = []
    termination_reasons = Counter()
    option_starts = 0
    option_completions = 0
    option_failures = 0
    cooldown_decisions = 0
    frontier_release_episodes = 0

    for episode_index, item in enumerate(episodes):
        steps = item.get("steps")
        if not isinstance(steps, list):
            steps = []
        if (
            len(steps) == 60
            and item.get("step_score_source") == "llm_reflective"
            and item.get("evaluator_valid_steps") == 60
            and item.get("evaluator_fallback_reason") is None
        ):
            evaluator_60_60_count += 1
        if item.get("evaluator_fallback_reason") is not None:
            fallback_episodes.append(episode_index)

        previous = None
        seen_pairs = set()
        for step_index, row in enumerate(steps):
            if "replay_option_active" in row:
                m5_diagnostic_steps += 1
            reason = row.get("replay_option_termination_reason")
            if reason:
                termination_reasons[str(reason)] += 1
            applied = bool(row.get("replay_applied"))
            if applied:
                replay_applied_steps += 1
                pair = (
                    normalize_state(row.get("state")),
                    normalize_action(row.get("action")),
                )
                if pair in seen_pairs:
                    repeated_replay_pairs.append(
                        {
                            "episode": episode_index,
                            "step": step_index,
                            "state_action": list(pair),
                        }
                    )
                seen_pairs.add(pair)

                current = {
                    "event": row.get("replay_option_event_id"),
                    "source_episode": row.get(
                        "replay_option_source_episode"
                    ),
                    "source_step": row.get(
                        "replay_option_previous_source_step"
                    ),
                    "distance": row.get(
                        "replay_option_previous_distance"
                    ),
                }
                same_option = (
                    previous is not None
                    and current["event"] == previous["event"]
                    and current["source_episode"]
                    == previous["source_episode"]
                )
                if same_option and (
                    not isinstance(current["source_step"], int)
                    or not isinstance(previous["source_step"], int)
                    or current["source_step"]
                    <= previous["source_step"]
                    or not isinstance(current["distance"], int)
                    or not isinstance(previous["distance"], int)
                    or current["distance"] >= previous["distance"]
                ):
                    progress_violations.append(
                        {
                            "episode": episode_index,
                            "step": step_index,
                            "previous": previous,
                            "current": current,
                        }
                    )
                previous = current
            else:
                previous = None

        if steps:
            option_starts += max(
                int(row.get("replay_option_start_count", 0) or 0)
                for row in steps
            )
            option_completions += max(
                int(
                    row.get(
                        "replay_option_completion_count",
                        0,
                    )
                    or 0
                )
                for row in steps
            )
            option_failures += max(
                int(row.get("replay_option_failure_count", 0) or 0)
                for row in steps
            )
            cooldown_decisions += max(
                int(row.get("replay_cooldown_decisions", 0) or 0)
                for row in steps
            )
            if any(
                bool(row.get("replay_frontier_released"))
                for row in steps
            ):
                frontier_release_episodes += 1

    return {
        "source_path": str(source),
        "episode_count": len(episodes),
        "scores": scores,
        "mean": mean(scores) if scores else None,
        "sample_standard_deviation": (
            stdev(scores) if len(scores) > 1 else None
        ),
        "evaluator_60_60_count": evaluator_60_60_count,
        "fallback_episodes": fallback_episodes,
        "m5_diagnostic_steps": m5_diagnostic_steps,
        "replay_applied_steps": replay_applied_steps,
        "progress_violations": progress_violations,
        "repeated_replay_pairs": repeated_replay_pairs,
        "termination_reasons": dict(termination_reasons),
        "option_starts": option_starts,
        "option_completions": option_completions,
        "option_failures": option_failures,
        "cooldown_decisions": cooldown_decisions,
        "frontier_release_episodes": frontier_release_episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes_jsonl")
    args = parser.parse_args()
    print(
        json.dumps(
            analyze_episode_file(args.episodes_jsonl),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
