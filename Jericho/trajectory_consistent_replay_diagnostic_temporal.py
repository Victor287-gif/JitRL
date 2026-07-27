"""Time-correct M5 diagnostics reconstructed from prior episodes only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.trajectory_consistent_replay import TrajectoryConsistentReplay
from trajectory_consistent_replay_diagnostic import (
    _load_jsonl,
    analyze_episode_file as analyze_v1,
)


def _value(row, key, fallback):
    value = row.get(key)
    return fallback if value is None else value


def _temporal_progress_violations(
    episodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prior_episodes = []
    violations = []
    for episode_index, item in enumerate(episodes):
        replay = TrajectoryConsistentReplay.from_episodes(
            prior_episodes
        )
        records = {
            record.record_id: record
            for record in replay.records
        }
        previous = None
        steps = item.get("steps")
        if not isinstance(steps, list):
            steps = []
        for step_index, row in enumerate(steps):
            if not bool(row.get("replay_applied")):
                previous = None
                continue
            record = records.get(row.get("replay_record_id"))
            current = {
                "event": _value(
                    row,
                    "replay_option_event_id",
                    row.get("replay_reward_event_id")
                    or (
                        record.reward_event_id
                        if record is not None
                        else None
                    ),
                ),
                "source_episode": _value(
                    row,
                    "replay_option_source_episode",
                    row.get("replay_source_episode")
                    if row.get("replay_source_episode") is not None
                    else (
                        record.source_episode_index
                        if record is not None
                        else None
                    ),
                ),
                "source_step": _value(
                    row,
                    "replay_option_previous_source_step",
                    (
                        record.source_step_index
                        if record is not None
                        else None
                    ),
                ),
                "distance": _value(
                    row,
                    "replay_option_previous_distance",
                    row.get("replay_distance_to_reward")
                    if row.get("replay_distance_to_reward") is not None
                    else (
                        record.distance_to_reward
                        if record is not None
                        else None
                    ),
                ),
            }
            same_option = (
                previous is not None
                and current["event"] is not None
                and current["event"] == previous["event"]
                and current["source_episode"]
                == previous["source_episode"]
            )
            if same_option:
                source_progress = (
                    isinstance(current["source_step"], int)
                    and isinstance(previous["source_step"], int)
                    and current["source_step"]
                    > previous["source_step"]
                )
                potential_progress = (
                    isinstance(current["distance"], int)
                    and isinstance(previous["distance"], int)
                    and current["distance"] < previous["distance"]
                )
                if not source_progress or not potential_progress:
                    violations.append(
                        {
                            "episode": episode_index,
                            "step": step_index,
                            "previous": previous,
                            "current": current,
                        }
                    )
            previous = current
        prior_episodes.append(item)
    return violations


def analyze_episode_file(path) -> dict[str, Any]:
    source = Path(path)
    episodes = _load_jsonl(source)
    result = analyze_v1(source)
    result["progress_violations"] = (
        _temporal_progress_violations(episodes)
    )
    result["diagnostic_version"] = 3
    return result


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
