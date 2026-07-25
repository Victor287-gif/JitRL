"""Read-only offline diagnostics for residual-coverage memory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.residual_coverage import ResidualCoverageMemory


def load_episodes(path):
    episodes = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSONL row {line_number}: {exc}"
                ) from exc
            episodes.append(item)
    return episodes


def analyze_episodes(episodes, gamma=0.5):
    memory = ResidualCoverageMemory.from_episodes(
        episodes, gamma=gamma, kappa=1.0
    )
    occurrence_counts = Counter()
    episode_coverage = Counter()
    for (episode_index, _), occurrences in memory.occurrences.items():
        for occurrence in occurrences:
            occurrence_counts[occurrence.achievement_id] += 1
            episode_coverage[episode_index] += 1

    opening_target = memory.select_target(
        current_state=(
            "Lobby circulation desk attendant. "
            "The player carries an ID card."
        ),
        current_score=0,
        step_count=0,
    )
    achievements = []
    for achievement_id in sorted(memory.achievements):
        prototype = memory.achievements[achievement_id]
        achievements.append(
            {
                "achievement_id": achievement_id,
                "reward": prototype.reward,
                "support": prototype.support,
                "successful_actions": dict(
                    sorted(prototype.successful_actions.items())
                ),
                "median_success_step": prototype.median_success_step,
                "best_final_score": prototype.best_final_score,
                "prerequisite_achievement_ids": sorted(
                    prototype.prerequisite_achievement_ids
                ),
                "occurrence_count": occurrence_counts[achievement_id],
            }
        )

    return {
        "total_rows": len(episodes),
        "valid_episodes": len(episodes) - memory.invalid_episode_count,
        "invalid_episodes": memory.invalid_episode_count,
        "scores": [
            episode.get("final_score")
            for episode in episodes
            if memory._valid_episode(episode)
        ],
        "achievement_count": len(memory.achievements),
        "achievements": achievements,
        "episode_achievement_counts": {
            str(index): episode_coverage[index]
            for index in sorted(episode_coverage)
        },
        "opening_target": (
            {
                "achievement_id": opening_target.achievement_id,
                "reward": opening_target.reward,
                "support": opening_target.support,
                "successful_actions": dict(
                    sorted(opening_target.successful_actions.items())
                ),
                "priority": memory.current_target_priority,
            }
            if opening_target
            else None
        ),
    }


def analyze_episode_file(path, gamma=0.5):
    return analyze_episodes(load_episodes(path), gamma=gamma)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-jsonl", required=True)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    summary = analyze_episode_file(args.episodes_jsonl, args.gamma)
    if args.json:
        print(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return

    print(
        f"Valid episodes: {summary['valid_episodes']}/"
        f"{summary['total_rows']}"
    )
    print(f"Scores: {summary['scores']}")
    print(f"Achievement prototypes: {summary['achievement_count']}")
    for item in summary["achievements"]:
        print(
            f"- {item['achievement_id']}: reward={item['reward']}, "
            f"support={item['support']}, "
            f"actions={item['successful_actions']}, "
            f"median_step={item['median_success_step']}"
        )
    print(f"Opening target: {summary['opening_target']}")


if __name__ == "__main__":
    main()
