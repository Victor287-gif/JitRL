"""Extend a completed M5 ten-episode pilot to twenty valid episodes."""

from __future__ import annotations

from main import setup_multiprocessing_for_debug
import trajectory_consistent_replay_resume_runner as resume_runner
from trajectory_consistent_replay_pilot_runner import (
    install_m5_runtime,
    parse_trajectory_replay_args,
)


TARGET_TOTAL_EPISODES = 20


def extension_episode_indices(completed_count: int) -> list[int]:
    return resume_runner.remaining_episode_indices(
        completed_count,
        TARGET_TOTAL_EPISODES,
    )


if __name__ == "__main__":
    install_m5_runtime()
    setup_multiprocessing_for_debug()
    resume_runner.TOTAL_EPISODES = TARGET_TOTAL_EPISODES
    parsed_args = parse_trajectory_replay_args()
    parsed_args.eval_runs = TARGET_TOTAL_EPISODES
    results = resume_runner.M5ResumeEvaluator(
        parsed_args
    ).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)

