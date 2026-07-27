"""Resume the isolated M5 formal pilot from valid persisted episodes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import time

from main import setup_multiprocessing_for_debug
from src.evaluation import GameEvaluator
from src.jitrl_agent import JitRLAgent
from trajectory_consistent_replay_pilot_runner import (
    install_m5_runtime,
    parse_trajectory_replay_args,
)


TOTAL_EPISODES = 10


def _valid_episode(item) -> bool:
    steps = item.get("steps") if isinstance(item, dict) else None
    return (
        isinstance(steps, list)
        and len(steps) == 60
        and item.get("step_score_source") == "llm_reflective"
        and item.get("evaluator_valid_steps") == 60
        and item.get("evaluator_fallback_reason") is None
    )


def load_valid_scores(path) -> list[float]:
    source = Path(path)
    if not source.exists():
        return []
    scores = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if _valid_episode(item):
                scores.append(float(item.get("final_score", 0) or 0))
    return scores


def remaining_episode_indices(
    completed_count: int,
    total_episodes: int,
) -> list[int]:
    completed = max(0, int(completed_count))
    total = max(0, int(total_episodes))
    return list(range(min(completed, total), total))


class M5ResumeEvaluator(GameEvaluator):
    def run_evaluation(self):
        print("\n--- RESUMING M5 EVALUATION ---")
        print(f"Game: {self.args.game_name}")
        print(f"Target total episodes: {TOTAL_EPISODES}")

        model_slug = self.args.llm_model.replace("/", "_").replace(
            "\\",
            "_",
        )
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_dir = os.path.join(
            self.base_output_path,
            self.args.agent_type,
            model_slug,
            timestamp,
        )
        os.makedirs(self.log_dir, exist_ok=True)
        agent = JitRLAgent(self.args, guiding_prompt="")
        scores = load_valid_scores(agent.cross_mem.episodes_path)
        if len(scores) > TOTAL_EPISODES:
            raise RuntimeError(
                "m5_resume_found_more_than_target_valid_episodes"
            )
        start_index = len(scores)
        print(f"Valid persisted episodes: {start_index}")
        print(
            "Remaining episode indices: "
            f"{remaining_episode_indices(start_index, TOTAL_EPISODES)}"
        )

        summary_data = {}
        for episode_index in remaining_episode_indices(
            start_index,
            TOTAL_EPISODES,
        ):
            print(
                f"\nResuming episode {episode_index + 1}/"
                f"{TOTAL_EPISODES} (seed {self.args.seed + episode_index})"
            )
            current_score, _ = self.run_game_episode(
                agent,
                episode_num=episode_index,
            )
            scores.append(float(current_score))
            print(
                f"Episode {episode_index + 1}/{TOTAL_EPISODES} "
                f"finished. Score: {current_score}"
            )
            summary_data = self._write_resume_summary(
                scores,
                timestamp,
                start_index,
            )

        if not summary_data:
            summary_data = self._write_resume_summary(
                scores,
                timestamp,
                start_index,
            )
        return summary_data

    def _write_resume_summary(
        self,
        scores,
        timestamp,
        start_index,
    ):
        average = statistics.mean(scores) if scores else 0.0
        deviation = (
            statistics.stdev(scores) if len(scores) > 1 else 0.0
        )
        summary_data = {
            "individual_scores": scores,
            "average_score": average,
            "stdev_score": deviation,
            "target_total_episodes": TOTAL_EPISODES,
            "resume_start_index": start_index,
            "completed_episodes": len(scores),
            "timestamp_evaluation_session_start": timestamp,
            "timestamp_summary_created": time.strftime(
                "%Y%m%d-%H%M%S"
            ),
            "all_args": vars(self.args),
            "success": len(scores) == TOTAL_EPISODES,
        }
        destination = os.path.join(
            self.log_dir,
            f"evaluation_summary_resume_{timestamp}.json",
        )
        with open(destination, "w", encoding="utf-8") as handle:
            json.dump(summary_data, handle, indent=4)
        print(
            f"Scores now: {scores}; mean={average:.2f}; "
            f"completed={len(scores)}/{TOTAL_EPISODES}"
        )
        return summary_data


if __name__ == "__main__":
    install_m5_runtime()
    setup_multiprocessing_for_debug()
    parsed_args = parse_trajectory_replay_args()
    parsed_args.eval_runs = TOTAL_EPISODES
    results = M5ResumeEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
