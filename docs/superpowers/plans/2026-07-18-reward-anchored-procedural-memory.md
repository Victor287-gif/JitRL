# Reward-Anchored Procedural Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in, benchmark-agnostic procedural memory that reuses the ordered positive-reward path from the best prior episode and test whether it improves the 10-episode Library mean over 19.2.

**Architecture:** A pure-Python `RewardAnchoredProceduralMemory` derives a cached elite procedure from the current run's existing `episodes.jsonl`. `JitRLAgent` refreshes that cache at episode start and injects only the next unfinished reward anchor into the action prompt; original vector retrieval, reflective scoring, and logit correction receive unchanged inputs.

**Tech Stack:** Python 3, `unittest`, existing JitRL/Jericho code, Git worktrees, Server28 Conda environment, tmux.

## Global Constraints

- RAPM is the only behavioral variable in the pilot.
- Default `enable_rapm` is `False`; all existing entry points preserve baseline behavior.
- Use only episodes produced earlier in the same fresh RAPM run; never preload the 19.2 baseline output.
- Use only positive environment `delta_score`/`reward` to define anchors; never use `llm_step_score` to define them.
- No Library-specific names, routes, targets, or hard-coded solutions in source or prompts.
- Keep Qwen3-32B, 60 steps, 10 episodes, seed 0–9, top-actions 3, temperature 0.8, gamma 0.5, top-k 10, threshold 0.95, exploration rate 0.65, alpha 5, evaluator max tokens 12000, and guiding-prompt updates disabled.
- Run tests and experiments only on Server28 in `/home/userpublic/.conda/envs/jitrl-fuyanzhuo`; local Windows is for code and Git only.
- A pilot counts as improved only if mean score is at least 20.2, the main long-horizon goal occurs in at least 4/10 episodes, and there is no output reuse, API error, Traceback, or configuration drift.

---

### Task 1: Pure reward-anchored procedural memory

**Files:**
- Create: `Jericho/src/reward_anchored_procedural_memory.py`
- Create: `Jericho/tests/test_reward_anchored_procedural_memory.py`

**Interfaces:**
- Consumes: episode dictionaries returned by `CrossEpisodeMemory.load_episodes()` and the current `JitRLAgent.game_history`.
- Produces: `RewardAnchoredProceduralMemory.refresh(episodes)`, `build_hint(game_history)`, and `format_hint(hint)`.

- [ ] **Step 1: Write failing extraction and selection tests**

Create `Jericho/tests/test_reward_anchored_procedural_memory.py` with the following complete cases:

```python
import unittest

from src.reward_anchored_procedural_memory import RewardAnchoredProceduralMemory


def episode(score, steps):
    return {
        "final_score": score,
        "num_steps": len(steps),
        "steps": steps,
    }


class RewardAnchoredProceduralMemoryTests(unittest.TestCase):
    def test_extracts_only_positive_environment_anchors_and_ordered_bridge(self):
        memory = RewardAnchoredProceduralMemory(max_bridge_actions=2)
        memory.refresh([
            episode(7, [
                {"state": "start", "action": "north", "delta_score": 0, "llm_step_score": 9},
                {"state": "hall", "action": "open door", "delta_score": 0},
                {"state": "vault", "action": "take key", "delta_score": 2, "step_summary": "Reached the vault."},
                {"state": "stacks", "action": "take book", "delta_score": 5},
            ])
        ])

        self.assertEqual([anchor["action"] for anchor in memory.anchors], ["take key", "take book"])
        self.assertEqual(memory.anchors[0]["bridge_actions"], ["open door", "take key"])
        self.assertEqual(memory.anchors[1]["bridge_actions"], ["take book"])
        self.assertEqual(memory.anchors[0]["state_cue"], "Reached the vault.")

    def test_selects_highest_score_then_shorter_episode(self):
        memory = RewardAnchoredProceduralMemory()
        long_episode = episode(9, [
            {"action": "wait", "delta_score": 0},
            {"action": "take key", "delta_score": 2},
        ])
        short_episode = episode(9, [{"action": "take book", "delta_score": 5}])
        memory.refresh([episode(8, [{"action": "open door", "delta_score": 1}]), long_episode, short_episode])

        self.assertEqual(memory.elite_score, 9.0)
        self.assertEqual([anchor["action"] for anchor in memory.anchors], ["take book"])

    def test_matches_reward_actions_as_ordered_prefix_and_returns_next_anchor(self):
        memory = RewardAnchoredProceduralMemory()
        memory.refresh([episode(7, [
            {"action": "take key", "delta_score": 2},
            {"action": "open door", "delta_score": 0},
            {"action": "take book", "delta_score": 5},
        ])])
        hint = memory.build_hint([
            {"action": "take coin", "reward": 1},
            {"action": "take key", "reward": 2},
        ])

        self.assertEqual(hint["matched_anchors"], 1)
        self.assertEqual(hint["total_anchors"], 2)
        self.assertEqual(hint["next_anchor"]["action"], "take book")

    def test_returns_none_without_valid_procedure_or_after_completion(self):
        memory = RewardAnchoredProceduralMemory()
        self.assertIsNone(memory.build_hint([]))
        memory.refresh([episode(2, [{"action": "take key", "delta_score": 2}])])
        self.assertIsNone(memory.build_hint([{"action": "take key", "reward": 2}]))

    def test_format_is_bounded_and_reinforces_valid_action_constraint(self):
        memory = RewardAnchoredProceduralMemory(state_cue_limit=20)
        memory.refresh([episode(2, [{"state": "x" * 80, "action": "take key", "delta_score": 2}])])
        text = memory.format_hint(memory.build_hint([]))

        self.assertIn("RAPM PROCEDURAL MEMORY", text)
        self.assertIn("REFERENCE ACTIONS", text)
        self.assertNotIn("x" * 21, text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the new tests on Server28 and verify RED**

After the test file is synchronized to the server worktree, run:

```bash
cd /home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory/Jericho
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest tests.test_reward_anchored_procedural_memory -v
```

Expected: import failure for `src.reward_anchored_procedural_memory`, proving the feature does not yet exist.

- [ ] **Step 3: Implement the minimal pure module**

Create `Jericho/src/reward_anchored_procedural_memory.py` with this behavior and public surface:

```python
from typing import Any, Dict, List, Optional


class RewardAnchoredProceduralMemory:
    def __init__(self, max_bridge_actions: int = 8, state_cue_limit: int = 400):
        self.max_bridge_actions = max_bridge_actions
        self.state_cue_limit = state_cue_limit
        self.elite_score: Optional[float] = None
        self.anchors: List[Dict[str, Any]] = []

    @staticmethod
    def _number(value: Any) -> float:
        try:
            return float(value or 0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _normalize_action(action: Any) -> str:
        return " ".join(str(action or "").lower().split())

    def _state_cue(self, step: Dict[str, Any]) -> str:
        text = step.get("step_summary") or step.get("state") or ""
        return " ".join(str(text).split())[:self.state_cue_limit]

    def _extract_anchors(self, episode: Dict[str, Any]) -> List[Dict[str, Any]]:
        anchors = []
        segment_actions: List[str] = []
        for step in episode.get("steps", []):
            action = " ".join(str(step.get("action") or "").split())
            if action:
                segment_actions.append(action)
            delta_score = self._number(step.get("delta_score", 0))
            if delta_score <= 0:
                continue
            anchors.append({
                "step_num": int(step.get("step_num", len(anchors))),
                "action": action,
                "delta_score": delta_score,
                "state_cue": self._state_cue(step),
                "bridge_actions": segment_actions[-self.max_bridge_actions:],
            })
            segment_actions = []
        return anchors

    def refresh(self, episodes: List[Dict[str, Any]]) -> None:
        candidates = []
        for index, episode in enumerate(episodes or []):
            anchors = self._extract_anchors(episode)
            if not anchors:
                continue
            score = self._number(episode.get("final_score", 0))
            num_steps = int(episode.get("num_steps", len(episode.get("steps", []))))
            candidates.append((score, -num_steps, -index, anchors))
        if not candidates:
            self.elite_score = None
            self.anchors = []
            return
        score, _negative_steps, _negative_index, anchors = max(candidates, key=lambda item: item[:3])
        self.elite_score = score
        self.anchors = anchors

    def _matched_prefix(self, game_history: List[Dict[str, Any]]) -> int:
        positive_actions = [
            self._normalize_action(step.get("action"))
            for step in game_history or []
            if self._number(step.get("delta_score", step.get("reward", 0))) > 0
        ]
        cursor = 0
        matched = 0
        for anchor in self.anchors:
            target = self._normalize_action(anchor.get("action"))
            while cursor < len(positive_actions) and positive_actions[cursor] != target:
                cursor += 1
            if cursor >= len(positive_actions):
                return matched
            cursor += 1
            matched += 1
        return matched

    def build_hint(self, game_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not self.anchors:
            return None
        matched = self._matched_prefix(game_history)
        if matched >= len(self.anchors):
            return None
        return {
            "elite_score": self.elite_score,
            "matched_anchors": matched,
            "total_anchors": len(self.anchors),
            "next_anchor": self.anchors[matched],
        }

    def format_hint(self, hint: Optional[Dict[str, Any]]) -> str:
        if not hint:
            return ""
        anchor = hint["next_anchor"]
        bridge = " -> ".join(anchor["bridge_actions"])
        return (
            "[RAPM PROCEDURAL MEMORY]\n"
            f"Best prior episode score: {hint['elite_score']:g}\n"
            f"Completed reward anchors: {hint['matched_anchors']}/{hint['total_anchors']}\n"
            f"Next reward anchor action: {anchor['action']} (+{anchor['delta_score']:g})\n"
            f"State cue from the successful episode: {anchor['state_cue']}\n"
            f"Successful bridge actions: {bridge}\n"
            "Use this only as a high-level procedural hint. The current state and REFERENCE ACTIONS "
            "take priority; never issue an unavailable action or repeat a failed action blindly."
        )
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the same Server28 unittest command. Expected: 5 tests, `OK`.

- [ ] **Step 5: Commit the pure module**

```bash
git add Jericho/src/reward_anchored_procedural_memory.py Jericho/tests/test_reward_anchored_procedural_memory.py
git commit -m "feat: add reward anchored procedural memory"
```

---

### Task 2: Opt-in agent prompt integration

**Files:**
- Modify: `Jericho/src/jitrl_agent.py:1-100,423-562`
- Modify: `Jericho/main.py:50-72`
- Create: `Jericho/tests/test_rapm_agent_integration.py`

**Interfaces:**
- Consumes: `RewardAnchoredProceduralMemory` from Task 1 and `CrossEpisodeMemory.load_episodes()`.
- Produces: `JitRLAgent.enable_rapm`, `JitRLAgent.rapm`, a refreshed elite cache per episode, and a prompt-only RAPM block.

- [ ] **Step 1: Write failing integration tests**

Create tests that stub API helpers before importing `src.jitrl_agent`, patch `CrossEpisodeMemory`, and assert all of the following exact behaviors:

```python
def test_agent_defaults_rapm_off_and_preserves_prompt():
    args = make_args(enable_rapm=False)
    with patch.object(agent_module, "CrossEpisodeMemory"):
        agent = agent_module.JitRLAgent(args)
    _system, user, memory_text = agent.get_prompts(SimpleNamespace(state="Lobby"), info={})
    assert "RAPM PROCEDURAL MEMORY" not in user
    assert "RAPM PROCEDURAL MEMORY" not in memory_text


def test_start_episode_refreshes_only_current_run_episodes():
    args = make_args(enable_rapm=True)
    with patch.object(agent_module, "CrossEpisodeMemory") as memory_class:
        memory_class.return_value.load_episodes.return_value = [elite_episode()]
        agent = agent_module.JitRLAgent(args)
        with patch.object(agent.rapm, "refresh") as refresh:
            agent.start_episode()
    refresh.assert_called_once_with([elite_episode()])


def test_enabled_rapm_adds_prompt_hint_but_not_vector_memory_text():
    args = make_args(enable_rapm=True)
    with patch.object(agent_module, "CrossEpisodeMemory") as memory_class:
        memory_class.return_value.load_episodes.return_value = [elite_episode()]
        agent = agent_module.JitRLAgent(args)
        agent.start_episode()
    _system, user, memory_text = agent.get_prompts(SimpleNamespace(state="Lobby"), info={})
    assert "RAPM PROCEDURAL MEMORY" in user
    assert "RAPM PROCEDURAL MEMORY" not in memory_text


def test_main_parser_defaults_rapm_off():
    with patch.object(sys, "argv", ["main.py"]):
        args = main_module.parse_args()
    assert args.enable_rapm is False
```

The shared `make_args` must explicitly supply `use_valid_actions=False`, `confidence_mode="verbalized"`, `top_actions=3`, `max_memory=20`, all existing exploration/retrieval fields required by `JitRLAgent`, and a temporary output path.

- [ ] **Step 2: Run the integration tests on Server28 and verify RED**

```bash
cd /home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory/Jericho
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest tests.test_rapm_agent_integration -v
```

Expected: failures because `enable_rapm`, `rapm`, and the parser flag are absent.

- [ ] **Step 3: Add the minimal integration**

Apply these exact structural changes:

```python
# jitrl_agent.py import
from .reward_anchored_procedural_memory import RewardAnchoredProceduralMemory

# __init__ after the existing flags
self.enable_rapm = getattr(self.args, "enable_rapm", False)
self.rapm = None

# __init__ after CrossEpisodeMemory is constructed
if self.enable_rapm:
    self.rapm = RewardAnchoredProceduralMemory()

# start_episode after histories are cleared
if self.rapm is not None and self.cross_mem is not None:
    self.rapm.refresh(self.cross_mem.load_episodes())

# get_prompts before constructing either confidence-mode user_prompt
rapm_text = ""
if self.rapm is not None:
    rapm_hint = self.rapm.build_hint(self.game_history)
    rapm_text = self.rapm.format_hint(rapm_hint)
    if rapm_hint:
        print(
            f"[RAPM] elite_score={rapm_hint['elite_score']:g} "
            f"next_anchor={rapm_hint['matched_anchors']} "
            f"matched={rapm_hint['matched_anchors']}/{rapm_hint['total_anchors']}"
        )
rapm_prompt_block = f"\n\n{rapm_text}" if rapm_text else ""
```

Insert `{rapm_prompt_block}` immediately after `{memory_text}` in both user-prompt templates. Do not append it to `memory_text` and do not alter `update_scores`.

Add the parser flag:

```python
parser.add_argument(
    "--enable_rapm",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="Enable reward-anchored procedural memory hints from prior episodes in the same run.",
)
```

- [ ] **Step 4: Run focused and full tests and verify GREEN**

```bash
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest tests.test_rapm_agent_integration -v
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest discover -s tests -v
```

Expected: focused tests `OK`; full suite includes the previous 15 tests plus all RAPM tests with zero failures.

- [ ] **Step 5: Commit the integration**

```bash
git add Jericho/src/jitrl_agent.py Jericho/main.py Jericho/tests/test_rapm_agent_integration.py
git commit -m "feat: inject procedural reward anchors into action prompts"
```

---

### Task 3: Locked RAPM pilot runner and isolation guard

**Files:**
- Create: `Jericho/rapm_pilot_runner.py`
- Create: `Jericho/tests/test_rapm_pilot_runner.py`

**Interfaces:**
- Consumes: `paper_library_runner.parse_paper_args()` and `GameEvaluator`.
- Produces: `parse_rapm_args()` and `ensure_fresh_output(path)` for an isolated 10-episode run.

- [ ] **Step 1: Write failing runner tests**

Create tests that import the runner with an evaluation stub and assert:

```python
def test_rapm_runner_locks_single_variable_configuration():
    with patch.object(sys, "argv", ["rapm_pilot_runner.py"]):
        args = runner.parse_rapm_args()
    assert args.output_path == "output/exp_rapm_qwen3_library_10"
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.env_step_limit == 60
    assert args.llm_model == "qwen3-32b"
    assert args.eval_llm_model == "qwen3-32b"
    assert args.eval_max_tokens == 12000
    assert args.top_actions == 3
    assert args.gamma == 0.5
    assert args.retrieval_top_k == 10
    assert args.retrieval_threshold == 0.95
    assert args.exploration_rate == 0.65
    assert args.exploration_alpha == 5.0
    assert args.update_guiding_prompt is False
    assert args.enable_cross_mem is True
    assert args.enable_rapm is True


def test_fresh_output_guard_rejects_nonempty_directory():
    with tempfile.TemporaryDirectory() as path:
        Path(path, "old.txt").write_text("old", encoding="utf-8")
        with pytest_or_unittest_assert_raises(RuntimeError):
            runner.ensure_fresh_output(path)
```

Implement the second assertion with `unittest.TestCase.assertRaises`, not a pytest dependency.

- [ ] **Step 2: Run the runner tests on Server28 and verify RED**

```bash
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest tests.test_rapm_pilot_runner -v
```

Expected: import failure because `rapm_pilot_runner.py` does not yet exist.

- [ ] **Step 3: Implement the locked runner**

```python
"""Run an isolated 10-episode RAPM Library pilot."""

import os

from main import setup_multiprocessing_for_debug
from paper_library_runner import parse_paper_args
from src.evaluation import GameEvaluator


RAPM_OUTPUT_PATH = "output/exp_rapm_qwen3_library_10"


def ensure_fresh_output(path):
    if os.path.isdir(path) and os.listdir(path):
        raise RuntimeError(f"RAPM output directory is not empty: {path}")


def parse_rapm_args():
    args = parse_paper_args()
    args.game_name = "library"
    args.output_path = RAPM_OUTPUT_PATH
    args.eval_runs = 10
    args.seed = 0
    args.llm_model = "qwen3-32b"
    args.eval_llm_model = "qwen3-32b"
    args.eval_max_tokens = 12000
    args.confidence_mode = "verbalized"
    args.enable_cross_mem = True
    args.update_guiding_prompt = False
    args.enable_rapm = True
    return args


if __name__ == "__main__":
    setup_multiprocessing_for_debug()
    parsed_args = parse_rapm_args()
    ensure_fresh_output(parsed_args.output_path)
    results = GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
```

- [ ] **Step 4: Run runner and full tests and verify GREEN**

```bash
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest tests.test_rapm_pilot_runner -v
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest discover -s tests -v
```

Expected: all tests `OK`, with no network/API calls.

- [ ] **Step 5: Commit the runner**

```bash
git add Jericho/rapm_pilot_runner.py Jericho/tests/test_rapm_pilot_runner.py
git commit -m "test: lock isolated RAPM Library pilot"
```

---

### Task 4: Self-review, synchronize, and launch on Server28

**Files:**
- Modify only if review finds a concrete defect in the files from Tasks 1–3.
- Read: `docs/superpowers/specs/2026-07-18-reward-anchored-procedural-memory-design.md`
- Read: `docs/superpowers/plans/2026-07-18-reward-anchored-procedural-memory.md`

**Interfaces:**
- Consumes: the committed local RAPM branch and the user fork `Victor287-gif/JitRL.git`.
- Produces: a clean Server28 worktree, verified tests, a detached tmux experiment, and analyzable output.

- [ ] **Step 1: Review the diff against every spec constraint**

Run locally:

```bash
git diff codex/reflective-credit-pilot...HEAD --check
git diff codex/reflective-credit-pilot...HEAD -- Jericho/src Jericho/tests Jericho/main.py Jericho/rapm_pilot_runner.py
```

Confirm no Library entities or hard-coded routes appear in production code, `update_scores` is unchanged, RAPM defaults off, and the only action-selection change is the prompt block.

- [ ] **Step 2: Run final Server28 verification before pushing the experiment commit**

```bash
cd /home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory/Jericho
/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python -m unittest discover -s tests -v
```

Expected: zero failures and zero errors.

- [ ] **Step 3: Push the local feature branch to the user fork**

```bash
git push -u origin codex/reward-anchored-procedural-memory
```

- [ ] **Step 4: Create or refresh the Server28 worktree from the pushed branch**

```bash
cd /home/userpublic/JitRL
git fetch origin codex/reward-anchored-procedural-memory
git worktree add /home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory -b codex/reward-anchored-procedural-memory origin/codex/reward-anchored-procedural-memory
```

If the server branch/worktree already exists from RED/GREEN synchronization, fetch and fast-forward it instead; do not reset or delete it.

- [ ] **Step 5: Verify fresh output and launch the pilot in tmux**

```bash
cd /home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory/Jericho
test ! -e output/exp_rapm_qwen3_library_10 || test -z "$(find output/exp_rapm_qwen3_library_10 -mindepth 1 -print -quit)"
tmux new-session -d -s jitrl_rapm_10 "/home/userpublic/.conda/envs/jitrl-fuyanzhuo/bin/python rapm_pilot_runner.py 2>&1 | tee rapm_pilot_console.log"
```

Expected immediately after launch: `tmux has-session -t jitrl_rapm_10` exits 0 and the log contains the locked output path without Traceback.

- [ ] **Step 6: Analyze only after all 10 episodes finish**

Compute scores, mean, standard deviation, first/last five means, RAPM hint coverage, elite changes, next-anchor completions, repeat ratios, main-goal count, API errors, and Tracebacks. Compare against the predeclared baseline 19.2 and success thresholds; do not restart or cherry-pick failed episodes.

- [ ] **Step 7: Report only evidence-backed outcome**

If mean is at least 20.2 and main-goal count is at least 4/10 with a clean run, report the self-developed RAPM improvement and propose a confirmatory run. Otherwise, keep the result classified as unsuccessful, diagnose one RAPM failure mode, and do not add a second component without a new design decision.
