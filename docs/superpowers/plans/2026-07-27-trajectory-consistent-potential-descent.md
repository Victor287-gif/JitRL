# M5 Trajectory-Consistent Potential Descent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a trajectory-consistent potential-descent contract that prevents verified replay records from forming globally inconsistent loops.

**Architecture:** Extend `VerifiedRewardSuffixReplay` with an episode-local option ledger keyed by reward event and source episode. Candidate filtering enforces forward source time, strictly decreasing distance, and no state revisit; `JitRLAgent` continues to apply only returned records, so an abstention automatically restores M1.

**Tech Stack:** Python 3, dataclasses, pytest, existing JitRL runner and evaluator.

---

### Task 1: Specify the option contract with failing unit tests

**Files:**
- Modify: `Jericho/tests/test_verified_reward_suffix_replay.py`

- [ ] Add focused tests that construct records from two valid historical
  episodes and assert source locking, strict distance descent, forward source
  time, state-revisit blocking, missing-continuation termination, and clean
  event completion.
- [ ] Run:
  `pytest -q tests/test_verified_reward_suffix_replay.py`
  from `Jericho/`.
- [ ] Confirm the new assertions fail because option fields and filtering do
  not yet exist.
- [ ] Commit the red tests with
  `git commit -m "test: define trajectory-consistent replay contract"`.

### Task 2: Implement the minimal option ledger

**Files:**
- Modify: `Jericho/src/verified_reward_suffix_replay.py`
- Test: `Jericho/tests/test_verified_reward_suffix_replay.py`

- [ ] Add episode-local active option fields, visited-state tracking, blocked
  option keys, counters, and a single termination helper.
- [ ] Filter active-option candidates to the same event and source episode,
  later source step, and smaller distance.
- [ ] Terminate and block when an active option revisits a state or lacks a
  coherent continuation.
- [ ] Terminate successfully when `observe_outcome` confirms the expected
  reward event.
- [ ] Expose option state and counters through `diagnostic_snapshot()` and
  `json_dict()`.
- [ ] Run:
  `pytest -q tests/test_verified_reward_suffix_replay.py`
  and confirm all tests pass.
- [ ] Commit with
  `git commit -m "feat: require monotone trajectory-consistent replay"`.

### Task 3: Persist M5 diagnostics through the agent

**Files:**
- Modify: `Jericho/tests/test_verified_replay_agent.py`
- Modify: `Jericho/src/jitrl_agent.py`

- [ ] First add failing assertions that an option termination diagnostic is
  written to the previous game-history row and the current decision contains
  the active-option snapshot.
- [ ] Run:
  `pytest -q tests/test_verified_replay_agent.py`
  and confirm expected failures.
- [ ] Extend the existing diagnostic merge without changing M1 action
  selection or adding an LLM call.
- [ ] Run:
  `pytest -q tests/test_verified_replay_agent.py`
  and confirm all tests pass.
- [ ] Commit with
  `git commit -m "feat: persist M5 option progress diagnostics"`.

### Task 4: Add an isolated M5 runner and diagnostic

**Files:**
- Create: `Jericho/trajectory_consistent_replay_pilot_runner.py`
- Create: `Jericho/trajectory_consistent_replay_diagnostic.py`
- Create: `Jericho/tests/test_trajectory_consistent_replay_runner.py`
- Create: `Jericho/tests/test_trajectory_consistent_replay_diagnostic.py`

- [ ] Write failing runner tests for exact smoke/formal output paths, ten
  formal runs, M1 confidence advantage, M5 enablement, and unchanged paper
  settings.
- [ ] Write failing diagnostic tests that reject any active-option step whose
  distance does not decrease or source step does not increase.
- [ ] Run both new test files and confirm failures due to missing modules.
- [ ] Implement the runner by specializing `parse_paper_args()` and implement
  a read-only JSONL diagnostic summarizer.
- [ ] Re-run both test files and confirm they pass.
- [ ] Commit with
  `git commit -m "feat: add isolated M5 pilot and diagnostic"`.

### Task 5: Full verification, push, and Server28 smoke

**Files:**
- Verify all M5 source, tests, runner, and documentation.

- [ ] Run the full relevant Server28 suite:
  `pytest -q tests/test_verified_reward_suffix_replay.py tests/test_verified_replay_agent.py tests/test_verified_replay_persistence.py tests/test_verified_replay_runner.py tests/test_trajectory_consistent_replay_runner.py tests/test_trajectory_consistent_replay_diagnostic.py`.
- [ ] Inspect `git diff --check`, `git status --short`, and the exact commit.
- [ ] Push `codex/trajectory-consistent-replay` to the user's fork.
- [ ] Create the isolated Server28 worktree at the exact pushed commit.
- [ ] Run a two-episode smoke with
  `/data/anaconda/bin/conda run --no-capture-output -n jitrl-fuyanzhuo`.
- [ ] Validate both evaluators are 60/60 reflective, fallback is null, cache
  records are nonempty, M5 fields are present, and no explicit 401,
  Unauthorized, API error, or traceback exists.
- [ ] Only after a valid smoke, launch the formal ten-episode experiment in a
  distinct M5 tmux session and install a read-only 30-minute monitor.

