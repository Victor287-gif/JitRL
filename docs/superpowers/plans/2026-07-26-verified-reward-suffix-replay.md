# Verified Reward-Suffix Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a conservative M4 policy that overrides M1 only when an exact anchored historical state and currently valid action certify a short suffix leading to positive environment reward.

**Architecture:** A focused `VerifiedRewardSuffixReplay` component compiles valid reflective episodes into deterministic replay records indexed by normalized state. `JitRLAgent` keeps the original LLM and M1 confidence-advantage path, then optionally replaces the final action with an eligible replay record and validates the transition on the next state. Cross-episode persistence stores a separate replay cache and a fixed diagnostic allowlist.

**Tech Stack:** Python 3.12, pytest, dataclasses, JSON/JSONL, existing JitRL agent and reflective evaluator, Server28 Anaconda environment `jitrl-fuyanzhuo`.

---

## File Structure

- Create `Jericho/src/verified_reward_suffix_replay.py`: pure compilation,
  indexing, ranking, episode-local verification ledger, and JSON persistence.
- Modify `Jericho/src/jitrl_agent.py`: optional M4 lifecycle, final-action
  override, transition verification, reward observation, and diagnostics.
- Modify `Jericho/src/cross_episode_memory.py`: persist only the fixed M4
  step-diagnostic allowlist.
- Modify `Jericho/main.py`: disabled-by-default M4 CLI flags.
- Create `Jericho/verified_replay_pilot_runner.py`: isolated paper-configured
  smoke/formal entry point.
- Create `Jericho/verified_replay_diagnostic.py`: read-only offline feasibility
  analysis.
- Create `Jericho/tests/test_verified_reward_suffix_replay.py`: pure component
  tests.
- Create `Jericho/tests/test_verified_replay_agent.py`: M1/M4 integration tests.
- Create `Jericho/tests/test_verified_replay_persistence.py`: CLI and episode
  diagnostic tests.
- Create `Jericho/tests/test_verified_replay_runner.py`: output and configuration
  isolation tests.
- Create `Jericho/tests/test_verified_replay_diagnostic.py`: read-only diagnostic
  tests.

### Task 1: Compile Valid Episodes Into Reward-Suffix Records

**Files:**
- Create: `Jericho/src/verified_reward_suffix_replay.py`
- Create: `Jericho/tests/test_verified_reward_suffix_replay.py`

- [ ] **Step 1: Write failing episode-validation and horizon tests**

```python
from src.verified_reward_suffix_replay import VerifiedRewardSuffixReplay


def episode(final_score=15, source="llm_reflective", valid_steps=4,
            fallback=None):
    steps = [
        {"step_num": 0, "state": "Lobby circulation desk with an attendant waiting beside the wooden counter.",
         "action": "give card id", "delta_score": 0},
        {"step_num": 1, "state": "The library lobby contains a circulation desk and several heavy doors.",
         "action": "west", "delta_score": 0},
        {"step_num": 2, "state": "A computer lab hums with printers and a frustrated technician nearby.",
         "action": "ask technician about gate", "delta_score": 0},
        {"step_num": 3, "state": "The technician stands beside several printers and a closed manual.",
         "action": "examine printers", "delta_score": 5},
    ]
    return {
        "final_score": final_score,
        "step_score_source": source,
        "evaluator_valid_steps": valid_steps,
        "evaluator_fallback_reason": fallback,
        "steps": steps,
    }


def test_compile_accepts_only_valid_reflective_episode():
    replay = VerifiedRewardSuffixReplay.from_episodes([
        episode(),
        episode(source="fallback"),
        episode(valid_steps=3),
        episode(fallback="truncated"),
    ], reward_horizon=2)
    assert replay.valid_episode_count == 1
    assert replay.invalid_episode_count == 3


def test_compile_keeps_only_steps_within_reward_horizon():
    replay = VerifiedRewardSuffixReplay.from_episodes(
        [episode()], reward_horizon=2
    )
    source_steps = {record.source_step_index for record in replay.records}
    assert source_steps == {1, 2, 3}
```

- [ ] **Step 2: Run tests on Server28 and verify RED**

Run:

```bash
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo \
  python -m pytest tests/test_verified_reward_suffix_replay.py -q
```

Expected: collection fails because `src.verified_reward_suffix_replay` does not
exist.

- [ ] **Step 3: Implement normalization, dataclass, validation, and compilation**

```python
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_state(text):
    if not isinstance(text, str):
        return ""
    return " ".join(_TOKEN_RE.findall(text.lower()))


@dataclass
class ReplayRecord:
    record_id: str
    reward_event_id: str
    source_episode_index: int
    source_final_score: float
    source_step_index: int
    reward_step_index: int
    distance_to_reward: int
    reward: float
    state_key: str
    action: str
    next_state_key: str
    supporting_episode_ids: set[int] = field(default_factory=set)


class VerifiedRewardSuffixReplay:
    @classmethod
    def from_episodes(cls, episodes, reward_horizon=12,
                      min_state_tokens=8):
        replay = cls(reward_horizon, min_state_tokens)
        replay.rebuild(list(episodes or []))
        return replay

    def rebuild(self, episodes):
        self.records = []
        self.valid_episode_count = 0
        self.invalid_episode_count = 0
        for episode_index, item in enumerate(episodes):
            if not self._valid_episode(item):
                self.invalid_episode_count += 1
                continue
            self.valid_episode_count += 1
            self._compile_episode(episode_index, item)
        self._merge_support()
        self._build_index()
        self.reset_episode()
```

`_compile_episode` must locate every positive `delta_score`, compile start
indices from `max(0, reward_step - reward_horizon)` through the reward step,
and create stable SHA-1-based IDs.

- [ ] **Step 4: Run tests and verify GREEN**

Expected: both tests pass.

- [ ] **Step 5: Commit Task 1**

```bash
git add Jericho/src/verified_reward_suffix_replay.py \
  Jericho/tests/test_verified_reward_suffix_replay.py
git commit -m "feat: compile verified reward suffix records"
```

### Task 2: Enforce Anchors, Valid Actions, and Deterministic Ranking

**Files:**
- Modify: `Jericho/src/verified_reward_suffix_replay.py`
- Modify: `Jericho/tests/test_verified_reward_suffix_replay.py`

- [ ] **Step 1: Add failing anchor and loop-exclusion tests**

```python
def test_short_transient_state_and_zero_reward_self_loop_are_excluded():
    item = episode()
    item["steps"][1]["state"] = "Taken."
    item["steps"][2]["state"] = item["steps"][3]["state"]
    item["steps"][2]["delta_score"] = 0
    replay = VerifiedRewardSuffixReplay.from_episodes([item], reward_horizon=3)
    assert {r.source_step_index for r in replay.records} == {0, 3}
```

- [ ] **Step 2: Add failing exact-state, valid-action, and ranking tests**

```python
def test_recommend_requires_exact_anchor_and_current_valid_action():
    low = episode(final_score=15)
    high = episode(final_score=21)
    high["steps"][0]["action"] = "give id card"
    replay = VerifiedRewardSuffixReplay.from_episodes([low, high])
    state = high["steps"][0]["state"]

    assert replay.recommend(state + " changed", ["give id card"]) is None
    assert replay.recommend(state, ["west"]) is None
    assert replay.recommend(state, ["give card id", "give id card"]).action == (
        "give id card"
    )
```

- [ ] **Step 3: Run tests and verify RED**

Expected: transient/self-loop records remain or `recommend` is absent.

- [ ] **Step 4: Implement anchor filtering and deterministic selection**

```python
def recommend(self, state, valid_actions):
    self.verify_pending_state(state)
    state_key = normalize_state(state)
    normalized_valid = {
        normalize_action(action): action for action in (valid_actions or [])
    }
    candidates = [
        record for record in self._index.get(state_key, [])
        if record.action in normalized_valid
        and record.record_id not in self.blocked_record_ids
        and record.reward_event_id not in self.blocked_event_ids
        and record.reward_event_id not in self.completed_event_ids
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda record: (
        -record.source_final_score,
        record.distance_to_reward,
        -record.reward,
        -record.support,
        record.source_step_index,
        record.record_id,
    ))
```

Use the original current valid-action spelling when returning the action to
the agent.

- [ ] **Step 5: Run tests and verify GREEN**

- [ ] **Step 6: Commit Task 2**

```bash
git add Jericho/src/verified_reward_suffix_replay.py \
  Jericho/tests/test_verified_reward_suffix_replay.py
git commit -m "feat: gate replay on exact executable states"
```

### Task 3: Add Runtime Verification and Reward Extinction

**Files:**
- Modify: `Jericho/src/verified_reward_suffix_replay.py`
- Modify: `Jericho/tests/test_verified_reward_suffix_replay.py`

- [ ] **Step 1: Add failing transition-verification tests**

```python
def test_transition_mismatch_blocks_record_for_episode():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    record = replay.recommend(
        episode()["steps"][0]["state"], ["give card id"]
    )
    replay.mark_applied(record, base_action="west")
    result = replay.verify_pending_state("A different and unrelated room.")
    assert result["verified"] is False
    assert record.record_id in replay.blocked_record_ids
    assert replay.applied_count == 1
    assert replay.transition_failure_count == 1
```

- [ ] **Step 2: Add failing terminal-event extinction tests**

```python
def test_positive_terminal_reward_extinguishes_all_event_prefixes():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    terminal = next(r for r in replay.records if r.distance_to_reward == 0)
    replay.mark_applied(terminal, base_action="west")
    result = replay.observe_outcome(
        state=episode()["steps"][3]["state"],
        action="examine printers",
        delta_score=5,
    )
    assert result["event_completed"] is True
    assert terminal.reward_event_id in replay.completed_event_ids
    assert replay.recommend(
        episode()["steps"][2]["state"],
        ["ask technician about gate"],
    ) is None
```

- [ ] **Step 3: Run tests and verify RED**

- [ ] **Step 4: Implement the episode-local ledger**

`reset_episode` initializes:

```python
self.completed_event_ids = set()
self.blocked_event_ids = set()
self.blocked_record_ids = set()
self.pending_record = None
self.opportunity_count = 0
self.applied_count = 0
self.disagreement_count = 0
self.transition_success_count = 0
self.transition_failure_count = 0
self.reward_completion_count = 0
```

`mark_applied`, `verify_pending_state`, and `observe_outcome` update one fixed
diagnostic snapshot and never throw on missing data.

- [ ] **Step 5: Run tests and verify GREEN**

- [ ] **Step 6: Add atomic JSON persistence tests**

```python
def test_cache_json_round_trip(tmp_path):
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    path = tmp_path / "verified_reward_suffix_cache.json"
    replay.save(path)
    payload = json.loads(path.read_text())
    assert payload["version"] == 1
    assert len(payload["records"]) == len(replay.records)
```

- [ ] **Step 7: Implement `json_dict` and atomic `save`**

Write to `<path>.tmp`, then replace the destination.

- [ ] **Step 8: Commit Task 3**

```bash
git add Jericho/src/verified_reward_suffix_replay.py \
  Jericho/tests/test_verified_reward_suffix_replay.py
git commit -m "feat: verify replay transitions and extinguish rewards"
```

### Task 4: Integrate M4 After the Unchanged M1 Policy

**Files:**
- Modify: `Jericho/src/jitrl_agent.py`
- Create: `Jericho/tests/test_verified_replay_agent.py`

- [ ] **Step 1: Write failing disabled-path and override tests**

```python
def test_m4_disabled_preserves_m1_action():
    agent = bare_agent(enabled=False)
    assert agent._apply_verified_replay(
        state="Lobby", base_action="west", info={"valid": ["west"]}
    ) == "west"


def test_verified_replay_overrides_only_with_valid_record():
    record = SimpleNamespace(
        action="give card id",
        record_id="r1",
        reward_event_id="key",
        source_episode_index=3,
        source_final_score=21,
        distance_to_reward=0,
        reward=5,
        next_state_key="the attendant gives you a key",
    )
    replay = Mock()
    replay.recommend.return_value = record
    agent = bare_agent(enabled=True, replay=replay)
    action = agent._apply_verified_replay(
        state="Lobby circulation attendant at the wooden desk.",
        base_action="west",
        info={"valid": ["west", "give card id"]},
    )
    assert action == "give card id"
    replay.mark_applied.assert_called_once_with(record, base_action="west")
```

- [ ] **Step 2: Run tests and verify RED**

- [ ] **Step 3: Add constructor and lifecycle integration**

Add disabled-by-default fields:

```python
self.verified_reward_suffix_replay = getattr(
    self.args, "verified_reward_suffix_replay", False
)
self.verified_replay_horizon = getattr(
    self.args, "verified_replay_horizon", 12
)
self.verified_replay_min_state_tokens = getattr(
    self.args, "verified_replay_min_state_tokens", 8
)
```

When enabled with cross-memory, rebuild from `cross_mem.load_episodes()` at
construction, episode start, and immediately after a valid episode is
persisted at episode end.

- [ ] **Step 4: Apply replay after M1 corrected-logit selection**

In `generate_action`, preserve the final M1 action as `base_action`, call
`_apply_verified_replay`, then store the actual action and M4 diagnostic
snapshot in game history.

- [ ] **Step 5: Connect reward and next-state verification**

At the beginning of `_apply_verified_replay`, call
`verify_pending_state(current_state)`. In `update_game_history_reward`, compute
the existing delta score and call:

```python
self.verified_replay.observe_outcome(
    state=row.get("state", ""),
    action=row.get("action", ""),
    delta_score=delta,
)
```

Merge the returned event and diagnostic snapshot into the last game-history
row.

- [ ] **Step 6: Run M4 agent tests plus M1 policy tests**

```bash
python -m pytest \
  tests/test_verified_replay_agent.py \
  tests/test_paper_faithful_policy.py -q
```

Expected: all pass; M1 tests are unchanged.

- [ ] **Step 7: Commit Task 4**

```bash
git add Jericho/src/jitrl_agent.py \
  Jericho/tests/test_verified_replay_agent.py
git commit -m "feat: apply verified replay after M1 selection"
```

### Task 5: Add CLI and Persist Fixed Diagnostics

**Files:**
- Modify: `Jericho/main.py`
- Modify: `Jericho/src/cross_episode_memory.py`
- Create: `Jericho/tests/test_verified_replay_persistence.py`

- [ ] **Step 1: Write failing parser-default test**

```python
def test_main_parser_defaults_verified_replay_off():
    with patch.object(sys, "argv", ["main.py"]):
        args = main.parse_args()
    assert args.verified_reward_suffix_replay is False
    assert args.verified_replay_horizon == 12
    assert args.verified_replay_min_state_tokens == 8
```

- [ ] **Step 2: Write failing diagnostic-persistence test**

Construct one `CrossEpisodeMemory` instance with a patched evaluator and assert
that `base_action`, `replay_applied`, `replay_record_id`,
`replay_reward_event_id`, `replay_transition_verified`, and
`replay_block_reason`, `replay_inventory`, and `replay_valid_actions` survive
in `episode["steps"][0]`.

- [ ] **Step 3: Run tests and verify RED**

- [ ] **Step 4: Add CLI flags**

```python
parser.add_argument(
    "--verified_reward_suffix_replay",
    action=argparse.BooleanOptionalAction,
    default=False,
)
parser.add_argument("--verified_replay_horizon", type=int, default=12)
parser.add_argument(
    "--verified_replay_min_state_tokens", type=int, default=8
)
```

- [ ] **Step 5: Persist a fixed allowlist**

Copy only the M4 fields defined in the design from each source game-history
entry into the corresponding persisted step. Do not modify reflective score
fields or evaluator failure behavior.

- [ ] **Step 6: Run persistence and evaluator tests**

Expected: M4 tests and all reflective evaluator tests pass.

- [ ] **Step 7: Commit Task 5**

```bash
git add Jericho/main.py Jericho/src/cross_episode_memory.py \
  Jericho/tests/test_verified_replay_persistence.py
git commit -m "feat: persist verified replay diagnostics"
```

### Task 6: Add Isolated Runner and Read-Only Diagnostic

**Files:**
- Create: `Jericho/verified_replay_pilot_runner.py`
- Create: `Jericho/verified_replay_diagnostic.py`
- Create: `Jericho/tests/test_verified_replay_runner.py`
- Create: `Jericho/tests/test_verified_replay_diagnostic.py`

- [ ] **Step 1: Write failing runner tests**

```python
def test_formal_runner_locks_m4_configuration():
    args = parse_verified_replay_args(["verified_replay_pilot_runner.py"])
    assert args.output_path == (
        "output/exp_m4_verified_reward_suffix_replay_qwen3_library_10"
    )
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.confidence_advantage is True
    assert args.verified_reward_suffix_replay is True
    assert args.verified_replay_horizon == 12
    assert args.verified_replay_min_state_tokens == 8


def test_smoke_runs_two_episodes_in_separate_output():
    args = parse_verified_replay_args([
        "verified_replay_pilot_runner.py", "--paper_eval_runs", "2"
    ])
    assert args.output_path.endswith("_smoke")
    assert args.eval_runs == 2
```

- [ ] **Step 2: Implement the isolated runner**

Use the paper runner parser and lock:

```python
args.game_name = "library"
args.seed = 0
args.llm_model = "qwen3-32b"
args.eval_llm_model = "qwen3-32b"
args.eval_max_tokens = 12000
args.confidence_mode = "verbalized"
args.enable_cross_mem = True
args.update_guiding_prompt = False
args.confidence_advantage = True
args.confidence_prior_strength = 1.0
args.verified_reward_suffix_replay = True
args.verified_replay_horizon = 12
args.verified_replay_min_state_tokens = 8
```

- [ ] **Step 3: Write and implement diagnostic tests**

`analyze_episode_file(path, horizon=12, min_state_tokens=8)` must report valid
episode count, compiled record count, anchored exact opportunities,
disagreements with the current action, source-score distribution, and excluded
self-loops. It must never write to the source directory.

- [ ] **Step 4: Run runner and diagnostic tests**

- [ ] **Step 5: Commit Task 6**

```bash
git add Jericho/verified_replay_pilot_runner.py \
  Jericho/verified_replay_diagnostic.py \
  Jericho/tests/test_verified_replay_runner.py \
  Jericho/tests/test_verified_replay_diagnostic.py
git commit -m "feat: add isolated M4 runner and replay diagnostic"
```

### Task 7: Server28 Verification and Experiment

**Files:**
- Runtime output only under the isolated M4 worktree.

- [ ] **Step 1: Run full tests on Server28**

```bash
cd <server-m4-worktree>/Jericho
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo python -m pytest -q
```

Expected: all tests pass; only the two existing invalid-escape warnings may
remain.

- [ ] **Step 2: Run offline diagnostic against M3 formal output**

Use:

```text
/home/userpublic/.config/superpowers/worktrees/JitRL/residual-coverage-memory-run-v2/Jericho/output/exp_m3_residual_coverage_qwen3_library_10/library/jitrl/qwen3-32b/episodes.jsonl
```

The command is read-only and writes no M3 file.

- [ ] **Step 3: Run two-episode smoke**

Start an isolated tmux session:

```text
jitrl_m4_verified_replay_smoke
```

Log:

```text
/home/userpublic/m4_verified_replay_smoke_console.log
```

Validate both evaluators 60/60, non-empty cache after episode 1, at least one
opportunity and applied replay in episode 2, valid-action compliance, and no
explicit API error.

- [ ] **Step 4: Start formal ten-episode pilot**

Only after smoke passes and formal output is absent, start:

```text
tmux: jitrl_m4_verified_replay_10
log: /home/userpublic/m4_verified_replay_10_console.log
output: output/exp_m4_verified_reward_suffix_replay_qwen3_library_10
```

- [ ] **Step 5: Monitor every 30 minutes**

Report completed scores, current step/score, replay opportunities, applied
overrides, disagreements, verification success/failure, completed/blocked
events, evaluator coverage, fallback, traceback, and explicit 401 patterns.

- [ ] **Step 6: Apply the preregistered decision rule**

If the ten-episode mean exceeds 17.30, consider a seeds 10-19 continuation
without clearing memory. Otherwise stop at ten episodes and analyze replay
assertion failures before changing the algorithm.

## Self-Review

- Every design requirement maps to Tasks 1-7.
- M4 is a single optional component derived from M1; M2 and M3 are absent.
- All new methods and field names are consistent across core, agent,
  persistence, runner, and diagnostics.
- No implementation step contains an unresolved placeholder.
- Every production-code task begins with a failing test and ends with a
  focused commit.
