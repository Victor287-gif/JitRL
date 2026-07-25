# Residual-Coverage Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate M3, which conditions JitRL memory credit on one unfinished reward achievement at a time and extinguishes memory after that achievement is completed.

**Architecture:** A focused `ResidualCoverageMemory` component reconstructs an achievement archive from valid persisted episodes, maintains an episode-local completion ledger, ranks unfinished targets, and rewrites retrieved transition returns to target-conditioned distance-discounted credit. `JitRLAgent` owns the component, adds the current residual target to the existing action prompt, updates the ledger from environment score deltas, and falls back exactly to M1 whenever M3 is disabled or lacks a valid target.

**Tech Stack:** Python 3, standard library dataclasses/JSON/regex/statistics, existing JitRL/Jericho code, `unittest`/`pytest`, Server28 Anaconda environment `jitrl-fuyanzhuo`.

---

## File Structure

- Create `Jericho/src/residual_coverage.py`
  - Achievement extraction, deterministic alias matching, archive persistence, completion ledger, target selection, timeout/cooldown, and target-conditioned retrieval credit.
- Modify `Jericho/src/jitrl_agent.py`
  - Initialize/reset M3, inject target context, condition retrieved returns, update completion after rewards, and add per-step diagnostics.
- Modify `Jericho/src/cross_episode_memory.py`
  - Copy M3 diagnostics from `game_history` into persisted episode steps without altering evaluator credit.
- Modify `Jericho/main.py`
  - Add disabled-by-default M3 CLI parameters.
- Create `Jericho/residual_coverage_pilot_runner.py`
  - Lock the isolated formal/smoke M3 configuration.
- Create `Jericho/residual_coverage_replay.py`
  - Read-only offline diagnostic over an existing `episodes.jsonl`.
- Create `Jericho/tests/test_residual_coverage.py`
  - Core archive, extinction, ranking, target lock, and target-conditioned return tests.
- Create `Jericho/tests/test_residual_coverage_agent.py`
  - Agent integration, prompt, fallback, persistence, and M1 compatibility tests.
- Create `Jericho/tests/test_residual_coverage_runner.py`
  - Formal/smoke output isolation and fixed configuration tests.

### Task 1: Achievement Archive and Alias Matching

**Files:**
- Create: `Jericho/src/residual_coverage.py`
- Create: `Jericho/tests/test_residual_coverage.py`

- [ ] **Step 1: Write failing extraction and alias tests**

Add fixtures and tests that use only positive environment `delta_score` values:

```python
def make_episode(final_score, rows, source="llm_reflective", valid_steps=None):
    return {
        "final_score": final_score,
        "step_score_source": source,
        "evaluator_valid_steps": len(rows) if valid_steps is None else valid_steps,
        "evaluator_fallback_reason": None,
        "steps": [
            {
                "step_num": index,
                "state": state,
                "action": action,
                "delta_score": delta,
                "llm_reasoning": reasoning,
            }
            for index, (state, action, delta, reasoning) in enumerate(rows)
        ],
    }


def test_extracts_only_positive_environment_achievements():
    archive = ResidualCoverageMemory.from_episodes([
        make_episode(5, [
            ("Lobby", "west", 0, "Reflectively useful route."),
            ("Rare Books Room biography of Graham Nelson", "take nelson", 5, "Obtains the book."),
        ])
    ], gamma=0.5)
    assert len(archive.achievements) == 1
    assert next(iter(archive.achievements.values())).reward == 5


def test_merges_semantic_action_aliases_in_same_reward_context():
    archive = ResidualCoverageMemory.from_episodes([
        make_episode(5, [("Rare Books Room biography of Graham Nelson", "take nelson", 5, "Take the biography.")]),
        make_episode(5, [("Rare Books Room biography of Graham Nelson", "take graham", 5, "Take Graham Nelson biography.")]),
    ], gamma=0.5)
    assert len(archive.achievements) == 1
    prototype = next(iter(archive.achievements.values()))
    assert prototype.supporting_episode_ids == {0, 1}
    assert set(prototype.successful_actions) == {"take nelson", "take graham"}


def test_does_not_merge_ambiguous_same_reward_events():
    archive = ResidualCoverageMemory.from_episodes([
        make_episode(5, [("Lobby circulation attendant", "give card id", 5, "Receive a key.")]),
        make_episode(5, [("Computer Lab printers", "examine printers", 5, "Find an encyclopedia.")]),
    ], gamma=0.5)
    assert len(archive.achievements) == 2
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run on Server28:

```bash
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo \
  python -m pytest Jericho/tests/test_residual_coverage.py -q
```

Expected: collection fails because `src.residual_coverage` does not exist.

- [ ] **Step 3: Implement archive types and extraction**

Implement:

```python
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


@dataclass
class AchievementOccurrence:
    achievement_id: str
    episode_index: int
    step_index: int
    reward: float


class ResidualCoverageMemory:
    def __init__(self, gamma=0.5, kappa=1.0, no_progress_horizon=8):
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.no_progress_horizon = int(no_progress_horizon)
        self.achievements = {}
        self.occurrences = {}
        self.reset_episode()

    @classmethod
    def from_episodes(cls, episodes, gamma=0.5, kappa=1.0, no_progress_horizon=8):
        memory = cls(gamma, kappa, no_progress_horizon)
        memory.rebuild(episodes)
        return memory
```

Use lowercase alphanumeric tokens, a compact stopword list, exact action matches, and context-token Jaccard matching. Require equal positive reward and either exact normalized action or state overlap of at least `0.55` plus reasoning overlap of at least `0.20`. Stable IDs use a SHA-1 digest of the first canonical observation, truncated to 12 hex characters.

Skip any episode unless:

```python
episode["step_score_source"] == "llm_reflective"
episode["evaluator_valid_steps"] == len(episode["steps"])
episode["evaluator_fallback_reason"] is None
```

Extract prerequisites from achievement IDs completed earlier in the same episode. Store at most three shortest route exemplars per prototype.

- [ ] **Step 4: Run focused tests**

Run the Task 1 test file. Expected: all extraction and alias tests pass.

- [ ] **Step 5: Commit Task 1**

```bash
git add Jericho/src/residual_coverage.py Jericho/tests/test_residual_coverage.py
git commit -m "feat: build residual achievement archive"
```

### Task 2: Completion Extinction, Target Ranking, and Target Lock

**Files:**
- Modify: `Jericho/src/residual_coverage.py`
- Modify: `Jericho/tests/test_residual_coverage.py`

- [ ] **Step 1: Add failing ledger and ranking tests**

```python
def test_completed_achievement_is_removed_from_candidates():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")
    memory.mark_completed(key_id)
    assert key_id not in {item.achievement_id for item in memory.unfinished()}


def test_fast_high_reward_target_wins_deterministically():
    memory = archive_with_key_and_book()
    target = memory.select_target(
        current_state="Lobby circulation attendant",
        current_score=0,
        step_count=0,
    )
    assert "give card id" in target.successful_actions


def test_target_stays_locked_until_completion():
    memory = archive_with_key_and_book()
    first = memory.select_target("Lobby", 0, 0)
    second = memory.select_target("Ground Floor Stacks", 0, 1)
    assert second.achievement_id == first.achievement_id


def test_target_times_out_and_enters_cooldown():
    memory = archive_with_key_and_book(no_progress_horizon=2)
    first = memory.select_target("Lobby", 0, 0)
    memory.observe_no_progress()
    memory.observe_no_progress()
    second = memory.select_target("Lobby", 0, 2)
    assert first.achievement_id in memory.cooldown_achievement_ids
    assert second is None or second.achievement_id != first.achievement_id
```

- [ ] **Step 2: Run the new tests and verify failure**

Expected failures: missing `mark_completed`, `unfinished`, `select_target`, and timeout methods.

- [ ] **Step 3: Implement the episode ledger**

`reset_episode()` initializes:

```python
self.completed_achievement_ids = set()
self.unknown_live_achievements = set()
self.current_target_id = None
self.current_target_priority = None
self.steps_without_progress = 0
self.target_timeout_count = 0
self.cooldown_achievement_ids = set()
```

Implement deterministic ranking:

```python
confidence = support / (support + self.kappa)
context = 1.0 + 0.5 * token_jaccard(current_state, prototype.state_tokens)
elite_bonus = 1.0 + min(max(prototype.best_final_score, 0.0), 30.0) / 60.0
cost = 1.0 + median(prototype.success_steps)
priority = prototype.reward * confidence * context * elite_bonus / cost
```

Lock the selected target. `observe_reward(...)` matches and completes an archive achievement; a positive unmatched event receives an episode-local unknown signature. `observe_no_progress()` times out at the configured horizon.

- [ ] **Step 4: Run the Task 2 tests**

Expected: ledger, deterministic ranking, lock, timeout, and cooldown tests pass.

- [ ] **Step 5: Commit Task 2**

```bash
git add Jericho/src/residual_coverage.py Jericho/tests/test_residual_coverage.py
git commit -m "feat: extinguish completed achievement memory"
```

### Task 3: Target-Conditioned Historical Credit

**Files:**
- Modify: `Jericho/src/residual_coverage.py`
- Modify: `Jericho/tests/test_residual_coverage.py`

- [ ] **Step 1: Add failing target-return tests**

```python
def test_immediate_target_action_gets_full_reward():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")
    assert memory.target_return(0, 0, key_id) == 5.0


def test_earlier_route_action_is_distance_discounted():
    memory = archive_with_route_to_key(gamma=0.5)
    key_id = achievement_id_for_action(memory, "give card id")
    assert memory.target_return(0, 0, key_id) == 1.25


def test_unrelated_suffix_gets_zero_target_return():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")
    assert memory.target_return(1, 0, key_id) == 0.0


def test_condition_retrieval_preserves_tuple_shape_and_replaces_return():
    retrieved = [(0.99, 100.0, {
        "episode_number": 1,
        "step_index": 0,
        "action": "give card id",
        "discounted_reward": 100.0,
    })]
    conditioned = memory.condition_retrieval(retrieved, key_id)
    similarity, discounted, row = conditioned[0]
    assert similarity == 0.99
    assert discounted == 5.0
    assert row["discounted_reward"] == 5.0
    assert row["target_conditioned_return"] == 5.0
```

- [ ] **Step 2: Run the tests and verify failure**

Expected: missing target-return methods.

- [ ] **Step 3: Implement occurrence indexing and conditioning**

During rebuild, store:

```python
self.occurrences[(episode_index, step_index)] = [
    AchievementOccurrence(...)
]
```

`target_return()` finds the first target occurrence at or after the historical step and returns:

```python
reward * self.gamma ** max(0, target_step - historical_step)
```

`condition_retrieval()` converts one-based persisted `episode_number` to zero-based archive indices, copies each result dictionary, replaces `discounted_reward`, and adds:

```text
target_achievement_id
target_historical_distance
target_conditioned_return
```

Unknown episode/step rows receive zero target return.

- [ ] **Step 4: Run Task 3 tests**

Expected: all target-conditioned return tests pass.

- [ ] **Step 5: Commit Task 3**

```bash
git add Jericho/src/residual_coverage.py Jericho/tests/test_residual_coverage.py
git commit -m "feat: condition memory credit on residual targets"
```

### Task 4: JitRL Agent Integration Without M1 Regression

**Files:**
- Modify: `Jericho/src/jitrl_agent.py`
- Create: `Jericho/tests/test_residual_coverage_agent.py`

- [ ] **Step 1: Write failing disabled-path and prompt tests**

```python
def test_m3_disabled_keeps_retrieved_returns_unchanged():
    agent = bare_agent(residual_coverage_memory=False)
    retrieved = [(0.99, 4.0, {"action": "west", "discounted_reward": 4.0})]
    assert agent._condition_retrieval_for_residual_target(retrieved) == retrieved


def test_active_target_is_added_to_existing_prompt():
    agent = bare_agent(residual_coverage_memory=True)
    agent.residual_memory = fake_target_memory("Obtain rare-room key", 5)
    prompt = agent._residual_target_prompt()
    assert "[RESIDUAL TARGET]" in prompt
    assert "Obtain rare-room key" in prompt
    assert "currently valid actions" in prompt


def test_update_scores_uses_target_conditioned_returns():
    agent = scoring_agent_with_target()
    updated = agent.update_scores(
        state_node=SimpleNamespace(state="Lobby"),
        options_with_logits={
            1: {"action": "give card id", "logprob": -1.0, "normalized_prob": 0.3},
            2: {"action": "west", "logprob": -0.5, "normalized_prob": 0.6},
        },
        k=10,
        r=0.95,
        memory_text="",
        info={"score": 0},
    )
    assert updated[1]["target_conditioned_return"] > updated[2]["target_conditioned_return"]
```

- [ ] **Step 2: Run the new agent tests and verify failure**

Expected: missing M3 agent methods.

- [ ] **Step 3: Initialize M3 in `JitRLAgent`**

Read:

```python
self.residual_coverage_memory = getattr(
    self.args, "residual_coverage_memory", False
)
self.residual_kappa = getattr(self.args, "residual_kappa", 1.0)
self.residual_no_progress_horizon = getattr(
    self.args, "residual_no_progress_horizon", 8
)
```

After `CrossEpisodeMemory` initialization, build:

```python
self.residual_memory = ResidualCoverageMemory.from_episodes(
    self.cross_mem.load_episodes(),
    gamma=self.args.gamma,
    kappa=self.residual_kappa,
    no_progress_horizon=self.residual_no_progress_horizon,
)
```

When disabled or cross-memory is unavailable, set `self.residual_memory = None`.

- [ ] **Step 4: Integrate target prompt and conditioned retrieval**

At `start_episode()`, rebuild from valid persisted episodes and reset the episode ledger.

Before composing the existing user prompt:

```python
target = self.residual_memory.select_target(
    current_state=state_node.state,
    current_score=info.get("score", 0),
    step_count=len(self.game_history),
)
residual_target_text = self._residual_target_prompt()
```

Append `residual_target_text` to the existing memory/history section.

Immediately after `retrieve_similar(...)`, condition results through:

```python
nearest_trajectories = self._condition_retrieval_for_residual_target(
    nearest_trajectories
)
```

Expose each action's maximum conditioned return as `target_conditioned_return` in `updated_options`.

- [ ] **Step 5: Update the ledger from environment rewards**

In `update_game_history_reward`, compute the existing score delta and call:

```python
event = self.residual_memory.observe_reward(
    state=self.game_history[-1]["state"],
    action=self.game_history[-1]["action"],
    delta_score=delta,
    step_index=len(self.game_history) - 1,
)
```

For zero delta, call `observe_no_progress()`. Store the event and target snapshot on the last `game_history` row.

- [ ] **Step 6: Run M3 agent tests and existing policy tests**

Run:

```bash
python -m pytest \
  Jericho/tests/test_residual_coverage_agent.py \
  Jericho/tests/test_paper_faithful_policy.py -q
```

Expected: all tests pass and existing M1 equations remain unchanged when M3 is disabled.

- [ ] **Step 7: Commit Task 4**

```bash
git add Jericho/src/jitrl_agent.py Jericho/tests/test_residual_coverage_agent.py
git commit -m "feat: integrate residual targets into JitRL policy"
```

### Task 5: Diagnostics Persistence and CLI Configuration

**Files:**
- Modify: `Jericho/src/cross_episode_memory.py`
- Modify: `Jericho/main.py`
- Modify: `Jericho/tests/test_residual_coverage_agent.py`

- [ ] **Step 1: Write failing persistence and parser tests**

Verify that every M3 diagnostic field present in `game_history` is copied into the persisted step and that defaults are disabled:

```python
def test_cross_episode_memory_persists_residual_diagnostics():
    history = [{
        "state": "Lobby",
        "action": "give card id",
        "reward": 5,
        "score": 5,
        "residual_memory_enabled": True,
        "target_achievement_id": "key",
        "target_reward": 5,
        "target_completed_this_step": True,
        "completed_achievement_ids": ["key"],
    }]
    episode = persist_with_fake_evaluator(history)
    assert episode["steps"][0]["target_achievement_id"] == "key"
    assert episode["steps"][0]["target_completed_this_step"] is True


def test_main_parser_defaults_m3_off():
    args = parse_main_args([])
    assert args.residual_coverage_memory is False
    assert args.residual_kappa == 1.0
    assert args.residual_no_progress_horizon == 8
```

- [ ] **Step 2: Run tests and verify failure**

Expected: parser fields and persisted diagnostic fields are absent.

- [ ] **Step 3: Add CLI parameters**

Add:

```python
parser.add_argument(
    "--residual_coverage_memory",
    action=argparse.BooleanOptionalAction,
    default=False,
)
parser.add_argument("--residual_kappa", type=float, default=1.0)
parser.add_argument("--residual_no_progress_horizon", type=int, default=8)
```

- [ ] **Step 4: Persist a fixed allowlist of M3 diagnostics**

In `CrossEpisodeMemory.add_episode`, copy only:

```python
RESIDUAL_STEP_FIELDS = (
    "residual_memory_enabled",
    "completed_achievement_ids",
    "target_achievement_id",
    "target_reward",
    "target_priority",
    "target_support",
    "target_historical_distance",
    "target_conditioned_return",
    "target_decision",
    "target_timeout_count",
    "target_completed_this_step",
    "unknown_reward_event",
)
```

Do not change reflective score fields or evaluator validation.

- [ ] **Step 5: Run persistence, parser, and evaluator tests**

Expected: M3 diagnostics persist and all reflective evaluator tests remain green.

- [ ] **Step 6: Commit Task 5**

```bash
git add Jericho/main.py Jericho/src/cross_episode_memory.py \
  Jericho/tests/test_residual_coverage_agent.py
git commit -m "feat: persist residual memory diagnostics"
```

### Task 6: Isolated Pilot Runner and Resume-Safe Archive

**Files:**
- Create: `Jericho/residual_coverage_pilot_runner.py`
- Create: `Jericho/tests/test_residual_coverage_runner.py`

- [ ] **Step 1: Write failing runner tests**

```python
def test_formal_runner_locks_m3_configuration():
    args = parse_runner_args(["residual_coverage_pilot_runner.py"])
    assert args.output_path == "output/exp_m3_residual_coverage_qwen3_library_10"
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.confidence_advantage is True
    assert args.confidence_prior_strength == 1.0
    assert args.residual_coverage_memory is True
    assert args.residual_kappa == 1.0
    assert args.residual_no_progress_horizon == 8


def test_smoke_output_is_separate():
    args = parse_runner_args([
        "residual_coverage_pilot_runner.py", "--paper_eval_runs", "1"
    ])
    assert args.output_path == "output/exp_m3_residual_coverage_qwen3_library_smoke"
    assert args.eval_runs == 1
```

- [ ] **Step 2: Run runner tests and verify failure**

Expected: runner module does not exist.

- [ ] **Step 3: Implement the runner**

Use:

```python
PILOT_OUTPUT_PATH = "output/exp_m3_residual_coverage_qwen3_library_10"
SMOKE_OUTPUT_PATH = "output/exp_m3_residual_coverage_qwen3_library_smoke"


def parse_residual_coverage_args():
    args = parse_paper_args()
    args.game_name = "library"
    args.output_path = (
        SMOKE_OUTPUT_PATH if args.paper_eval_runs is not None
        else PILOT_OUTPUT_PATH
    )
    args.eval_runs = args.paper_eval_runs if args.paper_eval_runs is not None else 10
    args.seed = 0
    args.llm_model = "qwen3-32b"
    args.eval_llm_model = "qwen3-32b"
    args.eval_max_tokens = 12000
    args.confidence_mode = "verbalized"
    args.enable_cross_mem = True
    args.update_guiding_prompt = False
    args.confidence_advantage = True
    args.confidence_prior_strength = 1.0
    args.residual_coverage_memory = True
    args.residual_kappa = 1.0
    args.residual_no_progress_horizon = 8
    return args
```

- [ ] **Step 4: Run runner and resume tests**

Expected: formal and smoke directories are isolated; explicit seed and persisted archive survive resume.

- [ ] **Step 5: Commit Task 6**

```bash
git add Jericho/residual_coverage_pilot_runner.py \
  Jericho/tests/test_residual_coverage_runner.py
git commit -m "feat: add isolated M3 pilot runner"
```

### Task 7: Read-Only Offline Replay Diagnostic

**Files:**
- Create: `Jericho/residual_coverage_replay.py`
- Modify: `Jericho/tests/test_residual_coverage.py`

- [ ] **Step 1: Add a failing replay-summary test**

```python
def test_replay_summary_reports_coverage_and_opening_key_priority(tmp_path):
    path = tmp_path / "episodes.jsonl"
    write_fixture_episodes(path)
    summary = analyze_episode_file(path)
    assert summary["valid_episodes"] == 2
    assert summary["achievement_count"] >= 2
    assert summary["opening_target"]["successful_actions"]["give card id"] >= 1
```

- [ ] **Step 2: Implement the read-only diagnostic**

The CLI accepts:

```text
--episodes-jsonl <path>
--gamma 0.5
--json
```

It prints:

- valid episode scores;
- archive achievement IDs, rewards, support, aliases, and median step;
- per-episode completed achievement count;
- unfinished achievements at each episode end;
- opening target after each learned episode;
- target-conditioned return for observed opening actions.

It must never write to the source output directory.

- [ ] **Step 3: Run replay tests**

Expected: deterministic JSON summary.

- [ ] **Step 4: Commit Task 7**

```bash
git add Jericho/residual_coverage_replay.py \
  Jericho/tests/test_residual_coverage.py
git commit -m "feat: add residual memory replay diagnostic"
```

### Task 8: Server28 Verification

**Files:**
- No source changes unless verification exposes a defect.

- [ ] **Step 1: Transfer the exact M3 branch to Server28**

Fetch/push when GitHub is available. If GitHub connectivity is unavailable, create a Git bundle from the committed branch and copy the bundle without modifying M1/M2 server worktrees.

- [ ] **Step 2: Create an isolated Server28 worktree**

Use:

```bash
git worktree add \
  /home/userpublic/.config/superpowers/worktrees/JitRL/residual-coverage-memory \
  codex/residual-coverage-memory
```

Verify its HEAD matches the local committed HEAD.

- [ ] **Step 3: Run focused tests in Anaconda**

From the server M3 worktree:

```bash
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo \
  python -m pytest Jericho/tests/test_residual_coverage.py \
  Jericho/tests/test_residual_coverage_agent.py \
  Jericho/tests/test_residual_coverage_runner.py -q
```

Expected: all M3 tests pass.

- [ ] **Step 4: Run the complete Jericho test suite**

```bash
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo \
  python -m pytest Jericho/tests -q
```

Expected: all tests pass.

- [ ] **Step 5: Run offline replay against M2 data**

Run the diagnostic read-only against:

```text
/home/userpublic/.config/superpowers/worktrees/JitRL/intervention-utility-gating/Jericho/output/exp_m2_intervention_utility_qwen3_library_10/library/jitrl/qwen3-32b/episodes.jsonl
```

Confirm alias merging, residual extinction, and opening key priority. Do not write into the M2 output directory.

- [ ] **Step 6: Run one-episode smoke**

From `Jericho/`:

```bash
/data/anaconda/bin/conda run -n jitrl-fuyanzhuo \
  python residual_coverage_pilot_runner.py --paper_eval_runs 1
```

Expected:

- smoke output only;
- evaluator `llm_reflective`;
- 60 valid steps;
- no fallback, HTTP 401, Unauthorized, or traceback;
- formal archive remains absent or unchanged.

### Task 9: Formal Ten-Episode Pilot

**Files:**
- Runtime output only under the isolated M3 formal output directory.

- [ ] **Step 1: Verify formal output absence**

Confirm the exact formal path does not contain smoke data or earlier episodes. Do not delete any ambiguous directory.

- [ ] **Step 2: Start the formal run in a dedicated tmux session**

Use:

```text
tmux: jitrl_m3_residual_coverage_10
console log: /home/userpublic/m3_residual_coverage_10_console.log
```

Run from the Server28 M3 `Jericho/` directory with `jitrl-fuyanzhuo`.

- [ ] **Step 3: Monitor read-only**

Every 30 minutes report:

- completed episodes and scores;
- current episode step/score;
- achievement coverage and current target;
- target completions/timeouts;
- key/Graham completion steps;
- evaluator 60/60;
- fallback, traceback, and explicit 401/Unauthorized patterns.

- [ ] **Step 4: Summarize the completed pilot**

Calculate:

- score list, mean, population/sample standard deviation;
- first-five and last-five means;
- below-15 count;
- best/worst score;
- difference from M1 17.30, M2 17.15, and B1 16.10;
- unique achievement coverage;
- post-first-24 score floor;
- key-within-five rate after learning;
- target completion and timeout rates;
- evaluator and API integrity.

- [ ] **Step 5: Decide continuation using pre-registered criteria**

If the pilot has a positive signal, resume seeds 10 through 19 without clearing either cross-episode or achievement memory. Otherwise stop and analyze the failed target selections before adding another component.

## Self-Review

- Spec coverage: Tasks 1-7 implement extraction, aliasing, support, extinction, deterministic selection, locking, timeout, target-conditioned credit, prompt integration, persistence, isolation, diagnostics, and replay. Tasks 8-9 cover Server28-only verification and formal evaluation.
- Placeholder scan: no implementation step uses TBD, TODO, "similar to", or unspecified error handling.
- Type consistency: `AchievementPrototype`, `AchievementOccurrence`, `ResidualCoverageMemory`, `target_return`, `condition_retrieval`, and the CLI field names are used consistently across tasks.
- Scope: zero-logit injection remains unchanged; M2 is not imported; no extra LLM call is introduced.
