# Intervention Utility Gating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional M2 gate that estimates whether M1's action override improves future environment score and deterministically accepts, rejects, or leaves the M1 decision unchanged.

**Architecture:** Put the estimator in a pure module. Keep M1 scoring unchanged, expose its retrieved records, compare the LLM `best_action` with the M1 corrected action, and invoke M2 only on disagreements. Persist all diagnostics so later episodes can estimate environment-score differences from approximately matched states.

**Tech Stack:** Python 3, `unittest`/pytest on Server28, existing Jericho agent and JSONL/vector memory.

---

## Files

- Create `Jericho/src/intervention_utility.py`.
- Create `Jericho/tests/test_intervention_utility.py`.
- Modify `Jericho/src/jitrl_agent.py`.
- Modify `Jericho/src/cross_episode_memory.py`.
- Modify `Jericho/main.py`.
- Create `Jericho/intervention_utility_pilot_runner.py`.
- Extend `Jericho/tests/test_paper_faithful_policy.py`.
- Extend `Jericho/tests/test_reflective_credit.py`.
- Create `Jericho/tests/test_intervention_utility_runner.py`.

### Task 1: Pure intervention-utility estimator

**Files:**
- Create: `Jericho/src/intervention_utility.py`
- Create: `Jericho/tests/test_intervention_utility.py`

- [ ] **Step 1: Write estimator tests**

Use this retrieval fixture:

```python
def row(similarity, episode, action, score, final_score):
    return (
        similarity,
        0.0,
        {
            "action": action,
            "similarity": similarity,
            "episode_number": episode,
            "episode_final_score": final_score,
            "step": {"score": score},
        },
    )
```

Cover:

```python
def test_positive_lower_bound_accepts_memory():
    result = estimate_intervention_utility(
        [row(.99, 1, "open case", 10, 26),
         row(.99, 2, "go west", 10, 14)],
        "go west", "open case", 10, .95, prior_variance=1,
    )
    assert result["utility_lcb"] > 0
    assert result["gate_decision"] == "accept_memory"


def test_negative_upper_bound_rejects_memory():
    result = estimate_intervention_utility(
        [row(.99, 1, "open case", 10, 12),
         row(.99, 2, "go west", 10, 26)],
        "go west", "open case", 10, .95, prior_variance=1,
    )
    assert result["utility_ucb"] < 0
    assert result["gate_decision"] == "reject_memory"


def test_single_sided_evidence_falls_back_to_m1():
    result = estimate_intervention_utility(
        [row(.99, 1, "open case", 10, 26)],
        "go west", "open case", 10, .95,
    )
    assert result["gate_decision"] == "fallback_m1"


def test_deduplicates_episode_and_removes_cross_arm_overlap():
    result = estimate_intervention_utility(
        [row(.99, 1, "open case", 10, 26),
         row(.97, 1, "open case", 8, 26),
         row(.98, 1, "go west", 10, 14),
         row(.99, 2, "go west", 10, 14)],
        "go west", "open case", 10, .95,
    )
    assert result["matched_memory_episodes"] == []
    assert result["matched_base_episodes"] == [2]
```

- [ ] **Step 2: Verify the tests fail on Server28**

```bash
conda activate jitrl
cd ~/JitRL
python -m pytest Jericho/tests/test_intervention_utility.py -q
```

Expected: import failure for `src.intervention_utility`.

- [ ] **Step 3: Implement the pure estimator**

Implement:

```python
import math


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _threshold(retrieval_threshold, step_count):
    return retrieval_threshold - 0.1 * min(max(int(step_count), 0), 20) / 20


def _samples(rows, action, threshold):
    best = {}
    for tuple_similarity, _, record in rows:
        if not isinstance(record, dict):
            continue
        if record.get("action", "").strip() != action:
            continue
        step = record.get("step", {})
        episode = record.get("episode_number")
        similarity = record.get("similarity", tuple_similarity)
        score = step.get("score") if isinstance(step, dict) else None
        final_score = record.get("episode_final_score")
        if episode is None or not all(
            _finite(v) for v in (similarity, score, final_score)
        ):
            continue
        if similarity < threshold:
            continue
        sample = {
            "episode": episode,
            "similarity": float(similarity),
            "gain": float(final_score - score),
        }
        if episode not in best or similarity > best[episode]["similarity"]:
            best[episode] = sample
    return best


def _stats(samples, threshold):
    if not samples:
        return None
    weights = [
        max(0.0, (sample["similarity"] - threshold) / (1.0 - threshold))
        for sample in samples
    ]
    if sum(weights) == 0:
        weights = [1.0] * len(samples)
    total = sum(weights)
    mean = sum(w * s["gain"] for w, s in zip(weights, samples)) / total
    variance = sum(
        w * (s["gain"] - mean) ** 2 for w, s in zip(weights, samples)
    ) / total
    n_eff = total ** 2 / sum(w ** 2 for w in weights)
    return mean, variance, n_eff
```

`estimate_intervention_utility` must:

1. construct base and memory samples;
2. remove episode IDs present in both arms;
3. return `fallback_m1` if either arm is empty;
4. calculate `raw = mean_memory - mean_base`;
5. calculate `mean = n_pair/(n_pair+kappa) * raw`;
6. calculate `se² = (var_m+prior_variance)/(n_m+1) + (var_b+prior_variance)/(n_b+1)`;
7. return `accept_memory` when `mean-z*se > 0`, `reject_memory` when `mean+z*se < 0`, otherwise `fallback_m1`;
8. always return the complete diagnostic dictionary specified by the design.

- [ ] **Step 4: Run and commit**

```bash
python -m pytest Jericho/tests/test_intervention_utility.py -q
git add Jericho/src/intervention_utility.py Jericho/tests/test_intervention_utility.py
git commit -m "feat: estimate memory intervention utility"
```

Expected: estimator tests pass.

### Task 2: Expose M1 retrieval context without changing M1

**Files:**
- Modify: `Jericho/src/jitrl_agent.py`
- Modify: `Jericho/tests/test_paper_faithful_policy.py`

- [ ] **Step 1: Write the parity test**

Construct the existing minimal agent with `SimpleNamespace`, then assert:

```python
plain = agent.update_scores(state_node, dict(options), 10, .95, "")
with_context, rows = agent.update_scores(
    state_node, dict(options), 10, .95, "", return_retrieval=True
)
self.assertEqual(with_context, plain)
self.assertEqual(rows, retrieved)
```

- [ ] **Step 2: Verify failure**

```bash
python -m pytest Jericho/tests/test_paper_faithful_policy.py -q
```

Expected: `return_retrieval` is not accepted.

- [ ] **Step 3: Add the optional return**

Change the signature to:

```python
def update_scores(
    self, state_node, options_with_logits, k, r, memory_text,
    info=None, return_retrieval=False,
):
```

After retrieval define:

```python
def finish(updated):
    return (updated, nearest_trajectories) if return_retrieval else updated
```

Route every existing return through `finish`. Record
`memory_action_was_injected` and the calculated `base_logit` in updated option
dictionaries, but preserve all current numerical behavior.

- [ ] **Step 4: Run and commit**

```bash
python -m pytest Jericho/tests/test_paper_faithful_policy.py -q
git add Jericho/src/jitrl_agent.py Jericho/tests/test_paper_faithful_policy.py
git commit -m "refactor: expose JitRL retrieval context"
```

Expected: all M1 tests pass unchanged.

### Task 3: Deterministic intervention arbitration

**Files:**
- Modify: `Jericho/src/jitrl_agent.py`
- Modify: `Jericho/tests/test_paper_faithful_policy.py`

- [ ] **Step 1: Write focused arbitration tests**

Create an uninitialized agent with the four M2 attributes. Mock
`estimate_intervention_utility` and assert:

```python
selected, diagnostic = agent._arbitrate_memory_action(
    "go west", "open case", rows
)
self.assertEqual(selected, "go west")
self.assertEqual(diagnostic["gate_decision"], "reject_memory")
```

Also assert:

- gate disabled returns `"open case"` and `gate_disabled`;
- equal actions skip the estimator and return `no_disagreement`;
- `accept_memory` and `fallback_m1` both retain the M1 action.

- [ ] **Step 2: Verify failure**

```bash
python -m pytest Jericho/tests/test_paper_faithful_policy.py -q
```

Expected: `_arbitrate_memory_action` is missing.

- [ ] **Step 3: Implement configuration and arbitration**

Read disabled-by-default arguments in `__init__`. Implement:

```python
def _arbitrate_memory_action(self, base_action, memory_action, rows):
    if base_action == memory_action:
        return memory_action, {
            "gate_decision": "no_disagreement",
            "memory_intervened": False,
        }
    if not self.intervention_utility_gate:
        return memory_action, {
            "gate_decision": "gate_disabled",
            "memory_intervened": True,
        }
    diagnostic = estimate_intervention_utility(
        rows,
        base_action,
        memory_action,
        len(self.game_history),
        self.args.retrieval_threshold,
        self.utility_kappa,
        self.utility_prior_variance,
        self.utility_z,
    )
    diagnostic["memory_intervened"] = True
    selected = base_action if diagnostic["gate_decision"] == \
        "reject_memory" else memory_action
    return selected, diagnostic
```

- [ ] **Step 4: Integrate into `generate_action`**

Retain the pre-memory JSON `best_action` as `base_action`. Call
`update_scores(..., return_retrieval=True)`, compute the current M1
`memory_action`, then call `_arbitrate_memory_action`. Pass a fixed allowlist of
diagnostic fields to `_add_to_game_history`.

- [ ] **Step 5: Run and commit**

```bash
python -m pytest Jericho/tests/test_paper_faithful_policy.py -q
git add Jericho/src/jitrl_agent.py Jericho/tests/test_paper_faithful_policy.py
git commit -m "feat: gate memory-induced action changes"
```

Expected: gate-off behavior matches M1 and all arbitration tests pass.

### Task 4: Persist outcomes and preserve old memory

**Files:**
- Modify: `Jericho/src/cross_episode_memory.py`
- Modify: `Jericho/tests/test_reflective_credit.py`

- [ ] **Step 1: Write persistence tests**

Add decision fields to a two-step `game_history`. Assert the serialized step
contains:

```python
self.assertEqual(step["base_action"], "look")
self.assertEqual(step["memory_action"], "west")
self.assertEqual(step["environment_final_score"], 5)
self.assertEqual(step["environment_future_gain"], 5)
```

Add a second test with old history records lacking all M2 fields and assert
serialization still succeeds.

- [ ] **Step 2: Verify failure**

```bash
python -m pytest Jericho/tests/test_reflective_credit.py -q
```

Expected: new fields are absent.

- [ ] **Step 3: Copy only approved diagnostics**

In `add_episode`, copy the design's fixed field allowlist from
`game_history[i]`. Add:

```python
step["environment_final_score"] = final_score
score_before = game_history[i].get("score")
step["environment_future_gain"] = (
    final_score - score_before
    if isinstance(score_before, (int, float))
    and not isinstance(score_before, bool)
    else None
)
```

Add no-progress and short cycle fields for logging only. Do not read them in
policy code.

- [ ] **Step 4: Run and commit**

```bash
python -m pytest Jericho/tests/test_reflective_credit.py -q
git add Jericho/src/cross_episode_memory.py Jericho/tests/test_reflective_credit.py
git commit -m "feat: persist memory intervention outcomes"
```

Expected: persistence and strict reflective-evaluator tests pass.

### Task 5: Configuration and isolated runner

**Files:**
- Modify: `Jericho/main.py`
- Create: `Jericho/intervention_utility_pilot_runner.py`
- Create: `Jericho/tests/test_intervention_utility_runner.py`

- [ ] **Step 1: Write parser and runner tests**

Assert defaults are:

```python
assert args.intervention_utility_gate is False
assert args.utility_kappa == 1.0
assert args.utility_prior_variance == 25.0
assert args.utility_z == 1.0
```

Assert the M2 runner uses Qwen3-32B for agent/evaluator, seed 0, 10 episodes,
M1 confidence settings, no guiding-prompt update, a fresh M2 output path, and
only enables the new gate.

- [ ] **Step 2: Verify failure**

```bash
python -m pytest Jericho/tests/test_intervention_utility_runner.py -q
```

Expected: parser fields and runner are missing.

- [ ] **Step 3: Add arguments and runner**

Add four parser fields with the defaults above. Create
`parse_intervention_utility_args()` from `parse_paper_args()` and set:

```python
args.output_path = "output/exp_m2_intervention_utility_qwen3_library_10"
args.eval_runs = 10
args.seed = 0
args.llm_model = "qwen3-32b"
args.eval_llm_model = "qwen3-32b"
args.eval_max_tokens = 12000
args.confidence_mode = "verbalized"
args.enable_cross_mem = True
args.update_guiding_prompt = False
args.confidence_advantage = True
args.confidence_prior_strength = 1.0
args.intervention_utility_gate = True
```

- [ ] **Step 4: Run and commit**

```bash
python -m pytest Jericho/tests/test_intervention_utility_runner.py -q
git add Jericho/main.py Jericho/intervention_utility_pilot_runner.py \
  Jericho/tests/test_intervention_utility_runner.py
git commit -m "feat: add isolated intervention utility pilot"
```

Expected: runner configuration tests pass.

### Task 6: Server28 verification

- [ ] **Step 1: Push only the M2 branch**

```bash
git push -u origin codex/intervention-utility-gating
```

- [ ] **Step 2: Run the complete suite**

```bash
conda activate jitrl
cd ~/JitRL
python -m pytest Jericho/tests -q
```

Expected: all tests pass. If the actual Server28 environment name differs,
activate the already-existing JitRL Anaconda environment shown by
`conda env list`; do not create or modify a Windows environment.

- [ ] **Step 3: Run one smoke episode**

```bash
cd ~/JitRL/Jericho
python intervention_utility_pilot_runner.py --paper_eval_runs 1
```

Expected: the episode uses a fresh M2 output path, preserves complete
reflective evaluation, and stores base/memory/gate diagnostics.

- [ ] **Step 4: Start the 10-episode pilot after smoke success**

```bash
tmux new-session -d -s jitrl_m2_intervention_utility_10 \
  "cd ~/JitRL && conda run -n jitrl python Jericho/intervention_utility_pilot_runner.py"
```

Do not touch the M1 seed 10--19 output or checkpoint.

- [ ] **Step 5: Analyze predefined outcomes**

Report individual scores, mean, standard deviation, first/last five means,
episodes below 15, base/M1 disagreement count, gate decisions, matched
similarities, utility errors near the threshold, 23-point loop agreement rate,
and evaluator/API failures. M2 passes only if mean score exceeds 17.30 with
complete reflective evaluation.
