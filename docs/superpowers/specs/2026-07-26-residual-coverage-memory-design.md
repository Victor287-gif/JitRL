# M3 Residual-Coverage Memory Design

## 1. Objective

M3 aims to increase mean environment score on the Jericho `library` evaluation by making cross-episode memory optimize unfinished reward coverage rather than a stationary action value.

M3 is derived from the paper-faithful M1 baseline. It preserves:

- deterministic argmax action selection;
- Qwen3-32B as both agent and evaluator;
- the 60-step, 10-episode Library protocol;
- reflective evaluator batching and strict 60/60 validation;
- M1 confidence advantage with prior strength 1;
- all retrieval, gamma, lambda, alpha, temperature, and candidate-action settings unless this specification explicitly conditions an existing memory return.

M3 does not modify or overwrite the M1 or M2 branches, checkpoints, memories, logs, or output directories.

## 2. Evidence and Failure Diagnosis

The completed M2 run produced:

```text
[13, 19, 13, 14, 13, 18, 15, 26, 20, 24,
 18, 23, 13, 23, 11, 14, 16, 24, 13, 13]
```

Its 20-episode mean was 17.15, below M1's 17.30 pilot mean.

M2 was mostly inert:

- 1,200 total decisions;
- 293 base/memory disagreements;
- 285 `fallback_m1` decisions;
- 6 `accept_memory` decisions;
- 2 `reject_memory` decisions.

Only 2.73% of disagreements produced a decisive intervention-utility decision.

The trajectories expose a more fundamental problem:

- episodes scoring 13 usually completed four distinct positive-score events;
- episodes scoring 24 completed seven;
- the 26-point episode completed eight;
- rewards are largely one-time achievements, not indefinitely repeatable action values.

The opening action is especially diagnostic. Episodes opening with `give card id` averaged 21.29, while episodes opening with `west` averaged 15.30. In the last M2 episode, memory estimated a larger average return for `give card id` than for `west`, but the bounded M1 correction could not overcome the base logit gap, so `west` was still selected.

M2 also recorded 111 injected memory actions, of which 109 won with an injected zero base logit. That behavior remains unchanged in the first M3 comparison so that a numerical baseline correction is not mixed with the algorithmic contribution.

## 3. Core Hypothesis

A successful memory should not retain positive value throughout an episode. Once its associated achievement has been completed, its value for the current episode should vanish.

Let:

- `z` be a reward achievement;
- `C_t` be the achievements completed in the current episode by step `t`;
- `Z(e, j)` be the achievements obtained in the suffix of historical episode `e` after step `j`.

The residual value of a historical step is:

```text
G_residual(e, j, t)
    = sum over z in Z(e, j) excluding C_t
      of reward(z) * gamma ** distance(e, j, z)
```

M3 first selects one unfinished achievement as the current target and then uses a target-conditioned form:

```text
G_target(e, j, t, z*)
    = reward(z*) * gamma ** distance(e, j, z*)
      if z* occurs after historical step j
      else 0
```

This changes memory from "repeat actions that once preceded high return" to "retrieve evidence that reaches the highest-priority unfinished achievement."

The extinction is contextual, not usage-based:

- independent cross-episode support still increases confidence;
- repeated retrieval does not count as new evidence;
- a well-supported achievement memory becomes zero only after that achievement is already complete in the current episode.

## 4. Reward Achievement Representation

M3 builds an achievement archive from persisted episodes after the reflective evaluator has completed successfully.

Only steps with positive `delta_score` create achievement observations. Each observation contains:

- environment score delta;
- episode number and step number;
- action;
- current location and state text;
- evaluator reasoning;
- final episode score;
- the reward achievements completed earlier in that episode;
- a short historical route preceding the achievement.

Achievement observations are merged without an additional LLM call. Two observations represent the same achievement when:

1. their positive environment score deltas match; and
2. either their normalized actions match, or their normalized location/state concept tokens have sufficient overlap.

This is intended to merge aliases such as:

- `take nelson` and `take graham`;
- `look in books` and `look in stacks`;
- `give card id` and `give attendant card`.

Each `AchievementPrototype` stores:

```text
achievement_id
reward
supporting_episode_ids
successful_actions
state_concept_tokens
location_tokens
evaluator_concept_tokens
median_success_step
best_final_score
prerequisite_achievement_ids
route_exemplars
```

Support is deduplicated by episode. Repeated execution or retrieval inside one episode does not increase support.

## 5. Current-Episode Completion Ledger

At episode start, M3 creates an empty completion ledger.

Whenever the environment produces a positive score delta:

1. the live reward event is matched against the achievement archive;
2. the matched achievement is added to `completed_achievement_ids`;
3. the current target is cleared if it was completed;
4. all memory credit attributable to that achievement becomes zero for the rest of the episode.

If a positive event cannot be matched, M3 records it as an unknown live achievement. It is still protected from immediate repetition during the current episode and becomes a normal archive prototype after the episode evaluator persists the full record.

The ledger is reset between episodes. The global achievement archive is not reset.

## 6. Target Selection

M3 selects only among unfinished achievements whose prerequisites are satisfied or partially reachable.

For achievement `z`, priority is:

```text
priority(z, t)
    = reward(z)
      * support(z) / (support(z) + kappa)
      * context_feasibility(z, t)
      * elite_bonus(z)
      / (1 + median_remaining_steps(z, t))
```

The first pilot fixes `kappa = 1`.

Components:

- `support confidence` uses independent episode support;
- `context feasibility` favors achievements whose known locations, objects, or prerequisites match the current progress;
- `elite bonus` favors achievements appearing in the best-scoring trajectories without allowing final episode score alone to dominate;
- `median remaining steps` prefers quickly recoverable achievements, especially early in an episode.

Selection is deterministic. Ties are resolved by:

1. higher reward;
2. greater independent support;
3. lower historical success step;
4. stable achievement ID.

The target remains locked until:

- it is completed;
- all known routes become inconsistent with the current state; or
- a fixed no-progress horizon is reached.

The first pilot uses a no-progress horizon of eight environment steps. A timed-out target is placed on an episode-local cooldown before another target is selected.

When all known achievements are complete or temporarily unavailable, M3 stops applying target-conditioned memory and returns control to the unchanged M1 policy. This preserves exploration beyond the best-known reward frontier.

## 7. Target-Conditioned Memory Credit

M3 does not directly replay a historical action merely because it belonged to a high-scoring trajectory.

For every retrieved historical step:

1. identify the current target achievement;
2. locate the first occurrence of that achievement in the historical suffix;
3. replace the ordinary discounted reflective return used for action aggregation with `G_target`;
4. assign zero target return if the historical suffix never reaches the target;
5. leave M1 support shrinkage, advantage normalization, and logit correction unchanged.

This creates three desired effects:

- an action immediately producing the target receives strong credit;
- an earlier routing action receives distance-discounted credit;
- actions leading only to completed or unrelated rewards receive zero credit.

Because the current agent still proposes actions from current valid actions, a memory state need not exactly equal the current state. Historical actions are evidence about reaching a target, not unconditional commands.

## 8. Prompt Integration

The existing action-generation call receives an additional structured block:

```text
[RESIDUAL TARGET]
Goal: <achievement description>
Reward: <environment points>
Known location or context: <summary>
Known successful actions: <examples, advisory only>
Satisfied prerequisites: <list>
Missing prerequisites: <list>
Instruction: prioritize progress toward this unfinished goal using only
currently valid actions. Do not repeat already completed achievements.
```

This adds no agent or evaluator API call. It only changes the context of the existing action-generation request.

The prompt must explicitly state that historical action examples are advisory. Current valid actions and current state take precedence.

## 9. Persistence and Diagnostics

M3 persists its archive separately from M1 cross-episode memory:

```text
achievement_archive.json
```

Each game-history step records:

```text
residual_memory_enabled
completed_achievement_ids
target_achievement_id
target_reward
target_priority
target_support
target_historical_distance
target_conditioned_return
target_decision
target_timeout_count
target_completed_this_step
unknown_reward_event
```

Required episode diagnostics:

- unique achievements completed;
- achievement IDs in completion order;
- target selections and switches;
- successful target completions;
- target timeouts;
- steps spent without an active target;
- first step at which the key and Graham Nelson achievements are completed;
- evaluator source, valid steps, and fallback reason.

## 10. Error Handling

- Missing or corrupt achievement archive: rebuild from valid persisted episodes.
- Invalid legacy episode row: skip the row and record a diagnostic.
- No positive-score history: run unchanged M1.
- Achievement matching ambiguity: do not merge automatically; preserve separate prototypes.
- Unknown live reward: mark complete locally and archive after evaluator completion.
- Missing target suffix data: assign zero target-conditioned return.
- Target construction failure: run unchanged M1 for that decision.
- Evaluator failure: preserve the existing strict failure policy and do not create normal achievement memory from the invalid episode.
- M3 diagnostic failure must not abort the environment episode.

## 11. Isolation and Branching

Implementation branch:

```text
codex/residual-coverage-memory
```

It is created from:

```text
codex/paper-faithful-baseline
```

M2 intervention-utility code is not a dependency of M3.

Formal output:

```text
output/exp_m3_residual_coverage_qwen3_library_10
```

Smoke-test output must use a different directory and must never seed the formal achievement archive.

## 12. Validation Strategy

### Offline replay diagnostic

Use the existing M2 20-episode data read-only to verify that:

- the archive merges known action aliases;
- completed rewards are removed from the residual set;
- the opening key achievement receives high priority when known;
- a historical step receives credit only when its suffix reaches the selected target;
- low-score episodes are identified as missing reward coverage rather than merely low scalar return.

Offline replay is diagnostic evidence, not an environment score result.

### Unit and integration tests

Tests must cover:

- achievement extraction from positive environment deltas;
- no extraction from reflective scores alone;
- alias merging and ambiguity preservation;
- per-episode support deduplication;
- completion-ledger extinction;
- deterministic target ranking;
- target lock, completion, timeout, and cooldown;
- target-conditioned suffix return;
- unchanged M1 behavior when M3 is disabled;
- isolation of smoke and formal archives;
- resume behavior and episode numbering;
- 60/60 evaluator metadata persistence.

All tests run in the Server28 `jitrl-fuyanzhuo` Anaconda environment.

## 13. Formal Experiment

The first formal pilot starts from empty memory and runs seeds 0 through 9 with the M1 prompt-v2 configuration.

The sole algorithmic variable is:

```text
residual_coverage_memory = true
```

Primary metrics:

- ten-episode mean and standard deviation;
- first-five and last-five means;
- number of episodes below 15;
- best and worst score;
- unique achievement coverage;
- performance after the first episode scoring at least 24;
- key acquisition within the first five steps after the key achievement has been learned;
- target completion and timeout rates;
- evaluator integrity and API failures.

Pre-registered positive pilot signal:

- mean at least 20.0;
- last-five mean at least 22.0;
- no more than two episodes below 15;
- at least one episode scoring 26 or higher;
- after the key achievement is learned, at least 80% of remaining episodes obtain it within five steps;
- every completed episode has `llm_reflective`, 60 valid evaluator steps, and no fallback.

If the first ten episodes show a positive signal, continue seeds 10 through 19 without clearing the achievement archive or other memory. The continuation evaluates whether high-score coverage becomes a stable floor rather than an occasional peak.

## 14. Contribution Boundary

The M3 contribution is:

> Cross-episode procedural memory is conditioned on the set of rewards not yet achieved in the current episode. Memory credit is extinguished after its associated achievement is completed, and retrieved transitions are evaluated by their discounted distance to a selected unfinished achievement rather than by an undifferentiated historical return.

The following are not counted as M3 contributions:

- the batched reflective evaluator reliability fix;
- M1 support-confidence shrinkage;
- any future correction of injected zero logits;
- hard-coded Library walkthrough actions;
- M2 intervention-utility gating;
- changes to the model, API, sampling policy, or evaluation budget.
