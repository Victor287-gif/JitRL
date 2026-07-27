# M5 Trajectory-Consistent Potential Descent Design

## Objective

M5 aims to improve the Jericho `library` ten-episode mean while preserving the
paper-aligned M1 configuration. It starts from the M4 code only to reuse its
verified replay cache and diagnostics. The sole algorithmic change relative to
M4 is a trajectory-consistent potential-descent contract.

M1, M2, M3, M4, MMA, and LOCOMO branches, memories, outputs, and processes must
not be modified.

## Evidence

M4 scored:

```text
[18, 16, 16, 23, 18, 11, 11, 11, 11, 11]
```

Its mean was 14.60. From episode 6 onward replay overrode all 60 decisions.
Those episodes verified 58 of 60 one-step transitions but repeatedly executed
`up` and `take into floor`, producing a stable score-11 cycle.

This falsifies the M4 assumption that exact-state matching plus one-step
transition verification is sufficient. Locally correct records selected
independently can form a globally inconsistent policy.

## Core Hypothesis

A replay action is useful only when it reduces a trajectory-specific
cost-to-go. Transition correctness is necessary but not sufficient.

For record \(r\), define:

```text
source option = (reward_event_id, source_episode_index)
potential Phi(r) = distance_to_reward
```

Once replay starts an option, the next replay action is eligible only when:

1. it has the same reward event;
2. it comes from the same source episode;
3. its source step is later than the previous source step;
4. its distance to reward is strictly smaller;
5. the current normalized state has not already been visited by that option.

Thus every consecutive replay must provide a certificate:

```text
Phi(next) < Phi(previous)
```

An individually valid transition that fails this contract cannot retain policy
control.

## Option Lifecycle

When no option is active, M5 ranks exact-state, currently valid replay records
using M4's deterministic ranking. Selecting one starts an option identified by
its reward event and source episode.

While the option is active, candidates from all other events and episodes are
ineligible. The chosen candidate must advance source time and reduce
`distance_to_reward`. A successful transition alone does not count as
progress.

The option terminates when:

- its positive reward event is observed;
- the next state differs from the recorded next state;
- no eligible potential-descending record exists at the next decision;
- the option revisits a normalized state;
- the historical source action is absent from the current candidate list.

After failure, the `(reward_event_id, source_episode_index)` option is blocked
for the remainder of the episode. M1 immediately resumes. Completion
extinguishes the reward event as in M4.

The first selected record may have any nonnegative distance. A terminal record
with distance zero is allowed and completes only if the expected environment
reward is observed.

## Why This Is One Component

Source locking, monotone distance, forward source time, and state-revisit
termination are not separately tuned heuristics. Together they implement one
invariant: a replay option must remain on one historical proof path and make
strict progress along it.

No sampling, new LLM call, semantic state matching, reward shaping, new memory
weight, or candidate-count change is introduced.

## Data and Diagnostics

Each replay record already stores the required event, episode, step, and
distance fields. M5 adds per-episode option state and diagnostics:

```text
replay_option_active
replay_option_event_id
replay_option_source_episode
replay_option_previous_source_step
replay_option_previous_distance
replay_option_progress_verified
replay_option_termination_reason
replay_option_start_count
replay_option_completion_count
replay_option_failure_count
replay_option_blocked_count
```

The cache format is versioned but remains derivable from evaluator-valid
episodes. No live state is restored across episodes.

## Error Handling

- No evaluator-valid episode or replay candidate: unchanged M1.
- Missing valid-action list: terminate an active option and use M1.
- Transition mismatch: block the active option for the episode.
- Potential fails to decrease: block the active option before applying a new
  action.
- State revisit: block the active option before applying a new action.
- Terminal action lacks expected reward: block the active option and event.
- Diagnostic exception: do not override M1 for that decision.

## Isolation and Runner

Branch:

```text
codex/trajectory-consistent-replay
```

Server worktree:

```text
/home/userpublic/.config/superpowers/worktrees/JitRL/trajectory-consistent-replay-run
```

Smoke output:

```text
output/exp_m5_trajectory_consistent_replay_qwen3_library_smoke
```

Formal output:

```text
output/exp_m5_trajectory_consistent_replay_qwen3_library_10
```

The runner retains Qwen3-32B agent/evaluator, 60 steps, ten episodes, M1
confidence advantage with `kappa=1`, and strict batched reflective evaluation.

## Validation

Unit tests must demonstrate:

- an option locks to one event and source episode;
- distance must strictly decrease;
- source step must strictly increase;
- a state revisit terminates and blocks the option;
- a missing continuation returns control to M1;
- event completion terminates without failure;
- disabled M5 preserves M1 behavior;
- all option diagnostics persist into episode steps.

The smoke uses two episodes from empty memory and passes only if both are
reflective 60/60, have no fallback or explicit API error, create a nonempty
cache, and persist M5 diagnostics. The second episode must expose at least one
candidate; an applied option is expected when a coherent continuation exists.

The formal pilot uses seeds 0 through 9 from empty M5 memory. Report scores,
mean, sample standard deviation, first/last-five means, episodes below 15,
option starts/completions/failures, potential violations, replay application
count, evaluator coverage, fallbacks, and explicit API errors.

Primary success criterion:

```text
M5 mean > M1 mean 17.30
```

If the mean does not exceed 17.30, do not extend to 20 episodes.

## Falsifiable Predictions

1. M5 cannot apply replay on all 60 steps through a two-state cycle.
2. Every consecutive action in an active option has strictly decreasing
   distance and increasing source step.
3. Replay coverage will be lower than M4's 421 applied steps.
4. If coherent suffixes are present, known rewards will be reacquired without
   the episode-6-to-10 score collapse.

