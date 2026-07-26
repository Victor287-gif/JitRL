# M4 Verified Reward-Suffix Replay Design

## 1. Objective

M4 aims to increase the 10-episode mean environment score on the Jericho
`library` game by replaying only historically verified, locally executable
actions on short suffixes that lead to positive environment reward.

M4 is derived from the paper-faithful M1 baseline at commit `98cb7b0`. It
does not import M2 intervention-utility gating or M3 residual-coverage memory.
It preserves:

- Qwen3-32B as agent and evaluator;
- deterministic action selection;
- the 60-step, 10-episode Library protocol;
- the strict batched reflective evaluator and 60/60 validation;
- M1 confidence advantage with prior strength 1;
- all M1 retrieval, gamma, lambda, alpha, temperature, and candidate-action
  settings.

The only algorithmic addition is verified reward-suffix replay.

## 2. Evidence and Failure Analysis

M3 scored:

```text
[2, 14, 13, 15, 21, 13, 7, 19, 14, 19]
```

Its mean was 13.70, below M1's 17.30 and B1's 16.10. This was not an
evaluator failure: all ten episodes were reflective 60/60 episodes with no
fallback or API error.

M3 actively influenced the policy:

- 298 target-active steps;
- 39 target segments;
- 17 target completions;
- 26 target timeouts.

The target label did not provide a reliable executable route. The archive also
fragmented semantically related reward events, such as `look in stacks` and
`look in books`.

An offline feasibility analysis compared each M3 episode with the best
previous episode. After excluding short transient observations, exact state
matches on reward-bearing suffixes still covered 145 decisions. The current
policy disagreed with the historical action on 113 of those decisions.

The opportunity is therefore not broader semantic generalization. There are
already enough exact, locally reusable decisions.

## 3. Core Hypothesis

In a deterministic text environment, a successful trajectory should be
treated as a partially executable program with runtime assertions, not as
general advice.

Memory should intervene only when all of the following are true:

1. the current normalized observation exactly matches a historical anchored
   observation;
2. the historical action is still in the current valid-action list;
3. the historical step lies no more than 12 steps before a positive
   environment-score event;
4. the associated reward event has not already been completed or blocked in
   the current episode.

If any assertion fails, M4 returns control to unchanged M1.

This deliberately reduces memory coverage. The hypothesis is that fewer,
verified interventions will outperform frequent approximate interventions.

## 4. Reward-Suffix Option Construction

M4 builds a replay cache only from persisted episodes satisfying:

```text
step_score_source = llm_reflective
evaluator_valid_steps = len(steps)
evaluator_fallback_reason = None
```

For each positive `delta_score` at terminal step `u`, M4 considers source
steps `j` where:

```text
0 <= u - j <= 12
```

Each replay record contains:

```text
record_id
reward_event_id
source_episode_index
source_final_score
source_step_index
reward_step_index
distance_to_reward
reward
state_key
action
next_state_key
```

`reward_event_id` is a stable hash of the terminal pre-action state, terminal
action, and positive score delta. It is local and deterministic; it does not
require an LLM call.

## 5. State Anchoring and Loop Exclusion

`state_key` is derived from the normalized observation text:

- lowercase;
- whitespace collapsed;
- punctuation-insensitive tokenization;
- common stop words removed for the token-count check.

An observation is anchored only if it contains at least eight non-stopword
tokens. Short feedback such as `taken`, `dropped`, or `you already have that`
cannot trigger replay.

A historical step is excluded when:

```text
delta_score == 0
and state_key == next_state_key
```

This prevents replay from preserving a known self-loop merely because that
loop appeared before a later reward.

The inventory is persisted as a diagnostic but is not part of the first
pilot's exact state key. Requiring exact inventory would make the cache too
brittle before its empirical coverage is known.

## 6. Candidate Selection

At each decision, M1 first performs its unchanged LLM call and confidence
advantage correction.

M4 then queries the replay cache using the exact current `state_key`. A record
is eligible only if:

- its action is exactly present in the current valid-action list;
- its reward event is neither completed nor blocked in the current episode;
- its record is not blocked by a previous transition mismatch.

Eligible records are ranked deterministically by:

1. greater source final score;
2. shorter distance to positive reward;
3. greater positive reward;
4. greater independent episode support for the same state-action-event tuple;
5. earlier source step;
6. stable record ID.

The selected replay action overrides the final M1 action. The original LLM
response is retained for evaluator reasoning and logging. No additional LLM
or embedding call is introduced.

## 7. Runtime Verification and Termination

When M4 applies a replay action, it stores the expected `next_state_key`.

At the next decision:

- if the normalized observed state equals the expected next state, the replay
  transition is verified;
- otherwise the record is blocked for the remainder of the episode and M1
  resumes.

For a terminal replay record:

- a matching positive score delta completes its `reward_event_id`;
- a zero or negative delta blocks the event for the remainder of the episode.

Completing an event extinguishes all prefix records associated with that event
for the current episode. This prevents repeating an already collected reward.

M4 does not lock the whole episode to one trajectory. Exact state matching can
resume replay after M1 exploration returns to a known controllable state.

## 8. Persistence and Diagnostics

M4 persists its compiled cache separately:

```text
verified_reward_suffix_cache.json
```

Each game-history step records:

```text
verified_replay_enabled
base_action
replay_candidate_count
replay_applied
replay_record_id
replay_reward_event_id
replay_source_episode
replay_source_final_score
replay_distance_to_reward
replay_expected_reward
replay_expected_next_state_key
replay_transition_verified
replay_block_reason
replay_event_completed
replay_event_blocked
replay_inventory
replay_valid_actions
```

Episode analysis must report:

- replay opportunities;
- applied overrides;
- disagreements with M1;
- verified and failed transitions;
- reward-event completions;
- blocked records and events;
- score obtained before and after the last replayed reward;
- evaluator source, valid-step count, and fallback reason.

## 9. Error Handling

- Missing or corrupt replay cache: rebuild from valid persisted episodes.
- No valid reflective episodes: run unchanged M1.
- No exact anchored state match: run unchanged M1.
- Missing valid-action list: do not apply replay.
- Historical action absent from current valid actions: do not apply replay.
- Transition mismatch: block only the implicated record for the current
  episode.
- Terminal replay without expected reward: block the associated reward event
  for the current episode.
- Evaluator-invalid episode: exclude it from replay compilation.
- Replay diagnostic failure: preserve the environment episode and use M1 for
  that decision.

## 10. Isolation

Implementation branch:

```text
codex/verified-reward-suffix-replay
```

Formal output:

```text
output/exp_m4_verified_reward_suffix_replay_qwen3_library_10
```

Smoke output:

```text
output/exp_m4_verified_reward_suffix_replay_qwen3_library_smoke
```

M1, M2, M3, MMA, and LOCOMO branches, outputs, memories, and running sessions
must not be modified.

## 11. Validation

### Unit tests

Tests must cover:

- invalid evaluator episodes are excluded;
- only steps within the 12-step reward horizon compile;
- short transient states are excluded;
- zero-reward self-loops are excluded;
- exact state and valid-action checks are mandatory;
- deterministic ranking prefers the higher-scoring source trajectory;
- completed and blocked events extinguish their prefixes;
- transition mismatch blocks replay;
- disabled M4 leaves M1 behavior unchanged;
- diagnostics persist through `CrossEpisodeMemory`.

### Offline replay

Run a read-only diagnostic against the completed M3 episodes to report exact
anchored coverage, disagreements, and candidate source scores. This is
feasibility evidence, not an environment result.

### Live smoke

Run two episodes from empty M4 memory. The smoke passes only if:

- both evaluators are reflective 60/60 with no fallback;
- the cache is non-empty after episode 1;
- episode 2 records at least one replay opportunity and one applied replay;
- all applied replay actions are in the current valid-action list;
- no API error or traceback occurs.

### Formal pilot

Run ten episodes from empty formal memory using seeds 0 through 9.

Primary success criterion:

```text
M4 mean > M1 mean 17.30
```

Secondary diagnostics:

- mean and sample standard deviation;
- first-five and last-five means;
- number of episodes below 15;
- maximum score;
- replay intervention count and verification rate;
- score after the last known reward versus remaining exploration gain.

If the ten-episode mean does not exceed 17.30, do not continue to 20 episodes.
Analyze failed replay assertions before adding another component.

## 12. Falsifiable Predictions

If the hypothesis is correct:

1. replay will intervene on fewer decisions than M3's 298 target-active steps;
2. most applied replay transitions will verify against their expected next
   states;
3. after a high-scoring episode appears, later scores will show a higher floor;
4. known reward events will be reacquired earlier, leaving more steps for
   exploration beyond the best known score.

The hypothesis is rejected if replay is rarely applicable, frequently fails
transition verification, or lowers the ten-episode mean relative to M1.
