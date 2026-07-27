# M5 Progress-Contracted Replay Amendment

This amendment supersedes the single-mechanism scope in
`2026-07-27-trajectory-consistent-potential-descent-design.md`. The user
explicitly prioritizes score improvement over strict single-variable
attribution.

M5 is therefore one coherent control package with four invariants:

1. **Trajectory contract:** consecutive replay stays on one reward event and
   source episode, advances source time, and strictly reduces distance.
2. **Global replay tabu:** an identical normalized state-action pair may be
   replayed at most once per episode. The LLM may still choose it itself; only
   memory override is suppressed.
3. **Failure cooldown:** after an option violates its contract, the next three
   decisions are pure M1 decisions. Cooldown decrements once per decision and
   cannot be bypassed by another memory option.
4. **Frontier release:** replay tracks cumulative environment reward and the
   best final score among its valid source episodes. Once the current episode
   reaches that historical frontier, replay is disabled for the remainder of
   the episode so M1 can explore beyond known performance.

These safeguards address different manifestations of the same M4 failure:
memory retaining control without demonstrating new long-horizon progress.

Additional diagnostics:

```text
replay_pair_tabu_count
replay_cooldown_remaining
replay_cooldown_decisions
replay_current_score
replay_historical_frontier
replay_frontier_released
```

The smoke must verify the invariants mechanically. The formal comparison
remains against M1 mean 17.30 and B1 mean 16.10, but a negative result will be
analyzed at the package and internal-counter level rather than claimed as a
single-variable ablation.

