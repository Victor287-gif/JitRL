import math


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _dynamic_threshold(retrieval_threshold, step_count):
    progress = min(max(int(step_count), 0), 20) / 20.0
    return float(retrieval_threshold) - 0.1 * progress


def _extract_action_samples(rows, action, threshold):
    action = action.strip() if isinstance(action, str) else ""
    per_episode = {}
    for item in rows or []:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            continue
        tuple_similarity, _, record = item
        if not isinstance(record, dict):
            continue
        record_action = record.get("action", "")
        if not isinstance(record_action, str) or record_action.strip() != action:
            continue

        step = record.get("step", {})
        episode = record.get("episode_number")
        score = (
            step.get("score_before_action", step.get("score"))
            if isinstance(step, dict)
            else None
        )
        final_score = record.get("episode_final_score")
        similarity = record.get("similarity", tuple_similarity)
        if episode is None or not all(
            _finite_number(value)
            for value in (score, final_score, similarity)
        ):
            continue
        if similarity < threshold:
            continue

        sample = {
            "episode": episode,
            "similarity": float(similarity),
            "gain": float(final_score - score),
        }
        previous = per_episode.get(episode)
        if previous is None or sample["similarity"] > previous["similarity"]:
            per_episode[episode] = sample
    return per_episode


def _weighted_stats(samples, threshold):
    if not samples:
        return None

    denominator = max(1e-12, 1.0 - threshold)
    weights = [
        max(0.0, (sample["similarity"] - threshold) / denominator)
        for sample in samples
    ]
    if sum(weights) <= 0:
        weights = [1.0] * len(samples)

    total_weight = sum(weights)
    mean = sum(
        weight * sample["gain"]
        for weight, sample in zip(weights, samples)
    ) / total_weight
    variance = sum(
        weight * (sample["gain"] - mean) ** 2
        for weight, sample in zip(weights, samples)
    ) / total_weight
    effective_count = total_weight ** 2 / sum(
        weight ** 2 for weight in weights
    )
    return {
        "mean": mean,
        "variance": variance,
        "effective_count": effective_count,
    }


def _empty_diagnostic(threshold):
    return {
        "gate_decision": "fallback_m1",
        "utility_raw": None,
        "utility_mean": None,
        "utility_se": None,
        "utility_lcb": None,
        "utility_ucb": None,
        "matched_base_episodes": [],
        "matched_memory_episodes": [],
        "utility_match_threshold": threshold,
    }


def estimate_intervention_utility(
    rows,
    base_action,
    memory_action,
    step_count,
    retrieval_threshold,
    kappa=1.0,
    prior_variance=25.0,
    z_value=1.0,
):
    threshold = _dynamic_threshold(retrieval_threshold, step_count)
    diagnostic = _empty_diagnostic(threshold)

    base_samples = _extract_action_samples(rows, base_action, threshold)
    memory_samples = _extract_action_samples(rows, memory_action, threshold)
    for episode in set(base_samples) & set(memory_samples):
        base_samples.pop(episode)
        memory_samples.pop(episode)

    diagnostic["matched_base_episodes"] = sorted(base_samples)
    diagnostic["matched_memory_episodes"] = sorted(memory_samples)

    base_stats = _weighted_stats(list(base_samples.values()), threshold)
    memory_stats = _weighted_stats(list(memory_samples.values()), threshold)
    if base_stats is None or memory_stats is None:
        return diagnostic

    utility_raw = memory_stats["mean"] - base_stats["mean"]
    paired_support = min(
        base_stats["effective_count"],
        memory_stats["effective_count"],
    )
    safe_kappa = max(0.0, float(kappa))
    shrinkage = (
        paired_support / (paired_support + safe_kappa)
        if paired_support + safe_kappa > 0
        else 0.0
    )
    utility_mean = shrinkage * utility_raw
    safe_prior_variance = max(0.0, float(prior_variance))
    utility_variance = (
        (memory_stats["variance"] + safe_prior_variance)
        / (memory_stats["effective_count"] + 1.0)
        + (base_stats["variance"] + safe_prior_variance)
        / (base_stats["effective_count"] + 1.0)
    )
    utility_se = math.sqrt(max(0.0, utility_variance))
    safe_z = max(0.0, float(z_value))
    utility_lcb = utility_mean - safe_z * utility_se
    utility_ucb = utility_mean + safe_z * utility_se

    if utility_lcb > 0:
        gate_decision = "accept_memory"
    elif utility_ucb < 0:
        gate_decision = "reject_memory"
    else:
        gate_decision = "fallback_m1"

    diagnostic.update(
        {
            "gate_decision": gate_decision,
            "utility_raw": utility_raw,
            "utility_mean": utility_mean,
            "utility_se": utility_se,
            "utility_lcb": utility_lcb,
            "utility_ucb": utility_ucb,
        }
    )
    return diagnostic
