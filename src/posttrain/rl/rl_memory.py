"""Synthetic context and action-density workloads, never training trajectories."""
from copy import deepcopy

from posttrain.rl.training_preflight import action_positions


def stress_groups(groups, profile):
    """Repeat public conditioning and sampled actions into explicit mask blocks.

    Source outcome labels only supply a nonzero gradient workload. Padding changes
    the policy context, so these histories are neither on-policy samples nor new
    task labels. The caller must never use the resulting adapters as candidates.
    """
    prompt = profile["prompt_tokens"]
    actions = profile["action_tokens"]
    observations = profile["observation_tokens"]
    sizes = [prompt, *actions, *observations]
    if (len(actions) != 3 or len(observations) != 2 or
            any(type(n) is not int or n <= 0 for n in sizes) or
            sum(sizes) != profile["history_tokens"]):
        raise ValueError("Invalid synthetic workload dimensions")

    def repeat(tokens, count):
        if not tokens:
            raise ValueError("Missing source token class")
        return (tokens * ((count + len(tokens) - 1) // len(tokens)))[:count]

    result = deepcopy(groups)
    for source_group, group in zip(groups, result):
        for source, episode in zip(source_group["episodes"], group["episodes"]):
            trace = source["trajectory"]
            action_positions(trace)
            public = [t for t, m in zip(trace["input_ids"], trace["action_mask"]) if not m]
            sampled = [t for t, m in zip(trace["input_ids"], trace["action_mask"]) if m]
            ids = repeat(public, prompt)
            mask = [0] * prompt
            blocks = [{"kind": "conditioning", "start": 0, "end": prompt}]
            for i, count in enumerate(actions):
                start = len(ids)
                ids.extend(repeat(sampled, count))
                mask.extend([1] * count)
                blocks.append({"kind": "sampled_action_repeat", "start": start, "end": len(ids)})
                if i < len(observations):
                    start = len(ids)
                    ids.extend(repeat(public, observations[i]))
                    mask.extend([0] * observations[i])
                    blocks.append({"kind": "conditioning", "start": start, "end": len(ids)})
            episode["trajectory"] = {
                "input_ids": ids, "action_mask": mask, "blocks": blocks,
                "synthetic_memory_only": True,
                "source_outcomes_are_task_labels_for_this_history": False,
            }
            action_positions(episode["trajectory"])
    return result
