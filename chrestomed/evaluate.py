"""Score both public passes of one checkpoint on the local machine, without a judge model.

Reported: local task hits (reference or an equivalent label name; integers for counts; IoU 0.5
for boxes), strict hits (reference only), metadata accuracy, the Track 3 value with the size factor
of the checkpoint, the same value with public questions reweighted to the private modality counts,
and, when the replies of the untouched base are given, the Track 2 value.

The challenge grades text answers with a judge model, which also accepts answers this matcher
rejects. Local scores are therefore a lower-bound proxy for comparing checkpoints, not the official
score.

    python -m chrestomed evaluate work/runs/<name>/public --name <name> [--base work/runs/base/public]
    python -m chrestomed evaluate --compare <name> <other>
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import scoring
from .config import factor

FAMILIES = ("classification", "cls_from_det", "cls_from_seg", "counting", "detection")


def read(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def interval(delta, groups, weights=None, draws=10_000, seed=0):
    """Paired percentile interval of a (weighted) mean difference, resampling whole groups."""
    rng = np.random.default_rng(seed)
    weights = np.ones(len(delta)) if weights is None else weights
    labels, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=delta * weights, minlength=len(labels))
    sizes = np.bincount(index, weights=weights, minlength=len(labels))
    pick = rng.integers(0, len(labels), size=(draws, len(labels)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def replies(folder, ids):
    task = {r["id"]: r for r in read(Path(folder) / "public-task.jsonl")}
    context = {r["id"]: r for r in read(Path(folder) / "public-context.jsonl")}
    if set(task) != ids or set(context) != ids:
        raise ValueError("The replies do not cover both passes of every public question")
    return task, context


def private_weights(rows, private_counts):
    """Weight each public question so that modality shares follow the published private counts."""
    public = Counter(r["modality"] for r in rows)
    total = sum(private_counts.values())
    share = lambda m: (private_counts[m] / total) / (public[m] / len(rows)) if public[m] else 0.0
    weight = {m: float(np.mean([share(part) for part in m.split("|")])) for m in public}
    return np.array([weight[r["modality"]] for r in rows])


def score(folder, raw, cases, cfg, private_counts=None):
    """One row per public question and the summary of the checkpoint whose replies are in `folder`."""
    task, context = replies(folder, {c["id"] for c in cases})
    size = factor(cfg)
    rows = []
    for r, c in zip(raw, cases, strict=True):
        uid = c["id"]
        s = scoring.score(c, task[uid]["reply"], context[uid]["reply"])
        strict = scoring.score(dict(c, aliases=[]), task[uid]["reply"], "")["T"]
        rows.append({"id": uid, "family": c["family"], "modality": r["metadata_modality"], "wording": r["question"],
                     "hit": s["T"], "strict": strict, "C": s["C"], "fields": s["fields"],
                     "task_parsed": s["task_parsed"], "context_parsed": s["context_parsed"],
                     "task_eos": task[uid]["eos"], "context_eos": context[uid]["eos"]})
    n = len(rows)
    a = np.array([r["hit"] for r in rows], float)
    c = np.array([r["C"] for r in rows], float)
    fields, hits = Counter(), Counter()
    for r in rows:
        for k, v in r["fields"].items():
            fields[k] += 1
            hits[k] += v
    table = lambda name, values: {
        v: {"n": sum(r[name] == v for r in rows), "hits": sum(r["hit"] for r in rows if r[name] == v),
            "strict": sum(r["strict"] for r in rows if r[name] == v),
            "metadata": float(np.mean([r["C"] for r in rows if r[name] == v]))} for v in values}
    result = {
        "n": n, "hits": int(a.sum()), "strict_hits": sum(r["strict"] for r in rows),
        "task": float(a.mean()), "metadata": float(c.mean()), "S": float(0.8 * a.mean() + 0.2 * c.mean()),
        "size_factor": size, "local_track3": size * (0.8 * a.mean() + 0.2 * c.mean()),
        "families": table("family", FAMILIES),
        "modalities": table("modality", sorted({r["modality"] for r in rows})),
        "fields": {k: {"n": fields[k], "accuracy": hits[k] / fields[k]} for k in sorted(fields)},
        "parse_failures": {"task": sum(not r["task_parsed"] for r in rows),
                           "context": sum(not r["context_parsed"] for r in rows),
                           "task_without_eos": sum(not r["task_eos"] for r in rows),
                           "context_without_eos": sum(not r["context_eos"] for r in rows)},
    }
    if private_counts:
        w = private_weights(rows, private_counts)
        mean = lambda x: float((w * x).sum() / w.sum())
        result["private_mix"] = {"task": mean(a), "metadata": mean(c),
                                 "local_track3": size * (0.8 * mean(a) + 0.2 * mean(c))}
    return rows, result


def track2(result, base_result):
    """(0.8 T + 0.2 C) of the fitted checkpoint times its task gain over the untouched base."""
    gain = result["task"] - base_result["task"]
    return {"base_hits": base_result["hits"], "task_gain": gain, "local_track2": result["S"] * gain}


def compare(first, second, cfg, private_counts=None):
    """Paired difference of two scored checkpoints: all questions, private mix, and without counting."""
    a = {r["id"]: r for r in first}
    b = {r["id"]: r for r in second}
    if set(a) != set(b):
        raise ValueError("Different questions")
    rows = [a[u] for u in sorted(a)]
    size = factor(cfg)
    delta = np.array([size * (0.8 * (r["hit"] - b[r["id"]]["hit"]) + 0.2 * (r["C"] - b[r["id"]]["C"])) for r in rows])
    task = np.array([r["hit"] - b[r["id"]]["hit"] for r in rows], float)
    wording = np.array([r["wording"] for r in rows])
    keep = np.array([r["family"] != "counting" for r in rows])
    result = {
        "local_track3_change": float(delta.mean()), "change_95_by_wording": interval(delta, wording),
        "without_counting_change": float(delta[keep].mean()),
        "without_counting_95_by_wording": interval(delta[keep], wording[keep]),
        "task_hits_change": int(task.sum()), "task_hits_change_without_counting": int(task[keep].sum()),
        "families": {f: int(sum(t for t, r in zip(task, rows) if r["family"] == f)) for f in FAMILIES},
        "modalities": {m: int(sum(t for t, r in zip(task, rows) if r["modality"] == m))
                       for m in sorted({r["modality"] for r in rows})},
    }
    if private_counts:
        w = private_weights(rows, private_counts)
        result["private_mix_change"] = float((w * delta).sum() / w.sum())
        result["private_mix_95_by_wording"] = interval(delta, wording, w)
    return result


def answer_types(rows_scored, cases, task_replies):
    """How many replies of each family commit the kind of answer the family expects.

    A fit can learn to answer one family in the form of another, for example a label where a count
    is asked. The total score hides that; this table shows it.
    """
    table = {}
    for c in cases:
        answer, _ = scoring.output_text(task_replies[c["id"]]["reply"])
        if answer is None:
            kind = "unparsed"
        elif isinstance(answer, list):
            kind = "boxes" if scoring.boxes(answer) else "empty list"
        elif isinstance(answer, (int, float)) or str(answer).strip().isdigit():
            kind = "number"
        else:
            kind = "label"
        table.setdefault(c["family"], Counter())[kind] += 1
    return {family: dict(sorted(kinds.items())) for family, kinds in sorted(table.items())}
