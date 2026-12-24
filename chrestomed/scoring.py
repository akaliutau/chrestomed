"""Local matcher: committed answers against references, without a judge model.

Text answers match after case and punctuation folding, against the reference or one of its listed
equivalent label names; counts must be equal integers; a box matches at IoU 0.5 or more. The
challenge grades text answers with a judge model, so these scores are a local lower-bound proxy.
"""
from __future__ import annotations

import json
import math
import re
from statistics import mean

from .prompts import family


def _committed(reply):
    """Read complete outer JSON values, ignoring braces in strings and thinking."""
    text = re.sub(r"<think\b[^>]*>.*?(?:</think>|$)", "", reply, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"```(?:json\b)?", "", text, flags=re.IGNORECASE)
    start = None
    depth = 0
    quoted = escaped = False
    last, prefix = None, ""
    for i, ch in enumerate(text):
        if not depth:
            if ch in "[{":
                start, depth = i, 1
            continue
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0 and text[start] == "{":
                try:
                    last = json.loads(text[start:i + 1])
                except ValueError:
                    last = None
                prefix = text[:start]
    if depth and text[start] == "{":
        return None, ""
    return last, prefix


def final_object(text: str, *, context: bool = False) -> dict | None:
    """Apply the same final-object extraction in both independent passes."""
    return _committed(text)[0]


def output_text(reply):
    """Return the committed answer and whether a rationale precedes the final JSON."""
    obj, prefix = _committed(reply)
    if not obj or obj.get("answer") is None:
        return None, False
    return obj["answer"], any(c.isalpha() for c in prefix)


def normal(value) -> str:
    # The star distinguishes the MRI contrast from ordinary T2 weighting.
    text = re.sub(r"\bt2(?:\s*[*∗⋆＊]|[\s-]*star\b)", "t2 star ", str(value).casefold())
    return re.sub(r"[\W_]+", " ", text).strip()


def matches(value, references) -> bool:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return False
    return any(normal(value) == normal(ref) for ref in references)


def boxes(value) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list) or not value:
        return []
    candidates = value if isinstance(value[0], list) else [value]
    return [b for b in candidates if isinstance(b, list) and len(b) == 4
            and all(type(v) in (float, int) and math.isfinite(v) for v in b) and b[2] > 0 and b[3] > 0]


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return intersection / (aw * ah + bw * bh - intersection)


def score(case, task_text: str, context_text: str) -> dict:
    pred, has_rationale = output_text(task_text)
    task_family = family(case["task"])
    if task_family == "detection":
        if case["answer"] == []:
            correct = pred == []
        else:
            correct = any(iou(p, g) >= 0.5 for p in boxes(pred) for g in boxes(case["answer"]))
    elif task_family == "counting":
        correct = re.fullmatch(r"\d+", str(pred).strip()) is not None and int(pred) == int(case["answer"])
    else:
        correct = matches(pred, [case["answer"], *case.get("aliases", [])])
        if not correct and task_family == "cls_from_seg" and isinstance(pred, str):
            correct = {normal(v) for v in pred.split(",")} == {normal(v) for v in str(case["answer"]).split(",")}
    context_obj = final_object(context_text, context=True) or {}
    ctx = context_obj.get("predicted_metadata")
    explanation = context_obj.get("perception_rationale")
    values = {k.replace("_", " "): v for k, v in ctx.items()} if isinstance(ctx, dict) else {}
    fields = {}
    for k, refs in case["metadata"].items():
        value = values.get(k.replace("_", " "))
        fields[k] = int(normal(value) != "unknown" and matches(value, refs))
    return {"id": case["id"], "source": case["source"], "group": case["group"], "stratum": case["stratum"],
            "family": task_family, "T": int(correct), "C": mean(fields.values()), "fields": fields,
            "task_parsed": pred is not None, "context_parsed": isinstance(ctx, dict),
            "task_rationale": has_rationale,
            "context_rationale": isinstance(explanation, str) and bool(explanation.strip()),
            "task_reply": task_text, "context_reply": context_text}
