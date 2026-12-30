"""Judged scores of a checkpoint under the scoring rules published for the MMBU public set.

Pass 1, task accuracy T
    detection          boxes against the reference boxes at IoU 0.5, in code (`scoring`)
    every other task   the committed answer is graded by the judge model with the judge prompt of the
                       dataset card: the label set of the question, the question, the reference answer
                       and the model answer. The answer earns credit when the judge's line ends in
                       `[RESULT] 1`.
Pass 2, metadata C
    The judge of this pass is not published. C is scored by the local matcher (`scoring`): a field
    counts when its value equals a reference value after case and punctuation folding, and `unknown`
    never counts. This is a local estimate of C.

The committed answer is read as the organizers describe: thinking blocks and code fences are removed,
the last JSON object is scored, and a reply without one earns nothing. `--raw-fallback` applies the rule
of the dataset card instead, which grades the raw reply when no object is found.

The judge receives text only: the question, its label set, the reference answer and the committed
answer. No image, rationale, metadata reply or identifier is sent.

Grades are kept in a journal keyed by the SHA-256 of the filled judge prompt. An answer that two
checkpoints give to the same question is therefore graded once and earns both the same credit, an
interrupted run continues where it stopped, and a finished run is scored again without any request.
Without `--send` nothing is contacted: the command counts the requests it would make and estimates
their cost, and writes the report only when every grade is already in the journal.

    python -m chrestomed judge work/runs/base/vllm  --name base                 # dry run
    python -m chrestomed judge work/runs/base/vllm  --name base  --send
    python -m chrestomed judge work/runs/seed4/vllm --name seed4 --base base --send

The judge is reached through the Anthropic SDK (`requirements-judge.txt`), which reads the
credentials of the environment.
"""

import ast
import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np

from . import evaluate, public, scoring
from .config import factor

MODEL = "claude-sonnet-5"  # the judge the dataset card names for official scores
MAX_TOKENS = 512           # a ceiling the judge does not see; its one line takes about 40 tokens
EFFORT = "low"
PRICE = {"input": 2.00, "output": 10.00}  # US dollars per million tokens, list price; used for the budget only
TYPICAL_OUTPUT_TOKENS = 90                # of one grade, for the estimate of a dry run

# The judge prompt `open_per_dataset_v3`, quoted from the card of the public set. `check_card` compares
# it with the card of the pinned release.
JUDGE_PROMPT = """\
You are a conservative biomedical answer-equivalence judge for open-ended VQA.

You are grading, not answering. Never supply an answer yourself. Grade only the text given.

Valid labels are the paired closed-VQA options for this same question:
{label_set}

Output rules:
- Output exactly one line.
- Format: Rationale: <brief rationale naming the grounded concept> [RESULT] <0 or 1>
- No markdown, JSON, or extra text.

TWO-GATE DECISION (both gates must pass for [RESULT] 1):

GATE 1 — Grounding (apply first):
Does the MODEL ANSWER actually and unambiguously assert ONE specific concept from the
label set above (or a clear, unambiguous synonym of exactly one listed label)?
- Empty, whitespace-only, or no answer -> [RESULT] 0
- Vague category only ("some pigmented lesion", "an eye disease", "abnormal scan") -> [RESULT] 0
- Off-taxonomy or unrelated to the label set -> [RESULT] 0
- Hedged across multiple labels ("melanoma or nevus", "A or B") -> [RESULT] 0
- Only "closest" to a label without stating that label -> [RESULT] 0
If Gate 1 fails, stop with [RESULT] 0. Do NOT force-map to the nearest label.

GATE 2 — Equivalence (only if Gate 1 passes):
Is the grounded concept the same as the TRUE ANSWER under the equivalence policy above
(same specificity)?
- Broader/narrower, parent/subtype, related-but-distinct -> [RESULT] 0
- Same specific label or unambiguous synonym -> [RESULT] 1

Examples:
TRUE: "melanoma"  MODEL: "some pigmented skin lesion"
Rationale: Vague; no committed label from set. [RESULT] 0
TRUE: "no tumor"  MODEL: "normal brain, no mass"
Rationale: Grounded to no-tumor side; equivalent under binary policy. [RESULT] 1
TRUE: "benign keratosis"  MODEL: "normal skin"
Rationale: Distinct multiclass labels; not equivalent. [RESULT] 0

Question/context:
{question}

TRUE ANSWER:
{true_answer}

MODEL ANSWER:
{model_answer}

Now output exactly one line:
Rationale:"""
PROMPT_SHA256 = "c24a05faadcb87e6d5ad4eecf6e5697f6ba50a7d8dc7614fc510e6a491f8cd7b"
SLOTS = ("label_set", "question", "true_answer", "model_answer")


def card_prompt(cfg, cache):
    """The judge prompt as the card of the pinned public release prints it."""
    card = Path(public.fetch(cfg, cache, "README.md")).read_text()
    return re.search(r"```text\n(.*?)\n```", card[card.index("**Judge prompt**"):], re.DOTALL).group(1)


def check_card(cfg, cache):
    """True when the quoted prompt equals the card; False when the card cannot be read here."""
    if hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest() != PROMPT_SHA256:
        raise ValueError("The quoted judge prompt was edited")
    try:
        found = card_prompt(cfg, cache)
    except Exception as error:  # no network and no cached card: the quoted text and its hash stand alone
        print(f"The dataset card was not read ({type(error).__name__}); the quoted judge prompt is used unchecked")
        return False
    if found != JUDGE_PROMPT:
        raise ValueError("The judge prompt of the pinned dataset card differs from the quoted one")
    return True


def labels(options):
    """Option texts of a row without their leading `A)` or `B.`."""
    listed = ast.literal_eval(options) if isinstance(options, str) and options.strip() else options
    out = [re.sub(r"^[A-Z][.)]\s*", "", str(text).strip()) for text in listed or []]
    if not out or not all(out) or isinstance(listed, str):
        raise ValueError("A judged question needs a label set")
    return out


def fill(row, answer):
    """The judge prompt of one public row and one committed answer."""
    values = {"label_set": "\n".join("- " + label for label in labels(row["options"])), "question": row["question"],
              "true_answer": str(row["answer"]), "model_answer": str(answer)}
    return re.sub(r"\{(%s)\}" % "|".join(SLOTS), lambda m: values[m.group(1)], JUDGE_PROMPT)  # one pass: braces in a value stay


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def verdict(text):
    """1 or 0 when the judge's reply ends in `[RESULT] 1` or `[RESULT] 0`, otherwise None."""
    found = re.search(r"\[RESULT\]\s*([01])\s*$", text or "")
    return int(found.group(1)) if found else None


def committed(reply, raw_fallback=False):
    """The answer a reply commits, or None. With `raw_fallback` a reply without a JSON answer is graded as it is."""
    answer, _ = scoring.output_text(reply)
    if answer is None and raw_fallback:
        answer = reply
    return None if answer is None or not str(answer).strip() else answer


def jobs(raw, cases, task, raw_fallback=False):
    """Judge prompts by question id for every judged question with a committed answer."""
    out = {}
    for row, case in zip(raw, cases, strict=True):
        if row["unique_id"] != case["id"]:
            raise ValueError("Rows and cases are in different order")
        if case["family"] == "detection":
            continue
        answer = committed(task[case["id"]]["reply"], raw_fallback)
        if answer is not None:
            out[case["id"]] = fill(row, answer)
    return out


class Journal:
    """Append-only record of grades; the last line of a prompt is its grade."""

    def __init__(self, path):
        self.path = Path(path)
        self.grades = {}
        if self.path.exists():
            with self.path.open() as stream:
                for line in stream:
                    grade = json.loads(line)
                    if grade["model"] != MODEL or verdict(grade["text"]) != grade["verdict"]:
                        raise ValueError("The journal holds a grade of another judge or an altered grade")
                    self.grades[grade["digest"]] = grade

    def decided(self, key):
        return key in self.grades and self.grades[key]["verdict"] is not None

    def add(self, grade):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(grade, sort_keys=True) + "\n")
        self.grades[grade["digest"]] = grade


def cost(grade):
    return (PRICE["input"] * grade["input_tokens"] + PRICE["output"] * grade["output_tokens"]) / 1e6


def estimate(prompts):
    """Rough cost of grading these prompts, in US dollars, from their length."""
    return sum(PRICE["input"] * len(text) / 3.2 + PRICE["output"] * TYPICAL_OUTPUT_TOKENS for text in prompts) / 1e6


def ask(client, text):
    """One grade: the judge prompt as the only user turn."""
    message = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
                                     messages=[{"role": "user", "content": text}])
    if not re.fullmatch(re.escape(MODEL) + r"(?:-\d{8})?", message.model):
        raise ValueError(f"The reply came from {message.model}")
    reply = "".join(block.text for block in message.content if block.type == "text")
    return {"model": MODEL, "response_model": message.model, "text": reply, "verdict": verdict(reply), "stop": message.stop_reason,
            "input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}


def grade(prompts, journal, budget, workers=8, asker=None):
    """Grade every prompt the journal has not decided, until done or until `budget` dollars are spent here.

    A prompt whose grade carries no verdict (the judge's line was cut or malformed) is asked again on
    the next call. Returns the number of requests made and their cost.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm import tqdm

    pending = {digest(text): text for text in prompts if not journal.decided(digest(text))}
    if not pending:
        return {"requests": 0, "cost": 0.0, "stopped": None}
    if asker is None:
        import anthropic

        client = anthropic.Anthropic(max_retries=8, timeout=120.0)  # the SDK waits and retries on rate limits
        asker = lambda text: ask(client, text)
    stop, lock, state = threading.Event(), threading.Lock(), {"requests": 0, "cost": 0.0}

    def one(key):
        if stop.is_set():
            return
        result = dict(asker(pending[key]), digest=key)
        with lock:  # one writer: the grade is on disk before it is counted
            journal.add(result)
            state["requests"] += 1
            state["cost"] += cost(result)
            if state["cost"] >= budget:
                stop.set()

    failure = None
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, key) for key in pending]
        for future in tqdm(as_completed(futures), total=len(futures), desc="judge grades", unit="answer"):
            try:
                future.result()
            except Exception as error:  # keep what is graded, stop the rest, report the first failure
                stop.set()
                failure = failure or error
    if failure:
        raise RuntimeError(f"Grading stopped after {state['requests']} requests (${state['cost']:.2f}); the grades so far "
                           f"are kept and the same command continues: {type(failure).__name__}: {str(failure)[:300]}") from failure
    return dict(state, stopped="budget" if stop.is_set() else None)


def intervals(rows, cfg, base=None, draws=10_000, seed=0):
    """95% percentile intervals of the scores, resampling whole question wordings."""
    rng = np.random.default_rng(seed)
    names, index = np.unique([r["wording"] for r in rows], return_inverse=True)
    total = lambda values: np.bincount(index, weights=np.asarray(values, float), minlength=len(names))
    pick = rng.integers(0, len(names), size=(draws, len(names)))
    size = total(np.ones(len(rows)))[pick].sum(1)
    t = total([r["hit"] for r in rows])[pick].sum(1) / size
    c = total([r["C"] for r in rows])[pick].sum(1) / size
    s = 0.8 * t + 0.2 * c
    out = {"task": t, "metadata": c, "S": s, "track3": factor(cfg) * s}
    if base is not None:
        out["track2"] = s * (t - total([base[r["id"]] for r in rows])[pick].sum(1) / size)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def score(raw, cases, task, context, journal, cfg, raw_fallback=False, private_counts=None):
    """One row per public question and the judged summary. Every judged answer must have its grade."""
    prompts = jobs(raw, cases, task, raw_fallback)
    rows = []
    for row, case in zip(raw, cases, strict=True):
        uid = case["id"]
        local = scoring.score(case, task[uid]["reply"], context[uid]["reply"])
        key = digest(prompts[uid]) if uid in prompts else None
        if case["family"] == "detection":
            hit = local["T"]
        elif key is None:
            hit = 0  # no committed answer: no credit and no request
        else:
            hit = journal.grades[key]["verdict"] or 0  # a grade without a verdict earns nothing
        rows.append({"id": uid, "family": case["family"], "modality": row["metadata_modality"], "wording": row["question"],
                     "hit": int(hit), "local": local["T"], "C": local["C"], "fields": local["fields"],
                     "task_parsed": local["task_parsed"], "context_parsed": local["context_parsed"], "prompt": key})
    hits = np.array([r["hit"] for r in rows], float)
    meta = np.array([r["C"] for r in rows], float)
    size = factor(cfg)
    table = lambda name, values: {v: {"n": sum(r[name] == v for r in rows), "hits": sum(r["hit"] for r in rows if r[name] == v),
                                      "local_hits": sum(r["local"] for r in rows if r[name] == v)} for v in values}
    used = {r["prompt"] for r in rows if r["prompt"]}
    result = {
        "n": len(rows), "hits": int(hits.sum()), "task": float(hits.mean()), "metadata": float(meta.mean()),
        "S": float(0.8 * hits.mean() + 0.2 * meta.mean()), "size_factor": size,
        "track3": float(size * (0.8 * hits.mean() + 0.2 * meta.mean())),
        "intervals_95_by_wording": intervals(rows, cfg),
        "local": {"hits": sum(r["local"] for r in rows), "judge_only_credits": sum(r["hit"] > r["local"] for r in rows),
                  "local_only_credits": sum(r["hit"] < r["local"] for r in rows)},
        "families": table("family", evaluate.FAMILIES),
        "modalities": table("modality", sorted({r["modality"] for r in rows})),
        "answers": {"judged": len(prompts), "scored_by_iou": sum(r["family"] == "detection" for r in rows),
                    "without_committed_answer": sum(r["family"] != "detection" and not r["prompt"] for r in rows),
                    "without_verdict": sum(journal.grades[k]["verdict"] is None for k in used),
                    "context_unparsed": sum(not r["context_parsed"] for r in rows)},
        "protocol": {"task": "judge on committed answers, IoU 0.5 on boxes", "metadata": "local matcher (official judge unpublished)",
                     "judge": MODEL, "judge_prompt_sha256": PROMPT_SHA256, "judge_max_tokens": MAX_TOKENS, "judge_effort": EFFORT,
                     "unparsed_reply": "raw reply graded" if raw_fallback else "no credit",
                     "distinct_prompts": len(used), "judge_cost_of_these_grades": round(sum(cost(journal.grades[k]) for k in used), 4)},
    }
    if private_counts:
        w = evaluate.private_weights(rows, private_counts)
        mean = lambda x: float((w * x).sum() / w.sum())
        result["private_mix"] = {"task": mean(hits), "metadata": mean(meta), "track3": size * (0.8 * mean(hits) + 0.2 * mean(meta))}
    return rows, result


def track2(rows, result, base_rows, cfg):
    """(0.8 T + 0.2 C) of the checkpoint times its judged task gain over the judged untouched base."""
    base = {r["id"]: r["hit"] for r in base_rows}
    if set(base) != {r["id"] for r in rows}:
        raise ValueError("The base was judged on other questions")
    t_base = sum(base.values()) / len(base)
    return {"base_hits": sum(base.values()), "base_task": t_base, "task_gain": result["task"] - t_base,
            "track2": result["S"] * (result["task"] - t_base),
            "track2_95_by_wording": intervals(rows, cfg, base)["track2"]}
