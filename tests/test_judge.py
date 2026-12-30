"""The judged scoring without a judge: a stand-in grades the answers, nothing is contacted."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from chrestomed import judge, serve
from chrestomed.config import factor, load

CFG = load()
META = {"modality": ["MRI"]}


def question(uid, task, answer, options, text=None):
    family = judge.scoring.family(task)
    raw = {"unique_id": uid, "task": task, "question": text or f"What is shown in image {uid}?", "answer": str(answer),
           "options": repr(options) if options else "", "metadata_modality": "MRI"}
    case = {"id": uid, "task": task, "family": family, "answer": answer, "aliases": [], "metadata": META,
            "source": "s", "group": uid, "stratum": family}
    return raw, case


QUESTIONS = [
    question("a", "classification | tumor", "glioma", ["A) glioma", "B. meningioma", "C) none of the above"]),
    question("b", "classification | tumor", "meningioma", ["A) glioma", "B. meningioma", "C) none of the above"]),
    question("c", "counting | cells", "3", ["A) 0-5", "B) 6-10"]),
    question("d", "object detection | polyp", [10, 10, 20, 20], None),
    question("e", "classification from segmentation", "liver", ["A) liver", "B) spleen"]),
]
RAW, CASES = [q[0] for q in QUESTIONS], [q[1] for q in QUESTIONS]
CONTEXT = '{"predicted_metadata": {"modality": "mri"}}'
TASK = {
    "a": 'A scan.\n{"answer": "glioma tumour"}',   # not an exact match: the judge decides
    "b": '{"answer": "glioma"}',                   # wrong
    "c": "three cells",                            # no committed answer
    "d": '{"answer": [12, 11, 20, 20]}',           # box, scored in code
    "e": '```json\n{"answer": "liver"}\n```',
}


def replies(task=TASK):
    return ({k: {"id": k, "reply": v} for k, v in task.items()}, {k: {"id": k, "reply": CONTEXT} for k in task})


def stand_in(calls):
    """Grades an answer as correct when the reference answer starts it; counts the requests."""
    def asker(text):
        calls.append(text)
        truth = text.split("TRUE ANSWER:\n")[1].split("\n")[0]
        answer = text.split("MODEL ANSWER:\n")[1].split("\n")[0]
        hit = int(answer.startswith(truth))
        return {"model": judge.MODEL, "text": f"Rationale: compared. [RESULT] {hit}", "verdict": hit, "stop": "end_turn",
                "input_tokens": 500, "output_tokens": 40}
    return asker


def test_prompt_is_the_quoted_one_and_is_filled_once():
    assert hashlib.sha256(judge.JUDGE_PROMPT.encode()).hexdigest() == judge.PROMPT_SHA256
    assert all(judge.JUDGE_PROMPT.count("{%s}" % slot) == 1 for slot in judge.SLOTS)
    raw = dict(RAW[0], question="Is {model_answer} here?")
    text = judge.fill(raw, "{true_answer} or {label_set}")
    assert "- glioma\n- meningioma\n- none of the above\n" in text
    assert "Is {model_answer} here?" in text and "MODEL ANSWER:\n{true_answer} or {label_set}\n" in text
    assert text.startswith(judge.JUDGE_PROMPT[:200]) and text.endswith("Rationale:")
    with pytest.raises(ValueError):
        judge.fill(dict(RAW[0], options=""), "glioma")


def test_verdict_and_committed_answer():
    assert judge.verdict("Rationale: same entity. [RESULT] 1") == 1
    assert judge.verdict("Rationale: other label. [RESULT] 0\n") == 0
    assert judge.verdict("[RESULT] 1 because it matches") is None
    assert judge.verdict("") is None
    assert judge.committed('<think>x</think>{"answer": "glioma"}') == "glioma"
    assert judge.committed("glioma") is None
    assert judge.committed("glioma", raw_fallback=True) == "glioma"
    assert judge.committed('{"answer": ""}') is None


def test_only_committed_answers_of_judged_tasks_are_sent():
    task, _ = replies()
    assert set(judge.jobs(RAW, CASES, task)) == {"a", "b", "e"}
    assert set(judge.jobs(RAW, CASES, task, raw_fallback=True)) == {"a", "b", "c", "e"}
    with pytest.raises(ValueError):
        judge.jobs(RAW[::-1], CASES, task)


def test_grades_are_kept_reused_and_scored(tmp_path):
    task, context = replies()
    journal, calls = judge.Journal(tmp_path / "grades.jsonl"), []
    prompts = sorted(set(judge.jobs(RAW, CASES, task).values()))
    done = judge.grade(prompts, journal, budget=1.0, workers=2, asker=stand_in(calls))
    assert done["requests"] == 3 and done["stopped"] is None and len(calls) == 3

    again = judge.Journal(tmp_path / "grades.jsonl")            # a second run reads the journal and asks nothing
    assert judge.grade(prompts, again, 1.0, asker=stand_in(calls))["requests"] == 0 and len(calls) == 3

    rows, result = judge.score(RAW, CASES, task, context, again, CFG)
    hits = {r["id"]: r["hit"] for r in rows}
    assert hits == {"a": 1, "b": 0, "c": 0, "d": 1, "e": 1}
    assert {r["id"]: r["local"] for r in rows}["a"] == 0        # the exact matcher misses what the judge accepts
    assert result["hits"] == 3 and result["local"]["hits"] == 2 and result["local"]["judge_only_credits"] == 1
    assert result["answers"] == {"judged": 3, "scored_by_iou": 1, "without_committed_answer": 1, "without_verdict": 0,
                                 "context_unparsed": 0}
    assert result["metadata"] == 1.0 and abs(result["S"] - (0.8 * 0.6 + 0.2)) < 1e-12
    assert abs(result["track3"] - factor(CFG) * result["S"]) < 1e-12
    low, high = result["intervals_95_by_wording"]["task"]
    assert 0.0 <= low <= result["task"] <= high <= 1.0

    base_task = dict(TASK, a='{"answer": "meningioma"}', e="liver")
    base, base_context = replies(base_task)
    judge.grade(sorted(set(judge.jobs(RAW, CASES, base).values())), again, 1.0, asker=stand_in(calls))
    base_rows, base_result = judge.score(RAW, CASES, base, base_context, again, CFG)
    assert base_result["hits"] == 1
    value = judge.track2(rows, result, base_rows, CFG)
    assert abs(value["track2"] - result["S"] * (0.6 - 0.2)) < 1e-12 and value["base_hits"] == 1


def test_an_unfinished_grade_is_asked_again_and_the_budget_stops(tmp_path):
    task, _ = replies()
    prompts = sorted(set(judge.jobs(RAW, CASES, task).values()))
    journal, calls = judge.Journal(tmp_path / "grades.jsonl"), []
    cut = lambda text: {"model": judge.MODEL, "text": "Rationale: the two", "verdict": None, "stop": "max_tokens",
                        "input_tokens": 500, "output_tokens": 256}
    judge.grade(prompts[:1], journal, 1.0, asker=cut)
    assert not journal.decided(judge.digest(prompts[0]))
    judge.grade(prompts[:1], journal, 1.0, asker=stand_in(calls))
    assert judge.Journal(tmp_path / "grades.jsonl").decided(judge.digest(prompts[0])) and len(calls) == 1

    stopped = judge.grade(prompts, judge.Journal(tmp_path / "other.jsonl"), budget=0.0, workers=1, asker=stand_in([]))
    assert stopped["stopped"] == "budget" and stopped["requests"] == 1

    def broken(text):
        raise ConnectionError("no route")
    with pytest.raises(RuntimeError, match="the same command continues"):
        judge.grade(prompts, judge.Journal(tmp_path / "third.jsonl"), 1.0, workers=1, asker=broken)

    lines = (tmp_path / "grades.jsonl").read_text().splitlines()
    (tmp_path / "edited.jsonl").write_text(json.dumps(dict(json.loads(lines[-1]), verdict=0)) + "\n")
    with pytest.raises(ValueError):
        judge.Journal(tmp_path / "edited.jsonl")


def test_a_repository_is_served_only_at_a_full_commit():
    for revision in (None, "main", "c260329"):
        with pytest.raises(ValueError):
            serve.hub_folder("owner/name", revision)


def test_judge_checks_exact_model_not_just_family():
    reply = SimpleNamespace(model=judge.MODEL, content=[SimpleNamespace(type="text", text="[RESULT] 1")],
                            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=600, output_tokens=45))
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: reply))
    assert judge.ask(client, "prompt")["verdict"] == 1
    reply.model = judge.MODEL + "-20260901"
    assert judge.ask(client, "prompt")["response_model"] == reply.model
    reply.model = judge.MODEL + "-6"
    with pytest.raises(ValueError, match="reply came from"):
        judge.ask(client, "prompt")
