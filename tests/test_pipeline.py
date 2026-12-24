"""Fast checks that need no GPU and no image: the frozen files agree with each other and with the code."""

import json

from chrestomed import panel, prompts, public, scoring
from chrestomed.config import ROOT, factor, load

CFG = load()
ROWS = panel.records(ROOT / CFG["panel"]["records"], CFG["panel"]["sha256"])
RECEIPT = json.loads((ROOT / CFG["panel"]["receipt"]).read_text())


def test_manifest_matches_the_configuration():
    fit, held = panel.split(ROWS, CFG)
    assert len(fit) == CFG["fit"]["updates"] * CFG["fit"]["batch"]
    assert len({r["digest"] for r in ROWS}) == RECEIPT["images"]
    assert sorted(RECEIPT["held_order"]) == list(range(len(held)))
    assert not any(r["family"] == "counting" for r in fit)


def test_exposure_rule_reproduces_the_stored_factors():
    factors = panel.exposure(ROWS, RECEIPT["private_modality_counts"])
    assert {k: round(v, 3) for k, v in factors.items()} == RECEIPT["exposure_factor"]
    assert all(1.0 <= v <= 4.0 for v in factors.values())


def test_targets_follow_the_prompt_contract():
    train, _ = panel.cases(ROWS[:2000], "images")
    for case in train:
        context = case["family"] == "metadata"
        turns = prompts.conversation(case, context)
        assert [t["role"] for t in turns] == (["user"] if context else ["system", "user"])
        reply = prompts.target(case, context)
        committed = scoring.final_object(reply)
        if context:
            assert set(committed["predicted_metadata"]) == set(case["metadata"])
        else:
            assert committed == {"answer": case["answer"]}
            assert scoring.score(case, reply, "")["T"] == 1


def test_matcher():
    case = {"task": "classification", "answer": "glioma", "aliases": ["glioma tumor"], "metadata": {"modality": ["MRI"]},
            "id": 1, "source": "s", "group": "g", "stratum": "classification"}
    assert scoring.score(case, 'A scan.\n{"answer": "Glioma tumor"}', '{"predicted_metadata": {"modality": "mri"}}')["T"] == 1
    assert scoring.score(case, '{"answer": "meningioma"}', "")["T"] == 0
    box = dict(case, task="object detection", answer=[10, 10, 20, 20])
    assert scoring.score(box, '{"answer": [12, 11, 20, 20]}', "")["T"] == 1
    assert scoring.score(box, '{"answer": [40, 40, 20, 20]}', "")["T"] == 0
    count = dict(case, task="counting | cells", answer=3)
    assert scoring.score(count, '{"answer": "3"}', "")["T"] == 1


def test_aliases_are_symmetric_and_size_factor():
    groups = public.alias_groups(ROOT / "data/answer_aliases.json")
    for group in groups[:40]:
        for name in group:
            assert set(public.aliases(name, groups)) >= {n for n in group if public.key(n) != public.key(name)}
    assert abs(factor(CFG) - 1.0816) < 1e-4
