"""Fast checks of the data pipeline tables: they need no download and no image."""

import re

from chrestomed import containers, originals, panel, recipes
from chrestomed.config import ROOT, load

CFG = load()
ROWS = panel.records(ROOT / CFG["panel"]["records"], CFG["panel"]["sha256"])
KEYS = originals.keys()
DIGEST = re.compile(r"[0-9a-f]{64}")


def images_by_source():
    found = {}
    for row in ROWS:
        found.setdefault(row["source"], set()).add(row["image"])
    return found


def test_every_source_has_both_tables():
    assert KEYS == sorted(p.name.removesuffix(".jsonl.gz") for p in originals.ORIGINS.glob("*.jsonl.gz"))
    assert set(KEYS) == set(images_by_source())


def test_origin_tables_cover_the_manifest_exactly():
    wanted = images_by_source()
    for key in KEYS:
        table = originals.origins(key)
        names = [row["image"] for row in table]
        assert len(names) == len(set(names)), key
        assert set(names) == wanted[key], key


def test_rows_name_known_recipes_and_readers():
    for key in KEYS:
        for row in originals.origins(key):
            assert row["recipe"] in recipes.RECIPES, (key, row["recipe"])
            assert row["items"], (key, row["image"])
            for item in row["items"]:
                assert DIGEST.fullmatch(item["sha256"]) and item["bytes"] > 0, (key, row["image"])
                assert item["kind"] in containers.READERS, (key, item["kind"])
        originals.items(key)  # one address per item


def test_every_copy_is_pinned():
    for key in KEYS:
        info = originals.spec(key)
        assert info["key"] == key and info["mode"] in ("auto", "manual"), key
        assert info["host"] and info["id"] and info["terms"], key
        assert info.get("revision") or info.get("sha256") or info.get("md5"), key
        if info["mode"] == "manual":
            assert info.get("steps"), key


def test_a_half_written_original_counts_as_missing(tmp_path):
    key = KEYS[0]
    digest, item = next(iter(originals.items(key).items()))
    folder = tmp_path / key
    folder.mkdir()
    (folder / digest).write_bytes(b"")
    assert digest in originals.missing(key, tmp_path)
    (folder / digest).write_bytes(b"x" * item["bytes"])
    assert digest not in originals.missing(key, tmp_path)
    assert originals.changed(key, tmp_path) == [digest]
