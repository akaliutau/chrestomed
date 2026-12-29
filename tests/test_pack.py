"""The packed public requests come back unchanged, and a file that is not what its name says is refused."""

import hashlib
import tarfile

import pytest

from chrestomed import cache


def staged(folder):
    (folder / "images").mkdir(parents=True)
    (folder / "requests.jsonl").write_text('{"id": "a"}\n')
    for content in (b"first image", b"second image"):
        (folder / "images" / (hashlib.sha256(content).hexdigest() + ".png")).write_bytes(content)
    return folder


def test_public_requests_survive_packing(tmp_path):
    source = staged(tmp_path / "public")
    first = cache.pack_public(source, tmp_path / "packed")
    assert first == cache.pack_public(source, tmp_path / "again") and first["files"] == 3
    assert cache.unpack_public(tmp_path / "packed", tmp_path / "restored") == {"written": 3}
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        assert (tmp_path / "restored" / path.relative_to(source)).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("name", ["images/" + "0" * 64 + ".png", "images/../escape.png", "notes.txt"])
def test_unexpected_members_are_refused(tmp_path, name):
    (tmp_path / "packed").mkdir()
    payload = tmp_path / "payload"
    payload.write_bytes(b"not what the name says")
    with tarfile.open(tmp_path / "packed" / cache.PUBLIC, "w") as tar:
        tar.add(payload, arcname=name)
    with pytest.raises(ValueError):
        cache.unpack_public(tmp_path / "packed", tmp_path / "restored")
    assert not list((tmp_path / "restored").rglob("*.png")) and not (tmp_path / "escape.png").exists()
