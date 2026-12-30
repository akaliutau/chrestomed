"""Checks for private staging and verification of frozen model repositories."""

import json
from types import SimpleNamespace

import pytest
import yaml

from chrestomed import config, release
from chrestomed.panel import sha


def test_private_upload_stops_before_sending_files_to_public_repo(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    class Api:
        def create_repo(self, repo, **kwargs):
            calls.append((repo, kwargs))

        def model_info(self, repo):
            return SimpleNamespace(private=False)

        def upload_folder(self, **kwargs):
            pytest.fail("A public target must never receive a private upload")

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: Api())
    monkeypatch.setattr(release, "token", lambda: "dummy")
    monkeypatch.setattr(release, "checked", lambda folder: ({"track": 2}, {}))
    with pytest.raises(ValueError, match="not private"):
        release.upload(config.load(), tmp_path, "user/model", send=True)
    assert calls == [("user/model", {"repo_type": "model", "private": True, "exist_ok": False})]


def test_remote_verification_checks_contents_of_small_files(tmp_path):
    commit = "a" * 40
    name = "mmbu_eval.yaml"
    path = tmp_path / name
    path.write_text("track: 2\n")
    local = {name: {"bytes": path.stat().st_size, "sha256": sha(path)}}
    entry = SimpleNamespace(rfilename=name, lfs=None, size=path.stat().st_size)
    info = SimpleNamespace(sha=commit, private=True, gated=False, siblings=[entry])

    def download(*, repo_id, filename, revision):
        assert (repo_id, filename, revision) == ("user/model", name, commit)
        return path

    api = SimpleNamespace(model_info=lambda *args, **kwargs: info, hf_hub_download=download)
    assert release.verify(api, "user/model", commit, local)["private"]
    path.write_text("track: 3\n")
    with pytest.raises(ValueError, match="differs"):
        release.verify(api, "user/model", commit, local)


def test_release_card_documents_the_source_and_licenses(tmp_path):
    cfg = config.load()
    (tmp_path / "mmbu_eval.yaml").write_text("track: 2\n")
    manifest = dict(base=cfg["base_model"], revision=cfg["base_revision"], parameters=cfg["parameters"],
                    files={"model.safetensors": {"sha256": "a" * 64}},
                    tensors_changed=196, tensors_identical_to_base=429)
    scores = dict(n=3107, hits=1, task=0.1, metadata=0.2, S=0.12, local_track3=0.13)
    release.card(cfg, tmp_path, manifest, "Model", "user/Model", scores, scores, seed=1)
    text = (tmp_path / "README.md").read_text()
    settings = yaml.safe_load(text.split("---")[1])
    assert settings["license"] == cfg["release"]["license"]
    assert settings["base_model"] == cfg["base_model"]
    assert "seed 1" in text and "Track 2" in text
    assert "Every image" not in text
    for source in json.loads((config.ROOT / "data/sources.json").read_text()):
        assert (source["publisher_url"] or source["copy_read"]["url"]) in text
    for name in release.LICENSE_FILES:
        assert (tmp_path / name).read_bytes() == (config.ROOT / name).read_bytes()
