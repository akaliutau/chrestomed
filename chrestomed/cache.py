"""A private copy of the prepared images on the Hugging Face Hub, so that the build runs once.

The prepared images are packed into one tar file per source. Member order and metadata are fixed, so
equal images give equal files. The repository is a dataset repository and has to stay private:
several sources may be used but not passed on. `push` refuses a repository that is not private, and
`pull` checks every file against the manifest before it is used.

    python -m chrestomed cache push --repo <owner/name>            # dry run: packs and reports
    python -m chrestomed cache push --repo <owner/name> --send
    python -m chrestomed cache pull --repo <owner/name>

The repository is also how a GPU job on rented compute receives its inputs: when the public requests
are staged, `push` adds them as one more tar, and `pull` inside the job restores the images and the
requests. A job reads a few large files far faster than tens of thousands of small ones. The
repository can be named once in the environment variable `CHRESTOMED_CACHE` instead of `--repo`, and
`pull` reads with `HF_TOKEN` when it is set.
"""

import hashlib
import json
import os
import re
import tarfile
from pathlib import Path

from tqdm import tqdm

from . import panel

MEMBER = re.compile(r"[0-9a-f]{64}\.[a-z0-9]+")
PUBLIC = "public.tar"
CARD = """---
license: other
viewer: false
---

# Prepared images of the ChrestoMed training panel (private cache)

One tar file per source dataset, each holding the prepared images that the training manifest names
by SHA-256. This repository is a private build cache. It must not be made public or shared: the
source datasets keep their own terms, and several of them may be used but not passed on. Obtain each
dataset from its publisher and rebuild the images with the pipeline instead.

`public.tar`, when present, holds the label-free requests of the public development set and their
images, as a job that generates answers receives them.
"""


def owners(rows):
    """The source that holds each image: the first source key, in sorted order, of the requests that name it."""
    owner = {}
    for r in rows:
        if r["image"] not in owner or r["source"] < owner[r["image"]]:
            owner[r["image"]] = r["source"]
    return owner


def file_sha(path):
    return panel.sha(path)


def pack(cfg, rows, images, out):
    """Write `out/images/<source>.tar`, `out/index.json` and the card; the images are verified first."""
    panel.verify(rows, images)
    by_source = {}
    for name, source in owners(rows).items():
        by_source.setdefault(source, []).append(name)
    folder = Path(out) / "images"
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("*.tar"):
        if stale.stem not in by_source:
            stale.unlink()
    index = {"panel_sha256": cfg["panel"]["sha256"], "images": 0, "bytes": 0, "shards": {}}
    for source in tqdm(sorted(by_source), desc="packing sources", unit="source"):
        path = folder / f"{source}.tar"
        with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(by_source[source]):
                item = tarfile.TarInfo(name)
                item.size = (Path(images) / name).stat().st_size
                item.mode, item.mtime = 0o644, 0
                with open(Path(images) / name, "rb") as stream:
                    tar.addfile(item, stream)
        index["shards"][f"images/{source}.tar"] = {
            "images": len(by_source[source]), "bytes": path.stat().st_size, "sha256": file_sha(path)}
        index["images"] += len(by_source[source])
        index["bytes"] += path.stat().st_size
    (Path(out) / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    (Path(out) / "README.md").write_text(CARD)
    return index


def remote_matches(api, repo, commit, index, extra=None):
    info = api.dataset_info(repo, revision=commit, files_metadata=True)
    if not info.private:
        raise ValueError(f"{repo} is not private")
    remote = {s.rfilename: s for s in info.siblings}
    for name, record in {**index["shards"], **(extra or {})}.items():
        entry = remote.get(name)
        if entry is None or entry.size != record["bytes"] or (entry.lfs and entry.lfs.sha256 != record["sha256"]):
            raise ValueError(f"{name} is missing or differs on the remote")
    return {"repo": repo, "commit": info.sha, "private": info.private, "shards": len(index["shards"]),
            "images": index["images"], "bytes": index["bytes"], "public_requests": bool(extra)}


def push(cfg, rows, images, repo, out, send=False, public=None):
    """Dry run by default: pack and report. With `send`, create the private repository and upload.

    When `public` holds staged public requests they are packed next to the images; a public tar left
    in `out` by an earlier call is removed otherwise, so the upload matches what was asked for.
    """
    index = pack(cfg, rows, images, out)
    staged = None
    if public and (Path(public) / "requests.jsonl").exists():
        staged = pack_public(public, out)
    else:
        (Path(out) / PUBLIC).unlink(missing_ok=True)
    print(json.dumps({"repo": repo, "visibility": "private", "shards": len(index["shards"]),
                      "images": index["images"], "bytes": index["bytes"], "public_requests": staged}, indent=2))
    if not send:
        print("Dry run: nothing was contacted. Add --send to create the private repository and upload.")
        return None
    from huggingface_hub import HfApi

    from .release import token

    api = HfApi(token=token())
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise ValueError(f"{repo} exists and is not private; nothing was uploaded")
    done = api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="dataset",
                             commit_message="Prepared images of the frozen panel",
                             allow_patterns=["README.md", "index.json", "images/*.tar", PUBLIC])
    extra = {PUBLIC: {"bytes": staged["bytes"], "sha256": staged["sha256"]}} if staged else None
    result = remote_matches(api, repo, done.oid, index, extra)
    print(json.dumps(result, indent=2))
    return result


def unpack(cfg, rows, folder, images):
    """Extract the shards under `folder` into `images`; only files the manifest names are written."""
    index = json.loads((Path(folder) / "index.json").read_text())
    if index["panel_sha256"] != cfg["panel"]["sha256"]:
        raise ValueError("The cache was built for another panel")
    wanted = {r["image"] for r in rows}
    Path(images).mkdir(parents=True, exist_ok=True)
    written = 0
    for name, record in tqdm(sorted(index["shards"].items()), desc="unpacking sources", unit="source"):
        path = Path(folder) / name
        if file_sha(path) != record["sha256"]:
            raise ValueError(f"{name} differs from the index")
        with tarfile.open(path) as tar:
            for item in tar:
                if not item.isfile() or not MEMBER.fullmatch(item.name) or item.name not in wanted:
                    raise ValueError(f"Unexpected member {item.name!r} in {name}")
                data = tar.extractfile(item).read()
                if hashlib.sha256(data).hexdigest() != item.name.split(".")[0]:
                    raise ValueError(f"{item.name} in {name} does not have its named content")
                target = Path(images) / item.name
                if not target.exists():
                    target.write_bytes(data)
                    written += 1
    return {"written": written, "images": panel.verify(rows, images)}


def pull(cfg, rows, repo, images, cache, revision=None, public=None, public_only=False):
    """Download the cache and restore the images and, when the cache holds them, the public requests.

    `public_only` fetches and restores the public requests alone, for a job that trains nothing.
    """
    from huggingface_hub import snapshot_download

    from .release import token

    try:
        read = os.environ.get("HF_TOKEN") or token()
    except (OSError, ValueError):
        read = None  # the library then uses its own login, if there is one
    folder = snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=str(cache), token=read,
                               allow_patterns=[PUBLIC] if public_only else None)
    result = {} if public_only else unpack(cfg, rows, folder, images)
    if public and (Path(folder) / PUBLIC).exists():
        result["public_images"] = unpack_public(folder, public)["written"] - 1
    elif public_only:
        raise ValueError(f"{repo} holds no public requests: stage them and push again")
    return result


def pack_public(public, out):
    """Write `out/public.tar`: the label-free request file and its images, in fixed order."""
    public, out = Path(public), Path(out)
    names = ["requests.jsonl"] + sorted(f"images/{path.name}" for path in (public / "images").iterdir())
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out / PUBLIC, "w", format=tarfile.USTAR_FORMAT) as tar:
        for name in names:
            item = tarfile.TarInfo(name)
            item.size = (public / name).stat().st_size
            item.mode, item.mtime = 0o644, 0
            with open(public / name, "rb") as stream:
                tar.addfile(item, stream)
    return {"files": len(names), "bytes": (out / PUBLIC).stat().st_size, "sha256": file_sha(out / PUBLIC)}


def unpack_public(folder, public):
    """Extract `folder/public.tar` into `public`; an image is written only if its content has the hash in its name."""
    public = Path(public)
    (public / "images").mkdir(parents=True, exist_ok=True)
    written = 0
    with tarfile.open(Path(folder) / PUBLIC) as tar:
        for item in tar:
            image = item.name.removeprefix("images/")
            if not item.isfile() or not (item.name == "requests.jsonl" or (image != item.name and MEMBER.fullmatch(image))):
                raise ValueError(f"Unexpected member {item.name!r} in {PUBLIC}")
            data = tar.extractfile(item).read()
            if image != item.name and hashlib.sha256(data).hexdigest() != image.split(".")[0]:
                raise ValueError(f"{item.name} in {PUBLIC} does not have its named content")
            (public / item.name).write_bytes(data)
            written += 1
    return {"written": written}
