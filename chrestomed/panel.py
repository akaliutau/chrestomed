"""The frozen training panel: its manifest, its images and the exposure rule that shaped it.

The manifest (`data/panel/records.jsonl.gz`) lists every training request in training order and the
held-control requests. A request names its prepared image by SHA-256, so the image folder can be
rebuilt from any copy of the prepared images and checked file by file. For most sources a prepared
image is a re-encoded or marked copy of the original (see `docs/DATA.md`), so an original download
matches by hash for a few sources only. No image is distributed here.

    python -m chrestomed panel verify  --images work/images
    python -m chrestomed panel collect --from <folder with prepared images> --images work/images
"""

import gzip
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from tqdm import tqdm

EXPOSURE = re.compile(r"#x\d+$")  # a repeated exposure of the request with the same id before the tag


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def records(path, expected):
    """The manifest rows, after checking the hash of the uncompressed text."""
    text = gzip.decompress(Path(path).read_bytes())
    if hashlib.sha256(text).hexdigest() != expected:
        raise ValueError("The panel manifest is not the frozen one")
    return [json.loads(line) for line in text.decode().splitlines()]


def split(rows, cfg):
    fit = [r for r in rows if r["role"] == "fit"]
    held = [r for r in rows if r["role"] == "held"]
    if len(fit) != cfg["panel"]["fit_requests"] or len(held) != cfg["panel"]["held_requests"]:
        raise ValueError("Unexpected number of requests")
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Repeated request id")
    if any(r["image"].split(".")[0] != r["digest"] for r in rows):
        raise ValueError("An image is not named by its SHA-256")
    seen = {r["digest"] for r in fit} | {r["original_digest"] for r in fit if r.get("original_digest")}
    groups = {(r["source"], r["group"]) for r in fit}
    if any(r["digest"] in seen or (r["source"], r["group"]) in groups for r in held):
        raise ValueError("A held control shares an image or a source group with the fit")
    return fit, held


def cases(rows, images):
    """Fit and held requests as the trainer reads them. `images` is the folder of image files."""
    train, held = [], []
    for r in rows:
        meta = {k: (v if isinstance(v, list) else [v]) for k, v in r["metadata"].items() if v}
        sub, body = meta.get("submodality", ["image"])[0], meta.get("body part", [None])[0]
        case = dict(
            id=r["uid"], source=r["source"], group=r["group"], stratum=r["family"], family=r["family"],
            task=r["task"], question=r["question"], answer=r["answer"], aliases=r.get("synonyms") or [],
            metadata=meta, image=str(Path(images) / r["image"]), wh=r["wh"], label=r.get("label"),
            rationale=f"The image is a {sub} of {body}." if body else f"The image is a {sub}.")
        if r["role"] == "held":
            held.append(case)
        else:
            if "fit_rationale" in r:  # box requests: the label and its box in the model's own grid, in the target only
                case["rationale"] = r["fit_rationale"]
            train.append(case)
    return train, held


def pass_order(rng, size):
    """One shuffled pass over the fit requests."""
    return rng.sample(range(size), size)


def exposure(rows, private_counts):
    """Exposures per request by modality: twice the private share over the pool share, between one and four.

    The pool share is counted over distinct requests, the private share over the modality counts the
    organizers publish for the private set. The manifest already holds the repeated rows; this
    function restates the rule so that the stored factors can be checked.
    """
    first = lambda v: v[0] if isinstance(v, list) else v
    pool = Counter()
    for uid, modality in {EXPOSURE.sub("", r["uid"]): first(r["metadata"]["modality"])
                          for r in rows if r["role"] == "fit"}.items():
        pool[modality] += 1
    total, target = sum(pool.values()), sum(private_counts.values())
    return {m: min(4.0, max(1.0, 2 * (private_counts[m] / target) / (pool[m] / total))) for m in sorted(pool)}


def verify(rows, images, hashes=True):
    """Every image of the manifest is present under its SHA-256 name with matching content."""
    names = sorted({r["image"] for r in rows})
    missing = []
    for name in tqdm(names, desc="verifying panel images", unit="image"):
        path = Path(images) / name
        if not path.is_file():
            missing.append(name)
        elif hashes and sha(path) != name.split(".")[0]:
            raise ValueError(f"Changed image {name}")
    if missing:
        raise ValueError(f"{len(missing)} of {len(names)} images are missing, for example {missing[:3]}")
    return len(names)


def collect(rows, source, images):
    """Link into `images` every file under `source` whose SHA-256 the manifest names.

    Works on any folder that holds the wanted bytes, whatever its layout or file names.
    """
    wanted = {r["digest"]: r["image"] for r in rows}
    Path(images).mkdir(parents=True, exist_ok=True)
    have = {p.name for p in Path(images).iterdir()}
    found = 0
    files = [p for p in Path(source).rglob("*") if p.is_file()]
    for path in tqdm(files, desc="hashing source files", unit="file"):
        name = wanted.get(sha(path))
        if name and name not in have:
            try:
                os.link(path, Path(images) / name)
            except OSError:  # another filesystem
                shutil.copyfile(path, Path(images) / name)
            have.add(name)
            found += 1
    rest = sorted(set(wanted.values()) - have)
    by_source = Counter(r["source"] for r in rows if r["image"] in set(rest))
    return {"linked": found, "present": len(set(wanted.values())) - len(rest), "missing": len(rest),
            "missing_requests_by_source": dict(sorted(by_source.items()))}
