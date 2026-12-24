"""The public MMBU development set, used for evaluation only.

The pinned release is downloaded from the Hugging Face Hub. Two views are built from it:

requests  what a GPU job receives: question, task, requested field names, image size and image
          file. No answer, option or metadata value travels with a request.
cases     what scoring on the local machine needs: the request plus its reference answer, the
          equivalent label names of that answer and the reference metadata values.

No public question, answer, metadata value or image is used to fit the model.

    python -m chrestomed public --out work/public
"""

import ast
import json
import re
import shutil
from pathlib import Path

from PIL import Image

from . import prompts
from .panel import sha

FIELDS = {
    "modality": "metadata_modality",
    "submodality": "metadata_submodality",
    "specimen": "metadata_specimen",
    "body part": "metadata_body_part",
    "stain": "metadata_stain",
    "medical domain": "metadata_medical_domain",
}
REQUEST_KEYS = {"id", "task", "question", "fields", "wh", "file"}


def fetch(cfg, cache, name):
    from huggingface_hub import hf_hub_download

    public = cfg["public"]
    return hf_hub_download(public["repo"], name, revision=public["revision"], repo_type="dataset", cache_dir=cache)


def rows(cfg, cache):
    """Metadata rows of the pinned public release."""
    with open(fetch(cfg, cache, "metadata.jsonl")) as stream:
        out = [json.loads(line) for line in stream]
    if len(out) != cfg["public"]["questions"] or len({r["unique_id"] for r in out}) != len(out):
        raise ValueError("Unexpected public release")
    return out


def key(text):
    return re.sub(r"[\W_]+", " ", str(text).casefold()).strip()


def alias_groups(path):
    return json.loads(Path(path).read_text())


def aliases(answer, groups):
    """Label names of the training sources that mean the same as a reference answer."""
    if not isinstance(answer, str):
        return []
    wanted = key(answer)
    return sorted({name for group in groups if wanted in map(key, group) for name in group if key(name) != wanted})


def cases(raw, cfg, cache, alias_file):
    """Scored requests for the public rows, with references. Local machine only."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars, enable_progress_bars

    public, groups = cfg["public"], alias_groups(alias_file)
    disable_progress_bars()  # one parallel fetch of the images without a bar per file
    try:
        snapshot_download(public["repo"], revision=public["revision"], repo_type="dataset", cache_dir=cache,
                          allow_patterns=[r["file_name"] for r in raw])
    finally:
        enable_progress_bars()
    out = []
    for r in raw:
        fam = prompts.family(r["task"])
        meta = {}
        for field, column in FIELDS.items():
            value = str(r.get(column) or "").strip()
            if field == "medical domain" and value.startswith("["):
                value = "|".join(ast.literal_eval(value))
            refs = [v.strip() for part in value.split("|") for v in part.split(",") if v.strip()]
            if refs:
                meta[field] = refs
        answer = r["answer"]
        if fam == "detection" and isinstance(answer, str):
            answer = ast.literal_eval(answer)
        path = fetch(cfg, cache, r["file_name"])
        out.append({"id": r["unique_id"], "source": "mmbu-public", "group": r["unique_id"], "stratum": fam,
                    "family": fam, "task": r["task"], "question": r["question"], "answer": answer,
                    "aliases": aliases(r["answer"], groups), "metadata": meta, "image": path,
                    "wh": list(Image.open(path).size), "rationale": ""})
    return out


def requests(scored):
    """Label-free requests: only field names of the metadata are kept, never their values."""
    out = []
    for c in scored:
        path = Path(c["image"])
        out.append({"id": c["id"], "task": c["task"], "question": c["question"], "fields": sorted(c["metadata"]),
                    "wh": c["wh"], "file": sha(path) + path.suffix.lower()})
    return out


def stage(cfg, cache, alias_file, out):
    """Write the label-free requests and their images under `out`, for a GPU job."""
    raw = rows(cfg, cache)
    scored = cases(raw, cfg, cache, alias_file)
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    listed = requests(scored)
    for c, r in zip(scored, listed, strict=True):
        target = out / "images" / r["file"]
        if not target.exists():
            shutil.copyfile(c["image"], target)
    listed.sort(key=lambda r: str(r["id"]))
    (out / "requests.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in listed))
    return {"n": len(listed), "sha256": sha(out / "requests.jsonl"), "images": len({r["file"] for r in listed})}


def load(folder, cfg):
    """The staged label-free requests, checked for completeness and for the absence of labels."""
    with open(Path(folder) / "requests.jsonl") as stream:
        listed = [json.loads(line) for line in stream]
    if len({r["id"] for r in listed}) != cfg["public"]["questions"] or any(set(r) != REQUEST_KEYS for r in listed):
        raise ValueError("Labeled or incomplete public requests")
    return listed
