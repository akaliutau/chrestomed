"""Default-runner check: the release folder under vLLM answers as it did under transformers.

Runs in its own environment (`requirements-vllm.txt`). The packaged folder is loaded through vLLM's
offline chat interface with the settings `mmbu_eval.yaml` names: FP16, 16,384 tokens of context, one
image per prompt, no custom code, the tokenizer's chat template. Both public passes are generated
at temperature 0 with up to 4,096 new tokens. The image travels as the original file bytes, as a
client of the server would send it.

    python -m chrestomed serve --folder work/runs/seed1/release --public work/public --out work/runs/seed1/vllm

The checkpoint can also be taken from the Hub at one commit, which is how a submitted repository is
checked: `--repo <owner/name> --revision <40-character commit>`, or `--base` for the untouched base
model at its pinned revision. The first call downloads the files; with `HF_HUB_OFFLINE=1` the same
command loads them from the cache with no network access. The record names the commit and the
SHA-256 of every file that was served.
"""

import base64
import json
import re
import time
from pathlib import Path

from .panel import sha
from .predict import chat

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
CHUNK = 256


def hub_folder(repo, revision):
    """The files of a model repository at one full commit: downloaded once, then read from the cache."""
    from huggingface_hub import snapshot_download

    from .fit import model_cache

    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Name the full 40-character commit of the repository")
    return Path(snapshot_download(repo, revision=revision, cache_dir=model_cache()))


def turns(row, context, images):
    """The scored conversation, with the image as a data URL of the unchanged file."""
    path = Path(images) / row["file"]
    url = f"data:{MIME[path.suffix.lower()]};base64,{base64.b64encode(path.read_bytes()).decode()}"
    out = chat(row, context)
    for turn in out:
        turn["content"] = [{"type": "image_url", "image_url": {"url": url}} if part["type"] == "image" else part
                           for part in turn["content"]]
    return out


def run(cfg, folder, requests, images, out, limit=None, source=None):
    import torch
    import transformers
    import vllm
    from tqdm import tqdm
    from vllm import LLM, SamplingParams

    release = cfg["release"]
    rows = sorted(requests, key=lambda r: str(r["id"]))[:limit]
    settings = {"dtype": release["dtype"], "max_model_len": release["max_model_len"], "trust_remote_code": False,
                "limit_mm_per_prompt": {"image": 1}, "tensor_parallel_size": 1}
    llm = LLM(model=str(folder), seed=0, gpu_memory_utilization=0.9, **settings)
    greedy = SamplingParams(temperature=0.0, max_tokens=release["max_new_tokens"], seed=0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "settings": settings, "chat_template": "tokenizer",
            "enable_thinking": False, "max_new_tokens": release["max_new_tokens"], "passes": {},
            "source": source or {"folder": str(folder)},
            "files": {p.name: sha(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}}
    for label in ("task", "context"):
        start, n = time.monotonic(), 0
        with (out / f"public-{label}.jsonl").open("w") as stream:
            for at in tqdm(range(0, len(rows), CHUNK), desc=f"vllm {label} replies", unit="chunk"):
                part = rows[at:at + CHUNK]
                results = llm.chat([turns(r, label == "context", images) for r in part], greedy, use_tqdm=False,
                                   add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False})
                for r, result in zip(part, results, strict=True):
                    reply = result.outputs[0]
                    stream.write(json.dumps({
                        "id": r["id"], "reply": reply.text, "finish": reply.finish_reason,
                        "eos": reply.finish_reason == "stop", "tokens": len(reply.token_ids),
                        "prompt_tokens": len(result.prompt_token_ids or [])}, sort_keys=True) + "\n")
                stream.flush()
                n += len(part)
        seconds = time.monotonic() - start
        meta["passes"][label] = {"n": n, "seconds": seconds, "mean_seconds": seconds / n,
                                 "sha256": sha(out / f"public-{label}.jsonl")}
    (out / "public.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(meta, flush=True)
    return meta
