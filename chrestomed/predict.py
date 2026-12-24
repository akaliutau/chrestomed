"""Both passes of the public development set, generated greedily in batches.

One function serves three models, so their replies are comparable request for request:

    python -m chrestomed predict --adapter work/runs/seed1/adapter --public work/public --out work/runs/seed1/public
    python -m chrestomed predict --folder  work/runs/seed1/export  --public work/public --out work/runs/seed1/reload
    python -m chrestomed predict --base                            --public work/public --out work/runs/base/public

The requests carry no answer, option or metadata value. Each pass is an independent conversation:
Pass 1 asks the task question, Pass 2 asks for the image metadata.
"""

import json
import time
from pathlib import Path

from . import prompts
from .fit import load_base, model_cache
from .panel import sha


def load(cfg, adapter=None, folder=None):
    """The base with a merged adapter, an exported folder, or the untouched base, with its processor."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if folder:
        proc = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
            attn_implementation="sdpa", device_map="cuda", low_cpu_mem_usage=True)
    else:
        proc, model = load_base(cfg, model_cache())
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).merge_and_unload()
    model = model.eval()
    count = sum(p.numel() for p in model.parameters())
    if count != cfg["parameters"] or any("lora_" in n for n, _ in model.named_parameters()):
        raise ValueError(f"Unexpected model with {count} parameters")
    return proc, model


def chat(row, context):
    return prompts.conversation({"question": row["question"], "task": row["task"],
                                 "metadata": dict.fromkeys(row["fields"])}, context)


def run(cfg, requests, images, out, adapter=None, folder=None, label="model"):
    """Two independent greedy passes over all public requests."""
    import torch
    import transformers
    from PIL import Image
    from tqdm import tqdm

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)
    proc, model = load(cfg, adapter, folder)
    proc.tokenizer.padding_side = "left"
    size, limit = cfg["public"]["batch"], cfg["public"]["max_new_tokens"]
    eos = model.generation_config.eos_token_id or proc.tokenizer.eos_token_id
    stop = torch.tensor(eos if isinstance(eos, list) else [eos])
    meta = {"model": label, "parameters": sum(p.numel() for p in model.parameters()),
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "transformers": transformers.__version__, "max_new_tokens": limit, "passes": {}}

    def image(row):
        with Image.open(Path(images) / row["file"]) as im:
            if list(im.size) != row["wh"]:
                raise ValueError("Image dimensions changed")
            return im.convert("RGB")

    for name in ("task", "context"):
        path = out / f"public-{name}.jsonl"
        ctx = name == "context"
        ordered = sorted(requests, key=lambda r: (len(r["fields"]) if ctx else len(r["question"]), str(r["id"])))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with path.open("w") as stream:
            for i in tqdm(range(0, len(ordered), size), desc=f"public {name} replies", unit="batch"):
                subset = ordered[i:i + size]
                texts = [proc.apply_chat_template(chat(r, ctx), tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False) for r in subset]
                batch = proc(text=texts, images=[image(r) for r in subset], padding=True,
                             return_tensors="pt").to("cuda")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    ids = model.generate(**batch, do_sample=False, max_new_tokens=limit)
                tokens = ids[:, batch["input_ids"].shape[1]:].cpu()
                replies = proc.tokenizer.batch_decode(tokens, skip_special_tokens=True)
                for r, reply, row in zip(subset, replies, tokens, strict=True):
                    ends = torch.isin(row, stop).nonzero().reshape(-1)
                    stream.write(json.dumps({"id": r["id"], "reply": reply, "eos": bool(len(ends)),
                                             "tokens": int(ends[0]) + 1 if len(ends) else len(row)},
                                            sort_keys=True) + "\n")
                stream.flush()
                del batch, ids
        torch.cuda.synchronize()
        meta["passes"][name] = {"n": len(requests), "seconds": time.monotonic() - start, "sha256": sha(path),
                                "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    (out / "public.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(meta, flush=True)
    return meta
