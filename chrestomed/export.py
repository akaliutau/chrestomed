"""Turn a fitted adapter into the released checkpoint and check that it answers as the scored model.

merge    merges the adapter into the pinned base, saves FP16 safetensors with the stock processor
         and tokenizer, and records hashes, tensor types and which tensors differ from the base.
package  copies the merged folder next to a greedy `generation_config.json`; nothing else changes.
single   reloads a folder the way a plain runner would: one request at a time, no autocast, the
         original image through the stock processor, greedy decoding, up to 4,096 new tokens. It
         records seconds per question and peak memory.
defaults generates with no decoding argument, to show that the packaged defaults are greedy.
compare  counts identical replies and identical committed answers of two reply folders.

    python -m chrestomed export merge   --adapter work/runs/seed1/adapter --folder work/runs/seed1/merged
    python -m chrestomed export package --folder work/runs/seed1/merged --out work/runs/seed1/release
    python -m chrestomed export single  --folder work/runs/seed1/release --public work/public --out work/runs/seed1/single
"""

import json
import os
import shutil
import time
from pathlib import Path

from . import prompts, scoring
from .fit import load_base
from .panel import sha
from .predict import chat

LEGACY = {".bin", ".pt", ".pth", ".ckpt", ".pkl"}
REWRITTEN = ("generation_config.json",)  # packaged with greedy defaults; every other file equals the merge


def merge(cfg, adapter, folder, report):
    """Merge, save and compare every saved tensor with the base. Writes `<report>/manifest.json`."""
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from tqdm import tqdm

    adapter, folder, report = Path(adapter), Path(folder), Path(report)
    proc, stock = load_base(cfg)
    before = {k: v.detach().cpu().clone() for k, v in tqdm(stock.state_dict().items(), desc="copying base tensors",
                                                           unit="tensor")}
    model = PeftModel.from_pretrained(stock, str(adapter), local_files_only=True).merge_and_unload().eval()
    count = sum(p.numel() for p in model.parameters())
    if count != cfg["parameters"] or any("lora_" in n for n, _ in model.named_parameters()):
        raise ValueError(f"Unexpected merged model with {count} parameters")
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True)
    proc.save_pretrained(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if any(p.suffix in LEGACY for p in files) or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Weight files are not safetensors only")
    types, changed, same, missing, saved = {}, [], 0, [], set()
    for path in files:
        if path.suffix != ".safetensors":
            continue
        with safe_open(path, framework="pt") as stream:
            for key in tqdm(list(stream.keys()), desc=f"comparing {path.name}", unit="tensor"):
                tensor = stream.get_tensor(key)
                saved.add(key)
                types[str(tensor.dtype)] = types.get(str(tensor.dtype), 0) + 1
                if key not in before:
                    missing.append(key)
                elif torch.equal(tensor, before[key]):
                    same += 1
                else:
                    changed.append(key)
    projections = cfg["fit"]["target_modules"]
    manifest = {
        "base": cfg["base_model"], "revision": cfg["base_revision"],
        "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
        "parameters": count, "tensor_types": types, "tensors_identical_to_base": same, "tensors_changed": len(changed),
        "changed_outside_language_projections": sorted(
            k for k in changed if not any(k.endswith(f"{m}.weight") for m in projections)),
        "changed_in_vision_tower": sorted(k for k in changed if "visual" in k or "vision" in k),
        "tensors_not_in_base": missing, "base_tensors_not_saved": sorted(set(before) - saved),
        "generation_config": model.generation_config.to_dict(),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
    }
    tied = {"lm_head.weight"}  # shares its storage with the input embedding and is saved once
    if (set(types) != {"torch.float16"} or manifest["changed_outside_language_projections"]
            or manifest["changed_in_vision_tower"] or missing or set(manifest["base_tensors_not_saved"]) - tied):
        raise ValueError("The merged checkpoint is not the base with updated language projections in FP16")
    report.mkdir(parents=True, exist_ok=True)
    (report / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    print({k: manifest[k] for k in ("parameters", "tensor_types", "tensors_identical_to_base", "tensors_changed")},
          sorted(manifest["files"]), flush=True)
    return manifest


def package(folder, out):
    """Hard-link the merged files into `out`; only the generation defaults are rewritten."""
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for path in sorted(folder.iterdir()):
        target = out / path.name
        target.unlink(missing_ok=True)
        if path.name == "generation_config.json":  # the stock file samples; the protocol is greedy
            stock = json.loads(path.read_text())
            greedy = {k: v for k, v in stock.items() if k not in ("temperature", "top_p", "top_k")}
            target.write_text(json.dumps(dict(greedy, do_sample=False), indent=2, sort_keys=True) + "\n")
        else:
            try:
                os.link(path, target)
            except OSError:  # another filesystem
                shutil.copyfile(path, target)
        sizes[path.name] = target.stat().st_size
    print(sizes, flush=True)
    return out


def checked_folder(folder, manifest, root_files=()):
    """The folder holds exactly the merged files, by size and SHA-256, and decodes greedily."""
    files = {p.name: p for p in Path(folder).iterdir()}
    if any(p.is_dir() for p in files.values()):
        raise ValueError("The release folder holds a directory")
    extra = sorted(set(files) - set(manifest["files"]) - set(root_files) - {"README.md", ".gitattributes"})
    absent = sorted(set(manifest["files"]) - set(files))
    if extra or absent:
        raise ValueError(f"Unexpected files {extra}; missing files {absent}")
    if any(p.suffix in LEGACY or p.suffix == ".py" for p in files.values()):
        raise ValueError("The folder holds a legacy weight file or code")
    for name, record in manifest["files"].items():
        if name in REWRITTEN:
            continue
        if files[name].stat().st_size != record["bytes"] or sha(files[name]) != record["sha256"]:
            raise ValueError(f"{name} differs from the merged file")
    generation = json.loads(files["generation_config.json"].read_text())
    if generation.get("do_sample") or any(k in generation for k in ("temperature", "top_p", "top_k")):
        raise ValueError("generation_config.json does not decode greedily")
    config = json.loads(files["config.json"].read_text())
    if "auto_map" in json.dumps(config) or config.get("dtype", config.get("torch_dtype")) != "float16":
        raise ValueError("config.json names custom code or another precision")
    return generation, json.loads(files["tokenizer_config.json"].read_text())


def plain(folder):
    """Processor and model as a stock runner loads them."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16, device_map="cuda").eval()
    return proc, model


def single(cfg, folder, requests, images, out, only=None):
    """One request at a time, as a plain transformers runner would issue them.

    `only` maps a pass name to the request ids still to answer, to finish a run that was cut short.
    """
    import torch
    import transformers
    from PIL import Image
    from tqdm import tqdm

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    limit = cfg["release"]["max_new_tokens"]
    proc, model = plain(folder)
    every = sorted(requests, key=lambda r: str(r["id"]))
    eos = model.generation_config.eos_token_id or proc.tokenizer.eos_token_id
    stop = torch.tensor(eos if isinstance(eos, list) else [eos])
    meta = {"parameters": sum(p.numel() for p in model.parameters()), "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "transformers": transformers.__version__, "max_new_tokens": limit,
            "autocast": False, "passes": {},
            # a runner may take the chat template from the tokenizer or from the processor
            "tokenizer_template_is_processor_template": proc.tokenizer.chat_template == proc.chat_template}

    def generate(inputs):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=meta["autocast"]):
            return model.generate(**inputs, do_sample=False, max_new_tokens=limit)

    for label in ("task", "context"):
        ctx, seconds = label == "context", []
        rows = [r for r in every if r["id"] in set(only[label])] if only else every
        if not rows:
            continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with (out / f"public-{label}.jsonl").open("w") as stream:
            for r in tqdm(rows, desc=f"single {label} replies", unit="question"):
                with Image.open(Path(images) / r["file"]) as im:
                    image = im.convert("RGB")
                turns = chat(r, ctx)
                text = proc.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                if "tokenizer_prompt_is_processor_prompt" not in meta:
                    try:
                        meta["tokenizer_prompt_is_processor_prompt"] = text == proc.tokenizer.apply_chat_template(
                            turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    except Exception as error:  # recorded, since a runner could take this path
                        meta["tokenizer_prompt_is_processor_prompt"] = f"error: {str(error)[:200]}"
                start = time.monotonic()
                inputs = proc(text=[text], images=[image], return_tensors="pt").to("cuda")
                try:
                    ids = generate(inputs)
                except RuntimeError as error:  # a plain call failed: record it and repeat under autocast
                    if meta["autocast"]:
                        raise
                    meta["autocast"], meta["plain_call_error"] = True, str(error)[:500]
                    ids = generate(inputs)
                torch.cuda.synchronize()
                seconds.append(time.monotonic() - start)
                tokens = ids[0, inputs["input_ids"].shape[1]:].cpu()
                ends = torch.isin(tokens, stop).nonzero().reshape(-1)
                stream.write(json.dumps({
                    "id": r["id"], "reply": proc.tokenizer.decode(tokens, skip_special_tokens=True),
                    "eos": bool(len(ends)), "tokens": int(ends[0]) + 1 if len(ends) else len(tokens),
                    "prompt_tokens": int(inputs["input_ids"].shape[1]), "seconds": seconds[-1]}, sort_keys=True) + "\n")
                stream.flush()
        ordered = sorted(seconds)
        meta["passes"][label] = {
            "n": len(rows), "seconds": sum(seconds), "mean_seconds": sum(seconds) / len(seconds),
            "p95_seconds": ordered[int(0.95 * len(ordered))], "max_seconds": ordered[-1],
            "sha256": sha(out / f"public-{label}.jsonl"), "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    (out / "public.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(meta, flush=True)
    return meta


def defaults(cfg, folder, requests, images, out, n=64):
    """Pass 1 replies with no decoding argument, for the first `n` public requests."""
    import torch
    from PIL import Image

    proc, model = plain(folder)
    rows = sorted(requests, key=lambda r: str(r["id"]))[:n]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "defaults.jsonl").open("w") as stream:
        for r in rows:
            with Image.open(Path(images) / r["file"]) as im:
                image = im.convert("RGB")
            text = proc.apply_chat_template(chat(r, False), tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
            inputs = proc(text=[text], images=[image], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=cfg["release"]["max_new_tokens"])  # decoding left to the file
            reply = proc.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            stream.write(json.dumps({"id": r["id"], "reply": reply}, sort_keys=True) + "\n")
    print("replies with file defaults:", len(rows), flush=True)


def read(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def compare(reference, other):
    """Reply-by-reply agreement of two reply folders."""
    result = {"reference": str(reference), "other": str(other)}
    for label in ("task", "context"):
        a = {r["id"]: r for r in read(Path(reference) / f"public-{label}.jsonl")}
        b = {r["id"]: r for r in read(Path(other) / f"public-{label}.jsonl")}
        if set(a) != set(b):
            raise ValueError("Different questions")
        key = "answer" if label == "task" else "predicted_metadata"
        value = lambda reply: (scoring.final_object(reply) or {}).get(key)
        result[label] = {
            "n": len(a), "identical_replies": sum(a[i]["reply"] == b[i]["reply"] for i in a),
            "identical_committed": sum(value(a[i]["reply"]) == value(b[i]["reply"]) for i in a),
            "unparsed_reference": sum(value(a[i]["reply"]) is None for i in a),
            "unparsed_other": sum(value(b[i]["reply"]) is None for i in a),
            "without_end_token_other": sum(not b[i]["eos"] for i in a),
        }
    print(json.dumps(result, indent=2))
    return result
