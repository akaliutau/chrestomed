"""Complete a packaged checkpoint folder into a release and, on request, upload it.

roots   checks the folder against its merge manifest and writes the two files the organizers read:
        `mmbu_eval.yaml` (the fourteen evaluation settings) and `MMBU_EVAL.md` (architecture, runners
        and versions tested, timing, memory, three exact dev-set examples). Every number comes from a
        measured record of this checkpoint.
card    writes the model card `README.md` from the same records and the source table.
upload  creates a model repository, private unless `--public` is given, uploads the folder as one
        commit and compares the remote files with the local ones. Nothing is contacted without it.
publish makes an uploaded private repository public without a new commit, so that the commit that
        was evaluated is the commit that is submitted, and reads it back without a token.

    python -m chrestomed release roots  work/runs/seed1/release --run work/runs/seed1 --team <name> --track 3
    python -m chrestomed release card   work/runs/seed1/release --run work/runs/seed1 --model-name <name> --repo <owner/name>
    python -m chrestomed release upload work/runs/seed1/release --repo <owner/name> [--send] [--public]
    python -m chrestomed release publish work/runs/seed1/release --repo <owner/name> --verify <commit> [--send]
"""

import json
import os
import re
import statistics
from pathlib import Path

from . import prompts, scoring
from .config import ROOT
from .export import LEGACY, checked_folder, read
from .panel import sha

YAML_KEYS = ("team_name", "track", "dtype", "runner", "transformers_version", "max_model_len", "trust_remote_code",
             "model_impl", "chat_template", "enable_thinking", "max_new_tokens", "mm_processor_kwargs",
             "limit_mm_per_prompt", "tensor_parallel_size")
ROOT_FILES = ("mmbu_eval.yaml", "MMBU_EVAL.md")
LICENSE_NAME = "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)"
FAMILIES = {"classification": "whole-image classification", "cls_from_det": "classification of a region marked by a box",
            "cls_from_seg": "classification of a region marked by an outline", "detection": "detection with a pixel box",
            "metadata": "image metadata (second pass)"}
CLASSES = {"permissive": "permissive", "attribution": "attribution", "share-alike": "share-alike",
           "non-commercial": "non-commercial", "research-only/custom-terms": "research use or custom terms"}
TOKEN_NAME = "HF_RW_TOKEN"


def roots(cfg, folder, manifest, single, reference, team, track, raw, cases, requests, runner="vllm", served=None):
    """Check a packaged folder and write `mmbu_eval.yaml` and `MMBU_EVAL.md`.

    `single` holds the one-request-at-a-time replies of this checkpoint, `reference` its batched
    replies, `served` its vLLM replies (required when the release names that runner).
    """
    folder, single = Path(folder), Path(single)
    limit = cfg["release"]["max_new_tokens"]
    generation, tokenizer = checked_folder(folder, manifest, ROOT_FILES)
    meta = json.loads((single / "public.json").read_text())
    if (meta["parameters"] != manifest["parameters"] or meta["autocast"] or "plain_call_error" in meta
            or meta["tokenizer_template_is_processor_template"] is not True
            or meta["tokenizer_prompt_is_processor_prompt"] is not True):
        raise ValueError("The single-request record does not describe a plain stock call of this checkpoint")
    replies = {label: {r["id"]: r for r in read(single / f"public-{label}.jsonl")} for label in ("task", "context")}
    scored = {label: {r["id"]: r["reply"] for r in read(Path(reference) / f"public-{label}.jsonl")}
              for label in ("task", "context")}
    if runner == "vllm" and not served:
        raise ValueError("A release that names vLLM needs the vLLM replies of this checkpoint")
    fast, others, agree = None, [scored], {}
    if served:
        fast = json.loads((Path(served) / "public.json").read_text())
        engine = {label: {r["id"]: r for r in read(Path(served) / f"public-{label}.jsonl")}
                  for label in ("task", "context")}
        if any(set(engine[k]) != set(replies[k]) for k in engine):
            raise ValueError("The vLLM replies cover other questions")
        if any(engine[k][i]["prompt_tokens"] != replies[k][i]["prompt_tokens"] for k in engine for i in engine[k]):
            raise ValueError("vLLM and transformers built prompts of different lengths")
        if not all(r["eos"] for k in engine for r in engine[k].values()):
            raise ValueError("A vLLM reply did not end before the cap")
        agree = {k: sum(engine[k][i]["reply"] == replies[k][i]["reply"] for i in engine[k]) / len(engine[k])
                 for k in engine}
        others.append({k: {i: r["reply"] for i, r in engine[k].items()} for k in engine})
    if set(replies["task"]) != set(replies["context"]) or len(replies["task"]) != len(raw):
        raise ValueError("The single-request replies do not cover both passes of every public question")
    for label, key in (("task", "answer"), ("context", "predicted_metadata")):
        rows = replies[label].values()
        if not all(r["eos"] and r["tokens"] < limit for r in rows):
            raise ValueError(f"A {label} reply did not end before the cap")
        if any(key not in (scoring.final_object(r["reply"]) or {}) for r in rows):
            raise ValueError(f"A {label} reply has no committed {key}")

    timing = {}
    for label, rows in replies.items():
        seconds = sorted(r["seconds"] for r in rows.values())
        timing[label] = {"mean": statistics.mean(seconds), "p95": seconds[int(0.95 * len(seconds))], "max": seconds[-1],
                         "tokens": statistics.mean(r["tokens"] for r in rows.values()),
                         "prompt": max(r["prompt_tokens"] for r in rows.values())}
    peak = max(v["peak_gib"] for v in meta["passes"].values())

    # Three examples: the first public question, in identifier order, of three task families whose
    # single-request replies equal the replies of every other runner in both passes and earn local credit.
    examples = []
    for family in ("classification", "detection", "counting"):
        for r, c in sorted(zip(raw, cases, strict=True), key=lambda pair: str(pair[0]["unique_id"])):
            uid = r["unique_id"]
            if (prompts.family(r["task"]) == family
                    and all(replies[k][uid]["reply"] == other[k][uid] for other in others for k in ("task", "context"))
                    and scoring.score(c, replies["task"][uid]["reply"], "")["T"]):
                examples.append((r, replies["task"][uid]["reply"], replies["context"][uid]["reply"]))
                break
    if len(examples) != 3:
        raise ValueError("Fewer than three stable examples")

    settings = {
        "team_name": team, "track": int(track), "dtype": cfg["release"]["dtype"], "runner": runner,
        "transformers_version": meta["transformers"] if runner == "transformers" else None,
        "max_model_len": cfg["release"]["max_model_len"], "trust_remote_code": False,
        "model_impl": "auto", "chat_template": "tokenizer", "enable_thinking": False,
        "max_new_tokens": limit, "mm_processor_kwargs": {}, "limit_mm_per_prompt": {"image": 1},
        "tensor_parallel_size": 1,
    }
    assert tuple(settings) == YAML_KEYS
    lines = []
    for key, value in settings.items():
        if value is None:
            value = "null"
        elif key == "transformers_version":
            value = f'"{value}"'
        elif isinstance(value, bool):
            value = str(value).lower()
        elif isinstance(value, dict):
            value = "{" + ", ".join(f"{k}: {v}" for k, v in value.items()) + "}"
        lines.append(f"{key}: {value}")
    (folder / "mmbu_eval.yaml").write_text("\n".join(lines) + "\n")
    import yaml

    if yaml.safe_load((folder / "mmbu_eval.yaml").read_text()) != settings:  # must parse back to the accepted keys
        raise ValueError("mmbu_eval.yaml does not parse back to the intended settings")

    weights = manifest["files"]["model.safetensors"]
    names = cfg["fit"]["target_modules"]
    projections = ", ".join(names[:-1]) + " and " + names[-1]
    layers, rest = divmod(manifest["tensors_changed"], len(names))  # one weight per projection and layer
    if rest:
        raise ValueError("The changed tensors are not whole layers of projections")
    padding = (f"the tokenizer file here sets `padding_side: {tokenizer['padding_side']}`" if tokenizer.get("padding_side")
               else "the tokenizer file here does not set a padding side")
    tested = (f"- `mmbu_eval.yaml` names `runner: {runner}`. Both runners below were run on both passes of the "
              f"{len(raw):,} public dev questions.")
    speed, stable = "", "Each was produced identically by a batched FP16 run of the same weights."
    if fast:
        tested += (
            f"\n- vLLM {fast['vllm']} with transformers {fast['transformers']} and torch {fast['torch']}, on one {fast['gpu']}: "
            f"`LLM(model=..., dtype=\"float16\", max_model_len={settings['max_model_len']}, "
            f"limit_mm_per_prompt={{\"image\": 1}}, trust_remote_code=False)` and "
            f"`llm.chat(messages, SamplingParams(temperature=0, max_tokens={limit}))`, "
            f"the image sent as the unchanged file, the chat template taken from the tokenizer, no network access. "
            f"The prompt had the same number of tokens as under transformers for every question, and "
            f"{100 * agree['task']:.1f}% of Pass 1 replies and {100 * agree['context']:.1f}% of Pass 2 replies were "
            f"identical to the transformers replies, character for character.")
        rate = sum(v["mean_seconds"] for v in fast["passes"].values())
        speed = (f" Under vLLM {fast['vllm']} on the same GPU, with requests batched by the engine, both passes take "
                 f"{rate:.2f} seconds per question.")
        stable = ("Each was produced identically by vLLM, by transformers one request at a time and by a batched "
                  "FP16 transformers run of the same weights.")
    thinking = "enable_thinking" in (folder / "chat_template.jinja").read_text()
    both = timing["task"]["mean"] + timing["context"]["mean"]
    fence = "```"
    shown, requested = [], {r["id"]: r["fields"] for r in requests}
    for i, (r, task_reply, context_reply) in enumerate(examples, 1):
        fields = ", ".join(requested[r["unique_id"]])
        shown.append(
            f"### Example {i} · `{r['unique_id']}` · {r['task']}\n\n"
            f"Image `{r['file_name']}`. Question:\n\n{fence}text\n{r['question']}\n{fence}\n\n"
            f"Pass 1 reply:\n\n{fence}text\n{task_reply}\n{fence}\n\n"
            f"Pass 2 reply (requested fields: {fields}):\n\n{fence}text\n{context_reply}\n{fence}\n")
    text = f"""# MMBU evaluation notes

Track {int(track)} · team `{team}` · one frozen checkpoint, stock model code, stock processor and stock chat template.

## Architecture and relation to the base model

- Base model: `{manifest['base']}` at revision `{manifest['revision']}`. The architecture, the processor, the tokenizer and the chat template are those of the base, unchanged.
- This checkpoint is the base with one low-rank update (rank {cfg['fit']['rank']}) merged into the {projections} weights of its {layers} language-model layers. Of its {sum(manifest['tensor_types'].values())} stored tensors, {manifest['tensors_changed']} differ from the base and {manifest['tensors_identical_to_base']} are bit-identical to it, including every tensor of the vision tower. No module was added, and the repository holds no Python file.
- Parameters: {manifest['parameters']:,} in total, all active. No mixture of experts.
- Weights: one `model.safetensors` in FP16, {weights['bytes']:,} bytes, sha256 `{weights['sha256']}`.

## Runner and versions tested

{tested}
- transformers {meta['transformers']}, torch {meta['torch']}, on one {meta['gpu']}. Loaded with `AutoProcessor.from_pretrained` and `AutoModelForImageTextToText.from_pretrained(..., torch_dtype=torch.float16)`, with `trust_remote_code=False` and no network access.
- Each request was issued alone: `processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`, then `processor(text=[prompt], images=[image], return_tensors="pt")`, then `model.generate(**inputs, do_sample=False, max_new_tokens={limit})`. No autocast and no other argument.
- Under both runners Pass 1 used a system turn with the organizer system prompt and a user turn holding the image followed by the question and its output-format text. Pass 2 used one user turn holding the image followed by the metadata prompt.

## Chat template and processor

- The chat template is the base model's, read from the tokenizer (`chat_template.jinja`). It adds nothing to the prompt; the original image size is not added.
- {"The template reads `enable_thinking`; all measurements used `enable_thinking: false`." if thinking else "The template has no thinking toggle, so `enable_thinking` has no effect; the model writes no `<think>` block."}
- The image goes to the stock image processor at its original size, with the stock size limits (`mm_processor_kwargs: {{}}`).

## Known issues and workarounds

- The base model's `generation_config.json` enables sampling (temperature 0.7, top-p 0.8, top-k 20). This repository ships a greedy file (`do_sample: false`, no temperature, top-p or top-k), so a call without decoding arguments is greedy as well.
- For batched generation with transformers, pad on the left (`processor.tokenizer.padding_side = "left"`); {padding}. Single requests and vLLM need nothing.
- vLLM 0.35.0 compiles kernels when the engine starts and needs a C compiler on the host. Without one the engine stops with `Failed to find C compiler` before any request; this is not a fault of the checkpoint.
- transformers 4.57.6 prints a warning about a Mistral tokenizer pattern when any tokenizer is loaded from a local folder. Tokenization is unchanged; ignore it and do not set `fix_mistral_regex`.
- Every measurement here uses images whose longer side is at most 512 pixels, the size of every public dev image, and the training images were of similar size. Box answers are written in the pixel grid of the image as passed; larger inputs were not measured.
- Replies are short: a one-sentence rationale followed by one JSON object in Pass 1 (mean {timing['task']['tokens']:.0f} generated tokens), and one JSON object in Pass 2 (mean {timing['context']['tokens']:.0f}). On the {len(raw):,} public dev questions every reply ended with the end token and none approached the {limit:,}-token limit. The longest prompt had {max(v['prompt'] for v in timing.values())} tokens, image included.

## Expected GPU memory and seconds per question

Measured on one {meta['gpu']} in FP16, one request at a time, over both passes of the {len(raw):,} public dev questions.

| | Pass 1 (task) | Pass 2 (metadata) |
|---|---|---|
| Mean seconds per request | {timing['task']['mean']:.2f} | {timing['context']['mean']:.2f} |
| 95th percentile | {timing['task']['p95']:.2f} | {timing['context']['p95']:.2f} |
| Maximum | {timing['task']['max']:.2f} | {timing['context']['max']:.2f} |

Both passes together take {both:.1f} seconds per question on this GPU. Peak allocated GPU memory was {peak:.1f} GiB.{speed}

## Three dev-set examples

Exact replies of this checkpoint under the settings above. {stable}

{chr(10).join(shown)}"""
    (folder / "MMBU_EVAL.md").write_text(text)
    result = {"folder": str(folder), "settings": settings, "seconds_per_question": round(both, 2),
              "peak_gib": round(peak, 2), "examples": [r["unique_id"] for r, _, _ in examples],
              "files": sorted(p.name for p in folder.iterdir())}
    print(json.dumps(result, indent=2))
    return result


# Local Track 3 on the public dev set of every training run of the frozen configuration, by seed. The card
# states them because the released checkpoints were chosen among these runs.
RUNS = {1: 0.40829, 2: 0.39761, 3: 0.39819, 4: 0.41336}


def card(cfg, folder, manifest, name, repo, ours, stock, code=None):
    """Write the model card. `ours` and `stock` are the local score summaries of the checkpoint and the base."""
    import yaml

    folder = Path(folder)
    track = int(yaml.safe_load((folder / "mmbu_eval.yaml").read_text())["track"])
    receipt = json.loads((ROOT / cfg["panel"]["receipt"]).read_text())
    sources = json.loads((ROOT / "data/sources.json").read_text())
    if sum(int(r["fit_requests"]) for r in sources) != receipt["fit_requests"] or len(sources) != receipt["fit_sources"]:
        raise ValueError("The source table and the panel disagree")
    fit, families, exposure = cfg["fit"], receipt["fit_families"], receipt["exposure_factor"]
    value = ours["S"] * (ours["task"] - stock["task"])
    by_class = {}
    for r in sources:
        by_class[r["license_class"]] = by_class.get(r["license_class"], 0) + 1
    pct = lambda x: f"{100 * x:.1f}%"
    rows = "\n".join(
        f"| {r['name'].replace('|', '/')} | {r['modality']} | {r['terms']} | {int(r['fit_requests']):,} |"
        for r in sorted(sources, key=lambda r: (r["modality"], r["name"].lower())))
    low, high = min(exposure.values()), max(exposure.values())
    runs = ", ".join(f"{v:.4f}" for v in sorted(RUNS.values()))
    mean = sum(RUNS.values()) / len(RUNS)
    fence = "```"
    link = f"; the [code repository]({code}) gives instructions for obtaining each one from its publisher" if code else ""
    text = f"""---
license: {cfg['release']['license']}
base_model: {manifest['base']}
base_model_relation: finetune
pipeline_tag: image-text-to-text
library_name: transformers
language:
- en
tags:
- medical
- biomedical
- vision-language
- mmbu
---

# {name}

{name} is `{manifest['base']}` fine-tuned for the MMBU biomedical image understanding benchmark, Track {track}. The model, the processor, the tokenizer and the chat template are those of the base: one rank-{fit['rank']} low-rank update is merged into the language layers, the vision tower is bit-identical to the base, and the repository holds no code. Everything the model gained comes from its training data.

The name comes from *chrestomathy*, a selection of passages compiled to teach a language: the training set is a selection of labelled images from {receipt['fit_sources']} public datasets, recast into the question forms of the benchmark.

**Research use only. This model is not a medical device and must not be used for diagnosis or any clinical decision.**

## Model

| | |
|---|---|
| Base model | [`{manifest['base']}`](https://huggingface.co/{manifest['base']}) at revision `{manifest['revision']}` |
| Parameters | {manifest['parameters']:,}, all active |
| Weights | one `model.safetensors`, FP16, sha256 `{manifest['files']['model.safetensors']['sha256']}` |
| Changed tensors | {manifest['tensors_changed']} of {manifest['tensors_changed'] + manifest['tensors_identical_to_base']}, all in the language layers |
| Custom code | none (`trust_remote_code` is not needed) |
| Decoding | greedy; `generation_config.json` sets `do_sample: false` |

## Method

- **Data only.** Architecture, loss, processor, prompts at inference and decoding are stock. A rank-{fit['rank']} adapter on the attention and MLP projections of the language layers is trained with the vision tower frozen, then merged.
- **Exam-shaped supervision from native labels.** Each source dataset's own label (class, box or mask) is turned into a request in one of the benchmark's question forms, in our own wording: {', '.join(f'{FAMILIES[k]} ({v:,})' for k, v in sorted(families.items(), key=lambda kv: -kv[1]))}. Requests are rendered through the organizers' prompts, and the target is one line naming the image followed by the JSON answer.
- **Both passes.** Every image also yields a metadata request (modality, submodality, body part, medical domain, specimen, stain) in the vocabulary published for the benchmark.
- **Exposure matched to the target mix.** Each request is repeated between {low:g} and {high:g} times on average by modality, so that the share of training slots per modality follows the modality counts the organizers publish for the private set. Only these aggregate counts are used.
- **Training.** {receipt['fit_requests']:,} requests on {receipt['fit_images']:,} images, {fit['updates']:,} updates of {fit['batch']} requests, AdamW at {fit['learning_rate']:g} with cosine decay, one seed per released checkpoint.

## Evaluation

Scores on the {ours['n']:,} questions of the public MMBU dev set, both passes, scored locally with exact, alias and IoU matching. This local matcher is stricter than the official judged scoring, so the numbers are not official results.

| | Stock base | {name} |
|---|---:|---:|
| Task accuracy (Pass 1) | {pct(stock['task'])} ({stock['hits']:,}) | {pct(ours['task'])} ({ours['hits']:,}) |
| Metadata accuracy (Pass 2) | {pct(stock['metadata'])} | {pct(ours['metadata'])} |
| `0.8 T + 0.2 C` | {stock['S']:.4f} | {ours['S']:.4f} |
| Track 3 score with the size factor | {stock['local_track3']:.4f} | {ours['local_track3']:.4f} |
| Track 2 score `(0.8 T + 0.2 C) × (T − T_base)` | 0 | {value:.4f} |

## Use of the public MMBU set

The public dev set was used for evaluation, for choosing between training recipes (which sources, how many repeats) and for choosing the released checkpoints. Four runs of the final recipe were trained; they differ only in the seed and score {runs} on the Track 3 line of the table above (mean {mean:.4f}). The two released checkpoints are the two best runs that passed per-family checks, under a rule written down before the last two runs were scored. The table above is therefore the score of a selected run, and an unselected run is expected near the mean. No public question, answer, metadata record or image is in the training set; copies of public dev images found in source datasets were removed before training. The published aggregate modality counts of the private set were used to weight exposure, as the organizers allow.

## How to use

{fence}python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "{repo}"
processor = AutoProcessor.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=torch.float16, device_map="cuda").eval()

messages = [{{"role": "user", "content": [{{"type": "image"}}, {{"type": "text", "text": "What does this image show?"}}]}}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[Image.open("image.png").convert("RGB")], return_tensors="pt").to("cuda")
with torch.inference_mode():
    out = model.generate(**inputs, do_sample=False, max_new_tokens=512)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
{fence}

The model also runs under vLLM with the stock Qwen3-VL implementation. `MMBU_EVAL.md` in this repository records the runners and versions tested, timing and memory, and `mmbu_eval.yaml` holds the evaluation settings.

## Training data

{receipt['fit_sources']} public datasets. No dataset or image is redistributed here{link}. Terms are listed as recorded when each source was obtained, in some cases from a hosting copy and not from the original publisher; they are a disclosure and not a statement of rights. By recorded terms: {', '.join(f'{n} {CLASSES[c]}' for c, n in sorted(by_class.items(), key=lambda kv: -kv[1]))}.

| Dataset | Modality | Terms as recorded | Training requests |
|---|---|---|---:|
{rows}

No distillation, teacher model or synthetic image was used. Question wordings and the one-line image descriptions in the targets are fixed templates filled from each dataset's labels.

## Limitations

- Trained and measured on images whose longer side is about 512 pixels; larger inputs are untested.
- Accuracy is far from clinical use: most questions of the public dev set are answered wrongly, and accuracy differs strongly by modality.
- Counting is not in the training set; on the public dev set the counting accuracy of the fitted model is at or below that of the base. It varies between runs (65 to 121 of 207 over the four seeds), because a run answers mostly `2` or mostly `3`.
- A box answer is right only when the reply opens with the grounding line (`label: bbox_2d [...]`). A run opens some box replies with a caption line instead: 10 to 83 of the 219 public box questions over the four seeds.
- Labels outside the vocabularies of the training sources are rarely produced.

## License

The fine-tuned weights are released under the {LICENSE_NAME}, because several training sources allow non-commercial use only or require share-alike. They are derived from `{manifest['base']}`, © Alibaba Cloud, released under the Apache License 2.0, whose terms continue to apply to the base model.
"""
    (folder / "README.md").write_text(text)
    return {"folder": str(folder), "name": name, "track": track, "sources": len(sources),
            "local_track3": round(ours["local_track3"], 5), "local_track2": round(value, 5), "bytes": len(text.encode())}


def token():
    """The write token from the environment or the local `.env`; its value is never printed."""
    if os.environ.get(TOKEN_NAME):
        return os.environ[TOKEN_NAME]
    for line in Path(".env").read_text().splitlines():
        name, _, value = line.removeprefix("export ").partition("=")
        if name.strip() == TOKEN_NAME and value.strip():
            return value.strip().strip("'\"")
    raise ValueError(f"No {TOKEN_NAME} in the environment or in .env")


def checked(folder):
    """The folder is a complete release: weights in safetensors, both root files, no code, a real team name."""
    import yaml

    files = {p.name: p for p in Path(folder).iterdir()}
    if any(p.is_dir() for p in files.values()):
        raise ValueError("The release folder holds a directory")
    if any(p.suffix in LEGACY or p.suffix == ".py" for p in files.values()):
        raise ValueError("The folder holds a legacy weight file or code")
    if not any(p.suffix == ".safetensors" for p in files.values()) or any(n not in files for n in ROOT_FILES):
        raise ValueError("Weights or a root file are missing")
    settings = yaml.safe_load(files["mmbu_eval.yaml"].read_text())
    if tuple(settings) != YAML_KEYS:
        raise ValueError("mmbu_eval.yaml does not hold exactly the accepted keys")
    team = str(settings["team_name"])
    if re.search(r"placeholder|test|todo|\[|<", team, re.I) or team not in files["MMBU_EVAL.md"].read_text():
        raise ValueError(f"Team name {team!r} is a placeholder or differs between the two root files")
    if settings["trust_remote_code"] or settings["dtype"] not in ("float16", "bfloat16"):
        raise ValueError("The settings name custom code or an unaccepted precision")
    return settings, {name: {"bytes": p.stat().st_size, "sha256": sha(p)} for name, p in sorted(files.items())}


def public_ready(cfg, folder, repo, settings):
    """A public repository is a submission: it needs the model card with its license and no rehearsal marks."""
    path = Path(folder) / "README.md"
    head = path.read_text().split("---")[1] if path.exists() and path.read_text().startswith("---") else ""
    if f"license: {cfg['release']['license']}" not in head or "base_model: " not in head:
        raise ValueError("A public upload needs README.md with the license and the base model in its front matter")
    if re.search("rehears", repo + str(settings["team_name"]), re.I):
        raise ValueError("A rehearsal folder or repository name cannot be made public")
    if repo.split("/")[-1] not in path.read_text():
        raise ValueError("The model card does not name this repository")


def verify(api, repo, commit, local):
    """Remote files at one commit equal the local folder; visibility and gating are reported."""
    info = api.model_info(repo, revision=commit, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}
    if set(remote) != set(local):
        raise ValueError(f"Remote and local file lists differ: {sorted(set(remote) ^ set(local))}")
    for name, record in local.items():
        entry = remote[name]
        stored = entry.lfs.sha256 if entry.lfs else None  # large files carry their sha256; small ones a size
        if entry.size != record["bytes"] or (stored and stored != record["sha256"]):
            raise ValueError(f"{name} differs on the remote")
    result = {"repo": repo, "commit": info.sha, "private": info.private, "gated": info.gated,
              "files": len(remote), "weights_sha256_checked": sorted(n for n, e in remote.items() if e.lfs),
              "meets_hosting_rule": not info.private and not info.gated}
    if info.sha != commit or len(commit) != 40:
        raise ValueError("The commit is not the requested 40-character one")
    print(json.dumps(result, indent=2))
    return result


def upload(cfg, folder, repo, send=False, public=False, commit=None):
    """Dry run by default. `send` creates the repository and uploads; `commit` verifies an existing commit."""
    settings, local = checked(folder)
    if public:
        public_ready(cfg, folder, repo, settings)
    print(json.dumps({"repo": repo, "visibility": "public" if public else "private", "settings": settings,
                      "files": {k: v["bytes"] for k, v in local.items()},
                      "bytes": sum(v["bytes"] for v in local.values())}, indent=2))
    if not (send or commit):
        print("Dry run: nothing was contacted. Add --send to create the repository and upload the folder.")
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token())
    if send:
        api.create_repo(repo, repo_type="model", private=not public, exist_ok=False)
        done = api.upload_folder(folder_path=folder, repo_id=repo, repo_type="model",
                                 commit_message=f"MMBU track {settings['track']} release")
        commit = done.oid
    return verify(api, repo, commit, local)


def publish(cfg, folder, repo, commit, send=False):
    """Make a private repository public at an unchanged commit. A dry run reads the repository and changes nothing."""
    from huggingface_hub import HfApi

    settings, local = checked(folder)
    public_ready(cfg, folder, repo, settings)
    api = HfApi(token=token())
    before = verify(api, repo, commit, local)
    if api.model_info(repo).sha != commit:
        raise ValueError("The repository has a later commit than the one named")
    if not send:
        print("Dry run: the repository was read and not changed. Add --send to make it public.")
        return before
    if before["private"]:
        api.update_repo_settings(repo, private=False, repo_type="model")
    after = verify(HfApi(token=False), repo, commit, local)  # without a token, as the organizers download it
    if not after["meets_hosting_rule"]:
        raise ValueError("The repository is still private or gated")
    return after
