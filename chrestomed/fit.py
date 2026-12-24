"""Fit the frozen recipe: low-rank language adapters on the stock base, one pass over the panel.

Nothing but data differs from the stock model. The vision tower, the processor, the chat template
and the prompts are unchanged; the adapters are merged into the base weights before any scoring, so
the scored model has the architecture and the parameter count of the base.

    python -m chrestomed fit --name seed1 --seed 1 --images work/images --out work/runs

The run resumes from its last checkpoint when started again with the same arguments. It writes
`adapter/`, `record.json` (settings, timing, held-control scores and replies) and `log.jsonl` (one
line per update) under `<out>/<name>/`.
"""

import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path

from . import panel, prompts, scoring
from .config import ROOT, factor


def model_cache():
    return Path.home() / ".cache/huggingface/hub"


def load_base(cfg, cache=None):
    """The pinned base in FP16 with its stock processor."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cache = cache or model_cache()
    proc = AutoProcessor.from_pretrained(cfg["base_model"], revision=cfg["base_revision"], cache_dir=cache)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["base_model"], revision=cfg["base_revision"], cache_dir=cache, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="cuda", low_cpu_mem_usage=True)
    return proc, model


def unique_parameters(module):
    return sum(p.numel() for p in {id(p): p for p in module.parameters()}.values())


def fingerprint(cfg, name, seed):
    """What a resumed run must share with the run that wrote the checkpoint."""
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name in ("fit.py", "panel.py", "prompts.py", "config.py"):
            code.update(path.read_bytes())
    return json.dumps({"cfg": cfg, "name": name, "seed": seed, "code": code.hexdigest()}, indent=2, sort_keys=True)


def run(cfg, name, seed, images, out, stop_after=None):
    """Train, keep the adapter, merge it and score the held controls.

    `stop_after` ends a trial after that many updates of the full schedule and writes only the log.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from tqdm.auto import tqdm

    started = time.time()
    fit = cfg["fit"]
    out_dir = Path(out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "inputs.json"
    wanted = fingerprint(cfg, name, seed)
    if marker.exists() and marker.read_text() != wanted:
        raise ValueError("This folder holds a run with other settings, seed or code")
    marker.write_text(wanted)
    if (out_dir / "record.json").exists():  # a finished run is not trained again
        return json.loads((out_dir / "record.json").read_text())
    journal = out_dir / "log.jsonl"

    def log(event, **fields):
        with journal.open("a") as stream:
            stream.write(json.dumps(dict(event=event, t=round(time.time() - started, 2), **fields)) + "\n")

    rows = panel.records(ROOT / cfg["panel"]["records"], cfg["panel"]["sha256"])
    panel.split(rows, cfg)
    receipt = json.loads((ROOT / cfg["panel"]["receipt"]).read_text())
    panel.verify(rows, images)
    train, held = panel.cases(rows, images)
    held = [held[i] for i in receipt["held_order"]]  # a fixed scoring order
    steps, batch_size = fit["updates"], fit["batch"]

    random.seed(seed), torch.manual_seed(seed)
    proc, model = load_base(cfg)
    tok = proc.tokenizer
    end = tok.eos_token
    items = [(c, c["family"] == "metadata") for c in train]  # a metadata request is trained as Pass 2

    def encode(pairs, replies=None):
        texts = [proc.apply_chat_template(prompts.conversation(c, ctx), tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False) for c, ctx in pairs]
        if replies:
            texts = [t + r + end for t, r in zip(texts, replies)]
        return proc(text=texts, images=[prompts.frame(c) for c, _ in pairs], return_tensors="pt",
                    padding=True).to("cuda")

    record = dict(name=name, cfg=cfg, model=cfg["base_model"], revision=cfg["base_revision"], seed=seed,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, train_rows=len(items),
                  passes=steps * batch_size / len(items), inference_parameters=unique_parameters(model))
    if record["inference_parameters"] != cfg["parameters"]:
        raise ValueError(f"The base has {record['inference_parameters']} parameters")
    record["size_factor"] = factor(cfg)
    log("env", gpu=record["gpu"], torch=torch.__version__, train_rows=len(items), held=len(held),
        gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2 ** 30)

    def generate(pairs, new_tokens, label):
        """Ordinary greedy generation, batched by question length."""
        tok.padding_side = "left"
        replies = []
        ordered = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]["question"]))
        for i in tqdm(range(0, len(ordered), fit["held_batch"]), desc=label, unit="batch", leave=False):
            index = ordered[i:i + fit["held_batch"]]
            batch = encode([pairs[j] for j in index])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ids = model.generate(**batch, max_new_tokens=new_tokens, do_sample=False)
            replies += zip(index, tok.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True))
        return [text for _, text in sorted(replies)]

    # --------------------------------------------------------------- training
    targets = r".*language_model.*\.(" + "|".join(fit["target_modules"]) + ")"
    model = get_peft_model(model, LoraConfig(r=fit["rank"], lora_alpha=fit["alpha"], lora_dropout=fit["dropout"],
                                             target_modules=targets))
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if any(".visual." in n for n in trainable):
        raise ValueError("An adapter landed in the vision tower")
    record["trainable"] = sum(p.numel() for p in trainable.values())
    opt = torch.optim.AdamW(trainable.values(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"])
    warmup = fit["warmup_updates"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda")
    order = random.Random(seed)
    queue, first, losses = [], 0, []
    micro = fit["micro_batch"]  # gradients accumulate, so an update still averages the full batch
    checkpoint = out_dir / "checkpoint.pt"
    if checkpoint.exists():  # continue an interrupted session
        saved = torch.load(checkpoint, map_location="cuda")
        for n, p in trainable.items():
            p.data.copy_(saved["weights"][n])
        opt.load_state_dict(saved["opt"]), sched.load_state_dict(saved["sched"])
        scaler.load_state_dict(saved["scaler"]), order.setstate(saved["order"])
        queue, first, losses, micro = saved["queue"], saved["step"], saved["losses"], saved["micro"]
        log("resume", step=first)
    tok.padding_side = "right"
    model.train()
    torch.cuda.reset_peak_memory_stats()
    train_started = time.time()

    def one_update(chosen):
        """One optimizer update over `chosen`, accumulated in micro-batches."""
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for start in range(0, batch_size, micro):
            chunk = [items[i] for i in chosen[start:start + micro]]
            replies = [prompts.target(c, ctx) for c, ctx in chunk]
            batch = encode(chunk, replies)
            labels = torch.full_like(batch["input_ids"], -100)
            for i, reply in enumerate(replies):  # the loss covers the reply and its end token only
                n = len(tok(reply + end, add_special_tokens=False).input_ids)
                stop = int(batch["attention_mask"][i].sum())
                labels[i, stop - n:stop] = batch["input_ids"][i, stop - n:stop]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits[:, :-1]
                keep = labels[:, 1:] != -100
                loss = torch.nn.functional.cross_entropy(logits[keep].float(), labels[:, 1:][keep],
                                                         reduction="none").mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            scaler.scale(loss * len(chunk) / batch_size).backward()
            total += float(loss) * len(chunk) / batch_size
        scaler.unscale_(opt)
        norm = float(torch.nn.utils.clip_grad_norm_(trainable.values(), fit["clip_norm"]))
        scaler.step(opt), scaler.update(), sched.step()
        return total, norm

    bar = tqdm(total=steps, initial=first, desc=f"{name} training", unit="update")
    for step in range(first, steps):
        while len(queue) < batch_size:
            queue += panel.pass_order(order, len(items))
        chosen, queue = queue[:batch_size], queue[batch_size:]
        while True:
            try:
                total, norm = one_update(chosen)
                break
            except torch.OutOfMemoryError:  # halve the micro-batch and repeat the same update
                if micro == 1:
                    raise
                micro //= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                log("oom", step=step, micro=micro)
        losses.append(total)
        log("step", step=step, loss=total, lr=sched.get_last_lr()[0], grad_norm=norm, micro=micro,
            seconds=time.time() - train_started, gpu_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        bar.update(1)
        if step % 10 == 0:
            bar.set_postfix(loss=f"{sum(losses[-25:]) / len(losses[-25:]):.3f}", micro=micro,
                            gpu=f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G")
        if (step + 1) % fit["checkpoint_every"] == 0:
            torch.save(dict(weights={n: p.detach() for n, p in trainable.items()}, opt=opt.state_dict(),
                            sched=sched.state_dict(), scaler=scaler.state_dict(), order=order.getstate(),
                            queue=queue, step=step + 1, losses=losses, micro=micro), checkpoint)
        if stop_after and step + 1 >= stop_after:
            break
    bar.close()
    if stop_after and len(losses) < steps:
        log("trial_end", updates=len(losses))
        print(name, "trial of", len(losses), "updates; mean loss of the last ten", sum(losses[-10:]) / 10, flush=True)
        return None
    record["timing"] = dict(micro=micro, updates=len(losses),
                            seconds_per_update=(time.time() - train_started) / max(1, len(losses) - first))
    record["train_seconds"] = time.time() - train_started
    record["train_peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    record["loss_first_last"] = [sum(losses[:10]) / len(losses[:10]), sum(losses[-10:]) / len(losses[-10:])]
    model.save_pretrained(str(out_dir / "adapter"))
    model = model.merge_and_unload().eval()  # the scored model carries no adapter modules
    if unique_parameters(model) != cfg["parameters"]:
        raise ValueError("The merged model does not have the parameter count of the base")

    # --------------------------------------------------------------- held controls
    low, high = fit["held_new_tokens"]
    task_replies = generate([(c, False) for c in held], low, "held controls: task answers")
    by_image = {}
    for c in held:  # one independent metadata request per distinct image and field list
        by_image.setdefault((c["image"], tuple(sorted(c["metadata"]))), c)
    keys = list(by_image)
    context = dict(zip(keys, generate([(by_image[k], True) for k in keys], high, "held controls: metadata")))
    scored = [scoring.score(c, reply, context[(c["image"], tuple(sorted(c["metadata"])))])
              for c, reply in zip(held, task_replies)]
    by_source = {}
    for r in scored:
        by_source.setdefault(r["source"], []).append(r["T"])
    t = sum(r["T"] for r in scored) / len(scored)
    c = sum(r["C"] for r in scored) / len(scored)
    record["held"] = dict(n=len(scored), T=t, C=c, S=0.8 * t + 0.2 * c,
                          task_parse_failures=sum(not r["task_parsed"] for r in scored),
                          context_parse_failures=sum(not r["context_parsed"] for r in scored),
                          by_source={k: [sum(v), len(v)] for k, v in sorted(by_source.items())})
    record["held_rows"] = scored
    record["host_peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    record["wall_seconds"] = time.time() - started
    (out_dir / "record.json").write_text(json.dumps(record))
    checkpoint.unlink(missing_ok=True)
    log("done", wall_seconds=record["wall_seconds"], held=record["held"]["T"])
    print(name, {k: record["held"][k] for k in ("n", "T", "C")}, record["timing"], flush=True)
    return record
