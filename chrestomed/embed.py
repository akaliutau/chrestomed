"""Where the training images and the public images lie in the model's own image space. GPU stage.

The fit leaves the vision tower untouched (`export` records that no vision tensor changes), so the
released checkpoints receive exactly the visual tokens the base model computes. An image is embedded
here as the mean of those tokens: the output of the vision tower after its patch merger, at the size
the stock image processor gives the image in a request. One vector per image therefore describes the
image as the base and as every fit see it.

    python -m chrestomed embed --out work/embed              # every training image and every public image
    python -m chrestomed embed --out work/embed --limit 200  # a trial on 200 images of each set

Writes `embeddings.npz` with `panel` and `public` (float16, one row per image), `panel_images` and
`panel_sources` (image name and the source that holds it), `public_files`, and the number of visual
tokens of every image; and `embeddings.json` with the model, versions, counts, timing and a check
that an image gets the same vector alone as in a batch.
"""

import json
import time
from pathlib import Path

from .cache import owners
from .panel import sha


def panel_images(rows):
    """Every training image once, with the source that holds it, in name order."""
    return sorted(owners(rows).items())


def embed(proc, model, paths, batch, label):
    """Mean visual token of each image, and how many tokens it has."""
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    vectors, tokens = [], []
    with torch.inference_mode():
        for at in tqdm(range(0, len(paths), batch), desc=f"embedding {label} images", unit="batch"):
            images = []
            for path in paths[at:at + batch]:
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            inputs = proc.image_processor(images=images, return_tensors="pt")
            features, _ = model.get_image_features(inputs["pixel_values"].to(model.device),
                                                   inputs["image_grid_thw"].to(model.device))
            if len(features) != len(images):
                raise ValueError("The vision tower returned another number of images")
            for one in features:
                vectors.append(one.float().mean(0).cpu().numpy())
                tokens.append(one.shape[0])
    return np.stack(vectors), np.array(tokens, dtype=np.int32)


def run(cfg, rows, images, requests, public_images, out, limit=None, batch=32):
    import numpy as np
    import torch
    import transformers

    from .fit import load_base

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel = panel_images(rows)[:limit]  # names are hashes, so a prefix is a random sample over sources
    files = sorted({r["file"] for r in requests})[:limit]
    proc, model = load_base(cfg)
    model = model.eval()
    visual = sum(p.numel() for p in model.visual.parameters())
    meta = {"base_model": cfg["base_model"], "base_revision": cfg["base_revision"], "vision_parameters": visual,
            "vector": "mean of the visual tokens after the patch merger, float32 mean stored as float16",
            "image_processor": type(proc.image_processor).__name__, "image_size": dict(proc.image_processor.size),
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
            "batch": batch, "limit": limit, "sets": {}}
    result = {}
    for label, paths in (("panel", [Path(images) / name for name, _ in panel]),
                         ("public", [Path(public_images) / name for name in files])):
        torch.cuda.synchronize()
        start = time.monotonic()
        vectors, tokens = embed(proc, model, paths, batch, label)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        if not np.isfinite(vectors).all():
            raise ValueError("An embedding is not finite")
        result[label], result[f"{label}_tokens"] = vectors.astype(np.float16), tokens
        meta["sets"][label] = {"images": len(paths), "dimension": int(vectors.shape[1]), "seconds": seconds,
                               "images_per_second": len(paths) / seconds, "tokens_mean": float(tokens.mean()),
                               "tokens_min": int(tokens.min()), "tokens_max": int(tokens.max()),
                               "norm_mean": float(np.linalg.norm(vectors, axis=1).mean())}
    # An image must get the same vector alone as inside a batch: attention may not cross images.
    first = [Path(images) / name for name, _ in panel[:8]]
    alone = np.concatenate([embed(proc, model, [p], 1, "check")[0] for p in first])
    together = embed(proc, model, first, len(first), "check")[0]
    cosine = (alone * together).sum(1) / np.linalg.norm(alone, axis=1) / np.linalg.norm(together, axis=1)
    meta["alone_against_batched"] = {"images": len(first), "least_cosine": float(cosine.min()),
                                     "largest_difference": float(np.abs(alone - together).max())}
    if cosine.min() < 0.999:
        raise ValueError("An image is embedded differently inside a batch")
    np.savez(out / "embeddings.npz", panel_images=np.array([name for name, _ in panel]),
             panel_sources=np.array([source for _, source in panel]), public_files=np.array(files), **result)
    meta["sha256"] = sha(out / "embeddings.npz")
    meta["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    (out / "embeddings.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True), flush=True)
    return meta
