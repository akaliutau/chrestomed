"""Part 2 of the data pipeline: build every prepared image from its original items.

Reads `data/origins/<key>.jsonl.gz`, takes the original items from `work/originals/<key>/` (written
by `acquire fetch`), applies the recipe of each row and writes the result to `work/images/` only if
its SHA-256 is the one that names the image in the training manifest. A result with another hash is
counted and not written, so a finished build is the panel, bit for bit.

    python -m chrestomed build all
    python -m chrestomed build kvasir_v2 hushem --workers 8
    python -m chrestomed panel verify
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from . import originals


def one(job):
    """Build one image. Returns its name and `written`, `present`, `no-original`, `different` or an error."""
    from .recipes import RECIPES

    folder, images, row = job
    target = Path(images) / row["image"]
    if target.is_file():
        return row["image"], "present"
    paths = [Path(folder) / item["sha256"] for item in row["items"]]
    if not all(originals.present(p, item) for p, item in zip(paths, row["items"])):
        return row["image"], "no-original"
    try:
        data = RECIPES[row["recipe"]]([p.read_bytes() for p in paths], row.get("args") or {})
    except Exception as error:  # a recipe that fails on one image must not stop the build of the rest
        return row["image"], f"error: {type(error).__name__}: {error}"
    if hashlib.sha256(data).hexdigest() != row["image"].split(".")[0]:
        return row["image"], "different"
    part = target.with_name(target.name + ".part")
    part.write_bytes(data)
    part.rename(target)
    return row["image"], "written"


def build(keys, originals_dir, images, workers=1, wanted=None):
    """Build the prepared images of the given sources. `wanted` limits the build to these image names."""
    Path(images).mkdir(parents=True, exist_ok=True)
    report = {}
    for key in keys:
        rows = [r for r in originals.origins(key) if wanted is None or r["image"] in wanted]
        jobs = [(str(Path(originals_dir) / key), str(images), row) for row in rows]
        counts, examples = {}, {}
        with ProcessPoolExecutor(workers) if workers > 1 else _Serial() as pool:
            for name, outcome in tqdm(pool.map(one, jobs, chunksize=8), total=len(jobs), desc=f"{key} build", unit="image"):
                label = outcome.split(":")[0]
                counts[label] = counts.get(label, 0) + 1
                if label not in ("written", "present"):
                    examples.setdefault(outcome if label == "error" else label, name)
        report[key] = {"images": len(rows), **counts}
        if examples:
            report[key]["examples"] = examples
    done = sum(r.get("written", 0) + r.get("present", 0) for r in report.values())
    return {"sources": report, "images": sum(r["images"] for r in report.values()), "built": done}


class _Serial:
    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def map(self, fn, jobs, chunksize=1):
        return map(fn, jobs)
