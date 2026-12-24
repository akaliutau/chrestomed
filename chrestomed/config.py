"""The frozen configuration. Every stage reads its settings here and nowhere else."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "configs/chrestomed-vl-2b.json"


def load(path=None):
    cfg = json.loads(Path(path or DEFAULT).read_text())
    fit, panel = cfg["fit"], cfg["panel"]
    if panel["fit_requests"] != fit["updates"] * fit["batch"] * fit["passes"] or fit["batch"] % fit["micro_batch"]:
        raise ValueError("The schedule does not cover the panel in whole batches")
    if fit["alpha"] != 2 * fit["rank"]:
        raise ValueError("The adapter scale is fixed at twice the rank")
    return cfg


def factor(cfg):
    """Track 3 size factor of the released checkpoint."""
    return (cfg["parameter_cap"] / cfg["parameters"]) ** 0.1
