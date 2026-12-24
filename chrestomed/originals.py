"""Part 1 of the data pipeline: the original items of every source dataset, in a fixed place.

Each source has two files in this repository:

    data/acquire/<key>.json       where its copy is hosted, the revision that was read, and how to obtain it
    data/origins/<key>.jsonl.gz   for every prepared image, the original items it is made from (each with
                                  its SHA-256) and the preparation that is applied to them

and two folders on your machine:

    work/sources/<key>/     the files of the source copy, laid out as on its host
    work/originals/<key>/   one file per original item, named by its SHA-256

`acquire fetch` downloads the needed files of a source where its host allows that, and copies the
needed items out of them into `work/originals/<key>/`, checking each against its SHA-256. A source
that needs an account, an agreement or a request is obtained by you: `acquire guide <key>` says what
to get and where to put it, and `acquire fetch <key>` then reads it from that place.

    python -m chrestomed acquire status
    python -m chrestomed acquire guide rin_ct_lung
    python -m chrestomed acquire fetch kvasir_v2 hushem
    python -m chrestomed acquire fetch all
"""

import gzip
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from tqdm import tqdm

from . import containers
from .config import ROOT

ACQUIRE = ROOT / "data/acquire"
ORIGINS = ROOT / "data/origins"
LOCATOR = ("sha256", "bytes")  # the fields of an item that are not part of its address


def keys():
    return sorted(p.stem for p in ACQUIRE.glob("*.json"))


def spec(key):
    return json.loads((ACQUIRE / f"{key}.json").read_text())


def origins(key):
    """One row per prepared image: `image`, `recipe`, `args` and the `items` it is made from."""
    with gzip.open(ORIGINS / f"{key}.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def items(key):
    """The distinct original items of a source, by SHA-256."""
    found = {}
    for row in origins(key):
        for item in row["items"]:
            if found.setdefault(item["sha256"], item) != item:
                raise ValueError(f"{key}: one item is addressed in two ways")
    return found


def present(path, item):
    """An original item is in place when its file exists with the recorded size."""
    return path.is_file() and path.stat().st_size == item["bytes"]


def missing(key, originals):
    folder = Path(originals) / key
    return {digest: item for digest, item in items(key).items() if not present(folder / digest, item)}


def changed(key, originals):
    """The items in place whose content no longer has the recorded SHA-256. Reads every file."""
    folder, found = Path(originals) / key, []
    for digest, item in tqdm(items(key).items(), desc=f"{key} hashes", unit="item"):
        path = folder / digest
        if present(path, item) and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            found.append(digest)
    return found


def status(sources, originals):
    table = []
    for key in keys():
        info, wanted = spec(key), items(key)
        table.append({"key": key, "mode": info["mode"], "host": info["host"], "items": len(wanted),
                      "present": len(wanted) - len(missing(key, originals)),
                      "bytes": sum(i["bytes"] for i in wanted.values()),
                      "place": str(Path(sources) / info.get("place", key))})
    return table


def guide(key, sources):
    """What to obtain for a source and where to put it."""
    info = spec(key)
    place = Path(sources) / info.get("place", key)
    files = sorted({item["file"] for item in items(key).values()})
    lines = [f"{key}: {info['name']}", f"  copy read: {info['host']} {info.get('id') or ''} {info.get('revision') or ''}".rstrip(),
             f"  terms: {info['terms']}", f"  put the files under: {place}/",
             f"  files needed ({len(files)}): " + ", ".join(files[:6]) + (" ..." if len(files) > 6 else "")]
    if info["mode"] == "auto":
        lines.append("  `acquire fetch` downloads these files itself.")
    lines += [f"  {i + 1}. {step}" for i, step in enumerate(info.get("steps", []))]
    return "\n".join(lines)


def address(info, file):
    """The download address of one file of a source copy, or None when it has to be obtained by hand."""
    if file in info.get("urls", {}):
        return info["urls"][file]
    if info["host"] == "huggingface":
        return f"https://huggingface.co/datasets/{info['id']}/resolve/{info['revision']}/{file}"
    return None


def download(info, file, place):
    target = place / file
    target.parent.mkdir(parents=True, exist_ok=True)
    if info["host"] == "huggingface" and file not in info.get("urls", {}):
        from huggingface_hub import hf_hub_download

        hf_hub_download(info["id"], file, repo_type="dataset", revision=info["revision"], local_dir=str(place),
                        token=os.environ.get("HF_TOKEN") or None)
        return
    request = urllib.request.Request(address(info, file), headers={"User-Agent": "chrestomed"})
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(request, timeout=120) as reply, open(part, "wb") as out:
        total = int(reply.headers.get("Content-Length") or 0) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"downloading {target.name}") as bar:
            for block in iter(lambda: reply.read(1 << 20), b""):
                out.write(block)
                bar.update(len(block))
    part.rename(target)


def opened(info, file, place, remote):
    """An open binary file: the local copy, a remote one read by range, or None when it is absent."""
    path = place / file
    if path.is_file():
        return open(path, "rb")
    if info["mode"] != "auto":
        return None
    if not remote:
        download(info, file, place)
        return open(path, "rb")
    if info["host"] == "huggingface" and file not in info.get("urls", {}):
        from huggingface_hub import HfFileSystem

        return HfFileSystem(token=os.environ.get("HF_TOKEN") or None).open(
            f"datasets/{info['id']}@{info['revision']}/{file}", "rb", block_size=1 << 23)
    return containers.RangeFile(address(info, file))


def fetch(key, sources, originals, remote=False, drop=False):
    """Bring the missing original items of one source into `originals/<key>/`.

    `remote` reads downloadable files by byte range and keeps no copy of them; `drop` deletes a
    downloaded file once its items are out.
    """
    from . import recipes  # noqa: F401  registers the readers of sources with a format of their own

    info, wanted = spec(key), missing(key, originals)
    place, folder = Path(sources) / info.get("place", key), Path(originals) / key
    folder.mkdir(parents=True, exist_ok=True)
    by_file = {}
    for item in wanted.values():
        by_file.setdefault(item["file"], []).append(item)
    report = {"key": key, "needed": len(items(key)), "written": 0, "absent_files": [], "changed_items": 0}
    with tqdm(total=len(wanted), desc=f"{key} originals", unit="item") as bar:
        for file, group in sorted(by_file.items()):
            was_local = (place / file).is_file()
            handle = opened(info, file, place, remote)
            if handle is None:
                report["absent_files"].append(file)
                bar.update(len(group))
                continue
            with handle:
                kinds = {}
                for item in group:
                    kinds.setdefault(item["kind"], []).append(item)
                for kind, locs in kinds.items():
                    if kind != "file":
                        handle.seek(0)
                    for loc, data in containers.READERS[kind](handle, locs):
                        if hashlib.sha256(data).hexdigest() == loc["sha256"]:
                            part = folder / (loc["sha256"] + ".part")
                            part.write_bytes(data)
                            part.rename(folder / loc["sha256"])  # a stopped run leaves no half-written item
                            report["written"] += 1
                        else:
                            report["changed_items"] += 1
                        bar.update(1)
            if drop and not was_local and (place / file).is_file():
                (place / file).unlink()
    report["missing"] = len(missing(key, originals))
    if report["absent_files"]:
        report["guide"] = guide(key, sources)
    return report
