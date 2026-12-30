"""Command line of the pipeline. Every stage reads the frozen configuration.

Local machine (no GPU):
    config    print the frozen configuration
    acquire   part 1 of the data pipeline: the original items of each source, downloaded or placed by you
    build     part 2: build every prepared image from its original items and check its hash
    panel     verify or collect the training images named by the manifest
    cache     keep the prepared images and the staged public requests in a private dataset repository,
              or restore them from it (on the local machine or inside a GPU job)
    public    download the pinned public dev set and write its label-free requests
    evaluate  score the replies of a checkpoint; compare two scored checkpoints
    judge     judged scores under the published protocol: a judge model grades the committed answers
    release   write the root files and the model card of a release folder; upload and publish on request

GPU:
    fetch     download the pinned base model, or a model repository at one commit, into the cache
    fit       train the adapter and score the held controls
    predict   both public passes of an adapter, a merged folder or the untouched base
    export    merge, package, single-request check, default-decoding check
    serve     both public passes under vLLM, of a folder or of a repository at one commit
    embed     every training image and every public image in the image space of the base model
    run       fit, predict, merge, reload, package and (optionally) the single-request check in one job
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from .config import ROOT, load

ALIASES = ROOT / "data/answer_aliases.json"


def receipt(cfg):
    return json.loads((ROOT / cfg["panel"]["receipt"]).read_text())


def rows_of(cfg):
    from . import panel

    rows = panel.records(ROOT / cfg["panel"]["records"], cfg["panel"]["sha256"])
    panel.split(rows, cfg)
    return rows


def cmd_config(cfg, args):
    print(json.dumps(cfg, indent=2))


def cmd_panel(cfg, args):
    from . import panel

    rows = rows_of(cfg)
    info = receipt(cfg)
    if args.action == "verify":
        n = panel.verify(rows, args.images, hashes=not args.no_hash)
        print(f"{n} images present" + ("" if args.no_hash else " and unchanged"),
              f"| {info['fit_requests']} fit requests, {info['held_requests']} held controls")
    elif args.action == "collect":
        print(json.dumps(panel.collect(rows, args.source, args.images), indent=2))
    else:
        factor = panel.exposure(rows, info["private_modality_counts"])
        if {k: round(v, 3) for k, v in factor.items()} != info["exposure_factor"]:
            raise ValueError("The manifest does not follow the stored exposure factors")
        print(json.dumps({"exposure_factor": info["exposure_factor"], "slots_by_modality": info["fit_by_modality"],
                          "private_modality_counts": info["private_modality_counts"]}, indent=2))


def source_keys(names):
    from . import originals

    known = originals.keys()
    if names in ([], ["all"]):
        return known
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise SystemExit(f"Unknown source {unknown}; known: {', '.join(known)}")
    return names


def cmd_acquire(cfg, args):
    from . import originals

    if args.action == "status":
        table = originals.status(args.sources, args.originals)
        for row in table:
            print(f"{row['key']:18} {row['mode']:7} {row['host']:12} {row['present']:6} of {row['items']:6} items  "
                  f"{row['bytes'] / 1e6:9.1f} MB  {row['place']}")
        print(f"{sum(r['present'] for r in table)} of {sum(r['items'] for r in table)} original items present "
              f"in {len(table)} sources")
        if args.hash:
            bad = {key: found for key in source_keys(args.keys) if (found := originals.changed(key, args.originals))}
            print(json.dumps({"changed_items": bad}, indent=2))
            if bad:
                raise SystemExit("Some original items have changed: delete them and run `acquire fetch` again")
    elif args.action == "guide":
        for key in source_keys(args.keys):
            print(originals.guide(key, args.sources), end="\n\n")
    else:
        reports = [originals.fetch(key, args.sources, args.originals, remote=args.remote, drop=args.drop_files)
                   for key in source_keys(args.keys)]
        for report in reports:
            print(report.pop("guide", ""), end="")
        print(json.dumps(reports, indent=2))
        if any(r["missing"] for r in reports):
            raise SystemExit("Some original items are still missing")


def cmd_build(cfg, args):
    from . import build

    wanted = {r["image"] for r in rows_of(cfg)}
    report = build.build(source_keys(args.keys), args.originals, args.images, workers=args.workers, wanted=wanted)
    print(json.dumps(report, indent=2))
    if report["built"] != report["images"]:
        raise SystemExit(f"{report['images'] - report['built']} images were not built")


def cmd_cache(cfg, args):
    from . import cache

    repo = args.repo or os.environ.get("CHRESTOMED_CACHE", "")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise SystemExit("Name your private dataset repository: --repo <owner/name>, or CHRESTOMED_CACHE in the environment")
    rows = rows_of(cfg)
    if args.action == "pull":
        print(json.dumps(cache.pull(cfg, rows, repo, args.images, args.work, args.revision, args.public,
                                    args.public_only), indent=2))
    else:
        cache.push(cfg, rows, args.images, repo, args.work, send=args.send, public=args.public)


def cmd_public(cfg, args):
    from . import public

    print(json.dumps(public.stage(cfg, args.cache, ALIASES, args.out), indent=2))


def cmd_fetch(cfg, args):
    from .serve import hub_folder

    if bool(args.repo) != bool(args.revision):
        raise SystemExit("Give --repo together with --revision, or neither for the pinned base model")
    print(hub_folder(args.repo or cfg["base_model"], args.revision or cfg["base_revision"]), flush=True)


def cmd_fit(cfg, args):
    from . import fit

    fit.run(cfg, args.name, args.seed, args.images, args.out, args.stop_after)


def public_inputs(cfg, folder):
    from . import public

    return public.load(folder, cfg), Path(folder) / "images"


def cmd_predict(cfg, args):
    from . import predict

    requests, images = public_inputs(cfg, args.public)
    if sum(map(bool, (args.adapter, args.folder, args.base))) != 1:
        raise SystemExit("Give exactly one of --adapter, --folder and --base")
    predict.run(cfg, requests, images, args.out, args.adapter, args.folder,
                label="base" if args.base else str(args.adapter or args.folder))


def cmd_export(cfg, args):
    from . import export

    if args.action == "merge":
        export.merge(cfg, args.adapter, args.folder, args.report or Path(args.folder).parent / "export")
    elif args.action == "package":
        export.package(args.folder, args.out)
    elif args.action == "compare":
        export.compare(args.reference, args.other)
    else:
        requests, images = public_inputs(cfg, args.public)
        if args.action == "single":
            only = json.loads(Path(args.only).read_text()) if args.only else None
            export.single(cfg, args.folder, requests, images, args.out, only)
        else:
            export.defaults(cfg, args.folder, requests, images, args.out)


def cmd_serve(cfg, args):
    from . import serve

    requests, images = public_inputs(cfg, args.public)
    if sum(map(bool, (args.folder, args.repo, args.base))) != 1 or bool(args.repo) != bool(args.revision):
        raise SystemExit("Give exactly one of --folder, --base and --repo with --revision")
    folder, source = args.folder, None
    if not folder:
        source = {"repo": args.repo or cfg["base_model"], "revision": args.revision or cfg["base_revision"]}
        folder = serve.hub_folder(source["repo"], source["revision"])
    serve.run(cfg, folder, requests, images, args.out, args.limit, source)


def cmd_run(cfg, args):
    """One GPU job from the panel to a packaged checkpoint, each step checked against the one before."""
    import gc

    import torch

    from . import export, fit, predict

    requests, images = public_inputs(cfg, args.public)
    store, out = Path(args.store or args.out).expanduser() / args.name, Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    record = fit.run(cfg, args.name, args.seed, args.images, store.parent, args.stop_after)
    if record is None:  # a trial run ends here
        shutil.copyfile(store / "log.jsonl", out / "log.jsonl")
        return
    free()
    if store != out:
        for name in ("record.json", "inputs.json", "log.jsonl"):
            shutil.copyfile(store / name, out / name)
        shutil.copytree(store / "adapter", out / "adapter", dirs_exist_ok=True)
    if not (out / "public/public.json").exists():
        predict.run(cfg, requests, images, out / "public", adapter=store / "adapter", label=f"{args.name} adapter")
        free()
    if not (out / "export/manifest.json").exists():
        export.merge(cfg, store / "adapter", store / "merged", out / "export")
        free()
    if not (out / "reload/public.json").exists():
        predict.run(cfg, requests, images, out / "reload", folder=store / "merged", label=f"{args.name} merged")
        free()
    same = export.compare(out / "public", out / "reload")
    (out / "export/reload.json").write_text(json.dumps(same, indent=2) + "\n")
    if any(same[k]["identical_committed"] < 0.99 * same[k]["n"] for k in ("task", "context")):
        raise ValueError("The merged folder does not answer as the scored model")
    export.package(store / "merged", out / "release")
    if args.single and not (out / "single/public.json").exists():
        export.single(cfg, out / "release", requests, images, out / "single")


def cmd_evaluate(cfg, args):
    from . import evaluate, public

    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    private = receipt(cfg)["private_modality_counts"]
    if args.compare:
        first, second = (evaluate.read(reports / f"{name}-scores.jsonl") for name in args.compare)
        result = dict(evaluate.compare(first, second, cfg, private), checkpoints=args.compare)
        (reports / f"{args.compare[0]}-vs-{args.compare[1]}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return print(json.dumps(result, indent=2))
    raw = public.rows(cfg, args.cache)
    cases = public.cases(raw, cfg, args.cache, ALIASES)
    rows, result = evaluate.score(Path(args.replies), raw, cases, cfg, private)
    task, _ = evaluate.replies(args.replies, {c["id"] for c in cases})
    result["answer_types"] = evaluate.answer_types(rows, cases, task)
    if args.base:
        _, base = evaluate.score(Path(args.base), raw, cases, cfg, private)
        result["track2"] = evaluate.track2(result, base)
    record = Path(args.replies).parent / "record.json"
    if record.exists():
        held = json.loads(record.read_text())
        result["held"] = {k: held["held"][k] for k in ("n", "T", "C", "by_source")}
        result["training"] = {"updates": held["timing"]["updates"], "seconds_per_update": held["timing"]["seconds_per_update"],
                              "train_seconds": held["train_seconds"], "loss_first_last": held["loss_first_last"],
                              "peak_gib": held["train_peak_gpu_gib"], "rows": held["train_rows"], "seed": held["seed"]}
    (reports / f"{args.name}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (reports / f"{args.name}-scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    brief = {k: result[k] for k in ("n", "hits", "strict_hits", "metadata", "S", "local_track3")}
    brief["private_mix_local_track3"] = result["private_mix"]["local_track3"]
    if args.base:
        brief.update(result["track2"])
    print(json.dumps(brief, indent=2))
    for family, row in result["families"].items():
        print(f"{family:16} n {row['n']:5} hits {row['hits']:4}  answers {result['answer_types'].get(family)}")


def cmd_embed(cfg, args):
    from . import embed

    requests, images = public_inputs(cfg, args.public)
    embed.run(cfg, rows_of(cfg), args.images, requests, images, args.out, args.limit, args.batch)


def cmd_judge(cfg, args):
    """Judged scores of one reply folder. Without --send nothing is contacted."""
    from . import evaluate, judge, public

    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    raw = public.rows(cfg, args.cache)
    cases = public.cases(raw, cfg, args.cache, ALIASES)
    checked = judge.check_card(cfg, args.cache)
    task, context = evaluate.replies(args.replies, {c["id"] for c in cases})
    journal = judge.Journal(Path(args.store) / "grades.jsonl")
    prompts = sorted(set(judge.jobs(raw, cases, task, args.raw_fallback).values()))
    pending = [text for text in prompts if not journal.decided(judge.digest(text))]
    plan = {"questions": len(cases), "scored_by_iou": sum(c["family"] == "detection" for c in cases),
            "distinct_judge_prompts": len(prompts), "already_graded": len(prompts) - len(pending),
            "to_grade": len(pending), "estimated_cost_usd": round(judge.estimate(pending), 2),
            "judge": judge.MODEL, "card_checked": checked}
    print(json.dumps(plan, indent=2), flush=True)
    if pending and not args.send:
        return print("Dry run: nothing was contacted. Add --send to grade the answers.")
    if pending:
        if not checked:
            raise SystemExit("Fetch the pinned dataset card before sending judge requests.")
        if plan["estimated_cost_usd"] > args.budget:
            raise SystemExit(f"The estimate exceeds --budget {args.budget}")
        spent = judge.grade(pending, journal, args.budget, args.workers)
        print(json.dumps(spent, indent=2), flush=True)
        if spent["stopped"]:
            raise SystemExit("The budget was reached before every answer was graded; run again with a new --budget")
    private = receipt(cfg)["private_modality_counts"]
    rows, result = judge.score(raw, cases, task, context, journal, cfg, args.raw_fallback, private)
    result["protocol"]["card_checked"] = checked
    served = Path(args.replies) / "public.json"
    if served.exists():  # what generated the replies: runner, versions, commit and file hashes
        meta = json.loads(served.read_text())
        result["replies"] = {k: meta[k] for k in ("vllm", "transformers", "torch", "gpu", "source", "files", "max_new_tokens")
                             if k in meta}
    if args.base:
        result["track2"] = dict(judge.track2(rows, result, evaluate.read(reports / f"{args.base}-judged-scores.jsonl"), cfg),
                                base=args.base)
    (reports / f"{args.name}-judged.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (reports / f"{args.name}-judged-scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    brief = {k: result[k] for k in ("n", "hits", "task", "metadata", "S", "track3")}
    brief.update(local_hits=result["local"]["hits"], track3_95=result["intervals_95_by_wording"]["track3"])
    if args.base:
        brief.update({k: result["track2"][k] for k in ("base_hits", "track2", "track2_95_by_wording")})
    print(json.dumps(brief, indent=2))
    for family, row in result["families"].items():
        print(f"{family:16} n {row['n']:5} judged hits {row['hits']:4}  local hits {row['local_hits']:4}")


def cmd_release(cfg, args):
    from . import evaluate, public, release

    if args.action == "upload":
        return release.upload(cfg, args.folder, args.repo, args.send, args.public, args.verify)
    if args.action == "publish":
        if not args.verify:
            raise SystemExit("Name the commit that was evaluated: --verify <40-character commit>")
        return release.publish(cfg, args.folder, args.repo, args.verify, args.send)
    run = Path(args.run)
    manifest = json.loads((run / "export/manifest.json").read_text())
    raw = public.rows(cfg, args.cache)
    cases = public.cases(raw, cfg, args.cache, ALIASES)
    if args.action == "roots":
        served = run / "vllm" if (run / "vllm/public.json").exists() else None
        requests = public.requests(cases)
        release.roots(cfg, args.folder, manifest, run / "single", run / "public", args.team, args.track, raw, cases,
                      requests, args.runner, served)
    else:
        private = receipt(cfg)["private_modality_counts"]
        _, ours = evaluate.score(run / "public", raw, cases, cfg, private)
        _, stock = evaluate.score(Path(args.base), raw, cases, cfg, private)
        record = run / "record.json"
        seed = json.loads(record.read_text())["seed"] if record.is_file() else None
        print(json.dumps(release.card(cfg, args.folder, manifest, args.model_name, args.repo, ours, stock,
                                      args.code, seed=seed), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chrestomed", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="another configuration file; the default is the frozen one")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config").set_defaults(handler=cmd_config)

    p = sub.add_parser("panel")
    p.add_argument("action", choices=["verify", "collect", "exposure"])
    p.add_argument("--images", default="work/images", help="folder of image files named by SHA-256")
    p.add_argument("--from", dest="source", help="folder that holds prepared images, for collect")
    p.add_argument("--no-hash", action="store_true", help="check presence only")
    p.set_defaults(handler=cmd_panel)

    p = sub.add_parser("acquire")
    p.add_argument("action", choices=["status", "guide", "fetch"])
    p.add_argument("keys", nargs="*", help="source keys, or all")
    p.add_argument("--sources", default="work/sources", help="where the files of each source copy are")
    p.add_argument("--originals", default="work/originals", help="where the original items are written")
    p.add_argument("--remote", action="store_true", help="read downloadable files by byte range and keep no copy")
    p.add_argument("--drop-files", action="store_true", help="delete a downloaded file once its items are out")
    p.add_argument("--hash", action="store_true", help="with status: read every original item and check its SHA-256")
    p.set_defaults(handler=cmd_acquire)

    p = sub.add_parser("build")
    p.add_argument("keys", nargs="*", help="source keys, or all")
    p.add_argument("--originals", default="work/originals")
    p.add_argument("--images", default="work/images")
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(handler=cmd_build)

    p = sub.add_parser("cache")
    p.add_argument("action", choices=["push", "pull"])
    p.add_argument("--repo", help="owner/name of the private dataset repository; default: CHRESTOMED_CACHE")
    p.add_argument("--images", default="work/images")
    p.add_argument("--public", default="work/public", help="staged public requests: pushed when present, restored on pull")
    p.add_argument("--work", default="work/cache/prepared", help="where the packed files are written or downloaded")
    p.add_argument("--send", action="store_true", help="create the private repository and upload; default is a dry run")
    p.add_argument("--revision", help="commit of the cache to pull")
    p.add_argument("--public-only", action="store_true", help="pull: only the public requests, without the training images")
    p.set_defaults(handler=cmd_cache)

    p = sub.add_parser("public")
    p.add_argument("--out", default="work/public")
    p.add_argument("--cache", default="work/cache")
    p.set_defaults(handler=cmd_public)

    p = sub.add_parser("fetch")
    p.add_argument("--repo", help="a model repository instead of the pinned base model")
    p.add_argument("--revision", help="its full 40-character commit")
    p.set_defaults(handler=cmd_fetch)

    p = sub.add_parser("fit")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--images", default="work/images")
    p.add_argument("--out", default="work/runs")
    p.add_argument("--stop-after", type=int, help="trial: stop after this many updates of the full schedule")
    p.set_defaults(handler=cmd_fit)

    p = sub.add_parser("predict")
    p.add_argument("--adapter")
    p.add_argument("--folder")
    p.add_argument("--base", action="store_true")
    p.add_argument("--public", default="work/public")
    p.add_argument("--out", required=True)
    p.set_defaults(handler=cmd_predict)

    p = sub.add_parser("export")
    p.add_argument("action", choices=["merge", "package", "single", "defaults", "compare"])
    p.add_argument("--adapter")
    p.add_argument("--folder")
    p.add_argument("--report")
    p.add_argument("--out")
    p.add_argument("--public", default="work/public")
    p.add_argument("--only", help="JSON file {pass: [ids]} to finish a single-request run that was cut short")
    p.add_argument("--reference")
    p.add_argument("--other")
    p.set_defaults(handler=cmd_export)

    p = sub.add_parser("serve")
    p.add_argument("--folder", help="a packaged release folder")
    p.add_argument("--repo", help="a model repository on the Hub, served at --revision")
    p.add_argument("--revision", help="its full 40-character commit")
    p.add_argument("--base", action="store_true", help="the untouched base model at its pinned revision")
    p.add_argument("--public", default="work/public")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="only the first N questions, for a load check")
    p.set_defaults(handler=cmd_serve)

    p = sub.add_parser("run")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--images", default="work/images")
    p.add_argument("--public", default="work/public")
    p.add_argument("--out", default="work/runs", help="records, replies and the packaged release")
    p.add_argument("--store", help="where the adapter checkpoint and the merged folder are kept; default --out")
    p.add_argument("--single", action="store_true", help="also run the one-request-at-a-time check")
    p.add_argument("--stop-after", type=int, help="trial: stop after this many updates of the full schedule")
    p.set_defaults(handler=cmd_run)

    p = sub.add_parser("evaluate")
    p.add_argument("replies", nargs="?", help="folder with public-task.jsonl and public-context.jsonl")
    p.add_argument("--name", help="name of the report files")
    p.add_argument("--base", help="reply folder of the untouched base, for the Track 2 value")
    p.add_argument("--compare", nargs=2, metavar=("NAME", "OTHER"), help="paired difference of two scored checkpoints")
    p.add_argument("--reports", default="work/reports")
    p.add_argument("--cache", default="work/cache")
    p.set_defaults(handler=cmd_evaluate)

    p = sub.add_parser("embed")
    p.add_argument("--images", default="work/images")
    p.add_argument("--public", default="work/public")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="a trial on this many images of each set")
    p.add_argument("--batch", type=int, default=32)
    p.set_defaults(handler=cmd_embed)

    p = sub.add_parser("judge")
    p.add_argument("replies", help="folder with public-task.jsonl and public-context.jsonl")
    p.add_argument("--name", required=True, help="name of the report files")
    p.add_argument("--base", help="name of the judged report of the untouched base, for the Track 2 value")
    p.add_argument("--send", action="store_true", help="send the judge requests; default is a dry run")
    p.add_argument("--budget", type=float, default=10.0, help="most US dollars this call may spend on the judge")
    p.add_argument("--workers", type=int, default=8, help="judge requests in flight")
    p.add_argument("--raw-fallback", action="store_true", help="grade the raw reply when no JSON answer is found")
    p.add_argument("--store", default="work/judged", help="folder of the journal of grades, shared by all checkpoints")
    p.add_argument("--reports", default="work/reports")
    p.add_argument("--cache", default="work/cache")
    p.set_defaults(handler=cmd_judge)

    p = sub.add_parser("release")
    p.add_argument("action", choices=["roots", "card", "upload", "publish"])
    p.add_argument("folder", help="packaged release folder")
    p.add_argument("--run", help="run folder with export/, public/, single/ and optionally vllm/")
    p.add_argument("--team")
    p.add_argument("--track", type=int, choices=[2, 3])
    p.add_argument("--runner", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--model-name")
    p.add_argument("--repo", help="owner/name of the model repository")
    p.add_argument("--base", help="reply folder of the untouched base, for the card")
    p.add_argument("--code", help="URL of the code repository, for the card")
    p.add_argument("--send", action="store_true", help="create the repository and upload; default is a dry run")
    p.add_argument("--public", action="store_true", help="create the repository public instead of private")
    p.add_argument("--verify", metavar="COMMIT", help="compare an existing commit with the folder; the commit to publish")
    p.add_argument("--cache", default="work/cache")
    p.set_defaults(handler=cmd_release)

    args = parser.parse_args(argv)
    args.handler(load(args.config), args)


if __name__ == "__main__":
    main()
