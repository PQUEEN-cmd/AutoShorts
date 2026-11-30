"""Blind owner-labelled benchmark for Thai gaming moment selection, run entirely on local footage."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from datetime import date
from pathlib import Path

FIELDS = ("start_s", "end_s", "kind", "note")
KINDS = ("spoken", "visual", "silent", "mixed")
TOP_K = 5
MIN_IOU = 0.5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    from .media import atomic_output

    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def initialize(folder, recordings):
    from .media import probe

    if folder.exists():
        raise ValueError(f"Choose a new dataset folder: {folder}")
    items = sorted((date.fromisoformat(day).isoformat(), Path(raw).resolve()) for day, raw in recordings)
    if len(items) != 3 or len({day for day, _ in items}) != 3:
        raise ValueError("Supply three recordings from three different recording dates")
    manifest = []
    for day, path in items:
        info = probe(path)
        if not info.width or not math.isfinite(info.duration) or info.duration <= 0:
            raise ValueError(f"Expected a video with known duration: {path}")
        manifest.append(dict(day=day, path=str(path), sha256=digest(path), duration_s=info.duration,
                             split="holdout" if day == items[-1][0] else "dev"))
    if len({r["sha256"] for r in manifest}) != 3:
        raise ValueError("Two recordings have identical contents")
    folder.mkdir(parents=True)
    write_json(folder / "media.json", manifest)
    for day, _ in items:
        with (folder / f"{day}.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            csv.writer(stream).writerow(FIELDS)


def read_jokes(path, duration):
    annotations, spans = [], set()
    empty = False
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path.name}: expected columns {', '.join(FIELDS)}")
        for row in reader:
            if None in row:
                raise ValueError(f"{path.name}:{reader.line_num}: extra columns")
            start, end, kind, note = ((row[name] or "").strip() for name in FIELDS)
            if not any((start, end, kind, note)):
                continue
            if kind == "none" and not start and not end and not empty and not annotations:
                empty = True
                continue
            if empty or kind not in KINDS:
                raise ValueError(f"{path.name}:{reader.line_num}: expected {', '.join(KINDS)} or one none row")
            try:
                lo, hi = float(start), float(end)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{reader.line_num}: enter start and end in seconds") from exc
            if not 0 <= lo < hi <= duration or (lo, hi) in spans:
                raise ValueError(f"{path.name}:{reader.line_num}: invalid or repeated interval")
            spans.add((lo, hi))
            annotations.append(dict(start_s=lo, end_s=hi, kind=kind, note=note))
    if not annotations and not empty:
        raise ValueError(f"{path.name}: unfinished sheet; enter jokes or explicitly mark none")
    return sorted(annotations, key=lambda j: (j["start_s"], j["end_s"]))


def seal(folder):
    gold = []
    for item in read_json(folder / "media.json"):
        jokes = read_jokes(folder / f"{item['day']}.csv", item["duration_s"])
        gold.append({k: v for k, v in item.items() if k != "path"} | {"jokes": jokes})
    lock = {"recordings": gold, "dataset_sha256": fingerprint(gold)}
    # Exclusive creation prevents a second session from silently replacing the original labels.
    with (folder / "reference.json").open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, ensure_ascii=False)
    return lock["dataset_sha256"]


def overlap(a, b):
    intersection = max(0, min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"]))
    return intersection / (a["end_s"] - a["start_s"] + b["end_s"] - b["start_s"] - intersection)


def score(jokes, ranked):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    picks = ranked[:TOP_K]
    matches = {}
    if jokes and picks:
        ious = np.array([[overlap(j, p) for p in picks] for j in jokes])
        # One extra match must outweigh every possible improvement in overlap across the top five.
        weights = np.where(ious >= MIN_IOU, TOP_K + 1 + ious, 0)
        rows, cols = linear_sum_assignment(weights, maximize=True)
        matches = {int(i): (int(k), float(ious[i, k])) for i, k in zip(rows, cols, strict=True) if weights[i, k]}
    details = []
    for i, joke in enumerate(jokes):
        row = {**joke, "result": "miss", "rank": None, "iou": None,
               "ai_start_s": None, "ai_end_s": None, "start_delta_s": None, "end_delta_s": None}
        if i in matches:
            k, iou = matches[i]
            p = picks[k]
            row.update(result="hit", rank=k + 1, iou=round(iou, 4), ai_start_s=p["start_s"], ai_end_s=p["end_s"],
                       start_delta_s=round(p["start_s"] - joke["start_s"], 3),
                       end_delta_s=round(p["end_s"] - joke["end_s"], 3))
        details.append(row)
    used = {k for k, _ in matches.values()}
    return {"hits": len(used), "labelled": len(jokes), "returned": len(picks), "details": details,
            "unmatched_ai": [dict(rank=k + 1, **p) for k, p in enumerate(picks) if k not in used]}


def run_split(folder, output, model, profile, split, visual_scan=False):
    from .studio_trial import run_profile

    lock = read_json(folder / "reference.json")
    if fingerprint(lock["recordings"]) != lock["dataset_sha256"]:
        raise ValueError("The sealed reference has changed")
    if not model.is_dir():
        raise ValueError(f"Missing local Whisper model directory: {model}")
    paths = {r["day"]: Path(r["path"]) for r in read_json(folder / "media.json")}
    items = [r for r in lock["recordings"] if r["split"] == split]
    if len(items) != (2 if split == "dev" else 1):
        raise ValueError("Invalid recording split")
    if output.exists():
        raise ValueError(f"Choose a new run directory: {output}")
    for item in items:
        if digest(paths[item["day"]]) != item["sha256"]:
            raise ValueError(f"Source content changed: {item['day']}")
    output.mkdir(parents=True)
    results = []
    for item in items:
        day = item["day"]
        dest = output / day
        dest.mkdir()
        worker = mp.get_context("spawn").Process(target=run_profile,
            args=(paths[day], model.resolve(), profile, dest, "owner joke benchmark"), kwargs={"selection_only": True, "visual_scan": visual_scan})
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise RuntimeError(f"{day}: selection failed; inspect {dest}. No split score was issued.")
        trial = read_json(dest / f"{profile}.json")
        if trial.get("visual_scan_enabled") is not visual_scan:
            raise ValueError(f"{day}: worker ran a different visual scan setting")
        result = score(item["jokes"], trial["top_five"])
        stages = [s["details"] for s in trial["performance"]["stages"]]
        rss = [s["sampled_tree_rss_mib"] for s in stages if s.get("sampled_tree_rss_mib") is not None]
        gpu = [v for s in stages for v in (s.get("sampled_device_used_mib") or {}).values()]
        results.append({"day": day, "pipeline_status": trial["status"], "message": trial.get("message"),
                        "source_duration_s": item["duration_s"], "wall_s": trial["wall_s"],
                        "sampled_peak_tree_rss_mib": max(rss, default=None),
                        "sampled_peak_device_used_mib": max(gpu, default=None), **result})
    hits, total = sum(r["hits"] for r in results), sum(r["labelled"] for r in results)
    by_kind = {}
    details = [{"day": r["day"], **row} for r in results for row in r["details"]]
    for kind in KINDS:
        group = [d for d in details if d["kind"] == kind]
        by_kind[kind] = {"hits": sum(d["result"] == "hit" for d in group), "labelled": len(group)}
    negatives = [r for r in results if not r["labelled"]]
    negative_seconds = sum(r["source_duration_s"] for r in negatives)
    false_positives = sum(r["returned"] for r in negatives)
    report = {"dataset_sha256": lock["dataset_sha256"], "studio_version": trial["studio_version"],
              "model": model.name, "profile": profile, "visual_scan_enabled": visual_scan, "split": split, "top_k": TOP_K, "min_iou": MIN_IOU,
              "hits": hits, "labelled": total, "recall_at_5": hits / total if total else None,
              "wall_s": sum(r["wall_s"] for r in results),
              "false_positives_on_negative_files": false_positives, "negative_seconds": negative_seconds,
              "fp_per_negative_hour": false_positives * 3600 / negative_seconds if negative_seconds else None,
              "by_kind": by_kind, "recordings": results}
    fields = ["day", *FIELDS, "result", "rank", "iou", "ai_start_s", "ai_end_s", "start_delta_s", "end_delta_s"]
    with (output / "jokes.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(details)
    write_json(output / "score.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init", help="prepare blank CSV sheets before seeing AI results")
    init.add_argument("--recording", action="append", nargs=2, metavar=("DATE", "VIDEO"), required=True)
    freeze = sub.add_parser("seal", help="freeze the owner's completed sheets before running the AI")
    trial = sub.add_parser("run", help="evaluate two development recordings, or explicitly open the holdout")
    for cmd in (init, freeze, trial):
        cmd.add_argument("dataset", type=Path)
    trial.add_argument("--split", choices=("dev", "holdout"), default="dev")
    trial.add_argument("--model-dir", type=Path, required=True)
    trial.add_argument("--profile", choices=("eco", "balanced"), default="eco")
    trial.add_argument("--visual-scan", action="store_true")
    trial.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "init":
            initialize(args.dataset, args.recording)
            print(f"Fill the three dated CSV sheets in {args.dataset}")
        elif args.action == "seal":
            print(f"Sealed dataset {seal(args.dataset)}")
        else:
            report = run_split(args.dataset, args.output, args.model_dir, args.profile, args.split, args.visual_scan)
            print(f"{args.split}: {report['hits']}/{report['labelled']} labelled jokes matched. See {args.output}")
    except (OSError, ValueError, csv.Error, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
