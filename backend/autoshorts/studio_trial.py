"""Compare gaming profiles on the same local footage with the production job handlers."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import tempfile
import time
from dataclasses import asdict
from pathlib import Path


def run_profile(source: Path, model: Path, mode: str, folder: Path, context: str, *, selection_only: bool = False,
                visual_scan: bool = False, render_mode: str = "batch"):
    # A fresh spawned process and database isolate caches, profiles, queues and owner reviews.
    with tempfile.TemporaryDirectory(prefix="studio-", dir=folder) as home:
        os.environ.update(AUTOSHORTS_HOME=home, HF_HUB_OFFLINE="1")
        import psutil
        from sqlmodel import col, select

        from . import llm, settings
        from .db import engine, init_db, save, session
        from .gaming import AI_COMEDY_VERSION
        from .jobs import queue
        from .media import ffmpeg_bin, probe, run
        from .models import Clip, Job, Moment, Source, Video
        from .performance import gpu_stats
        from .studio_metrics import report

        init_db()
        result = {"studio_version": AI_COMEDY_VERSION, "profile": mode, "platform": platform.platform(),
                  "cpu": platform.processor(), "ram_mib": round(psutil.virtual_memory().total / 2**20),
                  "python": platform.python_version(), "ffmpeg": run([ffmpeg_bin(), "-version"]).stdout.splitlines()[0],
                  "gpus": gpu_stats(), "model_dir": model.name,
                  "load_context": context, "source": asdict(probe(source)), "status": "interrupted"}
        try:
            settings.update({"performance_mode": mode, "whisper_model": str(model),
                             "llm_backend": "server", "llm_server_url": "http://127.0.0.1:11434/v1",
                             "auto_schedule_on_approve": False, "visual_scan_enabled": visual_scan})
            result["visual_scan_enabled"] = visual_scan
            result["render_mode"] = render_mode
            result["llm_available_at_start"] = llm.available()
            src = save(Source(name="Gaming profile trial", kind="direct_url", url=str(source), niche="gaming",
                              rights_type="own", language="th", watch=False, auto_ingest=False, auto_publish=False))
            vid = save(Video(source_id=src.id, external_id="profile-trial", url=str(source),
                             title=source.stem, status="queued", render_mode=render_mode))
            start = time.perf_counter()
            queue.enqueue("process_video", {"video_id": vid.id})
            while job := queue.claim("heavy"):
                queue.run_one(job)
                with session() as s:
                    state = s.get(Job, job.id)
                    if state.status != "done":
                        result["job_error"] = state.error or state.status
                        break
                if selection_only:
                    # The process_video job has finished mining. Its render jobs stay in this disposable database.
                    break
            result["wall_s"] = time.perf_counter() - start
            with session() as s:
                video = s.get(Video, vid.id)
                result.update(status=video.status, message=video.error, performance=report(vid.id, s))
                clips = s.exec(select(Clip).where(Clip.video_id == vid.id)).all()
                result["variants"] = [{"id": c.id, "variant": c.variant, "status": c.status,
                                       "moment_id": c.moment_id, "source_start_s": c.start_s,
                                       "source_end_s": c.end_s} for c in clips]
                if selection_only:
                    top = s.exec(select(Moment).where(Moment.video_id == vid.id)
                                 .order_by(col(Moment.final_score).desc(), Moment.id).limit(5)).all()
                    result["top_five"] = [{"start_s": m.start_s, "end_s": m.end_s, "score": m.final_score} for m in top]
                if video.transcript_path:
                    data = json.loads(Path(video.transcript_path).read_text(encoding="utf-8"))
                    result["inference"] = data.get("inference")
                    if not selection_only:
                        result["words"] = [{k: w[k] for k in ("w", "s", "e")} for w in data["words"]]
        except Exception as exc:
            result["job_error"] = str(exc)
            raise
        finally:
            (folder / f"{mode}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            engine().dispose()
        complete = {"ready", "skipped", "rendering"} if selection_only else {"ready", "skipped"}
        if result.get("job_error") or result["status"] not in complete:
            raise RuntimeError(f"{mode} trial incomplete; inspect {mode}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new directory for local reports")
    parser.add_argument("--profile", choices=["both", "eco", "balanced"], default="both")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--visual-scan", action="store_true", help="enable experimental visual proposals")
    parser.add_argument("--render-mode", choices=["batch", "manual"], default="batch",
                        help="measure time to the first reviewable draft or source preview")
    parser.add_argument("--context", default="", help="e.g. OBS recording, game open, or idle")
    args = parser.parse_args()
    from .media import ffmpeg, probe

    source, model, folder = args.media.resolve(), args.model_dir.resolve(), args.output.resolve()
    if not source.is_file() or not model.is_dir() or folder.exists():
        parser.error("supply local media, an installed model directory, and a new output directory")
    if not all(math.isfinite(v) for v in (args.start, args.seconds)) or args.start < 0 or args.seconds <= 0:
        parser.error("invalid source range")
    media = probe(source)
    if not media.width or args.start >= media.duration:
        parser.error("a video range is required")
    folder.mkdir(parents=True)
    modes = ["eco", "balanced"] if args.profile == "both" else [args.profile]
    failures = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        sample = source
        if args.start or args.seconds < media.duration:
            sample = Path(temp) / "sample.mkv"
            ffmpeg("-ss", str(args.start), "-i", str(source), "-t", str(args.seconds),
                   "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", str(sample))
        manifest = {"source_name": source.name, "source_bytes": source.stat().st_size,
                    "owner_checks": [{"scene": scene, "sample_time_s": None, "expected_thai": "",
                                      "eco_error": None, "balanced_error": None, "timing_notes": ""}
                                     for scene in ("normal speech", "overlapping voices", "loud game audio")],
                    "render_mode": args.render_mode, "requested_start_s": args.start, "requested_duration_s": args.seconds,
                    "tested_media": asdict(probe(sample)), "profiles": modes}
        (folder / "comparison.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        for mode in modes:
            process = mp.get_context("spawn").Process(target=run_profile, args=(sample, model, mode, folder, args.context),
                                                           kwargs={"visual_scan": args.visual_scan, "render_mode": args.render_mode})
            process.start()
            process.join()
            if process.exitcode:
                failures.append(mode)
    comparison = {}
    for mode in modes:
        path = folder / f"{mode}.json"
        if not path.is_file():
            comparison[mode] = {"status": "missing_report"}
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        perf = data.get("performance", {})
        stages = perf.get("stages", [])
        variants = [r for r in stages if r["stage"] == "variant"]
        asr = [r for r in stages if r["stage"] == "asr"]
        comparison[mode] = {
            "status": data["status"], "error": data.get("job_error"), "wall_s": data.get("wall_s"),
            "asr_s": sum(r["wall_s"] for r in asr) if asr else None,
            "sampled_peak_tree_rss_mib": max((r["details"]["sampled_tree_rss_mib"] for r in stages
                                              if r["details"].get("sampled_tree_rss_mib") is not None), default=None),
            "asr_execution": data.get("inference"), "first_review_s": perf.get("first_review_s"),
            "first_preview_ready_s": perf.get("first_preview_ready_s"),
            "all_review_s": perf.get("all_review_s"), "variants": len(data.get("variants", [])),
            "encoders": sorted({v["details"]["encoder"] for v in variants if v["details"].get("encoder")}),
            "sampled_peak_device_used_mib": {
                str(g["index"]): max((r["details"]["sampled_device_used_mib"][str(g["index"])] for r in stages
                                      if str(g["index"]) in (r["details"].get("sampled_device_used_mib") or {})),
                                     default=None) for g in data["gpus"]},
        }
    manifest["results"] = comparison
    (folder / "comparison.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        parser.exit(1, f"Incomplete profiles: {', '.join(failures)}. Reports: {folder}\n")
    print(folder)


if __name__ == "__main__":
    main()
