"""Paired local trial of the production fit-draft compositor and final Thai text burn."""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from . import settings
from .db import save
from .media import ffmpeg, ffprobe_bin, run
from .models import Moment, Source, Video
from .performance import PeakUsage
from .render.burn import burn
from .render.compositor import RenderSpec, render


def _inspect(path: Path) -> tuple[dict, list[str], str]:
    data = json.loads(run([ffprobe_bin(), "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,avg_frame_rate,channels,channel_layout,sample_rate,duration",
                          "-of", "json", str(path)]).stdout)
    pts = json.loads(run([ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_frames",
                          "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)]).stdout)
    pcm = ffmpeg("-v", "error", "-i", str(path), "-map", "0:a:0", "-c:a", "pcm_s32le",
                 "-f", "hash", "-hash", "sha256", "-").stdout.strip()
    return data, [f["best_effort_timestamp_time"] for f in pts["frames"]], pcm


def compare_media(reference: Path, candidate: Path, expected_frames: int) -> dict:
    a, at, apcm = _inspect(reference)
    b, bt, bpcm = _inspect(candidate)
    result = ffmpeg("-i", str(reference), "-i", str(candidate), "-filter_complex",
                    "[0:v:0][1:v:0]ssim=shortest=1", "-an", "-f", "null", "-")
    score = re.search(r"All:([0-9.]+)", result.stderr)
    return {"reference_streams": a["streams"], "candidate_streams": b["streams"],
            "reference_frames": len(at), "candidate_frames": len(bt),
            "frame_times_match": at == bt and len(at) == expected_frames,
            "stream_properties_match": a == b, "decoded_audio_match": apcm == bpcm,
            "ssim": float(score[1]) if score else None}


def compare_render(source: Path, info, start: float, duration: float, repeat: int, encoder: str, work: Path, gpus) -> dict:
    if duration < 1 or not info.width or info.width / info.height <= 9 / 16 + 0.02:
        raise ValueError("render trial needs at least one second of landscape or square video")
    settings.update({"encoder": encoder, "music_enabled": False, "ai_broll": 0})
    src = save(Source(name="Render trial", niche="gaming", language="th", auto_publish=False))
    transcript = work / "trial-transcript.json"
    words = [{"w": "เมื่อกี้", "s": start + duration * 0.2, "e": start + duration * 0.4},
             {"w": "ใครกดปุ่มนี้?", "s": start + duration * 0.4, "e": start + duration * 0.7}]
    transcript.write_text(json.dumps({"duration": info.duration, "words": words}, ensure_ascii=False), encoding="utf-8")
    video = save(Video(source_id=src.id, external_id="paired-render", file_path=str(source), duration_s=info.duration,
                       transcript_path=str(transcript), language="th"))
    routes = ("reference", "ffmpeg_fit")
    moments = {name: save(Moment(video_id=video.id, start_s=start, end_s=start + duration,
                                 meta={"visual_candidate": True, "source_game_audio": True})) for name in routes}
    timings = []
    checks = []
    for pair in range(repeat):
        plans = {}
        for name in (routes if pair % 2 == 0 else routes[::-1]):
            settings.set("ffmpeg_fit_draft", name == "ffmpeg_fit")
            base, final = work / f"{name}-base.mp4", work / f"{name}.mp4"

            def operation(name=name, base=base, final=final, plans=plans):
                stats = render(video, src, moments[name], RenderSpec("ใครกดปุ่มนี้?", preset="clean"), base, burn=False)
                began = time.perf_counter()
                finish = {}
                burn(base, stats["overlay"], stats["words"], None, final, timing=finish)
                plans[name] = {k: stats[k] for k in ("frames", "edl", "words", "boundaries", "sfx_events", "overlay")}
                return {"actual_route": stats["assembly_path"], "graph_warning": stats["assembly_warning"],
                        "master_cached": stats["master_cached"], "draft_s": stats["render_seconds"],
                        "draft_encoder": stats["encoder"], "final_encoder": finish["encoder"],
                        "stage_seconds": {**stats["stage_seconds"], "burn": round(time.perf_counter() - began, 4)}}

            timings.append({"pair": pair + 1, "requested_route": name, **PeakUsage(gpus).measure(operation)})
        checks.append({"pair": pair + 1, "plan_match": plans["reference"] == plans["ffmpeg_fit"],
                       **compare_media(work / "reference.mp4", work / "ffmpeg_fit.mp4", plans["reference"]["frames"])})
    medians = {name: statistics.median(row["wall_s"] for row in timings if row["requested_route"] == name)
               for name in routes}
    measured = all(row["actual_route"] == row["requested_route"] for row in timings)
    same_encoders = all(len({(r["draft_encoder"], r["final_encoder"]) for r in timings if r["pair"] == pair}) == 1
                        for pair in range(1, repeat + 1))
    quality = all(c["plan_match"] and c["frame_times_match"] and c["stream_properties_match"] and
                  c["decoded_audio_match"] and c["ssim"] is not None and c["ssim"] >= 0.99 for c in checks)
    reduction = 100 * (1 - medians["ffmpeg_fit"] / medians["reference"]) if measured and same_encoders else None
    return {"encoder_requested": encoder, "runs": timings, "comparison": checks, "median_wall_s": medians,
            "measured_graph": measured, "quality_checks_pass": quality, "wall_reduction_pct": reduction,
            "same_encoders": same_encoders, "met_trial_target": reduction is not None and quality and reduction >= 30}
