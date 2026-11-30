"""Local benchmarks for AI Comedy Studio. Run as a separate process with python -m autoshorts.benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
import wave
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from . import settings
from .db import engine, init_db
from .gaming import AI_COMEDY_VERSION
from .media import ffmpeg, ffmpeg_bin, load_wav_mono, probe, run, video_encoder_args
from .performance import PROFILES, gpu_stats


class PeakUsage:
    """Sample the process tree's RSS and each visible GPU's device-wide memory."""
    def __init__(self, gpus: list[dict]):
        self.process = psutil.Process()
        self.rss = 0
        self.vram: dict[int, int] = {}
        self.monitor_gpu = bool(gpus)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample_rss(self):
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.rss = max(self.rss, total)

    def sample(self):
        next_gpu = 0.0
        while not self.stop.is_set():
            self.sample_rss()
            if self.monitor_gpu and time.monotonic() >= next_gpu:
                for gpu in gpu_stats():
                    i = gpu["index"]
                    self.vram[i] = max(self.vram.get(i, 0), gpu["used_mib"])
                next_gpu = time.monotonic() + 1
            self.stop.wait(0.05)

    def measure(self, operation):
        self.sample_rss()
        self.thread.start()
        try:
            start = time.perf_counter()
            result = operation()
            seconds = time.perf_counter() - start
        finally:
            self.stop.set()
            self.thread.join()
        self.sample_rss()
        if sys.platform == "win32":
            peak_bytes = self.process.memory_info().peak_wset
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        return {"wall_s": seconds, "sampled_peak_tree_rss_mib": round(self.rss / 2**20, 1),
                "process_lifetime_peak_rss_mib": round(peak_bytes / 2**20, 1),
                "peak_device_used_mib": self.vram or None, **result}


def benchmark(args, work: Path) -> dict:
    source = args.media.resolve()
    info = probe(source)
    duration = min(args.seconds, info.duration - args.start)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("requested range is outside the source")
    gpus = gpu_stats()
    report = {"studio_version": AI_COMEDY_VERSION, "stage": args.stage, "system": platform.platform(),
              "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
              "logical_cpus": psutil.cpu_count(),
              "ram_mib": round(psutil.virtual_memory().total / 2**20), "gpus": gpus,
              "ffmpeg": run([ffmpeg_bin(), "-version"]).stdout.splitlines()[0],
              "media": source.name, "source_bytes": source.stat().st_size, "source": asdict(info),
              "start_s": args.start, "duration_s": duration, "runs": []}
    if args.stage == "master":
        from .models import Moment, Video
        from .render.compositor import build_master

        if duration < 1 / 30:
            raise ValueError("master requires at least one frame at 30 fps")
        if not info.width or not info.height:
            raise ValueError("master requires a video stream")
        settings.set("encoder", args.encoder)
        report["encoder_requested"] = args.encoder
        report["encoder_selected"] = video_encoder_args(args.encoder, "24M")[1]
        video = Video(id=1, source_id=1, external_id="benchmark", file_path=str(source))
        moment = Moment(id=1, video_id=1, start_s=args.start, end_s=args.start + duration)

        def operation():
            master = build_master(video, moment, "fit", args.start, args.start + duration, lambda *_: None)
            return {"layout": master.track[0][1], "encoded_bytes": Path(master.path).stat().st_size}
    else:
        if not info.has_audio:
            raise ValueError("audio and whisper stages require an audio stream")
        wav = work / "input.wav"
        ffmpeg("-ss", str(args.start), "-i", str(source), "-t", str(duration), "-vn", "-ac", "1",
               "-ar", "16000", "-c:a", "pcm_s16le", str(wav))
        with wave.open(str(wav), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        if duration <= 0:
            raise ValueError("the selected range contains no audio samples")
        report["duration_s"] = duration
        if args.stage == "audio":
            from .understand.signals import energy_curve

            def operation():
                pcm, sr = load_wav_mono(wav)
                return {"energy_bins": len(energy_curve(pcm, sr))}
        else:
            from .understand.transcribe import transcribe

            settings.set("whisper_model", str(args.model_dir.resolve()))
            settings.set("performance_mode", args.profile)
            report.update(profile=args.profile, model=args.model_dir.resolve().name, language="th")

            def operation():
                result = transcribe(wav, work / "transcript.json", language="th")
                return {"word_count": len(result["words"]), **result["inference"]}

    for _ in range(args.repeat):
        measurement = PeakUsage(gpus).measure(operation)
        measurement["wall_s_per_source_s"] = measurement["wall_s"] / duration
        report["runs"].append(measurement)
    report["median_wall_s"] = statistics.median(r["wall_s"] for r in report["runs"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"AI Comedy Studio {AI_COMEDY_VERSION}")
    parser.add_argument("media", type=Path)
    parser.add_argument("--stage", choices=("master", "audio", "whisper"), default="master")
    parser.add_argument("--start", type=float, default=0, help="start time in seconds")
    parser.add_argument("--seconds", type=float, default=10, help="source seconds per run")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--encoder", choices=("auto", "nvenc", "x264", "qsv", "amf", "videotoolbox"), default="auto")
    parser.add_argument("--profile", choices=PROFILES, default="balanced", help="Whisper resource profile")
    parser.add_argument("--model-dir", type=Path, help="installed Whisper model directory for the host backend")
    parser.add_argument("--output", type=Path, help="save UTF-8 JSON to a new file")
    args = parser.parse_args()
    if not args.media.is_file() or args.repeat < 1:
        parser.error("provide an existing media file and a positive repeat count")
    if not math.isfinite(args.start) or not math.isfinite(args.seconds) or args.start < 0 or args.seconds <= 0:
        parser.error("start and seconds must be finite, with start >= 0 and seconds > 0")
    if args.stage == "whisper" and (not args.model_dir or not args.model_dir.is_dir()):
        parser.error("whisper requires an installed local model via --model-dir")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new file in an existing directory")

    with TemporaryDirectory(prefix="ai-comedy-bench-") as home:
        os.environ["AUTOSHORTS_HOME"] = home
        # Resolve model files only from disk, including optional tokenizer files.
        os.environ["HF_HUB_OFFLINE"] = "1"
        init_db()
        try:
            report = benchmark(args, Path(home))
        finally:
            engine().dispose()
    payload = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False)
    if args.output:
        # Exclusive creation also protects simultaneous invocations using the same report name.
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
