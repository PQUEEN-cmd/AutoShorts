"""Low-cost experimental visual candidate proposals; no semantic humor classifier."""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VisualCandidate:
    start_s: float
    end_s: float
    event_s: float
    motion: float


def sampling_rate(mode: str) -> float:
    return {"eco": 0.5, "balanced": 1.0, "maximum": 2.0}.get(mode, 1.0)


def proposals(samples, duration: float, *, min_s: float, max_s: float, limit: int,
              occupied=(), words=()) -> list[VisualCandidate]:
    """Rank unusual frame changes; constant motion and static footage are not evidence of a joke."""
    if not math.isfinite(duration) or not 0 < min_s <= max_s or duration < min_s or limit <= 0:
        return []
    if len(samples) < 5:
        return []
    scores = np.asarray([v for _, v in samples], dtype=float)
    baseline = float(np.median(scores))
    mad = float(np.median(np.abs(scores - baseline)))
    threshold = max(0.10, baseline + max(0.05, 4 * mad))
    span = min(duration, max_s, max(min_s, 14.0))
    out = []
    for event, motion in sorted(samples, key=lambda x: (-x[1], x[0])):
        if motion < threshold:
            break
        start = max(0.0, min(event - span * 0.6, duration - span))
        end = start + span
        # Expand across any word intersecting either edge, without cutting a syllable.
        for w in words:
            if w["s"] < start < w["e"]:
                start = max(0.0, w["s"] - 0.05)
            if w["s"] < end < w["e"]:
                end = min(duration, w["e"] + 0.05)
        if end - start > max_s + 1e-6:
            continue
        if any(w["s"] < edge < w["e"] for w in words for edge in (start, end)):
            continue
        if any(max(start, a) < min(end, b) for a, b in [*occupied, *((c.start_s, c.end_s) for c in out)]):
            continue
        out.append(VisualCandidate(round(start, 3), round(end, 3), round(event, 3), round(motion, 5)))
        if len(out) >= limit:
            break
    return out


def scan(path: str | Path, duration: float, mode: str, *, check_cancel=lambda: None):
    """Read tiny grayscale proxy frames in bounded five-minute batches; original remains untouched."""
    from .media import ffmpeg_bin

    if not math.isfinite(duration) or duration <= 0:
        return []
    fps = sampling_rate(mode)
    width, height = 160, 90
    frame_bytes = width * height
    step = 300
    samples = []
    for offset in range(0, math.ceil(duration), step):
        check_cancel()
        length = min(step, duration - offset)
        if length <= 0:
            break
        result = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2",
             "-ss", str(offset), "-i", str(path), "-t", str(length), "-map", "0:v:0", "-an",
             "-filter_threads", "1", "-vf", f"fps={fps},scale={width}:{height}:flags=fast_bilinear,format=gray",
             "-pix_fmt", "gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=300, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if len(result.stdout) % frame_bytes:
            raise RuntimeError("Incomplete visual proxy frame")
        frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, frame_bytes)
        if not len(frames):
            raise RuntimeError("No visual proxy frames decoded")
        previous = frames[0].astype(np.int16)
        for i, frame in enumerate(frames[1:], 1):
            current = frame.astype(np.int16)
            motion = float(np.mean(np.abs(current - previous))) / 255.0
            samples.append((min(duration, offset + (i + 0.5) / fps), motion))
            previous = current
        check_cancel()
    return samples


def mine_visual(video, spoken, words, *, check_cancel=lambda: None):
    from . import settings
    from .db import session
    from .models import Moment

    keep = max(0, int(settings.get("moments_per_video")) - len(spoken))
    if not keep:
        return []
    mode = settings.get("performance_mode")
    limit = min(keep, 1 if mode == "eco" else 2)
    duration = float(video.duration_s)
    samples = scan(video.file_path, duration, mode, check_cancel=check_cancel)
    picks = proposals(samples, duration, min_s=float(settings.get("min_moment_s")),
                      max_s=float(settings.get("max_moment_s")), limit=limit,
                      occupied=[(m.start_s, m.end_s) for m in spoken], words=words)
    moments = []
    with session() as s:
        for pick in picks:
            title = "ช่วงน่าสนใจจากภาพ"
            m = Moment(video_id=video.id, start_s=pick.start_s, end_s=pick.end_s,
                       title=title, hooks=[{"text": "", "style": "bold_claim"}],
                       reason="Experimental visual motion outlier; humor not verified",
                       heuristic_score=round(pick.motion * 10, 3), final_score=4.0,
                       meta={"visual_candidate": True, "event_s": pick.event_s, "motion": pick.motion},
                       status="selected")
            s.add(m)
            moments.append(m)
        s.commit()
        for m in moments:
            s.refresh(m)
    return moments
