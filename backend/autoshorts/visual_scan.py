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
    # Priority for human review. Semantic comedy scoring is reserved for separate evidence.
    review_priority: float = 0


def sampling_rate(mode: str) -> float:
    return {"eco": 0.5, "balanced": 1.0, "maximum": 2.0}.get(mode, 1.0)


def proposals(samples, duration: float, *, min_s: float, max_s: float, limit: int,
              occupied=(), words=()) -> list[VisualCandidate]:
    """Rank unusual frame changes; constant motion and static footage are not evidence of a joke."""
    if not math.isfinite(duration) or not 0 < min_s <= max_s or duration < min_s or limit <= 0:
        return []
    if len(samples) < 2:
        return []
    scores = np.asarray([v for _, v in samples], dtype=float)
    unusual = []
    for i, sample in enumerate(samples):
        nearby = scores[max(0, i - 15):i + 16]
        baseline = float(np.median(nearby))
        mad = float(np.median(np.abs(nearby - baseline)))
        if sample[1] >= max(0.06, baseline + max(0.035, 4 * mad)):
            unusual.append(sample)
    span = min(duration, max_s, max(min_s, 14.0))
    out = []
    for event, motion in sorted(unusual, key=lambda x: (-x[1], x[0])):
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


def local_motion(previous, current, track):
    # Ignore perimeter HUD, large flashes/camera cuts and sub-compression-level flicker.
    delta = np.abs(current - previous)[8:-8, 10:-10]
    active = delta > 16
    area = float(active.mean())
    if not 0.004 <= area <= 0.55:
        return 0.0, None
    center = None
    if track:
        y, x = np.nonzero(active)
        center = (float(x.mean() / delta.shape[1]), float(y.mean() / delta.shape[0]))
    return float(delta[active].mean()) / 255 * math.sqrt(area), center


def scan(path: str | Path, duration: float, mode: str, *, check_cancel=lambda: None,
         start_s=0.0, end_s=None, fps=None, track=False):
    """Decode the whole coarse stream or a bounded refinement window from the original."""
    from .media import ffmpeg_bin

    end_s = min(duration, end_s if end_s is not None else duration)
    if not math.isfinite(end_s) or end_s <= start_s:
        return []
    fps = fps or sampling_rate(mode)
    width, height = 160, 90
    frame_bytes = width * height
    step = 60
    previous = None
    samples = []
    for relative in range(0, math.ceil(end_s - start_s), step):
        offset = start_s + relative
        check_cancel()
        length = min(step, end_s - offset)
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
            if length < 1 / fps:
                continue
            raise RuntimeError("No visual proxy frames decoded")
        for i, frame in enumerate(frames):
            current = frame.reshape(height, width).astype(np.int16)
            if previous is not None:
                motion, center = local_motion(previous, current, track)
                ts = min(end_s, offset + (i + 0.5) / fps)
                samples.append((ts, motion, center) if track else (ts, motion))
            previous = current
        check_cancel()
    return samples


def changes_direction(active):
    # Look for a pivot in the locus of changed pixels, ignoring sub-tile jitter.
    points = np.asarray([center for _, _, center in active])
    for pivot in points[1:-1]:
        entering, leaving = pivot - points[0], points[-1] - pivot
        a, b = np.linalg.norm(entering), np.linalg.norm(leaving)
        if min(a, b) >= 0.045 and np.dot(entering, leaving) <= 0.4 * a * b:
            return True
    return False


def refine(samples, duration, words, max_s):
    """Require a localized burst with quiet setup and aftermath; a single cut is insufficient."""
    best = None
    active = []
    last_active = None
    quiet_before = False
    for i, (ts, motion, center) in enumerate(samples):
        if motion >= 0.04:
            if not active:
                quiet_before = i >= 2 and max(v for _, v, _ in samples[i - 2:i]) < 0.04
            active.append((ts, motion, center))
            last_active = ts
            continue
        if not active or ts - last_active < 0.5:
            continue
        first, last = active[0][0], active[-1][0]
        if quiet_before and len(active) >= 3 and 0.5 <= last - first <= 6 and max_s >= 5 and changes_direction(active):
            span = min(duration, max_s, max(5, last - first + 5))
            start = max(0, min(first - (span - (last - first)) * 0.55, duration - span))
            end = start + span
            for w in words:
                if w["s"] < start < w["e"]:
                    start = max(0, w["s"] - 0.05)
                if w["s"] < end < w["e"]:
                    end = min(duration, w["e"] + 0.05)
            peak = max(v for _, v, _ in active)
            priority = round(5 + min(2, len(active) / 6) + min(1, peak), 3)
            splits_word = any(w["s"] < edge < w["e"] for w in words for edge in (start, end))
            if not splits_word and end - start <= max_s and (best is None or priority > best.review_priority):
                best = VisualCandidate(round(start, 3), round(end, 3), round((first + last) / 2, 3),
                                       round(peak, 5), priority)
        active = []
    return best


def mine_visual(video, words, *, check_cancel=lambda: None):
    from . import settings
    from .models import Moment

    mode = settings.get("performance_mode")
    limit = 1 if mode == "eco" else 2
    duration = float(video.duration_s)
    max_s = min(15, float(settings.get("max_moment_s")))
    if min(duration, max_s) < 5:
        return []
    samples = scan(video.file_path, duration, mode, check_cancel=check_cancel)
    windows = proposals(samples, duration, min_s=5, max_s=max_s, limit=limit * 3)
    regions = [(w.start_s, w.end_s) for w in windows]
    # One quiet window covers brief events that fall between coarse frames.
    quiet = [(t, v) for t, v in samples if not any(a - 4 < t < b + 4 for a, b in regions)]
    if quiet or not regions:
        t = min(quiet, key=lambda s: (s[1], abs(s[0] - duration / 2)))[0] if quiet else duration / 2
        start = max(0, min(t - 7, duration - 14))
        regions.append((start, min(duration, start + 14)))
    picks = []
    for a, b in regions:
        dense = scan(video.file_path, duration, mode, check_cancel=check_cancel, start_s=a, end_s=b, fps=4, track=True)
        pick = refine(dense, duration, words, max_s)
        if pick:
            picks.append(pick)
    moments = []
    for pick in sorted(picks, key=lambda p: -p.review_priority):
        if any(m.start_s < pick.end_s and m.end_s > pick.start_s for m in moments):
            continue
        moments.append(Moment(video_id=video.id, start_s=pick.start_s, end_s=pick.end_s,
                              title="ช่วงน่าสนใจจากภาพ", hooks=[{"text": "", "style": "bold_claim"}],
                              reason="Localized direction change between quiet intervals; owner review required",
                              final_score=pick.review_priority,
                              meta={"visual_candidate": True, "analysis_kind": "detection",
                                    "event_s": pick.event_s, "visual_anomaly": pick.motion,
                                    "review_priority": pick.review_priority, "comedy_score": None},
                              status="selected"))
        if len(moments) >= limit:
            break
    return moments


def select_moments(candidates, limit):
    selected = []
    for candidate in sorted(candidates, key=lambda m: -m.final_score):
        if len(selected) >= limit:
            break
        if any((candidate.meta.get("visual_candidate") or m.meta.get("visual_candidate"))
               and candidate.start_s < m.end_s and candidate.end_s > m.start_s for m in selected):
            continue
        selected.append(candidate)
    return selected
