"""Timing and review evidence for local gaming runs."""
from __future__ import annotations

import shutil
import time
from contextlib import contextmanager
from datetime import UTC

from sqlmodel import Session, select

from . import logs
from .db import save
from .models import StageTiming, utcnow
from .performance import PeakUsage

log = logs.get("studio.metrics")


@contextmanager
def stage(ctx, video_id, name, *, enabled=True, sample=False, run_id=None):
    """Write one observation per attempt, without turning telemetry failures into job failures."""
    job = getattr(ctx, "job", None)
    if run_id is None and job is not None:
        run_id = job.id if job.kind == "process_video" else job.payload.get("studio_run_id")
    details = {}
    if not enabled or job is None or not run_id:
        yield details
        return
    sampler = None
    if sample:
        try:
            sampler = PeakUsage(bool(shutil.which("nvidia-smi")), interval=0.25)
            sampler.sample_rss()
            sampler.thread.start()
        except Exception:
            log.debug("resource sampling unavailable", exc_info=True)
            sampler = None
    start = time.perf_counter()
    outcome = "interrupted"
    try:
        yield details
        outcome = "done"
    finally:
        end, wall = utcnow(), time.perf_counter() - start
        try:
            if sampler:
                sampler.stop.set()
                sampler.thread.join()
                sampler.sample_rss()
                details["sampled_tree_cpu_s"] = round(sampler.cpu_seconds, 3)
                details["sampled_tree_rss_mib"] = round(sampler.rss / 2**20, 1) if sampler.rss else None
                details["sampled_device_used_mib"] = sampler.vram or None
            wait = None
            if job.started_at and job.run_after:
                wait = max(0, (job.started_at.replace(tzinfo=UTC) - job.run_after.replace(tzinfo=UTC)).total_seconds())
            save(StageTiming(video_id=video_id, run_id=run_id, job_id=job.id, attempt=job.attempts,
                             stage=name, enqueued_at=job.created_at, queue_wait_s=wait, ended_at=end,
                             wall_s=round(wall, 4), outcome=outcome, details=details))
        except Exception:
            log.warning("could not record stage %s", name, exc_info=True)


def report(video_id: int, s: Session) -> dict:
    latest = s.exec(select(StageTiming.run_id).where(StageTiming.video_id == video_id)
                    .order_by(StageTiming.run_id.desc()).limit(1)).first()
    if latest is None:
        return {}
    rows = s.exec(select(StageTiming).where(StageTiming.video_id == video_id, StageTiming.run_id == latest)
                  .order_by(StageTiming.ended_at)).all()
    root = next((r for r in rows if r.job_id == latest), None)
    planned = next((r.details["moments"] for r in reversed(rows) if r.stage == "render_plan" and
                    r.outcome == "done" and "moments" in r.details), [])
    passed = [r for r in rows if r.stage == "variant" and r.details.get("status") == "review"]
    finished = {r.details.get("moment_id"): r for r in rows if r.stage == "moment_done" and r.outcome == "done"}
    all_ready = bool(planned) and all(i in finished and finished[i].details.get("all_reviewable") for i in planned)
    first_s = (passed[0].ended_at - root.enqueued_at).total_seconds() if root and passed else None
    all_s = ((max(finished[i].ended_at for i in planned) - root.enqueued_at).total_seconds()
             if root and all_ready else None)
    preview = next((r for r in rows if r.stage == "preview_ready" and r.outcome == "done" and r.details.get("moments")), None)
    preview_s = (preview.ended_at - root.enqueued_at).total_seconds() if root and preview else first_s
    return {"run_id": latest, "first_preview_ready_s": preview_s, "first_review_s": first_s, "all_review_s": all_s,
            "stages": [r.model_dump(mode="json", exclude={"video_id", "run_id", "id"}) for r in rows]}
