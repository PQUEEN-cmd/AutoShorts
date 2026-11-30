import json
from datetime import timedelta

import pytest
from pydantic import ValidationError
from sqlmodel import select

from autoshorts.api.routes import ClipEdit, StyleVerdict, edit_clip, style_review, video_studio
from autoshorts.db import save, session
from autoshorts.models import Clip, Moment, Source, StageTiming, StyleReview, Video, utcnow
from autoshorts.studio_metrics import report


def fixture_rows(s):
    source = save(Source(name="game", niche="gaming"), s)
    video = save(Video(source_id=source.id, external_id="local-test"), s)
    moment = save(Moment(video_id=video.id, start_s=1, end_s=21, status="rendered"), s)
    clip = save(Clip(source_id=source.id, video_id=video.id, moment_id=moment.id, variant="A", status="review"), s)
    return video, moment, clip


def test_report_requires_every_planned_moment_to_pass():
    with session() as s:
        video, _, _ = fixture_rows(s)
        base = utcnow()

        def record(stage, seconds, details, job=900):
            save(StageTiming(video_id=video.id, run_id=900, job_id=job, attempt=1, stage=stage,
                             enqueued_at=base, ended_at=base + timedelta(seconds=seconds), wall_s=1,
                             outcome="done", details=details), s)

        record("render_plan", 10, {"moments": [1, 2]})
        record("variant", 19, {"status": "qc_failed"}, job=901)
        assert report(video.id, s)["first_review_s"] is None
        record("variant", 20, {"status": "review"}, job=902)
        record("moment_done", 22, {"moment_id": 1, "all_reviewable": True}, job=901)
        metrics = report(video.id, s)
        assert metrics["first_review_s"] == 20 and metrics["all_review_s"] is None
        record("moment_done", 30, {"moment_id": 2, "all_reviewable": False}, job=902)
        assert report(video.id, s)["all_review_s"] is None
        record("moment_done", 40, {"moment_id": 2, "all_reviewable": True}, job=902)
        metrics = report(video.id, s)
        assert metrics["all_review_s"] == 40
        json.dumps(metrics, allow_nan=False)


def test_feedback_edits_and_remine_preserve_owner_evidence():
    with session() as s:
        video, _, clip = fixture_rows(s)
        style_review(clip.id, StyleVerdict(verdict="recut", active_seconds=12), s)
        edit_clip(clip.id, ClipEdit(trim_start=-0.5, trim_end=0.7, rerender=False), s)
        style_review(clip.id, StyleVerdict(verdict="use", active_seconds=24), s)
        summary = video_studio(video.id, s)
        assert summary["top_use"] == 1 and summary["review_s_per_use"] == 24
        assert len(summary["reviews"]) == 1 and s.get(Clip, clip.id).status == "review"
        row = summary["reviews"][0]
        assert row["edits"]["start_delta_s"] == -0.5 and row["edits"]["end_delta_s"] == 0.7
        assert (row["original_start_s"], row["original_end_s"]) == (1, 21)
        s.delete(clip)
        s.commit()
        old = s.exec(select(StyleReview).where(StyleReview.video_id == video.id)).one()
        s.refresh(old)
        assert old.clip_id is None and old.verdict == "use"


def test_review_rejects_invalid_labels_or_durations():
    with pytest.raises(ValidationError):
        StyleVerdict(verdict="publish", active_seconds=0)
    with pytest.raises(ValidationError):
        StyleVerdict(verdict="use", active_seconds=float("nan"))
