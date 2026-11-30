import json
from dataclasses import asdict

import pytest
from fastapi import HTTPException
from sqlmodel import select

from autoshorts import config, pipeline
from autoshorts.api import routes
from autoshorts.db import save, session
from autoshorts.jobs.queue import JobContext
from autoshorts.models import Clip, Job, Moment, Source, Video
from autoshorts.render.compositor import RenderSpec, edit_decisions


@pytest.mark.parametrize("niche", ["gaming", "podcast"])
def test_source_preview_and_selective_render(tmp_path, monkeypatch, niche):
    src = save(Source(name=niche, niche=niche, auto_publish=True))
    transcript = {"duration": 30, "words": [
        {"w": "ดูนี่", "s": 6.2, "e": 6.5}, {"w": "มาแล้ว", "s": 6.6, "e": 7.2},
        {"w": "อ้าว", "s": 10.1, "e": 10.5}, {"w": "ล้ม", "s": 10.6, "e": 11.2}]}
    tr = tmp_path / "transcript.json"
    tr.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
    media = config.paths().library / f"preview-{src.id}.mp4"
    media.write_bytes(b"fixture for the file response path")
    video = save(Video(source_id=src.id, external_id="preview", file_path=str(media), duration_s=30,
                       render_mode="manual", transcript_path=str(tr)))
    job = save(Job(kind="process_video", payload={"video_id": video.id}))
    chosen, unused = [save(Moment(video_id=video.id, start_s=a, end_s=b, title="เกิดอะไรขึ้น"))
                      for a, b in [(6, 12), (14, 21)]]
    pipeline._prepare_previews(video.id, [chosen, unused], job.id)
    with session() as db:
        plan = routes.moment_preview(chosen.id, db)
        spec = db.get(Moment, chosen.id).meta["preview_spec"]
        expected = edit_decisions(transcript, chosen, RenderSpec(**spec), niche == "gaming")
        assert plan["segments"] == expected.to_json()
        assert [w[1] for w in plan["words"]] == [w.text for w in expected.words]
        assert [w[2] for w in plan["words"]] == pytest.approx([w.start for w in expected.words])
        if niche == "gaming":
            assert plan["segments"] == [[6.0, 12.0, "main", 1.0]]
            assert plan["words"][0][2] == pytest.approx(0.2)
        else:
            assert len(plan["segments"]) >= 2
            get_setting = pipeline.settings.get
            monkeypatch.setattr(pipeline.settings, "get", lambda key, *args: False if key == "jump_cuts" else get_setting(key, *args))
            assert routes.moment_preview(chosen.id, db)["segments"] == plan["segments"]
        assert plan["source_url"] == f"/api/videos/{video.id}/source"
        assert routes.preview_source(video.id, db).path == media
        assert not db.exec(select(Clip).where(Clip.video_id == video.id)).all()
        key = f"render:{chosen.id}"
        assert not db.exec(select(Job).where(Job.dedupe_key == key)).all()
        for _ in range(2):
            assert routes.select_preview(chosen.id, db) == {"status": "queued"}
        jobs = db.exec(select(Job).where(Job.dedupe_key == key)).all()
        assert len(jobs) == 1 and jobs[0].payload["studio_run_id"] == job.id
        render_job = jobs[0]
        assert db.get(Moment, unused.id).status == "preview"

    pipeline._process_video(JobContext(job), {"video_id": video.id})
    calls = []

    def render_selected(clip, moment, video, src, variant, *_):
        calls.append((moment.id, asdict(variant)))
        clip.status, clip.qc_passed = "review", True
        return save(clip)

    monkeypatch.setattr(pipeline, "render_one", render_selected)
    monkeypatch.setattr(pipeline, "_auto_publish", lambda *_: pytest.fail("manual selection tried to publish"))
    pipeline.render_moment(JobContext(render_job), render_job.payload)
    assert calls == [(chosen.id, spec)]
    with session() as db:
        assert [c.moment_id for c in db.exec(select(Clip).where(Clip.video_id == video.id)).all()] == [chosen.id]
        assert routes.select_preview(chosen.id, db) == {"status": "rendered"}
        assert db.get(Moment, unused.id).status == "preview"
        assert not db.exec(select(Job).where(Job.dedupe_key == f"render:{unused.id}")).all()


def test_preview_source_is_limited_to_imported_files(tmp_path):
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside the managed import directory")
    src = save(Source(name="source"))
    v = save(Video(source_id=src.id, external_id="outside", file_path=str(outside)))
    assert v.render_mode == routes.QuickIn(url="test").render_mode == "batch"
    with session() as db, pytest.raises(HTTPException) as error:
        routes.preview_source(v.id, db)
    assert error.value.status_code == 404
