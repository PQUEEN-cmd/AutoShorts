"""The automated pipeline: watch -> ingest -> understand -> mine -> render variants -> quality checks -> review."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

from sqlmodel import select

from . import logs, rights, settings
from .config import paths
from .db import save, session
from .ingest import listing, viral
from .ingest.download import download
from .jobs.queue import JobContext, enqueue, task
from .media import atomic_output, extract_audio, file_hash, probe, valid_cached_audio
from .models import Clip, Job, Moment, Source, Video, utcnow
from .notify import events
from .studio_metrics import stage as measure_stage

log = logs.get("pipeline")


# ---------------------------------------------------------------- watching sources

@task("watch_source", lane="light", max_attempts=2)
def watch_source(ctx: JobContext, p: dict) -> None:
    with session() as s:
        src = s.get(Source, p["source_id"])
    if src is None:
        return
    ctx.progress(0.1, f"checking {src.name}")
    cands = listing.list_source(src, limit=40)
    viral.score(cands)
    now = utcnow()
    new_videos: list[Video] = []
    with session() as s:
        for c in cands:
            v = s.exec(select(Video).where(Video.source_id == src.id, Video.external_id == c.external_id)).first()
            if v is None:
                v = Video(source_id=src.id, external_id=c.external_id, url=c.url, title=c.title, channel=c.channel,
                          channel_id=c.channel_id, thumbnail=c.thumbnail, published_at=c.published_at,
                          duration_s=c.duration_s, view_count=c.views, viral_score=c.viral_score, velocity=c.velocity)
                s.add(v)
                new_videos.append(v)
            else:
                v.view_count, v.viral_score, v.velocity = c.views or v.view_count, c.viral_score, c.velocity
                v.thumbnail = v.thumbnail or c.thumbnail
                s.add(v)
        src.last_checked_at = now
        s.add(src)
        s.commit()
        for v in new_videos:
            s.refresh(v)

    if not src.auto_ingest or settings.get("automation_paused"):
        return
    if not rights.check_source(src).ok:
        events.emit("rights_blocked", f"{src.name}: not ingesting", "; ".join(rights.check_source(src).problems),
                    level="warning", source_id=src.id)
        return
    with session() as s:
        pool = s.exec(select(Video).where(Video.source_id == src.id, Video.status == "discovered")).all()
    has_views = any(v.view_count for v in pool)

    def eligible(v: Video) -> bool:
        if v.duration_s and v.duration_s < src.min_duration_s:
            return False
        if v.published_at and src.max_video_age_days and now - v.published_at > timedelta(days=src.max_video_age_days):
            return False
        return not (has_views and v.viral_score < src.min_viral_score)

    picks = sorted((v for v in pool if eligible(v)),
                   key=lambda v: (v.viral_score if has_views else 0, v.published_at or now), reverse=True)
    for v in picks[: max(1, src.max_ingest_per_check)]:
        v.status = "queued"
        save(v)
        enqueue("process_video", {"video_id": v.id}, dedupe_key=f"process:{v.id}")
        events.emit("ingest", f"Queued “{v.title[:70]}”",
                    f"{src.name} · viral score {v.viral_score:.1f}×" if has_views else src.name, video_id=v.id)


# ---------------------------------------------------------------- processing an episode

def _set(video_id: int, **kw) -> Video:
    with session() as s:
        v = s.get(Video, video_id)
        for k, val in kw.items():
            setattr(v, k, val)
        v.updated_at = utcnow()
        s.add(v)
        s.commit()
        s.refresh(v)
        return v


@task("process_video", lane="heavy", max_attempts=3)
def process_video(ctx: JobContext, p: dict) -> None:
    try:
        _process_video(ctx, p)
    except Exception as exc:
        # Show the failure on the video itself (the job will retry if it has attempts left).
        msg = f"{type(exc).__name__}: {exc}"
        if "Failed to resolve" in msg or "nodename nor servname" in msg:
            msg = "No internet connection while downloading; will retry automatically."
        _set(p["video_id"], status="failed", error=msg[:500])
        raise


def _process_video(ctx: JobContext, p: dict) -> None:
    vid = p["video_id"]
    with session() as s:
        video = s.get(Video, vid)
        src = s.get(Source, video.source_id) if video else None
    if video is None:
        return
    try:
        rights.require(src)
    except rights.RightsError as exc:
        _set(vid, status="skipped", error=f"rights: {exc}")
        raise
    work = paths().work / str(vid)
    work.mkdir(parents=True, exist_ok=True)

    def stage(name: str, lo: float, hi: float):
        def prog(f: float, msg: str = "") -> None:
            ctx.progress(lo + (hi - lo) * f, msg or name)
            _maybe_progress(vid, lo + (hi - lo) * f, msg or name)
        return prog

    from .gaming import is_gaming

    gaming = is_gaming(src)
    manual = video.render_mode == "manual"
    run_id = getattr(ctx, "id", None)
    if manual and run_id is not None:
        with session() as s:
            prior = s.exec(select(Moment).where(Moment.video_id == vid)).all()
        if any((m.meta or {}).get("studio_run_id") == run_id and m.meta.get("preview_spec") for m in prior):
            return  # The preview transaction committed before this job was retried.
    with measure_stage(ctx, vid, "start", enabled=gaming or manual) as metrics:
        if gaming:
            metrics["profile"] = settings.get("performance_mode")

    # 1. Download
    from .ingest.download import _has_video

    needs_video = src.kind not in ("rss",) and video.url.startswith("http")
    if not video.file_path or not Path(video.file_path).exists() or (needs_video and not _has_video(Path(video.file_path))):
        video = _set(vid, status="downloading", error="")
        with measure_stage(ctx, vid, "ingest", enabled=gaming):
            path = download(video, src, stage("downloading", 0.0, 0.2))
        h = file_hash(path)
        with session() as s:
            dup = s.exec(select(Video).where(Video.content_hash == h, Video.id != vid,
                                             Video.status.in_(("ready", "rendering")))).first()
        if dup:
            _set(vid, status="skipped", error=f"duplicate of video #{dup.id}", file_path=str(path), content_hash=h)
            return
        pr = probe(path)
        video = _set(vid, file_path=str(path), content_hash=h, duration_s=pr.duration or video.duration_s,
                     width=pr.width, height=pr.height, fps=pr.fps, title=video.title or path.stem,
                     description=video.description, channel=video.channel, view_count=video.view_count)

    def timed(name, *, sample=False):
        return measure_stage(ctx, vid, name, enabled=gaming or manual, sample=sample)

    # 2. Transcribe (on-device Whisper)
    from .media import silent_pcm

    wav = work / "audio16k.wav"
    visual_enabled = gaming and bool(settings.get("visual_scan_enabled"))
    no_track = gaming and not probe(video.file_path).has_audio
    if not no_track and not valid_cached_audio(wav):
        with timed("extract_audio"):
            extract_audio(video.file_path, wav)
    transcript_path = work / "transcript.json"
    data = None
    if transcript_path.exists():
        try:
            data = json.loads(transcript_path.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            log.warning("rebuilding incomplete transcript for video %s", vid)
    cached_transcript = data is not None
    if no_track or (visual_enabled and data is None and silent_pcm(wav)):
        data = {"words": [], "sentences": [], "duration": video.duration_s, "language": src.language or "th",
                "inference": {"skipped": "no_audio_track" if no_track else "silent_pcm"}}

    if data is None:
        _set(vid, status="transcribing")
        from .understand.transcribe import diarize, transcribe

        lang = "th" if gaming and (src.language or "auto") == "auto" else (None if (src.language or "auto") == "auto" else src.language)
        from . import llm

        llm.unload()
        with atomic_output(transcript_path) as tmp:
            with timed("asr", sample=True) as metrics:
                data = transcribe(wav, tmp, language=lang, progress=stage("transcribing", 0.2, 0.5))
                metrics.update(data.get("inference") or {})
                metrics["profile"] = settings.get("performance_mode") if gaming else None
            data = diarize(wav, data)
            from .understand import punctuate

            if punctuate.needs_restoring(data["words"]):
                data["words"] = punctuate.restore(data["words"], progress=stage("restoring sentences", 0.5, 0.55))
                from .understand.transcribe import build_sentences as _bs

                data["sentences"] = _bs(data["words"])
            if src.caption_script == "latin" and data.get("language") == "hi":
                from .understand.script import romanise_words
                from .understand.transcribe import build_sentences

                data["words"] = romanise_words(data["words"])
                data["sentences"] = build_sentences(data["words"])
            if visual_enabled:
                data["duration"] = video.duration_s
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        video = _set(vid, transcript_path=str(transcript_path), language=data.get("language", ""))
    else:
        from .understand import punctuate
        from .understand.transcribe import build_sentences

        if punctuate.needs_restoring(data["words"]) and not any(w.get("eos") for w in data["words"]):
            _set(vid, status="analyzing", stage_message="restoring sentences")
            data["words"] = punctuate.restore(data["words"], progress=stage("restoring sentences", 0.5, 0.55))
        data["sentences"] = build_sentences(data["words"])     # re-split with the latest rules
        with atomic_output(transcript_path) as tmp:
            if visual_enabled:
                data["duration"] = video.duration_s
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        video = _set(vid, transcript_path=str(transcript_path), language=data.get("language", ""))
    sparse = len(data.get("words", [])) < 40
    if sparse and not visual_enabled:
        _set(vid, status="skipped", error="Enable experimental visual scan for speech-sparse gaming footage" if gaming else "almost no speech found")
        return

    # 3. Understand
    _set(vid, status="analyzing")
    from .understand.signals import build_timeline

    timeline_path = work / "timeline.json"
    with timed("timeline") as metrics:
        metrics["asr_cached"] = cached_transcript
        if no_track or (data.get("inference") or {}).get("skipped") == "silent_pcm":
            from .understand.signals import HOP_S

            with atomic_output(timeline_path) as tmp:
                tmp.write_text(json.dumps({"duration": video.duration_s, "sentences": [], "energy": [],
                                           "stress": [], "laughs": [], "hop": HOP_S}), encoding="utf-8")
        else:
            build_timeline(wav, data, timeline_path)
    video = _set(vid, timeline_path=str(timeline_path))

    # 4. Mine moments (local LLM)
    _set(vid, status="mining")
    from .mining.miner import mine

    with timed("mining", sample=True):
        moments = [] if sparse else mine(video, src, stage("finding viral moments", 0.55, 0.85 if visual_enabled else 0.95), persist=not visual_enabled)
    if visual_enabled:
        from .visual_scan import mine_visual, select_moments

        ctx.progress(0.86, "screening gameplay and refining candidate intervals")
        with timed("visual_scan", sample=True) as metrics:
            extra = mine_visual(video, data["words"], check_cancel=ctx.check_canceled)
            metrics["candidates"] = len(extra)
            moments = select_moments([*moments, *extra], int(settings.get("moments_per_video")))
            for m in moments:
                m.meta = {**m.meta, "source_game_audio": True}
            with session() as s:
                s.add_all(moments)
                s.commit()
                for m in moments:
                    s.refresh(m)
    if not moments:
        if visual_enabled:
            _set(vid, status="ready", progress=1.0, error="", stage_message="No review candidates")
        else:
            _set(vid, status="ready", error="no strong moments found")
        events.emit("clips_ready", f"No strong moments in “{video.title[:60]}”",
                    level="info" if visual_enabled else "warning", video_id=vid)
        return

    # 5. Precise word timing for the chosen clips (captions on the word, cuts between syllables)
    if settings.get("forced_alignment") and (video.language or "en").startswith("en"):
        ctx.progress(0.96, "aligning words precisely")
        try:
            from .understand.align import align_ranges

            st = align_ranges(wav, transcript_path, [(m.start_s - 3.5, m.end_s) for m in moments], video.language)
            log.info("forced alignment: %s", st)
        except Exception as exc:
            log.warning("forced alignment skipped: %s", exc)

    if manual:
        with timed("preview_ready") as metrics:
            _prepare_previews(vid, moments, run_id)
            metrics["moments"] = [m.id for m in moments]
        ctx.progress(1.0, "Source previews ready", force=True)
        return

    # 6. Render variants (one heavy job per moment, best first)
    _set(vid, status="rendering", progress=0,
         stage_message=f"{len(moments)} moments found · waiting for the renderer")
    with timed("render_plan") as metrics:
        metrics["moments"] = [m.id for m in moments]
        for rank, m in enumerate(sorted(moments, key=lambda m: -m.final_score)):
            payload = {"moment_id": m.id}
            if gaming and getattr(ctx, "job", None):
                payload["studio_run_id"] = ctx.job.id
            enqueue("render_moment", payload, priority=-rank, dedupe_key=f"render:{m.id}")
    ctx.progress(1.0, f"{len(moments)} moments queued for rendering", force=True)


def _prepare_previews(video_id: int, moments: list[Moment], run_id: int | None) -> None:
    from .variants import plan_variants

    # Freeze only the primary variant. Previewing needs neither the edit LLM nor
    # a master. A retry must not turn an already selected moment back into a draft.
    plans = {m.id: asdict(plan_variants(m, n=1)[0]) for m in moments}
    cut_settings = {"jump_cuts": bool(settings.get("jump_cuts")), "max_pause_s": float(settings.get("max_pause_s"))}
    with session() as s:
        for mid, spec in plans.items():
            m = s.get(Moment, mid)
            if m is None or "preview_spec" in (m.meta or {}):
                continue
            m.status = "preview"
            m.meta = {**(m.meta or {}), "preview_spec": spec, "preview_cut_settings": cut_settings, "studio_run_id": run_id}
            s.add(m)
        v = s.get(Video, video_id)
        v.status, v.progress, v.error = "ready", 1.0, ""
        v.stage_message = f"{len(moments)} source previews ready"
        v.updated_at = utcnow()
        s.add(v)
        s.commit()


def _maybe_progress(video_id: int, frac: float, msg: str) -> None:
    try:
        with session() as s:
            v = s.get(Video, video_id)
            if v:
                v.progress, v.stage_message = round(frac, 3), msg[:200]
                s.add(v)
                s.commit()
    except Exception:
        log.debug("progress update for video %s skipped", video_id, exc_info=True)


# ---------------------------------------------------------------- rendering

def _clip_path(clip: Clip) -> Path:
    d = paths().clips / str(clip.video_id)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"clip_{clip.id}_{clip.variant}.mp4"


def render_one(clip: Clip, moment: Moment, video: Video, src: Source, spec, ctx: JobContext | None = None,
               lo: float = 0, hi: float = 1) -> Clip:
    from . import quality
    from .analytics.predictor import predict_clip
    from .render.compositor import render

    out = _clip_path(clip)
    base = out.with_name(out.stem + "_base.mp4")

    def prog(f: float, msg: str = "") -> None:
        if ctx:
            ctx.progress(lo + (hi - lo) * f, f"variant {clip.variant}: {msg}")
            _maybe_progress(video.id, lo + (hi - lo) * f, f"clip “{moment.title[:40]}” variant {clip.variant}: {msg}")

    m = moment
    trim = (clip.meta or {}).get("trim")
    if trim:
        m = Moment.model_validate(moment.model_dump())
        m.start_s = max(0.0, moment.start_s + float(trim.get("start", 0)))
        m.end_s = moment.end_s + float(trim.get("end", 0))
        m.tight_start_s = m.tight_end_s = None
        spec.length = "full"
    try:
        stats = render(video, src, m, spec, base, caption_edits=clip.caption_edits, progress=prog, burn=False)
        words = json.loads(Path(video.transcript_path).read_text(encoding="utf-8"))["words"]
        qc_start = time.perf_counter()
        passed, results, fits = quality.run(base, stats, m, src, words, source_path=video.file_path)
        stats["qc_s"] = round(time.perf_counter() - qc_start, 4)
    except Exception as exc:
        clip.status, clip.error, clip.qc_passed = "failed", f"{type(exc).__name__}: {exc}"[:2000], False
        return save(clip)
    # The final (text burned in) file is made on approval; until then the dashboard previews base + live text.
    out.unlink(missing_ok=True)
    clip.file_path, clip.thumb_path = "", stats.get("thumb", "")
    meta = dict(clip.meta or {})
    meta["base_path"] = str(base)
    meta.pop("burned_hash", None)
    clip.meta = meta
    clip.duration_s, clip.render_stats = stats["duration"], {**stats, "fits": fits}
    clip.edl = stats["edl"]
    clip.qc, clip.qc_passed = results, passed
    clip.status = "review" if passed else "qc_failed"
    clip.error = "" if passed else "; ".join(r["name"] for r in results if r["blocking"] and not r["passed"])
    clip.layout = max(stats["layouts"], key=stats["layouts"].get) if stats.get("layouts") else ""
    clip.music = stats.get("music", "")
    clip.predicted_score, clip.predicted_views = predict_clip(clip, moment)
    return save(clip)


@task("render_moment", lane="heavy", max_attempts=2)
def render_moment(ctx: JobContext, p: dict) -> None:
    from .variants import plan_variants

    with session() as s:
        moment = s.get(Moment, p["moment_id"])
        video = s.get(Video, moment.video_id) if moment else None
        src = s.get(Source, video.source_id) if video else None
    if moment is None or video is None:
        return
    rights.require(src)
    from .gaming import is_gaming
    from .performance import profile

    stored = (moment.meta or {}).get("preview_spec")
    if stored:
        from .render.compositor import RenderSpec

        specs = [RenderSpec(**stored)]
    elif is_gaming(src):
        cap = profile(settings.get("performance_mode")).variants
        specs = plan_variants(moment, n=max(1, min(int(settings.get("variants_per_moment") or 3), cap)))
    else:
        specs = plan_variants(moment)
    letters = "ABCDEFGH"
    with session() as s:
        existing = s.exec(select(Clip).where(Clip.moment_id == moment.id)).all()
    done_variants = {c.variant for c in existing if c.status not in ("failed", "rendering")}
    failures = []
    reviewable = {c.variant for c in existing if c.qc_passed and c.variant in done_variants}
    for k, spec in enumerate(specs):
        letter = letters[k]
        if letter in done_variants:
            continue
        clip = next((c for c in existing if c.variant == letter), None) or Clip(
            moment_id=moment.id, video_id=video.id, source_id=src.id, variant=letter)
        clip.hook_text, clip.hook_style = spec.hook_text, spec.hook_style
        clip.caption_style, clip.length_bucket, clip.opening = spec.caption_style, spec.length, spec.opening
        clip.edit_preset = spec.preset
        clip.start_s, clip.end_s = moment.start_s, moment.end_s
        clip.meta = {**(moment.meta or {}), "title": moment.title}
        if p.get("studio_run_id"):
            clip.meta["studio_run_id"] = p["studio_run_id"]
        clip.status = "rendering"
        clip = save(clip)
        with measure_stage(ctx, video.id, "variant", enabled=is_gaming(src) or bool(stored), sample=True) as metrics:
            metrics.update(variant=letter, clip_id=clip.id, moment_id=moment.id)
            result = render_one(clip, moment, video, src, spec, ctx, k / len(specs), (k + 1) / len(specs))
            metrics["status"] = result.status
            if result.status != "failed":
                metrics.update({k: result.render_stats.get(k) for k in ("master_s", "master_cached", "render_seconds", "encoder", "assembly_path", "assembly_warning", "stage_seconds", "qc_s")})
            if result.status == "review":
                reviewable.add(letter)
        if result.status == "failed":
            failures.append(f"{letter}: {result.error}")
    if failures and ctx.job.attempts < ctx.job.max_attempts:
        raise RuntimeError("Rendering failed: " + " | ".join(failures))
    # Update the status only: rendering added cached plans and masters to the row's metadata, and saving
    # this (older) copy of the moment would throw them away.
    with session() as s:
        mm = s.get(Moment, moment.id)
        if mm is not None:
            mm.status = "failed" if failures else "rendered"
            s.add(mm)
            s.commit()
    with measure_stage(ctx, video.id, "moment_done", enabled=is_gaming(src) or bool(stored)) as metrics:
        metrics.update(moment_id=moment.id, all_reviewable=all(v in reviewable for v in letters[:len(specs)]))
    _finish_video_if_done(video.id)
    if failures:
        raise RuntimeError("Rendering failed: " + " | ".join(failures))


def _record_render_summary(video_id: int, clips: list[Clip]) -> Video:
    failures = [clip for clip in clips if clip.status == "failed"]
    passed = sum(1 for clip in clips if clip.status == "review")
    status = "failed" if failures and len(failures) == len(clips) else "ready"
    return _set(video_id, status=status, progress=1.0, error=failures[0].error[:500] if failures else "",
                stage_message=f"{len(clips)} clips, {passed} passed checks, {len(failures)} failed renders")


def _finish_video_if_done(video_id: int) -> None:
    with session() as s:
        moment_ids = [m.id for m in s.exec(select(Moment).where(Moment.video_id == video_id)).all()]
        pending = s.exec(select(Job).where(Job.kind == "render_moment", Job.status.in_(("queued", "running")))).all()
        still = [j for j in pending if j.payload.get("moment_id") in moment_ids]
        # The current job is still marked running while we're inside it.
        if len(still) > 1:
            return
        clips = s.exec(select(Clip).where(Clip.video_id == video_id)).all()
    passed = sum(1 for c in clips if c.status == "review")
    video = _record_render_summary(video_id, clips)
    if video.status == "failed":
        events.emit("worker_error", f"Rendering failed for “{video.title[:60]}”", video.error,
                    level="error", video_id=video_id)
        return
    with session() as s:
        src = s.get(Source, video.source_id)
    from .gaming import is_gaming

    if src and src.auto_publish and video.render_mode != "manual" and not is_gaming(src) and not settings.get("automation_paused"):
        _auto_publish(src, clips)
    events.emit("clips_ready", f"{passed} clips ready for review",
                f"“{video.title[:70]}”: {len(clips)} generated, {passed} passed quality checks",
                level="success" if passed else "warning", video_id=video_id, generated=len(clips), passed=passed)


def _auto_publish(src: Source, clips: list[Clip]) -> None:
    """Best passing variant of each moment, top N by predicted score, scheduled onto the source's pages."""
    from .publish.schedule import auto_targets, schedule_clip

    best: dict[int, Clip] = {}
    for c in clips:
        if c.status != "review":
            continue
        if c.moment_id not in best or c.predicted_score > best[c.moment_id].predicted_score:
            best[c.moment_id] = c
    chosen = sorted(best.values(), key=lambda c: -c.predicted_score)[: max(1, src.auto_publish_top)]
    n = 0
    for c in chosen:
        c.status, c.reviewed_at = "approved", utcnow()
        save(c)
        targets = src.target_accounts or auto_targets(c)
        n += len(schedule_clip(c, targets))
    if n:
        events.emit("scheduled", f"Auto-scheduled {n} posts from {src.name}", "Hands-off mode is on for this source.",
                    level="success", source_id=src.id)


def overlay_hash(clip: Clip) -> str:
    import hashlib

    ov = (clip.meta or {}).get("overlay") or {}
    cut = (clip.meta or {}).get("cut") or []
    return hashlib.md5(json.dumps([ov, clip.render_stats.get("overlay"), cut], sort_keys=True, default=str).encode()).hexdigest()


def cut_ranges(clip: Clip) -> list[tuple[float, float, float]] | None:
    """The virtual cut as (src_start, src_end, zoom) ranges, zoom taken from the draft's segment there."""
    cut = (clip.meta or {}).get("cut") or []
    if not cut:
        return None
    segs = (clip.render_stats or {}).get("edl") or []
    out = []
    for a, b in cut:
        a = max(0.0, float(a))
        zoom = next((float(z) for s0, s1, _k, z in segs if s0 - 0.05 <= a < s1), 1.0)
        out.append((a, float(b), zoom))
    return out


def needs_burn(clip: Clip) -> bool:
    meta = clip.meta or {}
    if not meta.get("base_path"):
        return False                       # legacy clip rendered with text already burned in
    return not clip.file_path or not Path(clip.file_path).exists() or meta.get("burned_hash") != overlay_hash(clip)


@task("burn_clip", lane="light", max_attempts=2)
def burn_clip(ctx: JobContext, p: dict) -> None:
    """Bake the (possibly edited) text layer onto the base clip. Seconds, not a re-render."""
    from .render.burn import burn

    with session() as s:
        clip = s.get(Clip, p["clip_id"])
    if clip is None or not needs_burn(clip):
        return
    meta = dict(clip.meta or {})
    base = Path(meta["base_path"])
    out = _clip_path(clip)
    tmp = out.with_name(out.stem + "_tmp.mp4")
    rendered_hash = overlay_hash(clip)
    with measure_stage(ctx, clip.video_id, "export", run_id=meta.get("studio_run_id"), sample=True) as metrics:
        ranges = cut_ranges(clip)
        if ranges:
            # Sections were moved, trimmed or cut in the editor: assemble the final cut once, now, from the
            # clip's cached master (no new analysis, no LLM), with the text burned in.
            from .render.compositor import RenderSpec, render

            with session() as s:
                moment = s.get(Moment, clip.moment_id)
                video = s.get(Video, clip.video_id)
                src = s.get(Source, clip.source_id)
            spec = RenderSpec(hook_text=clip.hook_text, hook_style=clip.hook_style, caption_style=clip.caption_style,
                              preset=clip.edit_preset or "clean", layout=meta.get("layout_override", "auto"))
            stats = render(video, src, moment, spec, tmp, burn=True, overrides=meta.get("overlay"), quality="final",
                   ranges=ranges, progress=lambda f, m="": ctx.progress(f, m))
            metrics.update(encoder=stats["encoder"], stage_seconds=stats["stage_seconds"])
            tmp.with_suffix(".jpg").unlink(missing_ok=True)
            tmp.with_suffix(".clean.jpg").unlink(missing_ok=True)
        else:
            burn(base, clip.render_stats["overlay"], clip.render_stats.get("words", []), meta.get("overlay"), tmp,
                 progress=lambda f, m: ctx.progress(f, m), timing=metrics)
        tmp.replace(out)
    with session() as s:
        fresh = s.get(Clip, clip.id)
        fresh.file_path = str(out)
        mm = dict(fresh.meta or {})
        mm["burned_hash"] = rendered_hash
        fresh.meta = mm
        s.add(fresh)
        s.commit()


@task("rerender_clip", lane="heavy", max_attempts=1)
def rerender_clip(ctx: JobContext, p: dict) -> None:
    from .render.compositor import RenderSpec

    with session() as s:
        clip = s.get(Clip, p["clip_id"])
        moment = s.get(Moment, clip.moment_id)
        video = s.get(Video, clip.video_id)
        src = s.get(Source, clip.source_id)
    rights.require(src)
    spec = RenderSpec(hook_text=clip.hook_text, hook_style=clip.hook_style, caption_style=clip.caption_style,
                      preset=clip.edit_preset or "clean", length=clip.length_bucket, opening=clip.opening,
                      layout=(clip.meta or {}).get("layout_override", "auto"))
    clip.status = "rendering"
    save(clip)
    result = render_one(clip, moment, video, src, spec, ctx)
    # Once the video's last re-render finishes, mark it ready again (no notifications or auto-posting:
    # those already happened when it was first made).
    with session() as s:
        clips = s.exec(select(Clip).where(Clip.video_id == video.id)).all()
    if not any(c.status == "rendering" for c in clips):
        _record_render_summary(video.id, clips)
    if result.status == "failed":
        raise RuntimeError(result.error)
