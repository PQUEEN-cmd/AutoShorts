from autoshorts.visual_scan import proposals, sampling_rate


def pick(samples, **kwargs):
    return proposals(samples, 100, min_s=10, max_s=30, limit=2, **kwargs)


def test_static_and_constant_motion_rejected():
    assert not pick([(i, 0.0) for i in range(30)])
    assert not pick([(i, 0.25) for i in range(30)])


def test_outlier_preserves_context_and_bounds():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    result = pick(samples)
    assert len(result) == 1
    assert result[0].start_s < 50 < result[0].end_s
    assert 10 <= result[0].end_s - result[0].start_s <= 30


def test_duplicate_speech_candidate_excluded():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    assert not pick(samples, occupied=[(40, 60)])


def test_word_boundary():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    result = pick(samples, words=[{"s": 40.0, "e": 42.0}])
    assert result[0].start_s <= 40


def test_profile_rates():
    assert sampling_rate("eco") < sampling_rate("balanced") < sampling_rate("maximum")


def test_burst_requires_setup_direction_change_and_reaction():
    from autoshorts.visual_scan import refine

    def track(centers):
        return [(i / 4, 0.12 if xy else 0, xy) for i, xy in enumerate(centers)]

    still = [None] * 6
    straight = [(.1 + .04 * i, .4) for i in range(12)]
    turn = straight[:6] + [(.3, .4 + .05 * i) for i in range(6)]
    assert refine(track(still + straight + still), 10, [], 15) is None
    assert refine(track(still + turn), 10, [], 15) is None
    pick = refine(track(still + turn + still), 10, [], 15)
    assert 5 <= pick.end_s - pick.start_s <= 10
    assert pick.start_s < 1.5 < 4.25 < pick.end_s


def test_round_trip_game_camera_cut_and_local_motion(tmp_path):
    from autoshorts import media
    from autoshorts.models import Video
    from autoshorts.visual_scan import mine_visual

    src = tmp_path / "event.mp4"
    media.ffmpeg("-f", "lavfi", "-i", "color=0x304060:s=320x180:r=12:d=13",
                 "-f", "lavfi", "-i", "color=orange:s=74x56:r=12:d=13",
                 "-filter_complex", "overlay=x='50+50*clip(t-4,0,2)':y='40+60*clip(t-6,0,1)'",
                 "-threads", "2", "-c:v", "libx264", str(src))
    video = Video(id=1, file_path=str(src), duration_s=13)
    found = mine_visual(video, [])
    assert len(found) == 1
    assert found[0].meta["visual_anomaly"] > 0 and found[0].meta["comedy_score"] is None
    assert 5 <= found[0].end_s - found[0].start_s <= 13

    media.ffmpeg("-f", "lavfi", "-i", "color=black:s=320x180:r=12:d=13",
                 "-vf", "negate=enable='gte(t,6)'", "-c:v", "libx264", str(src))
    assert mine_visual(video, []) == []


def test_visual_competes_even_with_full_spoken_slots():
    from autoshorts.models import Moment
    from autoshorts.visual_scan import select_moments

    spoken = Moment(start_s=0, end_s=10, final_score=6, video_id=1)
    visual = Moment(start_s=15, end_s=22, final_score=7, video_id=1, meta={"visual_candidate": True})
    assert select_moments([spoken, visual], 1) == [visual]
    spoken.end_s = 18
    spoken.final_score = 8
    assert select_moments([spoken, visual], 2) == [spoken]
    assert select_moments([], 5) == []


def test_missing_game_sound_fails_even_when_captions_are_optional(tmp_path):
    from autoshorts import media, quality
    from autoshorts.models import Moment, Source

    source = tmp_path / "source.mp4"
    clip = tmp_path / "muted.mp4"
    media.ffmpeg("-f", "lavfi", "-i", "color=gray:s=1080x1920:r=2:d=5", "-f", "lavfi", "-i",
                 "sine=frequency=420:duration=5", "-threads", "2", "-c:v", "libx264", "-c:a", "aac", str(source))
    media.ffmpeg("-i", str(source), "-c:v", "copy", "-af", "volume=0", "-c:a", "aac", str(clip))
    moment = Moment(video_id=1, start_s=0, end_s=5, meta={"visual_candidate": True})
    src = Source(name="test", niche="gaming", allowed_platforms=["youtube"])
    stats = {"source_game_audio": True, "edl": [], "words": []}
    ok, checks, _ = quality.run(clip, stats, moment, src, [], source_path=source)
    assert not ok and not next(c for c in checks if c["name"] == "loudness")["passed"]
    assert quality.run(clip, stats, moment, src, [], source_path=clip)[0]
    assert quality.run(source, stats, moment, src, [], source_path=source)[0]


def test_game_audio_tail_is_padded_without_losing_source_signal(tmp_path):
    from autoshorts import media
    from autoshorts.render.audio import build
    from autoshorts.render.edl import from_ranges

    src = tmp_path / "short-audio.mp4"
    media.ffmpeg("-f", "lavfi", "-i", "color=gray:s=160x90:r=2:d=9", "-f", "lavfi", "-i",
                 "sine=frequency=720:duration=1", "-c:v", "libx264", "-c:a", "aac", str(src))
    for start in (0, 4):
        out = tmp_path / f"mix-{start}.m4a"
        build(str(src), from_ranges([], [(start, start + 5, 1.0)]), out, sfx_events=[], music=None,
              voice_chain=False, preserve_level=True)
        assert abs(media.probe(out).duration - 5) < 0.05
        assert (media.loudness(out)["true_peak"] == float("-inf")) == (start == 4)


def test_video_only_from_quick_import_finishes_without_asr(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from sqlmodel import select

    from autoshorts import media, settings
    from autoshorts.api.routes import QuickIn, quick_add
    from autoshorts.db import session
    from autoshorts.jobs import queue
    from autoshorts.models import Job, Moment, Video
    from autoshorts.understand import transcribe

    getter = settings.get
    monkeypatch.setattr(settings, "get", lambda k: True if k == "visual_scan_enabled" else getter(k))

    def forbidden(*args, **kwargs):
        raise AssertionError("ASR must not receive a video-only recording")

    monkeypatch.setattr(transcribe, "transcribe", forbidden)
    src = tmp_path / "quiet.mp4"
    media.ffmpeg("-f", "lavfi", "-i", "color=navy:s=160x90:r=6:d=6", "-an", "-c:v", "libx264", str(src))
    with session() as s:
        reply = quick_add(QuickIn(url=str(src), niche="gaming", language="th", attest=True), s)
        vid = reply["video"]["id"]
        job = s.exec(select(Job).where(Job.dedupe_key == f"process:{vid}")).one()
        queue.run_one(job)
    with session() as s:
        assert s.get(Job, job.id).status == "done"
        video = s.get(Video, vid)
        assert video.status == "ready" and not video.error
        assert json.loads(Path(video.transcript_path).read_text())["inference"]["skipped"] == "no_audio_track"
        assert not s.exec(select(Moment).where(Moment.video_id == vid)).all()
