import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlmodel import select

from autoshorts import media, pipeline
from autoshorts.db import save, session
from autoshorts.jobs import queue
from autoshorts.mining import candidates, miner
from autoshorts.models import Clip, Job, Moment, Source, Video
from autoshorts.render import compositor
from autoshorts.understand import transcribe as asr
from autoshorts.understand.signals import energy_curve, norm_word


def write_audio(path, samples, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(samples.astype("<i2").tobytes())


@pytest.mark.parametrize("channels", [1, 2])
def test_long_pcm_and_energy_match_original_math(tmp_path, channels):
    data = np.random.default_rng(16).integers(-32768, 32768, (1_060_019, channels), dtype=np.int16)
    path = tmp_path / "ทดสอบ.wav"
    write_audio(path, data, channels)
    actual, sr = media.load_wav_mono(path)
    ref = (data.astype(np.float32) / 32768).mean(axis=1)
    np.testing.assert_array_equal(actual, ref)
    frames = ref[:len(ref) // 1600 * 1600].reshape(-1, 1600)
    expected = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1) + 1e-10) + 1e-10)
    np.testing.assert_array_equal(energy_curve(actual, sr), expected)


def test_incomplete_extraction_preserves_cache(tmp_path, monkeypatch):
    target = tmp_path / "audio.wav"
    write_audio(target, np.zeros(1600))
    original = target.read_bytes()

    def fail(*args):
        Path(args[-1]).write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(media, "ffmpeg", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        media.extract_audio("video", target)
    assert target.read_bytes() == original and media.valid_cached_audio(target)
    assert list(tmp_path.iterdir()) == [target]
    target.write_bytes(original[:-2])
    assert not media.valid_cached_audio(target)


def test_lazy_cuda_oom_switches_only_current_recording(monkeypatch):
    devices = []
    releases = []
    monkeypatch.setattr(asr, "_fw_device", lambda: ("cuda", "int8_float16"))
    monkeypatch.setattr(asr, "_release", lambda: releases.append(1))

    def model(name, device, compute):
        devices.append((device, compute))

        def segments():
            if device == "cuda":
                raise RuntimeError("CUDA out of memory")
            yield from ()

        return SimpleNamespace(transcribe=lambda *a, **kw: (segments(), SimpleNamespace(language="th")))

    monkeypatch.setattr(asr, "_fw_model", model)
    info = {}
    run = asr._faster_engine(info)
    for _ in range(2):
        assert run(np.zeros(8), "turbo", "th")["segments"] == []
    assert devices == [("cuda", "int8_float16"), ("cpu", "int8"), ("cpu", "int8")]
    assert info["device"] == "cpu" and info["gpu_oom_fallback"] and len(releases) == 1
    asr._faster_engine({})(np.zeros(8), "turbo", "th")
    assert devices[3][0] == "cuda"


@pytest.mark.parametrize("device,error", [("cuda", "bad driver"), ("cpu", "out of memory")])
def test_whisper_propagates_nonrecoverable_errors(monkeypatch, device, error):
    monkeypatch.setattr(asr, "_fw_device", lambda: (device, "int8"))

    def fail(*_):
        raise RuntimeError(error)

    monkeypatch.setattr(asr, "_fw_model", fail)
    monkeypatch.setattr(asr, "_release", lambda: pytest.fail("unexpected retry"))
    with pytest.raises(RuntimeError, match=error):
        asr._faster_engine({})(np.zeros(8), "turbo", "th")


def test_thai_miner_uses_spoken_boundaries_and_local_packaging(tmp_path, monkeypatch):
    words = [{"w": "เมื่อกี้", "s": i * 8, "e": i * 8 + 7, "p": 1} for i in range(8)]
    words[2]["eos"] = True
    sents = [{"s": w["s"], "e": w["e"], "i": i, "w0": i, "w1": i + 1, "text": "เมื่อกี้ เกือบ ไป แล้ว",
              "peak": 4, "energy": 4, "laughs": 1, "gap_after": 1 if i == 4 else 0}
             for i, w in enumerate(words)]
    transcript, timeline = tmp_path / "transcript.json", tmp_path / "timeline.json"
    transcript.write_text(json.dumps({"words": words}), encoding="utf-8")
    timeline.write_text(json.dumps({"sentences": sents, "language": "th"}), encoding="utf-8")
    source = save(Source(name="gaming", niche="gaming", kind="direct_url", url="fixture"))
    video = save(Video(source_id=source.id, external_id="thai-mine",
                       timeline_path=str(timeline), transcript_path=str(transcript)))
    monkeypatch.setattr(miner.llm, "available", lambda: False)
    monkeypatch.setattr(miner.llm, "unload", lambda: None)
    assert not candidates.generate({"sentences": sents})
    moments = miner.mine(video, source, lambda *_: None)
    assert moments and all(m.end_s in {23, 39, 63} for m in moments)
    assert "เกม" in moments[0].meta["hashtags"] and "podcast" not in moments[0].meta["hashtags"]
    assert norm_word("เมื่อกี้!") == "เมื่อกี้"
    assert miner.snap_to_sentences([{**s, "spoken_end": True} for s in sents], 0, 2) == (0, 2)


@pytest.mark.parametrize("index", [-20, 4000])
def test_outside_editor_proposal_keeps_scored_range(index):
    result = miner._refine_result(SimpleNamespace(start_line=index, end_line=index), [], 2, 5, 0, 9, 20, 70)
    assert (result["lo"], result["hi"]) == (2, 5)


def test_failed_render_retries_then_reports_failure(tmp_path, monkeypatch):
    src = save(Source(name="render", kind="direct_url", url="fixture", rights_type="own", niche="gaming"))
    video = save(Video(source_id=src.id, external_id="failure", status="rendering"))
    moment = save(Moment(video_id=video.id, start_s=0, end_s=15))
    job = save(Job(kind="render_moment", lane="heavy", payload={"moment_id": moment.id},
                   status="running", attempts=1, max_attempts=2))

    def fail(*args, **kwargs):
        raise RuntimeError("encoder unavailable")

    monkeypatch.setattr(compositor, "render", fail)
    assert queue.REGISTRY["render_moment"].fn is pipeline.render_moment
    queue.run_one(job)
    with session() as s:
        retry = s.get(Job, job.id)
        assert retry.status == "queued" and "encoder unavailable" in retry.error
        assert s.get(Video, video.id).status == "rendering"
        retry.attempts, retry.status = 2, "running"
        save(retry, s)
    queue.run_one(retry)
    with session() as s:
        assert s.get(Job, job.id).status == s.get(Video, video.id).status == s.get(Moment, moment.id).status == "failed"
        clips = s.exec(select(Clip).where(Clip.video_id == video.id)).all()
        assert clips and len({c.variant for c in clips}) == len(clips)
        assert all(c.status == "failed" and "encoder unavailable" in c.error for c in clips)


def test_benchmark_cli_and_user_data_isolation(tmp_path):
    source, report, user_home = tmp_path / "เสียง.wav", tmp_path / "metrics.json", tmp_path / "user-home"
    write_audio(source, np.zeros(8000))
    command = [sys.executable, "-m", "autoshorts.benchmark", str(source), "--stage", "audio",
               "--seconds", "1", "--repeat", "2", "--output", str(report)]
    env = {**os.environ, "AUTOSHORTS_HOME": str(user_home)}
    subprocess.run(command, env=env, check=True, capture_output=True)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["duration_s"] == 0.5
    assert len(data["runs"]) == 2 and all(r["energy_bins"] == 5 and r["wall_s"] > 0 for r in data["runs"])
    assert not user_home.exists()
    assert subprocess.run(command, env=env, capture_output=True).returncode != 0


@pytest.mark.parametrize(("size", "layout"), [("320x180", "fit"), ("180x320", "full")])
def test_fixed_master_skips_tracking_and_preserves_layout(tmp_path, monkeypatch, size, layout):
    def forbidden(*_):
        pytest.fail("fixed layout entered tracking")

    monkeypatch.setattr(compositor, "scene_cuts", forbidden)
    monkeypatch.setattr(compositor.F, "analyze", forbidden)
    monkeypatch.setattr(compositor, "MW", 144)
    monkeypatch.setattr(compositor, "MH", 256)
    src = tmp_path / "fixture.mp4"
    media.ffmpeg("-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration=0.3", "-c:v", "libx264", str(src))
    video = Video(id=1, file_path=str(src))
    moment = Moment(id=1, video_id=1, start_s=0, end_s=0.3)
    master = compositor.build_master(video, moment, "fit", 0, 0.3, lambda *_: None)
    assert master.track and all(t[1] == layout for t in master.track)
    info = media.probe(master.path)
    assert info.width == 144 and info.height == 256 and abs(info.duration - 0.3) < 0.04


def test_decoder_without_first_frame_fails(tmp_path):
    reader = compositor.FrameReader(str(tmp_path / "missing.mp4"), 0, 30, (160, 90))
    try:
        with pytest.raises(RuntimeError, match="decoder produced no"):
            reader.get(0)
    finally:
        reader.close()


def test_pipeline_recovers_legacy_caches_and_retries_interrupted_asr(tmp_path, monkeypatch):
    from autoshorts import llm
    from autoshorts.config import paths

    wav = tmp_path / "source.wav"
    write_audio(wav, np.zeros(16000))
    src = save(Source(name="cache", kind="direct_url", url=str(wav), niche="gaming"))
    v = save(Video(source_id=src.id, external_id="cache", url=str(wav), file_path=str(wav)))
    work = paths().work / str(v.id)
    work.mkdir(parents=True, exist_ok=True)
    (work / "audio16k.wav").write_bytes(b"partial WAV")
    transcript = work / "transcript.json"
    transcript.write_bytes(b'{"words":')
    monkeypatch.setattr(llm, "unload", lambda: None)
    attempts = []

    def transcribe(path, dest, language, progress):
        assert media.valid_cached_audio(path) and language == "th"
        attempts.append(1)
        dest.write_text('{"words":', encoding="utf-8")
        if len(attempts) == 1:
            raise RuntimeError("interrupted")
        return {"language": "th", "duration": 1, "words": [], "sentences": []}

    monkeypatch.setattr(asr, "transcribe", transcribe)
    ctx = SimpleNamespace(progress=lambda *_: None)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.process_video(ctx, {"video_id": v.id})
    pipeline.process_video(ctx, {"video_id": v.id})
    assert len(attempts) == 2 and json.loads(transcript.read_text(encoding="utf-8"))["language"] == "th"
    with session() as s:
        assert s.get(Video, v.id).status == "skipped"


def test_media_diagnostics_keep_thai_and_tolerate_non_utf8_bytes():
    # FFmpeg stderr can also contain undecodable driver text on Windows.
    result = media.run([sys.executable, "-c", "import sys;sys.stderr.buffer.write('เสียง'.encode()+bytes([255]))"])
    assert result.stderr == "เสียง\ufffd"
