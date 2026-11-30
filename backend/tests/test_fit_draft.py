import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from autoshorts import media
from autoshorts.render import audio, fit_draft
from autoshorts.render.edl import Segment, from_ranges
from autoshorts.render.plan import Sfx
from autoshorts.render_trial import compare_media


def test_fit_draft_fractional_cut_and_sfx(tmp_path, monkeypatch):
    w, h, fps = 160, 284, 30
    monkeypatch.setattr(fit_draft, "W", w)
    monkeypatch.setattr(fit_draft, "H", h)
    master, mixed, cue = tmp_path / "master.mp4", tmp_path / "mix.m4a", tmp_path / "cue.wav"
    reference, candidate = tmp_path / "old.mp4", tmp_path / "new.mp4"
    segment = Segment(0.375, 1.375)
    media.ffmpeg("-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration=2", "-c:v", "libx264", str(master))
    media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=1200:duration=0.12", "-ar", "48000", "-ac", "2", str(cue))
    monkeypatch.setattr(audio.SFX, "path_for", lambda *_: cue)
    audio.build(str(master), from_ranges([], [(segment.src_start, segment.src_end, 1.0)]), mixed,
                sfx_events=[Sfx(0.4, "pop", 0)], music=None, has_audio=False, voice_chain=False, preserve_level=True)

    enc = media.video_encoder_args("x264")
    # Exercise the baseline BGR pipe and the production filter graph on the same master and audio packets.
    from autoshorts.render.compositor import FrameReader

    reader = FrameReader(str(master), segment.src_start, fps, (w, h))
    command = [media.ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-i", str(mixed), "-map", "0:v", "-map", "1:a", *enc, "-pix_fmt", "yuv420p",
               "-g", "60", "-c:a", "copy", "-shortest", str(reference)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for i in range(fps):
                proc.stdin.write(reader.get(segment.src_start + i / fps).tobytes())
            proc.stdin.close()
            assert proc.wait() == 0
    finally:
        reader.close()
    fit_draft.render_fit(SimpleNamespace(fps=fps, path=str(master), span0=0), segment, mixed, candidate, fps, enc,
                         lambda *_: None)
    comparison = compare_media(reference, candidate, fps)
    assert comparison["frame_times_match"] and comparison["decoded_audio_match"] and comparison["stream_properties_match"]
    assert comparison["ssim"] >= 0.99
    pcm = subprocess.check_output([media.ffmpeg_bin(), "-v", "error", "-i", str(candidate), "-map", "0:a:0",
                                   "-ac", "1", "-ar", "48000", "-f", "f32le", "-"])
    audible = np.flatnonzero(np.abs(np.frombuffer(pcm, dtype="<f4")) > 0.02)
    assert len(audible) and audible[0] / 48000 == pytest.approx(0.4, abs=1 / fps)


def test_requested_nvenc_falls_back_to_software(monkeypatch):
    monkeypatch.setattr(media, "encoders", lambda: {"libx264", "h264_nvenc"})
    monkeypatch.setattr(media, "encoder_works", lambda _: False)
    assert media.video_encoder_args("nvenc")[1] == "libx264"


@pytest.mark.parametrize("software_ok", [True, False])
def test_graph_retries_software_after_runtime_nvenc_failure(monkeypatch, software_ok):
    calls = []
    def assemble(master, segment, audio_path, out, frames, encoder, progress):
        calls.append(encoder[1])
        if encoder[1] == "h264_nvenc" or not software_ok:
            raise fit_draft.FitGraphError("encoder rejected frame size")

    monkeypatch.setattr(fit_draft, "render_fit", assemble)
    monkeypatch.setattr(fit_draft, "video_encoder_args", lambda *_: ["-c:v", "libx264"])
    ok, encoder, reason = fit_draft.try_render_fit(None, None, None, None, 30, ["-c:v", "h264_nvenc"], "10M", None)
    assert calls == ["h264_nvenc", "libx264"]
    assert ok == software_ok and encoder[1] == "libx264" and "h264_nvenc" in reason


def test_cancel_does_not_retry_the_graph(monkeypatch):
    def cancel(*_):
        raise InterruptedError("owner canceled")
    monkeypatch.setattr(fit_draft, "render_fit", cancel)
    with pytest.raises(InterruptedError):
        fit_draft.try_render_fit(None, None, None, None, 30, ["-c:v", "h264_nvenc"], "10M", None)
