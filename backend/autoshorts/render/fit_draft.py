"""Assemble a straight fit-layout draft from its existing graded and blurred master."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ..media import HW_ENCODERS, atomic_output, ffmpeg_bin, ffprobe_bin, run, video_encoder_args
from .overlays import H, W


class FitGraphError(RuntimeError):
    """The media tool rejected this graph or produced an incomplete draft."""


def render_fit(master, segment, audio_path: Path, out: Path, frames: int, encoder: list[str], progress) -> None:
    fps = master.fps
    seek = max(0.0, segment.src_start - master.span0)
    # FrameReader starts a fresh CFR clock at this seek and holds the last
    # decoded frame at EOF. Keep the exact output frame count on fractional cuts.
    filters = (f"fps={fps},setpts=PTS-STARTPTS,scale=iw:ih:flags=bicubic,format=bgr24,"
               f"scale={W}:{H}:flags=bilinear,format=yuv420p,setsar=1,"
               f"tpad=stop_mode=clone:stop_duration={frames / fps:.6f},trim=end_frame={frames}")
    with atomic_output(out) as temp, tempfile.TemporaryFile() as errors:
        cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-progress", "pipe:1",
               "-filter_threads", "2",
               "-ss", f"{seek:.3f}", "-i", master.path, "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0",
               "-vf", filters, *encoder, "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(int(fps * 2)),
               "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(temp)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True) as proc:
            try:
                for line in proc.stdout:
                    key, _, value = line.strip().partition("=")
                    if key == "frame" and value.strip().isdigit():
                        progress(0.5 + 0.49 * min(1.0, int(value) / frames), "assembling fit draft")
                rc = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
        if rc:
            errors.seek(0, 2)
            errors.seek(max(0, errors.tell() - 1500))
            raise FitGraphError(errors.read().decode(errors="replace"))
        checked = run([ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
                       "-of", "default=nw=1:nk=1", str(temp)], check=False)
        if checked.returncode or checked.stdout.strip() != str(frames):
            raise FitGraphError(f"Expected {frames} frames, got {checked.stdout.strip()!r}")


def try_render_fit(master, segment, audio_path, out, frames, encoder, bitrate, progress):
    """Return the selected encoder and diagnostics; cancellation or other exceptions propagate."""
    errors = []
    for _ in range(2):
        try:
            render_fit(master, segment, audio_path, out, frames, encoder, progress)
            return True, encoder, " | ".join(errors)
        except FitGraphError as exc:
            errors.append(f"{encoder[1]}: {exc}")
            if encoder[1] not in HW_ENCODERS:
                break
            encoder = video_encoder_args("x264", bitrate)
    return False, encoder, " | ".join(errors)
