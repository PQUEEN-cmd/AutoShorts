from types import SimpleNamespace

import pytest

from autoshorts.gaming import GamingSettings, build_gaming_edl, is_gaming


def test_preserves_silence_and_visual_tail():
    words = [{"w": "กูเอาอยู่", "s": 2.0, "e": 3.0}]
    edl = build_gaming_edl(words, 0, 10, 12)
    assert edl.duration == 10
    assert edl.words[0].text == "กูเอาอยู่"
    assert edl.words[0].start == 2


def test_silent_clip():
    assert build_gaming_edl([], 1, 8, 10).duration == 7


@pytest.mark.parametrize("start,end,duration", [(-1, 2, 3), (2, 1, 3), (0, 4, 3), (0, float('nan'), 3)])
def test_invalid_range(start, end, duration):
    with pytest.raises(ValueError):
        build_gaming_edl([], start, end, duration)


def test_safe_defaults():
    settings = GamingSettings()
    assert settings.language == "th"
    assert settings.preserve_pauses
    assert not settings.censor_profanity
    assert not settings.auto_publish


def test_mode_is_opt_in():
    assert is_gaming(SimpleNamespace(niche="gaming"))
    assert not is_gaming(SimpleNamespace(niche="podcast"))
    assert not is_gaming(None)
