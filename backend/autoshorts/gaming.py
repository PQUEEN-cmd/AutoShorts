"""Opt-in gaming mode helpers."""
import math
from dataclasses import dataclass

from .render.edl import from_ranges

AI_COMEDY_VERSION = "0.1.1-alpha.1"


def is_gaming(source) -> bool:
    return (getattr(source, "niche", "") or "").strip().lower() == "gaming"


@dataclass(frozen=True)
class GamingSettings:
    language: str = "th"
    preserve_pauses: bool = True
    censor_profanity: bool = False
    auto_publish: bool = False


def build_gaming_edl(words: list[dict], start: float, end: float, duration: float):
    """Preserve the entire selected visual moment, including silence."""
    if not all(math.isfinite(v) for v in (start, end, duration)):
        raise ValueError("Non-finite time")
    if not 0 <= start < end <= duration or end - start <= 0.04:
        raise ValueError("Invalid source range")
    return from_ranges(words, [(start, end, 1.0)])
