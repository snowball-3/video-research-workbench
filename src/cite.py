"""Shared citation / time-label helpers for transcript and claim anchors.

Single-video labels stay ``[MM:SS]``. Multi-video parts use ``[P2 MM:SS]``
where ``MM:SS`` is the local clock inside that part (not the merged offset).
"""

from __future__ import annotations

from typing import Any, Optional


def mmss(seconds: float) -> str:
    seconds = max(0, int(float(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _unpack_segment(obj: Any) -> tuple[int, str, Optional[float], float]:
    if isinstance(obj, dict):
        source_index = int(obj.get("source_index") or 0)
        source_label = str(obj.get("source_label") or "")
        local_raw = obj.get("local_start", None)
        local_start = float(local_raw) if local_raw is not None else None
        start = float(obj.get("start", 0) or 0)
    else:
        source_index = int(getattr(obj, "source_index", 0) or 0)
        source_label = str(getattr(obj, "source_label", "") or "")
        local_raw = getattr(obj, "local_start", None)
        local_start = float(local_raw) if local_raw is not None else None
        start = float(getattr(obj, "start", 0) or 0)
    return source_index, source_label, local_start, start


def format_time_label(
    start: float = 0.0,
    *,
    source_index: int = 0,
    source_label: str = "",
    local_start: Optional[float] = None,
    segment: Any = None,
) -> str:
    """Return the inside-bracket label (no surrounding ``[]``).

    - Single video / missing source fields → ``03:15``
    - Multi part → ``P2 03:15`` (local clock)
    """
    if segment is not None:
        source_index, source_label, local_start, start = _unpack_segment(segment)
    clock = local_start if local_start is not None else start
    stamp = mmss(clock)
    if int(source_index or 0) > 0:
        prefix = (source_label or f"P{int(source_index)}").strip()
        return f"{prefix} {stamp}"
    return stamp


def bracket_time_label(segment: Any = None, **kwargs) -> str:
    return f"[{format_time_label(segment=segment, **kwargs)}]"
