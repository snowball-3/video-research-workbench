"""Data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SubtitleSegment:
    """A single subtitle line with its time axis.

    Times are in seconds (float). ``text`` holds the source (English) text;
    ``translated`` holds the Simplified Chinese result once available.

    Multi-video A-share merge may set ``source_index`` (1-based part number)
    and ``local_start``/``local_end`` (clock inside that part). Defaults keep
    single-video behaviour identical to historical runs.
    """

    index: int
    start: float
    end: float
    text: str
    translated: str = field(default="")
    source_index: int = 0
    source_label: str = ""
    local_start: Optional[float] = None
    local_end: Optional[float] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def with_translation(self, translated: str) -> "SubtitleSegment":
        """Return a copy of this segment with a new translation."""
        return SubtitleSegment(
            index=self.index,
            start=self.start,
            end=self.end,
            text=self.text,
            translated=translated,
            source_index=self.source_index,
            source_label=self.source_label,
            local_start=self.local_start,
            local_end=self.local_end,
        )
