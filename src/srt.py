"""SRT formatting helpers: timestamp conversion, line wrapping, writing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from .models import SubtitleSegment

logger = logging.getLogger(__name__)

# 单行软上限（CJK 字符数）。短视频竖屏一行放 ~18 字比较舒服。
MAX_CHARS_PER_LINE = 18

# 可作为换行点的标点/空格
_BREAK_CHARS = "，。！？；、,.!?;… "


def format_timestamp(seconds: float) -> str:
    """秒(float) -> SRT 时间戳 HH:MM:SS,mmm。"""
    if seconds < 0:
        seconds = 0.0
    millis = int(round(seconds * 1000.0))
    hours, millis = divmod(millis, 3600 * 1000)
    minutes, millis = divmod(millis, 60 * 1000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def wrap_chinese(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> str:
    """把过长的中文字幕拆成均衡的两行；标点跟随上一行，不会落单。

    不丢字：拆分点尽量取靠近中间的标点，没有合适标点则在中间硬断。
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text

    n = len(text)
    target = n // 2  # 尽量两行等长

    # 在 [1, n-1) 范围内找最接近中点的标点作为断点（断点字符留在上一行）
    best = None
    for i, ch in enumerate(text):
        if i == 0 or i >= n - 1:
            continue
        if ch in _BREAK_CHARS:
            if best is None or abs(i - target) < abs(best - target):
                best = i

    if best is not None:
        first, second = text[: best + 1].strip(), text[best + 1 :].strip()
    else:
        first, second = text[:target].strip(), text[target:].strip()

    if not first:
        return second
    if not second:
        return first
    return first + "\n" + second


def build_srt(segments: List[SubtitleSegment], wrap: bool = True) -> str:
    """渲染为 SRT 字符串。"""
    blocks: List[str] = []
    for i, seg in enumerate(segments, start=1):
        body = seg.translated.strip() if seg.translated.strip() else seg.text.strip()
        if wrap:
            body = wrap_chinese(body)
        block = (
            f"{i}\n"
            f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n"
            f"{body}"
        )
        blocks.append(block)
    return "\n\n".join(blocks) + "\n"


def write_srt(segments: List[SubtitleSegment], out_path: Path,
              wrap: bool = True) -> Path:
    """写出 UTF-8(BOM) 编码的 SRT，最大化兼容剪映等编辑器。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_srt(segments, wrap=wrap)
    out_path.write_text(content, encoding="utf-8-sig")
    logger.info("已写出字幕：%s（%d 条）", out_path, len(segments))
    return out_path
