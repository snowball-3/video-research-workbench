"""Audio extraction using ffmpeg."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class FfmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg executable cannot be located."""


_INSTALL_HINT = (
    "找不到 ffmpeg，请先安装并加入 PATH。\n"
    "也可直接设置环境变量 VST_FFMPEG 或 FFMPEG_PATH 指向 ffmpeg.exe。\n"
    "Windows 安装方法（任选其一）：\n"
    "  1) winget install Gyan.FFmpeg\n"
    "  2) choco install ffmpeg\n"
    "  3) 从 https://www.gyan.dev/ffmpeg/builds/ 下载，解压后把 bin 目录加入系统 PATH。\n"
    "安装完成后，重新打开终端并运行 `ffmpeg -version` 确认可用。"
)


def _path_looks_usable(raw: str | Path) -> bool:
    """Accept normal files and Windows symlink shims such as WinGet Links."""
    return os.path.lexists(str(raw))


def _candidate_from_project_local() -> str | None:
    """Prefer a project-local ffmpeg.exe copy when Windows blocks AppData binaries."""
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "ffmpeg.exe",
        root / "tools" / "ffmpeg.exe",
        root / "bin" / "ffmpeg.exe",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def _candidate_from_env() -> str | None:
    """Prefer an explicit executable path when the user configured one."""
    for key in ("VST_FFMPEG", "FFMPEG_PATH"):
        raw = (os.environ.get(key) or "").strip().strip('"')
        # 显式环境变量优先级最高：用户已经明确指定了可执行文件位置，
        # 即使 Windows 对符号链接/快捷方式的存在性判断不稳定，也先尝试使用。
        if raw:
            return raw
    return None


def _candidate_from_windows_defaults() -> str | None:
    """Fallback for common Windows install locations when PATH is stale."""
    home = Path.home()
    candidates = [
        home / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        home / "scoop" / "shims" / "ffmpeg.exe",
    ]
    for path in candidates:
        if _path_looks_usable(path):
            return str(path)
    return None


def _ffmpeg_runs(exe: str) -> bool:
    """Check whether the current process can actually execute this ffmpeg binary."""
    try:
        proc = subprocess.run(
            [exe, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return False
    return proc.returncode == 0


def ensure_ffmpeg() -> str:
    """Return the path to ffmpeg, or raise a helpful error if missing."""
    candidates = [
        _candidate_from_project_local(),
        _candidate_from_env(),
        shutil.which("ffmpeg"),
        _candidate_from_windows_defaults(),
    ]
    checked: list[str] = []
    for exe in candidates:
        if not exe or exe in checked:
            continue
        checked.append(exe)
        if _ffmpeg_runs(exe):
            return exe

    configured = _candidate_from_env()
    hint = _INSTALL_HINT
    if configured:
        hint += f"\n当前环境变量指定的是：{configured}"
    local = _candidate_from_project_local()
    if local:
        hint += f"\n项目内检测到本地 ffmpeg，但当前进程仍无法执行：{local}"
    raise FfmpegNotFoundError(hint)


def probe_video_decode(video_path: Path, *, timeout_seconds: int = 20) -> bool:
    """Decode one video frame with FFmpeg without producing an output file.

    This is a bounded compatibility gate for browser-archived H.265 media.  It
    deliberately returns only a boolean and never exposes FFmpeg stderr or the
    absolute archive path to the extension-facing API.
    """
    ffmpeg = ensure_ffmpeg()
    video_path = Path(video_path)
    if video_path.is_symlink() or not video_path.is_file():
        return False
    timeout = max(1, min(int(timeout_seconds), 60))
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-i", str(video_path),
        "-map", "0:v:0",
        "-frames:v", "1",
        "-f", "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def extract_audio(video_path: Path, out_dir: Path) -> Path:
    """Extract a 16kHz mono WAV from ``video_path`` into ``out_dir``.

    16kHz mono PCM is what Whisper-family models expect, and it keeps the
    intermediate file small.
    """
    ffmpeg = ensure_ffmpeg()

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"找不到输入视频：{video_path}")
    if not video_path.is_file():
        # 目录或其它非普通文件会让 ffmpeg 报出难懂的错误
        # （Linux 上是 "Is a directory"，Windows 上是 "Illegal byte sequence"），
        # 这里提前拦截并给出清晰提示。
        raise ValueError(f"输入不是视频文件（看起来是文件夹）：{video_path}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = out_dir / f"{video_path.stem}.wav"

    cmd = [
        ffmpeg,
        "-y",                 # overwrite
        "-i", str(video_path),
        "-vn",                # no video
        "-ac", "1",           # mono
        "-ar", "16000",       # 16 kHz
        "-acodec", "pcm_s16le",
        str(audio_path),
    ]

    logger.info("提取音频：%s -> %s", video_path.name, audio_path.name)
    # 用 utf-8 + errors="replace" 解码 ffmpeg 输出，避免在中文(GBK)系统上
    # 因为 ffmpeg 日志含非 GBK 字节而抛 UnicodeDecodeError（仅影响日志，不影响转码）。
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        configured = os.environ.get("VST_FFMPEG") or os.environ.get("FFMPEG_PATH")
        hint = _INSTALL_HINT
        if configured:
            hint += f"\n当前环境变量指定的是：{configured}"
        raise FfmpegNotFoundError(hint) from exc
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg 提取音频失败：\n" + (proc.stderr or "").strip()
        )

    if not audio_path.exists():
        raise RuntimeError("ffmpeg 执行成功但未生成音频文件。")

    return audio_path
