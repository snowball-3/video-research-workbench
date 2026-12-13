"""Speech-to-text using faster-whisper (local)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, List, Optional

from .models import SubtitleSegment

logger = logging.getLogger(__name__)
_TRANSCRIBE_REV = "2026-07-05-r3"


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []

    def add(path: Path | None) -> None:
        if not path:
            return
        try:
            path = path.resolve()
        except OSError:
            path = Path(path)
        if path not in roots:
            roots.append(path)

    add(Path(os.environ["HUGGINGFACE_HUB_CACHE"]) if os.environ.get("HUGGINGFACE_HUB_CACHE") else None)
    add(Path(os.environ["HF_HUB_CACHE"]) if os.environ.get("HF_HUB_CACHE") else None)
    if os.environ.get("HF_HOME"):
        add(Path(os.environ["HF_HOME"]) / "hub")
    add(Path.home() / ".cache" / "huggingface" / "hub")
    if os.environ.get("LOCALAPPDATA"):
        add(Path(os.environ["LOCALAPPDATA"]) / "huggingface" / "hub")
    return roots


def _looks_like_model_snapshot(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "model.bin").is_file()
        and (path / "tokenizer.json").is_file()
        and (path / "config.json").is_file()
    )


def _resolve_local_model_path(model_size: str) -> Path | None:
    raw = Path(model_size)
    if raw.exists():
        return raw

    repo_id = model_size if "/" in model_size else f"Systran/faster-whisper-{model_size}"
    repo_dir_name = "models--" + repo_id.replace("/", "--")

    for root in _hf_cache_roots():
        repo_dir = root / repo_dir_name
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
            snap = repo_dir / "snapshots" / rev
            if _looks_like_model_snapshot(snap):
                return snap

        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        candidates = [p for p in snapshots_dir.iterdir() if _looks_like_model_snapshot(p)]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]

    return None


_MAX_HOTWORDS = 48
_MAX_HOTWORD_LEN = 16


def _bounded_hotwords(hotwords: list[str] | tuple[str, ...] | None) -> list[str] | None:
    if not hotwords:
        return None
    out: list[str] = []
    seen = set()
    for raw in hotwords:
        w = str(raw or "").strip()
        if not w or len(w) > _MAX_HOTWORD_LEN or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= _MAX_HOTWORDS:
            break
    return out or None


def _run_transcribe(model, audio_path: Path, language: str, vad_filter: bool,
                    initial_prompt: str | None = None,
                    hotwords: list[str] | tuple[str, ...] | None = None):
    kwargs = dict(
        language=language,
        beam_size=5,
        vad_filter=vad_filter,
    )
    # Bounded securities hotwords/prompt for A-share ASR; never unbounded.
    if initial_prompt:
        prompt = str(initial_prompt).strip()[:220]
        if prompt:
            kwargs["initial_prompt"] = prompt
    words = _bounded_hotwords(hotwords)
    if words:
        # faster-whisper 的 hotwords 必须是字符串：它内部执行
        # tokenizer.encode(" " + hotwords.strip())，且发生在消费 segment
        # 生成器时，传列表会绕过下方的回退逻辑直接抛错。
        kwargs["hotwords"] = " ".join(words)

    try:
        return model.transcribe(str(audio_path), **kwargs)
    except TypeError:
        # Older faster-whisper builds may not accept hotwords=...
        if "hotwords" in kwargs:
            kwargs.pop("hotwords", None)
            logger.info("当前 faster-whisper 不支持 hotwords，已回退 initial_prompt-only")
            return model.transcribe(str(audio_path), **kwargs)
        raise
    except Exception as exc:
        # Never leak model path / absolute cache paths in raised user-facing text.
        safe = type(exc).__name__
        logger.warning("transcribe failed (%s); retry without hotwords if present", safe)
        if "hotwords" in kwargs:
            kwargs.pop("hotwords", None)
            try:
                return model.transcribe(str(audio_path), **kwargs)
            except Exception as exc2:
                raise RuntimeError(f"语音识别失败：{type(exc2).__name__}") from None
        raise RuntimeError(f"语音识别失败：{safe}") from None


def _enable_hf_offline_mode() -> None:
    """When a local Hugging Face snapshot is available, prevent metadata network checks."""
    if not os.environ.get("HF_HUB_OFFLINE"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        logger.info("已启用 Hugging Face 离线模式：HF_HUB_OFFLINE=1")
    if not os.environ.get("TRANSFORMERS_OFFLINE"):
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "auto",
    language: str = "en",
    initial_prompt: str | None = None,
    hotwords: list[str] | tuple[str, ...] | None = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> List[SubtitleSegment]:
    """Transcribe audio into timed subtitle segments.

    Parameters
    ----------
    model_size:
        faster-whisper model name, e.g. ``tiny``, ``base``, ``small``,
        ``medium``, ``large-v3``. Larger = more accurate but slower.
    device:
        ``"auto"``, ``"cpu"`` or ``"cuda"``.
    compute_type:
        ``"auto"`` picks a sensible default (int8 on CPU, float16 on GPU).
    initial_prompt:
        Optional bounded bias text (e.g. securities lexicon). Max 220 chars.
    hotwords:
        Optional bounded list of ASR hotwords (max 48 × 16 chars). Older
        faster-whisper versions ignore this via TypeError fallback.
    cancel_check:
        Optional callback invoked once per decoded segment. Raise to abort
        cooperatively (e.g. ``job_cancel.raise_if_cancelled``).
    """
    if device == "auto":
        device = "cpu"
    if compute_type == "auto":
        compute_type = "int8" if device == "cpu" else "float16"

    logger.info(
        "识别器版本：%s；加载 faster-whisper 模型：%s（device=%s, compute_type=%s）",
        _TRANSCRIBE_REV, model_size, device, compute_type,
    )

    # 必须在 import faster_whisper 之前解析本地缓存并设置离线环境变量：
    # huggingface_hub / tokenizers 会在被导入的那一刻读取 HF_HUB_OFFLINE 等
    # 环境变量并缓存为进程级常量，导入之后再设置该变量不会生效（尤其是在
    # 常驻的 web 服务进程里，faster_whisper 只会被 import 一次）。
    model_source = _resolve_local_model_path(model_size)
    if model_source is not None:
        logger.info("检测到本地模型缓存，离线加载：%s", model_source)
        _enable_hf_offline_mode()
    else:
        logger.info("当前模型无本地缓存，将按在线模式加载：%s", model_size)

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "未安装 faster-whisper。请运行：pip install faster-whisper"
        ) from exc

    source = str(model_source) if model_source is not None else model_size
    logger.info("准备初始化 WhisperModel：source=%s", source)
    try:
        model = WhisperModel(
            source,
            device=device,
            compute_type=compute_type,
            local_files_only=model_source is not None,
        )
        logger.info("WhisperModel 初始化完成：source=%s", source)
    except Exception as exc:
        msg = f"{model_size}: {type(exc).__name__}: {exc}"
        if "network error" in str(exc).lower():
            raise RuntimeError(
                "faster-whisper 模型加载失败（网络错误）。"
                "如果你需要首次下载 medium，请确保当前终端没有设置 HF_HUB_OFFLINE=1，"
                "并可设置 HF_ENDPOINT=https://hf-mirror.com 后重试。\n"
                + msg
            ) from exc
        raise RuntimeError("faster-whisper 模型加载失败：\n" + msg) from exc

    try:
        logger.info("开始识别语音……（vad_filter=True）")
        segments_iter, info = _run_transcribe(
            model, audio_path, language, vad_filter=True,
            initial_prompt=initial_prompt, hotwords=hotwords)
    except Exception as exc:
        # Avoid logging absolute model paths from exception text.
        err_true = f"{model_size} transcribe(vad=True): {type(exc).__name__}"
        logger.warning("识别失败：%s", err_true)
        try:
            logger.warning("改用 vad_filter=False 重试：%s", model_size)
            segments_iter, info = _run_transcribe(
                model, audio_path, language, vad_filter=False,
                initial_prompt=initial_prompt, hotwords=hotwords)
        except Exception as exc2:
            err_false = f"{model_size} transcribe(vad=False): {type(exc2).__name__}: {exc2}"
            logger.warning("识别失败：%s", err_false)
            if "network error" in err_true.lower() or "network error" in err_false.lower():
                raise RuntimeError(
                    "faster-whisper 识别失败（网络错误）。"
                    "如果你需要首次下载 medium，请确保当前终端没有设置 HF_HUB_OFFLINE=1，"
                    "并可设置 HF_ENDPOINT=https://hf-mirror.com 后重试。\n"
                    + err_true + "\n" + err_false
                ) from exc2
            raise RuntimeError(
                "faster-whisper 识别失败：\n" + err_true + "\n" + err_false
            ) from exc2

    logger.info(
        "识别语言：%s（置信度 %.2f）",
        getattr(info, "language", language),
        getattr(info, "language_probability", 0.0),
    )

    segments: List[SubtitleSegment] = []
    for i, seg in enumerate(segments_iter, start=1):
        if cancel_check is not None:
            cancel_check()
        text = (seg.text or "").strip()
        if not text:
            continue
        segments.append(
            SubtitleSegment(
                index=len(segments) + 1,
                start=float(seg.start),
                end=float(seg.end),
                text=text,
            )
        )
        logger.info("  [%02d] %6.2f-%6.2f  %s", i, seg.start, seg.end, text)

    logger.info("识别完成，共 %d 条字幕。", len(segments))
    return segments
