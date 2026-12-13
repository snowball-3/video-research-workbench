"""Command-line entry point: video -> Simplified Chinese SRT.

Usage examples:
    # 自动扫描 video/ 文件夹里的所有视频并逐个处理
    python -m src.main

    # 指定单个视频
    python -m src.main input.mp4 --out output.zh.srt --mode api
    python -m src.main input.mp4 --out output.zh.srt --mode ollama --ollama-model qwen2.5:7b
    python -m src.main input.mp4 --out output.zh.srt --keep-temp
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List

from . import __version__
from .audio import FfmpegNotFoundError, ensure_ffmpeg, extract_audio
from .srt import write_srt
from .transcribe import transcribe_audio
from .translate import Translator, build_translator, load_glossary

# 项目根目录（src 的上一级），以及默认视频文件夹
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "video"

# 支持自动识别的视频后缀
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv", ".webm", ".m4v", ".ts"}

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video_subtitle_translator",
        description="英文视频 -> 简体中文字幕（SRT），适合导入剪映。"
                    "不传 input 时自动扫描 video/ 文件夹。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", default=None,
                   help="本地视频文件；省略时自动处理 video/ 文件夹")
    p.add_argument("--out", type=Path, default=None,
                   help="输出 SRT 路径（仅单文件时有效）；省略时自动命名为 同名.zh.srt")
    p.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR,
                   help="自动扫描的视频文件夹")
    p.add_argument("--mode", choices=["source", "api", "qwen", "ollama"], default="ollama",
                   help="翻译模式：source=原文字幕；api=DeepSeek；qwen=阿里通义千问（中文更自然）；ollama=本地离线")

    # API options（服务商独立配置）
    p.add_argument("--api-model", default=None,
                   help="API 模型名（DeepSeek 可选 deepseek-v4-flash / deepseek-v4-pro）")
    p.add_argument("--api-base-url", default=None,
                   help="OpenAI 兼容端点，默认 DeepSeek；只使用可信服务地址")

    # Ollama options
    p.add_argument("--ollama-model", default="qwen2.5:7b",
                   help="Ollama 模式使用的模型名")
    p.add_argument("--ollama-host", default="http://localhost:11434",
                   help="Ollama 服务地址")

    # Whisper options
    p.add_argument("--whisper-model", default="base",
                   help="faster-whisper 模型大小：tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"],
                   help="识别设备")
    p.add_argument("--language", default="en", help="源语言（默认英文）")

    # General
    p.add_argument("--glossary", type=Path, default=None,
                   help="术语表 JSON 文件，例如 glossary.json")
    p.add_argument("--batch-size", type=int, default=20,
                   help="每批翻译的字幕条数")
    p.add_argument("--temp-dir", type=Path, default=None,
                   help="中间文件目录（默认系统临时目录下新建）")
    p.add_argument("--keep-temp", action="store_true",
                   help="保留中间文件（音频等），默认结束后清理")
    p.add_argument("--overwrite", action="store_true",
                   help="覆盖已存在的 .srt（默认跳过已生成过的视频）")
    p.add_argument("--no-wrap", action="store_true",
                   help="不自动对中文字幕换行/拆行")
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    return p


def discover_videos(args, log) -> List[Path]:
    """决定要处理哪些视频；input 可为本地路径或在线视频网址。"""
    if args.input is not None:
        raw = str(args.input).strip()
        if "://" in raw:
            log.error("只支持本地文件")
            return []
        inp = Path(raw)
        if inp.is_file():
            return [inp]
        candidate = args.video_dir / inp.name
        if candidate.is_file():
            log.info("在 %s 中找到：%s", args.video_dir, candidate.name)
            return [candidate]
        if inp.is_dir() or candidate.is_dir():
            log.error("输入是文件夹而不是视频文件：%s（请指定具体的视频文件）", args.input)
        else:
            log.error("找不到输入视频：%s", args.input)
        return []

    # 没给参数 -> 扫描 video/ 文件夹
    vdir = args.video_dir
    if not vdir.exists():
        log.error("视频文件夹不存在：%s\n请创建它并放入视频，或用 python -m src.main 你的视频.mp4", vdir)
        return []
    found = sorted(
        f for f in vdir.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS
    )
    if not found:
        log.error(
            "在 %s 里没有找到视频文件（支持：%s）。\n把视频放进该文件夹后再运行。",
            vdir, "、".join(sorted(VIDEO_EXTS)),
        )
    return found


def process_one(video: Path, out_path: Path, translator: Translator | None,
                args, log) -> bool:
    """Run the full pipeline for a single video. Returns True on success."""
    # 准备临时目录
    if args.temp_dir:
        temp_dir = Path(args.temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        created_temp = False
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="vst_"))
        created_temp = True
    log.info("临时目录：%s", temp_dir)

    try:
        # 1) 提取音频
        audio_path = extract_audio(video, temp_dir)
        # 2) 识别英文
        segments = transcribe_audio(
            audio_path,
            model_size=args.whisper_model,
            device=args.device,
            language=args.language,
        )
        if not segments:
            log.error("「%s」没有识别到语音内容，跳过。", video.name)
            return False
        # 3) 翻译
        log.info("使用「%s」模式翻译……", args.mode)
        translated = translator.translate_segments(segments) if translator else segments
        # 4) 输出 SRT（时间轴来自识别结果，不会错位）
        write_srt(translated, out_path, wrap=translator is not None and not args.no_wrap)
        log.info("完成：%s", out_path.resolve())
        return True
    finally:
        if args.keep_temp:
            log.info("已保留中间文件：%s", temp_dir)
        elif created_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("main")

    videos = discover_videos(args, log)
    if not videos:
        return 2

    if len(videos) > 1 and args.out is not None:
        log.warning("检测到多个视频，将忽略 --out，自动按「同名.zh.srt」命名。")
    log.info("待处理视频共 %d 个：%s", len(videos), "、".join(v.name for v in videos))

    # ffmpeg 检查（提前失败）
    try:
        ensure_ffmpeg()
    except FfmpegNotFoundError as exc:
        log.error(str(exc))
        return 3

    # 提前构建翻译器：缺 key 等问题在慢速识别之前就报错
    glossary = load_glossary(args.glossary)
    if glossary:
        log.info("已加载术语表 %d 条。", len(glossary))
    try:
        translator = None if args.mode == "source" else build_translator(
            mode=args.mode,
            glossary=glossary,
            api_model=args.api_model,
            api_base_url=args.api_base_url,
            ollama_model=args.ollama_model,
            ollama_host=args.ollama_host,
            batch_size=args.batch_size,
        )
    except RuntimeError as exc:
        log.error(str(exc))
        return 4

    ok = 0
    for i, video in enumerate(videos, 1):
        # 输出路径：单文件且指定了 --out 用之；否则同目录同名 .zh.srt
        if len(videos) == 1 and args.out is not None:
            out_path = args.out
        else:
            out_path = video.with_name(video.stem + (".source.srt" if args.mode == "source" else ".zh.srt"))

        if out_path.resolve() == video.resolve() or (out_path.exists() and out_path.samefile(video)):
            log.error("输出不能覆盖输入视频")
            return 2
        if out_path.exists() and not args.overwrite:
            log.info("[%d/%d] 已存在字幕，跳过：%s（加 --overwrite 可覆盖）",
                     i, len(videos), out_path.name)
            ok += 1
            continue

        log.info("===== [%d/%d] 处理：%s =====", i, len(videos), video.name)
        try:
            if process_one(video, out_path, translator, args, log):
                ok += 1
        except FfmpegNotFoundError as exc:
            log.error(str(exc))
            return 3
        except Exception as exc:  # noqa: BLE001 - 单个失败不影响其余
            log.error("处理「%s」时出错：%s", video.name, exc)

    log.info("全部完成：成功 %d / %d。", ok, len(videos))
    return 0 if ok == len(videos) else 6


if __name__ == "__main__":
    sys.exit(main())
