"""把视频（如抖音口播）转成「知识文档」的命令行工具。

复用字幕工具的前半段：ffmpeg 提音频 -> faster-whisper 识别（默认中文）。
然后用 digest 把逐字稿重组成 Markdown 知识文档（可选多种风格）。

用法示例：
    # 自动扫描 video/ 文件夹，生成默认风格（学习笔记）
    python -m src.notes

    # 指定视频 + 多种风格
    python -m src.notes a.mp4 --style summary,notes,article

    # 全部四种风格 + 带时间戳锚点
    python -m src.notes a.mp4 --style all --with-timestamps

    # 英文视频也行（识别语言设 en）
    python -m src.notes talk.mp4 --language en --style article
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__
from .audio import FfmpegNotFoundError, ensure_ffmpeg, extract_audio
from .transcribe import transcribe_audio
from .digest import Digester, STYLES, assemble_document, parse_styles
from .main import DEFAULT_VIDEO_DIR, VIDEO_EXTS, discover_videos

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video_subtitle_translator.notes",
        description="视频（抖音口播等）-> 中文知识文档（Markdown）。"
                    "不传 input 时自动扫描 video/ 文件夹。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", default=None,
                   help="本地视频；省略时自动处理 video/ 内所有视频")
    p.add_argument("--out", type=Path, default=None,
                   help="输出 .md 路径（仅单文件时有效）；省略时自动命名 同名.doc.md")
    p.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR,
                   help="自动扫描的视频文件夹")
    p.add_argument("--style", default="notes",
                   help="文档风格，逗号分隔或 all：summary/notes/article/transcript")
    p.add_argument("--with-timestamps", action="store_true",
                   help="给模型提供时间戳（摘要里可能出现 mm:ss 锚点）")

    p.add_argument("--mode", choices=["api", "qwen", "ollama"], default="ollama",
                   help="生成模式：api=DeepSeek；qwen=阿里通义千问（中文更自然）；ollama=本地离线")
    p.add_argument("--api-model", default=None, help="API 模型名")
    p.add_argument("--api-base-url", default=None, help="OpenAI 兼容端点")
    p.add_argument("--ollama-model", default="qwen2.5:7b", help="Ollama 模型名")
    p.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama 地址")

    p.add_argument("--whisper-model", default="small",
                   help="识别模型：tiny/base/small/medium/large-v3（中文建议 small 以上）")
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    p.add_argument("--language", default="zh", help="识别语言（抖音中文用 zh；英文用 en）")

    p.add_argument("--temp-dir", type=Path, default=None, help="中间文件目录")
    p.add_argument("--keep-temp", action="store_true", help="保留中间文件")
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在的 .md")
    p.add_argument("-v", "--verbose", action="store_true", help="调试日志")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def process_one(video: Path, out_path: Path, digester: Digester,
                styles, args, log) -> bool:
    if args.temp_dir:
        temp_dir = Path(args.temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        created_temp = False
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="vst_notes_"))
        created_temp = True
    log.info("临时目录：%s", temp_dir)

    try:
        audio_path = extract_audio(video, temp_dir)
        segments = transcribe_audio(
            audio_path, model_size=args.whisper_model,
            device=args.device, language=args.language,
        )
        if not segments:
            log.error("「%s」没有识别到语音内容，跳过。", video.name)
            return False

        log.info("用「%s」模式生成文档，风格：%s",
                 args.mode, "、".join(STYLES.get(s, s) for s in styles))
        results = digester.make(segments, styles, with_time=args.with_timestamps)

        dur = segments[-1].end if segments else 0
        meta_parts = []
        meta_parts.append(f"来源视频：{video.name}　时长约 {int(dur // 60)} 分 {int(dur % 60)} 秒　"
                          f"识别语言：{args.language}　由 {args.mode} 模型生成")
        meta = "　".join(meta_parts)
        doc = assemble_document(video.stem, results, meta=meta)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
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
        format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S",
    )
    log = logging.getLogger("notes")

    styles = parse_styles(args.style)
    videos = discover_videos(args, log)
    if not videos:
        return 2
    if len(videos) > 1 and args.out is not None:
        log.warning("检测到多个视频，将忽略 --out，自动按「同名.doc.md」命名。")
    log.info("待处理 %d 个视频，输出风格：%s",
             len(videos), "、".join(STYLES.get(s, s) for s in styles))

    try:
        ensure_ffmpeg()
    except FfmpegNotFoundError as exc:
        log.error(str(exc))
        return 3

    try:
        digester = Digester(
            mode=args.mode, api_model=args.api_model, api_base_url=args.api_base_url,
            ollama_model=args.ollama_model, ollama_host=args.ollama_host,
        )
    except (RuntimeError, ValueError) as exc:
        log.error(str(exc))
        return 4

    ok = 0
    for i, video in enumerate(videos, 1):
        if len(videos) == 1 and args.out is not None:
            out_path = args.out
        else:
            out_path = video.with_name(video.stem + ".doc.md")
        if out_path.resolve() == video.resolve() or (out_path.exists() and out_path.samefile(video)):
            log.error("输出不能覆盖输入视频")
            return 2
        if out_path.exists() and not args.overwrite:
            log.info("[%d/%d] 已存在文档，跳过：%s（加 --overwrite 可覆盖）",
                     i, len(videos), out_path.name)
            ok += 1
            continue
        log.info("===== [%d/%d] 处理：%s =====", i, len(videos), video.name)
        try:
            if process_one(video, out_path, digester, styles, args, log):
                ok += 1
        except FfmpegNotFoundError as exc:
            log.error(str(exc))
            return 3
        except Exception as exc:  # noqa: BLE001
            log.error("处理「%s」时出错：%s", video.name, exc)

    log.info("全部完成：成功 %d / %d。", ok, len(videos))
    return 0 if ok == len(videos) else 6


if __name__ == "__main__":
    sys.exit(main())
