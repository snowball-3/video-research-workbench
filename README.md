# Video Research Workbench · 视频研究工作台

[![CI](https://github.com/snowball-3/video-research-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/snowball-3/video-research-workbench/actions/workflows/ci.yml) · [MIT](LICENSE) · [Contributing / 参与贡献](CONTRIBUTING.md)

Turn local recordings into time-aligned subtitles and Chinese research notes. FFmpeg extracts audio, faster-whisper transcribes it locally, and an optional language model translates or organizes the transcript.

从本地音视频生成原文字幕、简体中文字幕和 Markdown 笔记。可以只做语音识别，也可以通过 Ollama 在本机整理摘要和学习笔记。这个公开版提供两个命令行入口，支持批处理。

## Install · 安装

Use Python 3.11 or 3.12 in a virtual environment. Install FFmpeg separately and make sure it is on your PATH.

~~~sh
ffmpeg -version
python -m pip install -r requirements.txt
python -m src.main --help
python -m src.notes --help
~~~

## Source subtitles · 原文字幕

~~~sh
python -m src.main talk.mp4 --mode source --language en --device cpu
~~~

The first run can download Whisper weights. Pass a local faster-whisper model directory to `--whisper-model` for offline use. No LLM or API key is required in source mode. The original timestamps are preserved in `talk.source.srt`.

~~~srt
1
00:00:00,000 --> 00:00:05,600
Welcome to the video research workbench. This is a short test of the local subtitle system.
~~~

## Chinese subtitles and notes · 翻译与笔记

Start Ollama locally and pull the model once. The default Ollama endpoint is localhost on port 11434.

~~~sh
ollama pull qwen2.5:7b
python -m src.main talk.mp4 --mode ollama --language en
python -m src.notes talk.mp4 --mode ollama --language en --style summary,notes --with-timestamps
~~~

Look for `talk.zh.srt` and `talk.doc.md` next to the input. Check generated claims against the recording. For a Chinese recording use `--language zh`. Put files in `video/` and omit the input to process a folder. Existing outputs are skipped unless you request `--overwrite`.

默认使用 CPU 和本机 Ollama。可用 `--style all` 生成摘要、笔记、文章和整理稿。只处理有权使用的音视频，分享前核对人名、数字与时间锚点。

## Optional hosted models

Cloud modes transmit transcript text to your provider and may incur charges. Set the matching environment variable in your shell. Do not commit keys. Use only a trusted endpoint if overriding the URL.

| Mode | Provider | Variable |
| --- | --- | --- |
| `--mode api` | DeepSeek | `DEEPSEEK_API_KEY` |
| `--mode qwen` | DashScope | `DASHSCOPE_API_KEY` |

## Tests

~~~sh
python -m unittest discover -s tests
~~~

Tests use synthetic segments and mock model responses. The suite runs without a GPU, downloaded models or provider keys.
