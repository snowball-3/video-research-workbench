"""Translation backends: API (OpenAI-compatible) and Ollama (local).

两个后端都按“连续对话”分批翻译，并保证输出条数与输入条数一一对应
（含数量不匹配时的重试 + 逐条降级 + 强制对齐）。
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from . import providers
from .llm_usage import UsageTracker
from .models import SubtitleSegment

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
你是专业的英文到简体中文视频字幕翻译，尤其擅长科技、AI、商业、投资类访谈与短视频。
你拿到的是一段【连续口语对话/独白】被按时间切成的多条字幕（顺序排列，每条对应一小段时间）。

翻译要求：
1. 先把这些字幕当成一整段对话通读、理解上下文，再逐条翻译；让相邻字幕读起来连贯、通顺、像中文里自然说出来的话。
2. 翻成地道、口语化的简体中文，符合中文表达习惯。绝不逐词硬译，绝不保留英式语序（如“正在变得更糟”→“越来越糟”）。
3. 保持说话人的语气与情绪：口语、随意、激动、甚至带脏话时，照样翻得自然有力，不要书面化、不要软化、不要消音。
4. 充分利用上下文修正明显的语音识别错误（听错的词、错断的句），但绝不编造原文没有的信息。
5. 保留专有名词（人名、公司、产品、机构名）；不常见的可中英并列，如“战略对话研究所（ISD）”。
6. 每条字幕必须与输入严格一一对应：不能合并、不能拆分、不能增减条数、不能改变顺序。
   当一句话被切成两条时，分别译出各自那半句，并让两条拼起来读着通顺。
7. 每条尽量简短，适合手机竖屏单行显示；太长就压缩措辞，但不要漏意思。
8. 只返回一个 JSON 对象，格式为 {"items": [...]}；items 数组长度必须与输入字幕数量完全一致，
   每一项是对象且只含字段 translated_text。不要输出 JSON 以外的任何解释、标注或多余文字，
   除 items 外不要添加别的字段。"""


def _build_user_prompt(texts: List[str], glossary: Dict[str, str],
                       prev_ctx: Optional[List[str]] = None,
                       next_ctx: Optional[List[str]] = None) -> str:
    """组装每批的 user prompt（含术语表与前后文，仅供理解、不翻译）。"""
    blocks: List[str] = []

    if glossary:
        pairs = "\n".join(f'- "{en}" -> "{zh}"' for en, zh in glossary.items())
        blocks.append("术语表（出现时必须使用以下固定译法）：\n" + pairs)

    if prev_ctx:
        blocks.append("【上文，仅帮助你理解，不要翻译、不要出现在输出里】：\n"
                      + "\n".join(prev_ctx))
    if next_ctx:
        blocks.append("【下文，仅帮助你理解，不要翻译、不要出现在输出里】：\n"
                      + "\n".join(next_ctx))

    indexed = [{"id": i, "text": t} for i, t in enumerate(texts)]
    payload = json.dumps(indexed, ensure_ascii=False, indent=2)
    blocks.append(
        f"请翻译下面这 {len(texts)} 条【需要翻译】的字幕（它们是连续对话的一部分）。\n"
        f"输入（JSON 数组，每项含 id 和 text）：\n{payload}\n\n"
        f"返回一个 JSON 对象，格式为 {{\"items\": [...]}}；items 长度必须为 {len(texts)}，顺序与输入一致，"
        f"每项格式为 {{\"translated_text\": \"...\"}}。除 items 外不要有别的字段。"
    )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Glossary
# ---------------------------------------------------------------------------

def load_glossary(path: Optional[Path]) -> Dict[str, str]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        logger.warning("术语表文件不存在，已忽略：%s", path)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("术语表解析失败（不是合法 JSON），已忽略：%s", exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("术语表格式应为 {英文: 中文} 对象，已忽略。")
        return {}
    return {str(k): str(v) for k, v in data.items()}


def apply_glossary(text: str, glossary: Dict[str, str]) -> str:
    """对最终中文做一次术语强制替换兜底（大小写不敏感）。"""
    if not glossary:
        return text
    for en, zh in glossary.items():
        if not en:
            continue
        text = re.sub(re.escape(en), zh, text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _from_parsed_json(data) -> Optional[list]:
    """把 json.loads 的结果尽量收敛成一个列表。

    正常情况是 {"items": [...]}；但模型偶尔会为了迎合 json_object 的
    "必须是对象"要求，把结果包成以序号为 key 的对象（如 {"0": {...}, "1": {...}}），
    这里再兜底转换一次，避免整批直接判失败。
    """
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return v
        if data and all(str(k).lstrip("-").isdigit() for k in data.keys()):
            try:
                return [data[k] for k in sorted(data.keys(), key=lambda x: int(x))]
            except Exception:  # noqa: BLE001
                return None
    return None


def _extract_json_array(raw: str) -> Optional[list]:
    """尽力从模型响应里解析出一个 JSON 数组。"""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        data = json.loads(raw)
        result = _from_parsed_json(data)
        if result is not None:
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r"[\[{].*[\]}]", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            result = _from_parsed_json(data)
            if result is not None:
                return result
        except json.JSONDecodeError:
            return None
    return None


def _coerce_translations(data: list) -> List[str]:
    out: List[str] = []
    for item in data:
        if isinstance(item, dict):
            val = item.get("translated_text")
            if val is None:
                for k in ("text", "translation", "zh", "result"):
                    if k in item:
                        val = item[k]
                        break
            out.append("" if val is None else str(val).strip())
        else:
            out.append(str(item).strip())
    return out


# ---------------------------------------------------------------------------
# Translator base + backends
# ---------------------------------------------------------------------------

class Translator:
    """基类。子类实现 ``_translate_batch``。"""

    # 批次边界额外携带的上下文条数（仅供模型理解，不翻译）
    CONTEXT_LINES = 4

    def __init__(self, glossary: Optional[Dict[str, str]] = None,
                 batch_size: int = 24, max_retries: int = 2):
        self.glossary = glossary or {}
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)

    def _translate_batch(self, texts: List[str],
                         prev_ctx: Optional[List[str]] = None,
                         next_ctx: Optional[List[str]] = None) -> List[str]:
        raise NotImplementedError

    def translate_segments(
        self, segments: List[SubtitleSegment]
    ) -> List[SubtitleSegment]:
        """翻译全部片段，保持顺序和时间轴。"""
        results: List[SubtitleSegment] = []
        all_texts = [s.text for s in segments]
        total = len(segments)
        c = self.CONTEXT_LINES
        for start in range(0, total, self.batch_size):
            batch = segments[start : start + self.batch_size]
            end = start + len(batch)
            texts = [s.text for s in batch]
            prev_ctx = all_texts[max(0, start - c):start]
            next_ctx = all_texts[end:end + c]
            logger.info("翻译第 %d-%d / %d 条……", start + 1, end, total)
            translations = self._translate_with_retry(texts, prev_ctx, next_ctx)
            for seg, zh in zip(batch, translations):
                zh = apply_glossary(zh, self.glossary)
                results.append(seg.with_translation(zh))
        return results

    def _translate_with_retry(self, texts: List[str],
                              prev_ctx: List[str],
                              next_ctx: List[str]) -> List[str]:
        last_result: List[str] = []
        for attempt in range(self.max_retries + 1):
            try:
                out = self._translate_batch(texts, prev_ctx, next_ctx)
            except Exception as exc:  # noqa: BLE001
                logger.warning("翻译请求失败（第 %d 次）：%s", attempt + 1, exc)
                out = []
            if len(out) == len(texts) and all(t for t in out):
                return out
            last_result = out
            if attempt < self.max_retries:
                logger.warning("返回数量/内容不匹配（期望 %d，得到 %d），重试中……",
                               len(texts), len(out))
                if len(texts) > 1 and attempt == self.max_retries - 1:
                    return self._translate_one_by_one(texts, prev_ctx, next_ctx)
        logger.warning("多次重试后仍不匹配，使用降级对齐（缺失项回退为原文）。")
        return self._align(texts, last_result)

    def _translate_one_by_one(self, texts: List[str],
                              prev_ctx: List[str],
                              next_ctx: List[str]) -> List[str]:
        logger.info("降级为逐条翻译以保证对齐……")
        out: List[str] = []
        for idx, t in enumerate(texts):
            # 逐条时也带上同批的邻居作为上下文
            p = (prev_ctx + texts[:idx])[-self.CONTEXT_LINES:]
            n = (texts[idx + 1:] + next_ctx)[:self.CONTEXT_LINES]
            try:
                r = self._translate_batch([t], p, n)
                out.append(r[0] if r else t)
            except Exception:  # noqa: BLE001
                out.append(t)
        return self._align(texts, out)

    @staticmethod
    def _align(texts: List[str], out: List[str]) -> List[str]:
        fixed = list(out[: len(texts)])
        while len(fixed) < len(texts):
            fixed.append(texts[len(fixed)])
        return [zh if zh.strip() else texts[i] for i, zh in enumerate(fixed)]


class ApiTranslator(Translator):
    """OpenAI Python SDK（兼容任意 OpenAI 格式端点：DeepSeek / 阿里通义千问）。

    凭据由 ``providers.resolve`` 统一解析后显式传入（model/base_url/api_key），
    本类只负责发请求。
    """

    def __init__(self, model: str, base_url: Optional[str], api_key: str,
                 provider_name: str = "", **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.provider_name = provider_name
        self.usage = UsageTracker(model=model)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("未安装 openai。请运行：pip install openai") from exc
        self.client = OpenAI(api_key=api_key, base_url=base_url,
                             timeout=180.0, max_retries=2)

    def _translate_batch(self, texts: List[str],
                         prev_ctx: Optional[List[str]] = None,
                         next_ctx: Optional[List[str]] = None) -> List[str]:
        user_prompt = _build_user_prompt(texts, self.glossary, prev_ctx, next_ctx)
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        is_qwen = self.provider_name == "阿里通义千问"
        if is_qwen:
            # JSON mode and thinking mode cannot be enabled together. Qwen3.7-Plus
            # supports structured output in non-thinking mode, so send one request.
            resp = self.client.chat.completions.create(
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
                **kwargs,
            )
        else:
            try:
                resp = self.client.chat.completions.create(
                    response_format={"type": "json_object"}, **kwargs
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("端点不支持 JSON mode，回退普通文本响应：%s", exc)
                resp = self.client.chat.completions.create(**kwargs)

        self.usage.add_response(resp, self.model)
        raw = resp.choices[0].message.content or ""
        data = _extract_json_array(raw)
        if data is None:
            raise ValueError("无法从 API 响应中解析出 JSON 数组")
        return _coerce_translations(data)

    def usage_summary(self) -> dict:
        return self.usage.as_dict()


class OllamaTranslator(Translator):
    """本机 Ollama，调用 http://localhost:11434/api/chat。"""

    def __init__(self, model: str = "qwen2.5:7b",
                 host: str = "http://localhost:11434", **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.host = host.rstrip("/")
        try:
            import requests  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("未安装 requests。请运行：pip install requests") from exc

    def _translate_batch(self, texts: List[str],
                         prev_ctx: Optional[List[str]] = None,
                         next_ctx: Optional[List[str]] = None) -> List[str]:
        import requests

        user_prompt = _build_user_prompt(texts, self.glossary, prev_ctx, next_ctx)
        url = f"{self.host}/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.3},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(url, json=body, timeout=300)
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"无法连接到 Ollama（{url}）。\n"
                "请确认已安装并启动 Ollama，且已拉取模型：\n"
                f"  ollama pull {self.model}\n"
                "Ollama 默认在后台运行，可用 `ollama list` 检查。"
            ) from exc

        if resp.status_code != 200:
            raise RuntimeError(f"Ollama 返回错误 {resp.status_code}：{resp.text[:300]}")

        payload = resp.json()
        raw = payload.get("message", {}).get("content", "")
        data = _extract_json_array(raw)
        if data is None:
            raise ValueError("无法从 Ollama 响应中解析出 JSON 数组")
        return _coerce_translations(data)


def build_translator(
    mode: str,
    glossary: Dict[str, str],
    api_model: Optional[str] = None,
    api_base_url: Optional[str] = None,
    ollama_model: str = "qwen2.5:7b",
    ollama_host: str = "http://localhost:11434",
    batch_size: int = 24,
) -> Translator:
    """工厂：按 mode 返回对应翻译器。

    mode：``api``/``deepseek``=DeepSeek（默认）、``qwen``=阿里通义千问、``ollama``=本地。
    """
    m = (mode or "").lower()
    if m == "ollama":
        return OllamaTranslator(
            model=ollama_model, host=ollama_host,
            glossary=glossary, batch_size=batch_size,
        )
    if providers.is_api_provider(m):
        p = providers.resolve_with_overrides(
            m, model_override=api_model, base_url_override=api_base_url)
        logger.info("翻译后端：%s", p.name)
        return ApiTranslator(
            model=p.model, base_url=p.base_url, api_key=p.api_key,
            provider_name=p.name,
            glossary=glossary, batch_size=batch_size,
        )
    raise ValueError(f"未知翻译模式：{mode}（应为 api / qwen / ollama）")
