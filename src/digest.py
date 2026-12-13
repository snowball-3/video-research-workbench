"""把口播逐字稿整理成「知识文档」（多种风格）。

复用同一套 DeepSeek/Ollama 配置。核心思路与字幕翻译相反：
不保留时间轴、不逐条对应，而是【打散重组】——去口水、合并碎句、提炼结构。

风格：
  - transcript 干净逐字稿：去口水/重复、补标点分段，最大程度保真。
  - summary    结构化摘要：TL;DR + 核心要点 + 关键数据。
  - article    公众号/视频号文章：可发布的口语化文章，有标题/小标题/金句。
  - notes      学习笔记：小标题 + 要点列表 + 术语/金句，适合存档复习。
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional

from . import providers
from .llm_usage import UsageTracker
from .models import SubtitleSegment

logger = logging.getLogger(__name__)

# 风格 -> 中文名（也决定文档里的章节标题）
STYLES: Dict[str, str] = {
    "summary": "结构化摘要",
    "notes": "学习笔记",
    "article": "公众号/视频号文章",
    "transcript": "干净逐字稿",
    "a_share_case": "A股案例研究",
}
# 文档里章节的固定顺序（由精炼到完整）
STYLE_ORDER: List[str] = ["summary", "notes", "article", "transcript", "a_share_case"]

SYSTEM = (
    "你是资深中文内容编辑，擅长把口播/访谈视频的逐字稿整理成书面知识材料。"
    "铁律：只依据给定原文，不编造、不添加原文没有的事实、数据或观点；"
    "遇到明显的语音识别错别字（同音字等）可据上下文修正，但不得改变原意。"
    "全部用简体中文，输出 Markdown。"
)

# 各风格的指令（{content} 会被替换为逐字稿或其要点）
STYLE_PROMPTS: Dict[str, str] = {
    "transcript": (
        "下面是一段视频的语音逐字稿，比较口语、可能有口水词和错断。\n"
        "请整理成一份【干净逐字稿】：\n"
        "1. 去掉「嗯/啊/那个/就是说」等口水词和明显重复；\n"
        "2. 补全标点、合理分段，把被切碎的句子接顺；\n"
        "3. 保留全部信息和原意，不要概括、不要删观点、不要加评论；\n"
        "4. 用自然的书面中文，分段输出（不需要标题）。\n\n"
        "逐字稿：\n{content}"
    ),
    "summary": (
        "下面是一段视频的内容。请输出一份【结构化摘要】，Markdown 格式：\n"
        "1. 开头一行 `**TL;DR：**` 用一句话讲清整条视频在说什么；\n"
        "2. `## 核心要点` 下用 3-7 个 bullet，每条一句话，突出观点/结论；\n"
        "3. 若原文有关键数据、案例、人名/产品，单列 `## 关键信息`；\n"
        "4. 只保留干货，不要复述废话。\n\n"
        "内容：\n{content}"
    ),
    "notes": (
        "下面是一段视频的内容。请整理成一份【学习笔记】，Markdown 格式：\n"
        "1. 顶部一句话主题概述；\n"
        "2. 按主题分 `##` 小标题，每节下用要点列表展开逻辑；\n"
        "3. 末尾 `## 关键术语 / 金句` 列出值得记住的术语解释或原话金句；\n"
        "4. 结构清晰、信息密度高，便于存档复习；忠于原文，不发挥。\n\n"
        "内容：\n{content}"
    ),
    "article": (
        "下面是一段视频的内容。请改写成一篇【可直接发布的公众号/视频号文章】，Markdown：\n"
        "1. 起一个有吸引力但不标题党的标题（`#`）；\n"
        "2. 开头用一两句话引入；正文按逻辑分 `##` 小标题，口语化、流畅、好读；\n"
        "3. 保留原视频的核心观点、案例和金句，可润色衔接、补连接词，但不得新增事实；\n"
        "4. 结尾用一小段收束或点题。\n\n"
        "内容：\n{content}"
    ),
    "a_share_case": (
        "下面是一段A股相关视频的逐字稿。请整理成一份【A股案例研究文档】，Markdown 格式：\n"
        "铁律：\n"
        "1. 只依据逐字稿内容，不得补充原文没有的事实、数据、观点；\n"
        "2. 遇到视频未明确的信息，必须写「视频未明确」，不得猜测；\n"
        "3. 所有事实性主张默认「待外部核验」，不得写「已核实」「证监会认定」「行情证明」等肯定性结论；\n"
        "4. 禁止输出任何交易建议、买卖信号、收益预测或个股评分；\n"
        "5. 讨论操盘手法时，必须使用「视频称」「视频描述」「讲述者认为」等来源限定语。\n\n"
        "固定结构（依次输出）：\n\n"
        "## 一句话摘要\n"
        "用1-2句话概括视频核心内容。\n\n"
        "## 视频陈述的案例档案\n"
        "整理视频中提到的公司/股票、关键人物、核心事件、涉及的金额/账户数/日期等。\n"
        "若某个字段视频未明确，直接写「视频未明确」。\n\n"
        "## 时间线与操作阶段\n"
        "按时间顺序整理视频描述的操作阶段和关键节点。\n\n"
        "## 主张核验清单\n"
        "| 时间锚点 | 视频主张 | 类型 | 核验状态 | 后续所需证据 |\n"
        "|---|---|---|---|---|\n"
        "逐条列出视频中每个可核验的主张。类型填：金额/日期/人物/股票/账户/监管/其他。\n"
        "核验状态一律填「待外部核验」。\n\n"
        "## 值得进一步研究的问题\n"
        "基于视频内容提出3-5个值得进一步查证的问题。\n\n"
        "## 疑点与信息缺口\n"
        "指出视频中矛盾、模糊或缺失的信息。\n\n"
        "## 局限与风险提示\n"
        "说明本视频的局限：讲述者立场、信息来源、时效性、是否涉及利益相关等。\n\n"
        "{securities}"
        "逐字稿：\n{content}"
    ),
}

# A 股逐字稿里的证券名常被语音识别听错。把本地词表/只读行情库已核对出的名称
# 与代码交给模型，它遇到相近写法时才有依据改对，而不是凭空猜。
SECURITIES_HINT = (
    "已核对的证券名称（来自本地证券词表与只读行情库，仅供纠正同音错字与统一写法，"
    "不是新增事实，不得据此补充逐字稿没有的内容）：\n{items}\n\n"
)
MAX_SECURITIES_HINT = 20

REDUCE_PROMPT = (
    "下面是长视频逐字稿的一部分。请把它压缩成中性的要点清单（Markdown bullet）：\n"
    "保留事实、数据、观点、案例、金句，去掉口水话和重复，不要概括成一句话。\n"
    "只输出要点，不要前言后语。\n\n片段：\n{content}"
)

# 超过该字数就先做 map-reduce 压缩（针对较长视频）
LONG_THRESHOLD = 4000


def _mmss(seconds: float) -> str:
    from .cite import mmss
    return mmss(seconds)


def _seg_time_bracket(seg: SubtitleSegment) -> str:
    from .cite import bracket_time_label
    return bracket_time_label(segment=seg)


def format_securities_hint(securities: Optional[List[dict]]) -> str:
    """把已核对的证券清单渲染成 prompt 片段；无清单时返回空串。"""
    items = []
    for item in securities or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        code = str(item.get("ts_code") or "").strip()
        items.append(f"- {name}（{code}）" if code else f"- {name}")
    if not items:
        return ""
    return SECURITIES_HINT.format(items="\n".join(items[:MAX_SECURITIES_HINT]))


def build_transcript(segments: List[SubtitleSegment], with_time: bool = False) -> str:
    """把字幕片段拼成逐字稿文本。"""
    lines = []
    for s in segments:
        t = (s.text or "").strip()
        if not t:
            continue
        lines.append(f"{_seg_time_bracket(s)} {t}" if with_time else t)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM 调用（api / ollama）
# ---------------------------------------------------------------------------

def _make_api_client(api_key: str, base_url: Optional[str]):
    """凭据由 providers.resolve 统一解析后传入，这里只建客户端。"""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("未安装 openai。请运行：pip install openai") from exc
    import httpx

    # P0-3: 环境变量覆盖超时与重试，带范围校验
    try:
        timeout_val = int(os.environ.get("VD_DIGEST_TIMEOUT", "300"))
    except ValueError:
        timeout_val = 300
    if timeout_val < 60 or timeout_val > 1200:
        timeout_val = 300

    try:
        retries_val = int(os.environ.get("VD_DIGEST_RETRIES", "1"))
    except ValueError:
        retries_val = 1
    if retries_val < 0 or retries_val > 5:
        retries_val = 1

    logger.info("文档客户端 timeout=%ds, max_retries=%d", timeout_val, retries_val)
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=httpx.Timeout(float(timeout_val + 10), connect=10.0, read=float(timeout_val)),
        max_retries=retries_val,
    )


# ---------------------------------------------------------------------------
# 发布物料（标题 / 简介 / 话题 / 封面）
# ---------------------------------------------------------------------------

PUBLISH_MAX_CHARS = 3500

PUBLISH_SYSTEM = (
    "你是资深短视频运营，主做微信视频号（主阵地），抖音顺带复用。"
    "任务：基于给定的中文文稿，产出可直接发布的物料。"
    "铁律：只依据文稿，不编造文稿里没有的事实、数字、人名；标题钩子可以强，"
    "但不许标题党、不许夸大成原片没说过的内容。全部简体中文。"
    "严格只输出一个 JSON 对象，不要任何解释或多余文字。"
)

PUBLISH_USER = (
    "请基于下面这条视频的中文文稿，产出一套【视频号优先、抖音可复用】的发布物料。\n\n"
    "输出 JSON 对象，字段：\n"
    "- titles：3 个标题候选（字符串数组）。各约 12–22 字，钩子放最前；三条风格不同"
    "（一条金句型、一条悬念/反差型、一条数字/利益型）。视频号首行即标题，要让人想点开并转发。\n"
    "- caption：1–3 句简介文案，口语、有信息增量；结尾自带一句自然的引导转发或关注。\n"
    "- hashtags：4–6 个，每个以 # 开头；最相关的放前面，可含 1–2 个该领域常用大标签。\n"
    "- cover_text：封面大字，4–8 字，极简抓眼，概括最大爽点或冲突。\n"
    "- collection：若能归入某系列主题，给一个简短系列名（如“两性洞察”“马斯克观察”“AI前沿”）；没有就空字符串。\n\n"
    "参考我已跑通的高互动标题风格（只学腔调，不要照抄内容）：\n"
    "- 你生来不是为了排队，是为了脱颖而出\n"
    "- 随他们去吧，你没时间乞求别人的忠诚\n"
    "- 男人决定娶一个女人，其实只看这一点\n"
    "- 别怕跨行、别怕失败，马斯克用 4 句话打醒所有人\n\n"
    "文稿：\n{content}\n\n只返回 JSON 对象。"
)


def _extract_json_object(raw: str) -> Optional[dict]:
    """尽力从模型响应里解析出一个 JSON 对象。"""
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            return None
    return None


def _normalize_kit(data: dict) -> Dict[str, object]:
    """把模型返回的物料字段规整成稳定结构（缺字段给空）。"""
    def as_list(v):
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []

    tags = []
    for t in as_list(data.get("hashtags")):
        t = t.strip().lstrip("#").strip()
        if t:
            tags.append("#" + t)
    return {
        "titles": as_list(data.get("titles"))[:3],
        "caption": str(data.get("caption", "") or "").strip(),
        "hashtags": tags[:6],
        "cover_text": str(data.get("cover_text", "") or "").strip(),
        "collection": str(data.get("collection", "") or "").strip(),
    }


class Digester:
    """把逐字稿生成各风格知识文档。"""

    def __init__(self, mode: str = "api",
                 api_model: Optional[str] = None,
                 api_base_url: Optional[str] = None,
                 ollama_model: str = "qwen2.5:7b",
                 ollama_host: str = "http://localhost:11434",
                 chunk_chars: int = 1800):
        self.mode = (mode or "api").lower()
        self.api_model = api_model
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host.rstrip("/")
        self.chunk_chars = chunk_chars
        self.client = None
        self.provider_name = ""
        self.usage = UsageTracker()
        if self.mode == "ollama":
            return
        if providers.is_api_provider(self.mode):
            p = providers.resolve_with_overrides(
                self.mode, model_override=api_model,
                base_url_override=api_base_url)
            self.api_model = p.model
            self.provider_name = p.name
            self.usage.model = p.model
            logger.info("文档生成后端：%s", p.name)
            self.client = _make_api_client(p.api_key, p.base_url)
        else:
            raise ValueError(f"未知模式：{mode}（应为 api / qwen / ollama）")

    def _chat(self, system: str, user: str, temperature: float = 0.4,
              json_mode: bool = False) -> str:
        if self.client is not None:        # api / qwen（OpenAI 兼容）
            kwargs = dict(
                model=self.api_model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=temperature,
            )
            # P0-2: 千问系列默认开思考，文档生成必须显式关闭
            if self.provider_name == "阿里通义千问":
                kwargs["extra_body"] = {"enable_thinking": False}
            if json_mode:
                if self.provider_name == "阿里通义千问":
                    kwargs["response_format"] = {"type": "json_object"}
                    resp = self.client.chat.completions.create(**kwargs)
                    self.usage.add_response(resp, self.api_model)
                    return (resp.choices[0].message.content or "").strip()
                try:
                    resp = self.client.chat.completions.create(
                        response_format={"type": "json_object"}, **kwargs)
                    self.usage.add_response(resp, self.api_model)
                    return (resp.choices[0].message.content or "").strip()
                except Exception as exc:  # noqa: BLE001 - 兼容旧端点
                    logger.warning("端点不支持 JSON mode，回退普通文本响应：%s", exc)
            resp = self.client.chat.completions.create(**kwargs)
            self.usage.add_response(resp, self.api_model)
            return (resp.choices[0].message.content or "").strip()
        # ollama
        import requests
        url = f"{self.ollama_host}/api/chat"
        body = {
            "model": self.ollama_model, "stream": False,
            "options": {"temperature": temperature},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if json_mode:
            body["format"] = "json"
        try:
            r = requests.post(url, json=body, timeout=600)
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"无法连接到 Ollama（{url}）。请确认已启动并 `ollama pull {self.ollama_model}`。"
            ) from exc
        if r.status_code != 200:
            raise RuntimeError(f"Ollama 返回错误 {r.status_code}：{r.text[:300]}")
        return (r.json().get("message", {}).get("content", "") or "").strip()

    def _chunk_texts(self, segments: List[SubtitleSegment],
                     with_time: bool) -> List[str]:
        """把逐字稿按字数切块（保留片段边界）。"""
        chunks, cur, cur_len = [], [], 0
        for s in segments:
            t = (s.text or "").strip()
            if not t:
                continue
            line = f"{_seg_time_bracket(s)} {t}" if with_time else t
            if cur_len + len(line) > self.chunk_chars and cur:
                chunks.append("\n".join(cur))
                cur, cur_len = [], 0
            cur.append(line)
            cur_len += len(line)
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    def _clean_transcript(self, segments, with_time) -> str:
        """逐块清洗并拼接，保真度最高（用于 transcript 风格）。"""
        chunks = self._chunk_texts(segments, with_time)
        parts = []
        for i, ch in enumerate(chunks, 1):
            logger.info("整理逐字稿块 %d/%d……", i, len(chunks))
            parts.append(self._chat(SYSTEM, STYLE_PROMPTS["transcript"].format(content=ch),
                                     temperature=0.2))
        return "\n\n".join(parts)

    def _reduce_points(self, segments, with_time) -> str:
        """长视频先压成要点清单，作为其它风格的精炼输入。"""
        chunks = self._chunk_texts(segments, with_time)
        if len(chunks) == 1:
            return chunks[0]
        points = []
        for i, ch in enumerate(chunks, 1):
            logger.info("压缩要点块 %d/%d……", i, len(chunks))
            points.append(self._chat(SYSTEM, REDUCE_PROMPT.format(content=ch), temperature=0.3))
        return "\n".join(points)

    def make(self, segments: List[SubtitleSegment], styles: List[str],
             with_time: bool = False,
             on_style_done = None,
             securities: Optional[List[dict]] = None,
             cancel_check = None) -> Dict[str, str]:
        """生成所请求各风格的 Markdown，返回 {style: markdown}。
        
        on_style_done(style_name, markdown_text) 在每个风格成功后立即调用。
        用于外部检查点保存，不阻塞后续风格生成。

        securities 为已核对的证券清单，只影响 A 股案例研究的 prompt。
        cancel_check 在每个风格开始前调用；用于协作式取消。
        """
        transcript = build_transcript(segments, with_time)
        out: Dict[str, str] = {}
        long_input = len(transcript) > LONG_THRESHOLD
        condensed: Optional[str] = None
        securities_hint = format_securities_hint(securities)

        for st in styles:
            if cancel_check is not None:
                cancel_check()
            if st not in STYLE_PROMPTS:
                logger.warning("未知风格，已跳过：%s", st)
                continue
            logger.info("生成【%s】……", STYLES.get(st, st))
            if st == "transcript":
                body = self._clean_transcript(segments, with_time)
                out[st] = body
                if on_style_done:
                    try:
                        on_style_done(st, body)
                    except Exception:
                        logger.warning("on_style_done 回调失败：%s", st, exc_info=True)
                continue
            src = transcript
            if long_input:
                if condensed is None:
                    if cancel_check is not None:
                        cancel_check()
                    condensed = self._reduce_points(segments, with_time)
                src = condensed
            body = self._chat(
                SYSTEM,
                STYLE_PROMPTS[st].format(content=src, securities=securities_hint),
                temperature=0.4)
            out[st] = body
            if on_style_done:
                try:
                    on_style_done(st, body)
                except Exception:
                    logger.warning("on_style_done 回调失败：%s", st, exc_info=True)
        return out

    def make_publish_kit(self, transcript: str) -> Dict[str, object]:
        """从中文文稿生成「发布物料」：titles/caption/hashtags/cover_text/collection。"""
        content = (transcript or "").strip()
        if not content:
            return {}
        if len(content) > PUBLISH_MAX_CHARS:
            content = content[:PUBLISH_MAX_CHARS]
        raw = self._chat(PUBLISH_SYSTEM, PUBLISH_USER.format(content=content),
                         temperature=0.6, json_mode=True)
        return _normalize_kit(_extract_json_object(raw) or {})

    def usage_summary(self) -> dict:
        return self.usage.as_dict()


def assemble_document(title: str, results: Dict[str, str],
                      meta: Optional[str] = None) -> str:
    """把各风格结果拼成一个 Markdown 文档（按固定顺序）。"""
    parts = [f"# {title}", ""]
    if meta:
        parts.append(f"> {meta}")
        parts.append("")
    ordered = [s for s in STYLE_ORDER if s in results] + \
              [s for s in results if s not in STYLE_ORDER]
    for st in ordered:
        body = (results[st] or "").strip()
        if not body:
            continue
        parts.append("\n---\n")
        parts.append(f"## ▍{STYLES.get(st, st)}\n")
        parts.append(body)
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def parse_styles(value: str) -> List[str]:
    """解析 --style 参数：逗号分隔，或 'all'。"""
    value = (value or "").strip().lower()
    if value in ("all", "全部", "*"):
        return list(STYLE_ORDER)
    wanted = [v.strip() for v in value.replace("，", ",").split(",") if v.strip()]
    valid = [v for v in wanted if v in STYLE_PROMPTS]
    return valid or ["notes"]
