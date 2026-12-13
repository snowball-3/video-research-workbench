"""翻译/生成后端的「服务商」解析。

默认 DeepSeek；可选「阿里通义千问」（阿里云百炼 OpenAI 兼容端点）。
两者都是 OpenAI 兼容协议，差别只是 base_url / 模型名 / API key。

key 读取优先级：界面选中的模型档位 > 环境变量 > src/config.py。
- DeepSeek：DEEPSEEK_API_KEY > config.API_KEY
- 通义千问：DASHSCOPE_API_KEY / QWEN_API_KEY > config.QWEN_API_KEY

档位 key 通过 `credential_scope()` 在作业线程内生效，不作为参数逐层传递，
避免密钥出现在深层调用栈的参数里被日志或异常回溯带出来。
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Iterator, NamedTuple, Optional

try:
    from . import config as _cfg
except Exception:  # noqa: BLE001 - config.py 可选
    _cfg = None


class Provider(NamedTuple):
    name: str        # 展示名（日志 / 报错用）
    api_key: str
    base_url: str
    model: str


_api_key_override: contextvars.ContextVar[str] = contextvars.ContextVar(
    "provider_api_key_override", default="")


@contextlib.contextmanager
def credential_scope(api_key: Optional[str]) -> Iterator[None]:
    """在当前线程内让所有 provider 解析优先使用这把 key。

    作业在独立线程里跑，contextvar 不会跨线程泄漏到其它作业。
    """
    token = _api_key_override.set(api_key or "")
    try:
        yield
    finally:
        _api_key_override.reset(token)


def _cfgval(attr: str, default: str = "") -> str:
    if _cfg is None:
        return default
    return getattr(_cfg, attr, "") or default


def _deepseek(model: Optional[str]) -> Provider:
    key = (_api_key_override.get()
           or os.environ.get("DEEPSEEK_API_KEY")
           or _cfgval("API_KEY"))
    base = (_cfgval("API_BASE_URL", "https://api.deepseek.com")
            or "https://api.deepseek.com")
    return Provider("DeepSeek", key, base,
                    model or _cfgval("API_MODEL", "deepseek-v4-pro"))


def _qwen(model: Optional[str]) -> Provider:
    key = (_api_key_override.get()
           or os.environ.get("DASHSCOPE_API_KEY")
           or os.environ.get("QWEN_API_KEY")
           or _cfgval("QWEN_API_KEY"))
    base = _cfgval("QWEN_BASE_URL",
                   "https://dashscope.aliyuncs.com/compatible-mode/v1")
    # 我们始终走 OpenAI SDK，必须用 OpenAI 兼容端点(/compatible-mode/v1)。
    # 若误填了 DashScope 原生地址(/api/v1) 会 404，这里自动纠正。
    trimmed = base.rstrip("/")
    if trimmed.endswith("/api/v1"):
        base = trimmed[:-len("/api/v1")] + "/compatible-mode/v1"
    return Provider("阿里通义千问", key, base,
                    model or _cfgval("QWEN_MODEL", "qwen3.7-plus"))


# 服务商别名 -> 解析函数
_RESOLVERS = {
    "api": _deepseek, "deepseek": _deepseek,
    "qwen": _qwen, "tongyi": _qwen, "通义": _qwen,
}

_MISSING_KEY_HINT = {
    "DeepSeek": "请设置 DEEPSEEK_API_KEY，或使用本地 Ollama。",
    "阿里通义千问": "请设置 DASHSCOPE_API_KEY 或 QWEN_API_KEY。",
}


def is_api_provider(mode: str) -> bool:
    """该 mode 是否走 OpenAI 兼容 API（区别于 ollama）。"""
    return (mode or "").lower() in _RESOLVERS


def resolve(provider: str, model: Optional[str] = None) -> Provider:
    """按服务商名返回 Provider(name, api_key, base_url, model)。

    缺少 key 时抛 RuntimeError，附带申请/配置指引。
    """
    fn = _RESOLVERS.get((provider or "").lower())
    if fn is None:
        raise ValueError(f"未知的 API 服务商：{provider}（应为 api/deepseek 或 qwen）")
    p = fn(model)
    if not p.api_key:
        raise RuntimeError(_MISSING_KEY_HINT.get(
            p.name, f"未检测到 {p.name} 的 API key。"))
    return p


def resolve_with_overrides(
    mode: str,
    model_override: Optional[str] = None,
    base_url_override: Optional[str] = None,
) -> Provider:
    """按模式解析 API 服务商，并仅在显式填写时覆盖模型和端点。"""
    provider = resolve(mode, model=model_override)
    if base_url_override:
        provider = provider._replace(base_url=base_url_override)
    return provider
