"""LLM token usage aggregation and transparent cost estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


MILLION = 1_000_000


def _cfg_float(name: str, default: float) -> float:
    try:
        from . import config
        return float(getattr(config, name, default))
    except (ImportError, TypeError, ValueError):
        return default


def _usage_int(obj, name: str) -> int:
    value = getattr(obj, name, 0) if obj is not None else 0
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _cached_tokens(usage) -> int:
    details = getattr(usage, "prompt_tokens_details", None)
    cached = _usage_int(details, "cached_tokens")
    if cached:
        return cached
    return _usage_int(usage, "cached_tokens")


def _qwen37_plus_rates(prompt_tokens: int) -> tuple[float, float]:
    """Return Beijing list prices (CNY / million tokens) for one request."""
    if prompt_tokens <= 256_000:
        return 2.0, 8.0
    return 6.0, 24.0


@dataclass
class UsageTracker:
    model: str = ""
    requests: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    list_cost_cny: float = 0.0

    def add_response(self, response, model: Optional[str] = None) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        active_model = str(model or getattr(response, "model", "") or self.model)
        if active_model:
            self.model = active_model
        prompt = _usage_int(usage, "prompt_tokens")
        completion = _usage_int(usage, "completion_tokens")
        cached = min(prompt, _cached_tokens(usage))
        self.requests += 1
        self.input_tokens += prompt
        self.cached_input_tokens += cached
        self.output_tokens += completion
        if active_model.startswith("qwen3.7-plus"):
            input_rate, output_rate = _qwen37_plus_rates(prompt)
            uncached = max(0, prompt - cached)
            # Qwen implicit-cache hits are billed at 20% of the input list rate.
            self.list_cost_cny += (
                (uncached + cached * 0.2) * input_rate
                + completion * output_rate
            ) / MILLION

    def merge(self, other: "UsageTracker") -> None:
        if not other:
            return
        if other.model:
            self.model = other.model if not self.model or self.model == other.model else "multiple"
        self.requests += other.requests
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.output_tokens += other.output_tokens
        self.list_cost_cny += other.list_cost_cny

    def as_dict(self) -> dict:
        if not self.requests:
            return {}
        discount = max(0.0, _cfg_float("QWEN_PRICE_DISCOUNT", 1.0))
        cost_available = self.model.startswith("qwen3.7-plus") or self.model == "multiple"
        return {
            "model": self.model,
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "list_cost_cny": round(self.list_cost_cny, 8) if cost_available else None,
            "estimated_cost_cny": round(self.list_cost_cny * discount, 8) if cost_available else None,
            "discount_factor": discount if cost_available else None,
            "pricing_scope": "阿里云百炼·华北2（北京）按量实时推理",
        }

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "UsageTracker":
        data = data or {}
        tracker = cls(model=str(data.get("model") or ""))
        tracker.requests = int(data.get("requests") or 0)
        tracker.input_tokens = int(data.get("input_tokens") or 0)
        tracker.cached_input_tokens = int(data.get("cached_input_tokens") or 0)
        tracker.output_tokens = int(data.get("output_tokens") or 0)
        tracker.list_cost_cny = float(data.get("list_cost_cny") or 0.0)
        return tracker


def merge_usage_summaries(*summaries: Optional[dict]) -> dict:
    total = UsageTracker()
    for summary in summaries:
        total.merge(UsageTracker.from_dict(summary))
    return total.as_dict()
