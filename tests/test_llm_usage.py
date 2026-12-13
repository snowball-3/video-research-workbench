from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.llm_usage import UsageTracker, merge_usage_summaries
from src.translate import ApiTranslator


def fake_response(prompt=1000, completion=100, cached=200):
    details = SimpleNamespace(cached_tokens=cached)
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
    )
    message = SimpleNamespace(content='{"items":[{"translated_text":"你好"}]}')
    return SimpleNamespace(
        model="qwen3.7-plus",
        usage=usage,
        choices=[SimpleNamespace(message=message)],
    )


class UsageTrackerTests(unittest.TestCase):
    def test_qwen_plus_cost_includes_implicit_cache_discount(self):
        tracker = UsageTracker(model="qwen3.7-plus")
        tracker.add_response(fake_response())
        summary = tracker.as_dict()
        self.assertEqual(summary["input_tokens"], 1000)
        self.assertEqual(summary["cached_input_tokens"], 200)
        self.assertEqual(summary["output_tokens"], 100)
        self.assertAlmostEqual(summary["list_cost_cny"], 0.00248)
        with patch("src.llm_usage._cfg_float", return_value=0.8):
            self.assertAlmostEqual(tracker.as_dict()["estimated_cost_cny"], 0.001984)
        with patch("src.llm_usage._cfg_float", return_value=1.0):
            self.assertAlmostEqual(tracker.as_dict()["estimated_cost_cny"], 0.00248)

    def test_cost_uses_high_input_tier_per_request(self):
        tracker = UsageTracker(model="qwen3.7-plus")
        tracker.add_response(fake_response(prompt=300_000, completion=1000, cached=0))
        self.assertAlmostEqual(tracker.as_dict()["list_cost_cny"], 1.824)

    def test_merge_preserves_totals(self):
        a = UsageTracker(model="qwen3.7-plus")
        b = UsageTracker(model="qwen3.7-plus")
        a.add_response(fake_response())
        b.add_response(fake_response(prompt=500, completion=50, cached=0))
        merged = merge_usage_summaries(a.as_dict(), b.as_dict())
        self.assertEqual(merged["requests"], 2)
        self.assertEqual(merged["input_tokens"], 1500)
        self.assertEqual(merged["output_tokens"], 150)


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return fake_response()


class ApiTranslatorTests(unittest.TestCase):
    def test_qwen_plus_uses_structured_non_thinking_request_once(self):
        translator = ApiTranslator.__new__(ApiTranslator)
        translator.model = "qwen3.7-plus"
        translator.provider_name = "阿里通义千问"
        translator.glossary = {}
        translator.usage = UsageTracker(model=translator.model)
        completions = FakeCompletions()
        translator.client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions))

        out = translator._translate_batch(["Hello"])

        self.assertEqual(out, ["你好"])
        self.assertEqual(len(completions.calls), 1)
        call = completions.calls[0]
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertEqual(call["extra_body"], {"enable_thinking": False})
        self.assertNotIn("stream", call)


if __name__ == "__main__":
    unittest.main()
