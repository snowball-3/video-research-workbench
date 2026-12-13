import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import main, notes, providers
from src.models import SubtitleSegment


class LocalInputTests(unittest.TestCase):
    def test_defaults_use_local_models(self):
        for module in [main, notes]:
            args = module.build_parser().parse_args([])
            self.assertEqual(args.mode, "ollama")
            self.assertIsNone(args.api_base_url)
            self.assertIsNone(args.api_model)
            self.assertIsInstance(args.video_dir, Path)

    def test_no_key_crossover(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "dummy"}, clear=True):
            with self.assertRaises(RuntimeError):
                providers.resolve("api")

    def test_source_srt(self):
        args = main.build_parser().parse_args(["--mode", "source"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.srt"
            segments = [SubtitleSegment(1, 0.5, 2, "Test sentence.")]
            with patch.object(main, "extract_audio"), patch.object(
                main, "transcribe_audio", return_value=segments
            ):
                self.assertTrue(main.process_one(Path("sample.mp4"), path, None, args, logging))
            self.assertIn("00:00:00,500 --> 00:00:02,000\nTest sentence.", path.read_text("utf-8-sig"))
