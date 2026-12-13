import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.audio import probe_video_decode


class VideoDecodeProbeTests(unittest.TestCase):
    def test_probe_decodes_one_frame_with_a_bounded_null_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "sample.mp4"
            video.write_bytes(b"fixture")
            completed = subprocess.CompletedProcess([], 0, "", "")
            with mock.patch("src.audio.ensure_ffmpeg", return_value="ffmpeg"), \
                    mock.patch("src.audio.subprocess.run", return_value=completed) as run:
                self.assertTrue(probe_video_decode(video, timeout_seconds=7))
            args, kwargs = run.call_args
            self.assertIn("-frames:v", args[0])
            self.assertIn("-f", args[0])
            self.assertEqual(kwargs["timeout"], 7)

    def test_probe_fails_closed_on_timeout_and_rejects_non_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with mock.patch("src.audio.ensure_ffmpeg", return_value="ffmpeg"):
                self.assertFalse(probe_video_decode(directory))
            video = directory / "sample.mp4"
            video.write_bytes(b"fixture")
            with mock.patch("src.audio.ensure_ffmpeg", return_value="ffmpeg"), \
                    mock.patch("src.audio.subprocess.run", side_effect=subprocess.TimeoutExpired([], 1)):
                self.assertFalse(probe_video_decode(video, timeout_seconds=1))


if __name__ == "__main__":
    unittest.main()
