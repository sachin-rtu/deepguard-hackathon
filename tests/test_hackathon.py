"""Regression checks for the demo and comparison, without private files."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import Gradio
from detectors import FRAME_COUNT, extract_frames, load_detector
from test_models import select_videos, summarize


class ComparisonTests(unittest.TestCase):
    def test_archived_predictions(self):
        archive = Path(__file__).resolve().parents[1] / "model_comparison.csv"
        with archive.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(rows)
        self.assertIn(
            "25/50 correct (50.0%), 0 false positives, 25 false negatives", output.getvalue()
        )
        self.assertIn(
            "41/50 correct (82.0%), 9 false positives, 0 false negatives", output.getvalue()
        )

    def test_selection_uses_method_instead_of_compression(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for branch in ("original_sequences/youtube", "manipulated_sequences/FaceSwap"):
                parent = root / branch / "c23/videos"
                parent.mkdir(parents=True)
                for name in ("000.mp4", "001.mp4"):
                    (parent / name).touch()
            sample = select_videos(root, 1, 0)
            self.assertEqual(sample, select_videos(root, 1, 0))
            self.assertEqual(
                [item[1:] for item in sample], [("Real", "N/A"), ("Fake", "FaceSwap")]
            )
            with self.assertRaises(ValueError):
                select_videos(root, 3, 0)


class DemoTests(unittest.TestCase):
    def test_missing_weights_do_not_produce_predictions(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            load_detector(Path(folder) / "missing.pth")
        message, chart = Gradio.analyze_video("clip.mp4", None)
        self.assertIn("unavailable", message)
        self.assertIsNone(chart)

    def test_failed_frame_releases_video(self):
        with patch("detectors.cv2.VideoCapture") as capture:
            cap = capture.return_value
            cap.get.return_value = 24
            cap.read.return_value = (False, None)
            with self.assertRaisesRegex(ValueError, "decode frame"):
                extract_frames("clip.mp4")
            cap.release.assert_called_once()

    def test_timeline_and_mean_use_actual_samples(self):
        indices = list(range(0, 2 * FRAME_COUNT, 2))
        batch = torch.zeros(FRAME_COUNT, 2)
        batch[0, 1] = 1
        with patch("Gradio.extract_frames", return_value=(indices, batch)):
            message, chart = Gradio.analyze_video("clip.mp4", torch.nn.Identity())
        self.assertIn("Fake", message)
        self.assertIn("0.529", message)
        self.assertEqual(list(chart.data[0].x), indices)


if __name__ == "__main__":
    unittest.main()
