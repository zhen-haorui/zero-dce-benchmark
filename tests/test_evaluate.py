import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts import evaluate


class AssetTests(unittest.TestCase):
    def test_cached_assets_are_checked_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file"
            path.write_bytes(b"expected")
            digest = hashlib.sha256(b"expected").hexdigest()
            with patch.object(evaluate.urllib.request, "urlretrieve") as retrieve:
                evaluate.ensure_file(path, "unused", digest, True)
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    evaluate.ensure_file(path, "unused", digest, True)
                retrieve.assert_not_called()

    def test_invalid_download_does_not_leave_a_canonical_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file"
            def fake_retrieve(url, destination):
                Path(destination).write_bytes(b"bad download")
            with patch.object(evaluate.urllib.request, "urlretrieve", fake_retrieve):
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    evaluate.ensure_file(path, "unused", hashlib.sha256(b"valid").hexdigest(), True)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_missing_image_and_wrong_dimensions_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.png"
            with self.assertRaisesRegex(ValueError, "Missing benchmark asset"):
                evaluate.verify_file(path, "unused")
            Image.new("RGB", (8, 8)).save(path)
            with self.assertRaisesRegex(ValueError, "Expected .* RGB"):
                evaluate.load_rgb(path)

    def test_wrong_mode_fails_and_rgb_is_normalized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.png"
            with patch.object(evaluate, "IMAGE_SIZE", (8, 8)):
                Image.new("L", (8, 8)).save(path)
                with self.assertRaisesRegex(ValueError, "Expected .* RGB"):
                    evaluate.load_rgb(path)
                Image.new("RGB", (8, 8), (0, 128, 255)).save(path)
                loaded = evaluate.load_rgb(path)
            self.assertEqual(loaded.shape, (8, 8, 3))
            np.testing.assert_allclose(loaded[0, 0], [0, 128 / 255, 1])


class BenchmarkTests(unittest.TestCase):
    def test_metric_range_and_clipping(self):
        prediction = np.full((8, 8, 3), 1.5)
        reference = np.full((8, 8, 3), 0.5)
        psnr, ssim = evaluate.metrics(prediction, reference)
        self.assertAlmostEqual(psnr, 20 * np.log10(2))
        self.assertTrue(0 < ssim < 1)

    def test_stats_use_sample_standard_deviation(self):
        self.assertEqual(evaluate.summarize([1, 2, 3]),
                         {"mean": 2, "std": 1, "median": 2, "n": 3})

    def test_forward_preserves_non_square_shape_and_range(self):
        model = evaluate.DCENet().eval()
        with torch.inference_mode():
            input_tensor = torch.linspace(0, 1, 3 * 8 * 12).reshape(1, 3, 8, 12)
            output_tensor = model(input_tensor)
        self.assertEqual(output_tensor.shape, input_tensor.shape)
        self.assertTrue(torch.all((output_tensor >= 0) & (output_tensor <= 1)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 79416)


if __name__ == "__main__":
    unittest.main()
