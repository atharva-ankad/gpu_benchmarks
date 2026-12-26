import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _probe import Run, check_vectors
from probe_document import maxsim, valid_rows
from probe_image import cosine


class ProbeTests(unittest.TestCase):
    def test_cuda_request_cannot_fall_back_to_cpu(self):
        run = Run("cuda", "test", "test")
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                run.prepare()
        self.assertFalse(run.data["gpu_validated"])
        self.assertFalse(run.data["operations"])

    def test_cosine_normalizes_both_modalities(self):
        image = torch.tensor([[0., 3.]])
        text = torch.tensor([[0., 2.], [3., -4.]])
        torch.testing.assert_close(cosine(image, text), torch.tensor([1., -0.8]))
        info = check_vectors(image, 2, "cpu", pooled=True)
        self.assertEqual(info["valid_vectors"], 1)

    def test_negative_maxima_exclude_padding_on_both_sides(self):
        mask = torch.tensor([1, 0, 1])
        query = valid_rows(torch.tensor([[1., 0.], [-9., -9.], [0., 1.]]), mask)
        page = valid_rows(torch.tensor([[-2., -3.], [0., 0.], [-4., -1.]]), mask)
        self.assertEqual(maxsim(query, page).item(), -3)
        with self.assertRaises(ValueError):
            valid_rows(page, mask)

    def test_rejects_bad_vectors(self):
        for x in [torch.ones(2), torch.empty(0, 2), torch.ones(3, 4),
                  torch.zeros(2, 2), torch.full((2, 2), float("inf")),
                  torch.full((2, 2), float("nan"))]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                check_vectors(x, 2, "cpu")

    def test_payload(self):
        for dtype, size in [(torch.float16, 12), (torch.float32, 24)]:
            info = check_vectors(torch.ones(2, 3, dtype=dtype), 3, "cpu")
            self.assertEqual(info["bytes"], size)
            self.assertEqual(info["valid_vectors"], 2)

    def test_bad_rank_or_reference_fails(self):
        run = Run("cpu", "test", "test")
        for actual, ref in [([1., 1.], [1., 1.]), ([1., 2.], [1., 2.]), ([2., 1.], [3., 1.])]:
            with self.subTest(actual=actual), self.assertRaises((ValueError, AssertionError)):
                run.ranking(torch.tensor(actual), torch.tensor(ref), ["match", "other"])
