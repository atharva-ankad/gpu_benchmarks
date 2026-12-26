import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baseline.evaluate import check_reference
from baseline.search import evaluate_rankings, maxsim_block, metrics, search, top_k
from baseline.store import Shards


class Ranking(unittest.TestCase):
    def test_tiles_exclude_padding_and_keep_negative_maxima(self):
        query = torch.eye(2)
        docs = torch.tensor(
            [[[-2.0, -3.0], [0.0, 0.0], [-4.0, -1.0]], [[10.0, 5.0], [5.0, 10.0], [99.0, 99.0]]]
        )
        mask = torch.tensor([[True, False, True], [True, True, False]])
        for tile in (1, 2, 5):
            torch.testing.assert_close(
                maxsim_block(query, docs, mask, tile), torch.tensor([-3.0, 20.0])
            )

    def test_search_matches_exhaustive_across_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(23)

            def create(name, n):
                matrices = {
                    str(i): rng.normal(size=(i % 5 + 1, 7)).astype("float16") for i in range(n)
                }
                store = Shards(Path(tmp) / name, matrices, dict(dim=7, dtype="float16"))
                store.build(matrices.items(), lambda x: x, 5)
                return matrices, store

            docs, pages = create("docs", 15)
            questions, qs = create("questions", 4)
            for block, tile in ((1, 1), (4, 3), (20, 16)):
                ranking = search(pages, qs, "cpu", block, tile)
                for q, query in questions.items():
                    dense = [
                        (
                            d,
                            sum(
                                max(
                                    sum(float(a) * float(b) for a, b in zip(x, y, strict=True))
                                    for y in doc
                                )
                                for x in query
                            ),
                        )
                        for d, doc in docs.items()
                    ]
                    expected = sorted(dense, key=lambda p: -p[1])[:10]
                    self.assertEqual([d for d, _ in ranking[q]], [d for d, _ in expected])
                    np.testing.assert_allclose(
                        [v for _, v in ranking[q]], [v for _, v in expected], atol=1e-5
                    )
                self.assertEqual(check_reference(pages, qs, ranking, 4)["hits_checked"], 40)
            ranking["0"][0] = (ranking["0"][0][0], 1000.0)
            with self.assertRaises(ValueError):
                check_reference(pages, qs, ranking, 4)

    def test_tie_policy_and_nonfinite(self):
        self.assertEqual(top_k([("20", 1.0), ("2", 1.0)], 1), [("2", 1.0)])
        with self.assertRaises(ValueError):
            top_k([("0", float("nan"))], 1)


class Metrics(unittest.TestCase):
    def test_graded_multiple_positives(self):
        m = metrics(["b", "x", "a"], {"a": 2, "b": 1, "c": 0})
        self.assertAlmostEqual(m["ndcg@5"], 2 / (2 + 1 / math.log2(3)))
        self.assertEqual(m["recall@1"], 0.5)
        self.assertEqual(m["recall@5"], 1)
        self.assertEqual(m["mrr@10"], 1)

    def test_cutoffs_and_coverage(self):
        order = [str(i) for i in range(11)]
        for pos in (0, 4, 5, 9, 10):
            m = metrics(order, {str(pos): 1})
            self.assertEqual(m["recall@5"], float(pos < 5))
            self.assertEqual(m["mrr@10"], 1 / (pos + 1) if pos < 10 else 0)
        with self.assertRaises(ValueError):
            metrics(["a", "a"], {"a": 1})
        with self.assertRaises(ValueError):
            evaluate_rankings({}, {"1": {"a": 1}})
        _, av = evaluate_rankings(
            {"1": [("a", 1.0)], "2": [("b", 2.0)]}, {"1": {"a": 1}, "2": {"a": 1}}
        )
        self.assertEqual(av["ndcg@5"], 0.5)
