"""Pipeline contracts use local temporary data and never need model downloads."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from baseline import data, evaluate
from baseline.compare import compare
from baseline.encode import stores


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.work / "arxivqa"
        self.root.mkdir()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_source_integrity(self):
        path = self.root / "file"
        path.write_bytes(b"abc")
        spec = (3, data.digest(path))
        data.verify(path, spec)
        for text in (b"xxx", b"abcd"):
            path.write_bytes(text)
            with self.assertRaises(ValueError):
                data.verify(path, spec)

    def test_no_unverified_downloads(self):
        with (
            patch.dict(data.SPLITS["arxivqa"].files, {"test": (1, "wrong")}, clear=True),
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"x")),
            self.assertRaises(ValueError),
        ):
            data.fetch(self.root / "source")
        self.assertFalse((self.root / "source/test.parquet").exists())

    def test_wrong_split(self):
        data.write_json(
            self.root / "dataset.json",
            dict(dataset=data.SPLITS["arxivqa"].repo, revision="wrong", split="test"),
        )
        with self.assertRaises(ValueError):
            data.load_split(self.root)

    def test_pilot_vs_control(self):
        ids = [str(i) for i in range(12)]
        fixture = dict(
            dataset=data.SPLITS["arxivqa"].repo,
            revision=data.SPLITS["arxivqa"].revision,
            split="test",
            corpus={d: {"row": int(d)} for d in ids},
            queries={q: f"query {q}" for q in ids},
            qrels={q: {ids[-1 - int(q)]: 1} for q in ids},
        )
        with patch.object(data, "audit", return_value=fixture):
            data.prepare(self.root)
        _, pages, questions, _ = stores(self.root, True, "cpu")
        with self.assertRaises(ValueError):
            stores(self.root, False, "cpu")
        with self.assertRaises(ValueError):
            list(stores(self.root, False, "cuda")[1].read())
        # Deliberately reverse the relevance mapping so position-based evaluation fails.
        matrix = np.eye(128, dtype=np.float32)[:12]
        pages.build(zip(ids, matrix, strict=True), lambda x: x[None, :])
        questions.build(zip(ids, matrix[::-1], strict=True), lambda x: x[None, :])
        with patch.object(evaluate, "ROOT", self.work):
            a = evaluate.evaluate(self.root, True, "cpu", 4, 64)
            b = evaluate.evaluate(self.root, True, "cpu", 1, 1)
        self.assertTrue(compare(a, b)["passed"])
        report = json.loads((a / "run.json").read_text())
        self.assertEqual(report["scope"], "pilot")
        self.assertEqual(report["pairs"], 144)
        self.assertEqual(report["reference"]["candidates_checked"], 144)
        self.assertTrue(all(value == 1.0 for value in report["metrics"].values()))
        order = json.loads((b / "rankings.json").read_text())
        order["0"].reverse()
        data.write_json(b / "rankings.json", order)
        self.assertFalse(compare(a, b)["passed"])
        report["pages"]["index_sha256"] = "changed"
        data.write_json(b / "run.json", report)
        with self.assertRaises(ValueError):
            compare(a, b)
        (self.root / "qrels.json").write_text("{}")
        with self.assertRaises(ValueError):
            data.load_split(self.root)

    @unittest.skipUnless(
        (data.BASE / "arxivqa/pilot-cpu/queries/index.json").exists(), "optional cached pilot"
    )
    def test_pilot_all_pairs_and_independent_ndcg(self):
        from sklearn.metrics import ndcg_score

        from baseline.search import evaluate_rankings, search

        _, pages, queries, qrels = stores(data.BASE / "arxivqa", True, "cpu")
        if pages.count < 12 or queries.count < 12:
            self.skipTest("pilot incomplete")
        rankings = search(pages, queries, "cpu", block=4, tokens=64, k=12)
        ref = evaluate.check_reference(pages, queries, rankings, 12)
        self.assertEqual(ref["hits_checked"], 144)
        gains = [[qrels[q].get(doc, 0) for doc, _ in hits] for q, hits in rankings.items()]
        values = [[score for _, score in hits] for hits in rankings.values()]
        _, calculated = evaluate_rankings(rankings, qrels)
        self.assertAlmostEqual(calculated["ndcg@5"], ndcg_score(gains, values, k=5))

    def test_cannot_substitute_cpu_for_b0(self):
        a, b = self.work / "a", self.work / "b"
        for folder in (a, b):
            folder.mkdir()
            data.write_json(
                folder / "run.json",
                dict(
                    status="passed",
                    dataset="test",
                    dataset_revision="test",
                    split="test",
                    scope="B0",
                    pages={"items": 500},
                    queries={"items": 500},
                    scoring_dtype="float32",
                    top_k=10,
                    device="cpu",
                    stored={"dtype": "float16"},
                ),
            )
            data.write_json(folder / "rankings.json", {str(i): [] for i in range(500)})
        with self.assertRaisesRegex(ValueError, "CUDA and CPU"):
            compare(a, b)
