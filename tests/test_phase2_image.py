"""Cosine scoring and the two directions of Flickr30k retrieval."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from baseline import data, image
from baseline.compare import compare
from baseline.encode import stores


class Vectors:
    def __init__(self, rows):
        self.ids = list(rows)
        self.rows = {k: np.array([x], dtype=np.float16) for k, x in rows.items()}

    def read(self):
        return iter(self.rows.items())


class Flickr(unittest.TestCase):
    def test_cosine_directions_and_ties(self):
        gallery = Vectors({"12": [2, 0], "3": [1, 0], "4": [0, 40], "2": [-1, 0]})
        queries = Vectors({"1": [3, 2], "8": [-1, 0], "9": [-3, 1]})
        for docs, qs in [(gallery, queries), (queries, gallery)]:
            result = image.search(docs, qs, "cpu", 2)
            self.assertEqual(result, image.search(docs, qs, "cpu", 1))
            self.assertEqual(
                image.check_reference(docs, qs, result)["hits_checked"], 3 * len(docs.ids)
            )
            for q, x in qs.read():
                ref = []
                for d, y in docs.read():
                    a, b = x[0].astype(float), y[0].astype(float)
                    ref.append((d, np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
                ref.sort(key=lambda pair: (-pair[1], int(pair[0])))
                self.assertEqual([k for k, v in result[q]], [k for k, v in ref])
                np.testing.assert_allclose(
                    [v for k, v in result[q]], [v for k, v in ref], atol=1e-6
                )
        result["12"][0] = ("1", -0.9)
        with self.assertRaises(ValueError):
            image.check_reference(queries, gallery, result)
        with self.assertRaises(ValueError):
            image.search(queries, gallery, "cpu", 0)
        with self.assertRaises(ValueError):
            image.pooled(np.ones((2, 768)))

    def test_first_matching_caption(self):
        labels = {str(i): {"9": 1} for i in range(5)}
        reverse = image.reverse_labels(labels)
        _, scores = image.metrics({"9": [("10", 0.8), ("2", 0.7), ("4", 0.6)]}, reverse)
        self.assertEqual(scores, {"recall@1": 0, "recall@5": 1, "recall@10": 1, "mrr@10": 0.5})
        for bad in [{}, {"0": {"9": 1}}, dict(labels, extra={"9": 1, "10": 1})]:
            with self.assertRaises(ValueError):
                image.reverse_labels(bad)
        for bad in [{}, {"9": []}, {"9": [("1", 1), ("1", 1)]}]:
            with self.assertRaises(ValueError):
                image.metrics(bad, reverse)

    def test_reverse_disagreement_blocks_validation(self):
        work = Path(self.enterContext(TemporaryDirectory()))
        split = data.SPLITS["flickr30k"]
        dirs = [work / "cuda", work / "cpu"]
        for folder in dirs:
            folder.mkdir()
            data.write_json(
                folder / "run.json",
                dict(
                    status="passed",
                    dataset=split.repo,
                    dataset_revision=split.revision,
                    split="test",
                    scope="B0",
                    pages={"items": 2},
                    queries={"items": 1},
                    stored={"dtype": "float16"},
                    device=folder.name,
                    scoring_dtype="float32",
                    block=64,
                    document_tile=None,
                    top_k=10,
                    metrics={"recall@1": 1},
                    reverse_metrics={"recall@1": 1},
                ),
            )
            data.write_json(folder / "rankings.json", {"1": [["7", 1], ["9", 0.8]]})
            data.write_json(folder / "reverse_rankings.json", {"7": [["1", 1]], "9": [["1", 0.8]]})
        from dataclasses import replace

        with patch.dict(data.SPLITS, {"flickr30k": replace(split, counts=(2, 1, 1))}):
            self.assertTrue(compare(*dirs)["passed"])
            data.write_json(dirs[1] / "reverse_rankings.json", {"7": [["1", 1]], "9": [["1", 0.3]]})
            self.assertFalse(compare(*dirs)["passed"])

    def test_invalid_annotations(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "annotations.csv").write_text("split,filename,sentids,raw\ntest,1.jpg,[1],[]\n")
        with self.assertRaises(ValueError):
            data.flickr_captions(root)
        with self.assertRaises(ValueError):
            data.image_id({"image_id": "invalid"})

    @unittest.skipUnless((data.BASE / "flickr30k/dataset.json").exists(), "prepare Flickr30k first")
    def test_crosschecked_split(self):
        root = data.BASE / "flickr30k"
        audited = data.audit(root / "source")
        corpus, queries, rels = data.load_split(root)
        self.assertEqual(audited["queries"], queries)
        self.assertEqual(audited["qrels"], rels)
        self.assertEqual(set(image.reverse_labels(rels)), set(corpus))
        self.assertEqual(len(queries), 5000)
        self.assertEqual(len(set(queries.values())), 4999)
        _, images, captions, _ = stores(root, False, "cuda")
        self.assertEqual(images.config["dim"], 768)
        self.assertEqual(captions.config["model"], image.MODEL)
