import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baseline import data
from baseline.encode import valid_tokens
from baseline.store import Shards, validate


class Inputs(unittest.TestCase):
    def test_ids_and_many_to_many(self):
        records = [{"corpus-id": d, "query-id": q, "score": 1} for q, d in [(0, 1), (0, 2), (1, 1)]]

        def convert(rows):
            return data.judgments(rows, {"1", "2", "3"}, ["0", "1"])

        self.assertEqual(convert(records), {"0": {"1": 1, "2": 1}, "1": {"1": 1}})
        for bad in [
            records[:2],
            records * 2,
            records + [dict(records[0], **{"corpus-id": 4})],
            [dict(records[0], score=-1)] + records[1:],
        ]:
            with self.assertRaises(ValueError):
                convert(bad)
        for value in (None, -1, False, 2.0, ""):
            with self.assertRaises(ValueError):
                data.key(value)

    def test_mask(self):
        x = torch.tensor([[1.0, 2.0], [100.0, 90.0], [3.0, 4.0]])

        def select(mask):
            return valid_tokens(dict(token_embeddings=x, attention_mask=torch.tensor(mask)))

        torch.testing.assert_close(select([1, 0, 1]), x[[0, 2]])
        for bad in ([1], [1, 2, 1]):
            with self.assertRaises(ValueError):
                select(bad)

    @unittest.skipUnless((data.BASE / "arxivqa/dataset.json").exists(), "run prepare first")
    def test_real_split(self):
        root = data.BASE / "arxivqa"
        audited = data.audit(root / "source")
        c, q, r = data.load_split(root)
        self.assertEqual(audited["qrels"], r)
        self.assertEqual(audited["queries"], q)
        self.assertEqual(len(c), 500)
        self.assertEqual(len(set(c)), 500)
        self.assertEqual(next(data.images(root, c, 5))[0], list(c)[5])
        self.assertEqual([len(x) for x in data.load_split(root, True)], [12, 12, 12])

    def test_remaining_vidore_splits(self):
        names = ["infovqa", "docvqa"]
        if not all((data.BASE / name / "dataset.json").exists() for name in names):
            self.skipTest("Optional ViDoRe splits absent")
        for name, n_queries, multi in [("infovqa", 494, 3), ("docvqa", 451, 22)]:
            root = data.BASE / name
            corpus, questions, rels = data.load_split(root)
            self.assertEqual(len(corpus), 500)
            self.assertEqual(len(questions), n_queries)
            self.assertEqual(sum(len(r) > 1 for r in rels.values()), multi)
            source = {
                (str(row["query-id"]), str(row["corpus-id"]), row["score"])
                for row in data.rows(root / "source", "qrels")
            }
            self.assertEqual(len(source), 500)
            self.assertEqual(source, {(q, d, v) for q, r in rels.items() for d, v in r.items()})
            with self.assertRaises(ValueError):
                data.load_split(root, True)


class Storage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(dim=2, dtype="float16")
        self.items = {str(i): np.full((i, 2), i, np.float16) for i in range(1, 6)}
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def open(self):
        return Shards(self.root, self.items, self.cfg)

    def test_resume_and_corruption(self):
        def interrupt(x):
            if len(x) == 4:
                raise RuntimeError("interrupted")
            return x

        with self.assertRaises(RuntimeError):
            self.open().build(self.items.items(), interrupt, 2)
        store = self.open()
        self.assertEqual(store.count, 2)
        with self.assertRaises(ValueError):
            list(store.read())
        store.build(list(self.items.items())[2:], lambda x: x, 2)
        rows = dict(self.open().read())
        self.assertEqual(list(rows), list(self.items))
        for k, x in self.items.items():
            np.testing.assert_array_equal(x, rows[k])
        self.assertEqual(store.summary()["payload_bytes"], 60)
        with self.assertRaises(ValueError):
            Shards(self.root, self.items, dict(self.cfg, dim=3))
        with self.assertRaises(ValueError):
            Shards(self.root, reversed(self.items), self.cfg)
        store.file(0).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.open()

    def test_invalid_payload(self):
        for x in [
            np.zeros((2, 2)),
            np.ones((0, 2)),
            np.ones((1, 3)),
            np.full((2, 2), np.nan),
            np.full((1, 2), np.inf),
        ]:
            with self.assertRaises(ValueError):
                validate(x.astype("float16"), 2, "float16")
        with self.assertRaises(ValueError):
            self.open().build(reversed(list(self.items.items())), lambda x: x)
