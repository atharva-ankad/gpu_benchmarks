import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np

from compression import index
from compression.codec import PRECISION, STRUCTURAL, Codec
from compression.index import Index
from compression.retrieve import search


class Insertion(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.x = np.array([[1, 1, 1]], "f2")

    def make(self, method="fp16", track="document", factor=1):
        codec = Codec(method, 3, factor)
        return Index.create(self.root / (track + codec.name), codec, track, {})

    def test_every_method_and_version(self):
        for track in ["document", "image"]:
            for method in PRECISION + (STRUCTURAL if track == "document" else ()):
                for factor in [2, 4, 8] if method in STRUCTURAL else [1]:
                    db = self.make(method, track, factor)
                    self.assertEqual(search(db.snapshot(), self.x), [])
                    negative = -self.x if track == "image" else np.repeat(-self.x, 17, axis=0)
                    db.append([("12", negative), ("2", -self.x)])
                    before = db.snapshot()
                    self.assertTrue(all(s < 0 for _, s in search(before, self.x)))
                    first = index.segment(db.root, 1)
                    stamp = (first.stat().st_ino, first.read_bytes())
                    self.assertEqual(db.append([("9", self.x)]), 2)
                    self.assertEqual((first.stat().st_ino, first.read_bytes()), stamp)
                    after = Index(db.root).snapshot()
                    self.assertEqual((after.count, after.version), (3, 2))
                    self.assertEqual(search(after, self.x, k=1)[0][0], "9")
                    self.assertEqual(len(search(before, self.x)), 2)

    def test_ties_padding_and_top_k(self):
        db = self.make()
        db.append([(str(i), -self.x) for i in range(10, 2, -1)])
        db.append([("2", -self.x), ("11", -2 * np.tile(self.x, (257, 1)))])
        self.assertEqual(search(db.snapshot(), self.x, k=2), [("2", -3.0), ("3", -3.0)])
        for q in [self.x * 0, self.x[:, :2], np.full_like(self.x, np.nan)]:
            with self.assertRaises(ValueError):
                search(db.snapshot(), q)

    def test_errors(self):
        db = self.make("int8", "image")
        db.append([("1", self.x)])
        for batch in [
            [],
            [("01", self.x)],
            [("1", self.x)],
            [("a", self.x)],
            [("2", self.x), ("2", self.x)],
            [("3", self.x), ("4", self.x * 0)],
            [("3", np.tile(self.x, (2, 1)))],
            [(str(i), self.x) for i in range(100, 165)],
        ]:
            with self.assertRaises(ValueError):
                db.append(batch)
            self.assertEqual(db.snapshot().version, 1)
        with self.assertRaises(ValueError):
            self.make("pool", "image", 2)
        part = index.segment(db.root, 1)
        part.write_bytes(part.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            search(db.snapshot(), self.x)

    def test_failed_publication_and_retry(self):
        db = self.make()
        original = index.publish

        def fail(path, *args):
            if path.name == "HEAD":
                raise OSError("interrupted")
            original(path, *args)

        with patch.object(index, "publish", fail), self.assertRaises(OSError):
            db.append([("1", self.x)])
        self.assertEqual(search(Index(db.root).snapshot(), self.x), [])
        db.append([("2", self.x)])
        self.assertEqual(search(db.snapshot(), self.x), [("2", 3.0)])

    def test_read_during_commit(self):
        db = self.make("binary")
        db.append([("1", -self.x)])
        staged, resume = Event(), Event()
        original = index.publish

        def pause(path, *args):
            if path.name == "HEAD":
                staged.set()
                if not resume.wait(5):
                    raise TimeoutError
            original(path, *args)

        with ThreadPoolExecutor(1) as pool, patch.object(index, "publish", pause):
            writer = pool.submit(db.append, [("2", self.x), ("3", self.x)])
            try:
                self.assertTrue(staged.wait(5))
                old = Index(db.root).snapshot()
                self.assertEqual([d for d, _ in search(old, self.x)], ["1"])
            finally:
                resume.set()
            self.assertEqual(writer.result(), 2)
        self.assertEqual([d for d, _ in search(db.snapshot(), self.x)], ["2", "3", "1"])
        self.assertEqual(len(search(old, self.x)), 1)

    def test_concurrent_writers(self):
        db = self.make()

        def insert(i):
            try:
                return Index(db.root).append([(str(i), self.x)])
            except ValueError as e:
                self.assertIn("already committed", str(e))
                return 0

        with ThreadPoolExecutor(4) as pool:
            versions = list(pool.map(insert, [1, 2, 3, 3, 4, 5, 6, 7]))
        self.assertEqual(sorted(versions), list(range(8)))
        self.assertEqual({int(k) for k, _ in db.snapshot().read()}, set(range(1, 8)))
