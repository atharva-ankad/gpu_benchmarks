"""Fast app regressions, independent of model weights. Run with .venv-app."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pymupdf

from .core import CODECS, Gallery, Library, Problem, key, render
from .samples import samples


class FakeEncoder:
    def __init__(self, track):
        self.track = track
        self.run = SimpleNamespace(data={})
        self.n = 0

    def vector(self, value):
        self.n += 1
        shape = (5, 128) if self.track == "document" else (1, 768)
        return np.random.default_rng(self.n).normal(size=shape).astype("f2")


class LibraryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.lib = Library(self.root, FakeEncoder, "cpu")
        self.files = samples()
        self.pdf = self.files["Orbital mission.pdf"]
        self.image = self.files["Astronaut.png"]

    def test_add_reopen_compare_and_score(self):
        info = self.lib.add("../../My PDF.PDF", self.pdf)
        self.assertEqual(info["name"], "My PDF.PDF")
        self.assertEqual(info["pages"], 2)
        self.assertTrue((self.root / info["id"] / "2.jpg").exists())
        self.assertEqual(info["id"], hashlib.sha256(self.pdf).hexdigest())
        self.assertEqual(self.lib.encoder.n, 2)
        item = self.lib.add("photo.png", self.image)
        other = Library(self.root, FakeEncoder, "cpu")
        self.assertEqual(len(other.entries()), 2)
        for track, entry in (("document", info), ("image", item)):
            for method in CODECS[track]:
                index = self.root / entry["id"] / method
                self.assertEqual(
                    sum(f.stat().st_size for f in index.iterdir()), entry["sizes"][method]
                )
                snapshot = Gallery(self.root, track, [entry], method)
                self.assertEqual(
                    [k for k, _ in snapshot.read()],
                    [key(entry["id"], i + 1) for i in range(entry["pages"])],
                )
        result = other.query("launch", {"document": "merge-4", "image": "int8"}, True)
        for t, data in result["tracks"].items():
            self.assertEqual(len(data["variants"]), 2)
            for group in data["variants"].values():
                self.assertEqual(len(group["hits"]), 2 if t == "document" else 1)
                self.assertGreater(group["ms"], 0)
        self.assertNotIn("allocated", result["memory"])
        self.assertEqual(other.encoder.n, 1)

    def test_duplicates_do_not_reencode(self):
        self.lib.add("photo.png", self.image)
        with self.assertRaisesRegex(Problem, "Already indexed"):
            self.lib.add("renamed.png", self.image)
        self.assertEqual(self.lib.encoder.n, 1)
        second = self.lib.add("photo.png", (Path(__file__).parent / "icon.png").read_bytes())
        self.assertEqual(len(self.lib.entries()), 2)
        self.assertEqual(second["pages"], 1)

    def test_rollback_after_segment_and_retry(self):
        with pymupdf.open() as pdf:
            for _ in range(9):
                pdf.new_page(width=48, height=48)
            data = pdf.tobytes()

        def fail(n):
            if n == 9:
                self.assertTrue(any(self.root.glob(".pending-*/fp16/*.seg")))
                self.assertEqual(self.lib.entries(), [])
                raise MemoryError

        with self.assertRaisesRegex(Problem, "Insufficient memory"):
            self.lib.add("nine.pdf", data, fail)
        self.assertIsNone(self.lib.encoder)
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(self.lib.add("nine.pdf", data)["pages"], 9)
        self.assertEqual(
            len(
                self.lib.query("test", {"document": "int8"}, k=12)["tracks"]["document"][
                    "variants"
                ]["int8"]["hits"]
            ),
            9,
        )

    def test_corruption_detected(self):
        entry = self.lib.add("sample.pdf", self.pdf)
        path = self.root / entry["id"] / "int8" / "00000001.seg"
        path.write_bytes(path.read_bytes()[:-10])
        with self.assertRaisesRegex(ValueError, "Corrupt segment"):
            self.lib.query("test", {"document": "int8"})

    def test_preflight_and_bad_request(self):
        with (
            patch("folio.core.available_ram", return_value=0),
            self.assertRaisesRegex(Problem, "memory"),
        ):
            self.lib.add("sample.pdf", self.pdf)
        with (
            patch("folio.core.shutil.disk_usage", return_value=SimpleNamespace(free=0)),
            self.assertRaisesRegex(Problem, "disk"),
        ):
            self.lib.add("sample.pdf", self.pdf)
        with self.assertRaisesRegex(Problem, "Add a file"):
            self.lib.query("test", {"document": "int8"})
        for text, method in [("", "fp16"), ("test", "merge-4"), ("z" * 257, "int8")]:
            with self.assertRaises(Problem):
                self.lib.query(text, {"image": method})

    def test_invalid_files(self):
        for name, data in [
            ("x.txt", self.pdf),
            ("x.png", self.pdf),
            ("x.pdf", b"bad"),
            ("x.jpg", b""),
        ]:
            with self.subTest(name=name), self.assertRaises(Problem):
                self.lib.add(name, data)
        self.assertFalse(list(self.root.iterdir()))

    def test_pdf_limits(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            locked = pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="test", owner_pw="test"
            )
            for _ in range(200):
                pdf.new_page()
            too_many = pdf.tobytes()
        for data in (locked, too_many):
            with self.assertRaisesRegex(Problem, "unlocked PDF"):
                list(render(data, ".pdf"))
