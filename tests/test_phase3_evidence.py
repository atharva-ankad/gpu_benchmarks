"""Verify locally measured Phase 3 records and actual files without a GPU."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baseline.data import BASE, ROOT, digest
from compression.build import candidates, write_table
from compression.index import Index, segment

RESULTS = ROOT / "results/phase3"


def read(path):
    return json.loads(path.read_bytes())


class Evidence(unittest.TestCase):
    def latest(self, pattern):
        files = sorted(RESULTS.glob(pattern))
        if not files:
            self.skipTest(f"No saved {pattern}")
        data = read(files[-1])
        self.assertEqual(data["status"], "passed")
        return data

    def test_storage(self):
        report = self.latest("storage-*.json")
        self.assertEqual(len(report["stores"]), 5)
        count = 0
        for label, store in report["stores"].items():
            name, kind = label.split("/")
            original = BASE / name / "full-cuda" / kind
            self.assertEqual(digest(original / "index.json"), store["source"]["index_sha256"])
            b0 = sum(p.stat().st_size for p in original.iterdir())
            self.assertEqual(b0, store["original"]["disk_bytes"])
            ids = read(original / "index.json")["ids"]
            for method, data in store["variants"].items():
                root = ROOT / "artifacts/phase3" / report["run"] / label / method
                view = Index(root).snapshot()
                count += 1
                self.assertEqual(view.count, len(ids))
                self.assertEqual(view.version, data["version"])
                self.assertEqual(view.codec.name, method)
                self.assertEqual(read(root / "config.json")["source"], store["source"])
                total = sum(p.stat().st_size for p in root.iterdir())
                self.assertEqual(total, data["disk_bytes"])
                self.assertAlmostEqual(data["ratio"], b0 / total)
                self.assertAlmostEqual(data["savings"], 1 - total / b0)
                self.assertGreater(data["build_seconds"], 0)
                self.assertGreater(b0, total)
                payload = 0
                found = []
                for v in range(1, view.version + 1):
                    file = segment(root, v)
                    with file.open("rb") as f:
                        header = json.loads(f.readline())
                        size = file.stat().st_size - f.tell()
                    self.assertEqual(header["entries"][-1][1], size)
                    found.extend(key for key, end in header["entries"])
                    payload += size
                self.assertEqual(found, ids)
                self.assertEqual(total - payload, data["metadata_bytes"])
                self.assertEqual(payload, data["code_bytes"] + data["scale_bytes"])
                self.assertEqual(data["scale_bytes"], data["rows"] * 4 if method == "int8" else 0)
                self.assertEqual(len(data["checks"]), 2)
                for hit in data["checks"].values():
                    self.assertEqual(len(dict(hit["hits"])), 10)
                    self.assertLessEqual(
                        hit["reference_error"], 1e-5 if name == "flickr30k" else 1e-4
                    )
        self.assertEqual(count, 46)

    def test_real_reencoding(self):
        report = self.latest("storage-*.json")
        for label, store in report["stores"].items():
            src, _, _, _ = candidates(*label.split("/"))
            key, matrix = next(src.read())
            for method in store["variants"]:
                root = ROOT / "artifacts/phase3" / report["run"] / label / method
                codec = Index(root).codec
                with segment(root, 1).open("rb") as file:
                    first, end = json.loads(file.readline())["entries"][0]
                    self.assertEqual(first, key)
                    self.assertEqual(file.read(end), codec.encode(key, matrix), method)

    def test_csv(self):
        report = self.latest("storage-*.json")
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "rows.csv"
            write_table(report, out)
            self.assertEqual(len(out.read_text().splitlines()), 47)
            self.assertEqual(
                out.read_bytes(), (RESULTS / f"storage-{report['run']}.csv").read_bytes()
            )

    def test_replay(self):
        report = self.latest("storage-*.json")
        replay = self.latest(f"recheck-{report['run']}-*.json")
        for label, store in report["stores"].items():
            for method, data in store["variants"].items():
                for q, saved in data["checks"].items():
                    got = replay["stores"][label][method][q]
                    self.assertEqual([d for d, v in got], [d for d, v in saved["hits"]])
                    for d, v in got:
                        self.assertAlmostEqual(
                            v,
                            dict(saved["hits"])[d],
                            delta=1e-5 if label.startswith("flickr") else 1e-4,
                        )

    def test_insertions(self):
        for track, n in [("document", 15), ("image", 6)]:
            report = self.latest(f"insert-{track}-*.json")
            self.assertEqual(len(report["checks"]), n)
            self.assertEqual(report["runtime"]["device"], "cuda")
            for row in report["checks"].values():
                prior = dict(row["before"])
                current = dict(row["after"])
                self.assertEqual(row["version"], 2)
                self.assertNotIn(row["inserted"], prior)
                self.assertEqual(set(current), set(prior) | {row["inserted"]})
                self.assertEqual(list(current).index(row["inserted"]) + 1, row["rank"])
