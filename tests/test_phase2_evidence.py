"""Check real, locally completed B0 runs without an encoder or a GPU."""

import json
import math
import unittest

import numpy as np

from baseline.compare import compare
from baseline.data import BASE, ROOT, digest
from baseline.encode import stores


def read(path):
    return json.loads(path.read_text())


class Evidence(unittest.TestCase):
    def check_metrics(self, rankings, qrels, per_query, metrics, corpus, *, any_hit=False):
        self.assertEqual(rankings.keys(), qrels.keys())
        self.assertEqual(per_query.keys(), qrels.keys())
        for q, pairs in rankings.items():
            self.assertEqual(per_query[q].keys(), metrics.keys())
            documents = [d for d, _ in pairs]
            self.assertEqual(len(pairs), 10)
            self.assertEqual(len(set(documents)), 10)
            self.assertTrue(set(documents).issubset(corpus))
            self.assertTrue(all(math.isfinite(v) for _, v in pairs))
            self.assertEqual(pairs, sorted(pairs, key=lambda p: (-p[1], int(p[0]))))
            # All four pinned test sets have binary labels.
            self.assertEqual(set(qrels[q].values()), {1})
            ranks = [documents.index(d) + 1 for d in qrels[q] if d in documents]
            for metric, value in per_query[q].items():
                name, cutoff = metric.split("@")
                k = int(cutoff)
                if name == "recall":
                    hits = sum(r <= k for r in ranks)
                    expected = float(hits > 0) if any_hit else hits / len(qrels[q])
                elif name == "mrr":
                    expected = max((1 / r for r in ranks if r <= k), default=0.0)
                elif name == "ndcg":
                    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(qrels[q]))))
                    expected = sum(1 / math.log2(r + 1) for r in ranks if r <= k) / ideal
                else:
                    self.fail(metric)
                self.assertAlmostEqual(value, expected)
        for key, value in metrics.items():
            self.assertAlmostEqual(value, sum(row[key] for row in per_query.values()) / len(qrels))

    def check_dataset(self, name, counts):
        directory = ROOT / "results/phase2" / name
        comparisons = sorted(directory.glob("B0-comparison-*.json"))
        if not comparisons:
            self.skipTest(f"No completed {name} B0")
        comparison = read(comparisons[-1])
        self.assertTrue(comparison["passed"])
        actual = compare(*(directory / run for run in comparison["runs"]))
        for key, value in actual.items():
            self.assertEqual(comparison[key], value)
        self.assertEqual(comparison["devices"], ["cuda", "cpu"])
        self.assertEqual(comparison["changed_top10_queries"], [])
        self.assertLessEqual(comparison["max_abs_error_shared_hits"], 1e-4)
        root = BASE / name
        dataset = read(root / "dataset.json")
        self.assertEqual(dataset["stats"]["counts"], counts)
        for key, sha in dataset["manifests"].items():
            self.assertEqual(digest(root / f"{key}.json"), sha)
        corpus = read(root / "corpus.json")
        queries = read(root / "queries.json")
        rels = read(root / "qrels.json")
        self.assertEqual(queries.keys(), rels.keys())
        self.assertEqual([len(corpus), len(queries), sum(map(len, rels.values()))], counts)
        for device, folder in zip(comparison["devices"], comparison["runs"], strict=True):
            path = directory / folder
            info = read(path / "run.json")
            self.assertEqual(info["status"], "passed")
            self.assertEqual(info["device"], device)
            self.assertEqual(info["dataset_revision"], dataset["revision"])
            self.assertEqual(info["stored"]["dataset_sha256"], digest(root / "dataset.json"))
            self.assertEqual(info["stored"]["dtype"], "float16")
            self.assertEqual(info["scoring_dtype"], "float32")
            fourth = "recall@10" if name == "flickr30k" else "ndcg@5"
            self.assertEqual(set(info["metrics"]), {"recall@1", "recall@5", "mrr@10", fourth})
            self.assertEqual(info["pairs"], counts[0] * counts[1])
            self.assertGreater(info["operations"]["search"]["ms"], 0)
            self.assertLessEqual(info["reference"]["max_abs_error"], 1e-4)
            if device == "cuda":
                self.assertIn("RTX 2050", info["gpu"])
                mem = info["operations"]["search"]["memory"]
                self.assertGreater(mem["nvml_process_bytes"], 0)
                self.assertLessEqual(mem["peak_allocated_bytes"], mem["peak_reserved_bytes"])
                self.assertLessEqual(mem["peak_reserved_bytes"], info["vram_bytes"])
            for key, expected in [("pages", corpus), ("queries", queries)]:
                idx = root / "full-cuda" / key / "index.json"
                self.assertEqual(info[key]["index_sha256"], digest(idx))
                index = read(idx)
                self.assertEqual(set(index["ids"]), set(expected))
                self.assertEqual(index["config"], info["stored"])
                if device == "cuda":
                    for n, part in enumerate(index["parts"]):
                        self.assertEqual(digest(idx.parent / f"{n:05d}.npy"), part["sha256"])
                self.assertEqual(
                    info[key]["payload_bytes"], info[key]["rows"] * info["stored"]["dim"] * 2
                )
            self.check_metrics(
                read(path / "rankings.json"),
                rels,
                read(path / "per_query.json"),
                info["metrics"],
                corpus,
            )

            if name == "flickr30k":
                self.assertEqual(info["reverse_metrics"].keys(), info["metrics"].keys())
                reverse = {d: {} for d in corpus}
                for q, labels in rels.items():
                    (d,) = labels.keys()
                    reverse[d][q] = 1
                self.assertTrue(all(len(row) == 5 for row in reverse.values()))
                self.assertEqual(info["stored"]["dim"], 768)
                self.assertEqual(info["reference"]["candidates_checked"], 3000)
                self.assertEqual(info["reverse_reference"]["candidates_checked"], 15000)
                self.assertLessEqual(info["reverse_reference"]["max_abs_error"], 1e-5)
                self.assertGreater(info["operations"]["image_to_text"]["ms"], 0)
                for direction in (comparison, comparison["image_to_text"]):
                    self.assertTrue(direction["passed"])
                    self.assertEqual(direction["changed_top10_queries"], [])
                    self.assertLessEqual(direction["max_abs_error_shared_hits"], 1e-5)
                self.check_metrics(
                    read(path / "reverse_rankings.json"),
                    reverse,
                    read(path / "per_image.json"),
                    info["reverse_metrics"],
                    queries,
                    any_hit=True,
                )

    def test_flickr30k(self):
        self.check_dataset("flickr30k", [1000, 5000, 5000])

    def test_flickr_all_pairs_against_numpy(self):
        """Check both full rankings with independently normalized FP64 vectors."""
        directory = ROOT / "results/phase2/flickr30k"
        comparisons = sorted(directory.glob("B0-comparison-*.json"))
        if not comparisons:
            self.skipTest("No completed Flickr30k B0")
        path = directory / read(comparisons[-1])["runs"][0]
        _, images, captions, _ = stores(BASE / "flickr30k", False, "cuda")

        def normalized(store):
            rows = sorted(store.read(), key=lambda pair: int(pair[0]))
            ids, matrices = zip(*rows, strict=True)
            x = np.concatenate(matrices).astype(np.float64)
            return np.asarray(ids), x / np.linalg.norm(x, axis=1)[:, None]

        photos, texts = normalized(images), normalized(captions)
        for (queries, x), (gallery, y), filename in [
            (texts, photos, "rankings.json"),
            (photos, texts, "reverse_rankings.json"),
        ]:
            ranks = read(path / filename)
            for start in range(0, len(x), 64):
                group = queries[start : start + 64]
                scores = x[start : start + 64] @ y.T
                best = np.argsort(-scores, kind="stable")[:, :10]
                self.assertEqual(gallery[best].tolist(), [[d for d, _ in ranks[q]] for q in group])
                np.testing.assert_allclose(
                    np.take_along_axis(scores, best, axis=1),
                    [[v for _, v in ranks[q]] for q in group],
                    atol=1e-5,
                    rtol=0,
                )

    def test_arxivqa(self):
        self.check_dataset("arxivqa", [500, 500, 500])

    def test_infovqa(self):
        self.check_dataset("infovqa", [500, 494, 500])

    def test_docvqa(self):
        self.check_dataset("docvqa", [500, 451, 500])
