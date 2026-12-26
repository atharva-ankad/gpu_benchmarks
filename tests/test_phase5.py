import csv
import hashlib
import unittest

import numpy as np

from analysis5.analyze import OUT, bootstrap, choose, frontier, policy


class Analysis(unittest.TestCase):
    def test_frontier_and_ties(self):
        score = {"a": 0.6, "b": 0.6, "c": 0.5, "d": 0.7, "e": 0.6}
        cost = {"a": 5, "b": 5, "c": 6, "d": 8, "e": 6}
        self.assertEqual(frontier(score, cost), {"a", "b", "d"})
        self.assertEqual(choose(score, cost, 6), "a")
        self.assertIsNone(choose(score, cost, 3))
        with self.assertRaises(ValueError):
            frontier(score, {"d": 10})
        with self.assertRaises(ValueError):
            frontier(dict(score, a=float("nan")), cost)

    def test_held_out_choices(self):
        train = {"fp16": 0.8, "int8": 0.79, "binary": 0.73, "merge-4": 0.77}
        cost = {"fp16": 100, "int8": 52, "binary": 7, "merge-4": 26}
        result = list(policy(train, cost))
        self.assertEqual(
            [r[2] for r in result], ["binary", "binary", "merge-4", "merge-4", "int8", "fp16"]
        )
        self.assertEqual(result[2][3], "binary")
        for _, limit, method, _ in result:
            self.assertLessEqual(cost[method], limit)

    def test_equal_task_weight(self):
        np.testing.assert_allclose(bootstrap([np.zeros(4), np.ones(100)]), [0.5, 0.5])
        a = np.array([0.2, -0.5, 0.4, 0.0])
        np.testing.assert_array_equal(bootstrap([a]), bootstrap([a]))

    @unittest.skipUnless((OUT / "methods.csv").exists(), "Phase 5 analysis unavailable")
    def test_saved_tables(self):
        def read(name):
            with (OUT / f"{name}.csv").open() as f:
                return list(csv.DictReader(f))

        self.assertEqual(len(read("methods")), 15)
        metrics = {r["method"]: r for r in read("quality")}
        for r in read("methods"):
            self.assertAlmostEqual(float(r["macro"]), float(metrics[r["method"]]["ndcg@5"]))
        for row in read("paired"):
            if row["task"] == "macro":
                expected = float(metrics[row["a"]]["ndcg@5"]) - float(metrics[row["b"]]["ndcg@5"])
                self.assertAlmostEqual(float(row["delta"]), expected)
                self.assertEqual(sum(int(row[k]) for k in ["wins", "ties", "losses"]), 1445)
        self.assertEqual(len(read("selector")), 24)
        for row in read("selector"):
            self.assertNotIn(row["target"], row["training"].split("+"))
            self.assertLessEqual(int(row["bytes"]), int(row["cap_bytes"]))
            self.assertGreaterEqual(float(row["regret"]), -1e-12)
        for row in read("gpu_selector"):
            self.assertLessEqual(int(row["peak_bytes"]), int(row["cap_bytes"]))
            self.assertGreaterEqual(float(row["regret"]), -1e-12)
        for row in read("contention"):
            self.assertAlmostEqual(
                sum(float(row[k]) for k in ("queue", "encoder_wait", "encode", "score", "other")),
                float(row["mean_extra"]),
            )
        for row in read("economics"):
            self.assertTrue(0 <= float(row["ndcg@5"]) <= 1)
            self.assertEqual(int(row["rank_changes"]), 0)

    @unittest.skipUnless((OUT / "run.json").exists(), "No Phase 5 run selected")
    def test_heldout_evidence(self):
        from analysis5.analyze import METHODS, ROOT, events, read

        base = ROOT / "artifacts/phase5/economics_reports_eng_v2"
        raw = ROOT / "results/phase5" / read(OUT / "run.json")["validation_run"]
        if not (raw / "run.json").exists() or not (base / "qrels.json").exists():
            self.skipTest("Local ignored datasets and event files unavailable")
        run = read(raw / "run.json")
        receipts = {}
        for name in ("corpus", "qrels", "queries"):
            receipts[name] = hashlib.sha256((base / f"{name}.json").read_bytes()).hexdigest()
        self.assertEqual(read(base / "dataset.json")["manifests"], receipts)
        self.assertEqual(run["status"], "passed")
        labels = read(base / "qrels.json")
        corpus = read(base / "corpus.json")
        self.assertEqual(set(labels), set(read(base / "queries.json")))
        self.assertEqual((len(corpus), len(labels), sum(map(len, labels.values()))), (452, 58, 907))
        self.assertEqual({v for q in labels.values() for v in q.values()}, {2})
        weights = 1 / np.log2(np.arange(2, 7))
        for method in METHODS:
            rows = list(events(raw / f"{method}.jsonl"))
            self.assertEqual(len(rows), len(labels))
            self.assertEqual({r["id"] for r in rows}, set(labels))
            for r in rows:
                relevant = labels[r["id"]]
                ids, scores = zip(*r["hits"], strict=True)
                self.assertEqual(len(set(ids)), 10)
                self.assertTrue(set(ids) <= corpus.keys())
                self.assertTrue(np.isfinite(scores).all() and (np.diff(scores) <= 0).all())
                hit = [int(key in relevant) for key in ids]
                metrics = r["metrics"]
                self.assertAlmostEqual(
                    metrics["ndcg@5"], np.dot(hit[:5], weights) / sum(weights[: len(relevant)])
                )
                self.assertAlmostEqual(metrics["mrr@10"], 1 / (1 + hit.index(1)) if any(hit) else 0)
                for k in [1, 5]:
                    self.assertAlmostEqual(metrics[f"recall@{k}"], sum(hit[:k]) / len(relevant))
                self.assertGreater(r["ms"], 0)
            info = run["methods"][method]
            for key, value in info["metrics"].items():
                self.assertAlmostEqual(value, np.mean([r["metrics"][key] for r in rows]))
            self.assertAlmostEqual(info["latency_p95"], np.percentile([r["ms"] for r in rows], 95))
        pairs = list(events(raw / "order.jsonl"))
        self.assertEqual(len(pairs), 128)
        for m in ("fp16", "int8", "binary", "merge-4"):
            ids_by_order = [
                {r["id"] for r in pairs if r["first"] == dev and r["method"] == m}
                for dev in ("cpu", "cuda")
            ]
            self.assertEqual(len(ids_by_order[0]), 16)
            self.assertEqual(*ids_by_order)
