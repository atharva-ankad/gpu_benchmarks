"""Check archived evidence without inference. Raw files are local and optional."""

import math
import unittest
from collections import defaultdict

from baseline.data import BASE, digest
from experiments.report import RAW, SUMMARY, read, trials


class SavedExperiments(unittest.TestCase):
    def recorded(self, stage):
        manifest = SUMMARY / "runs.json"
        if not manifest.exists() or stage not in read(manifest)["suites"]:
            self.skipTest("Suite has not been recorded")
        folder = RAW / read(manifest)["suites"][stage]
        if not folder.exists():
            self.skipTest("Raw results absent")
        return trials(folder)

    def test_accuracy_from_original_labels(self):
        cases = 0
        for _, cfg, data, rows in self.recorded("E1"):
            root = BASE / cfg["name"]
            labels = read(root / "qrels.json")
            corpus = read(root / "corpus.json")
            photo = cfg["name"] == "flickr30k"
            if cfg["kind"] == "queries":
                corpus = set(labels)
                reverse = defaultdict(dict)
                for q, ds in labels.items():
                    for d in ds:
                        reverse[d][q] = 1
                labels = reverse
            self.assertEqual(
                data["source"]["encoder"]["dataset_sha256"], digest(root / "dataset.json")
            )
            seen = defaultdict(set)
            for row in rows:
                query = row["id"]
                self.assertNotIn(query, seen[row["method"]])
                seen[row["method"]].add(query)
                hits = row["hits"]
                ids = [d for d, v in hits]
                self.assertEqual(len(set(ids)), 10)
                self.assertTrue(all(d in corpus for d in ids))
                self.assertEqual(hits, sorted(hits, key=lambda p: (-p[1], int(p[0]))))
                rel = labels[query]
                places = [i for i, d in enumerate(ids, 1) if d in rel]
                metrics = row["metrics"]
                self.assertAlmostEqual(metrics["mrr@10"], 1 / places[0] if places else 0)
                for k in [1, 5, 10] if photo else [1, 5]:
                    n = sum(i <= k for i in places)
                    self.assertAlmostEqual(
                        metrics[f"recall@{k}"], int(n > 0) if photo else n / len(rel)
                    )
                if not photo:
                    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 5)))
                    gain = sum(1 / math.log2(i + 1) for i in places if i <= 5)
                    self.assertAlmostEqual(metrics["ndcg@5"], gain / ideal)
            for queries in seen.values():
                self.assertEqual(queries, labels.keys())
            cases += len(seen)
        self.assertEqual(cases, 51)

    def test_real_memory_boundaries(self):
        jobs = 0
        for _, cfg, data, rows in self.recorded("E2"):
            jobs += 1
            ends = data["payload_ends"]
            self.assertEqual(len(ends), 1500 if cfg["track"] == "document" else 1000)
            self.assertEqual(sorted(set(ends)), ends)
            self.assertEqual(len({tuple(item) for item in data["order"]}), len(ends))
            for cap, n in data["capacity"].items():
                self.assertLessEqual(ends[n - 1], int(cap))
                if n < len(ends):
                    self.assertGreater(ends[n], int(cap))
                self.assertIn(n, [r["items"] for r in rows])
            for row in rows:
                self.assertEqual(row["passes"], 3)
                self.assertGreaterEqual(row["resident"]["allocated_bytes"], row["payload"])
                for state in ["peak", "streamed"]:
                    mem = row[state]
                    self.assertGreater(mem["nvml_process_bytes"], 0)
                    self.assertLessEqual(mem["peak_allocated_bytes"], mem["peak_reserved_bytes"])
                    self.assertLessEqual(mem["peak_reserved_bytes"], data["vram_bytes"])
        self.assertEqual(jobs, 18)

    def test_paired_latency(self):
        seq = {}
        count = 0
        for _, cfg, data, rows in self.recorded("E3"):
            ids = [row["id"] for row in rows]
            self.assertEqual(seq.setdefault(cfg["name"], ids), ids)
            self.assertEqual(ids, data["query_ids"] * 4)
            for row in rows:
                self.assertAlmostEqual(row["latency"], row["encode"] + row["score"])
                self.assertLessEqual(row["gpu_decode"], row["score"])
                self.assertLessEqual(row["cpu_decode"], row["cpu_score"])
                self.assertEqual(list(dict(row["hits"])), list(dict(row["cpu_hits"])))
                count += 1
        self.assertEqual(count, 1280)

    def test_live_workloads(self):
        for stage, expected in [("E4", 10), ("E5", 16)]:
            schedules = {}
            jobs = 0
            for _, cfg, data, rows in self.recorded(stage):
                jobs += 1
                key = (cfg.get("name"), cfg["mode"])
                seq = sorted((row["action"], row["id"], row["scheduled"]) for row in rows)
                self.assertEqual(seq, schedules.setdefault(key, seq))
                self.assertEqual(len(rows), cfg["nq"] + cfg["nadd"])
                self.assertEqual(data["final_count"], cfg["initial"] + cfg["nadd"])
                self.assertEqual(data["final_version"], data["base_version"] + cfg["nadd"])
                self.assertEqual(data["final_bytes"] > data["initial_bytes"], cfg["nadd"] > 0)
                if cfg["nq"] and cfg["nadd"]:
                    self.assertGreater(data["overlapping_queries"], 0)
                for row in rows:
                    self.assertAlmostEqual(row["latency"], row["end"] - row["scheduled"])
                    self.assertEqual(
                        row["count"], cfg["initial"] + row["version"] - data["base_version"]
                    )
                    if row["action"] == "insert":
                        self.assertGreater(row["segment_bytes"], row["payload"])
                        self.assertGreater(row["commit"], 0)
            self.assertEqual(jobs, expected)
