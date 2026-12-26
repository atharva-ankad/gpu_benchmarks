"""Check real, locally completed B0 runs without an encoder or a GPU."""
import json
import math
import unittest

from baseline.data import BASE, ROOT, digest


def read(path):
    return json.loads(path.read_text())


class Evidence(unittest.TestCase):
    def check_metrics(self, rankings, qrels, per_query, metrics, corpus):
        self.assertEqual(rankings.keys(), qrels.keys())
        self.assertEqual(per_query.keys(), qrels.keys())
        for q, pairs in rankings.items():
            documents = [d for d,_ in pairs]
            self.assertEqual(len(pairs),10)
            self.assertEqual(len(set(documents)),10)
            self.assertTrue(set(documents).issubset(corpus))
            self.assertTrue(all(math.isfinite(v) for _,v in pairs))
            self.assertEqual(pairs, sorted(pairs, key=lambda p: (-p[1], int(p[0]))))
            # All four pinned test sets have binary labels.
            self.assertEqual(set(qrels[q].values()), {1})
            ranks = [documents.index(d)+1 for d in qrels[q] if d in documents]
            for metric,value in per_query[q].items():
                name, cutoff = metric.split("@")
                k = int(cutoff)
                if name=="recall":
                    expected = sum(r<=k for r in ranks) / len(qrels[q])
                elif name=="mrr":
                    expected = max((1/r for r in ranks if r<=k), default=0.)
                elif name=="ndcg":
                    ideal = sum(1/math.log2(i+2) for i in range(min(k,len(qrels[q]))))
                    expected = sum(1/math.log2(r+1) for r in ranks if r<=k)/ideal
                else:
                    self.fail(metric)
                self.assertAlmostEqual(value,expected)
        for key,value in metrics.items():
            self.assertAlmostEqual(value,sum(row[key] for row in per_query.values())/len(qrels))

    def check_dataset(self, name, counts):
        directory=ROOT/"results/phase2"/name
        comparisons=sorted(directory.glob("B0-comparison-*.json"))
        if not comparisons:
            self.skipTest(f"No completed {name} B0")
        comparison=read(comparisons[-1])
        self.assertTrue(comparison["passed"])
        self.assertEqual(comparison["devices"],["cuda","cpu"])
        self.assertEqual(comparison["changed_top10_queries"],[])
        self.assertLessEqual(comparison["max_abs_error_shared_hits"],1e-4)
        root=BASE/name
        dataset=read(root/"dataset.json")
        self.assertEqual(dataset["stats"]["counts"],counts)
        for key,sha in dataset["manifests"].items():
            self.assertEqual(digest(root/f"{key}.json"),sha)
        corpus=read(root/"corpus.json")
        queries=read(root/"queries.json")
        rels=read(root/"qrels.json")
        self.assertEqual(queries.keys(),rels.keys())
        self.assertEqual([len(corpus),len(queries),sum(map(len,rels.values()))], counts)
        for device, folder in zip(comparison["devices"],comparison["runs"],strict=True):
            path=directory/folder
            info=read(path/"run.json")
            self.assertEqual(info["status"],"passed")
            self.assertEqual(info["device"],device)
            self.assertEqual(info["dataset_revision"],dataset["revision"])
            self.assertEqual(info["stored"]["dataset_sha256"],digest(root/"dataset.json"))
            self.assertEqual(info["stored"]["dtype"],"float16")
            self.assertEqual(info["scoring_dtype"],"float32")
            self.assertEqual(info["pairs"],counts[0]*counts[1])
            self.assertGreater(info["operations"]["search"]["ms"],0)
            self.assertLessEqual(info["reference"]["max_abs_error"],1e-4)
            if device=="cuda":
                self.assertIn("RTX 2050",info["gpu"])
                mem=info["operations"]["search"]["memory"]
                self.assertGreater(mem["nvml_process_bytes"],0)
                self.assertLessEqual(mem["peak_allocated_bytes"],mem["peak_reserved_bytes"])
                self.assertLessEqual(mem["peak_reserved_bytes"],info["vram_bytes"])
            for key,expected in [("pages", corpus),("queries", queries)]:
                idx=root/"full-cuda"/key/"index.json"
                self.assertEqual(info[key]["index_sha256"],digest(idx))
                self.assertEqual(set(read(idx)["ids"]),set(expected))
                self.assertEqual(info[key]["payload_bytes"],info[key]["rows"]*info["stored"]["dim"]*2)
            self.check_metrics(read(path/"rankings.json"),rels,read(path/"per_query.json"),
                               info["metrics"],corpus)

    def test_arxivqa(self):
        self.check_dataset("arxivqa", [500,500,500])
