"""Pair two score runs only if both read exactly the same shards."""

import json
import math
from pathlib import Path


def compare(left, right):
    def load(folder):
        record = json.loads((folder / "run.json").read_text())
        if record["status"] != "passed":
            raise ValueError("Cannot compare failed runs")
        return record, json.loads((folder / "rankings.json").read_text())

    a, first = load(Path(left))
    b, second = load(Path(right))
    for name in (
        "dataset",
        "dataset_revision",
        "split",
        "scope",
        "pages",
        "queries",
        "stored",
        "scoring_dtype",
        "top_k",
    ):
        if a[name] != b[name]:
            raise ValueError(f"Control mismatch: {name}")
    if first.keys() != second.keys() or len(first) != a["queries"]["items"]:
        raise ValueError("Different or incomplete query sets")
    if a["scope"] == "B0":
        if (a["device"], b["device"]) != ("cuda", "cpu") or a["stored"]["dtype"] != "float16":
            raise ValueError("B0 requires CUDA and CPU scoring of the same FP16 embeddings")
        if (a["pages"]["items"], a["queries"]["items"]) != (500, 500):
            raise ValueError("Incomplete ArxivQA test coverage")
        if (a["block"], a["document_tile"]) != (b["block"], b["document_tile"]):
            raise ValueError("Block sizes differ between B0 controls")
    differences = []
    max_error = 0
    for q, hits in first.items():
        other = second[q]
        for ranking in (hits, other):
            if len(ranking) != min(a["top_k"], a["pages"]["items"]) or len(dict(ranking)) != len(
                ranking
            ):
                raise ValueError("Missing or duplicate ranked IDs")
        if [d for d, _ in hits] != [d for d, _ in other]:
            differences.append(q)
        values = dict(other)
        for doc, score in hits:
            if doc in values:
                error = abs(score - values[doc])
                if not math.isfinite(error):
                    raise ValueError("Nonfinite score difference")
                max_error = max(max_error, error)
    return dict(
        devices=[a["device"], b["device"]],
        queries=len(first),
        changed_top10_queries=differences,
        max_abs_error_shared_hits=max_error,
        metric_delta={k: b["metrics"][k] - v for k, v in a["metrics"].items()},
        passed=not differences and max_error <= 1e-4 and a["metrics"] == b["metrics"],
    )
