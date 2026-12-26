"""Pair two score runs only if both read exactly the same shards."""

import json
import math
from pathlib import Path

from .catalog import SPLITS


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
    if a["scope"] == "B0":
        if (a["device"], b["device"]) != ("cuda", "cpu") or a["stored"]["dtype"] != "float16":
            raise ValueError("B0 requires CUDA and CPU scoring of the same FP16 embeddings")
        spec = next((s for s in SPLITS.values() if s.repo == a["dataset"]), None)
        if (
            not spec
            or spec.revision != a["dataset_revision"]
            or (a["pages"]["items"], a["queries"]["items"]) != spec.counts[:2]
        ):
            raise ValueError("Incomplete or unknown test split")
        if (a["block"], a["document_tile"]) != (b["block"], b["document_tile"]):
            raise ValueError("Block sizes differ between B0 controls")
    flickr = a["dataset"] == SPLITS["flickr30k"].repo
    report = compare_rankings(
        first,
        second,
        a["queries"]["items"],
        a["pages"]["items"],
        a["top_k"],
        a["metrics"],
        b["metrics"],
        1e-5 if flickr else 1e-4,
    )
    report["devices"] = [a["device"], b["device"]]
    if flickr:
        reverse = [
            json.loads((Path(folder) / "reverse_rankings.json").read_text())
            for folder in (left, right)
        ]
        report["image_to_text"] = compare_rankings(
            *reverse,
            a["pages"]["items"],
            a["queries"]["items"],
            a["top_k"],
            a["reverse_metrics"],
            b["reverse_metrics"],
            1e-5,
        )
        report["passed"] = report["passed"] and report["image_to_text"]["passed"]
    return report


def compare_rankings(first, second, query_count, candidate_count, k, metrics, control, tolerance):
    if first.keys() != second.keys() or len(first) != query_count:
        raise ValueError("Different or incomplete query sets")
    if metrics.keys() != control.keys() or not metrics:
        raise ValueError("Missing or inconsistent metrics")
    differences = []
    max_error = 0
    for q, hits in first.items():
        other = second[q]
        for ranking in (hits, other):
            if len(ranking) != min(k, candidate_count) or len(dict(ranking)) != len(ranking):
                raise ValueError("Missing or duplicate ranked IDs")
            if not all(math.isfinite(value) for _, value in ranking):
                raise ValueError("Nonfinite score")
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
        queries=len(first),
        changed_top10_queries=differences,
        max_abs_error_shared_hits=max_error,
        metric_delta={key: control[key] - v for key, v in metrics.items()},
        passed=not differences and max_error <= tolerance and metrics == control,
    )
