"""Offline Phase 3 storage audit. Only two fixed queries per candidate store."""

import csv
import json
import os
import platform
import time
from dataclasses import asdict
from itertools import batched, islice
from types import SimpleNamespace

import numpy as np
import torch

from baseline.data import BASE, ROOT, digest, write_json
from baseline.encode import stores
from baseline.search import top_k

from .codec import STRUCTURAL, Codec
from .index import LIMIT, Index
from .retrieve import search


def variants(track, dim):
    yield Codec("int8", dim)
    yield Codec("binary", dim)
    if track == "document":
        for name in STRUCTURAL:
            for factor in (2, 4, 8):
                yield Codec(name, dim, factor)


def totals(root):
    files = [p.stat() for p in root.iterdir() if p.is_file()]
    return dict(
        disk_bytes=sum(f.st_size for f in files),
        allocated_bytes=sum(f.st_blocks * 512 for f in files),
    )


def candidates(name, kind):
    """Bind inputs to the hashes used by the successful Phase 2 comparison."""
    root = BASE / name
    _, pages, queries, _ = stores(root, False, "cuda")
    folder = ROOT / "results/phase2" / name
    comparison = sorted(folder.glob("B0-comparison-*.json"))[-1]
    pair = json.loads(comparison.read_bytes())
    if not pair["passed"] or pair["devices"] != ["cuda", "cpu"]:
        raise ValueError("No validated B0 control")
    cpu = folder / pair["runs"][1]
    info = json.loads((cpu / "run.json").read_bytes())
    for label, store in [("pages", pages), ("queries", queries)]:
        if store.summary() != info[label] or store.config != info["stored"]:
            raise ValueError("Phase 2 store differs from B0")
    if kind == "queries":
        if name != "flickr30k":
            raise ValueError("Caption index only for Flickr30k")
        pages, queries = queries, pages
    ranks = cpu / ("rankings.json" if kind == "pages" else "reverse_rankings.json")
    ref = json.loads(ranks.read_bytes())
    sample = dict(islice(queries.read(), 2))
    source = dict(
        dataset=name,
        split="test",
        dataset_revision=info["dataset_revision"],
        kind=kind,
        encoder=pages.config,
        index_sha256=digest(pages.manifest),
        query_sha256=digest(queries.manifest),
        comparison=comparison.name,
    )
    return pages, sample, {q: ref[q] for q in sample}, source


def check_hits(hits, expected, eps):
    if [d for d, _ in hits] != [d for d, _ in expected]:
        raise ValueError("B0 ranking mismatch")
    if any(abs(a - b) > eps for (_, a), (_, b) in zip(hits, expected, strict=True)):
        raise ValueError("B0 score mismatch")


def reference(q, x, track):
    if track == "document":
        return float(np.max(q @ x.T, axis=1).sum())
    return float(np.dot(q[0], x[0]) / (np.linalg.norm(q) * np.linalg.norm(x)))


def verify(snapshot, store, sample, base, device):
    """Stream FP64 reference scores. Check every candidate against the retained cutoff."""
    codec = snapshot.codec
    docs = snapshot.track == "document"
    eps = 1e-4 if docs else 1e-5
    refs = {q: {} for q in sample}
    queries = {q: x.astype(np.float64) for q, x in sample.items()}
    rows = 0
    for (key, x), (original, y) in zip(snapshot.read(), store.read(), strict=True):
        if key != original or len(x) != codec.rows(len(y)):
            raise ValueError("Candidate IDs or row count changed")
        rows += len(x)
        if codec.method == "int8":
            a = y.astype("f")
            if np.any(
                np.abs(x - a) > np.max(np.abs(a), axis=1, keepdims=True) * (0.5 / 127 + 1e-6)
            ):
                raise ValueError("INT8 rounding error")
        elif codec.method == "binary":
            if not np.array_equal(x > 0, y >= 0):
                raise ValueError("Packed signs changed")
        elif not np.allclose(np.linalg.norm(x, axis=1), 1, atol=0.001):
            raise ValueError("Invalid document row norm")
        a = x.astype(np.float64)
        for q, query in queries.items():
            refs[q][key] = reference(query, a, snapshot.track)
    results = {}
    for q, query in sample.items():
        hits = search(snapshot, query, device=device)
        scores = refs[q]
        expected = top_k(list(scores.items()), 10)
        if len(hits) != len(expected) or len(dict(hits)) != len(hits):
            raise ValueError("Incomplete search")
        err = max(abs(scores[d] - s) for d, s in hits)
        if err > eps or any(
            abs(scores[d] - exact) > 2 * eps
            for (d, _), (_, exact) in zip(hits, expected, strict=True)
        ):
            raise ValueError("FP64 reference disagrees with ranked scores")
        results[q] = dict(
            hits=hits,
            reference_error=err,
            overlap_with_b0=len(set(dict(hits)) & set(dict(base[q]))),
        )
    return rows, results


def audit_store(name, kind, output, report, device):
    store, sample, base, source = candidates(name, kind)
    track = "image" if name == "flickr30k" else "document"
    dim = store.config["dim"]
    b0 = SimpleNamespace(track=track, codec=Codec("fp16", dim), read=store.read)
    for q, x in sample.items():
        check_hits(search(b0, x, device=device), base[q], 1e-4 if track == "document" else 1e-5)
    original = store.summary()
    sizes = totals(store.path)
    if original["disk_bytes"] != sizes["disk_bytes"]:
        raise ValueError("Unexpected file in B0")
    directory = output / name / kind
    result = dict(source=source, original={**original, **sizes}, b0_checks=base, variants={})
    report["stores"][f"{name}/{kind}"] = result
    for codec in variants(track, dim):
        start = time.perf_counter()
        db = Index.create(directory / codec.name, codec, track, source)
        for batch in batched(store.read(), LIMIT[track]):
            db.append(batch)
        seconds = time.perf_counter() - start
        view = Index(db.root).snapshot()
        rows, checks = verify(view, store, sample, base, device)
        sizes = totals(db.root)
        data = rows * codec.row_bytes
        scale = 4 * rows if codec.method == "int8" else 0
        padding = rows * (-dim % 8) if codec.method == "binary" else 0
        record = dict(
            codec=asdict(codec),
            **sizes,
            rows=rows,
            items=view.count,
            version=view.version,
            code_bytes=data - scale,
            scale_bytes=scale,
            padding_bits=padding,
            metadata_bytes=sizes["disk_bytes"] - data,
            ratio=original["disk_bytes"] / sizes["disk_bytes"],
            savings=1 - sizes["disk_bytes"] / original["disk_bytes"],
            build_seconds=seconds,
            checks=checks,
        )
        result["variants"][codec.name] = record
        print(
            name,
            kind,
            codec.name,
            sizes["disk_bytes"],
            f"{record['ratio']:.3f}x",
            f"{seconds:.2f}s",
            flush=True,
        )


def build(device):
    tag = str(time.time_ns())
    output = ROOT / "artifacts/phase3" / tag
    output.mkdir(parents=True, exist_ok=False)
    folder = ROOT / "results/phase3"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"storage-{tag}.json"
    print(path, flush=True)
    report = dict(
        run=tag,
        status="running",
        stores={},
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        device=device,
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        torch_threads=torch.get_num_threads(),
        seed=42,
        scoring_dtype="float32",
        reference_dtype="float64",
    )
    try:
        for name in ("arxivqa", "infovqa", "docvqa", "flickr30k"):
            for kind in ("pages", "queries") if name == "flickr30k" else ("pages",):
                audit_store(name, kind, output, report, device)
                write_json(path, report)
        write_table(report, path.with_suffix(".csv"))
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        write_json(path, report)
    return path


def write_table(report, path):
    """Small, portable results table for review without copying any embeddings."""
    fields = (
        "items",
        "rows",
        "code_bytes",
        "scale_bytes",
        "padding_bits",
        "metadata_bytes",
        "disk_bytes",
        "allocated_bytes",
        "build_seconds",
    )
    with path.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "run",
                "candidates",
                "method",
                "b0_bytes",
                "b0_allocated_bytes",
                *fields,
                "ratio",
                "saved_percent",
            ]
        )
        for label, store in sorted(report["stores"].items()):
            original = store["original"]
            for method, row in sorted(store["variants"].items()):
                writer.writerow(
                    [
                        report["run"],
                        label,
                        method,
                        original["disk_bytes"],
                        original["allocated_bytes"],
                        *[row[k] for k in fields],
                        round(row["ratio"], 6),
                        round(row["savings"] * 100, 6),
                    ]
                )
