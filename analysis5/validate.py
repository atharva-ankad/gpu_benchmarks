"""Matched gallery, real file sizes, warmed single-query CUDA scoring and full quality."""

import json
import time
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from baseline.data import BASE, ROOT, digest, write_json
from baseline.encode import stores
from baseline.search import evaluate_rankings
from compression.build import candidates, totals, variants
from compression.retrieve import search
from experiments.accuracy import rank
from experiments.common import TAG, make, now
from scripts._probe import Run

from .holdout import DEST, NAME, SPEC, SPLITS


def timed(view, x, device):
    if device == "cuda":
        torch.cuda.synchronize()
    start = now()
    hits = search(view, x, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    return now() - start, hits


def check(a, b):
    if (
        len(a) != 10
        or len(b) != 10
        or max(abs(x - y) for (_, x), (_, y) in zip(a, b, strict=True)) > 1e-4
    ):
        raise ValueError("Top scores changed beyond tolerance")
    return list(dict(a)) == list(dict(b))


def order_probe(file):
    from tempfile import TemporaryDirectory

    store, _, _, meta = candidates("arxivqa", "pages")
    _, _, questions, _ = stores(BASE / "arxivqa", False, "cuda")
    ids = np.random.default_rng(42).choice(questions.ids, 35, replace=False).tolist()
    # Small balanced crossover on the first 16 timed query IDs from E3.
    samples = dict(questions.read())
    for label in ["fp16", "int8", "binary", "merge-4"]:
        with TemporaryDirectory() as work:
            db = make(Path(work) / "index", store, meta, label, islice(store.read(), 128))
            view = db.snapshot()
            for key in ids[:3]:
                for dev in ("cuda", "cpu"):
                    timed(view, samples[key], dev)
            for rep in range(2):
                for i, key in enumerate(ids[3:19]):
                    first = "cpu" if (rep + i) % 2 else "cuda"
                    times = {}
                    prev = None
                    for dev in (first, "cpu" if first == "cuda" else "cuda"):
                        times[dev], hits = timed(view, samples[key], dev)
                        if prev is not None and not check(prev, hits):
                            raise ValueError("Device mismatch in order control")
                        prev = hits
                    file.write(
                        json.dumps(dict(method=label, rep=rep, id=key, first=first, **times)) + "\n"
                    )


@torch.inference_mode()
def run():
    tag = str(time.time_ns())
    out = ROOT / "results/phase5" / tag
    out.mkdir(parents=True)
    print(out, flush=True)
    rec = Run(
        "cuda", "ModernVBERT/colmodernvbert-merged", "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0"
    )
    d = rec.data
    for key in ("embeddings", "gpu_validated", "inference_dtype", "operations", "timing"):
        d.pop(key, None)
    try:
        rec.prepare()
        torch.set_float32_matmul_precision("highest")
        _, pages, questions, rels = stores(DEST, False, "cuda")
        src = dict(
            dataset=NAME,
            dataset_revision=SPEC.revision,
            encoder=pages.config,
            kind="pages",
            index_sha256=digest(pages.manifest),
            query_sha256=digest(questions.manifest),
        )
        queries = list(questions.read())
        labels = ["fp16"] + [c.name for c in variants("document", 128)]
        np.random.default_rng(42).shuffle(labels)
        d.update(
            source=src,
            methods={},
            order=labels,
            seed=42,
            scoring_dtype="float32",
            units="ms and bytes",
            phase3=TAG,
            original=pages.summary(),
            status="running",
        )
        write_json(out / "run.json", d)
        for label in labels:
            start = now()
            db = make(DEST / tag / label, pages, src, label, pages.read())
            view = db.snapshot()
            info = dict(**totals(db.root), build_ms=now() - start, version=view.version)
            if [k for k, _ in view.read()] != pages.ids:
                raise ValueError("Candidate mismatch")
            blocked = rank(view.read(), queries, False, "cuda")
            for _, q in queries[:3]:
                timed(view, q, "cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            results = {}
            times = {}
            changed = []
            for key, q in queries:
                times[key], results[key] = timed(view, q, "cuda")
                if not check(results[key], blocked[key]):
                    changed.append(key)
            per, quality = evaluate_rankings(results, rels)
            info.update(
                metrics=quality,
                memory=rec.memory(),
                rank_changes=changed,
                latency_p95=float(np.percentile(list(times.values()), 95)),
            )
            with (out / f"{label}.jsonl").open("x") as f:
                for key, _ in queries:
                    f.write(
                        json.dumps(dict(id=key, metrics=per[key], hits=results[key], ms=times[key]))
                        + "\n"
                    )
            d["methods"][label] = info
            write_json(out / "run.json", d)
            print(label, quality["ndcg@5"], info["latency_p95"], len(changed), flush=True)
        with (out / "order.jsonl").open("x", buffering=1) as f:
            order_probe(f)
        d["status"] = "passed"
    except Exception as exc:
        d.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(out / "run.json", d)


if __name__ == "__main__":
    with patch.dict(SPLITS, {NAME: SPEC}):
        run()
