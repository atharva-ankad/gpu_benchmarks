"""Pinned ViDoRe v1 BEIR splits. Only fetch() may access the network."""

import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/phase2"
DATASET = "vidore/arxivqa_test_subsampled_beir"
REVISION = "4abc1ddbb7247b6bb1447227923c0b9ebef5dd49"
FILES = {
    "corpus": (77165595, "0c6eb7c3cfea1170bf667baebe3483264bfdf161129919f4a48d61db7f00cfc5"),
    "queries": (30417, "8b79de0faed1ab653aaad7171a9359c15ca680b02a328e7330d022accb00c618"),
    "qrels": (6729, "4cad681f037ccf47fefc29c51f82316286f9a68902af53c9f28df6184dc6b09b"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def verify(path, spec):
    if path.stat().st_size != spec[0] or digest(path) != spec[1]:
        raise ValueError(f"Size or SHA-256 mismatch: {path}")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2**30:
        raise OSError("Allow at least 1 GiB free before fetching ArxivQA")
    for name, spec in FILES.items():
        path = root / f"{name}.parquet"
        if path.exists():
            verify(path, spec)
            continue
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}/test-00000-of-00001.parquet"
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=90) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f, length=1024 * 1024)
        verify(tmp, spec)
        os.replace(tmp, path)


def rows(root, name):
    extras = str(ROOT / ".cache/phase2-deps")
    if extras not in sys.path:
        sys.path.append(extras)
    import pyarrow.parquet as pq

    with pq.ParquetFile(root / f"{name}.parquet", memory_map=True, pre_buffer=False) as file:
        for batch in file.iter_batches(
            batch_size=1 if name == "corpus" else 128, use_threads=False
        ):
            yield from batch.to_pylist()


def key(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid numeric ID: {value!r}")
    return str(value)


def judgments(records, corpus, queries):
    qrels = {q: {} for q in queries}
    for row in records:
        q, d = key(row["query-id"]), key(row["corpus-id"])
        score = row["score"]
        if q not in qrels or d not in corpus or d in qrels[q]:
            raise ValueError(f"Unknown or duplicate qrel: {q}, {d}")
        if type(score) is not int or score < 0:
            raise ValueError("Expected nonnegative integer relevance")
        qrels[q][d] = score
    if not qrels or any(not any(rel.values()) for rel in qrels.values()):
        raise ValueError("Each query needs a positive judgment")
    return qrels


def audit(source):
    for name, spec in FILES.items():
        verify(source / f"{name}.parquet", spec)
    corpus, queries = {}, {}
    for pos, row in enumerate(rows(source, "corpus")):
        doc = key(row["corpus-id"])
        if doc in corpus:
            raise ValueError(f"Duplicate corpus ID {doc}")
        raw = row["image"]["bytes"]
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
            corpus[doc] = dict(
                row=pos,
                size=image.size,
                path=row["image"]["path"],
                sha256=hashlib.sha256(raw).hexdigest(),
            )
    for row in rows(source, "queries"):
        q, text = key(row["query-id"]), row["query"]
        if q in queries or not text or not text.strip():
            raise ValueError(f"Duplicate query ID or missing text: {q}")
        queries[q] = text
    qrels = judgments(rows(source, "qrels"), corpus, queries)
    counts = [len(corpus), len(queries), sum(map(len, qrels.values()))]
    if counts != [500, 500, 500]:
        raise ValueError(f"Wrong ArxivQA split counts: {counts}")
    stats = dict(
        counts=counts,
        duplicate_image_bytes=len(corpus) - len({d["sha256"] for d in corpus.values()}),
        duplicate_query_texts=len(queries) - len(set(queries.values())),
        unjudged_documents=len(corpus.keys() - {d for rel in qrels.values() for d in rel}),
    )
    return dict(
        dataset=DATASET,
        revision=REVISION,
        split="test",
        files=FILES,
        stats=stats,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
    )


def prepare(root, download=False):
    source = root / "source"
    if download:
        fetch(source)
    manifest = audit(source)
    for name in ("corpus", "queries", "qrels"):
        write_json(root / f"{name}.json", manifest.pop(name))
    manifest["manifests"] = {k: digest(root / f"{k}.json") for k in ("corpus", "queries", "qrels")}
    write_json(root / "dataset.json", manifest)
    return manifest


def load_split(root, pilot=False):
    meta = json.loads((root / "dataset.json").read_text())
    if (meta["dataset"], meta["revision"], meta["split"]) != (DATASET, REVISION, "test"):
        raise ValueError("Wrong source revision or split")
    mappings = []
    for name in ("corpus", "queries", "qrels"):
        path = root / f"{name}.json"
        if digest(path) != meta["manifests"][name]:
            raise ValueError(f"Changed manifest: {name}")
        mappings.append(json.loads(path.read_text()))
    corpus, queries, qrels = mappings
    # Keep the same order on resume regardless of JSON object ordering.
    ids = sorted(corpus, key=lambda k: corpus[k]["row"])
    qids = sorted(queries, key=int)
    if pilot:
        ids, qids = ids[:12], qids[:12]
        if any(not qrels[q].keys() <= set(ids) for q in qids):
            raise ValueError("Pilot would drop judgments")
    return ({d: corpus[d] for d in ids}, {q: queries[q] for q in qids}, {q: qrels[q] for q in qids})


def images(root, corpus, start):
    verify(root / "source/corpus.parquet", FILES["corpus"])
    for i, (doc, row) in enumerate(zip(corpus, rows(root / "source", "corpus"), strict=False)):
        if i < start:
            continue
        raw = row["image"]["bytes"]
        if key(row["corpus-id"]) != doc or hashlib.sha256(raw).hexdigest() != corpus[doc]["sha256"]:
            raise ValueError("Image/manifest mismatch")
        with Image.open(io.BytesIO(raw)) as im:
            yield doc, im.convert("RGB")
