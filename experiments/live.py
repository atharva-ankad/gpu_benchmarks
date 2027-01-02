"""Open-loop arrivals, one FIFO worker per direction, one shared model."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from threading import Lock

import torch
from PIL import Image

from baseline.data import image_id, load_split, rows
from compression.index import segment
from compression.ingest import LiveEncoder
from compression.retrieve import search

from .common import BASE, make, now, source


class Timed:
    def __init__(self, codec):
        self.codec = codec
        self.dim = codec.dim
        self.decode = codec.decode

    def encode(self, *args):
        start = now()
        raw = self.codec.encode(*args)
        self.ms = now() - start
        self.payload = len(raw)
        return raw


def incoming(name, start, n, folder):
    root = BASE / name
    corpus, _, _ = load_split(root)
    files = []
    for row in islice(rows(root / "source", "corpus"), start, start + n):
        key = image_id(row)
        raw = row["image"]["bytes"]
        if hashlib.sha256(raw).hexdigest() != corpus[key]["sha256"]:
            raise ValueError("Unverified input")
        path = folder / key
        path.write_bytes(raw)
        files.append((key, path))
    if len(files) != n:
        raise ValueError("Input exhausted")
    return files


def decode(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def live(r, tmp, *, label, mode, initial, nq, nadd, q_ms, add_ms, name="arxivqa",
         load_arrivals=incoming):
    store, _, _, meta = source(name)
    db = make(tmp / "index", store, meta, label, islice(store.read(), initial))
    db.codec = Timed(db.codec)
    old = db.snapshot()

    def disk_bytes():
        return sum(p.stat().st_size for p in db.root.iterdir())

    r.data["initial_bytes"] = disk_bytes()
    corpus, texts, _ = load_split(BASE / name)
    queries = list(texts.items())[:nq]
    files = load_arrivals(name, initial, nadd, tmp)
    allowed = list(corpus)[: initial + nadd]
    model = LiveEncoder(db.track)
    r.data.update(
        source=meta,
        streams="one per worker, encoder mutex through stream sync",
        query_ids=[q for q, _ in queries],
        incoming_ids=[key for key, _ in files],
        base_version=old.version,
    )
    if nq:
        search(old, model.vector(queries[0][1]), device="cuda")
    if nadd:
        model.vector(decode(files[0][1]))
    r.data["warm"] = r.memory()
    r.reset()
    mutex = Lock()
    start = now() + 200

    def worker(work, period, action):
        stream = torch.cuda.Stream()
        records = []
        with torch.inference_mode(), torch.cuda.stream(stream):
            for i, (key, value) in enumerate(work):
                due = i * period
                time.sleep(max(0, (start + due - now()) / 1000))
                began = now()
                snap = db.snapshot()
                ready = now()
                if action == "insert":
                    value = decode(value)
                prepared = now()
                with mutex:
                    acquired = now()
                    matrix = model.vector(value)
                    stream.synchronize()
                    encoded = now()
                if action == "query":
                    hits = search(snap, matrix, device="cuda")
                    stream.synchronize()
                    end = now()
                    if snap.count != initial + snap.version - old.version or not set(
                        dict(hits)
                    ) <= set(allowed[: snap.count]):
                        raise ValueError("Snapshot violation")
                    extra = dict(
                        score=end - encoded, hits=hits, version=snap.version, count=snap.count
                    )
                else:
                    ver = db.append([(key, matrix)])
                    end = now()
                    if ver != old.version + i + 1:
                        raise ValueError("Lost commit")
                    extra = dict(
                        compress=db.codec.ms,
                        commit=end - encoded - db.codec.ms,
                        version=ver,
                        payload=db.codec.payload,
                        segment_bytes=segment(db.root, ver).stat().st_size,
                        count=initial + i + 1,
                    )
                row = dict(
                    action=action,
                    id=key,
                    scheduled=due,
                    begin=began - start,
                    end=end - start,
                    queue=began - start - due,
                    encoder_wait=acquired - prepared,
                    decode=prepared - ready,
                    encode=encoded - acquired,
                    service=end - began,
                    latency=end - start - due,
                    **extra,
                )
                r.log(**row)
                records.append(row)
        return records

    with ThreadPoolExecutor(max_workers=2) as pool:
        q = pool.submit(worker, queries, q_ms, "query")
        a = pool.submit(worker, files, add_ms, "insert")
        qr, ar = q.result(), a.result()
    r.data["measured"] = r.memory()
    r.data["final_bytes"] = disk_bytes()
    new = db.snapshot()
    if [d for d, _ in new.read()] != allowed or [d for d, _ in old.read()] != allowed[:initial]:
        raise ValueError("Version visibility failed")
    if not all(x["end"] <= y["begin"] + 1 for x, y in zip(ar, ar[1:], strict=False)):
        raise ValueError("FIFO violation")
    for row in qr:
        earlier = sum(a["end"] <= row["begin"] for a in ar)
        if row["count"] < initial + earlier:
            raise ValueError("Stale query snapshot")
    duration = max(x["end"] for x in qr + ar)
    r.data.update(
        duration=duration,
        queries=len(qr),
        inserts=len(ar),
        qps=1000 * len(qr) / duration,
        ips=1000 * len(ar) / duration,
        final_count=new.count,
        final_version=new.version,
        overlapping_queries=sum(
            any(x["begin"] < a["end"] and a["begin"] < x["end"] for a in ar) for x in qr
        ),
    )
