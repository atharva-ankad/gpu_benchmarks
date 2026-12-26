"""E3 live query encoding and paired CUDA/CPU scoring with the same embeddings."""

from dataclasses import replace
from itertools import islice

import numpy as np
import torch

from baseline.data import load_split
from compression.ingest import LiveEncoder
from compression.retrieve import search

from .common import BASE, make, now, source


class DecodeTimer:
    def __init__(self, codec):
        self.codec = codec
        self.dim = codec.dim
        self.total = 0.0

    def decode(self, raw):
        start = now()
        x = self.codec.decode(raw)
        self.total += now() - start
        return x


def latency(r, tmp, *, name, label, initial, repeats, nq):
    store, _, _, meta = source(name)
    db = make(tmp / "index", store, meta, label, islice(store.read(), initial))
    model = LiveEncoder(db.track)
    texts = load_split(BASE / name)[1]
    ids = np.random.default_rng(42).choice(list(texts), nq + 3, replace=False).tolist()
    r.data.update(
        source=meta,
        query_ids=ids[3:],
        warmup_ids=ids[:3],
        cpu_control="score only, same CUDA-produced FP16 query",
    )
    timer = DecodeTimer(db.codec)

    def perform(key):
        torch.cuda.synchronize()
        start = now()
        q = model.vector(texts[key])
        torch.cuda.synchronize()
        encoded = now()
        view = replace(db.snapshot(), codec=timer)
        timer.total = 0.0
        gpu = search(view, q, device="cuda")
        torch.cuda.synchronize()
        finish = now()
        gpu_decode = timer.total
        timer.total = 0.0
        cpu_start = now()
        cpu = search(view, q, device="cpu")
        end = now()
        same = list(dict(cpu)) == list(dict(gpu))
        eps = 1e-5 if db.track == "image" else 1e-4
        if any(abs(a - b) > eps for (_, a), (_, b) in zip(cpu, gpu, strict=True)):
            raise ValueError("Paired search scores differ")
        return dict(
            id=key,
            encode=encoded - start,
            score=finish - encoded,
            latency=finish - start,
            cpu_score=end - cpu_start,
            gpu_decode=gpu_decode,
            cpu_decode=timer.total,
            same_ids=same,
            hits=gpu,
            cpu_hits=cpu,
            version=view.version,
        )

    for key in ids[:3]:
        perform(key)
    r.data["warm"] = r.memory()
    r.reset()
    for rep in range(repeats):
        for key in ids[3:]:
            r.log(repeat=rep, **perform(key))
    r.data["measured"] = r.memory()
