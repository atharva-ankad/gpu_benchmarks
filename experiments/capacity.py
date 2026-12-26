"""E2. Measured real prefixes and exact packed payload budgets. Host metadata."""

from bisect import bisect_right
from itertools import batched, islice
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.nn.utils.rnn import pad_sequence

from baseline.search import maxsim_block, top_k
from compression.build import check_hits, totals
from compression.index import Index, checksum, header, segment
from compression.retrieve import search

from .common import ROOT, TAG, method, source


def packed(store):
    if not hasattr(store, "version"):
        for key, x in store.read():
            yield key, x.tobytes()
        return
    for v in range(1, store.version + 1):
        with segment(store.root, v).open("rb") as f:
            meta = header(f, v)
            raw = f.read()
        if meta.pop("sha256") != checksum(meta, raw):
            raise ValueError("Invalid payload")
        start = 0
        for key, end in meta["entries"]:
            yield key, raw[start:end]
            start = end


def unpack(raw, codec):
    d = codec.dim
    n = len(raw) // codec.row_bytes
    if codec.method == "int8":
        codes = raw[: n * d].view(torch.int8).view(n, d)
        return codes.float() * raw[n * d :].view(torch.float32).view(n, 1)
    if codec.method == "binary":
        shifts = torch.arange(8, dtype=torch.uint8, device=raw.device)
        signs = (raw.view(n, -1, 1) >> shifts) & 1
        return (signs.view(n, -1)[:, :d].float() * 2 - 1) / (d**0.5)
    return raw.view(torch.float16).view(n, d).float()


def resident_search(buffer, ends, query, codec, image):
    q = torch.from_numpy(query).to(buffer.device, dtype=torch.float32)
    best = []
    for group in batched(range(len(ends)), 64 if image else 8):
        rows = [unpack(buffer[ends[i - 1] if i else 0 : ends[i]], codec) for i in group]
        if image:
            scores = (normalize(q) @ normalize(torch.cat(rows)).T)[0]
        else:
            x = pad_sequence(rows, batch_first=True)
            mask = torch.arange(x.shape[1])[None, :] < torch.tensor([len(a) for a in rows])[:, None]
            scores = maxsim_block(q, x, mask.to(buffer.device), 256)
        best = top_k(best + [(str(i), v) for i, v in zip(group, scores.tolist(), strict=True)], 10)
    return best


@torch.inference_mode()
def capacity(r, tmp, *, label, track):
    image = track == "image"
    codec = method(label, 768 if image else 128)
    sources = []
    meta = []
    ends = []
    idmap = []
    total = 0
    for name in ["flickr30k"] if image else ["arxivqa", "infovqa", "docvqa"]:
        gallery, sample, _, config = source(name)
        if not sources:
            query = next(iter(sample.values()))
        store = gallery
        if label != "fp16":
            db = Index(ROOT / "artifacts/phase3" / TAG / name / "pages" / label)
            if db.codec != codec or db.config["source"] != config:
                raise ValueError("Invalid source")
            store = db.snapshot()
        sources.append(store)
        meta.append(dict(config=config, **totals(gallery.path if label == "fp16" else store.root)))
        for key, (stored_key, raw) in zip(gallery.ids, packed(store), strict=True):
            if stored_key != key or len(raw) % codec.row_bytes:
                raise ValueError("Mismatched capacity input")
            total += len(raw)
            ends.append(total)
            idmap.append([name, key])

    def stream(n):
        matrices = (x for s in sources for _, x in s.read())
        return ((str(i), x) for i, x in enumerate(islice(matrices, n)))

    limits = [65536, 524288] if image else [8 * 2**20, 64 * 2**20]
    maxima = {str(limit): bisect_right(ends, limit) for limit in limits}
    sizes = sorted({128, 500, 1000, len(ends), *maxima.values()})
    r.data.update(sources=meta, capacity=maxima, order=idmap, payload_ends=ends, sizes=sizes)
    r.save()
    for n in sizes:
        snap = SimpleNamespace(codec=codec, track=track, read=lambda n=n: stream(n))
        torch.cuda.empty_cache()
        r.reset()
        ref = search(snap, query, device="cuda")
        streamed = r.memory()
        torch.cuda.empty_cache()
        r.reset()
        buf = torch.empty(ends[n - 1], device="cuda", dtype=torch.uint8)
        pos = 0
        for _, raw in islice((pair for s in sources for pair in packed(s)), n):
            buf[pos : pos + len(raw)].copy_(torch.from_numpy(np.frombuffer(raw, dtype="u1").copy()))
            pos += len(raw)
        if pos != len(buf):
            raise ValueError("Truncated payload")
        resident = r.memory()
        for _ in range(3):
            hits = resident_search(buf, ends[:n], query, codec, image)
            check_hits(hits, ref, 1e-5 if image else 1e-4)
        r.log(
            items=n,
            payload=pos,
            streamed=streamed,
            resident=resident,
            peak=r.memory(),
            hits=hits,
            passes=3,
        )
        del buf
