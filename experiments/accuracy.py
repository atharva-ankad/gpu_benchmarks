"""E1. Bound both axes, exhaustively score all candidates, keep only the top ten."""

import json
from itertools import batched

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from baseline import image
from baseline.encode import stores
from baseline.search import evaluate_rankings, top_k
from compression.build import variants
from compression.index import Index

from .common import BASE, ROOT, TAG, source


@torch.inference_mode()
def rank(items, questions, photos, device):
    ids = [q for q, _ in questions]
    best = {q: [] for q in ids}
    groups = []
    for batch in batched(questions, 512 if photos else 32):
        x = pad_sequence([torch.from_numpy(a) for _, a in batch], batch_first=True).to(
            device, dtype=torch.float32
        )
        groups.append(F.normalize(x[:, 0]) if photos else x)
    for batch in batched(items, 64 if photos else 8):
        keys, rows = zip(*batch, strict=True)
        x = pad_sequence([torch.from_numpy(a) for a in rows], batch_first=True).to(
            device, dtype=torch.float32
        )
        if photos:
            scores = torch.cat([q @ F.normalize(x[:, 0]).T for q in groups])
        else:
            mask = (
                torch.arange(x.shape[1])[None, :] < torch.tensor([len(a) for a in rows])[:, None]
            ).to(device)
            values = []
            for q in groups:
                maxima = None
                for start in range(0, x.shape[1], 256):
                    tile = slice(start, start + 256)
                    dots = q.flatten(0, 1) @ x[:, tile].transpose(1, 2)
                    dots.masked_fill_(~mask[:, None, tile], -torch.inf)
                    v = dots.amax(-1)
                    maxima = v if maxima is None else torch.maximum(maxima, v)
                # Query padding is zero. Its dot products add exactly zero to MaxSim.
                values.append(maxima.reshape(len(batch), len(q), -1).sum(-1).T)
            scores = torch.cat(values)
        for q, row in zip(ids, scores.tolist(), strict=True):
            best[q] = top_k(best[q] + list(zip(keys, row, strict=True)), 10)
    return best


def accuracy(r, tmp, *, name, kind):
    root = BASE / name
    gallery, _, _, meta = source(name, kind)
    _, pages, qs, rels = stores(root, False, "cuda")
    photos = name == "flickr30k"
    if kind == "queries":
        qs = pages
        rels = image.reverse_labels(rels)
    queries = list(qs.read())
    path = ROOT / "results/phase2" / name
    prior = json.loads((path / meta["comparison"]).read_bytes())
    ranks_file = "reverse_rankings.json" if kind == "queries" else "rankings.json"
    saved = json.loads((path / prior["runs"][0] / ranks_file).read_bytes())
    r.data.update(
        source=meta,
        methods={},
        queries=len(queries),
        candidates=len(gallery.ids),
        query_block=512 if photos else 32,
        candidate_block=64 if photos else 8,
    )
    codecs = variants("image" if photos else "document", gallery.config["dim"])
    for label in ["fp16"] + [c.name for c in codecs]:
        items = gallery
        if label != "fp16":
            db = Index(ROOT / "artifacts/phase3" / TAG / name / kind / label)
            items = db.snapshot()
            if (
                db.config["source"] != meta
                or db.codec.name != label
                or items.count != len(gallery.ids)
            ):
                raise ValueError("Unmatched candidate source")

        def checked(items=items):
            for (key, x), expected in zip(items.read(), gallery.ids, strict=True):
                if key != expected:
                    raise ValueError("Changed candidate ID")
                yield key, x

        rankings = rank(checked(), queries, photos, "cuda")
        if label == "fp16":
            diff = [q for q, hits in rankings.items() if list(dict(hits)) != list(dict(saved[q]))]
            r.data["b0_changed"] = diff
            if diff:
                raise ValueError(f"B0 ranking mismatch for {len(diff)} queries")
        per, metrics = (image.metrics if photos else evaluate_rankings)(rankings, rels)
        for q, hits in rankings.items():
            r.log(method=label, id=q, hits=hits, metrics=per[q])
        r.data["methods"][label] = metrics
        r.save()
        print(name, kind, label, metrics, flush=True)
