"""Exhaustive B0 scoring. All dot products and reductions use FP32."""

import math
from itertools import batched

import torch
from torch.nn.utils.rnn import pad_sequence


def maxsim_block(query, docs, mask, tokens):
    """query contains valid rows only. Mask every document tile before max."""
    if (
        tokens < 1
        or query.ndim != 2
        or not len(query)
        or docs.ndim != 3
        or (mask.shape != docs.shape[:2] or mask.dtype != torch.bool or not docs.shape[1])
    ):
        raise ValueError("Bad block or mask")
    best = query.new_full((len(docs), len(query)), -torch.inf, dtype=torch.float32)
    for start in range(0, docs.shape[1], tokens):
        tile = slice(start, start + tokens)
        sim = query.float() @ docs[:, tile].float().transpose(1, 2)
        sim.masked_fill_(~mask[:, None, tile], -torch.inf)
        best = torch.maximum(best, sim.amax(dim=2))
    return best.sum(dim=1)


def top_k(pairs, k):
    if k < 1 or not pairs or any(not math.isfinite(v) for _, v in pairs):
        raise ValueError("Nonfinite or missing scores")
    # ViDoRe corpus IDs are numeric. Use a deterministic secondary key for ties.
    return sorted(pairs, key=lambda pair: (-pair[1], int(pair[0])))[:k]


@torch.inference_mode()
def search(pages, questions, device, block=8, tokens=256, k=10):
    """One query and a bounded page block at a time. Retain only k scores per query."""
    if not 1 <= block <= 64 or not 1 <= tokens <= 2048 or k < 1:
        raise ValueError("Use blocks of 1–64 pages, tiles of 1–2048 rows and positive k")
    # All 500 short queries fit in a few MiB on this split. Pages remain on disk.
    queries = {
        q: torch.from_numpy(x).to(device=device, dtype=torch.float32) for q, x in questions.read()
    }
    best = {q: [] for q in queries}
    for group in batched(pages.read(), block):
        ids, matrices = zip(*group, strict=True)
        padded = pad_sequence([torch.from_numpy(x) for x in matrices], batch_first=True)
        lengths = torch.tensor([len(x) for x in matrices])
        mask = (torch.arange(padded.shape[1])[None, :] < lengths[:, None]).to(device)
        padded = padded.to(device=device, dtype=torch.float32)
        # One host transfer for this block's scalar scores.
        scores = torch.stack([maxsim_block(q, padded, mask, tokens) for q in queries.values()])
        for q, values in zip(queries, scores.cpu().tolist(), strict=True):
            best[q] = top_k(best[q] + list(zip(ids, values, strict=True)), k)
    if any(len(v) != min(k, len(pages.ids)) for v in best.values()):
        raise ValueError("Incomplete ranking")
    return best


def metrics(order, rel):
    """Binary relevance for recall/MRR. Use linear gains as in trec_eval ndcg_cut."""
    if not order or len(set(order)) != len(order):
        raise ValueError("Empty ranking or duplicate document")
    positives = {d for d, v in rel.items() if v > 0}
    if not positives or any(v < 0 for v in rel.values()):
        raise ValueError("Invalid relevance labels")

    def dcg(gains):
        return sum(v / math.log2(i + 2) for i, v in enumerate(gains[:5]))

    return {
        "ndcg@5": dcg([rel.get(d, 0) for d in order]) / dcg(sorted(rel.values(), reverse=True)),
        "recall@1": len(positives.intersection(order[:1])) / len(positives),
        "recall@5": len(positives.intersection(order[:5])) / len(positives),
        "mrr@10": next((1 / i for i, d in enumerate(order[:10], 1) if d in positives), 0.0),
    }


def evaluate_rankings(rankings, qrels):
    if not qrels or rankings.keys() != qrels.keys():
        raise ValueError("Query coverage mismatch")
    per_query = {q: metrics([d for d, _ in ranking], qrels[q]) for q, ranking in rankings.items()}
    means = {
        m: math.fsum(row[m] for row in per_query.values()) / len(per_query)
        for m in next(iter(per_query.values()))
    }
    return per_query, means
