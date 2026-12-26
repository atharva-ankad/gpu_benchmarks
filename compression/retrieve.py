"""Exact scan of one committed version. Only candidate vectors are approximated."""

from itertools import batched

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from baseline.search import maxsim_block, top_k
from baseline.store import validate


@torch.inference_mode()
def search(snapshot, query, *, device="cpu", k=10):
    if k < 1 or query.dtype not in (np.float16, np.float32):
        raise ValueError("Invalid k or query dtype")
    validate(query, snapshot.codec.dim, query.dtype)
    image = snapshot.track == "image"
    if image and len(query) != 1:
        raise ValueError("Expected one pooled query row")
    q = torch.from_numpy(query).to(device, dtype=torch.float32)
    if image:
        q = F.normalize(q)
    best = []
    for group in batched(snapshot.read(), 64 if image else 8):
        ids, arrays = zip(*group, strict=True)
        if image:
            gallery = torch.from_numpy(np.concatenate(arrays)).to(device, dtype=torch.float32)
            scores = (q @ F.normalize(gallery).T)[0]
        else:
            docs = pad_sequence([torch.from_numpy(x) for x in arrays], batch_first=True).to(device)
            mask = (
                torch.arange(docs.shape[1])[None, :]
                < torch.tensor([len(x) for x in arrays])[:, None]
            )
            scores = maxsim_block(q, docs, mask.to(device), 256)
        best = top_k(best + list(zip(ids, scores.tolist(), strict=True)), k)
    return best
