"""Flickr30k Karpathy test protocol. Kept separate from document embeddings."""

import math
from itertools import batched, islice

import torch
from torch.nn import functional as F

from scripts._probe import check_vectors

MODEL = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
PROCESSING = "RGB 224, pooled, caption padding and truncation to 64, tokenizer mask policy, batch 1"


class Siglip:
    def __init__(self, run):
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, SiglipModel

        folder = snapshot_download(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "spiece.model"],
        )
        self.processor = AutoProcessor.from_pretrained(folder)
        self.model = SiglipModel.from_pretrained(folder, dtype=run.dtype).to(run.device).eval()
        self.run = run

    def audit_lengths(self, queries):
        lengths = {}
        for group in batched(queries.items(), 128):
            ids, texts = zip(*group, strict=True)
            tokens = self.processor.tokenizer(list(texts), padding=False, truncation=False)[
                "input_ids"
            ]
            for q, seq in zip(ids, tokens, strict=True):
                if len(seq) > 64:
                    lengths[q] = len(seq)
        self.run.data["truncated_caption_original_lengths"] = lengths
        if lengths:
            print("Captions exceeding 64 tokens (ID, original length)", lengths, flush=True)

    def encode(self, value):
        if isinstance(value, str):
            inputs = self.processor(
                text=[value],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            ids = inputs.input_ids
            if (
                tuple(ids.shape) != (1, 64)
                or ids.min() < 0
                or ids.max() >= self.model.config.text_config.vocab_size
                or ids[0, -1].item() != self.processor.tokenizer.eos_token_id
                or "attention_mask" in inputs
            ):
                raise ValueError("Unexpected SigLIP text inputs")
            output = self.model.get_text_features(**inputs.to(self.run.device))
        else:
            inputs = self.processor(images=value, return_tensors="pt")
            if inputs.pixel_values.shape != (1, 3, 224, 224):
                raise ValueError("Unexpected SigLIP image input")
            output = self.model.get_image_features(
                **inputs.to(self.run.device, dtype=self.run.dtype)
            )
        x = output.pooler_output
        if len(x) != 1:
            raise ValueError("Expected one pooled vector")
        check_vectors(x, 768, self.run.device, pooled=True)
        return x.cpu().numpy()


def reverse_labels(qrels):
    labels = {}
    for q, rel in qrels.items():
        if len(rel) != 1 or set(rel.values()) != {1}:
            raise ValueError("Each Flickr30k caption must have one source image")
        image = next(iter(rel))
        labels.setdefault(image, {})[q] = 1
    if not labels or any(len(row) != 5 for row in labels.values()):
        raise ValueError("Expected five captions per image")
    return labels


def metrics(rankings, qrels):
    """Standard image retrieval R@K is the fraction with at least one hit."""
    if not qrels or rankings.keys() != qrels.keys():
        raise ValueError("Query coverage mismatch")
    per_query = {}
    for q, hits in rankings.items():
        order = [d for d, _ in hits]
        if not order or len(order) != len(set(order)):
            raise ValueError("Empty or duplicate results")
        rank = next((i for i, d in enumerate(order[:10], 1) if qrels[q].get(d, 0) > 0), None)
        scores = {f"recall@{k}": float(rank is not None and rank <= k) for k in (1, 5, 10)}
        scores["mrr@10"] = 1 / rank if rank else 0.0
        per_query[q] = scores
    return per_query, {
        key: math.fsum(m[key] for m in per_query.values()) / len(per_query)
        for key in next(iter(per_query.values()))
    }


def pooled(matrix):
    if len(matrix) != 1:
        raise ValueError("Expected a single pooled vector")
    return torch.from_numpy(matrix[0])


@torch.inference_mode()
def search(candidates, queries, device, block):
    """Bound the similarity matrix to one query block by 1,000 or 5,000 candidates."""
    if not 1 <= block <= 256:
        raise ValueError("Use 1 to 256 queries per block")
    # Sort by numeric ID before stable score sorting, including duplicate captions.
    items = sorted(candidates.read(), key=lambda x: int(x[0]))
    ids = [d for d, _ in items]
    gallery = F.normalize(
        torch.stack([pooled(x) for _, x in items]).to(device, dtype=torch.float32)
    )
    rankings = {}
    for group in batched(queries.read(), block):
        x = F.normalize(torch.stack([pooled(x) for _, x in group]).to(device, dtype=torch.float32))
        scores = x @ gallery.T
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite cosine similarity")
        indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :10]
        values = scores.gather(1, indices).tolist()
        for (q, _), idx, row in zip(group, indices.tolist(), values, strict=True):
            rankings[q] = [(ids[i], v) for i, v in zip(idx, row, strict=True)]
    return rankings


def check_reference(candidates, queries, rankings):
    """Independent CPU FP64 cosine over every candidate for three queries."""
    gallery = list(candidates.read())
    vectors = torch.stack([pooled(x) for _, x in gallery]).double()
    errors = []
    for q, x in islice(queries.read(), 3):
        y = pooled(x).double()
        expected = (vectors @ y) / (vectors.norm(dim=1) * y.norm())
        retained = dict(rankings[q])
        for (d, _), score in zip(gallery, expected.tolist(), strict=True):
            if d in retained:
                errors.append(abs(score - retained[d]))
            elif score > rankings[q][-1][1] + 1e-5:
                raise ValueError("Missing cosine hit")
    if not errors or max(errors) > 1e-5:
        raise ValueError("Cosine similarity disagrees with reference")
    return dict(
        max_abs_error=max(errors),
        hits_checked=len(errors),
        candidates_checked=len(gallery) * min(3, len(queries.ids)),
    )
