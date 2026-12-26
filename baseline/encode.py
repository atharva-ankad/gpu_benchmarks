"""Use the Phase 1 encoder protocol with cached weights and no download fallback."""

import itertools
import time
from functools import partial
from importlib.metadata import version

import torch

from scripts._probe import Run, check_vectors

from . import image
from .catalog import SPLITS
from .data import digest, images, load_split, write_json
from .store import Shards

MODEL = "ModernVBERT/colmodernvbert-merged"
REVISION = "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0"


def stores(root, pilot, device):
    corpus, queries, rels = load_split(root, pilot)
    scope = "pilot" if pilot else "full"
    if device == "cpu" and not pilot:
        raise ValueError("Full B0 requires the pinned CUDA FP16 encoder")
    path = root / f"{scope}-{device}"
    flickr = root.name == "flickr30k"
    config = dict(
        model=image.MODEL if flickr else MODEL,
        revision=image.REVISION if flickr else REVISION,
        dataset_sha256=digest(root / "dataset.json"),
        scope=scope,
        device=device,
        dtype="float16" if device == "cuda" else "float32",
        dim=768 if flickr else 128,
        preprocessing=image.PROCESSING
        if flickr
        else "RGB, checkpoint defaults, final attention_mask, batch 1",
        packages={
            k: version(k).split("+")[0]
            for k in ("torch", "torchvision", "transformers", "sentence-transformers", "pillow")
        },
    )
    return (
        path,
        Shards(path / "pages", corpus, config),
        Shards(path / "queries", queries, config),
        rels,
    )


def load_model(run):
    from huggingface_hub import snapshot_download
    from sentence_transformers import MultiVectorEncoder

    folder = snapshot_download(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        allow_patterns=["*.json", "*.jinja", "*.safetensors"],
    )
    return (
        MultiVectorEncoder(folder, device=run.device, model_kwargs={"dtype": run.dtype})
        .to(dtype=run.dtype)
        .eval()
    )


def valid_tokens(features):
    raw, mask = features["token_embeddings"], features["attention_mask"]
    if raw.ndim != 2 or mask.shape != raw.shape[:1] or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Invalid scoring mask")
    return raw[mask.bool()]


@torch.inference_mode()
def encode(root, pilot, device):
    path, pages, questions, _ = stores(root, pilot, device)
    path.mkdir(exist_ok=True)
    corpus, queries, _ = load_split(root, pilot)
    flickr = root.name == "flickr30k"
    run = Run(device, pages.config["model"], pages.config["revision"])
    info = run.data
    info.update(
        scope=pages.config["scope"],
        dataset=SPLITS[root.name].repo,
        dataset_revision=SPLITS[root.name].revision,
        split="test",
        dataset_sha256=pages.config["dataset_sha256"],
        initial_counts=[pages.count, questions.count],
        batch_size=1,
    )
    report = path / f"encode-{time.time_ns()}.json"
    try:
        run.prepare()
        if pages.count < len(corpus) or questions.count < len(queries):
            loader = image.Siglip if flickr else load_model
            model = run.measure("load", lambda: loader(run), warmup=False)
            if flickr:
                model.audit_lengths(queries)
            for kind, store, stream, fn in (
                (
                    "pages",
                    pages,
                    images(root, corpus, pages.count),
                    model.encode if flickr else model.encode_document,
                ),
                (
                    "queries",
                    questions,
                    itertools.islice(queries.items(), questions.count, None),
                    model.encode if flickr else model.encode_query,
                ),
            ):
                if store.count == len(store.ids):
                    continue

                def forward(value, fn=fn):
                    if flickr:
                        return fn(value)
                    (result,) = fn([value], output_value=None, show_progress_bar=False)
                    vectors = valid_tokens(result)
                    check_vectors(vectors, 128, device)
                    return vectors.cpu().numpy()

                run.measure(
                    kind,
                    partial(
                        store.build, stream, forward, batch=64 if flickr else (4 if pilot else 8)
                    ),
                    warmup=False,
                )
        info.update(status="passed", pages=pages.summary(), queries=questions.summary())
        info.pop("stage", None)
    except Exception as exc:
        info["error"] = str(exc)
        raise
    finally:
        # This is an encoding record, not a new Phase 1 feasibility decision.
        for field in ("embeddings", "gpu_validated"):
            info.pop(field, None)
        write_json(report, info)
    return path
