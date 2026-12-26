"""Record an exhaustive run and independently check a small dense score matrix."""

import platform
import time
from itertools import islice

import torch

from scripts._probe import Run

from . import image
from .catalog import SPLITS
from .data import ROOT, write_json
from .encode import stores
from .search import evaluate_rankings, search


def check_reference(pages, queries, results, n):
    """Recompute every candidate for a fixed query prefix in unpadded CPU float64."""
    examples = list(islice(queries.read(), n))
    scores = {q: dict(results[q]) for q, _ in examples}
    errors = []
    for d, matrix in pages.read():
        document = torch.from_numpy(matrix).double()
        for q, x in examples:
            expected = (torch.from_numpy(x).double() @ document.T).amax(dim=1).sum().item()
            if d in scores[q]:
                errors.append(abs(scores[q][d] - expected))
            elif expected > results[q][-1][1] + 1e-4:
                raise ValueError(f"Missing top hit for query {q}")
    if not errors or max(errors) > 1e-4:
        raise ValueError("MaxSim disagrees with FP64 reference")
    return dict(
        max_abs_error=max(errors),
        hits_checked=len(errors),
        queries=len(examples),
        candidates_checked=len(examples) * len(pages.ids),
    )


@torch.inference_mode()
def evaluate(root, pilot, device, block, tokens, run_id=None):
    _, pages, questions, qrels = stores(root, pilot, "cpu" if pilot else "cuda")
    flickr = root.name == "flickr30k"
    run = Run(device, pages.config["model"], pages.config["revision"])
    info = run.data
    for field in ("embeddings", "gpu_validated", "inference_dtype"):
        info.pop(field)
    scope = "pilot" if pilot else "B0"
    output = ROOT / "results/phase2" / root.name / f"{scope}-{device}-{run_id or time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    cpu = platform.processor()
    with open("/proc/cpuinfo") as f:
        cpu = next(
            (line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu
        )
    info.update(
        dataset=SPLITS[root.name].repo,
        dataset_revision=SPLITS[root.name].revision,
        split="test",
        scope=scope,
        cpu=cpu,
        block=block,
        document_tile=None if flickr else tokens,
        top_k=10,
        scoring_dtype="float32",
        query_batch=block if flickr else 1,
        seed=None,
        stored=pages.config,
        transfer="CPU to CUDA input blocks and CUDA to CPU block scores included"
        if device == "cuda"
        else "memory-mapped host inputs, no GPU transfers",
    )
    try:
        run.prepare()
        torch.set_float32_matmul_precision("highest")
        if flickr:
            rankings = run.measure(
                "search", lambda: image.search(pages, questions, device, block), warmup=False
            )
            reverse = run.measure(
                "image_to_text", lambda: image.search(questions, pages, device, block), warmup=False
            )
            info["stage"] = "reference"
            info["reference"] = image.check_reference(pages, questions, rankings)
            info["reverse_reference"] = image.check_reference(questions, pages, reverse)
            per_query, aggregate = image.metrics(rankings, qrels)
            per_image, info["reverse_metrics"] = image.metrics(reverse, image.reverse_labels(qrels))
            write_json(output / "reverse_rankings.json", reverse)
            write_json(output / "per_image.json", per_image)
        else:
            rankings = run.measure(
                "search", lambda: search(pages, questions, device, block, tokens), warmup=False
            )
            info["stage"] = "reference"
            info["reference"] = check_reference(pages, questions, rankings, 12 if pilot else 3)
            per_query, aggregate = evaluate_rankings(rankings, qrels)
        write_json(output / "rankings.json", rankings)
        write_json(output / "per_query.json", per_query)
        info.update(
            status="passed",
            pages=pages.summary(),
            queries=questions.summary(),
            metrics=aggregate,
            pairs=len(pages.ids) * len(questions.ids),
        )
        info.pop("stage", None)
        print(scope, device, aggregate, flush=True)
    except Exception as exc:
        info["error"] = str(exc)
        raise
    finally:
        write_json(output / "run.json", info)
        print(output)
    return output
