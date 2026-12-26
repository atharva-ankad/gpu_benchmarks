"""Replay sample searches on a published run without rebuilding the indexes."""

import json
import time

import torch

from baseline.data import ROOT, write_json

from .build import candidates, check_hits, totals, variants
from .index import Index
from .retrieve import search


def recheck(tag, device):
    folder = ROOT / "results/phase3"
    build = json.loads((folder / f"storage-{tag}.json").read_bytes())
    if build["status"] != "passed" or build["run"] != str(tag):
        raise ValueError("Expected a complete build")
    output = folder / f"recheck-{tag}-{time.time_ns()}.json"
    report = dict(
        status="failed", run=str(tag), device=device, reference_device=build["device"], stores={}
    )
    try:
        if device == "cuda":
            report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        for label, source in build["stores"].items():
            name, kind = label.split("/")
            store, sample, _, metadata = candidates(name, kind)
            if source["source"] != metadata:
                raise ValueError("Changed source")
            track = "image" if name == "flickr30k" else "document"
            checks = report["stores"][label] = {}
            for codec in variants(track, store.config["dim"]):
                stored = source["variants"][codec.name]
                index = Index(ROOT / "artifacts/phase3" / str(tag) / label / codec.name)
                snapshot = index.snapshot()
                if (
                    index.config["source"] != metadata
                    or snapshot.codec != codec
                    or snapshot.track != track
                    or snapshot.version != stored["version"]
                    or snapshot.count != stored["items"]
                    or totals(index.root)["disk_bytes"] != stored["disk_bytes"]
                ):
                    raise ValueError("Index differs from declared build")
                checks[codec.name] = {}
                for q, x in sample.items():
                    actual = search(snapshot, x, device=device)
                    expected = stored["checks"][q]["hits"]
                    checks[codec.name][q] = actual
                    check_hits(actual, expected, 1e-5 if track == "image" else 1e-4)
            print(label, len(checks), "indexes verified", flush=True)
        if len(report["stores"]) != 5:
            raise ValueError("Incomplete set of inputs")
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_json(output, report)
        print(output)
