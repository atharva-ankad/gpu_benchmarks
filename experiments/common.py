"""Shared recording and provenance. Never open a measured index for writing."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
import json
import time
from itertools import batched
from pathlib import Path

import torch

from baseline.data import BASE as BASE
from baseline.data import ROOT as ROOT
from baseline.data import write_json
from compression.build import candidates
from compression.codec import Codec
from compression.index import LIMIT, Index
from scripts._probe import Run

TAG = str(int(os.environ.get("PHASE3_RUN", "1798286370415812874")))
OUT = ROOT / "results/phase4"


def now():
    return time.perf_counter_ns() / 1e6


def method(label, dim=128):
    name, _, ratio = label.partition("-")
    return Codec(name, dim, int(ratio or 1))


def source(name, kind="pages"):
    return candidates(name, kind)


def make(path, store, metadata, label, items):
    track = "image" if metadata["dataset"] == "flickr30k" else "document"
    db = Index.create(path, method(label, store.config["dim"]), track, metadata)
    for group in batched(items, LIMIT[track]):
        db.append(group)
    return db


class Record:
    def __init__(self, folder, settings):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.events = (self.folder / "raw.jsonl").open("x", buffering=1)
        self.run = Run("cuda", "phase4", TAG)
        self.data = self.run.data
        for k in (
            "model_id",
            "revision",
            "inference_dtype",
            "gpu_validated",
            "embeddings",
            "operations",
            "timing",
        ):
            self.data.pop(k, None)
        self.data.update(
            config=settings,
            phase3_run=TAG,
            seed=42,
            scoring="FP32",
            units="ms and bytes",
            status="running",
        )
        self.save()

    def start(self):
        self.run.prepare()
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(42)
        self.data["before"] = self.memory()
        self.save()

    def memory(self):
        torch.cuda.synchronize()
        m = self.run.memory()
        if self.run.handle:
            import pynvml as nv

            for key, fn in [
                ("power_mw", nv.nvmlDeviceGetPowerUsage),
                ("sm_mhz", lambda h: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                (
                    "temperature_c",
                    lambda h: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                ),
            ]:
                try:
                    m[key] = fn(self.run.handle)
                except nv.NVMLError:
                    m[key] = None
        return m

    def reset(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def log(self, **row):
        self.events.write(json.dumps(row, allow_nan=False) + "\n")

    def save(self):
        write_json(self.folder / "run.json", self.data)
