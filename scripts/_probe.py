"""Shared instrumentation for single-process Linux feasibility runs."""
import argparse
import json
import logging
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))


def check_vectors(x, dim, device, *, pooled=False):
    if x.ndim != 2 or x.shape[1] != dim or x.shape[0] < (1 if pooled else 2):
        raise ValueError(f"Unexpected embedding shape {tuple(x.shape)} for dimension {dim}")
    if not x.is_floating_point() or x.device.type != device:
        raise ValueError(f"Unexpected embedding dtype or placement: {x.dtype}, {x.device}")
    norms = x.float().norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Nonfinite or zero valid vector")
    return dict(shape=list(x.shape), dimension=dim, valid_vectors=len(x),
                dtype=str(x.dtype), bytes=x.numel() * x.element_size(),
                finite=True, norm_range=[norms.min().item(), norms.max().item()])


def host_memory():
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    return {key: int(fields[name].split()[0]) * 1024
            for key, name in [("rss_bytes", "VmRSS"), ("process_peak_rss_bytes", "VmHWM")]}


class Run:
    def __init__(self, device, model_id, revision):
        self.device = device
        self.cuda = device == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.handle = None
        self.data = dict(
            timestamp=datetime.now(timezone.utc).isoformat(), device=device,
            model_id=model_id, revision=revision, inference_dtype=str(self.dtype),
            python=platform.python_version(), os=platform.platform(), cuda_build=torch.version.cuda,
            torch_threads=torch.get_num_threads(),
            packages={p.name: p.version for p in metadata.distributions()},
            host_ram_bytes=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
            status="failed", gpu_validated=False, warnings=[], operations={}, embeddings={},
            timing="wall ms, CUDA synchronized when on GPU",
            memory="RSS and NVML snapshots after each operation, RSS peak since process start, "
                   "CUDA allocator peaks per operation including resident tensors")

    def prepare(self):
        if not self.cuda:
            self.data["warnings"].append("CPU only. No CUDA or VRAM measurements.")
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check nvidia-smi and the PyTorch CUDA build.")
        props = torch.cuda.get_device_properties(0)
        self.data.update(gpu=props.name, vram_bytes=props.total_memory)
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.data["driver"] = nv.nvmlSystemGetDriverVersion()
            uuid = str(props.uuid)
            self.handle = nv.nvmlDeviceGetHandleByUUID(
                uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        except Exception as exc:
            self.data["warnings"].append(f"NVML unavailable: {exc}")

    def memory(self):
        values = host_memory()
        if self.cuda:
            values.update(allocated_bytes=torch.cuda.memory_allocated(),
                          reserved_bytes=torch.cuda.memory_reserved(),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if self.handle is not None:
            import pynvml as nv
            try:
                values["nvml_device_used_bytes"] = nv.nvmlDeviceGetMemoryInfo(self.handle).used
                processes = nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                used = next((p.usedGpuMemory for p in processes if p.pid == os.getpid()), None)
                if used is None:
                    raise RuntimeError("process usage unavailable")
                values["nvml_process_bytes"] = used
            except Exception as exc:
                self.data["warnings"].append(f"NVML snapshot incomplete: {exc}")
        return values

    def measure(self, name, fn, *, warmup=True):
        try:
            if warmup:
                self.data["stage"] = f"{name} warmup"
                if self.cuda:
                    torch.cuda.reset_peak_memory_stats()
                fn()
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            self.data["stage"] = name
            start = time.perf_counter_ns()
            result = fn()
            if self.cuda:
                torch.cuda.synchronize()
        except Exception:
            self.data["operations"][name] = dict(failed=True, memory=self.memory())
            raise
        ms = (time.perf_counter_ns() - start) / 1e6
        self.data["operations"][name] = dict(ms=ms, warmups=int(warmup), memory=self.memory())
        print(f"{name}: {ms:.3f} ms")
        return result

    def ranking(self, scores, reference, labels, atol=1e-5):
        if any(x.shape != (2,) or not torch.isfinite(x).all() for x in (scores, reference)):
            raise ValueError("Expected two finite scores")
        self.data["sanity"] = dict(labels=labels, expected_first=labels[0],
                                   scores=scores.tolist(), reference=reference.tolist(),
                                   ranking=[labels[i] for i in scores.argsort(descending=True).tolist()])
        torch.testing.assert_close(scores, reference, rtol=1e-4, atol=atol)
        if not scores[0] > scores[1]:
            raise ValueError("Matching example did not outrank the distractor")
        self.data["sanity"]["passed"] = True
        print(f"{labels}: {scores.tolist()}")


def main(probe, model_id, revision):
    parser = argparse.ArgumentParser(description=probe.__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or ROOT / "results" / f"{Path(sys.argv[0]).stem}-{args.device}.json"
    run = Run(args.device, model_id, revision)
    data = run.data

    class LogWarnings(logging.Handler):
        def emit(self, record):
            data["warnings"].append(record.getMessage())

    for name in ("transformers", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(name).addHandler(LogWarnings(logging.WARNING))
    with warnings.catch_warnings(record=True) as caught:
        try:
            run.prepare()
            with torch.inference_mode():
                probe(run)
            data.pop("stage", None)
            data["status"] = "passed"
            data["gpu_validated"] = run.cuda and data["sanity"]["passed"] and all(
                "nvml_process_bytes" in op["memory"] for op in data["operations"].values())
        except Exception as exc:
            data["error"] = f"{type(exc).__name__}: {exc}"
            print(data["error"], file=sys.stderr)
    data["warnings"].extend(str(w.message) for w in caught)
    data["warnings"] = list(dict.fromkeys(data["warnings"]))
    if run.cuda and data["status"] == "passed" and not data["gpu_validated"]:
        data["status"] = "incomplete"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(f"{model_id} on {args.device}: {data['status']} ({path})")
    raise SystemExit(0 if data["status"] == "passed" else 1)
