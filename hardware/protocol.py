"""Fixed Phase 7A.1 workloads. No device-dependent tuning."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "1798286370415812874"
BLOCKS = 4
CAPS = (128, 256)
MIB = 2**20
PILOT = dict(label="int8", mode="high", initial=16, nq=10, nadd=2, q_ms=200, add_ms=500)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def schedule():
    from experiments.suite import jobs
    plan = [("pilot", 0, PILOT)]
    for stage in ("E1", "E2", "E3", "E4"):
        plan.extend((stage, 0, cfg) for cfg in jobs(stage))
    # Four independent process blocks. Each format occupies every position
    # once per mode. Each block has a fresh randomized mode order.
    cells = {(j["mode"], j["label"]): j for j in jobs("E5")}
    modes = ["query", "ingest", "ingest_low", "low", "high"]
    labels = ["fp16", "int8", "binary", "merge-4"]
    rng = random.Random(71042)
    for label in labels:
        cells["ingest_low", label] = dict(cells["ingest", label], mode="ingest_low", add_ms=1200)
    orders = {m: rng.sample(labels, len(labels)) for m in modes}
    for b in range(BLOCKS):
        for m in rng.sample(modes, len(modes)):
            order = orders[m]
            for key in order[b:] + order[:b]:
                plan.append(("E5", b+1, cells[m, key]))
    return plan


def verified_inputs():
    manifest = ROOT / "inputs.json"
    for name, expected in read(manifest).items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Input mismatch: {name}")
    return digest(manifest)


def arrivals(name, start, n, folder):
    from baseline.data import BASE, load_split
    corpus = load_split(BASE / name)[0]
    keys = list(corpus)[start:start+n]
    if len(keys) != n:
        raise ValueError("Missing arrivals")
    files = []
    for key in keys:
        path = folder / key
        path.write_bytes((ROOT / "arrivals" / name / key).read_bytes())
        if digest(path) != corpus[key]["sha256"]:
            raise ValueError("Changed arrival bytes")
        files.append((key, path))
    return files
