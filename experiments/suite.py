"""Run configurations in fresh processes. Never reuse a previous run directory."""

import json
import subprocess
import sys
import time

from .common import OUT, write_json


def jobs(stage):
    if stage == "E1":
        for name in ["arxivqa", "infovqa", "docvqa", "flickr30k"]:
            yield dict(name=name, kind="pages")
        yield dict(name="flickr30k", kind="queries")
    elif stage == "E2":
        from compression.build import variants

        for track, d in [("document", 128), ("image", 768)]:
            for label in ["fp16"] + [c.name for c in variants(track, d)]:
                yield dict(label=label, track=track)
    elif stage in ("E3", "E4"):
        for name in ("arxivqa", "flickr30k"):
            labels = ["fp16", "int8", "binary"]
            if name == "arxivqa":
                labels += ["random-4", "diverse-4", "pool-4", "merge-4"]
            for label in labels:
                if stage == "E3":
                    yield dict(
                        name=name,
                        label=label,
                        initial=128 if name == "arxivqa" else 1000,
                        repeats=4,
                        nq=32,
                    )
                else:
                    yield dict(
                        name=name,
                        label=label,
                        mode="batch",
                        initial=128,
                        nq=0,
                        nadd=8 if name == "arxivqa" else 32,
                        q_ms=0,
                        add_ms=0,
                    )
    elif stage == "E5":
        for mode in ("query", "ingest", "low", "high"):
            for label in ("fp16", "int8", "binary", "merge-4"):
                yield dict(
                    label=label,
                    mode=mode,
                    initial=128,
                    nq=0 if mode == "ingest" else 30,
                    nadd=0 if mode == "query" else 5,
                    q_ms=200,
                    add_ms=1200 if mode == "low" else 350,
                )
    else:
        raise ValueError(stage)


def suite(stage):
    pilots = [json.loads(p.read_bytes()) for p in OUT.glob("pilot-*/run.json")]
    if not any(p["status"] == "passed" and p["overlapping_queries"] for p in pilots):
        raise ValueError("A successful overlapping pilot is required")
    folder = OUT / f"{stage}-{time.time_ns()}"
    folder.mkdir()
    plan = dict(stage=stage, jobs=list(jobs(stage)), exit_codes=[])
    print(folder, flush=True)
    write_json(folder / "manifest.json", plan)
    for i, cfg in enumerate(plan["jobs"]):
        with (folder / f"{i:03}.log").open("x") as out:
            code = subprocess.call(
                [sys.executable, "-B", "-m", "experiments", "worker", str(folder), str(i)],
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        print(i, cfg, code, flush=True)
        plan["exit_codes"].append(code)
        write_json(folder / "manifest.json", plan)
        if code:
            print((folder / f"{i:03}.log").read_text()[-900:], flush=True)
    if any(plan["exit_codes"]):
        raise SystemExit(1)
