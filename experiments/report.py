"""Generate CSV evidence from explicitly selected, complete runs. No GPU required."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/phase4"
SUMMARY = ROOT / "phase4_results"


def read(path):
    return json.loads(path.read_bytes())


def save(path, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def trials(root):
    plan = read(root / "manifest.json")
    if not plan["jobs"] or plan["exit_codes"] != [0] * len(plan["jobs"]):
        raise ValueError(f"Failed or incomplete suite {root}")
    for i, cfg in enumerate(plan["jobs"]):
        folder = root / f"{i:03}"
        d = read(folder / "run.json")
        if d["status"] != "passed" or d["config"] != dict(job=plan["stage"], **cfg):
            raise ValueError(f"Invalid trial {folder}")
        with (folder / "raw.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        yield dict(run=root.name, job=i), cfg, d, rows


def accuracy(info, cfg, d, rows):
    data = {m: {} for m in d["methods"]}
    for row in rows:
        data[row["method"]][row["id"]] = row["metrics"]
    keys = list(data["fp16"])
    task = cfg["name"] + ("/" + cfg["kind"] if cfg["name"] == "flickr30k" else "")
    if d["b0_changed"] or len(keys) != d["queries"] or len(rows) != len(keys) * len(data):
        raise ValueError("Incomplete accuracy records")
    for method, items in data.items():
        if items.keys() != data["fp16"].keys():
            raise ValueError("Unpaired queries")
        for metric, score in d["methods"][method].items():
            reference = d["methods"]["fp16"][metric]
            loss = reference - score
            deltas = np.array([data["fp16"][q][metric] - items[q][metric] for q in keys])
            if not np.isclose(deltas.mean(), loss, atol=1e-12, rtol=0):
                raise ValueError("Metric mismatch")
            # Common resampling indices for paired losses across methods and metrics.
            rng = np.random.default_rng(42)
            boot = np.concatenate(
                [deltas[rng.integers(len(keys), size=(50, len(keys)))].mean(1) for _ in range(20)]
            )
            lo, hi = np.percentile(boot, [2.5, 97.5])
            yield dict(
                **info,
                task=task,
                method=method,
                queries=len(keys),
                metric=metric,
                baseline=reference,
                value=score,
                loss=loss,
                loss_pp=100 * loss,
                relative_loss_pct=100 * loss / reference,
                loss_ci_low=lo,
                loss_ci_high=hi,
            )


def memory(m):
    return {
        k: m.get(k) if k.startswith("nvml_") else m[k]
        for k in (
            "process_peak_rss_bytes",
            "rss_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "nvml_process_bytes",
            "nvml_device_used_bytes",
        )
    }


def capacity(info, cfg, d, rows):
    ends = d["payload_ends"]
    if d["sizes"] != [row["items"] for row in rows] or rows[-1]["items"] != len(ends):
        raise ValueError("Missing corpus size")
    for cap, count in d["capacity"].items():
        if count != sum(x <= int(cap) for x in ends) or count not in d["sizes"]:
            raise ValueError("Budget boundary untested")
    for row in rows:
        n = row["items"]
        if row["passes"] != 3 or row["payload"] != ends[n - 1]:
            raise ValueError("Missing stability check")
        cap = next((k for k, v in d["capacity"].items() if v == n), "")
        yield dict(
            **info,
            track=cfg["track"],
            method=cfg["label"],
            items=n,
            payload_bytes=ends[n - 1],
            full_store_bytes=sum(s["disk_bytes"] for s in d["sources"]),
            full_allocated_file_bytes=sum(s["allocated_bytes"] for s in d["sources"]),
            budget_bytes=cap,
            corpus_exhausted=n == len(ends),
            resident_allocated_bytes=row["resident"]["allocated_bytes"],
            **memory(row["peak"]),
            **{"stream_" + k: v for k, v in memory(row["streamed"]).items()},
        )


def percentiles(rows, keys):
    return {
        f"{key}_p{p}": float(np.percentile([r[key] for r in rows], p)) if rows else ""
        for key in keys
        for p in (50, 95, 99)
    }


def latency(info, cfg, d, rows):
    if [row["id"] for row in rows] != d["query_ids"] * cfg["repeats"]:
        raise ValueError("Query order changed")
    medians = [
        np.median([r["latency"] for r in rows if r["repeat"] == i]) for i in range(cfg["repeats"])
    ]
    yield dict(
        **info,
        task=cfg["name"],
        method=cfg["label"],
        items=cfg["initial"],
        requests=len(rows),
        rank_disagreements=sum(not r["same_ids"] for r in rows),
        **percentiles(
            rows, ["latency", "encode", "score", "cpu_score", "gpu_decode", "cpu_decode"]
        ),
        repeat_p50_min=min(medians),
        repeat_p50_max=max(medians),
        **memory(d["measured"]),
    )


def backlog(rows):
    # Older queued requests at each arrival, excluding the one already in service.
    return max(
        (sum(x["begin"] > r["scheduled"] for x in rows[:i]) for i, r in enumerate(rows)), default=0
    )


def live(info, cfg, d, rows):
    queries = [row for row in rows if row["action"] == "query"]
    adds = [row for row in rows if row["action"] == "insert"]
    if [q["id"] for q in queries] != d["query_ids"] or [a["id"] for a in adds] != d["incoming_ids"]:
        raise ValueError("Offered load differs")
    if (len(adds), len(queries)) != (cfg["nadd"], cfg["nq"]) or len(rows) != len(adds) + len(
        queries
    ):
        raise ValueError("Dropped request")
    for jobs, period in [(adds, cfg["add_ms"]), (queries, cfg["q_ms"])]:
        for i, row in enumerate(jobs):
            if (
                row["scheduled"] != i * period
                or abs(row["queue"] + row["service"] - row["latency"]) > 1e-4
            ):
                raise ValueError("Invalid clock")
    for row in queries:
        committed = row["version"] - d["base_version"]
        if (
            not sum(a["end"] <= row["begin"] for a in adds)
            <= committed
            <= sum(a["begin"] <= row["end"] for a in adds)
        ):
            raise ValueError("Snapshot inconsistency")
    if d["final_version"] != d["base_version"] + len(adds) or d["final_count"] != cfg[
        "initial"
    ] + len(adds):
        raise ValueError("Commit coverage")
    # Actual intersection of query scoring and insert encoding intervals, on host clocks.
    overlap = sum(
        max(
            0,
            min(q["end"], a["end"] - a["commit"] - a["compress"])
            - max(q["end"] - q["score"], a["end"] - a["commit"] - a["compress"] - a["encode"]),
        )
        for a in adds
        for q in queries
    )
    yield dict(
        **info,
        task=cfg.get("name", "arxivqa"),
        method=cfg["label"],
        mode=cfg["mode"],
        initial=cfg["initial"],
        final=d["final_count"],
        queries=len(queries),
        inserts=len(adds),
        duration=d["duration"],
        queries_done_in_offer=sum(q["end"] <= cfg["nq"] * cfg["q_ms"] for q in queries)
        if queries
        else "",
        drain_ms=max(0, d["duration"] - cfg["nq"] * cfg["q_ms"]) if queries else "",
        last_insert_ms=adds[-1]["end"] if adds else "",
        last_query_ms=queries[-1]["end"] if queries else "",
        qps=d["qps"],
        ips=d["ips"],
        growth_bytes=d["final_bytes"] - d["initial_bytes"],
        overlap_queries=d["overlapping_queries"],
        score_encode_overlap_ms=overlap,
        peak_query_queue=backlog(queries),
        peak_insert_queue=backlog(adds),
        **{
            "query_" + k: v
            for k, v in percentiles(
                queries, ["latency", "queue", "encoder_wait", "service", "score", "encode"]
            ).items()
        },
        **{
            "insert_" + k: v
            for k, v in percentiles(
                adds,
                [
                    "latency",
                    "queue",
                    "encoder_wait",
                    "service",
                    "decode",
                    "encode",
                    "compress",
                    "commit",
                ],
            ).items()
        },
        **memory(d["measured"]),
    )


def export(stage, root, path):
    fn = {"E1": accuracy, "E2": capacity, "E3": latency, "E4": live, "E5": live}[stage]
    records = [r for args in trials(root) for r in fn(*args)]
    save(path, records)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=SUMMARY / "runs.json")
    parser.add_argument("--out", type=Path, default=SUMMARY)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for stage, run in read(args.manifest)["suites"].items():
        export(stage, RAW / run, args.out / f"{stage}.csv")


if __name__ == "__main__":
    main()
