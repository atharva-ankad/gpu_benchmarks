"""Read-only Phase 4 analysis and independently scored Phase 5 transfer checks."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/phase4"
P4 = ROOT / "phase4_results"
OUT = ROOT / "phase5_results"
DOCS = ["arxivqa", "infovqa", "docvqa"]
METHODS = ["fp16", "int8", "binary"] + [
    f"{name}-{k}" for k in [2, 4, 8] for name in ["random", "diverse", "pool", "merge"]
]
CAPS = [0.07, 0.13, 0.26, 0.51, 0.55, 1.0]
MIB = 2**20


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def events(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def records(stage):
    s = read(P4 / "runs.json")["suites"][stage]
    folder = RAW / s
    m = read(folder / "manifest.json")
    if m["exit_codes"] != [0] * len(m["jobs"]):
        raise ValueError("Incomplete trial")
    for i, c in enumerate(m["jobs"]):
        yield c, events(folder / f"{i:03}" / "raw.jsonl")


def frontier(scores, costs):
    """Minimize cost, maximize score. Equal points coexist."""
    if (
        scores.keys() != costs.keys()
        or not scores
        or not np.isfinite([*costs.values(), *scores.values()]).all()
    ):
        raise ValueError("Unpaired or invalid frontier")
    return {
        m
        for m in scores
        if not any(
            costs[k] <= costs[m]
            and scores[k] >= scores[m]
            and (costs[k] < costs[m] or scores[k] > scores[m])
            for k in scores
        )
    }


def choose(training, costs, limit):
    feasible = [k for k in training if costs[k] <= limit]
    if not feasible:
        return None
    return min(feasible, key=lambda k: (-training[k], costs[k], k))


def policy(training, costs):
    """All decisions depend only on training scores and actual target file sizes."""
    for share in CAPS:
        limit = int(costs["fp16"] * share)
        yield (
            share,
            limit,
            choose(training, costs, limit),
            choose({"fp16": 3, "int8": 2, "binary": 1}, costs, limit),
        )


def bootstrap(samples):
    # Resample independently within task. Equal task weights in every replicate.
    rng = np.random.default_rng(42)
    estimates = []
    for arr in samples:
        estimates.append(
            np.concatenate(
                [arr[rng.integers(len(arr), size=(50, len(arr)))].mean(1) for _ in range(40)]
            )
        )
    return np.percentile(np.mean(estimates, axis=0), [2.5, 97.5])


def quality(val):
    per = defaultdict(lambda: defaultdict(dict))
    for cfg, rows in records("E1"):
        if cfg["name"] in DOCS:
            for r in rows:
                per[cfg["name"]][r["method"]][r["id"]] = r["metrics"]["ndcg@5"]
    if val:
        for m in METHODS:
            for r in events(val / f"{m}.jsonl"):
                per["economics"][m][r["id"]] = r["metrics"]["ndcg@5"]
    scores = {}
    for task, methods in per.items():
        scores[task] = {}
        for method in METHODS:
            if methods[method].keys() != methods["fp16"].keys():
                raise ValueError("Query alignment")
            scores[task][method] = np.mean(list(methods[method].values()))
    scores["macro"] = {m: np.mean([scores[d][m] for d in DOCS]) for m in METHODS}
    return scores, per


def comparisons(per):
    pairs = (
        [(m, "fp16") for m in METHODS[1:]]
        + [(f"merge-{k}", f"{n}-{k}") for k in (2, 4, 8) for n in ("diverse", "random", "pool")]
        + [
            ("merge-4", "binary"),
            ("int8", "merge-2"),
            ("binary", "merge-8"),
            ("pool-2", "diverse-2"),
            ("merge-2", "binary"),
            ("int8", "binary"),
        ]
    )
    for task in [*per, "macro"]:
        for a, b in pairs:
            vectors = []
            for d in DOCS if task == "macro" else [task]:
                vectors.append(np.array([v - per[d][b][q] for q, v in per[d][a].items()]))
            lo, hi = bootstrap(vectors)
            flat = np.concatenate(vectors)
            yield dict(
                task=task,
                a=a,
                b=b,
                delta=np.mean([x.mean() for x in vectors]),
                ci_lo=lo,
                ci_hi=hi,
                wins=int((flat > 1e-12).sum()),
                ties=int((abs(flat) <= 1e-12).sum()),
                losses=int((flat < -1e-12).sum()),
            )


def budgets(scores, costs):
    for target in costs:
        training = [d for d in DOCS if d != target]
        fit = {k: np.mean([scores[d][k] for d in training]) for k in METHODS}
        for share, limit, pick, simple in policy(fit, costs[target]):
            # A simple fixed menu derived on the original splits only.
            menu = next(
                k
                for k in ("fp16", "int8", "merge-2", "merge-4", "binary")
                if costs[target][k] <= limit
            )
            truth = scores[target]
            oracle = choose(truth, costs[target], limit)
            yield dict(
                target=target,
                training="+".join(training),
                share=share,
                cap_bytes=limit,
                choice=pick,
                bytes=costs[target][pick],
                value=truth[pick],
                precision=simple,
                precision_value=truth[simple],
                gain=truth[pick] - truth[simple],
                oracle=oracle,
                regret=truth[oracle] - truth[pick],
                fixed_menu=menu,
                vs_menu=truth[pick] - truth[menu],
            )


def gpu_budgets(scores, costs):
    """Exploratory sweep at observed peak-allocation boundaries on the transfer set."""
    menu = ("fp16", "int8", "merge-2", "merge-4", "binary", "merge-8")
    for limit in sorted(set(costs.values())):
        pick = choose(scores["macro"], costs, limit)
        fixed = next(k for k in menu if costs[k] <= limit)
        precision = choose({"fp16": 3, "int8": 2, "binary": 1}, costs, limit)
        truth = scores["economics"]
        best = choose(truth, costs, limit)
        yield dict(
            cap_bytes=limit,
            choice=pick,
            peak_bytes=costs[pick],
            value=truth[pick],
            precision=precision or "infeasible",
            fixed_menu=fixed,
            vs_menu=truth[pick] - truth[fixed],
            oracle=best,
            regret=truth[best] - truth[pick],
        )


def contention():
    rows = csv_rows(P4 / "E5.csv")
    events_by = {}
    for cfg, data in records("E5"):
        events_by[cfg["label"], cfg["mode"]] = [r for r in data if r["action"] == "query"]
    for x in rows:
        if x["mode"] not in ("low", "high"):
            continue
        m = x["method"]
        base = next(r for r in rows if r["method"] == m and r["mode"] == "query")
        isolated = next(r for r in rows if r["method"] == m and r["mode"] == "ingest")
        mixed = events_by[m, x["mode"]]
        control = events_by[m, "query"]
        if [r["id"] for r in mixed] != [r["id"] for r in control]:
            raise ValueError("Unpaired requests")

        def change(key, mixed=mixed, control=control):
            return np.mean([a[key] - b[key] for a, b in zip(mixed, control, strict=True)])

        extra = {k: change(k) for k in ("queue", "encoder_wait", "encode", "score")}
        delta = change("latency")
        p95 = float(x["query_latency_p95"])
        baseline = float(base["query_latency_p95"])
        yield dict(
            method=m,
            mode=x["mode"],
            solo_p95=baseline,
            p95=p95,
            p95_factor=p95 / baseline,
            p95_extra=p95 - baseline,
            qps=float(x["qps"]),
            qps_loss_pct=100 * (1 - float(x["qps"]) / float(base["qps"])),
            within_window=x["queries_done_in_offer"],
            peak_waiting=x["peak_query_queue"],
            drain_ms=x["drain_ms"],
            insert_p50=x["insert_service_p50"],
            insert_service_change_pct=100
            * (float(x["insert_service_p50"]) / float(isolated["insert_service_p50"]) - 1)
            if x["mode"] == "high"
            else "",
            mean_extra=delta,
            **extra,
            other=delta - sum(extra.values()),
            mean_queue_share=extra["queue"] / delta,
            peak_allocated_mib=int(x["peak_allocated_bytes"]) / MIB,
            peak_reserved_mib=int(x["peak_reserved_bytes"]) / MIB,
        )


def timing():
    for cfg, rows in records("E3"):
        rows = list(rows)

        def avg(k, rows=rows):
            return np.mean([r[k] for r in rows])

        yield dict(
            task=cfg["name"],
            method=cfg["label"],
            mean_latency=avg("latency"),
            mean_encode=avg("encode"),
            mean_cuda=avg("score"),
            mean_host_decode=avg("gpu_decode"),
            other_search=avg("score") - avg("gpu_decode"),
            mean_cpu=avg("cpu_score"),
            cpu_faster=sum(r["cpu_score"] < r["score"] for r in rows),
            pairs=len(rows),
        )


def additional_metrics():
    table = csv_rows(P4 / "E1.csv")
    for m in METHODS:
        yield dict(
            method=m,
            **{
                key: np.mean(
                    [
                        float(r["value"])
                        for r in table
                        if r["task"] in DOCS and r["method"] == m and r["metric"] == key
                    ]
                )
                for key in ("ndcg@5", "recall@1", "recall@5", "mrr@10")
            },
        )


def primary(scores):
    rows = [r for r in csv_rows(P4 / "E2.csv") if r["items"] == "1500"]
    storage = csv_rows(ROOT / "PHASE3_STORAGE.csv")
    frontiers = {}
    for key in (
        "payload_bytes",
        "full_store_bytes",
        "peak_allocated_bytes",
        "stream_peak_allocated_bytes",
    ):
        frontiers[key] = frontier(scores["macro"], {x["method"]: int(x[key]) for x in rows})
    for x in rows:
        m = x["method"]
        build = [
            float(r["build_seconds"])
            for r in storage
            if r["method"] == m and r["candidates"].split("/")[0] in DOCS
        ]
        yield dict(
            method=m,
            **{d: scores[d][m] for d in scores},
            loss=scores["macro"]["fp16"] - scores["macro"][m],
            **{
                k: int(x[k])
                for k in (
                    "full_store_bytes",
                    "payload_bytes",
                    "peak_allocated_bytes",
                    "stream_peak_allocated_bytes",
                    "process_peak_rss_bytes",
                )
            },
            build_seconds=sum(build) if build else "",
            **{f"pareto_{k}": int(m in v) for k, v in frontiers.items()},
        )


def analyze(out, tag):
    out.mkdir(exist_ok=True, parents=True)
    path = ROOT / "results/phase5" / tag
    report = read(path / "run.json")
    if report["status"] != "passed" or set(report["methods"]) != set(METHODS):
        raise ValueError("Validation incomplete")
    costs = {d: {} for d in DOCS}
    for row in csv_rows(ROOT / "PHASE3_STORAGE.csv"):
        task = row["candidates"].split("/")[0]
        if task in DOCS:
            costs[task][row["method"]] = int(row["disk_bytes"])
            costs[task]["fp16"] = int(row["b0_bytes"])
    scores, per = quality(path)
    write(out / "methods.csv", primary(scores))
    write(out / "quality.csv", additional_metrics())
    write(out / "paired.csv", comparisons(per))
    write(out / "contention.csv", contention())
    write(out / "timing.csv", timing())
    latency = {m: v["latency_p95"] for m, v in report["methods"].items()}
    costs["economics"] = {m: v["disk_bytes"] for m, v in report["methods"].items()}
    peaks = {m: v["memory"]["peak_allocated_bytes"] for m, v in report["methods"].items()}
    write(out / "gpu_selector.csv", gpu_budgets(scores, peaks))
    lf = frontier(scores["economics"], latency)
    sf = frontier(scores["economics"], costs["economics"])
    write(
        out / "economics.csv",
        (
            dict(
                method=m,
                **v["metrics"],
                disk_bytes=v["disk_bytes"],
                p95=v["latency_p95"],
                peak_bytes=v["memory"]["peak_allocated_bytes"],
                latency_pareto=int(m in lf),
                storage_pareto=int(m in sf),
                rank_changes=len(v["rank_changes"]),
            )
            for m, v in report["methods"].items()
        ),
    )
    order = defaultdict(list)
    for row in events(path / "order.jsonl"):
        order[row["method"], row["first"]].append(row)
    write(
        out / "order.csv",
        (
            dict(
                method=m,
                first=first,
                pairs=len(rows),
                median_cpu=np.median([r["cpu"] for r in rows]),
                median_cuda=np.median([r["cuda"] for r in rows]),
                cpu_faster=sum(r["cpu"] < r["cuda"] for r in rows),
            )
            for (m, first), rows in order.items()
        ),
    )
    write(out / "selector.csv", budgets(scores, costs))
    meta = dict(
        validation_run=tag,
        phase4=read(P4 / "runs.json")["suites"],
        bootstrap_seed=42,
        replicates=2000,
        file_caps=CAPS,
        unit="bytes and milliseconds",
        macro=DOCS,
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    analyze(a.out, a.run)
