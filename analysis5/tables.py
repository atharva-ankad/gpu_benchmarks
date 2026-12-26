"""Typeset vector comparison tables. All numbers come from CSV exports."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .analyze import ROOT
from .figures import INK, MIB, MUTED, NAMES, OUT, P4, TEAL, csv_rows, family


def name(m):
    return NAMES[family(m)] + (f" {100 / int(m.split('-')[1]):g}%" if "-" in m else "")


def sheet(pdf, title, headline, head, rows, notes):
    fig = plt.figure(figsize=(11, 8.4))
    fig.text(0.05, 0.925, title, color=TEAL, fontsize=12, weight="bold")
    fig.text(0.05, 0.865, headline, color=INK, fontsize=17, weight="bold")
    ax = fig.add_axes([0.045, 0.18, 0.91, 0.625])
    ax.axis("off")
    weights = [max(7, len(h), max(len(r[j]) for r in rows)) for j, h in enumerate(head)]
    table = ax.table(
        cellText=rows,
        colLabels=head,
        cellLoc="right",
        colLoc="right",
        colWidths=[w / sum(weights) for w in weights],
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor(INK if i == 0 else "#edf3f6" if i % 2 else "white")
        text = cell.get_text()
        text.set_color("white" if not i else INK)
        if j == 0:
            text.set_ha("left")
        if not i or not j:
            text.set_weight("bold")
    for i, line in enumerate(notes):
        fig.text(0.05, 0.13 - 0.03 * i, line, fontsize=9, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def render(root):
    with PdfPages(
        root / "tables.pdf",
        metadata={"CreationDate": None, "Title": "Precision vs. structure | Comparison tables"},
    ) as pdf:
        quality = {r["method"]: r for r in csv_rows(root / "quality.csv")}
        data = csv_rows(root / "methods.csv")

        def fmt(row, keys):
            return [f"{float(row[k]):.4f}" for k in keys]

        rows = []
        for r in data:
            rows.append(
                [name(r["method"])]
                + fmt(quality[r["method"]], ["ndcg@5", "recall@1", "recall@5", "mrr@10"])
                + [
                    f"{int(r[k]) / MIB:.2f}"
                    for k in [
                        "full_store_bytes",
                        "peak_allocated_bytes",
                        "stream_peak_allocated_bytes",
                        "process_peak_rss_bytes",
                    ]
                ]
            )
        sheet(
            pdf,
            "01   /   Document retrieval",
            "Quality and measured memory on the original three splits",
            ["Method", "nDCG@5", "R@1", "R@5", "MRR@10", "Files", "Resident", "Stream", "RSS"],
            rows,
            [
                "Quality is the equal-weight mean of ArxivQA, InfoVQA and DocVQA. Each task retains all 500 candidates.",
                "Memory in MiB for 1,500 pages. Resident and Stream are peak CUDA allocations without an encoder. RSS is the process high-water mark.",
                "Percentages give rows retained. Sign denotes packed binary. File sizes include offsets, scales and metadata.",
            ],
        )
        rows = []
        e3 = csv_rows(P4 / "E3.csv")
        for r, s in zip(e3, csv_rows(P4 / "E4.csv"), strict=True):
            assert (r["task"], r["method"]) == (s["task"], s["method"])
            rows.append(
                [("Page" if r["task"] == "arxivqa" else "Photo"), name(r["method"])]
                + [
                    f"{float(r[k]):.1f}"
                    for k in [
                        "latency_p50",
                        "latency_p95",
                        "latency_p99",
                        "score_p50",
                        "cpu_score_p50",
                    ]
                ]
                + [f"{float(s[k]):.3f}" for k in ["insert_compress_p50", "ips"]]
            )
        sheet(
            pdf,
            "02   /   Search and insertion",
            "Latency and live indexing on the RTX 2050 laptop",
            ["Input", "Method", "P50", "P95", "P99", "CUDA", "CPU", "Codec", "Items/s"],
            rows,
            [
                "Search in ms. P50, P95 and P99 include text encoding. CUDA and CPU are scoring medians using the same query vector.",
                "128 pages or 1,000 photos. Three warm-ups followed by four passes of 32 requests. CPU ran second in E3.",
                "Codec is median compression time in ms. E4 adds eight pages or 32 photos to 128 items. Items/s includes the full insertion path.",
            ],
        )
        rows = []
        for r in csv_rows(root / "contention.csv"):
            rows.append(
                [r["mode"].capitalize(), name(r["method"])]
                + [
                    f"{float(r[k]):.2f}"
                    for k in [
                        "solo_p95",
                        "p95",
                        "p95_factor",
                        "qps",
                        "mean_extra",
                        "queue",
                        "encoder_wait",
                    ]
                ]
                + [r["within_window"]]
            )
        sheet(
            pdf,
            "03   /   Concurrent ingestion",
            "Response time and queueing while adding pages",
            ["Load", "Method", "Solo", "Mixed", "Ratio", "QPS", "Added", "Queue", "Lock", "By 6 s"],
            rows,
            [
                "Solo and Mixed are P95 response in ms. Ratio is mixed / solo. QPS includes all requests through drain. By 6 s counts completions out of 30.",
                "Added, Queue and Lock are paired mean increases in ms. Other service components also vary. Percentiles cannot be added.",
                "One run per cell with 128 initial pages and five arrivals, 1,200 ms apart at low load or 350 ms apart at high load.",
            ],
        )
        rows = []
        hold = {r["method"]: r for r in csv_rows(root / "economics.csv")}
        for m in quality:
            r = hold[m]
            rows.append(
                [name(m)]
                + fmt(r, ["ndcg@5", "recall@1", "recall@5", "mrr@10"])
                + [
                    f"{int(r['disk_bytes']) / MIB:.2f}",
                    f"{float(r['p95']):.1f}",
                    "Yes" if int(r["latency_pareto"]) else "—",
                ]
            )
        sheet(
            pdf,
            "04   /   Held-out validation",
            "Economics Reports · 452 pages and 58 queries",
            ["Method", "nDCG@5", "R@1", "R@5", "MRR@10", "MiB", "P95 ms", "Frontier"],
            rows,
            [
                "Candidate files use the same segment format for every method, including FP16. No query embedding is compressed.",
                "Timing covers a warmed single-query CUDA scan per query, excluding query encoding. This differs from E3 live response time.",
                "Frontier maximizes observed nDCG@5 and minimizes scoring P95. It does not certify statistical separation.",
            ],
        )

        rows = []
        all_metrics = csv_rows(P4 / "E1.csv")
        sizes = csv_rows(ROOT / "PHASE3_STORAGE.csv")
        for task, direction in [
            ("flickr30k/pages", "Text → photo"),
            ("flickr30k/queries", "Photo → text"),
        ]:
            files = {r["method"]: int(r["disk_bytes"]) for r in sizes if r["candidates"] == task}
            files["fp16"] = int(next(r for r in sizes if r["candidates"] == task)["b0_bytes"])
            for m in ("fp16", "int8", "binary"):
                data = {
                    r["metric"]: r for r in all_metrics if r["task"] == task and r["method"] == m
                }
                r1 = data["recall@1"]
                rows.append(
                    [direction, name(m), f"{files[m] / MIB:.3f}"]
                    + [
                        f"{float(data[key]['value']):.4f}"
                        for key in ["recall@1", "recall@5", "recall@10", "mrr@10"]
                    ]
                    + [
                        f"{float(r1['loss_pp']):.2f}",
                        f"{100 * float(r1['loss_ci_low']):.2f} to {100 * float(r1['loss_ci_high']):.2f}",
                    ]
                )
        sheet(
            pdf,
            "05   /   Single-vector retrieval",
            "Flickr30k · quality and candidate storage in both directions",
            [
                "Direction",
                "Method",
                "MiB",
                "R@1",
                "R@5",
                "R@10",
                "MRR@10",
                "Loss (pp)",
                "95% interval",
            ],
            rows,
            [
                "Text queries search 1,000 photos. Photo queries search 5,000 captions. Only the candidate gallery is compressed.",
                "Loss is FP16 minus method Recall@1 in percentage points. Intervals use the original paired E1 bootstrap with 1,000 resamples.",
                "Sign denotes packed binary. Caption queries associated with the same image may be correlated.",
            ],
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUT)
    render(parser.parse_args().input)
