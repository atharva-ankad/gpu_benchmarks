"""Render independent, dependency-free SVG figures from the exported CSV files."""

import argparse
import csv
from html import escape
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "phase4_results"
METHODS = ["fp16", "int8", "binary"] + [
    f"{m}-{k}" for m in ("random", "diverse", "pool", "merge") for k in (2, 4, 8)
]
NAMES = {
    "fp16": "FP16 · B0",
    "int8": "INT8",
    "binary": "Packed signs",
    "query": "Query only",
    "low": "Low rate",
    "high": "High rate",
    "ingest": "Ingest only",
}
for code in METHODS[3:]:
    family, n = code.split("-")
    NAMES[code] = family.capitalize() + " " + {"2": "50%", "4": "25%", "8": "12.5%"}[n]
COLORS = ["#006d77", "#3559a6", "#ab4a1b", "#754d95", "#1a7271"]


def chart(path, title, note, grid, formats, limits):
    """Grid maps row names to labeled columns. Each horizontal bar begins at zero."""
    columns = list(next(iter(grid.values())))
    width = 205 + 245 * len(columns)
    height = 152 + 32 * len(grid)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(note)}</desc>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#132d42">',
    ]

    def label(x, y, text, size=13, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(text)}</text>'
        )

    label(20, 32, title, 20, True)
    label(20, 57, note, 12)
    for j, col in enumerate(columns):
        x = 198 + 245 * j
        label(x, 91, col, 14, True)
        label(x, 110, "0", 11)
        label(x + 158, 110, f"{limits[j]:g}", 11, align="end")
    for i, (method, row) in enumerate(grid.items()):
        y = 134 + 32 * i
        label(20, y, NAMES.get(method, method), 13, method == "fp16")
        for j, col in enumerate(columns):
            x = 198 + 245 * j
            value = row.get(col)
            if value is None:
                label(x, y, "—")
                continue
            if not 0 <= value <= limits[j]:
                raise ValueError(f"Invalid scale for {col}")
            for size, color in ((158, "#e1e8ef"), (158 * value / limits[j], COLORS[j])):
                svg.append(
                    f'<rect x="{x}" y="{y - 11}" width="{size:.2f}" height="11" rx="2" fill="{color}"/>'
                )
            label(x + 225, y, format(value, formats[j]), 13, align="end")
    svg.append("</g></svg>")
    path.write_text("\n".join(svg) + "\n")


def measured(path, title, note, rows, fields, fmt):
    grid = {}
    for row in rows:
        grid[row["method"]] = {caption: float(row[key]) for caption, key in fields}
    maxima = [max(v[caption] for v in grid.values()) for caption, key in fields]
    chart(path, title, note, grid, fmt, [max(1, int(m * 1.1) + 1) for m in maxima])


def render(root, out):
    out.mkdir(parents=True, exist_ok=True)

    def load(stage):
        with (root / f"{stage}.csv").open() as f:
            return list(csv.DictReader(f))

    accuracy = load("E1")
    capacity = load("E2")
    for track, cols, metric, budgets in [
        (
            "document",
            {"arxivqa": "ArxivQA", "infovqa": "InfoVQA", "docvqa": "DocVQA"},
            "ndcg@5",
            [8 * 2**20, 64 * 2**20],
        ),
        (
            "image",
            {"flickr30k/pages": "Text to image", "flickr30k/queries": "Image to text"},
            "recall@1",
            [65536, 524288],
        ),
    ]:
        methods = METHODS if track == "document" else METHODS[:3]
        values = {
            (r["task"], r["method"]): float(r["value"]) for r in accuracy if r["metric"] == metric
        }
        grid = {m: {title: values[k, m] for k, title in cols.items()} for m in methods}
        chart(
            out / f"E1-{track}.svg",
            "E1    "
            + ("Page retrieval  ·  nDCG@5" if track == "document" else "Flickr30k  ·  Recall@1"),
            "Full test splits. Structural percentages show retained rows per page.",
            grid,
            [".4f"] * len(cols),
            [1] * len(cols),
        )
        caps = {
            (r["method"], int(r["budget_bytes"])): int(r["items"])
            for r in capacity
            if r["track"] == track and r["budget_bytes"]
        }
        grid = {
            m: {
                (f"{b // 2**20} MiB" if track == "document" else f"{b // 1024} KiB"): caps[m, b]
                for b in budgets
            }
            for m in methods
        }
        n = 1500 if track == "document" else 1000
        chart(
            out / f"E2-{track}.svg",
            "E2    "
            + ("Pages" if track == "document" else "Photos")
            + " fitting a GPU payload budget",
            f"Real prefix counts. Values at {n} exhaust the corpus. Runtime allocations are separate.",
            grid,
            ["d", "d"],
            [n, n],
        )
    for name, title in [("arxivqa", "128 pages"), ("flickr30k", "1,000 images")]:
        rows = [r for r in load("E3") if r["task"] == name]
        measured(
            out / f"E3-{name}.svg",
            f"E3    Live search  ·  {title}",
            "Milliseconds including query encoding and CUDA search. Four repeats of 32 requests after warm-up.",
            rows,
            [(f"P{p} (ms)", f"latency_p{p}") for p in (50, 95, 99)],
            [".1f"] * 3,
        )
        rows = [r for r in load("E4") if r["task"] == name]
        measured(
            out / f"E4-{name}.svg",
            "E4    Insertions  ·  " + ("8 pages" if name == "arxivqa" else "32 images"),
            "Live encoding and durable insertions. Each panel has its own scale.",
            rows,
            [
                ("Service P50 (ms)", "insert_service_p50"),
                ("Compress P50 (ms)", "insert_compress_p50"),
                ("Items per second", "ips"),
            ],
            [".2f", ".3f", ".2f"],
        )
    records = load("E5")
    for key, title in [
        ("query_latency_p95", "Query response P95"),
        ("query_encoder_wait_p95", "Encoder wait P95"),
    ]:
        grid = {
            method: {
                NAMES[mode]: float(
                    next(
                        row[key]
                        for row in records
                        if row["method"] == method and row["mode"] == mode
                    )
                )
                for mode in ("query", "low", "high")
            }
            for method in ("fp16", "int8", "binary", "merge-4")
        }
        bound = int(max(max(r.values()) for r in grid.values()) * 1.05) + 1
        chart(
            out / f"E5-{key}.svg",
            f"E5    {title}  ·  milliseconds",
            "30 queries offered at 5/s. Mixed runs add five pages at 1,200 ms or 350 ms intervals. One run per cell.",
            grid,
            [".1f"] * 3,
            [bound] * 3,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=DEFAULT / "figures")
    args = parser.parse_args()
    render(args.input, args.out)
