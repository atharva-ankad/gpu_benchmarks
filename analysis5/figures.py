"""Rebuild paper figures from portable CSV tables, without a GPU or network."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter

from .analyze import MIB, OUT, P4, csv_rows, frontier

INK = "#172e42"
MUTED = "#496175"
NAVY = "#314da1"
TEAL = "#007968"
ORANGE = "#bd5008"
VIOLET = "#78469a"
METHODS = ["fp16", "int8", "binary", "random-4", "diverse-4", "pool-4", "merge-4"]
NAMES = ["FP16", "INT8", "Sign", "Random", "Diverse", "Pool", "Merge"]
PALETTE = [INK, NAVY, ORANGE, "#7a8996", VIOLET, "#b58a0d", TEAL]
MARKERS = ["s", "D", "^", "X", "P", "v", "o"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#adbec8",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.linewidth": 0.6,
        "grid.color": "#dbe4eb",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "phase5",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def save(fig, out, name):
    for ext in ["svg", "pdf", "png"]:
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(
            out / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=0.10, metadata=meta
        )
    plt.close(fig)


def family(m):
    return METHODS.index(m.split("-")[0] + "-4" if "-" in m else m)


def scatter(ax, x, y, log=False):
    good = sorted(frontier(y, x), key=x.get)
    ax.plot(
        [x[k] for k in good],
        [y[k] for k in good],
        color="#566879",
        lw=1.1,
        ls=(0, (3, 2)),
        zorder=2,
    )
    for k in x:
        i = family(k)
        ax.scatter(
            x[k], y[k], s=42, c=PALETTE[i], marker=MARKERS[i], lw=0.6, edgecolors="white", zorder=3
        )
    if log:
        ax.set_xscale("log", base=2)
    ax.grid()
    ax.margins(x=0.10, y=0.13)


def legend(fig):
    fig.legend(
        handles=[
            Line2D([], [], marker=m, ms=6, label=n, color=c, lw=0)
            for n, c, m in zip(NAMES, PALETTE, MARKERS, strict=True)
        ],
        ncol=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        handletextpad=0.15,
        columnspacing=1.15,
    )


def note(ax, x, y, t, dx, dy):
    ax.annotate(
        t,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.6,
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED),
        bbox=dict(fc="white", alpha=0.93, pad=0.6, ec="none"),
    )


def memory(root, out):
    rows = csv_rows(root / "methods.csv")
    quality = {r["method"]: float(r["macro"]) for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.85), sharey=True)
    fig.subplots_adjust(top=0.76, bottom=0.17, wspace=0.10)
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ["peak_allocated_bytes", "stream_peak_allocated_bytes"],
            ["a   GPU-resident candidates", "b   Host-streamed candidates"],
            strict=True,
        )
    ):
        x = {r["method"]: int(r[key]) / MIB for r in rows}
        scatter(ax, x, quality, not i)
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlabel("Peak CUDA allocation (MiB)")
        if not i:
            ax.set_ylabel("Mean nDCG@5 across three test splits")
            ax.xaxis.set_major_locator(FixedLocator([45, 60, 90, 130, 190, 270, 350]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            notes = [
                ("binary", "Sign", 0, 17),
                ("merge-4", "25%", 0, 16),
                ("merge-2", "50%", -19, 9),
                ("merge-8", "12.5%", 17, -14),
            ]
        else:
            notes = [
                ("merge-8", "12.5%", 12, 14),
                ("merge-4", "25%", 13, 12),
                ("fp16", "FP16", 13, 9),
                ("binary", "Sign", -16, -12),
            ]
        for m, text, a, b in notes:
            note(ax, x[m], quality[m], text, a, b)
    legend(fig)
    save(fig, out, "memory")


def effects(root, out):
    rows = csv_rows(root / "paired.csv")
    pairs = [
        ("int8", "fp16"),
        ("binary", "fp16"),
        ("merge-4", "fp16"),
        ("merge-4", "random-4"),
        ("merge-4", "pool-4"),
        ("merge-4", "diverse-4"),
        ("merge-4", "binary"),
    ]
    names = [
        "INT8 − FP16",
        "Sign − FP16",
        "Merge − FP16",
        "Merge − random",
        "Merge − pool",
        "Merge − diverse",
        "Merge − sign",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, d, c, title in zip(
        axes,
        ["macro", "economics"],
        [NAVY, TEAL],
        ["a   Original three splits", "b   Economics Reports"],
        strict=True,
    ):
        ax.axvline(0, c=INK, lw=0.9)
        for i, (a, b) in enumerate(pairs):
            r = next(v for v in rows if (v["task"], v["a"], v["b"]) == (d, a, b))
            v, lo, hi = [float(r[k]) * 100 for k in ["delta", "ci_lo", "ci_hi"]]
            ax.plot([lo, hi], [i, i], color=c, lw=1.6)
            ax.scatter(v, i, c=c, s=37, zorder=3, edgecolors="white", lw=0.6)
        ax.set_yticks(range(len(names)), labels=names)
        ax.set_title(title, loc="left", pad=9)
        ax.set_ylim(len(names) - 0.45, -0.55)
        ax.grid(axis="y")
        ax.set_xlabel("Paired difference in nDCG@5 (×100)")
    limits = [ax.get_xlim() for ax in axes]
    axes[0].set_xlim(min(a for a, b in limits), max(b for a, b in limits))
    axes[1].set_xlim(axes[0].get_xlim())
    save(fig, out, "contrasts")


def live(root, out):
    rows = csv_rows(root / "contention.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.3, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    for i, r in enumerate(rows):
        ax[0].plot(
            [float(r["solo_p95"]) / 1000, float(r["p95"]) / 1000], [i, i], lw=1, color="#8098a7"
        )
        for key, c in [("solo_p95", NAVY), ("p95", ORANGE)]:
            ax[0].scatter(float(r[key]) / 1000, i, color=c, s=29, zorder=3)
        left = 0
        for key, c in [("queue", TEAL), ("encoder_wait", VIOLET)]:
            width = float(r[key]) / 1000
            ax[1].barh(i, width, left=left, color=c, height=0.57)
            left += width
        ax[1].scatter(float(r["mean_extra"]) / 1000, i, color=INK, s=44, marker="|", zorder=3)
    for a, title, xlabel in zip(
        ax,
        ["a   P95 response time", "b   Added mean time vs query only"],
        ["Seconds per query", "Seconds per query"],
        strict=True,
    ):
        a.set_title(title, loc="left", pad=27)
        a.grid(axis="x")
        a.axhline(3.5, lw=0.8, c=MUTED)
        a.set_xlabel(xlabel)
        a.set_xlim(left=0)
    ax[0].set_yticks(
        range(8),
        labels=[f"{r['mode'].capitalize()}  /  {NAMES[family(r['method'])]}" for r in rows],
    )
    ax[0].set_ylim(7.55, -0.55)
    for a, labels, colors, markers in [
        (ax[0], ["Query only", "With ingestion"], [NAVY, ORANGE], ["o", "o"]),
        (ax[1], ["Dispatch queue", "Encoder wait", "Total"], [TEAL, VIOLET, INK], ["s", "s", "|"]),
    ]:
        a.legend(
            handles=[
                Line2D([], [], marker=m, color=c, lw=0, label=n)
                for n, c, m in zip(labels, colors, markers, strict=True)
            ],
            ncol=3,
            loc="lower left",
            bbox_to_anchor=(-0.04, 1.005),
            handletextpad=0.16,
            columnspacing=0.6,
        )
    save(fig, out, "contention")


def systems(out):
    e3 = csv_rows(P4 / "E3.csv")
    e4 = csv_rows(P4 / "E4.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.4), gridspec_kw={"height_ratios": [7, 3]})
    fig.subplots_adjust(wspace=0.30, hspace=0.68)
    for i, (task, unit) in enumerate([("arxivqa", "pages"), ("flickr30k", "images")]):
        rows = [r for r in e3 if r["task"] == task]
        additions = [r for r in e4 if r["task"] == task]
        labels = [NAMES[family(r["method"])] for r in rows]
        for j, ax in enumerate(axes[i]):
            ax.set_yticks(range(len(rows)), labels=labels if not j else [])
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.grid(axis="x")
        a, b = axes[i]
        a.set_title(f"{'ac'[i]}   Search · {rows[0]['items']} {unit}", loc="left")
        b.set_title(f"{'bd'[i]}   Insertion · {additions[0]['inserts']} {unit}", loc="left")
        for k, (r, s) in enumerate(zip(rows, additions, strict=True)):
            c = PALETTE[family(r["method"])]
            p50, p95 = map(float, [r["latency_p50"], r["latency_p95"]])
            a.plot([p50, p95], [k, k], color=c, lw=1.6)
            a.scatter(
                [p50, p95],
                [k, k],
                marker="o",
                s=23,
                edgecolors=c,
                facecolors=[c, "white"],
                zorder=3,
            )
            v = float(s["insert_compress_p50"])
            b.barh(k, v, color=c, height=0.57)
            b.annotate(
                f"{v:.3f}",
                (v, k),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        a.set_xlim(0, max(float(v["latency_p95"]) for v in rows) * 1.07)
        b.set_xlim(0, max(float(v["insert_compress_p50"]) for v in additions) * 1.30)
        a.set_xlabel("Live P50 (filled) and P95 (open), ms")
        b.set_xlabel("Compression only, median ms per item")
    save(fig, out, "systems")


def validation(root, out):
    rows = csv_rows(root / "economics.csv")
    quality = {r["method"]: float(r["ndcg@5"]) for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.95), sharey=True)
    fig.subplots_adjust(top=0.76, bottom=0.17, wspace=0.13)
    for ax, key, name in zip(
        axes,
        ["disk_bytes", "p95"],
        ["a   Index file size (MiB)", "b   Warm search P95 (ms)"],
        strict=True,
    ):
        x = {r["method"]: float(r[key]) / (MIB if key == "disk_bytes" else 1) for r in rows}
        scatter(ax, x, quality, True)
        ax.set_title(name, loc="left", pad=8)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        if key == "disk_bytes":
            ax.set_ylabel("Economics Reports · nDCG@5")
            ax.set_xlabel("All candidate files, log scale")
            notes = [
                ("merge-4", "25%", -20, 9),
                ("merge-8", "12.5%", -13, -16),
                ("fp16", "FP16", -12, -17),
                ("int8", "INT8", -22, 6),
            ]
        else:
            ax.set_xlabel("FP16 queries already encoded, log scale")
            notes = [
                ("merge-4", "25%", -15, 9),
                ("merge-8", "12.5%", 9, 10),
                ("merge-2", "50%", -16, 8),
                ("pool-8", "12.5%", 11, -17),
            ]
        for m, t, a, b in notes:
            note(ax, x[m], quality[m], t, a, b)
        ax.set_xticks(
            [
                v
                for v in [8, 16, 32, 64, 128, 256, 512, 1024]
                if ax.get_xlim()[0] < v < ax.get_xlim()[1]
            ]
        )
    legend(fig)
    save(fig, out, "validation")


def render(root, out):
    out.mkdir(parents=True, exist_ok=True)
    memory(root, out)
    live(root, out)
    systems(out)
    effects(root, out)
    validation(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT / "figures")
    cfg = parser.parse_args()
    render(cfg.input, cfg.out)
