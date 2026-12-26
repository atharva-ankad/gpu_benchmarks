"""Phase 2 command line. Each stage is a separate process."""

import argparse
import json
import os
import subprocess
import sys
import time

from .catalog import SPLITS
from .data import BASE, ROOT, prepare, write_json


def validate(root, pilot):
    """Release the encoder and all CUDA allocations before scoring in clean processes."""
    from .compare import compare

    prepare(root)
    cmd = [sys.executable, "-B", "-m", "baseline", "--dataset", root.name]
    flags = ["--pilot"] if pilot else []
    encoder = "cpu" if pilot else "cuda"
    subprocess.run(cmd + ["encode", "--device", encoder] + flags, check=True)
    tag = str(time.time_ns())
    output = ROOT / "results/phase2" / root.name
    scope = "pilot" if pilot else "B0"
    paths = []
    for i, device in enumerate([encoder, "cpu"]):
        label = str(int(tag) + i)
        sizes = ["--block", "3", "--tokens", "127"] if pilot and i else []
        subprocess.run(
            cmd + ["score", "--device", device, "--run-id", label] + flags + sizes, check=True
        )
        paths.append(output / f"{scope}-{device}-{label}")
    report = compare(*paths)
    report.update(scope=scope, runs=[p.name for p in paths])
    write_json(output / f"{scope}-comparison-{tag}.json", report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Control mismatch. Inspect the rankings before scaling.")


def main():
    parser = argparse.ArgumentParser(prog="python -m baseline", description=__doc__)
    parser.add_argument("--dataset", choices=SPLITS, default="arxivqa")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare").add_argument("--download", action="store_true")
    sub.add_parser("validate", help="full B0, CUDA and CPU controls").add_argument(
        "--pilot", action="store_true", help="diagnostic CPU prefix and block-size comparison"
    )
    for stage in ["encode", "score"]:
        cmd = sub.add_parser(stage)
        cmd.add_argument("--pilot", action="store_true", help="first 12 document/query IDs only")
        cmd.add_argument("--device", choices=["cpu", "cuda"], required=True)
        if stage == "score":
            cmd.add_argument("--run-id", type=int, help=argparse.SUPPRESS)
            cmd.add_argument(
                "--block",
                type=int,
                help="pages per MaxSim block (8) or queries per cosine block (64)",
            )
            cmd.add_argument("--tokens", type=int, default=256, help="document tokens per tile")
    args = parser.parse_args()
    root = BASE / args.dataset
    if getattr(args, "pilot", False) and args.dataset != "arxivqa":
        parser.error("The diagnostic pilot only applies to ArxivQA")
    sys.path.append(str(ROOT / ".cache/phase2-deps"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage == "validate":
        validate(root, args.pilot)
    elif args.stage == "prepare":
        print(json.dumps(prepare(root, args.download), indent=2))
    elif args.stage == "encode":
        from .encode import encode

        if args.pilot and args.device != "cpu":
            parser.error("The diagnostic pilot uses CPU FP32. Full B0 uses CUDA FP16.")
        print(encode(root, args.pilot, args.device))
    else:
        from .evaluate import evaluate

        if args.block is None:
            args.block = 64 if args.dataset == "flickr30k" else 8
        evaluate(root, args.pilot, args.device, args.block, args.tokens, args.run_id)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Baseline stopped: {exc}") from None
