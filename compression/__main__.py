import argparse

from .build import build


def main():
    parser = argparse.ArgumentParser(description="Offline Phase 3 checks")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build").add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sub.add_parser("insert-check").add_argument(
        "--track", required=True, choices=("document", "image")
    )
    check = sub.add_parser("recheck")
    check.add_argument("run", type=int)
    check.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.command == "build":
        build(args.device)
    elif args.command == "recheck":
        from .recheck import recheck

        recheck(args.run, args.device)
    else:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        from .ingest import check_insert

        check_insert(args.track)


if __name__ == "__main__":
    main()
