"""Phase 5 only. Reuse the frozen baseline with a process-local split registration."""

import sys
from unittest.mock import patch

from baseline.catalog import SPLITS, Split
from baseline.data import ROOT, prepare

NAME = "economics_reports_eng_v2"
DEST = ROOT / "artifacts/phase5" / NAME
SPEC = Split(
    "vidore/" + NAME,
    "d4fba7cf3d620c42810d961435afcfaaa0678e8d",
    (452, 58, 907),
    {
        "corpus": (54007829, "0d5a0c9c03f5730cb18a8a22f372859866120f4f44ff89b1a32e9bb2db345939"),
        "qrels": (154308, "8e2ef74f957ea777352e670e2230bd16ad77c0a9783f198f1ac4385bd333c5cf"),
        "queries": (147599, "49717a960d1528f716aabdc388a51c9bbfe09fd96f77f1771a78edc949f4c570"),
    },
)


def main():
    with patch.dict(SPLITS, {NAME: SPEC}):
        if sys.argv[1:] == ["prepare"]:
            print(prepare(DEST, download=True))
        elif sys.argv[1:] == ["encode"]:
            from baseline.encode import encode

            print(encode(DEST, False, "cuda"))
        else:
            raise SystemExit("Specify prepare or encode")


if __name__ == "__main__":
    main()
