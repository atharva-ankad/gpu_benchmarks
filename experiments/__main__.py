import sys
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import OUT, Record


def execute(root, job, settings):
    r = Record(root, dict(job=job, **settings))
    print(root, flush=True)
    try:
        r.start()
        with TemporaryDirectory(dir=root) as tmp:
            if job in ("pilot", "E5", "E4"):
                from .live import live

                live(r, Path(tmp), **settings)
            elif job == "E1":
                from .accuracy import accuracy

                accuracy(r, Path(tmp), **settings)
            elif job == "E2":
                from .capacity import capacity

                capacity(r, Path(tmp), **settings)
            elif job == "E3":
                from .latency import latency

                latency(r, Path(tmp), **settings)
            else:
                raise ValueError(job)
        r.data["status"] = "passed"
    except Exception:
        r.data.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        r.events.close()
        r.save()


if __name__ == "__main__":
    if sys.argv[1:] == ["pilot"]:
        execute(
            OUT / f"pilot-{time.time_ns()}",
            "pilot",
            dict(label="int8", mode="high", initial=16, nq=10, nadd=2, q_ms=200, add_ms=500),
        )

    elif len(sys.argv) == 4 and sys.argv[1] == "worker":
        import json

        folder = Path(sys.argv[2])
        plan = json.loads((folder / "manifest.json").read_bytes())
        i = int(sys.argv[3])
        execute(folder / f"{i:03}", plan["stage"], plan["jobs"][i])
    elif len(sys.argv) == 2:
        from .suite import suite

        suite(sys.argv[1])
    else:
        raise SystemExit("Specify pilot or E1–E5")
