"""Offline RTX acceptance exercise with an isolated, disposable library."""

import json
import socket
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .core import CODECS, Library, Problem, torch
from .samples import HERE, samples


def exercise(root, report):
    library = Library(root)
    report.update(
        gpu=library.device_name,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        files=[],
        searches=[],
    )
    assert library.ready
    data = samples()
    for title in [
        "Orbital mission.pdf",
        "Solar energy.pdf",
        "Astronaut.png",
        "Tarantula Nebula.jpg",
    ]:
        report["files"].append(library.add(title, data[title]))
        print("Added", title, flush=True)
    library.release()
    library = Library(root)
    assert len(library.entries()) == 4
    try:
        library.add("renamed.png", data["Astronaut.png"])
    except Problem as exc:
        report["duplicate"] = str(exc)
    else:
        raise AssertionError("Duplicate accepted")
    assert len(library.entries()) == 4
    names = {r["id"]: r["name"] for r in library.entries()}
    for track in CODECS:
        question = (
            "When is the rocket launch scheduled?"
            if track == "document"
            else "an astronaut wearing a space suit"
        )
        for m in CODECS[track]:
            result = library.query(question, {track: m}, True)
            report["searches"].append(result)
            sets = result["tracks"][track]["variants"]
            expected = {
                (r["id"], i + 1)
                for r in report["files"]
                if r["track"] == track
                for i in range(r["pages"])
            }
            for group in sets.values():
                assert {(h["id"], h["page"]) for h in group["hits"]} == expected
            first = sets[m]["hits"][0]
            print(m, names[first["id"]], first["page"], flush=True)
            if m in ("int8", "fp16"):
                assert (names[first["id"]], first["page"]) == (
                    ("Orbital mission.pdf", 2) if track == "document" else ("Astronaut.png", 1)
                )
    library.release()
    # Bound the allocator for this process only, then verify recovery at the real limit.
    torch.cuda.set_per_process_memory_fraction(0.01)
    try:
        library.query("a nebula", {"image": "int8"})
    except Problem as exc:
        report["allocation_error"] = str(exc)
        assert "memory" in str(exc).lower()
    else:
        raise AssertionError("Expected allocator to reject the model")
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    report["recovery"] = library.query(
        "a nebula in outer space", {"image": "int8", "document": "int8"}, True
    )
    first = report["recovery"]["tracks"]["image"]["variants"]["int8"]["hits"][0]
    assert names[first["id"]] == "Tarantula Nebula.jpg"
    library.release()


if __name__ == "__main__":
    target = HERE.parent / "results/phase6" / str(time.time_ns())
    target.mkdir(parents=True)
    print(target, flush=True)
    report = dict(status="failed")
    try:
        with (
            TemporaryDirectory() as root,
            patch.object(socket.socket, "connect", side_effect=AssertionError("Network access")),
        ):
            exercise(root, report)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        (target / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
