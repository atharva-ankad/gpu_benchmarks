"""Encode new items with the pinned, offline Phase 2 encoders, one track at a time."""

import time
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw, ImageFont

from baseline import encode, image
from baseline.data import ROOT, write_json
from scripts._probe import Run, check_vectors

from .build import candidates, variants
from .codec import Codec
from .index import Index
from .retrieve import search


class LiveEncoder:
    def __init__(self, track):
        if track not in ("document", "image"):
            raise ValueError("Unknown track")
        self.track = track
        module = encode if track == "document" else image
        self.run = Run("cuda", module.MODEL, module.REVISION)
        self.run.prepare()
        self.model = encode.load_model(self.run) if track == "document" else image.Siglip(self.run)

    @torch.inference_mode()
    def vector(self, value):
        text = isinstance(value, str)
        if not text:
            value = value.convert("RGB")
        elif not value.strip():
            raise ValueError("Empty text")
        if self.track == "image":
            if text:
                self.model.audit_lengths({"incoming": value})
            return self.model.encode(value)
        fn = self.model.encode_query if text else self.model.encode_document
        (features,) = fn([value], output_value=None, show_progress_bar=False)
        rows = encode.valid_tokens(features)
        check_vectors(rows, 128, "cuda")
        return rows.cpu().numpy()

    def insert(self, index, key, value):
        """Commit a rendered page, photo, or gallery caption to one compatible index."""
        source = index.config["source"]
        config = source["encoder"]
        if (
            index.track != self.track
            or config["model"] != self.run.data["model_id"]
            or config["revision"] != self.run.data["revision"]
            or (source["kind"] == "queries") != isinstance(value, str)
        ):
            raise ValueError("Incompatible encoder or item modality")
        return index.append([(key, self.vector(value))])


def fixture(track):
    if track == "image":
        with Image.open(ROOT / "tests/fixtures/astronaut.png") as photo:
            return photo.convert("RGB"), "a photo of an astronaut in a space suit"
    page = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(page)
    for n, line in enumerate(
        [
            "TRAIN DEPARTURES",
            "Destination     Time",
            "Paris           09:45",
            "Berlin          11:30",
            "Rome            14:00",
        ]
    ):
        draw.text((55, 80 + 155 * n), line, font=ImageFont.load_default(size=56), fill="black")
    return page, "What time does the train to Paris depart?"


def check_insert(track):
    """Exercise live encoding, immutable snapshots and CUDA search in disposable indexes."""
    folder = ROOT / "results/phase3"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"insert-{track}-{time.time_ns()}.json"
    report = dict(status="failed", track=track, checks={})
    try:
        live = LiveEncoder(track)
        report["runtime"] = live.run.data
        for field in ("status", "gpu_validated", "embeddings", "operations", "timing", "memory"):
            report["runtime"].pop(field, None)
        item, text = fixture(track)
        dataset = "arxivqa" if track == "document" else "flickr30k"
        new_id = "1000000000000000000"
        for kind in ["pages"] if track == "document" else ["pages", "queries"]:
            store, _, _, source = candidates(dataset, kind)
            initial = list(islice(store.read(), 2))
            dim = store.config["dim"]
            value, question = (item, text) if kind == "pages" else (text, item)
            q = live.vector(question)
            for codec in [Codec("fp16", dim), *variants(track, dim)]:
                with TemporaryDirectory() as tmp:
                    db = Index.create(Path(tmp) / "check", codec, track, source)
                    db.append(initial)
                    old = db.snapshot()
                    before = search(old, q, device="cuda")
                    version = live.insert(db, new_id, value)
                    new = Index(db.root).snapshot()
                    after = search(new, q, device="cuda")
                    if (
                        version != new.version
                        or version != old.version + 1
                        or new_id in dict(before)
                        or new_id not in dict(after)
                        or len(after) != 3
                        or search(old, q, device="cuda") != before
                    ):
                        raise ValueError("Insertion visibility failed")
                    label = f"{kind}/{codec.name}"
                    rank = [k for k, _ in after].index(new_id) + 1
                    report["checks"][label] = dict(
                        before=before, after=after, inserted=new_id, rank=rank, version=version
                    )
                    print(label, version, rank, flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_json(path, report)
        print(path)
