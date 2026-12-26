"""Immutable per-file indexes. All tracks use the original encoders and exact scorer."""

import gc
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import pymupdf
import torch
from PIL import Image, ImageOps

from baseline import encode, image
from compression.build import totals, variants
from compression.codec import Codec
from compression.index import LIMIT, Index, compact, publish
from compression.ingest import LiveEncoder
from compression.retrieve import search
from scripts._probe import host_memory

MIB = 1 << 20
MAX_BYTES = 24 * MIB
MAX_PAGES = 200
FORMATS = {".png": "PNG", ".jpeg": "JPEG", ".jpg": "JPEG", ".webp": "WEBP"}
MODELS = {"document": encode, "image": image}
CODECS = {
    track: {c.name: c for c in [Codec("fp16", dim), *variants(track, dim)]}
    for track, dim in [("document", 128), ("image", 768)]
}


class Problem(Exception):
    """Actionable error safe for display."""


def source(track):
    model = MODELS[track]
    return dict(
        kind="pages",
        encoder=dict(model=model.MODEL, revision=model.REVISION),
        input="RGB, EXIF transpose, PDF longest edge 1440, v1",
        dtype="float16",
    )


def milliseconds():
    return time.perf_counter_ns() / 1e6


def available_ram():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024


def key(digest, page):
    return str(int(digest, 16) * 1000 + page)


def render(raw, suffix):
    if suffix == ".pdf":
        try:
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                if not pdf.is_pdf or pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
                    raise Problem("Use an unlocked PDF with 1–200 pages.")
                for page in pdf:
                    extent = max(page.rect.width, page.rect.height)
                    if not 0 < extent < 100000:
                        raise Problem("Invalid PDF page dimensions.")
                    scale = 1440 / extent
                    pix = page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                        annots=False,
                    )
                    yield Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        except (ValueError, RuntimeError, pymupdf.FileDataError) as exc:
            raise Problem("Cannot render this PDF. Check the file or export a new copy.") from exc
    elif suffix in FORMATS:
        try:
            with Image.open(io.BytesIO(raw), formats=[FORMATS[suffix]]) as im:
                if im.width * im.height > 24_000_000 or getattr(im, "is_animated", False):
                    raise Problem("Use a still image of at most 24 megapixels.")
                yield ImageOps.exif_transpose(im).convert("RGB")
        except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
            raise Problem(
                "Cannot decode this image. Check its size, contents and extension."
            ) from exc
    else:
        raise Problem("Use a PDF, JPEG, PNG or WebP file.")


def thumbnail(im, edge):
    im = im.copy()
    im.thumbnail((edge, edge))
    buffer = io.BytesIO()
    im.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


class Gallery:
    """Adapt multiple immutable segments to the Phase 3 snapshot interface."""

    def __init__(self, root, track, entries, method):
        self.root, self.track, self.entries = root, track, entries
        self.codec = CODECS[track][method]

    def read(self):
        for item in self.entries:
            db = Index(self.root / item["id"] / self.codec.name)
            view = db.snapshot()
            if (
                view.codec != self.codec
                or view.track != self.track
                or db.config["source"] != source(self.track)
                or view.count != item["pages"]
            ):
                raise Problem(
                    "Index version mismatch. Restore the library or reimport in a new library."
                )
            for n, (identifier, matrix) in enumerate(view.read(), 1):
                if identifier != key(item["id"], n):
                    raise Problem("Page identifiers are inconsistent. Check this library.")
                yield identifier, matrix


class Library:
    def __init__(self, root, factory=LiveEncoder, device="cuda"):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.factory, self.device = factory, device
        self.encoder = None
        self.lock = threading.RLock()
        self.gpu = device == "cuda"
        self.ready = not self.gpu or torch.cuda.is_available()
        self.device_name = (
            torch.cuda.get_device_name()
            if self.gpu and self.ready
            else "CUDA unavailable"
            if self.gpu
            else "CPU test"
        )
        torch.set_float32_matmul_precision("highest")

    def release(self):
        if self.encoder is not None:
            if getattr(getattr(self.encoder, "run", None), "handle", None) is not None:
                import pynvml

                pynvml.nvmlShutdown()
            self.encoder = None
            gc.collect()
        if self.gpu and self.ready:
            torch.cuda.empty_cache()

    def measure(self):
        memory = host_memory()
        if self.gpu and self.ready:
            memory.update(
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak=torch.cuda.max_memory_allocated(),
                total=torch.cuda.get_device_properties(0).total_memory,
            )
        return memory

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize()

    @contextmanager
    def operation(self):
        with self.lock:
            if not self.ready:
                raise Problem(
                    "CUDA unavailable. Check nvidia-smi and launch in the GPU app environment."
                )
            try:
                if self.gpu:
                    self.sync()
                    torch.cuda.reset_peak_memory_stats()
                yield
                return
            except (MemoryError, torch.OutOfMemoryError):
                pass
            except OSError as exc:
                if exc.errno == 28:
                    raise Problem("Storage is full. Free disk space before retrying.") from exc
                raise Problem(
                    "Check local files, permissions and the offline model cache."
                ) from exc
            self.release()
            raise Problem(
                "Insufficient memory. Released the model. Close other apps and try a smaller file."
            )

    def load(self, track):
        if self.encoder is None or self.encoder.track != track:
            self.release()
            if available_ram() < 512 * MIB or (
                self.gpu
                and torch.cuda.mem_get_info()[0] < (1200 if track == "document" else 600) * MIB
            ):
                raise MemoryError
            self.encoder = self.factory(track)
        return self.encoder

    def entries(self):
        entries = []
        for folder in self.root.iterdir():
            if re.fullmatch("[a-f0-9]{64}", folder.name) and folder.is_dir():
                item = json.loads((folder / "metadata.json").read_bytes())
                if item["id"] != folder.name or item["track"] not in CODECS:
                    raise Problem("Inconsistent file metadata.")
                entries.append(item)
        return sorted(entries, key=lambda x: x["added"], reverse=True)

    def add(self, name, raw, progress=lambda n: None):
        if not raw or len(raw) > MAX_BYTES:
            raise Problem("Choose a nonempty file no larger than 24 MiB.")
        name = Path(name.replace("\\", "/")).name.strip()
        if not name or len(name) > 255 or any(ord(c) < 32 for c in name):
            raise Problem("Please rename this file.")
        suffix = Path(name).suffix.lower()
        track = "document" if suffix == ".pdf" else "image"
        digest = hashlib.sha256(raw).hexdigest()
        dest = self.root / digest
        with self.operation():
            if dest.exists():
                raise Problem(
                    "Already indexed as "
                    + json.loads((dest / "metadata.json").read_bytes())["name"]
                    + "."
                )
            if shutil.disk_usage(self.root).free < len(raw) + 64 * MIB:
                raise Problem(
                    "Keep at least 64 MiB of free disk space beyond the uploaded file size."
                )
            started = milliseconds()
            with tempfile.TemporaryDirectory(dir=self.root, prefix=".pending-") as path:
                stage = Path(path)
                original = "source" + suffix
                publish(stage / original, raw)
                stores = {
                    m: Index.create(stage / m, c, track, source(track))
                    for m, c in CODECS[track].items()
                }
                costs = dict.fromkeys(stores, 0.0)
                batch = []

                def flush():
                    for m, db in stores.items():
                        begin = milliseconds()
                        db.append(batch)
                        costs[m] += milliseconds() - begin
                    batch.clear()

                pages = 0
                for pages, im in enumerate(render(raw, suffix), 1):
                    if available_ram() < 384 * MIB:
                        raise MemoryError
                    progress(pages)
                    publish(stage / f"{pages}.jpg", thumbnail(im, 1440))
                    publish(stage / f"{pages}-small.jpg", thumbnail(im, 480))
                    batch.append((key(digest, pages), self.load(track).vector(im)))
                    if len(batch) == LIMIT[track]:
                        flush()
                if batch:
                    flush()
                if not pages:
                    raise Problem("No pages to index.")
                self.sync()
                info = dict(
                    id=digest,
                    name=name,
                    original=original,
                    track=track,
                    pages=pages,
                    added=time.time_ns(),
                    bytes=len(raw),
                    build_ms=costs,
                    sizes={m: totals(db.root)["disk_bytes"] for m, db in stores.items()},
                    memory=self.measure(),
                    elapsed=milliseconds() - started,
                )
                publish(stage / "metadata.json", compact(info))
                stage.rename(dest)
                fd = os.open(self.root, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return info

    def query(self, text, methods, compare=False, k=6):
        text = text.strip()
        if not 1 <= len(text) <= 256 or not 1 <= k <= 12:
            raise Problem("Enter a query of 1–256 characters.")
        if not methods or any(t not in CODECS or m not in CODECS[t] for t, m in methods.items()):
            raise Problem("Choose a supported compression method for this track.")
        with self.operation():
            started = milliseconds()
            files = self.entries()
            results = {}
            for track, method in methods.items():
                items = [r for r in files if r["track"] == track]
                if not items:
                    continue
                begin = milliseconds()
                self.load(track)
                self.sync()
                loaded = milliseconds()
                vector = self.encoder.vector(text)
                self.sync()
                encoded = milliseconds()
                truncated = track == "image" and bool(
                    self.encoder.run.data.get("truncated_caption_original_lengths")
                )
                variants = {}
                for m in dict.fromkeys([method, "fp16"] if compare else [method]):
                    view = Gallery(self.root, track, items, m)
                    self.sync()
                    before = milliseconds()
                    hits = search(view, vector, k=k, device=self.device)
                    self.sync()
                    variants[m] = dict(
                        ms=milliseconds() - before,
                        hits=[
                            dict(id=f"{int(i) // 1000:064x}", page=int(i) % 1000, score=s)
                            for i, s in hits
                        ],
                    )
                results[track] = dict(
                    load=loaded - begin,
                    encode=encoded - loaded,
                    variants=variants,
                    truncated=truncated,
                )
            if not results:
                raise Problem("Add a file to the selected collection before searching.")
            return dict(
                text=text, tracks=results, ms=milliseconds() - started, memory=self.measure()
            )
