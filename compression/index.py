"""Append-only local segments. Atomic HEAD replacement publishes one batch on Linux."""

import fcntl
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from .codec import STRUCTURAL, Codec

FORMAT = 1
LIMIT = {"document": 8, "image": 64}


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def publish(path, *parts):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for part in parts:
            f.write(part)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def valid_id(key):
    return (
        isinstance(key, str)
        and len(key) <= 128
        and key.isascii()
        and key.isdecimal()
        and str(int(key)) == key
    )


def segment(root, version):
    return root / f"{version:08d}.seg"


def header(file, version):
    line = file.readline(65536)
    if not line.endswith(b"\n"):
        raise ValueError("Missing segment header")
    meta = json.loads(line)
    if meta["version"] != version or not meta["entries"]:
        raise ValueError("Invalid segment version or entries")
    return meta


@dataclass(frozen=True)
class Snapshot:
    root: Path
    version: int
    count: int
    codec: Codec
    track: str

    def read(self):
        """Hold at most one raw segment and decode one item per iteration."""
        seen = set()
        for version in range(1, self.version + 1):
            with segment(self.root, version).open("rb") as f:
                meta = header(f, version)
                raw = f.read()
            expected = meta.pop("sha256")
            if checksum(meta, raw) != expected:
                raise ValueError("Corrupt segment")
            start = 0
            for key, end in meta["entries"]:
                if not valid_id(key) or key in seen or not start < end <= len(raw):
                    raise ValueError("Invalid ID or offset")
                seen.add(key)
                yield key, self.codec.decode(memoryview(raw)[start:end])
                start = end
            if start != len(raw):
                raise ValueError("Unused segment payload")
        if len(seen) != self.count:
            raise ValueError("Wrong item count")


def checksum(meta, raw):
    h = hashlib.sha256(compact(meta))
    h.update(raw)
    return h.hexdigest()


class Index:
    @classmethod
    def create(cls, root, codec, track, source):
        root = Path(root)
        if track not in LIMIT or (track == "image" and codec.method in STRUCTURAL):
            raise ValueError("Incompatible track or structural method")
        root.mkdir(parents=True, exist_ok=False)
        config = dict(format=FORMAT, track=track, codec=asdict(codec), source=source)
        publish(root / "config.json", compact(config))
        publish(root / "HEAD", compact(dict(version=0, count=0)))
        return cls(root)

    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root / "config.json").read_bytes())
        if self.config["format"] != FORMAT:
            raise ValueError("Unknown index format")
        self.track = self.config["track"]
        self.codec = Codec(**self.config["codec"])
        self._known = set()
        self._version = 0

    def snapshot(self):
        state = json.loads((self.root / "HEAD").read_bytes())
        return Snapshot(self.root, state["version"], state["count"], self.codec, self.track)

    def _catch_up(self, snapshot):
        # Other processes can commit between batches. Read only their ID headers.
        for v in range(self._version + 1, snapshot.version + 1):
            with segment(self.root, v).open("rb") as file:
                self._known.update(key for key, _ in header(file, v)["entries"])
            self._version = v
        if len(self._known) != snapshot.count:
            raise ValueError("Committed ID mismatch")

    def append(self, items):
        limit = LIMIT[self.track]
        entries = []
        raw = bytearray()
        ids = set()
        for key, matrix in islice(items, limit + 1):
            if len(entries) == limit or not valid_id(key) or key in ids:
                raise ValueError("Oversized batch, duplicate or invalid ID")
            if self.track == "image" and len(matrix) != 1:
                raise ValueError("Expected one pooled row")
            raw.extend(self.codec.encode(key, matrix))
            entries.append([key, len(raw)])
            ids.add(key)
        if not entries:
            raise ValueError("Empty insertion")
        # Compress outside the lock. Recheck ID conflicts after taking it.
        with (self.root / "config.json").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.snapshot()
            self._catch_up(current)
            if self._known.intersection(ids):
                raise ValueError("ID already committed")
            v = current.version + 1
            meta = dict(version=v, entries=entries)
            meta["sha256"] = checksum(meta, raw)
            publish(segment(self.root, v), compact(meta), raw)
            publish(self.root / "HEAD", compact(dict(version=v, count=current.count + len(ids))))
            self._known.update(ids)
            self._version = v
            return v
