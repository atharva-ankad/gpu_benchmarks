"""Sequential, immutable shards. A small atomic manifest commits each batch."""

import json
import os
from itertools import islice, pairwise

import numpy as np

from .data import digest, write_json


def validate(x, dim, dtype):
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != dim
        or x.dtype != dtype
        or not np.isfinite(x).all()
        or not np.all(x.any(axis=1))
    ):
        raise ValueError("Invalid matrix, dtype, non-finite or zero row")


class Shards:
    def __init__(self, path, ids, config):
        self.path = path
        self.ids = list(ids)
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected unique nonempty IDs")
        self.config = config
        self.manifest = path / "index.json"
        self.parts = []
        self.count = 0
        if self.manifest.exists():
            state = json.loads(self.manifest.read_text())
            if state["config"] != config or state["ids"] != self.ids:
                raise ValueError(f"Checkpoint incompatible with this run: {path}")
            for i, part in enumerate(state["parts"]):
                offsets = part["offsets"]
                n = len(offsets) - 1
                if (
                    n <= 0
                    or offsets[0] != 0
                    or any(b <= a for a, b in pairwise(offsets))
                    or self.file(i).stat().st_size != part["bytes"]
                    or self.count + n > len(self.ids)
                    or digest(self.file(i)) != part["sha256"]
                ):
                    raise ValueError(f"Invalid checkpoint shard {i}")
                self.count += n
                self.parts.append(part)

    def file(self, i):
        return self.path / f"{i:05d}.npy"

    def build(self, stream, encode, batch=8):
        """stream starts at count. Only one batch of encoded rows is buffered."""
        if batch <= 0:
            raise ValueError("Invalid shard size")
        self.path.mkdir(parents=True, exist_ok=True)
        stream = iter(stream)
        while self.count < len(self.ids):
            arrays, offsets = [], [0]
            for item, value in islice(stream, min(batch, len(self.ids) - self.count)):
                if item != self.ids[self.count + len(arrays)]:
                    raise ValueError("Input ID order changed")
                x = encode(value)
                validate(x, self.config["dim"], self.config["dtype"])
                arrays.append(x)
                offsets.append(offsets[-1] + len(x))
            if not arrays:
                raise ValueError("Missing input records")
            path = self.file(len(self.parts))
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, np.concatenate(arrays), allow_pickle=False)
            os.replace(tmp, path)
            part = dict(sha256=digest(path), offsets=offsets, bytes=path.stat().st_size)
            write_json(
                self.manifest, dict(config=self.config, ids=self.ids, parts=self.parts + [part])
            )
            self.parts.append(part)
            self.count += len(arrays)
            print(f"{self.path.name}: committed {self.count}/{len(self.ids)}", flush=True)
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra input")

    def read(self):
        if self.count != len(self.ids):
            raise ValueError(f"Incomplete {self.path.name} checkpoint")
        start = 0
        for i, part in enumerate(self.parts):
            x = np.load(self.file(i), allow_pickle=False, mmap_mode="c")
            offsets = part["offsets"]
            if len(x) != offsets[-1]:
                raise ValueError("Invalid shard offsets")
            validate(x, self.config["dim"], self.config["dtype"])
            for a, b in pairwise(offsets):
                yield self.ids[start], x[a:b]
                start += 1

    def summary(self):
        rows = sum(p["offsets"][-1] for p in self.parts)
        return dict(
            items=self.count,
            rows=rows,
            payload_bytes=rows * self.config["dim"] * np.dtype(self.config["dtype"]).itemsize,
            disk_bytes=self.manifest.stat().st_size + sum(p["bytes"] for p in self.parts),
            index_sha256=digest(self.manifest),
        )
