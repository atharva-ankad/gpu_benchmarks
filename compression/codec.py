"""Portable row formats. Encoders consume the canonical FP16 matrices."""

from dataclasses import dataclass

import numpy as np

from baseline.store import validate

from . import structure

STRUCTURAL = ("random", "diverse", "pool", "merge")
PRECISION = ("fp16", "int8", "binary")


@dataclass(frozen=True)
class Codec:
    method: str
    dim: int
    factor: int = 1
    seed: int = 42

    def __post_init__(self):
        if self.method not in PRECISION + STRUCTURAL or type(self.dim) is not int or self.dim < 1:
            raise ValueError("Invalid codec")
        allowed = (2, 4, 8) if self.method in STRUCTURAL else (1,)
        if type(self.factor) is not int or self.factor not in allowed or type(self.seed) is not int:
            raise ValueError("Invalid reduction factor or seed")

    def rows(self, n):
        return (n + self.factor - 1) // self.factor

    @property
    def name(self):
        return self.method if self.factor == 1 else f"{self.method}-{self.factor}"

    @property
    def row_bytes(self):
        if self.method == "int8":
            return self.dim + 4
        if self.method == "binary":
            return (self.dim + 7) // 8
        return self.dim * 2

    def encode(self, key, matrix):
        validate(matrix, self.dim, "float16")
        if self.method == "int8":
            x = matrix.astype(np.float32)
            scale = np.max(np.abs(x), axis=1, keepdims=True) / 127
            codes = np.rint(x / scale).clip(-127, 127).astype("i1")
            return codes.tobytes() + scale.astype("<f4").tobytes()
        if self.method == "binary":
            return np.packbits(matrix >= 0, axis=1, bitorder="little").tobytes()
        if self.method in STRUCTURAL:
            count = self.rows(len(matrix))
            if self.method == "random":
                matrix = structure.random_rows(matrix, count, key, self.seed)
            elif self.method == "diverse":
                matrix = structure.diverse_rows(matrix, count)
            elif self.method == "pool":
                matrix = structure.pool(matrix, count)
            else:
                matrix = structure.merge(matrix, count)
            validate(matrix, self.dim, "float16")
        return matrix.astype("<f2", copy=False).tobytes()

    def decode(self, raw):
        n, extra = divmod(len(raw), self.row_bytes)
        if extra or not n:
            raise ValueError("Incomplete or empty payload")
        if self.method == "int8":
            codes = np.frombuffer(raw, "i1", n * self.dim).reshape(n, self.dim)
            scale = np.frombuffer(raw, "<f4", offset=n * self.dim).reshape(n, 1)
            if (codes == -128).any() or (scale <= 0).any():
                raise ValueError("Invalid INT8 coding")
            x = codes * scale
        elif self.method == "binary":
            packed = np.frombuffer(raw, "u1").reshape(n, -1)
            tail = self.dim % 8
            if tail and (packed[:, -1] >> tail).any():
                raise ValueError("Nonzero padding")
            bits = np.unpackbits(packed, axis=1, count=self.dim, bitorder="little")
            x = (bits.astype("f") * 2 - 1) / np.float32(self.dim**0.5)
        else:
            x = np.frombuffer(raw, "<f2").reshape(n, self.dim).astype(np.float32)
        validate(x, self.dim, "float32")
        return x
