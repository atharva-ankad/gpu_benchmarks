import unittest

import numpy as np

from compression.codec import Codec


class Quantization(unittest.TestCase):
    def test_fp16(self):
        x = np.array([[1, -2, 0], [0, 3, 4]], np.float16)
        c = Codec("fp16", 3)
        self.assertEqual(c.encode("1", x), x.tobytes())
        np.testing.assert_array_equal(c.decode(x.tobytes()), x)
        for bad in [
            x.astype("f"),
            x[:0],
            x[:, :2],
            x * 0,
            np.full_like(x, np.nan),
            np.full_like(x, np.inf),
        ]:
            with self.assertRaises(ValueError):
                c.encode("1", bad)

    def test_int8(self):
        for d in (3, 128, 768):
            x = np.random.default_rng(4).standard_normal((11, d)).astype("f2")
            x[0] = np.nextafter(np.float16(0), np.float16(1))
            x[-1] = [-65504, 0, 65504] + [1] * (d - 3)
            c = Codec("int8", d)
            data = c.encode("4", x)
            self.assertEqual(len(data), x.size + 4 * len(x))
            q = np.frombuffer(data, "i1", x.size).reshape(x.shape)
            np.testing.assert_array_equal(q[-1, :3], [-127, 0, 127])
            a = x.astype("f")
            self.assertTrue(
                np.all(
                    np.abs(c.decode(data) - a)
                    <= np.max(abs(a), axis=1, keepdims=True) * (0.5 / 127 + 1e-6)
                )
            )
        for raw in (b"", b"1", bytes(7), b"\x80\x01\x01" + np.float32(1).tobytes()):
            with self.assertRaises(ValueError):
                Codec("int8", 3).decode(raw)

    def test_binary(self):
        known = np.array([[1, -1, -0.0, -1, 1, 1, -1, 1, 1]], np.float16)
        c = Codec("binary", 9)
        self.assertEqual(c.encode("0", known), bytes([0b10110101, 1]))
        with self.assertRaisesRegex(ValueError, "padding"):
            c.decode(bytes([1, 2]))
        for d in [1, 7, 8, 9, 128, 768]:
            x = np.random.default_rng(51).normal(size=(6, d)).astype("f2")
            x[0] = -1
            c = Codec("binary", d)
            data = c.encode("0", x)
            self.assertEqual(len(data), 6 * ((d + 7) // 8))
            y = c.decode(data)
            np.testing.assert_array_equal(y > 0, x >= 0)
            np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1, atol=1e-6)
