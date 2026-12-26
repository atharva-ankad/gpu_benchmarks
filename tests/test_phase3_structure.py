import unittest

import numpy as np

from compression import structure


class Selection(unittest.TestCase):
    def test_random(self):
        x = np.eye(41, dtype="f2")

        def sample(k=21, key="7", seed=42):
            return structure.random_rows(x, k, key, seed).argmax(axis=1)

        np.testing.assert_array_equal(sample(), sample())
        self.assertTrue((np.diff(sample()) > 0).all())
        self.assertEqual(len(sample()), 21)
        self.assertTrue(set(sample(6)) < set(sample(11)) < set(sample()))
        self.assertFalse(np.array_equal(sample(), sample(seed=3)))
        self.assertFalse(np.array_equal(sample(), sample(key="8")))

    def test_diversity(self):
        x = np.array([[1, 0], [2, 0], [1, 0], [-1, 0], [0, 1]], dtype="f2")
        np.testing.assert_array_equal(structure.diverse_rows(x, 2), x[[0, 3]])
        np.testing.assert_array_equal(structure.diverse_rows(x, 3), x[[0, 3, 4]])
        same = np.array([[1, 0], [2, 0], [3, 0]], dtype="f2")
        np.testing.assert_array_equal(structure.diverse_rows(same, 2), same[:2])
        x = np.random.default_rng(12).normal(size=(17, 5)).astype("f2")
        unit = x.astype(float) / np.linalg.norm(x.astype(float), axis=1, keepdims=True)
        sims = unit @ unit.T
        chosen = [int(np.argmax(sims.mean(axis=1)))]
        for _ in range(8):
            chosen.append(
                min(
                    (i for i in range(len(x)) if i not in chosen),
                    key=lambda i: max(sims[i, chosen]),
                )
            )
        np.testing.assert_array_equal(structure.diverse_rows(x, 9), x[sorted(chosen)])

    def test_prune_budget(self):
        from compression.codec import Codec

        for n in (1, 2, 3, 16, 29):
            x = np.eye(n, dtype="f2")
            for method in ("random", "diverse"):
                for f in (2, 4, 8):
                    c = Codec(method, n, f)
                    result = c.decode(c.encode("1", x))
                    self.assertEqual(len(result), int(np.ceil(n / f)))
                    self.assertTrue(np.all(np.diff(result.argmax(axis=1)) > 0))
        for args in (("random", 2, 0), ("int8", 128, 2), ("diverse", 128, 3)):
            with self.assertRaises(ValueError):
                Codec(*args)


class Reduction(unittest.TestCase):
    def test_pool(self):
        x = np.array([[1, 0], [-1, 0], [1, 0], [0, 1], [0, 1]], dtype="f2")
        result = structure.pool(x, 2)
        np.testing.assert_allclose(result, [[1, 0], [1 / np.sqrt(5), 2 / np.sqrt(5)]], atol=0.0005)
        self.assertEqual(result.dtype, np.float16)
        np.testing.assert_array_equal(structure.pool(x[:1], 1), x[:1])

    def test_merge(self):
        x = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], "f2")
        np.testing.assert_array_equal(structure.merge(x, 2), np.eye(2))
        np.testing.assert_array_equal(
            structure.merge(np.array([[1, 0], [-1, 0]], "f2"), 1), [[-1, 0]]
        )
        x = np.array([[0, 1], [1, 0], [1, 0], [1, 0]], "f2")
        np.testing.assert_allclose(
            structure.merge(x, 2), [[2 / np.sqrt(5), 1 / np.sqrt(5)], [1, 0]], atol=0.0005
        )

    def test_representatives(self):
        from compression.codec import Codec

        for n in (1, 9, 133):
            x = np.random.default_rng(3).normal(size=(n, 128)).astype("f2")
            before = x.copy()
            for method in ("pool", "merge"):
                for f in (2, 4, 8):
                    c = Codec(method, 128, f)
                    raw = c.encode("2", x)
                    self.assertEqual(raw, c.encode("2", x))
                    result = c.decode(raw)
                    self.assertEqual(len(result), int(np.ceil(n / f)))
                    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=0.0005)
                    np.testing.assert_array_equal(x, before)
