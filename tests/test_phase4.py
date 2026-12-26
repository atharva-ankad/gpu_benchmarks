import unittest

import numpy as np

from compression.codec import Codec
from experiments.accuracy import rank
from experiments.live import Timed


class ExperimentTests(unittest.TestCase):
    def test_pilot_wrapper(self):
        codec = Timed(Codec("int8", 3))
        raw = codec.encode("0", np.ones((1, 3), "f2"))
        np.testing.assert_allclose(codec.decode(raw), [[1, 1, 1]])
        self.assertEqual(codec.payload, 7)

    def test_ranking(self):
        rng = np.random.default_rng(42)
        for photos in (True, False):

            def inputs(n, photos=photos):
                return [
                    (str(i), rng.normal(size=(1 if photos else i % 7 + 1, 8)).astype("f2"))
                    for i in range(n)
                ]

            docs, qs = inputs(66), inputs(34)
            out = rank(iter(docs), qs, photos, "cpu")
            for q, x in qs:
                x = x.astype(float)
                ref = []
                for k, y in docs:
                    y = y.astype(float)
                    score = (x @ y.T).max(1).sum()
                    if photos:
                        score /= np.linalg.norm(x) * np.linalg.norm(y)
                    ref.append((k, score))
                expected = sorted(ref, key=lambda v: -v[1])[:10]
                self.assertEqual(list(dict(expected)), list(dict(out[q])))
                np.testing.assert_allclose(
                    list(dict(expected).values()), list(dict(out[q]).values()), atol=1e-5
                )

    def test_packed_gpu_layout_on_cpu(self):
        import torch

        from experiments.capacity import resident_search, unpack

        rng = np.random.default_rng(7)
        for d in [128, 768]:
            for label in ["fp16", "int8", "binary"]:
                codec = Codec(label, d)
                arrays = [
                    rng.normal(size=(1 if d == 768 else i + 1, d)).astype("f2") for i in range(12)
                ]
                q = arrays[0]
                data = bytearray()
                ends = []
                refs = []
                for i, x in enumerate(arrays):
                    raw = codec.encode(str(i), x)
                    data.extend(raw)
                    ends.append(len(data))
                    y = codec.decode(raw)
                    np.testing.assert_allclose(
                        unpack(torch.from_numpy(np.frombuffer(raw, "u1").copy()), codec).numpy(),
                        y,
                        atol=1e-6,
                    )
                    a = q.astype(float)
                    v = (a @ y.T).max()
                    if d == 768:
                        v /= np.linalg.norm(a) * np.linalg.norm(y)
                    refs.append((str(i), v))
                hits = resident_search(
                    torch.frombuffer(data, dtype=torch.uint8), ends, q, codec, d == 768
                )
                self.assertEqual(
                    list(dict(hits)), list(dict(sorted(refs, key=lambda x: -x[1])[:10]))
                )

    def test_workload_controls(self):
        from experiments.suite import jobs

        for name in ("E3", "E4"):
            configs = list(jobs(name))
            self.assertEqual(len(configs), 10)
            for dataset in ("arxivqa", "flickr30k"):
                self.assertEqual(
                    len(
                        {
                            tuple((k, v) for k, v in c.items() if k != "label")
                            for c in configs
                            if c["name"] == dataset
                        }
                    ),
                    1,
                )
        workloads = list(jobs("E5"))
        self.assertEqual(len(workloads), 16)
        for mode in ("query", "ingest", "low", "high"):
            rows = [dict(c) for c in workloads if c["mode"] == mode]
            self.assertEqual({c.pop("label") for c in rows}, {"int8", "binary", "fp16", "merge-4"})
            self.assertTrue(all(x == rows[0] for x in rows))

    def test_backlog(self):
        from experiments.report import backlog

        def peak(starts):
            return backlog([dict(scheduled=i * 10, begin=s) for i, s in enumerate(starts)])

        self.assertEqual(peak([]), 0)
        self.assertEqual(peak([2, 12, 22]), 0)
        self.assertEqual(peak([0, 40, 70, 100]), 2)

    def test_signed_losses(self):
        from experiments.report import accuracy

        d = dict(
            methods={"fp16": {"test": 0.5}, "a": {"test": 0.75}, "b": {"test": 0.0}},
            queries=2,
            b0_changed=[],
        )
        rows = [
            dict(id=k, method=m, metrics=v) for m, v in d["methods"].items() for k in ("x", "y")
        ]
        out = list(accuracy({}, dict(name="docvqa"), d, rows))
        self.assertEqual(out[1]["loss_pp"], -25.0)
        self.assertEqual(out[1]["relative_loss_pct"], -50.0)
        self.assertEqual(out[2]["relative_loss_pct"], 100.0)
        with self.assertRaises(ValueError):
            list(accuracy({}, dict(name="docvqa"), d, rows[:-1]))

    def test_reject_truncated_suite(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from experiments.report import trials

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text('{"jobs":[{}],"exit_codes":[]}')
            with self.assertRaises(ValueError):
                list(trials(root))
