"""Hardware-independent protocol tests. Temporary examples never enter the run set."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from experiments.report import memory
from experiments.suite import jobs
from hardware import protocol, validate


class ProtocolTests(unittest.TestCase):
    def test_schedules_and_balance(self):
        plan=protocol.schedule()
        self.assertEqual(plan, protocol.schedule())
        self.assertEqual(len(plan), 124)
        self.assertEqual(plan[0], ("pilot",0,protocol.PILOT))
        for stage in ("E1","E2","E3","E4"):
            self.assertEqual([c for s,b,c in plan if s==stage], list(jobs(stage)))
        for block in range(1,5):
            cfgs=[c for s,b,c in plan if s=="E5" and b==block]
            self.assertCountEqual([c for c in cfgs if c["mode"]!="ingest_low"],list(jobs("E5")))
            slow=[c for c in cfgs if c["mode"]=="ingest_low"]
            self.assertEqual(len(slow),4)
            self.assertTrue(all(c["nq"]==0 and c["nadd"]==5 and c["add_ms"]==1200 for c in slow))
        for mode in ("ingest_low","ingest","query","low","high"):
            seq=[c["label"] for s,b,c in plan if s=="E5" and c["mode"]==mode]
            for pos in range(4):
                self.assertEqual(len(set(seq[pos::4])),4)

    def test_input_digest_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(protocol,"ROOT",Path(tmp)):
            root=Path(tmp)
            p=root/"matrix"
            p.write_bytes(b"first")
            protocol.write(root/"inputs.json", {"matrix":protocol.digest(p)})
            self.assertEqual(protocol.verified_inputs(),protocol.digest(root/"inputs.json"))
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Input mismatch"):
                protocol.verified_inputs()

    def test_missing_nvml_is_unknown(self):
        m=dict(rss_bytes=8,process_peak_rss_bytes=10,peak_reserved_bytes=15,peak_allocated_bytes=11)
        self.assertIsNone(memory(m)["nvml_process_bytes"])
        del m["peak_reserved_bytes"]
        with self.assertRaises(KeyError):
            memory(m)

    def test_drift_in_frozen_rankings_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            hits=[[str(i),10-i] for i in range(10)]
            row=dict(id="1",method="fp16",metrics={"mrr":1.},hits=hits)
            run=dict(b0_changed=[],queries=1,methods={"fp16":{"mrr":1.}})
            path=Path(tmp)/"prior"
            path.write_text(json.dumps(row)+"\n")
            def check():
                return validate.accuracy({"name":"arxivqa"},run,[row],path)
            self.assertEqual(check(),0)
            hits[0][1]+=0.00001
            self.assertGreater(check(),0)
            hits[0][1]+=0.001
            with self.assertRaises(ValueError):
                check()
            hits[0]=["11",10]
            with self.assertRaises(ValueError):
                check()

    def test_pairing_and_missing_control(self):
        rows=[]
        for stage,b,c in protocol.schedule():
            if stage!="E5":
                continue
            m=c["mode"]
            rows.append(dict(method=c["label"],mode=m,block=b,
                        query_latency_p95=b+(5 if m=="high" else 2 if m=="low" else 0),
                        insert_service_p50=b+(7 if m=="ingest_low" else 0),
                        mean_latency=b,mean_queue=b,mean_encoder_wait=b,
                        queries_done_in_offer=20,peak_query_queue=5,drain_ms=25))
        pairs=validate.paired(rows)
        self.assertEqual(Counter(r["delta_p95"] for r in pairs),{5:16,2:16})
        self.assertTrue(all(r["delta_insert_service_p50"]==-7 for r in pairs if r["mode"]=="low"))
        agg=list(validate.aggregate(pairs))
        self.assertEqual(len(agg),8)
        self.assertTrue(all(r["delta_p95_lo"]==r["delta_p95_hi"] for r in agg))
        with self.assertRaises(ValueError):
            validate.paired(rows[:-1])

    def test_untrusted_return_is_not_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.zip"
            with ZipFile(path,"w") as z:
                z.writestr("../unauthorized","bad")
                z.writestr("checksums.json","{}")
            with self.assertRaisesRegex(ValueError,"Unlisted"):
                validate.inspect_archive(path)
            self.assertFalse((Path(tmp).parent/"unauthorized").exists())

    def test_comparison_alignment(self):
        def fake(path):
            summary=dict(start=str(path),gpu="Test",platform="WSL2",ac="unknown",
                         controlled_oom=0,cpu_rank_disagreements=0)
            return summary,{"test":[{"a":1}]}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(validate,"inspect_archive",side_effect=fake):
            with mock.patch.object(validate,"comparable",side_effect=[
                [(("E3","task/a","ms"),8)],[(("E3","task/a","ms"),5)]]):
                rows=validate.compare(["left","right"],Path(tmp)/"out")
                self.assertEqual(rows[0]["D2_minus_D1"],-3)
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                validate.compare(["left","left"],Path(tmp)/"bad")
            with mock.patch.object(validate,"comparable",side_effect=[
                [(("E3","task/a","ms"),8)],[(("E3","task/b","ms"),5)]]):
                with self.assertRaisesRegex(ValueError,"Unmatched"):
                    validate.compare(["left","right"],Path(tmp)/"bad")

    def test_native_mains_unavailable_or_offline(self):
        from hardware import power
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with mock.patch.object(power, "Path", return_value=root):
                self.assertIsNone(power.native_ac())
                supply=root/"AC"
                supply.mkdir()
                (supply/"type").write_text("Mains\n")
                (supply/"online").write_text("0\n")
                self.assertIs(power.native_ac(),False)
                (supply/"online").write_text("1\n")
                self.assertIs(power.native_ac(),True)

    def test_windows_mains_optional(self):
        from hardware import power
        with mock.patch.object(power.platform,"release",return_value="test-microsoft-wsl2"):
            with mock.patch.object(power.subprocess,"Popen",side_effect=FileNotFoundError):
                with power.monitor() as probe:
                    self.assertIsNone(probe())
            child=mock.Mock()
            child.poll.return_value=None
            child.stdout.readline.side_effect=[b"Online\r\n", b"Offline\r\n", b"Unknown\r\n"]
            with mock.patch.object(power.subprocess,"Popen",return_value=child), \
                 mock.patch.object(power.select,"select",return_value=([child.stdout],[],[])):
                with power.monitor() as probe:
                    self.assertTrue(probe())
                    self.assertIs(probe(),False)
                    self.assertIsNone(probe())
                child.wait.assert_called_once()

    def test_interruption_excluded(self):
        for status in ("failed","running"):
            with self.assertRaisesRegex(ValueError,"incomplete"):
                validate.verify(lambda key: json.dumps({"status":status}).encode())

    def test_checksums_and_pilot_exclusion(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            for i,bad in enumerate((False,True)):
                path=Path(tmp)/f"result-{i}.zip"
                record=b'{"status":"pilot"}'
                with ZipFile(path,"w") as z:
                    z.writestr("validation.json",record)
                    expected=hashlib.sha256(record).hexdigest()
                    z.writestr("checksums.json",json.dumps({"validation.json": "0"*64 if bad else expected}))
                with self.assertRaisesRegex(ValueError,"checksum" if bad else "full protocol"):
                    validate.inspect_archive(path)

    def test_dependencies_locked(self):
        pins=(protocol.ROOT/"hardware/requirements.lock").read_text().splitlines()
        wheels=(protocol.ROOT/"hardware/wheels.txt").read_text().splitlines()
        for pin,wheel in zip(pins,wheels,strict=True):
            name,version=pin.split("==")
            if name in ("torch","torchvision"):
                self.assertTrue(wheel.startswith(name+" @ https://download-r2.pytorch.org/whl/cu126/"))
                self.assertIn(version.replace("+","%2B")+"-cp312-cp312",wheel)
            else:
                self.assertTrue(wheel.startswith(pin+" "))
            self.assertRegex(wheel,r" --hash=sha256:[a-f0-9]{64}$")
