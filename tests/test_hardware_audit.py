"""Synthetic cases only, isolated from the research archives."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from hardware import audit, collect_4050 as collector, supplement


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.gold = [[str(i),float(10-i)] for i in range(1,9)] + [['9',0.10000002],['10',0.1]]
        self.returned = self.gold[:8] + [['10',0.10000002],['9',0.1]]
        self.truth = dict(self.gold, **{'11':0.099})
        self.rel = {'1':1}

    def check(self):
        return audit.guard(self.gold,self.returned,self.truth,self.rel,5e-8)

    def test_near_tie_keeps_observed_order(self):
        self.assertEqual(self.check(),('9','10'))
        self.assertEqual(self.returned[-1][0],'9')

    def test_relevant_move_with_same_first_hit_fails(self):
        self.rel['9'] = 1
        with self.assertRaisesRegex(ValueError,'Relevant'):
            self.check()

    def test_boundary_uncertainty_fails(self):
        self.truth['11'] = 0.09999999
        with self.assertRaisesRegex(ValueError,'boundary'):
            self.check()

    def test_per_id_drift_inside_old_absolute_tolerance_fails(self):
        self.returned[-2][1] += 1e-6
        with self.assertRaisesRegex(ValueError,'calibration'):
            self.check()

    def test_nonadjacent_and_duplicate_fail(self):
        self.returned = self.gold[:7]+[['10',2.],self.gold[-2],['8',0.1]]
        with self.assertRaisesRegex(ValueError,'Nonadjacent'):
            self.check()
        self.returned[-1][0] = '9'
        with self.assertRaisesRegex(ValueError,'Invalid top'):
            self.check()

    def test_changed_membership_or_stored_metric_fails(self):
        scores = audit.metrics(list(dict(self.gold)),self.rel,True)
        row = dict(method='int8',id='0',metrics=scores,hits=self.gold)
        with self.assertRaisesRegex(ValueError,'membership'):
            audit.compare_row(dict(row,hits=self.gold[:-1]+[['11',0.1]]),row,self.rel,True)
        with self.assertRaisesRegex(ValueError,'Metric drift'):
            audit.compare_row(dict(row,metrics={**scores,'mrr@10':0.}),row,self.rel,True)

    def test_metadata_only_round_trip_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'trials'/collector.TRIAL
            folder.mkdir(parents=True)
            for name in ('plan.json','session.json','telemetry.jsonl'):
                (folder/name).write_bytes(b'{}')
            run = dict(gpu='synthetic',packages={'test':'1'},status='passed',private='omit')
            for i in range(124):
                job = folder/f'{i:03}'
                job.mkdir()
                (job/'run.json').write_text(json.dumps(run))
                (job/'raw.jsonl').write_bytes(b'{}')
            key,_ = collector.collect(folder)
            with patch.object(Path,'cwd',return_value=root), patch('builtins.print'):
                with self.assertRaisesRegex(ValueError,'differs'):
                    collector.main()
                with patch.object(collector,'PROJECTION',key):
                    collector.main()
                    with self.assertRaises(FileExistsError):
                        collector.main()
                    result = next((root/'exports').glob('*.zip'))
                    with ZipFile(root/'mock.zip','x') as z:
                        for i in range(124):
                            z.writestr(f'{i:03}/run.json',collector.redacted(run))
                    with ZipFile(root/'mock.zip') as z:
                        bound = supplement.bind(z,result)
                        self.assertNotIn('private',bound['000/run.json'])
                    with ZipFile(root/'different.zip','x') as z:
                        z.writestr('000/run.json',b'{}')
                    with ZipFile(root/'different.zip') as z:
                        with self.assertRaisesRegex(ValueError,'Unmatched'):
                            supplement.bind(z,result)
                    (folder/'003/raw.jsonl').write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError,'differs'):
                        collector.main()

    def test_workload_descriptors_must_match(self):
        from io import BytesIO
        key = '004/run.json'
        cfg = dict(source={'revision':'one'},query_block=512)
        with ZipFile(BytesIO(),'w') as z:
            z.writestr(key,json.dumps(cfg))
            supplement.check_sources({key:cfg},z)
            for changed in (dict(cfg,source={'revision':'two'}),dict(source=cfg['source'])):
                with self.assertRaisesRegex(ValueError,'Different'):
                    supplement.check_sources({key:changed},z)
