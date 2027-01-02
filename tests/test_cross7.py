"""Independent checks on the analysis tables. No benchmark jobs."""
import unittest
from statistics import mean
from cross7.analyze import index, summary5
from cross7.common import ROOT, SYSTEMS, rows, lookup
from cross7.contrasts import ratio_diff


class CalculationTests(unittest.TestCase):
    def test_signed_relative_change(self):
        self.assertEqual(ratio_diff(75,100),-25)
        self.assertEqual(ratio_diff(125,100),25)
        with self.assertRaises(ValueError):
            ratio_diff(1,0)

    def test_missing_or_duplicate_blocks_fail(self):
        with self.assertRaises(ValueError):
            index([dict(block=1),dict(block=1)],'block')
        with self.assertRaises(ValueError):
            summary5([],{},'fp16','low')


@unittest.skipUnless((ROOT/'tables/systems.csv').exists(),'Requires combined tables')
class ResultTests(unittest.TestCase):
    def test_strata_and_coverage(self):
        for name,n in {'systems':1,'accuracy':51,'documents':15,'images':3,'E2':99,'E3':10,
                       'E4':10,'E5':80,'paired':32,'concurrency':8,'limits':36,'native':5,
                       'blocks_vs_fp16':9,'live_vs_fp16':8,'components':20}.items():
            r=rows(name)
            self.assertEqual(len(r),3*n)
            for system in SYSTEMS:
                rec=[x for x in r if x['system']==system]
                self.assertEqual(len(rec),n)
                self.assertEqual({x['evidence'] for x in rec},{'secondary' if system=='RTX 4050' else 'strict'})

    def test_identity_and_unweighted_means(self):
        acc=rows('accuracy')
        for x in rows('systems'):
            same=[r for r in acc if r['system']==x['system']]
            self.assertEqual(sum(int(r['rows']) for r in same),39675)
            mismatches=sum(int(r['ordered_mismatches']) for r in same)
            self.assertEqual(mismatches,1 if x['evidence']=='secondary' else 0)
            self.assertEqual(int(x['strict_order']),39675-mismatches)
            self.assertEqual(int(x['changed_metrics']),0)
        for y in rows('documents'):
            r=[float(a['ndcg@5']) for a in acc if a['system']==y['system'] and a['method']==y['method'] and a['ndcg@5']]
            self.assertEqual(len(r),3)
            self.assertAlmostEqual(sum(r)/3,float(y['macro']))

    def test_whole_blocks_and_rate_matching(self):
        e=lookup('E5','method','mode','block')
        for r in rows('concurrency'):
            s,m,mode=r['system'],r['method'],r['mode']
            def vals(key,metric):
                return [float(e[s,m,key,str(i)][metric]) for i in range(1,5)]
            p=vals(mode,'query_latency_p95')
            q=vals('query','query_latency_p95')
            self.assertAlmostEqual(mean(p),float(r['mean_mixed_p95']))
            self.assertAlmostEqual(mean(p)-mean(q),float(r['mean_delta_p95']))
            self.assertEqual(sum(a>b for a,b in zip(p,q)),int(r['positive_blocks']))
            control='ingest_low' if mode=='low' else 'ingest'
            self.assertAlmostEqual(mean(vals(mode,'insert_service_p50'))-mean(vals(control,'insert_service_p50')),
                                   float(r['mean_delta_insert_service_p50']))
        for r in rows('blocks_vs_fp16'):
            changes=[float(r[f'block_{i}_ms']) for i in range(1,5)]
            self.assertEqual(sum(x<0 for x in changes),int(r['lower_p95_blocks']))
            self.assertAlmostEqual(mean(changes),float(r['mean_delta_p95_ms']))

    def test_caps_remain_distinct(self):
        for s in SYSTEMS:
            failed=[(r['track'],r['method'],r['cap_mib'],r['items']) for r in rows('limits')
                    if r['system']==s and r['outcome']=='oom']
            self.assertEqual(failed,[('document','fp16','256','1044')])
            native=[r for r in rows('native') if r['system']==s]
            self.assertTrue(any(r['status']=='skipped_headroom' for r in native))

    def test_latency_contrasts(self):
        t=lookup('E3','task','method')
        for r in rows('live_vs_fp16'):
            s,task,m=r['system'],r['task'],r['method']
            self.assertAlmostEqual(float(t[s,task,m]['latency_p95']),
                (1+float(r['latency_p95_pct'])/100)*float(t[s,task,'fp16']['latency_p95']))
