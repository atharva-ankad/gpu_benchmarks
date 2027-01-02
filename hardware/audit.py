"""Read-only retrospective audit of the three Phase 7A.1 returns.

This is intentionally separate from hardware.validate. It never grants a
validated label or writes into a session, transfer package or original ZIP.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from baseline.store import Shards
from compression.index import Index
from experiments.report import backlog, percentiles
from . import collect_4050 as sidecar
from . import validate as strict
from .protocol import ROOT, TAG, digest, read, schedule
from .validate import require

BENCH = ROOT / 'transfer/bench'
P2 = BENCH / 'artifacts/phase2'
FILES = {
    '2050': ('bench/exports/NVIDIA-GeForce-RTX-2050-20261227T074629027545Z-validated.zip',
             '567dc409e37a8b80e824fa0e2ab4404aac164681ef3cb92324f686fb55023da4'),
    '3050': ('NVIDIA-GeForce-RTX-3050-6GB-Laptop-GPU-20270101T171108470422Z-validated.zip',
             'e3e649b560f0c2158e7d8d2424df3ccad251d5ca4daff0c8a43d51463778510c'),
    '4050-reported': ('trial-20270102T035049224205Z-failed.zip',
                      '896400c33cc3ca02c80d9a701c3c5483482fe1a308ae92b602a17828ad8d2148')
}


def archive(label):
    filename, expected = FILES[label]
    path = ROOT / 'transfer' / filename
    require(digest(path) == expected, 'Archive changed: ' + filename)
    return path


def sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def read_job(z, i):
    return [strict.checked_json(s) for s in z.read(f'{i:03}/raw.jsonl').splitlines()]


def evidence(z, label, plan):
    names = z.namelist()
    sums = json.loads(z.read('checksums.json'))
    require(len(names) == len(set(names)) and set(names) == set(sums) | {'checksums.json'},
            'Unexpected ZIP inventory')
    for key, value in sums.items():
        require(sha(z.read(key)) == value, 'Bad hash ' + key)
    session = json.loads(z.read('session.json'))
    record = json.loads(z.read('validation.json'))
    if label=='4050-reported':
        require(record['status']=='failed' and record['summary']=={'failure':'ValueError'} and
                sidecar.fingerprint({k:v for k,v in sums.items() if k!='validation.json'})
                ==sidecar.PROJECTION, 'Unexpected failed export')
    require(session['status'] == 'complete' and not session['pilot_only'] and
            session['inputs'] == digest(BENCH / 'inputs.json') and
            session['code'] == read(BENCH / 'code.json') and
            record['validator'] == digest(BENCH / 'hardware/validate.py'), 'Wrong provenance')
    require(json.loads(z.read('plan.json')) == plan and len(session['results']) == len(plan) == 124,
            'Plan mismatch')
    conditions = []
    for i, (stage, block, config) in enumerate(plan):
        result = session['results'][i]
        run = json.loads(z.read(f'{i:03}/run.json'))
        require(result['job'] == i and result['exit'] == 0 and result['seconds'] > 0 and
                run['config'] == dict(job=stage, **config) and run['block'] == block and
                run['status'] == 'passed' and run.get('failure') is None, f'Incomplete {i}')
        for k in ('before', 'after'):
            strict.memory(run[k])
            conditions.append(run[k])
    require(not any(s.get('ac_online') is False for s in conditions), 'Power loss')
    samples = [strict.checked_json(s) for s in z.read('telemetry.jsonl').splitlines()]
    require({s['job'] for s in samples} == set(range(len(plan))) and
            all(0 <= s['seconds'] <= session['results'][s['job']]['seconds'] and
                s['ac_online'] is True for s in samples), 'AC or sample gap')
    return dict(file=FILES[label][0], sha256=FILES[label][1], checksummed_entries=len(sums),
                original_status=record['status'], jobs=len(plan), ac_samples=len(samples),
                recorded_gpu=json.loads(z.read('000/run.json')).get('gpu'),
                max_sampled_temp_c=max(s['temperature_c'] for s in samples+conditions if s.get('temperature_c')))


def judgments(cfg):
    qrels = read(P2 / cfg['name'] / 'qrels.json')
    if cfg['kind'] == 'queries':
        rev = defaultdict(dict)
        for caption, images in qrels.items():
            for image, grade in images.items():
                rev[image][caption] = grade
        return rev
    return qrels


def metrics(order, rel, photo):
    """Independent computation using official split labels, not stored metric fields."""
    ranks = [i for i, k in enumerate(order, 1) if rel.get(k, 0) > 0]
    rr = 1.0 / ranks[0] if ranks else 0.0
    if photo:
        return {'mrr@10': rr, **{f'recall@{k}': float(bool(ranks) and ranks[0] <= k)
                                  for k in (1, 5, 10)}}
    def dcg(vals):
        return sum(g/math.log2(i+2) for i, g in enumerate(vals[:5]))
    total = sum(g > 0 for g in rel.values())
    return {'mrr@10': rr, 'ndcg@5': dcg([rel.get(k, 0) for k in order])/dcg(sorted(rel.values(), reverse=True)),
            **{f'recall@{k}': sum(i <= k for i in ranks)/total for k in (1, 5)}}


def compare_row(row, ref, rel, photo):
    for r in (row, ref):
        strict.hits(r['hits'])
    require((row['method'], row['id']) == (ref['method'], ref['id']), 'Row identity')
    a, b = dict(ref['hits']), dict(row['hits'])
    require(a.keys() == b.keys(), 'Different top-ten membership')
    computed = metrics(list(b), rel, photo)
    require(computed == row['metrics'] == ref['metrics'] == metrics(list(a), rel, photo),
            'Metric drift or incorrect stored metric')
    delta = max(abs(a[k]-b[k]) for k in a)
    require(delta <= (1e-5 if photo else 1e-4), 'Per-ID score drift')
    return delta, computed, [i+1 for i,(x,y) in enumerate(zip(a,b,strict=True)) if x != y]


def e1(z, label, plan, refs, tables):
    mismatches = []
    strict_failures = []
    count = checks = 0
    worst = 0.
    for i,(stage,_,cfg) in enumerate(plan):
        if stage != 'E1':
            continue
        j, control = strict.reference(refs, stage, cfg)
        path = BENCH / 'results/phase4' / refs['suite'] / f'{j:03}' / 'raw.jsonl'
        photo = cfg['name']=='flickr30k'
        labels = judgments(cfg)
        grouped = defaultdict(dict)
        rows = read_job(z,i)
        prior = BENCH/'results/phase2'/cfg['name']
        baseline = read(next(prior.glob('B0-comparison-*.json')))['runs'][0]
        saved = read(prior/baseline/('reverse_rankings.json' if cfg['kind']=='queries' else 'rankings.json'))
        changed = [r['id'] for r in rows if r['method']=='fp16'
                   and list(dict(r['hits']))!=list(dict(saved[r['id']]))]
        require(not changed, 'Baseline order changed')
        with path.open() as f:
            for r,line in zip(rows, f, strict=True):
                ref = json.loads(line)
                method, qid = r['method'], r['id']
                require(qid not in grouped[method], 'Repeated query')
                delta, values, moves = compare_row(r, ref, labels[qid], photo)
                count += 1
                checks += len(values)
                worst = max(worst, delta)
                if moves:
                    mismatches.append(dict(job=i, task=cfg, method=method, query=qid,
                        ranks=moves, relevance=labels[qid], expected=ref['hits'],
                        observed=r['hits'], metrics=values))
                grouped[method][qid] = (values, delta, bool(moves))
        require(grouped.keys() == control['methods'].keys(), 'Method coverage')
        aggregates = {}
        for method,items in sorted(grouped.items()):
            require(items.keys() == labels.keys(), 'Query coverage')
            target = control['methods'][method]
            means = {key:math.fsum(v[0][key] for v in items.values())/len(items) for key in target}
            require(means == target, 'Aggregate change')
            aggregates[method] = means
            tables['E1'].append(dict(source=label, task=cfg['name'], kind=cfg['kind'], method=method,
                rows=len(items), ordered_mismatches=sum(v[2] for v in items.values()),
                max_abs_score_delta_by_id=max(v[1] for v in items.values()),
                **{k:means.get(k) for k in ('ndcg@5','recall@1','recall@5','recall@10','mrr@10')}))
        # Replay only the original accuracy predicate on independently derived inputs.
        derived = dict(b0_changed=changed,methods=aggregates,queries=len(labels))
        try:
            strict.accuracy(cfg,derived,rows,path)
        except ValueError as exc:
            require(any(c['job']==i and str(exc)==
                    f"E1 rank or score drift at {cfg['name']} {c['method']} query {c['query']}"
                    for c in mismatches), 'Unexplained strict rejection')
            strict_failures.append(dict(job=i,error=str(exc)))
    require(count == 39675, 'Incomplete E1')
    return dict(rows=count, exact_order=count-len(mismatches), identical_sets=count,
                metric_fields_checked=checks, changed_metric_fields=0,
                max_score_delta_by_id=worst, inversions=mismatches,
                replayed_accuracy_rejections=strict_failures)


def guard(ref, observed, truth, relevant, bound):
    """Secondary test only. No pairwise chaining or changes to the scored rankings."""
    for pairs in (ref, observed):
        strict.hits(pairs)
    a,b = dict(ref),dict(observed)
    require(a.keys()==b.keys(), 'Membership drift')
    moved = [k for k,l in zip(a,b,strict=True) if k!=l]
    require(len(moved)==2, 'Only an isolated pair can be adjudicated')
    x,y = moved
    require(list(a).index(y)==list(a).index(x)+1, 'Nonadjacent change')
    require(not any(relevant.get(k,0) for k in moved), 'Relevant item moved')
    require(0 < bound <= 1e-5 and all(abs(a[k]-b[k])<=1e-5 for k in a), 'Per-ID tolerance')
    require(all(abs(s[k]-truth[k])<=bound for s in (a,b) for k in a), 'Outside calibration')
    require(max(abs(s[x]-s[y]) for s in (a,b,truth))<=2*bound, 'Separated pair')
    order = sorted(truth,key=lambda k:(-truth[k],int(k)))
    require(set(order[:10])==set(a) and set(order[list(a).index(x):list(a).index(y)+1])==set(moved),
            'FP64 set or position changed')
    require(truth[order[9]]-truth[order[10]]>2*bound, 'Uncertain top-ten boundary')
    return x,y


def fp64(case):
    """FP64 cosine of the exact FP16 query and actual decoded INT8 candidates."""
    require(case['task']=={'kind':'pages','name':'flickr30k'} and case['method']=='int8',
            'No matching calibration for this task')
    qid = case['query']
    folder = P2 / 'flickr30k/full-cuda/queries'
    meta = read(folder / 'index.json')
    qs = {k:x[0].astype('d') for k,x in Shards(folder,meta['ids'],meta['config']).read()}
    gallery = Index(BENCH / 'artifacts/phase3' / TAG / 'flickr30k/pages/int8').snapshot()
    xs = {k:x[0].astype('d') for k,x in gallery.read()}
    require(len(qs)==5000 and len(xs)==1000, 'Unexpected Flickr30k dimensions')
    for m in (qs,xs):
        for x in m.values():
            x /= np.linalg.norm(x)
    # Measure the numerical envelope on unaffected control rows only.
    errors = {}
    scores = {}
    for label in FILES:
        with ZipFile(archive(label)) as z:
            subset = {r['id']:r['hits'] for r in read_job(z,case['job']) if r['method']==case['method']}
            scores[label] = subset.pop(qid)
            residuals=[abs(v - float(qs[q] @ xs[k])) for q,hits in subset.items() for k,v in hits]
        require(len(residuals)==49990, 'Incomplete calibration')
        errors[label] = dict(n=len(residuals), max=max(residuals), p99=float(np.percentile(residuals,99)))
        if label=='4050-reported':
            held_residuals = residuals
    # The failed return is an out-of-sample diagnostic only. Never expand B with its scores.
    held_out = errors.pop('4050-reported')
    bound = min(1e-5,max(x['max'] for x in errors.values()))
    held_out['above_bound'] = sum(err>bound for err in held_residuals)
    truth = {k:float(qs[qid] @ x) for k,x in xs.items()}
    top = sorted(truth,key=lambda k:(-truth[k],int(k)))
    x,y = guard(case['expected'], case['observed'], truth, case['relevance'], bound)
    a,b = dict(case['expected']), dict(case['observed'])
    case.update(calibration=errors, empirical_bound=bound, fp64_order=[[k,truth[k]] for k in top[:11]],
                held_out_other_rows=held_out, control_3050=scores['3050'],
                max_top10_error=max(abs(scores[k]-truth[k]) for k in a for scores in (a,b)),
                fp64_gap=truth[x]-truth[y], boundary_gap=truth[top[9]]-truth[top[10]],
                original_gap=a[x]-a[y], returned_gap=b[y]-b[x],
                fp32_spacing=float(np.spacing(np.float32(a[x]))),
                max_pair_error=max(abs(scores[k]-truth[k]) for k in (x,y) for scores in (a,b)),
                retrospective_guard='consistent with numerical near-tie')


def timeline(info, cfg, rows, gold):
    name = cfg.get('name', 'arxivqa')
    corpus = read(P2 / name / 'corpus.json')
    ids = sorted(corpus, key=lambda k: corpus[k]['row'])
    qs = [r for r in rows if r['action']=='query']
    adds = [r for r in rows if r['action']=='insert']
    require(len(qs)+len(adds)==len(rows) and len(qs)==cfg['nq'] and len(adds)==cfg['nadd'],
            'Dropped or unknown action')
    for group, key, interval in ((qs,'query_ids','q_ms'), (adds,'incoming_ids','add_ms')):
        require([r['id'] for r in group]==gold[key], 'Different workload')
        end = 0
        for i,r in enumerate(group):
            require(r['scheduled']==i*cfg[interval] and r['begin']>=end and
                    strict.close(r['begin']-r['scheduled'],r['queue']) and
                    strict.close(r['end']-r['begin'],r['service']) and
                    strict.close(r['end']-r['scheduled'],r['latency']) and
                    strict.close(r['queue']+r['service'],r['latency']) and
                    r['count']==cfg['initial']+r['version']-gold['base_version'], 'Event timeline')
            end = r['end']
    for i,a in enumerate(adds,1):
        require(a['version']==gold['base_version']+i and a['segment_bytes']>a['payload']>0
                and a['id']==ids[a['count']-1], 'Append sequence')
    for q in qs:
        strict.hits(q['hits'])
        require(set(dict(q['hits']))<=set(ids[:q['count']]) and
                sum(a['end']<=q['begin'] for a in adds)<=q['version']-gold['base_version']
                <=sum(a['begin']<=q['end'] for a in adds), 'Snapshot visibility')
    duration = max(r['end'] for r in rows)
    return dict(**info,task=name,mode=cfg['mode'],queries=len(qs),inserts=len(adds),
                duration=duration,qps=1000*len(qs)/duration,ips=1000*len(adds)/duration,
                peak_query_queue=backlog(qs),
                **{'query_'+k:v for k,v in percentiles(qs,['latency','queue','service']).items()},
                **{'insert_'+k:v for k,v in percentiles(adds,['service','encode','commit']).items()})


def event_tables(z, label, plan, refs, tables):
    """Recover only fields computable from events. No replacement run summaries."""
    counts = Counter()
    diffs = []
    with ZipFile(archive('2050')) as control:
        for i,(stage,block,cfg) in enumerate(plan):
            if stage=='E1':
                continue
            rows = read_job(z,i)
            counts[stage] += len(rows)
            info = dict(source=label,job=i,block=block,method=cfg['label'])
            if stage=='pilot':
                gold = json.loads(control.read('000/run.json'))
            else:
                _, gold = strict.reference(refs,stage,cfg)
            if stage=='E2':
                require([r['items'] for r in rows]==gold['sizes'], 'Prefix sizes')
                for r,old in zip(rows,read_job(control,i),strict=True):
                    strict.hits(r['hits'])
                    for k in ('peak','streamed','resident'):
                        strict.memory(r[k])
                    require(r['passes']==3 and r['payload']==gold['payload_ends'][r['items']-1]
                            and r['resident']['allocated_bytes']>=r['payload'], 'Resident payload')
                    tol = 1e-5 if cfg['track']=='image' else 1e-4
                    require(all(k==j and strict.close(v,w,tol)
                                for (k,v),(j,w) in zip(r['hits'],old['hits'],strict=True)), 'Prefix hits')
                    tables[stage].append(dict(**info,track=cfg['track'],items=r['items'],
                        payload_bytes=r['payload'],resident_allocated_bytes=r['resident']['allocated_bytes'],
                        peak_allocated_bytes=r['peak']['peak_allocated_bytes'],
                        peak_reserved_bytes=r['peak']['peak_reserved_bytes'],
                        process_peak_rss_bytes=r['peak']['process_peak_rss_bytes'],
                        stream_peak_allocated_bytes=r['streamed']['peak_allocated_bytes']))
                continue
            require(all(math.isfinite(v) and v>=-0.001 for r in rows for v in r.values()
                        if type(v) in (int,float)), 'Invalid clock or count')
            if stage=='E3':
                strict.latency(cfg,None,rows)
                require([r['id'] for r in rows]==gold['query_ids']*cfg['repeats'], 'Query order')
                for r in rows:
                    gpu,cpu = dict(r['hits']),dict(r['cpu_hits'])
                    tol = 1e-5 if cfg['name']=='flickr30k' else 1e-4
                    require(gpu.keys()==cpu.keys() and all(strict.close(gpu[k],cpu[k],tol) for k in gpu),
                            'CPU membership or score')
                    if not r['same_ids']:
                        moved=[j for j,k in enumerate(gpu) if k!=list(cpu)[j]]
                        diffs.append(dict(**info,task=cfg['name'],query=r['id'],repeat=r['repeat'],
                            ranks=[j+1 for j in moved],gpu=[r['hits'][j] for j in moved],
                            cpu=[r['cpu_hits'][j] for j in moved]))
                tables[stage].append(dict(**info,task=cfg['name'],requests=len(rows),
                    rank_disagreements=sum(not r['same_ids'] for r in rows),
                    **percentiles(rows,['latency','score','encode','cpu_score'])))
            else:
                tables[stage].append(timeline(info,cfg,rows,gold))
    return dict(raw_events=dict(counts), cpu_gpu_order_differences=diffs)


def crosscheck(z, local):
    """Every overlapping value must reproduce the official control CSVs."""
    n = 0
    for stage,rows in local.items():
        if stage=='pilot':
            continue
        official = csv.DictReader(z.read(f'tables/{stage}.csv').decode().splitlines())
        for r,target in zip(rows,official,strict=True):
            for k,v in r.items():
                if k in ('source','ordered_mismatches','max_abs_score_delta_by_id'):
                    continue
                key = 'queries' if k=='rows' else k
                value = target[key]
                require((str(v if v is not None else '')==value) or
                        (isinstance(v,float) and math.isclose(v,float(value),rel_tol=1e-12,abs_tol=1e-12)),
                        f'CSV mismatch {stage} {key}: {v} vs {value}')
                n += 1
    return n


def audit(supplement=None):
    require(all(digest(ROOT/k)==v for k,v in read(BENCH/'code.json').items()), 'Local code changed')
    subprocess.run([sys.executable,'-B','-m','hardware.validate',str(archive('2050')),
                    str(archive('3050'))],cwd=BENCH,check=True,stdout=subprocess.DEVNULL)
    plan = json.loads(json.dumps(schedule()))
    refs = read(BENCH/'reference.json')
    data = {}
    tables = defaultdict(list)
    for label in FILES:
        local = defaultdict(list)
        with ZipFile(archive(label)) as z:
            result = evidence(z,label,plan)
            print(label, result['original_status'], flush=True)
            result['E1'] = e1(z,label,plan,refs,local)
            for case in result['E1']['inversions']:
                fp64(case)
            result.update(event_tables(z,label,plan,refs,local))
            if result['original_status']=='validated':
                result['csv_values_crosschecked'] = crosscheck(z,local)
            else:
                result['limitations'] = ('Failed export. Device label supplied by owner. '
                    'Raw-event subset only. Missing provenance, native and controlled probes, '
                    'measured peaks and other run summaries. No validation status change.')
            if supplement and label=='4050-reported':
                from .supplement import bind, check_sources, replay_accuracy, review
                received = digest(supplement)
                records = bind(z,supplement)
                for control in ('2050','3050'):
                    with ZipFile(archive(control)) as validated:
                        check_sources(records,validated)
                identity, extra = review(z,records,BENCH,plan,refs)
                require('4050' in identity['gpu'] and identity['platform']=='WSL2', 'Check device label')
                rejected = replay_accuracy(z,records,BENCH,plan,refs)
                require(rejected==result['E1']['replayed_accuracy_rejections'],
                        'Worker and reconstructed accuracy checks disagree')
                points = [r[k] for r in records.values() for k in ('before','after','measured') if k in r]
                require(not any(p.get('ac_online') is False for p in points), 'Recorded power loss')
                require(received==digest(supplement), 'Supplement changed during review')
                result['limitations'] = ('Original export lacks worker metadata. See supplement for '
                    'recovered identity and measurements. Its separate checksums establish consistency '
                    'with the retained fields. The original strict failure stands.')
                result['supplement'] = dict(sha256=received,identity=identity,
                    matched_jobs=len(records),source_controls=['2050','3050'],
                    worker_accuracy_rejections=rejected,worker_snapshots=len(points),
                    ac_worker_snapshots=sum(p.get('ac_online') is True for p in points),
                    controlled_outcomes=dict(Counter(r['outcome'] for r in extra['limits'])),
                    table_rows={name:len(rows) for name,rows in extra.items()},
                    status='Secondary metadata checks passed. Original strict failure retained.')
                for name,rows in extra.items():
                    tables['supplement_'+name].extend(rows)
            data[label] = result
            for k,v in local.items():
                tables[k].extend(v)
    for label in FILES:
        archive(label)
    return data,tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New directory only')
    parser.add_argument('--supplement',type=Path,help='Optional original WSL metadata export')
    args = parser.parse_args()
    out = args.out
    if out.exists():
        parser.error('Choose a new directory')
    results,tables = audit(args.supplement)
    out.mkdir()
    (out/'summary.json').write_bytes(strict.serialized(results)+b'\n')
    for stage,rows in tables.items():
        with (out/(stage+'.csv')).open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print('Retrospective audit only:',out)


if __name__=='__main__':
    main()
