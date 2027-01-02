"""Phase 7A.1 descriptive analysis. Only reads frozen returns. No GPU operations."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from hardware.audit import ROOT, archive, audit, read_job, require
from hardware.protocol import digest, read

META = ROOT/'transfer/metadata-20270102T035049224205Z.zip'
PIN = '0a5740654ecf7b4fee0b0eaf7f4c1f3eb7d9f231956462eff5f76dde69fd01a8'
SYSTEMS = {'2050':'strict','3050':'strict','4050-reported':'secondary'}
MIB = 2**20


def index(rows,*keys):
    result = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        require(key not in result, f'Duplicate {key}')
        result[key] = r
    return result


def doc_quality(rows):
    pages = {r['task']:float(r['ndcg@5']) for r in rows if r['kind']=='pages' and r['ndcg@5'] is not None}
    require(set(pages)=={'arxivqa','docvqa','infovqa'},'Incomplete document tasks')
    return dict(**pages,macro=mean(pages.values()))


def summary5(rows, paired, method, mode):
    def cell(label):
        cell_rows = [r for r in rows if r['method']==method and r['mode']==label]
        return {int(r['block']):r for r in cell_rows}
    solo, mixed = cell('query'),cell(mode)
    control = cell('ingest' if mode=='high' else 'ingest_low')
    require(set(solo)==set(mixed)==set(control)=={1,2,3,4},'Missing block')
    diffs = []
    for b in range(1,5):
        q,r,a = solo[b],mixed[b],control[b]
        p = paired[method,mode,b]
        for field,x,y in [('delta_p95','query_latency_p95',q),('delta_mean','mean_latency',q),
                          ('delta_queue','mean_queue',q),('delta_encoder_wait','mean_encoder_wait',q),
                          ('delta_insert_service_p50','insert_service_p50',a)]:
            require(math.isclose(float(r[x])-float(y[x]),float(p[field]),abs_tol=1e-9),field)
        require(int(r['queries'])==30 and int(r['inserts'])==5 and
                math.isclose(float(r['qps']),30000/float(r['duration'])), 'E5 timing')
        diffs.append(float(p['delta_p95']))
    vals = [float(r['query_latency_p95']) for r in mixed.values()]
    return dict(min_p95=min(vals),max_p95=max(vals),positive_blocks=sum(d>0 for d in diffs),
                solo_qps=mean(float(r['qps']) for r in solo.values()),
                mixed_qps=mean(float(r['qps']) for r in mixed.values()),
                mixed_ips=mean(float(r['ips']) for r in mixed.values()),
                mixed_insert_p50=mean(float(r['insert_service_p50']) for r in mixed.values()),
                control_insert_p50=mean(float(r['insert_service_p50']) for r in control.values()),
                peak_cuda_mib=mean(float(r['peak_allocated_bytes'])/MIB for r in mixed.values()),
                process_peak_rss_mib=mean(float(r['process_peak_rss_bytes'])/MIB for r in mixed.values()))


def write_tables(path, tables):
    path.mkdir(parents=True,exist_ok=False)
    for key,rows in tables.items():
        with (path/(key+'.csv')).open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def analyze():
    require(digest(META)==PIN,'Unexpected metadata archive')
    evidence, raw = audit(META)
    require(evidence==read(ROOT/'phase7a1_supplement_review/summary.json'),'Review changed')
    output = defaultdict(list)
    prior = {}
    for source,level in SYSTEMS.items():
        device = source[:4]
        tag = dict(system='RTX '+device,evidence=level)
        def add(name, **fields):
            output[name].append(dict(**tag,**fields))
        ev = evidence[source]
        require(ev['original_status']==('validated' if level=='strict' else 'failed'),'Evidence class')
        with ZipFile(archive(source)) as z:
            def table(name):
                if level=='secondary':
                    return raw['supplement_'+name]
                return list(csv.DictReader(io.StringIO(z.read('tables/'+name+'.csv').decode())))
            host = json.loads(z.read('validation.json'))['windows_at_export']
            with ZipFile(META) as metadata:
                runs = [json.loads((metadata if level=='secondary' else z).read(f'{i:03}/run.json')) for i in range(124)]
            d = runs[0]
            points = [run[k] for run in runs for k in ('before','after')]
            samples = [json.loads(line) for line in z.read('telemetry.jsonl').splitlines()]
            def maximum(field):
                return max((r[field] for r in points+samples if r.get(field)!=None),default=None)
            def invariant(name, value):
                if source=='2050':
                    prior[name]=value
                require(value==prior[name],f'Unmatched conditions: {name}')
            snap = ev['E1']
            add('systems',platform=d['platform'],os=d['os'],cpu=d['cpu'],threads=d['processors'],
                ram_visible_gib=d['host_ram_bytes']/2**30,windows_ram_kib=host.get('ram_kib'),
                windows_build=host.get('build'),driver=d['driver'],cuda=d['cuda_build'],
                torch=d['packages']['torch'],python=d['python'],visible_mib=d['vram_bytes']/MIB,
                initially_free_mib=table('native')[0]['free'] and int(table('native')[0]['free'])/MIB,
                ac_samples=ev['ac_samples'],boundary_ac=sum(p['ac_online'] is True for p in points),
                temp_c=maximum('temperature_c'),power_mw=maximum('power_mw'),limit_mw=maximum('power_limit_mw'),
                process_nvml_points=sum(p.get('nvml_process_bytes')!=None for p in points),
                jobs=ev['jobs'],strict_order=snap['exact_order'],same_set=snap['identical_sets'],
                changed_metrics=snap['changed_metric_fields'],max_score_diff=snap['max_score_delta_by_id'],
                archive=ev['file'],sha256=ev['sha256'],supplement_sha256=PIN if level=='secondary' else '')
            accuracy=[{k:v for k,v in r.items() if k!='source'} for r in raw['E1'] if r['source']==source]
            require(len(accuracy)==51 and sum(x['rows'] for x in accuracy)==39675,'E1 coverage')
            for r in accuracy:
                invariant(('metric',r['task'],r['kind'],r['method']),[r[k] for k in ('ndcg@5','recall@1','recall@5','recall@10','mrr@10')])
                add('accuracy',**r)
            for t in ('native','limits','E2','E3','E4','E5','paired'):
                for r in table(t):
                    add(t,**r)
            for r in table('E2'):
                tr,m=r['track'],r['method']
                invariant(('size',tr,m,int(r['items'])),[int(r[k]) for k in ('payload_bytes','full_store_bytes')])
                if str(r['corpus_exhausted'])!='True':
                    continue
                base=next(b for b in table('E2') if b['track']==tr and b['method']=='fp16' and str(b['corpus_exhausted'])=='True')
                def quality(method):
                    cells=[x for x in accuracy if x['method']==method]
                    if tr=='document':
                        return doc_quality(cells)
                    return {('text_to_image' if x['kind']=='pages' else 'image_to_text'):x['recall@1']
                            for x in cells if x['task']=='flickr30k'}
                scores,ref = quality(m),quality('fp16')
                add('documents' if tr=='document' else 'images',method=m,items=r['items'],**scores,
                    **{'delta_'+k:scores[k]-ref[k] for k in scores},store_mib=int(r['full_store_bytes'])/MIB,
                    saving_pct=100*(1-int(r['full_store_bytes'])/int(base['full_store_bytes'])),
                    resident_mib=int(r['peak_allocated_bytes'])/MIB,streamed_mib=int(r['stream_peak_allocated_bytes'])/MIB,
                    peak_rss_mib=int(r['process_peak_rss_bytes'])/MIB)
            for stage in ('E3','E4'):
                for r in table(stage):
                    task,m=r['task'],r['method']
                    rows=read_job(z,int(r['job']))
                    invariant((stage,task,m),[x['id'] for x in rows])
                    fields=(['latency','encode','score','gpu_decode','cpu_score'] if stage=='E3'
                            else ['service','decode','encode','compress','commit'])
                    means={k:mean(q[k] for q in rows) for k in fields}
                    add('components',stage=stage,task=task,method=m,n=len(rows),
                        **{'mean_'+k:means.get(k) for k in ('latency','service','encode','score','gpu_decode','cpu_score','decode','compress','commit')})
            paired={(m,mode,int(b)):r for (m,mode,b),r in index(table('paired'),'method','mode','block').items()}
            live=table('E5')
            require(len(index(live,'method','mode','block'))==80 and len(paired)==32,'E5 coverage')
            for r in table('effects'):
                more=summary5(live,paired,r['method'],r['mode'])
                require(math.isclose(float(r['mean_delta_p95']),float(r['mean_mixed_p95'])-float(r['mean_solo_p95'])),'E5 delta')
                add('concurrency',**r,**more)
    for t,n in dict(systems=1,accuracy=51,documents=15,images=3,native=5,limits=36,E2=99,E3=10,
                    E4=10,components=20,E5=80,paired=32,concurrency=8).items():
        require(len(output[t])==3*n,'Incomplete '+t)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    path=parser.parse_args().out
    if path.exists():
        parser.error('Choose a new analysis directory')
    write_tables(path,analyze())
