"""Descriptive same-system contrasts. No resampling across systems or requests."""
import csv
from statistics import mean
from .common import ROOT,SYSTEMS,LIVE,CORE,MIX,lookup


def ratio_diff(value,baseline):
    if baseline <= 0:
        raise ValueError('Positive baseline required')
    return 100*(value/baseline-1)


def contrast(t,system,method,mode):
    pairs=[(t[system,method,mode,str(i)],t[system,'fp16',mode,str(i)]) for i in range(1,5)]
    delta=[float(x['query_latency_p95'])-float(b['query_latency_p95']) for x,b in pairs]
    return dict(system=system,evidence=pairs[0][0]['evidence'],method=method,mode=mode,
                lower_p95_blocks=sum(d<0 for d in delta),mean_delta_p95_ms=mean(delta),
                min_delta_ms=min(delta),max_delta_ms=max(delta),
                **{f'block_{i}_ms':d for i,d in enumerate(delta,1)},
                mean_qps_change=mean(float(x['qps'])-float(b['qps']) for x,b in pairs),
                mean_done_change=mean(int(x['queries_done_in_offer'])-int(b['queries_done_in_offer']) for x,b in pairs))


def build():
    e3,e4=[lookup(k,'task','method') for k in ('E3','E4')]
    e5=lookup('E5','method','mode','block')
    live=[]
    blocks=[]
    for s in SYSTEMS:
        for task,methods in [('arxivqa',LIVE),('flickr30k',CORE)]:
            for m in methods[1:]:
                r=dict(system=s,evidence=e3[s,task,m]['evidence'],task=task,method=m)
                for table,key in [(e3,'latency_p50'),(e3,'latency_p95'),(e3,'peak_allocated_bytes'),
                                  (e3,'process_peak_rss_bytes'),(e4,'ips'),(e4,'growth_bytes')]:
                    r[key+'_pct']=ratio_diff(float(table[s,task,m][key]),float(table[s,task,'fp16'][key]))
                live.append(r)
        for m in MIX[1:]:
            for mode in ['query','low','high']:
                blocks.append(contrast(e5,s,m,mode))
    for name,rows in [('live_vs_fp16',live),('blocks_vs_fp16',blocks)]:
        with (ROOT/'tables'/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    build()
