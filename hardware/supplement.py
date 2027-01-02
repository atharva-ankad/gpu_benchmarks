"""Secondary metadata checks. Never issue a replacement validated archive."""
from collections import defaultdict
from zipfile import ZipFile

from . import collect_4050 as collector
from . import validate as strict
from .protocol import ROOT, TAG, digest, read
from .validate import require


def check_sources(records, control):
    """Compare the original worker's source descriptors and workload options."""
    keys = ('source','sources','order','cpu_control','streams','candidate_block','query_block')
    for name, record in records.items():
        ref = strict.checked_json(control.read(name))
        for k in keys:
            require((k in record)==(k in ref) and record.get(k)==ref.get(k),
                    f'Different {k} in {name}')


def replay_accuracy(z, records, bench, plan, refs):
    """Run the frozen E1 predicate again, this time with actual worker metadata."""
    rejected = []
    for i,(stage,_,cfg) in enumerate(plan):
        if stage!='E1':
            continue
        j,_ = strict.reference(refs,stage,cfg)
        gold = bench/'results/phase4'/refs['suite']/f'{j:03}'/'raw.jsonl'
        rows = [strict.checked_json(line) for line in z.read(f'{i:03}/raw.jsonl').splitlines()]
        try:
            strict.accuracy(cfg, records[f'{i:03}/run.json'], rows, gold)
        except ValueError as exc:
            rejected.append(dict(job=i,error=str(exc)))
    return rejected


def bind(original, path):
    """Match the two exports byte-for-byte wherever both contain a field."""
    with ZipFile(path) as z:
        keys = {f'{i:03}/run.json' for i in range(124)}
        require(set(z.namelist())==keys | {'manifest.json'} and len(z.namelist())==125 and
                sum(x.file_size for x in z.infolist())<32*strict.MIB, 'Supplement inventory')
        manifest = strict.checked_json(z.read('manifest.json'))
        require(manifest['trial']==collector.TRIAL and manifest['original_sha256']==collector.ORIGINAL
                and manifest['projection']==collector.PROJECTION and set(manifest['checksums'])==keys,
                'Supplement identity')
        records = {}
        for key in sorted(keys):
            raw = z.read(key)
            d = strict.checked_json(raw)
            require(collector.sha(raw)==manifest['checksums'][key] and
                    set(d)<=collector.FIELDS and collector.redacted(d)==original.read(key),
                    'Unmatched job metadata '+key)
            records[key] = d
    return records


def review(z, records, bench, plan, refs):
    """Requires prior full raw-event audit, including E1 replay and FP64 checks."""
    pins = dict(line.split('==') for line in (bench/'hardware/requirements.lock').read_text().splitlines())
    for name in ('arxivqa','flickr30k'):
        key = f'artifacts/phase2/{name}/corpus.json'
        require(digest(ROOT/key)==digest(bench/key), 'Corpus mismatch')
    identity = None
    tables = defaultdict(list)
    for i,(stage,block,cfg) in enumerate(plan):
        d = records[f'{i:03}/run.json']
        require(d['config']==dict(job=stage,**cfg) and d['block']==block and d['status']=='passed'
                and d['device']=='cuda' and d['seed']==42 and d['scoring']=='FP32'
                and d['phase3_run']==TAG and d['torch_threads']==4 and d['packages']==pins
                and d['cuda_build']=='12.6' and d['python'].startswith('3.12.'), f'Protocol job {i}')
        device = {k:d[k] for k in ('platform','os','cpu','processors','host_ram_bytes','gpu',
                    'vram_bytes','compute_capability','python','cuda_build','driver')}
        if identity is None:
            identity = device
        require(device==identity, 'Device changed')
        rows = [strict.checked_json(line) for line in z.read(f'{i:03}/raw.jsonl').splitlines()]
        if stage=='E1':
            _,gold = strict.reference(refs,stage,cfg)
            require(d['b0_changed']==[] and all(d[k]==v for k,v in gold.items()),
                    'E1 metadata differs from frozen references')
        else:
            strict.raw_table(stage,block,cfg,d,rows,refs,tables,i)
    tables['E5_means'] = list(strict.mode_means(tables['E5']))
    tables['paired'] = strict.paired(tables['E5'])
    tables['effects'] = list(strict.aggregate(tables['paired']))
    return identity, tables
