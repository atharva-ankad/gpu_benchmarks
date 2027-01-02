import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'cross_hardware'
SYSTEMS=['RTX 2050','RTX 3050','RTX 4050']
LABELS=['2050  /  strict','3050  /  strict','4050  /  secondary']
CORE=['fp16','int8','binary']
LIVE=CORE+['random-4','diverse-4','pool-4','merge-4']
MIX=CORE+['merge-4']
NAMES={'fp16':'FP16','int8':'INT8','binary':'Binary'}
for mode,label in [('random','Random'),('diverse','Diverse'),('merge','Merge'),('pool','Pool')]:
    for n in [2,4,8]:
        NAMES[f'{mode}-{n}']=f'{label} {100/n:g}%'
FILES=['quality','memory','latency','indexing','concurrency','queue']
INK='#122e43'
MUTED='#475e70'
COLORS=['#205798','#00786f','#ae501d']
TONE='#edf3f6'
WARM='#fff3e9'


def rows(name):
    with (ROOT/'tables'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def lookup(name,*keys):
    data=rows(name)
    result={tuple(r[k] for k in ('system',)+keys):r for r in data}
    if len(result)!=len(data):
        raise ValueError('Duplicate key for '+name)
    return result


def shared(name,cols):
    data=lookup(name,'method')
    for (system,method),row in data.items():
        for col in cols:
            if not abs(float(row[col])-float(data[SYSTEMS[0],method][col]))<1e-10:
                raise ValueError('Cannot collapse different system results '+col)
    return {m:r for (s,m),r in data.items() if s==SYSTEMS[0]}
