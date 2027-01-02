"""Recompute results from raw events. No CUDA or archive extraction required."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from experiments import report
from .protocol import BLOCKS, CAPS, MIB, ROOT, TAG, digest, read, schedule, verified_inputs


def require(test, reason):
    if not test:
        raise ValueError(reason)


def close(a, b, eps=1e-4):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= eps


def hits(pairs):
    require(len(pairs)==10 and len(dict(pairs))==10 and
            all(k.isdecimal() and math.isfinite(v) for k,v in pairs), "Invalid top ten")
    require(sorted(pairs,key=lambda x:(-x[1],int(x[0])))==pairs, "Unsorted hits")


def accuracy(cfg,d,rows,gold):
    require(d["b0_changed"]==[], "FP16 ranking changed")
    photo=cfg["name"]=="flickr30k"
    eps=1e-5 if photo else 1e-4
    err=0.
    with gold.open() as f:
        for row,line in zip(rows,f,strict=True):
            ref=json.loads(line)
            hits(row["hits"])
            require((row["method"],row["id"],row["metrics"])==
                    (ref["method"],ref["id"],ref["metrics"]), "E1 query or metric drift")
            for (key,x),(expected,y) in zip(row["hits"],ref["hits"],strict=True):
                require(key==expected and close(x,y,eps),
                        f"E1 rank or score drift at {cfg['name']} {row['method']} query {row['id']}")
                err=max(err,abs(x-y))
    for label,metrics in d["methods"].items():
        subset=[r for r in rows if r["method"]==label]
        require(len(subset)==d["queries"],"Incomplete E1 method")
        for key,value in metrics.items():
            require(close(value,statistics.mean(x["metrics"][key] for x in subset),1e-12),
                    "E1 aggregate changed")
    return err


def memory(m):
    for k in ("peak_allocated_bytes","allocated_bytes","rss_bytes","peak_reserved_bytes",
              "process_peak_rss_bytes","reserved_bytes","free_bytes","visible_bytes"):
        require(type(m[k])==int and m[k]>=0,"Missing or negative memory")
    require(m["peak_reserved_bytes"]>=m["peak_allocated_bytes"]>=m["allocated_bytes"] and
            m["visible_bytes"]>=m["free_bytes"] and m["process_peak_rss_bytes"]>=m["rss_bytes"],
            "Inconsistent memory")


def capacity(cfg,d,rows):
    ends=d["payload_ends"]
    for row in rows:
        hits(row["hits"])
        for k in ("peak","streamed","resident"):
            memory(row[k])
        require(row["resident"]["allocated_bytes"]>=row["payload"],"Missing resident payload")
    controlled=[]
    for cap,row in zip(CAPS,d["controlled"],strict=True):
        n=bisect_right(ends,(cap-48)*MIB)
        require(n>0 and row["items"]==n and row["payload"]==ends[n-1] and
                row["limit"]==cap*MIB,"Wrong allocator protocol")
        m=row["peak"]
        memory(m)
        require(row["status"] in ("oom","passed"),"Unknown allocation outcome")
        if row["status"]=="passed":
            hits(row["hits"])
            require(row["passes"]==3 and m["peak_reserved_bytes"]<=row["limit"] and
                    m["peak_allocated_bytes"]>=row["payload"],"Allocation limit violated")
        controlled.append(dict(track=cfg["track"],method=cfg["label"],cap_mib=cap,
                               items=n,payload_bytes=row["payload"],outcome=row["status"],
                               peak_allocated=m["peak_allocated_bytes"],peak_reserved=m["peak_reserved_bytes"]))
    return controlled


def latency(cfg,d,rows):
    for i,row in enumerate(rows):
        require(row["repeat"]==i//cfg["nq"] and close(row["latency"],row["encode"]+row["score"]),
                "E3 repetition or clock mismatch")
        hits(row["hits"])
        hits(row["cpu_hits"])
        require(row["same_ids"]==(list(dict(row["hits"]))==list(dict(row["cpu_hits"]))),
                "Incorrect CPU agreement flag")
        tol=1e-5 if cfg["name"]=="flickr30k" else 1e-4
        require(all(close(a[1],b[1],tol) for a,b in zip(row["hits"],row["cpu_hits"],strict=True)),
                "E3 CPU score drift")


def live(cfg,d,rows):
    last={}
    corpus=read(ROOT/"artifacts/phase2"/cfg.get("name","arxivqa")/"corpus.json")
    ids=sorted(corpus,key=lambda k:corpus[k]["row"])
    inserts=0
    for row in rows:
        action=row["action"]
        require(row["begin"]>=last.get(action,-1) and
                close(row["end"]-row["begin"],row["service"]) and
                close(row["end"]-row["scheduled"],row["latency"]) and
                row["count"]==cfg["initial"]+row["version"]-d["base_version"],"E4/E5 timeline")
        last[action]=row["end"]
        if action=="query":
            hits(row["hits"])
            require(set(dict(row["hits"]))<=set(ids[:row["count"]]),"Invisible result")
        else:
            inserts+=1
            require(row["version"]==d["base_version"]+inserts and row["payload"]>0 and
                    row["segment_bytes"]>row["payload"],"Invalid append")
    duration=max(last.values())
    require(close(d["duration"],duration) and close(d["qps"],1000*cfg["nq"]/duration)
            and close(d["ips"],1000*cfg["nadd"]/duration),"Throughput mismatch")
    # The atomic HEAD contains decimal version and item counts. It grows by
    # one byte in the original 32-photo batch (version 2 through 34).
    from compression.index import compact
    old=compact(dict(version=d["base_version"],count=cfg["initial"]))
    new=compact(dict(version=d["final_version"],count=d["final_count"]))
    growth=sum(r.get("segment_bytes",0) for r in rows)+len(new)-len(old)
    require(d["queries"]==cfg["nq"] and d["inserts"]==inserts and
            d["final_bytes"]-d["initial_bytes"]==growth,
            "Live totals or file growth changed")


def reference(refs,stage,cfg):
    expect=dict(job=stage,**cfg)
    if cfg.get("mode")=="ingest_low":
        expect.update(mode="ingest",add_ms=350)
    pairs=[(int(k.split(":")[1]),v) for k,v in refs["jobs"].items() if v["config"]==expect]
    require(len(pairs)==1,"Schedule differs from Phase 4")
    return pairs[0]


def raw_table(stage,block,cfg,d,rows,refs,tables,index):
    if stage!="pilot":
        i,gold=reference(refs,stage,cfg)
        for key,v in gold.items():
            if key!="config":
                require(d.get(key)==v,f"{stage} reference mismatch for {key}")
    info=dict(job=index,block=block)
    if stage=="E1":
        path=ROOT/"results/phase4"/refs["suite"]/f"{i:03}"/"raw.jsonl"
        err=accuracy(cfg,d,rows,path)
        for label,metrics in d["methods"].items():
            tables["E1"].append(dict(**info,task=cfg["name"],kind=cfg["kind"],method=label,
                                    queries=d["queries"],task_max_score_delta=err,
                                    **{k:metrics.get(k) for k in ("ndcg@5","recall@1","recall@5","recall@10","mrr@10")}))
        return
    if stage=="E2":
        tables["limits"].extend(capacity(cfg,d,rows))
        tables[stage].extend(report.capacity(info,cfg,d,rows))
        return
    memory(d["measured"])
    for r in rows:
        for key,v in r.items():
            if type(v) in (int,float):
                require(math.isfinite(v) and v>=-0.001,f"Invalid duration or count: {key}")
    if stage=="E3":
        latency(cfg,d,rows)
        tables[stage].extend(report.latency(info,cfg,d,rows))
        return
    live(cfg,d,rows)
    summary,=report.live(info,cfg,d,rows)
    if stage=="pilot":
        require(d["overlapping_queries"]>0,"No overlap in pilot")
        for gib,probe in enumerate(d["native_probe"],1):
            require(probe["bytes"]==gib*1024*MIB and probe["status"] in ("oom","touched","skipped_headroom")
                    and (probe["status"]=="skipped_headroom")==(probe["free"]<probe["bytes"]+768*MIB),
                    "Invalid native probe")
            tables["native"].append({**probe,"remaining":probe.get("remaining")})
        require(len(d["native_probe"])==5,"Missing native tests")
        return
    queries=[r for r in rows if r["action"]=="query"]
    for key in ("queue","encoder_wait","latency"):
        summary["mean_"+key]=statistics.mean(q[key] for q in queries) if queries else None
    tables[stage].append(summary)


def paired(rows):
    lookup={(r["method"],r["block"],r["mode"]):r for r in rows}
    require(len(lookup)==BLOCKS*20==len(rows),"Incomplete E5 blocks")
    contrasts=[]
    for method in ("fp16","int8","binary","merge-4"):
        for mode,solo in (("low","ingest_low"),("high","ingest")):
            for b in range(1,BLOCKS+1):
                q,m,a=(lookup[method,b,c] for c in ("query",mode,solo))
                contrasts.append(dict(block=b,method=method,mode=mode,
                    solo_p95=q["query_latency_p95"],mixed_p95=m["query_latency_p95"],
                    delta_p95=m["query_latency_p95"]-q["query_latency_p95"],
                    delta_mean=m["mean_latency"]-q["mean_latency"],
                    delta_queue=m["mean_queue"]-q["mean_queue"],
                    delta_encoder_wait=m["mean_encoder_wait"]-q["mean_encoder_wait"],
                    delta_insert_service_p50=m["insert_service_p50"]-a["insert_service_p50"],
                    done_by_6s=m["queries_done_in_offer"],peak_queue=m["peak_query_queue"],
                    drain_ms=m["drain_ms"]))
    return contrasts


def aggregate(rows):
    # Same block-resampling indices for all formats, no request-level resampling.
    indices=np.random.default_rng(71042).integers(BLOCKS,size=(10000,BLOCKS))
    for method,mode in sorted({(r["method"],r["mode"]) for r in rows}):
        block=[r for r in rows if (r["method"],r["mode"])==(method,mode)]
        result=dict(method=method,mode=mode,blocks=len(block))
        for key in list(block[0])[3:]:
            vals=np.array([r[key] for r in block])
            result["mean_"+key]=float(vals.mean())
            if key in ("delta_p95","delta_insert_service_p50"):
                lo,hi=np.percentile(vals[indices].mean(axis=1),[2.5,97.5])
                result.update({key+"_min":min(vals),key+"_max":max(vals),
                               key+"_lo":lo,key+"_hi":hi})
        yield result


MODE_METRICS = ["query_latency_p50", "query_latency_p95", "query_queue_p95",
                "query_encoder_wait_p95", "query_service_p50", "insert_service_p50",
                "insert_service_p95", "insert_encode_p50", "insert_compress_p50",
                "qps", "ips", "queries_done_in_offer", "drain_ms", "peak_query_queue",
                "peak_allocated_bytes", "peak_reserved_bytes", "process_peak_rss_bytes",
                "growth_bytes", "overlap_queries"]


def mode_means(rows):
    for method,mode in sorted({(r["method"],r["mode"]) for r in rows}):
        block=[r for r in rows if (r["method"],r["mode"])==(method,mode)]
        require(sorted(r["block"] for r in block)==list(range(1,BLOCKS+1)), "E5 block mismatch")
        summary=dict(method=method,mode=mode,blocks=len(block))
        for key in MODE_METRICS:
            vals=[r[key] for r in block if r[key]!=""]
            summary[key]=statistics.mean(vals) if vals else None
        yield summary


def checked_json(raw):
    def bad(_):
        raise ValueError("Invalid numeric value")
    return json.loads(raw,parse_constant=bad)


def csv_bytes(rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def measured(code):
    # The report generator only runs after the last workload completes.
    return {k:v for k,v in code.items() if k!="hardware/validate.py"}


def verify(get):
    from collections import defaultdict
    meta=checked_json(get("session.json"))
    require(meta["status"]=="complete","Failed or incomplete session")
    require(meta["inputs"]==digest(ROOT/"inputs.json"),"Different inputs")
    expected=measured(read(ROOT/"code.json"))
    require(measured(meta["code"])==expected and all(digest(ROOT/f)==v for f,v in expected.items()),
            "Different workload implementation")
    plan=checked_json(get("plan.json"))
    want=schedule()
    if meta["pilot_only"]:
        want=want[:1]
    require(plan==[list(p) for p in want] and len(meta["results"])==len(plan),"Incomplete schedule")
    pins=dict(s.split("==") for s in (ROOT/"hardware/requirements.lock").read_text().splitlines())
    refs=read(ROOT/"reference.json")
    tables=defaultdict(list)
    identity=None
    for i,((stage,block,cfg),exit_info) in enumerate(zip(plan,meta["results"],strict=True)):
        require(exit_info["job"]==i and exit_info["exit"]==0 and exit_info["seconds"]>0,
                f"Incomplete job {i}")
        d=checked_json(get(f"{i:03}/run.json"))
        require(d["config"]==dict(job=stage,**cfg) and d["block"]==block
                and d["status"]=="passed" and d["device"]=="cuda" and d["seed"]==42
                and d["scoring"]=="FP32" and d["phase3_run"]==TAG and d["torch_threads"]==4
                and d["packages"]==pins and d["cuda_build"]=="12.6" and d["python"].startswith("3.12."),
                f"Trial metadata mismatch in {i}")
        device={k:d[k] for k in ("platform","os","cpu","processors","host_ram_bytes",
                "gpu","vram_bytes","compute_capability","python","cuda_build")}
        if identity is None:
            identity=device
            driver=d.get("driver")
        require(identity==device,"Device changed mid-run")
        memory(d["before"])
        memory(d["after"])
        rows=[checked_json(s) for s in get(f"{i:03}/raw.jsonl").splitlines()]
        raw_table(stage,block,cfg,d,rows,refs,tables,i)
        for point in ("before","after"):
            sample=d[point]
            tables["conditions"].append(dict(job=i,stage=stage,block=block,point=point,
                seconds=exit_info["seconds"],**{k:sample.get(k) for k in (
                    "ac_online","battery_percent","profile","governor","temperature_c","power_mw",
                    "power_limit_mw","sm_mhz","memory_clock_mhz","utilization_pct","nvml_device_used_bytes",
                    "nvml_process_bytes","free_bytes","visible_bytes","rss_bytes","process_peak_rss_bytes")}))
    samples=[checked_json(s) for s in get("telemetry.jsonl").splitlines()]
    require({s["job"] for s in samples}==set(range(len(plan))) and
            all(0<=s["seconds"]<=meta["results"][s["job"]]["seconds"] for s in samples),
            "Missing hardware sampling window")
    if not meta["pilot_only"]:
        tables["E5_means"]=list(mode_means(tables["E5"]))
        tables["paired"]=paired(tables["E5"])
        tables["effects"]=list(aggregate(tables["paired"]))
    conditions=tables["conditions"]
    ac={s["ac_online"] for s in samples}
    if identity["platform"]=="Linux":
        ac.update(s["ac_online"] for s in conditions)
    require(False not in ac,"Power interruption detected. Rerun on AC.")
    def max_observed(k):
        return max((s[k] for s in samples+conditions if s.get(k) is not None),default=None)
    summary=dict(**identity,driver=driver,start=meta["start"],end=meta["end"],jobs=len(plan),
                 seconds=sum(r["seconds"] for r in meta["results"]),inputs=meta["inputs"],
                 ac="unknown" if ac=={None} else "AC" if ac=={True} else "battery" if ac=={False} else "mixed",
                 max_sampled_temperature_c=max_observed("temperature_c"),
                 max_sampled_power_mw=max_observed("power_mw"),
                 nvml_process_samples=sum(s["nvml_process_bytes"] is not None for s in conditions),
                 e1_exact_rankings=sum(r["queries"] for r in tables["E1"]),
                 max_score_difference=max((r["task_max_score_delta"] for r in tables["E1"]),default=None),
                 controlled_oom=sum(r["outcome"]=="oom" for r in tables["limits"]),
                 cpu_rank_disagreements=sum(r["rank_disagreements"] for r in tables["E3"]),
                 pilot_only=meta["pilot_only"])
    return summary,{k:v for k,v in tables.items() if v}


def windows_snapshot():
    """Optional WSL interop. Only accept numeric Windows host properties."""
    import platform
    import subprocess
    if "microsoft" not in platform.release().lower():
        return {}
    cmd="""$ErrorActionPreference='Stop'
    $os=Get-CimInstance Win32_OperatingSystem
    $bat=Get-CimInstance Win32_Battery | Select-Object -First 1
    @{build=[int]$os.BuildNumber;ram_kib=[long]$os.TotalVisibleMemorySize;
    battery_status=$bat.BatteryStatus;battery_pct=$bat.EstimatedChargeRemaining} | ConvertTo-Json -Compress"""
    try:
        data=json.loads(subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive",
                        "-Command",cmd],stderr=subprocess.DEVNULL,timeout=15))
        return {k:data[k] for k in ("build","ram_kib","battery_status","battery_pct")
                if type(data.get(k)) is int}
    except (OSError,ValueError,TypeError,AttributeError,subprocess.SubprocessError):
        return {}


def files(meta):
    yield from ("session.json","plan.json","telemetry.jsonl")
    for i in range(len(meta["results"])):
        yield f"{i:03}/run.json"
        yield f"{i:03}/raw.jsonl"


def serialized(obj):
    return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()


def export(folder):
    meta=read(folder/"session.json")
    error=None
    try:
        summary,tables=verify(lambda name:(folder/name).read_bytes())
        label="pilot" if meta["pilot_only"] else "validated"
    except Exception as exc:
        error=exc
        label="failed"
        summary,tables={"failure":type(exc).__name__},{}
    extra=windows_snapshot()
    out=ROOT/"exports"
    out.mkdir(exist_ok=True)
    name=re.sub("[^a-zA-Z0-9]+","-",summary.get("gpu","trial")).strip("-")
    path=out/f"{name}-{folder.name}-{label}.zip"
    hashes={}
    with ZipFile(path,"x",compression=ZIP_DEFLATED,compresslevel=4) as z:
        def add(key,raw):
            if re.search(rb"/home/[^ /]+/|hf_[a-zA-Z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY",raw):
                raise ValueError("Unsafe output field")
            hashes[key]=hashlib.sha256(raw).hexdigest()
            z.writestr(key,raw)
        for key in files(meta):
            file=folder/key
            if not file.is_file() or file.is_symlink():
                continue
            raw=file.read_bytes()
            if label=="failed" and key.endswith("run.json"):
                # A killed process may leave unfiltered initial metadata.
                d=checked_json(raw)
                raw=serialized({k:d.get(k) for k in ("status","config","failure","before","after","block")})
            add(key,raw)
        add("validation.json",serialized(dict(status=label,summary=summary,
            windows_at_export=extra,validator=digest(Path(__file__)))))
        for table,rows in tables.items():
            add(f"tables/{table}.csv",csv_bytes(rows))
        z.writestr("checksums.json",serialized(hashes))
    print(f"Transfer archive: {path.relative_to(ROOT)}",flush=True)
    if error:
        raise error
    inspect_archive(path,allow_pilot=True)
    print(json.dumps(summary,indent=2),flush=True)
    return path


def inspect_archive(path,allow_pilot=False):
    # Only read fixed paths from the zip. Never extract or import received code.
    with ZipFile(path) as z:
        names=z.namelist()
        require(len(set(names))==len(names)<=400 and
                sum(i.file_size for i in z.infolist())<150*MIB,"Unexpected archive size")
        sums=checked_json(z.read("checksums.json"))
        require(set(sums)==set(names)-{"checksums.json"},"Unlisted files")
        for k,v in sums.items():
            require(hashlib.sha256(z.read(k)).hexdigest()==v,"Archive checksum failure")
        record=checked_json(z.read("validation.json"))
        require(record["status"]=="validated" or (allow_pilot and record["status"]=="pilot"),
                "Archive did not pass the full protocol")
        summary,tables=verify(z.read)
        require(record["summary"]==summary and (allow_pilot or not summary["pilot_only"]),
                "Summary mismatch")
        required=set(files(checked_json(z.read("session.json"))))|{"validation.json"}
        for name,rows in tables.items():
            key=f"tables/{name}.csv"
            require(z.read(key)==csv_bytes(rows),"Changed result table")
            required.add(key)
        require(required==set(sums),"Unexpected contents")
        host=record["windows_at_export"]
        for k in ("ram_kib","build","battery_status","battery_pct"):
            v=host.get(k)
            require(v is None or type(v) is int,"Unexpected host detail")
            summary["windows_"+k]=v
        return summary,tables


def comparable(tables):
    # One cell per task, method, size and mode. E5 uses within-device
    # run-level contrasts, never a percentile over pooled request logs.
    for stage,keys,measures in [
        ("E1",["task","kind","method"],["ndcg@5","recall@1","recall@5","recall@10","mrr@10"]),
        ("E2",["track","method","items"],["full_store_bytes","payload_bytes","peak_allocated_bytes",
         "peak_reserved_bytes","stream_peak_allocated_bytes","process_peak_rss_bytes"]),
        ("limits",["track","method","cap_mib"],["items","outcome","peak_allocated","peak_reserved"]),
        ("E3",["task","method"],["latency_p50","latency_p95","encode_p50","score_p50","cpu_score_p50",
         "peak_allocated_bytes","process_peak_rss_bytes"]),
        ("E4",["task","method"],["ips","insert_service_p50","insert_encode_p50","insert_compress_p50",
         "insert_commit_p50","growth_bytes","peak_allocated_bytes","process_peak_rss_bytes"]),
        ("E5_means",["method","mode"],MODE_METRICS),
        ("effects",["method","mode"],["mean_solo_p95","mean_mixed_p95","mean_delta_p95",
         "delta_p95_lo","delta_p95_hi","mean_delta_queue","mean_delta_encoder_wait",
         "mean_delta_insert_service_p50","mean_done_by_6s","mean_drain_ms"]),
        ("native",["bytes"],["status","free","remaining"])]:
        for r in tables[stage]:
            for metric in measures:
                yield (stage,"/".join(str(r[k]) for k in keys),metric),r[metric]


def compare(paths,dest):
    records=[inspect_archive(p) for p in paths]
    require(len({d["start"] for d,_ in records})==len(records),"Duplicate archive or trial")
    keys=[f"D{i+1}" for i in range(len(records))]
    data=[dict(comparable(t)) for _,t in records]
    require(all(set(t)==set(data[0]) for t in data),"Unmatched cells")
    dest.mkdir(parents=True,exist_ok=False)
    summary=[]
    for key,(d,tables) in zip(keys,records,strict=True):
        summary.append(dict(device=key,**d))
        for stage,rows in tables.items():
            (dest/f"{key}-{stage}.csv").write_bytes(csv_bytes(rows))
    (dest/"devices.csv").write_bytes(csv_bytes(summary))
    result=[]
    for cell,v in data[0].items():
        row=dict(stage=cell[0],condition=cell[1],metric=cell[2])
        for k,t in zip(keys,data,strict=True):
            value=t[cell]
            row[k]=value
            if k!=keys[0]:
                row[k+"_minus_D1"]=value-v if isinstance(value,(int,float)) and isinstance(v,(int,float)) else None
        result.append(row)
    (dest/"comparison.csv").write_bytes(csv_bytes(result))
    flags=["D1 is the first archive. Differences are descriptive whole-system comparisons.",
           "WSL guest RAM, host RAM and driver-visible VRAM are distinct. Missing telemetry is unknown.",
           "Controlled OOM means the tested prefix failed. Neither the probe nor E2 estimates absolute capacity."]
    for d in summary:
        flags.append(f"{d['device']} {d['gpu']} / {d['platform']} / power {d['ac']} / "
                     f"controlled OOM {d['controlled_oom']} / CPU rank differences {d['cpu_rank_disagreements']}")
    if any(d["ac"]!="AC" for d in summary):
        flags.append("Power is mixed, on battery or unobserved. Do not attribute timing differences to hardware alone.")
    (dest/"NOTES.txt").write_text("\n".join(flags)+"\n")
    print("\n".join(flags))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archives",type=Path,nargs="*")
    p.add_argument("--out",type=Path)
    p.add_argument("--export",type=Path)
    args=p.parse_args()
    verified_inputs()
    if args.export:
        folder=args.export.resolve()
        require(folder.parent==ROOT/"trials","Use an existing local trial directory")
        export(folder)
    elif args.archives and args.out:
        compare(args.archives,args.out)
    elif args.archives:
        for path in args.archives:
            print(path,inspect_archive(path,allow_pilot=True)[0])
    else:
        p.error("Specify a result archive or --export trials/<id>")


if __name__=="__main__":
    main()
