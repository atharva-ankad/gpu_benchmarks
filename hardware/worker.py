"""One CUDA context per trial. This process never downloads anything."""
import os
import platform
import shutil
import sys
import tempfile
from bisect import bisect_right
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from experiments.common import Record, source, method
from .protocol import ROOT, CAPS, TAG, MIB, arrivals, read, write


def optional(file):
    try:
        return Path(file).read_text().strip()
    except OSError:
        return None


def power():
    sysfs = Path("/sys/class/power_supply")
    ac = [optional(p/"online") for p in sysfs.glob("*") if optional(p/"type")=="Mains"]
    battery = [optional(p/"capacity") for p in sysfs.glob("*") if optional(p/"type")=="Battery"]
    return dict(ac_online=any(v=="1" for v in ac) if any(ac) else None,
                battery_percent=int(battery[0]) if battery and battery[0] else None,
                profile=optional("/sys/firmware/acpi/platform_profile"),
                governor=optional("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))


class Trial(Record):
    def memory(self):
        m = super().memory()
        m["free_bytes"], m["visible_bytes"] = torch.cuda.mem_get_info()
        for k in ("nvml_process_bytes","nvml_device_used_bytes"):
            if m.get(k,0) > 2**50:  # NVML_VALUE_NOT_AVAILABLE
                m.pop(k)
        m.update(power())
        if self.run.handle:
            import pynvml as nv
            for key, fn in (("power_limit_mw",nv.nvmlDeviceGetEnforcedPowerLimit),
                            ("utilization_pct",lambda h:nv.nvmlDeviceGetUtilizationRates(h).gpu),
                            ("memory_clock_mhz",lambda h:nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_MEM))):
                try:
                    m[key]=fn(self.run.handle)
                except nv.NVMLError:
                    m[key]=None
        return m


def device_probe(r):
    # Explicit headroom avoids probing to exhaustion on a display GPU.
    tests=[]
    for gib in (1,2,3,4,5):
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        n=gib*1024*MIB
        entry=dict(bytes=n,free=free,total=total,status="skipped_headroom")
        if free >= n+768*MIB:
            try:
                x=torch.empty(n,dtype=torch.uint8,device="cuda")
                x.fill_(1)
                torch.cuda.synchronize()
                entry.update(status="touched",remaining=torch.cuda.mem_get_info()[0])
                del x
            except torch.cuda.OutOfMemoryError:
                entry["status"]="oom"
        tests.append(entry)
    torch.cuda.empty_cache()
    r.data["native_probe"]=tests


@torch.inference_mode()
def capped(r, track, label):
    """Extra E2 trials. Fixed allocator ceiling, including scratch, for real prefixes."""
    from compression.index import Index
    from compression.build import check_hits
    from experiments.capacity import packed, resident_search
    from compression.retrieve import search
    from types import SimpleNamespace
    photo=track=="image"
    codec=method(label,768 if photo else 128)
    stores=[]
    for name in (["flickr30k"] if photo else ["arxivqa","infovqa","docvqa"]):
        gallery, sample, _, _=source(name)
        if not stores:
            query=next(iter(sample.values()))
        stores.append(gallery if label=="fp16" else Index(
            ROOT/"artifacts/phase3"/TAG/name/"pages"/label).snapshot())
    ends=r.data["payload_ends"]
    total=torch.cuda.get_device_properties(0).total_memory
    r.data["controlled"]=[]
    for cap in CAPS:
        limit=cap*MIB
        n=bisect_right(ends,limit-48*MIB)
        def stream():
            matrices=(x for s in stores for _,x in s.read())
            return ((str(i),x) for i,x in enumerate(islice(matrices,n)))
        ref=search(SimpleNamespace(codec=codec,track=track,read=stream),query,device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(limit/total)
        r.reset()
        result=dict(limit=limit,items=n,payload=ends[n-1],status="oom")
        buf=None
        try:
            buf=torch.empty(ends[n-1],device="cuda",dtype=torch.uint8)
            pos=0
            for _,raw in islice((p for s in stores for p in packed(s)),n):
                buf[pos:pos+len(raw)].copy_(torch.from_numpy(np.frombuffer(raw,dtype="u1").copy()))
                pos+=len(raw)
            if pos!=len(buf):
                raise ValueError("Incomplete controlled load")
            for _ in range(3):
                hits=resident_search(buf,ends[:n],query,codec,photo)
                check_hits(hits,ref,1e-5 if photo else 1e-4)
            result.update(status="passed",passes=3,hits=hits)
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            result["peak"]=r.memory()
            del buf
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(1.0)
        r.data["controlled"].append(result)


def execute(folder, stage, block, cfg):
    r=Trial(folder,dict(job=stage,**cfg))
    # Never export the entire installed package list or arbitrary error messages.
    pins=[s.split("==")[0] for s in (ROOT/"hardware/requirements.lock").read_text().splitlines()]
    r.data["packages"]={k:r.data["packages"].get(k) for k in pins}
    r.data.update(block=block,platform="WSL2" if "microsoft" in platform.release().lower() else "Linux",
                  cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                            if s.startswith("model name")),None),
                  processors=os.cpu_count(),disk_free=shutil.disk_usage(folder).free)
    try:
        r.start()
        r.data["compute_capability"]=torch.cuda.get_device_capability()
        if stage=="pilot":
            device_probe(r)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            if stage in ("pilot","E4","E5"):
                from experiments.live import live
                live(r,Path(tmp),load_arrivals=arrivals,**cfg)
                if stage=="pilot" and not r.data["overlapping_queries"]:
                    raise ValueError("Pilot did not overlap")
            elif stage=="E1":
                from experiments.accuracy import accuracy
                accuracy(r,Path(tmp),**cfg)
            elif stage=="E2":
                from experiments.capacity import capacity
                capacity(r,Path(tmp),**cfg)
                capped(r,**cfg)
            elif stage=="E3":
                from experiments.latency import latency
                latency(r,Path(tmp),**cfg)
            else:
                raise ValueError(stage)
        r.data["after"]=r.memory()
        r.data["status"]="passed"
    except Exception as exc:
        r.data.update(status="failed",failure=type(exc).__name__)
        raise
    finally:
        r.events.close()
        r.data["warnings"]=sorted(set(w.split(":")[0] for w in r.data["warnings"]))
        r.save()


if __name__=="__main__":
    folder=Path(sys.argv[1])
    execute(folder,*read(folder.parent/"plan.json")[int(folder.name)])
